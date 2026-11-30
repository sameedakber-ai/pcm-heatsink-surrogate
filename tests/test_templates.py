import re

import numpy as np
import pytest

from phs.cache import ResultCache, canonical_x
from phs.simulators.analytic import AnalyticSimulator
from phs.simulators.openfoam import (
    CaseVariant,
    HeatSinkSimulator,
    heatsink_context,
    render_case,
    stefan_context,
)

from .conftest import REPO

X_MID = (0.7, 0.008, 80000.0, 0.5)


def test_heatsink_template_renders_completely(cfg, tmp_path):
    ctx = heatsink_context(cfg, X_MID, CaseVariant())
    files = render_case(REPO / "cases" / "heatsink_template", tmp_path, ctx)
    names = {p.relative_to(tmp_path).as_posix() for p in files}
    assert "0/fluid/phaseChange:alpha1" in names
    assert "0/solid/T" in names and "constant/fluid/fvModels" in names
    for p in files:
        assert "{{" not in p.read_text() and "{%" not in p.read_text(), p
    fv = (tmp_path / "constant/fluid/fvModels").read_text()
    assert "solidificationMelting" in fv
    assert re.search(r"Tsol\s+327\.15;", fv) and re.search(r"Tliq\s+329\.15;", fv)
    T = (tmp_path / "0/solid/T").read_text()
    assert re.search(r"amplitude\s+40000\.0;", T) and re.search(r"markSpace\s+1\.0;", T)
    assert "coupledTemperature" in T and "externalTemperature" in T
    bm = (tmp_path / "system/blockMeshDict").read_text()
    assert bm.count("hex (") == 6 and bm.count(" fluid (") == 1


def test_square_wave_parameters(cfg):
    ctx = heatsink_context(cfg, (0.7, 0.008, 60000.0, 0.25), CaseVariant())
    r = ctx["mark_space"]
    assert r / (1 + r) == pytest.approx(0.25)  # heater on for D P
    assert ctx["q_half"] * 2 == pytest.approx(60000.0)
    assert ctx["frequency"] * cfg.load.period == pytest.approx(1.0)


def test_latent_off_and_variants(cfg):
    on = heatsink_context(cfg, X_MID, CaseVariant())
    off = heatsink_context(cfg, X_MID, CaseVariant(latent=False))
    assert on["latent_heat"] == cfg.pcm.latent_heat
    assert 0 < off["latent_heat"] < 1e-4 * cfg.pcm.latent_heat
    fine = heatsink_context(cfg, X_MID, CaseVariant(mesh="fine"))
    assert fine["nx_pcm"] > on["nx_pcm"]


def test_stefan_template_renders(cfg, tmp_path):
    files = render_case(REPO / "cases" / "stefan1d_template", tmp_path, stefan_context(cfg))
    for p in files:
        assert "{{" not in p.read_text(), p


def test_cache_key_depends_on_inputs(cfg, tmp_path):
    sim = HeatSinkSimulator(cfg, REPO, tmp_path / "runs", ResultCache(tmp_path / "c"))
    k = sim.cache_key(X_MID)
    assert k == sim.cache_key(np.array(X_MID) * (1 + 1e-15))
    assert k != sim.cache_key((0.71, 0.008, 75000.0, 0.5))
    other = HeatSinkSimulator(
        cfg, REPO, tmp_path / "runs", ResultCache(tmp_path / "c"), CaseVariant(mesh="fine")
    )
    assert k != other.cache_key(X_MID)


def test_result_cache_round_trip(cfg, tmp_path):
    cache = ResultCache(tmp_path)
    r = AnalyticSimulator(cfg, cache).run(X_MID)
    back = cache.get(r.key)
    assert back is not None
    assert back.T_peak == r.T_peak and back.x == r.x
    assert back.T_base == pytest.approx(r.T_base)
    assert canonical_x([0.1 + 0.2]) == [0.3]
