"""Shared fixtures. Tests use the analytic backend only; no OpenFOAM is needed."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from threadpoolctl import threadpool_limits

from phs.config import Config, load_config

threadpool_limits(1)  # same setting as the CLI

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(REPO / "configs" / "default.yaml")


def fast_overrides(raw: dict) -> dict:
    """Smaller experiment settings so the integration test runs in well under 2 min."""
    raw["pool"]["n_train"] = 40
    raw["pool"]["n_test"] = 20
    raw["gp"]["n_restarts"] = 0
    raw["e2"]["n_max"] = 20
    raw["e2"]["n_seeds"] = 2
    raw["e2"]["wilcoxon_at"] = [12, 16]
    raw["e3"]["sizes"] = [12, 24]
    raw["e3"]["n_seeds"] = 2
    raw["targets"]["e3_gate_n"] = 24
    raw["ensemble"]["n_members"] = 2
    raw["ensemble"]["max_epochs"] = 300
    raw["ensemble"]["patience"] = 50
    raw["e4"]["grid_n"] = 21
    raw["e5"]["n_base"] = 256
    raw["e5"]["n_bootstrap"] = 20
    raw["stretch"]["n_init"] = 4
    raw["stretch"]["n_iter"] = 2
    raw["stretch"]["n_candidates"] = 256
    raw["timing"]["n_eval"] = 100
    return raw


@pytest.fixture(scope="session")
def fast_cfg_path(tmp_path_factory) -> Path:
    raw = fast_overrides(yaml.safe_load((REPO / "configs" / "default.yaml").read_text()))
    p = tmp_path_factory.mktemp("cfg") / "fast.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


@pytest.fixture(scope="session")
def fast_cfg(fast_cfg_path) -> Config:
    return load_config(fast_cfg_path)
