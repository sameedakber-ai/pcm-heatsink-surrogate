import dataclasses

import pytest
import yaml

from phs.config import Config, _build, load_config, validate

from .conftest import REPO


def test_default_config_loads(cfg):
    assert cfg.param_names == ["phi", "pitch", "q", "D"]
    assert cfg.bounds.shape == (4, 2)
    assert cfg.mesh.production in cfg.mesh.levels


def test_unknown_key_rejected(tmp_path):
    raw = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    raw["load"]["typo"] = 1.0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(KeyError, match="typo"):
        load_config(p)


def test_invalid_bounds_rejected(cfg):
    params = [dataclasses.replace(p) for p in cfg.parameters]
    params[0] = dataclasses.replace(params[0], low=0.9, high=0.5)
    with pytest.raises(ValueError, match="high must exceed low"):
        validate(dataclasses.replace(cfg, parameters=params))


def test_build_type_checks():
    with pytest.raises(TypeError):
        _build(float, "abc", "x")
    assert isinstance(Config, type)
