"""Typed configuration loaded from YAML.

Every number used by the pipeline is defined in ``configs/default.yaml`` and
reaches the code through the dataclasses below. Unknown or missing keys raise
an error so that a typo in the YAML cannot silently fall back to a default.
Adapted from the loader of the author's ``pcm-bayescal`` project.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

KELVIN_OFFSET = 273.15  # physical constant, K
PARAM_NAMES = ("phi", "pitch", "q", "D")


@dataclass(frozen=True)
class OpenFOAMConfig:
    bashrc: str
    expected_version: str
    n_workers: int
    max_retries: int
    timeout_s: float
    stale_after_s: float
    poll_s: float


@dataclass(frozen=True)
class PCMConfig:
    T_melt_C: float
    latent_heat: float
    conductivity: float
    density: float
    cp: float
    viscosity: float
    beta: float
    mol_weight: float

    @property
    def prandtl(self) -> float:
        """Prandtl number mu*cp/k (dimensionless)."""
        return self.viscosity * self.cp / self.conductivity

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k/(rho*cp) in m^2/s."""
        return self.conductivity / (self.density * self.cp)


@dataclass(frozen=True)
class SolidConfig:
    conductivity: float
    density: float
    cp: float


@dataclass(frozen=True)
class PhaseChangeConfig:
    mushy_range: float
    Cu: float
    q: float
    relax: float
    latent_off_value: float


@dataclass(frozen=True)
class GeometryConfig:
    base_thickness: float
    fin_height: float
    lid_thickness: float
    depth: float
    min_fin_half_thickness: float
    min_gap_half_width: float


@dataclass(frozen=True)
class LoadConfig:
    period: float
    h_top: float
    T_ambient_C: float
    T_init_C: float


@dataclass(frozen=True)
class ParameterConfig:
    name: str
    label: str
    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low


@dataclass(frozen=True)
class MeshLevel:
    dx: float
    dy: float


@dataclass(frozen=True)
class MeshConfig:
    levels: dict[str, MeshLevel]
    production: str
    min_cells_fin: int
    min_cells_gap: int
    min_cells_base: int
    min_cells_lid: int


@dataclass(frozen=True)
class TimeLevel:
    max_delta_t: float
    max_courant: float


@dataclass(frozen=True)
class TimeConfig:
    levels: dict[str, TimeLevel]
    production: str
    initial_delta_t: float
    max_di: float
    n_outer: int


@dataclass(frozen=True)
class PeriodicConfig:
    tolerance_K: float
    max_cycles: int
    min_cycles: int
    writes_per_cycle: int
    n_phase: int
    phase_change_min_amp: float


@dataclass(frozen=True)
class StefanConfig:
    length: float
    n_cells: int
    thickness: float
    mushy_range: float
    T_init_C: float
    T_wall_C: float
    end_time: float
    check_times: list[float]
    max_delta_t: float


@dataclass(frozen=True)
class VerificationConfig:
    mid_point: list[float]
    runtime_budget_s: float
    mesh_cycles: int
    mesh_average_last: int
    study_times: list[str]
    extra_settings: list[list[str]]


@dataclass(frozen=True)
class PoolSize:
    n_train: int
    n_test: int


@dataclass(frozen=True)
class PoolConfig:
    n_train: int
    seed_train: int
    n_test: int
    seed_test: int
    downscaled: PoolSize
    use_downscaled: bool
    campaign_budget_h: float

    @property
    def sizes(self) -> PoolSize:
        """Training-pool and test sizes in use."""
        return self.downscaled if self.use_downscaled else PoolSize(self.n_train, self.n_test)


@dataclass(frozen=True)
class GPConfig:
    nu: float
    length_scale_bounds: list[float]
    noise_level_bounds: list[float]
    constant_bounds: list[float]
    n_restarts: int
    seed: int


@dataclass(frozen=True)
class EnsembleConfig:
    n_members: int
    hidden: list[int]
    val_fraction: float
    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int
    min_variance: float
    seed: int


@dataclass(frozen=True)
class E2Config:
    outputs: list[str]
    strategies: list[str]
    n_init: int
    n_max: int
    n_seeds: int
    refit_every: int
    wilcoxon_at: list[int]
    seed: int


@dataclass(frozen=True)
class E3Config:
    sizes: list[int]
    n_seeds: int
    coverage_level: float
    seed: int


@dataclass(frozen=True)
class E4Config:
    q: float
    duties: list[float]
    reference: list[float]
    grid_n: int
    interval_level: float


@dataclass(frozen=True)
class E5Config:
    n_base: int
    n_bootstrap: int
    seed: int


@dataclass(frozen=True)
class StretchConfig:
    enabled: bool
    D: float
    n_init: int
    n_iter: int
    n_candidates: int
    min_separation: float
    seed: int


@dataclass(frozen=True)
class SnapshotConfig:
    designs: list[list[float]]


@dataclass(frozen=True)
class TimingConfig:
    n_eval: int


@dataclass(frozen=True)
class PlottingConfig:
    dpi: int


@dataclass(frozen=True)
class TargetsConfig:
    stefan_front_rel: float
    mesh_T_peak_K: float
    mesh_T_swing_rel: float
    energy_rel: float
    corner_no_phase_change_max: float
    pool_success_min: float
    e2_target_rel_rmse: float
    e3_gp_coverage: list[float]
    e3_gate_n: int
    e4_abs_K: float


@dataclass(frozen=True)
class Config:
    openfoam: OpenFOAMConfig
    pcm: PCMConfig
    fin: SolidConfig
    phase_change: PhaseChangeConfig
    gravity: float
    geometry: GeometryConfig
    load: LoadConfig
    parameters: list[ParameterConfig]
    mesh: MeshConfig
    time: TimeConfig
    periodic: PeriodicConfig
    stefan: StefanConfig
    verification: VerificationConfig
    pool: PoolConfig
    gp: GPConfig
    ensemble: EnsembleConfig
    e2: E2Config
    e3: E3Config
    e4: E4Config
    e5: E5Config
    stretch: StretchConfig
    snapshots: SnapshotConfig
    timing: TimingConfig
    plotting: PlottingConfig
    targets: TargetsConfig
    source: str = field(default="", compare=False)

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def bounds(self) -> np.ndarray:
        """(4, 2) array of [low, high] per input, in SI units."""
        return np.array([[p.low, p.high] for p in self.parameters])


def _build(tp: Any, value: Any, path: str) -> Any:
    """Recursively convert plain YAML data into the annotated type ``tp``."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        fields_ = {f.name: f for f in dataclasses.fields(tp) if f.init and f.name != "source"}
        unknown = set(value) - set(fields_)
        if unknown:
            raise KeyError(f"{path}: unknown keys {sorted(unknown)}")
        missing = [n for n in fields_ if n not in value]
        if missing:
            raise KeyError(f"{path}: missing keys {missing}")
        return tp(**{n: _build(hints[n], value[n], f"{path}.{n}") for n in fields_})
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected a list")
        return [_build(item_tp, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        _, val_tp = typing.get_args(tp)
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping")
        return {str(k): _build(val_tp, v, f"{path}.{k}") for k, v in value.items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path}: expected true/false, got {value!r}")
        return value
    if tp is str:
        return str(value)
    return value


def validate(cfg: Config) -> None:
    """Raise ValueError if the configuration is physically or logically inconsistent."""
    errors: list[str] = []
    if tuple(cfg.param_names) != PARAM_NAMES:
        errors.append(f"parameters must be {PARAM_NAMES} in this order")
    for p in cfg.parameters:
        if not p.high > p.low:
            errors.append(f"parameter {p.name}: high must exceed low")
    lo = {p.name: p.low for p in cfg.parameters}
    hi = {p.name: p.high for p in cfg.parameters}
    if lo.get("phi", 0) <= 0 or hi.get("phi", 1) >= 1:
        errors.append("phi must lie strictly inside (0, 1)")
    if lo.get("D", 0) <= 0 or hi.get("D", 1) >= 1:
        errors.append("D must lie strictly inside (0, 1)")
    if cfg.mesh.production not in cfg.mesh.levels:
        errors.append("mesh.production must be one of mesh.levels")
    if cfg.time.production not in cfg.time.levels:
        errors.append("time.production must be one of time.levels")
    if cfg.periodic.min_cycles < 2 or cfg.periodic.max_cycles < cfg.periodic.min_cycles:
        errors.append("periodic: need 2 <= min_cycles <= max_cycles")
    if sorted(cfg.stefan.check_times) != cfg.stefan.check_times:
        errors.append("stefan.check_times must be increasing")
    if cfg.stefan.check_times and cfg.stefan.check_times[-1] > cfg.stefan.end_time:
        errors.append("stefan.check_times must not exceed stefan.end_time")
    lo_cov, hi_cov = cfg.targets.e3_gp_coverage
    if not 0 < lo_cov < hi_cov < 1:
        errors.append("targets.e3_gp_coverage must be 0 < low < high < 1")
    if cfg.targets.e3_gate_n not in cfg.e3.sizes:
        errors.append("targets.e3_gate_n must be one of e3.sizes")
    v = cfg.verification
    for t in v.study_times:
        if t not in cfg.time.levels:
            errors.append(f"verification.study_times: unknown time level {t}")
    for pair in v.extra_settings:
        if len(pair) != 2 or pair[0] not in cfg.mesh.levels or pair[1] not in cfg.time.levels:
            errors.append(f"verification.extra_settings: bad entry {pair}")
    if not 1 <= v.mesh_average_last <= v.mesh_cycles:
        errors.append("verification: need 1 <= mesh_average_last <= mesh_cycles")
    if cfg.e2.n_init < 2:
        errors.append("e2.n_init must be at least 2")
    for d in [*cfg.snapshots.designs, cfg.verification.mid_point]:
        if len(d) != len(PARAM_NAMES):
            errors.append(f"design point {d} must have {len(PARAM_NAMES)} entries")
    if errors:
        raise ValueError("invalid configuration:\n  " + "\n  ".join(errors))


def load_config(path: str | Path) -> Config:
    """Load, type-check and validate a YAML configuration file."""
    path = Path(path)
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(Config, raw, "config")
    cfg = dataclasses.replace(cfg, source=str(path))
    validate(cfg)
    return cfg


def to_dict(obj: Any) -> Any:
    """Convert a (nested) config dataclass back to plain Python data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.compare}
    if isinstance(obj, list | tuple):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
