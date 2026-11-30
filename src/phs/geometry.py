"""Unit-cell geometry and mesh sizing (pure functions).

The 2D cell spans x from the fin mid-plane (x = 0) to the mid-plane of the PCM
gap (x = W = pitch / 2), and y from the heated base bottom (y = 0) to the top of
the lid (y = Ht). The finned region lies between the base (thickness yb) and the
lid (H < y < Ht, H = yb + fin height). The fin occupies 0 < x < t_fin / 2; the
PCM fills the rest of the finned region. Base, fin and lid are aluminium.
"""

from __future__ import annotations

from dataclasses import dataclass

from phs.config import GeometryConfig, MeshConfig, MeshLevel


class GeometryError(ValueError):
    """The requested design cannot be built."""


@dataclass(frozen=True)
class CellGeometry:
    """Dimensions of one unit cell, all in m.

    Attributes:
        phi: PCM volume fraction of the finned region (-).
        pitch: fin pitch.
        t_fin: fin thickness, (1 - phi) * pitch.
        W: cell width, pitch / 2.
        xf: fin half-thickness, t_fin / 2.
        gap_half: PCM half-gap, W - xf = phi * pitch / 2.
        yb: base thickness.
        H: top of the finned region, yb + fin height.
        Ht: top of the lid, H + lid thickness.
    """

    phi: float
    pitch: float
    t_fin: float
    W: float
    xf: float
    gap_half: float
    yb: float
    H: float
    Ht: float

    @property
    def fin_height(self) -> float:
        return self.H - self.yb

    @property
    def pcm_area(self) -> float:
        """PCM cross-section of the cell, m^2."""
        return self.gap_half * self.fin_height

    @property
    def solid_area(self) -> float:
        """Aluminium cross-section of the cell (base, half fin and lid), m^2."""
        return self.W * (self.yb + self.Ht - self.H) + self.xf * self.fin_height


def cell_geometry(phi: float, pitch: float, g: GeometryConfig) -> CellGeometry:
    """Map (phi, pitch) to cell dimensions.

    Raises GeometryError if phi is not in (0, 1), the pitch is not positive, or
    the fin or the PCM gap is thinner than the configured minimum.
    """
    if not 0.0 < phi < 1.0:
        raise GeometryError(f"phi must be in (0, 1), got {phi}")
    if not pitch > 0.0:
        raise GeometryError(f"pitch must be positive, got {pitch}")
    t_fin = (1.0 - phi) * pitch
    W = 0.5 * pitch
    xf = 0.5 * t_fin
    gap_half = W - xf
    if xf < g.min_fin_half_thickness:
        raise GeometryError(f"fin half-thickness {xf:.3e} m below {g.min_fin_half_thickness} m")
    if gap_half < g.min_gap_half_width:
        raise GeometryError(f"PCM half-gap {gap_half:.3e} m below {g.min_gap_half_width} m")
    return CellGeometry(
        phi=phi,
        pitch=pitch,
        t_fin=t_fin,
        W=W,
        xf=xf,
        gap_half=gap_half,
        yb=g.base_thickness,
        H=g.base_thickness + g.fin_height,
        Ht=g.base_thickness + g.fin_height + g.lid_thickness,
    )


@dataclass(frozen=True)
class MeshCounts:
    """Cells per block edge: fin half-thickness, PCM half-gap, base, fin height, lid."""

    nx_fin: int
    nx_pcm: int
    ny_base: int
    ny_fin: int
    ny_lid: int

    @property
    def n_solid(self) -> int:
        nx = self.nx_fin + self.nx_pcm
        return nx * (self.ny_base + self.ny_lid) + self.nx_fin * self.ny_fin

    @property
    def n_fluid(self) -> int:
        return self.nx_pcm * self.ny_fin


def mesh_counts(geo: CellGeometry, level: MeshLevel, m: MeshConfig) -> MeshCounts:
    """Uniform-cell counts for a target cell size, respecting the configured minima."""
    return MeshCounts(
        nx_fin=max(m.min_cells_fin, round(geo.xf / level.dx)),
        nx_pcm=max(m.min_cells_gap, round(geo.gap_half / level.dx)),
        ny_base=max(m.min_cells_base, round(geo.yb / level.dy)),
        ny_fin=max(1, round(geo.fin_height / level.dy)),
        ny_lid=max(m.min_cells_lid, round((geo.Ht - geo.H) / level.dy)),
    )


def block_mesh_context(geo: CellGeometry, counts: MeshCounts, depth: float) -> dict[str, float]:
    """Template values for ``system/blockMeshDict`` (m and cell counts)."""
    return {
        "W": geo.W,
        "xf": geo.xf,
        "yb": geo.yb,
        "H": geo.H,
        "Ht": geo.Ht,
        "dz": depth,
        "nx_fin": counts.nx_fin,
        "nx_pcm": counts.nx_pcm,
        "ny_base": counts.ny_base,
        "ny_fin": counts.ny_fin,
        "ny_lid": counts.ny_lid,
    }
