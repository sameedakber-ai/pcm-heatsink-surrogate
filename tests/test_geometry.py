import pytest

from phs.geometry import GeometryError, block_mesh_context, cell_geometry, mesh_counts


def test_dimensions(cfg):
    g = cell_geometry(0.7, 0.008, cfg.geometry)
    assert g.t_fin == pytest.approx(0.3 * 0.008)
    assert g.W == pytest.approx(0.004)
    assert g.xf == pytest.approx(0.0012)
    assert g.gap_half == pytest.approx(0.0028)
    assert g.gap_half + g.xf == pytest.approx(g.W)
    assert g.H == pytest.approx(0.028)
    # the PCM fraction of the finned region is phi
    assert g.gap_half / g.W == pytest.approx(0.7)


@pytest.mark.parametrize("phi", [0.5, 0.9])
@pytest.mark.parametrize("pitch", [0.004, 0.012])
def test_box_corners_are_buildable(cfg, phi, pitch):
    g = cell_geometry(phi, pitch, cfg.geometry)
    for level in cfg.mesh.levels.values():
        c = mesh_counts(g, level, cfg.mesh)
        assert c.nx_fin >= cfg.mesh.min_cells_fin
        assert c.nx_pcm >= cfg.mesh.min_cells_gap
        assert c.ny_base >= cfg.mesh.min_cells_base
        assert c.n_fluid > 0 and c.n_solid > 0


@pytest.mark.parametrize(
    "phi,pitch", [(0.0, 0.008), (1.0, 0.008), (1.2, 0.008), (0.7, 0.0), (0.7, -0.001)]
)
def test_invalid_designs_rejected(cfg, phi, pitch):
    with pytest.raises(GeometryError):
        cell_geometry(phi, pitch, cfg.geometry)


def test_too_thin_fin_rejected(cfg):
    with pytest.raises(GeometryError, match="fin"):
        cell_geometry(0.99, 0.004, cfg.geometry)


def test_too_narrow_gap_rejected(cfg):
    with pytest.raises(GeometryError, match="gap"):
        cell_geometry(0.1, 0.004, cfg.geometry)


def test_mesh_refinement_ratio(cfg):
    g = cell_geometry(0.7, 0.008, cfg.geometry)
    c = {k: mesh_counts(g, lv, cfg.mesh) for k, lv in cfg.mesh.levels.items()}
    assert c["medium"].ny_fin / c["coarse"].ny_fin == pytest.approx(1.5, rel=0.05)
    assert c["fine"].ny_fin / c["medium"].ny_fin == pytest.approx(1.5, rel=0.05)
    ctx = block_mesh_context(g, c["medium"], cfg.geometry.depth)
    assert ctx["W"] > ctx["xf"] > 0
