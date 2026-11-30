"""Figures. One style, a colour-blind-safe categorical palette, PNG (200 dpi) and PDF.

Style and palette follow the author's ``pcm-bayescal`` project. Every figure
carries a footer stating that its data come from simulations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cc2"
CATEGORICAL = (BLUE, ORANGE, AQUA, YELLOW, PURPLE)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
STRATEGY_COLOR = {"random": MUTED, "maximin": BLUE, "uncertainty": ORANGE, "imse": AQUA}
STRATEGY_LABEL = {
    "random": "random",
    "maximin": "maximin (space-filling)",
    "uncertainty": "uncertainty sampling",
    "imse": "integrated variance (IMSE)",
}
AL_COLOR, PCM_COLOR, LID_COLOR = "#c9ccd1", "#f6e3b4", "#a9aeb6"
NOTE = "Simulation data: all values come from OpenFOAM 12 runs of the 2D unit cell."


def _plain_log(ax: Any, axis: str = "y") -> None:
    """Log axis with plain decimal tick labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(fmt)
    a.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(
    fig: plt.Figure, out: Path, name: str, dpi: int, note: str = NOTE, footer_y: float = -0.04
) -> list[Path]:
    """Add the provenance footer and write ``name``.png and ``name``.pdf into ``out``."""
    if note:
        fig.text(0.01, footer_y, note, fontsize=7, color=MUTED, ha="left", va="top")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- Figure 1


def fig_geometry(geo: Any, period: float, D: float, h: float, out: Path, dpi: int) -> list[Path]:
    """Unit-cell schematic with boundary conditions and dimensions (x stretched 3 times)."""
    sx, mm = 3.0, 1e3
    W, xf = geo.W * mm * sx, geo.xf * mm * sx
    yb, H, Ht = geo.yb * mm, geo.H * mm, geo.Ht * mm
    fig, (ax, axq) = plt.subplots(
        1, 2, figsize=(8.0, 5.2), gridspec_kw={"width_ratios": [1.4, 1.0], "wspace": 0.35}
    )
    ax.grid(False)
    ax.add_patch(Rectangle((0, 0), W, yb, fc=AL_COLOR, ec=INK, lw=0.8))
    ax.add_patch(Rectangle((0, yb), xf, H - yb, fc=AL_COLOR, ec=INK, lw=0.8))
    ax.add_patch(Rectangle((xf, yb), W - xf, H - yb, fc=PCM_COLOR, ec=INK, lw=0.8))
    ax.add_patch(Rectangle((0, H), W, Ht - H, fc=LID_COLOR, ec=INK, lw=0.8))
    ax.text((xf + W) / 2, (yb + H) / 2, "PCM\n(paraffin)", ha="center", va="center", fontsize=8)
    ax.text(W / 2, yb / 2, "base (Al)", ha="center", va="center", fontsize=7)
    arrow = {"arrowstyle": "-", "color": MUTED, "lw": 0.7}
    ax.annotate(
        "fin (Al)",
        (xf / 2, yb + 0.7 * (H - yb)),
        (W + 6, yb + 0.7 * (H - yb)),
        fontsize=7,
        va="center",
        arrowprops=arrow,
    )
    ax.annotate(
        "lid (Al)",
        (0.8 * W, (H + Ht) / 2),
        (W + 6, H - 1.0),
        fontsize=7,
        va="center",
        arrowprops=arrow,
    )
    for xx in np.linspace(0.15, 0.85, 5) * W:
        ax.annotate("", (xx, 0), (xx, -2.4), arrowprops={"arrowstyle": "->", "color": ORANGE})
    ax.text(W / 2, -3.0, "heat flux q(t)", ha="center", va="top", color=ORANGE, fontsize=8)
    for xx in np.linspace(0.15, 0.85, 5) * W:
        ax.annotate("", (xx, Ht + 2.4), (xx, Ht), arrowprops={"arrowstyle": "->", "color": BLUE})
    ax.text(
        W / 2,
        Ht + 2.8,
        f"convection to T_a, h = {h:g} W/(m² K)",
        ha="center",
        va="bottom",
        color=BLUE,
        fontsize=8,
    )
    for xx in (0.0, W):
        ax.plot([xx, xx], [0, Ht], color=AQUA, lw=2.2, ls="--")
    ax.text(
        -0.8,
        (yb + H) / 2,
        "symmetry: fin mid-plane",
        rotation=90,
        ha="right",
        va="center",
        color=AQUA,
        fontsize=7,
    )
    ax.text(
        W + 0.8,
        (yb + H) / 2 - 7,
        "symmetry: gap mid-plane",
        rotation=90,
        ha="left",
        va="center",
        color=AQUA,
        fontsize=7,
    )

    def dim(x0, y0, x1, y1, label, off=(0.0, 0.0), **kw):
        ax.annotate(
            "", (x0, y0), (x1, y1), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.7}
        )
        ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], label, fontsize=7, **kw)

    xd = -5.0
    dim(xd, 0, xd, yb, f"{yb:g} mm", (-0.4, 0), ha="right", va="center")
    dim(xd, yb, xd, H, f"{H - yb:g} mm", (-0.4, 0), ha="right", va="center")
    dim(xd, H, xd, Ht, f"{Ht - H:g} mm", (-0.4, 0.3), ha="right", va="bottom")
    dim(0, H - 6, xf, H - 6, "t_fin / 2", (0, 0.4), ha="center", va="bottom")
    dim(0, -6.5, W, -6.5, "W = pitch / 2", (0, -0.5), ha="center", va="top")
    ax.text(
        W / 2,
        -9.5,
        f"drawn for phi = {geo.phi:g}, pitch = {geo.pitch * mm:g} mm;\nx stretched 3 times",
        ha="center",
        va="top",
        fontsize=7,
        color=MUTED,
    )
    ax.set_xlim(-11, W + 16)
    ax.set_ylim(-12.5, Ht + 6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2D unit cell (aluminium base, fin and lid; paraffin)")

    t = np.linspace(0, 2 * period, 2000)
    qt = np.where((t % period) < D * period, 1.0, 0.0)
    axq.plot(t / 60.0, qt, color=ORANGE)
    axq.set_xlabel("time (min)")
    axq.set_ylabel("q(t) / q")
    axq.set_yticks([0, 1])
    axq.set_title(f"heater: period P = {period:g} s, on for D P")
    axq.annotate("", (0, 1.12), (D * period / 60, 1.12), arrowprops={"arrowstyle": "<->"})
    axq.text(D * period / 120, 1.16, f"D P (D = {D:g} shown)", ha="center", va="bottom", fontsize=7)
    axq.set_ylim(-0.1, 1.35)
    axq.set_box_aspect(0.8)
    return save(fig, out, "fig1_geometry", dpi, note="Schematic.")


# ---------------------------------------------------------------- Figure 2


def _cell_boxes(xy: np.ndarray, geo: Any, counts: Any) -> np.ndarray:
    """(n, 4, 2) corners in mm of the uniform-block cells whose centres are ``xy`` (m)."""
    x, y = xy[:, 0], xy[:, 1]
    eps = 1e-9
    dx = np.where(x < geo.xf - eps, geo.xf / counts.nx_fin, geo.gap_half / counts.nx_pcm)
    dy = np.select(
        [y < geo.yb - eps, y > geo.H + eps],
        [geo.yb / counts.ny_base, (geo.Ht - geo.H) / counts.ny_lid],
        default=(geo.H - geo.yb) / counts.ny_fin,
    )
    x0, x1, y0, y1 = x - dx / 2, x + dx / 2, y - dy / 2, y + dy / 2
    return 1e3 * np.stack(
        [np.column_stack(c) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], axis=1
    )


def fig_snapshots(snaps: list[dict[str, Any]], out: Path, dpi: int) -> list[Path]:
    """Temperature and liquid fraction at the final-cycle writes for two designs.

    Each entry of ``snaps`` holds: label, geo (CellGeometry), counts
    (MeshCounts), and the arrays of a snapshot ``.npz`` (phases, solid_xy,
    fluid_xy, T_solid, T_fluid, alpha).
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    n_t = len(snaps[0]["phases"])
    fig, axes = plt.subplots(
        len(snaps), 2 * n_t, figsize=(0.95 * 2 * n_t + 1.6, 3.9 * len(snaps)), squeeze=False
    )
    fig.subplots_adjust(wspace=0.08, hspace=0.25, right=0.86)
    Tmin = min(min(s["T_solid"].min(), s["T_fluid"].min()) for s in snaps)
    Tmax = max(max(s["T_solid"].max(), s["T_fluid"].max()) for s in snaps)
    tnorm, anorm = Normalize(Tmin, Tmax), Normalize(0.0, 1.0)
    tcmap = plt.get_cmap("inferno")
    acmap = LinearSegmentedColormap.from_list("melt", [PCM_COLOR, BLUE])
    for r, s in enumerate(snaps):
        g, c = s["geo"], s["counts"]
        bs, bf = _cell_boxes(s["solid_xy"], g, c), _cell_boxes(s["fluid_xy"], g, c)
        for k in range(n_t):
            axT, axA = axes[r, 2 * k], axes[r, 2 * k + 1]
            for boxes, vals in ((bs, s["T_solid"][k]), (bf, s["T_fluid"][k])):
                axT.add_collection(
                    PolyCollection(boxes, facecolors=tcmap(tnorm(vals)), edgecolors="none")
                )
            axA.add_collection(PolyCollection(bs, facecolors=AL_COLOR, edgecolors="none"))
            axA.add_collection(
                PolyCollection(bf, facecolors=acmap(anorm(s["alpha"][k])), edgecolors="none")
            )
            for ax in (axT, axA):
                ax.set_aspect("equal")
                ax.set_xlim(0, g.W * 1e3)
                ax.set_ylim(0, g.Ht * 1e3)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
            axT.set_title(f"T\nt/P = {s['phases'][k]:.2f}", fontsize=7, fontweight="normal")
            axA.set_title(f"f_l\nt/P = {s['phases'][k]:.2f}", fontsize=7, fontweight="normal")
        axes[r, 0].set_ylabel(s["label"], fontsize=8)
    caxT = fig.add_axes((0.88, 0.55, 0.015, 0.33))
    caxA = fig.add_axes((0.88, 0.12, 0.015, 0.33))
    fig.colorbar(plt.cm.ScalarMappable(tnorm, tcmap), cax=caxT, label="T (°C)")
    fig.colorbar(plt.cm.ScalarMappable(anorm, acmap), cax=caxA, label="liquid fraction (-)")
    fig.suptitle(
        "Final cycle, q = 80 kW/m², D = 0.5 (heater on for t/P < 0.5); grey: aluminium",
        fontsize=8.5,
        y=0.99,
    )
    return save(fig, out, "fig2_snapshots", dpi, footer_y=0.03)


# ---------------------------------------------------------------- Figure 3


def fig_base_temperature(e0: dict[str, Any], D: float, out: Path, dpi: int) -> list[Path]:
    """Final-cycle base temperature with and without latent heat; the marked T_peak
    and T_swing are the reported values (extrema of the native samples)."""
    s = e0["latent_sanity"]
    ph = np.array(s["phase"])
    Tp, T0 = np.array(s["T_base_pcm"]), np.array(s["T_base_no_latent"])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.axvspan(0, D, color=YELLOW, alpha=0.12, lw=0, label="heater on")
    ax.plot(ph, T0, color=MUTED, ls="--", label="latent heat negligible (L = 0 check)")
    ax.plot(ph, Tp, color=ORANGE, label="with PCM latent heat")
    rows = (
        (s["T_peak_no_latent_C"], s["T_swing_no_latent_K"], MUTED, 0.60, "L = 0"),
        (s["T_peak_pcm_C"], s["T_swing_pcm_K"], ORANGE, 0.53, "PCM"),
    )
    for peak, swing, c, xa, lab in rows:
        ax.annotate(
            "", (xa, peak - swing), (xa, peak), arrowprops={"arrowstyle": "<->", "color": c}
        )
        ax.plot([D - 0.01, xa], [peak, peak], color=c, lw=0.6, ls=":")
        ax.text(
            xa + 0.012,
            peak - 0.5 * swing + (3 if lab == "L = 0" else -3),
            f"{lab}: T_peak {peak:.1f} °C\nT_swing {swing:.1f} K",
            color=c,
            fontsize=7,
            va="center",
        )
    ax2 = ax.twinx()
    ax2.plot(ph, s["fl_pcm"], color=BLUE, lw=1.0, alpha=0.8)
    ax2.set_ylabel("PCM liquid fraction (-), with PCM", color=BLUE)
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_xlabel("phase t/P in the final cycle (-)")
    ax.set_ylabel("base-average temperature (°C)")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0.0, 0.0))
    ax.set_title("Base temperature over the final cycle, mid-range design")
    return save(fig, out, "fig3_base_temperature", dpi)


# ---------------------------------------------------------------- Figure 4


def fig_verification(e0: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
    fig.subplots_adjust(wspace=0.45)
    st = e0["stefan"]
    ax = axes[0]
    ax.plot(
        np.array(st["series_t_s"]) / 60,
        np.array(st["series_exact_m"]) * 1e3,
        color=INK,
        label="Neumann (exact)",
    )
    ax.plot(
        np.array(st["series_t_s"]) / 60,
        np.array(st["series_front_m"]) * 1e3,
        color=ORANGE,
        ls="--",
        label="OpenFOAM",
    )
    for t, f, e in zip(st["check_times_s"], st["front_cfd_m"], st["rel_error"], strict=True):
        ax.plot(t / 60, f * 1e3, "o", color=ORANGE, ms=4)
        ax.text(t / 60, f * 1e3 - 1.2, f"{100 * e:+.2f}%", ha="center", va="top", fontsize=7)
    ax.set_xlabel("time (min)")
    ax.set_ylabel("melt front position (mm)")
    ax.set_title("(a) 1D Stefan problem")
    ax.legend(loc="upper left")

    ax = axes[1]
    mt = e0["mesh_time"]
    meshes = ["coarse", "medium", "fine"]
    tol = mt["tolerance_T_peak_K"]
    prod = mt["production"]
    ref = mt["table"][f"{prod['mesh']}/{prod['time']}"]["T_peak_mean"]
    ax.axhspan(ref - tol, ref + tol, color=AQUA, alpha=0.12, lw=0, label=f"production ± {tol:g} K")
    markers = {"large": ("s", BLUE), "small": ("o", ORANGE), "smaller": ("^", PURPLE)}
    for t, (mk, c) in markers.items():
        rows = [(i, mt["table"].get(f"{m}/{t}")) for i, m in enumerate(meshes)]
        rows = [(i, r) for i, r in rows if r is not None and r["ok"]]
        if not rows:
            continue
        xs = np.array([i for i, _ in rows]) + {"large": -0.08, "small": 0.0, "smaller": 0.08}[t]
        ax.errorbar(
            xs,
            [r["T_peak_mean"] for _, r in rows],
            [r["T_peak_sd"] for _, r in rows],
            fmt=mk + "-",
            color=c,
            ms=4,
            capsize=2,
            lw=1,
            label=f"{t} time step",
        )
    ax.set_xticks(range(len(meshes)))
    ax.set_xticklabels(meshes)
    ax.set_xlabel("mesh")
    ax.set_ylabel(f"T_peak, mean of last {mt['averaged_last']} cycles (°C)")
    ax.set_title(f"(b) mesh and time step (chosen: {prod['mesh']}, {prod['time']})")
    ax.legend(loc="lower left", fontsize=6.5)

    ax = axes[2]
    en = e0["energy"]
    vals = [en["q_in_J"], en["q_out_J"], en["de_stored_J"]]
    ax.bar([0, 1, 2], vals, color=[ORANGE, BLUE, MUTED])
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["heat in\n(base)", "heat out\n(lid)", "stored\nchange"])
    ax.set_ylabel("energy over final cycle (J per mm depth)")
    ax.set_title(f"(c) cycle energy balance: {100 * en['rel_in_out']:+.2f}%")
    return save(fig, out, "fig4_verification", dpi, footer_y=-0.08)


# ---------------------------------------------------------------- Figure 5


def fig_learning_curves(e2: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    sizes = np.array(e2["sizes"])
    outs = e2["outputs"]
    fig, axes = plt.subplots(1, len(outs), figsize=(10.5, 3.9))
    fig.subplots_adjust(wspace=0.28)
    for j, o in enumerate(outs):
        ax = axes[j]
        for s, d in e2["strategies"].items():
            c = STRATEGY_COLOR.get(s, INK)
            ax.fill_between(sizes, d["q25"][o], d["q75"][o], color=c, alpha=0.15, lw=0)
            lab = STRATEGY_LABEL.get(s, s)
            if j == 0:
                n = d["n_to_target_median"]
                lab += f" (N = {n:.0f})" if np.isfinite(n) else " (target not reached)"
            ax.plot(sizes, d["median"][o], color=c, label=lab)
        ax.set_yscale("log")
        _plain_log(ax)
        ax.set_xlabel("training runs N")
        unit = "K"
        ax.set_ylabel(f"test RMSE of {o} ({unit})")
        ax.set_title(f"{o}: median and interquartile range, {e2['n_seeds']} seeds")
        if j == 0:
            ax.axhline(e2["target_rmse"], color=INK, ls=":", lw=1)
            ax.text(
                sizes[-1],
                e2["target_rmse"] * 1.05,
                f"target {e2['target_rmse']:.2f} K (2% of test range)",
                ha="right",
                va="bottom",
                fontsize=7,
            )
            for s, d in e2["strategies"].items():
                n = d["n_to_target_median"]
                if np.isfinite(n):
                    ax.plot(n, e2["target_rmse"], "v", color=STRATEGY_COLOR.get(s, INK), ms=6)
            ax.legend(loc="upper right", fontsize=7, title="median N to target", title_fontsize=7)
    return save(fig, out, "fig5_learning_curves", dpi, footer_y=-0.06)


# ---------------------------------------------------------------- Figure 6


def fig_gp_vs_ensemble(
    e3: dict[str, Any], targets_cov: list[float], out: Path, dpi: int
) -> list[Path]:
    sizes = np.array(e3["sizes"])
    outs = e3["outputs"]
    fig, axes = plt.subplots(2, len(outs), figsize=(9.0, 6.0), sharex=True)
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    for j, o in enumerate(outs):
        for model, c, lab in (
            ("gp", BLUE, "Gaussian process"),
            ("ensemble", ORANGE, "deep ensemble (5 MLPs)"),
        ):
            for i, metric in enumerate(("rmse", "coverage")):
                d = e3[model][o][metric]
                ax = axes[i, j]
                ax.fill_between(sizes, d["q25"], d["q75"], color=c, alpha=0.15, lw=0)
                ax.plot(sizes, d["median"], "o-", color=c, ms=3.5, label=lab)
        axes[0, j].set_yscale("log")
        _plain_log(axes[0, j])
        axes[0, j].set_ylabel(f"test RMSE of {o} (K)")
        axes[0, j].set_title(o)
        ax = axes[1, j]
        ax.axhline(e3["level"], color=INK, ls=":", lw=1)
        ax.axhspan(*targets_cov, color=AQUA, alpha=0.1, lw=0)
        ax.set_ylabel(f"coverage of {100 * e3['level']:.0f}% interval")
        ax.set_xlabel("training runs N (maximin design)")
        ax.set_ylim(0.6, 1.02)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
    axes[0, 0].legend(loc="upper right")
    axes[1, 0].text(
        sizes[0], targets_cov[0] - 0.03, "GP gate band (N = 64)", fontsize=7, va="top", color=MUTED
    )
    return save(fig, out, "fig6_gp_vs_ensemble", dpi)


# ---------------------------------------------------------------- Figure 7


def fig_design_maps(
    e4: dict[str, Any], maps: dict[str, np.ndarray], out: Path, dpi: int
) -> list[Path]:
    cases = e4["cases"]
    fig, axes = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 3.6), sharey=True)
    phi, pitch = maps["phi"], maps["pitch"] * 1e3
    allv = np.concatenate([maps[f"mean_D{c['D']}"].ravel() for c in cases])
    for ax, c in zip(np.atleast_1d(axes), cases, strict=True):
        M = maps[f"mean_D{c['D']}"]
        cs = ax.contourf(phi, pitch, M.T, levels=20, cmap="viridis")
        ax.contour(phi, pitch, M.T, levels=10, colors="white", linewidths=0.4, alpha=0.6)
        xo, xr = c["x_opt"], c["x_ref"]
        ax.plot(
            xo[0],
            xo[1] * 1e3,
            "*",
            color=ORANGE,
            ms=15,
            mec="white",
            label="GP optimum",
            clip_on=False,
            zorder=5,
        )
        ax.plot(xr[0], xr[1] * 1e3, "o", color="white", ms=7, mec=INK, label="reference", zorder=5)
        txt = f"GP {c['gp_T_peak_opt']:.1f} ± {1.96 * c['gp_sd_opt']:.1f} °C"
        if "cfd_T_peak_opt" in c:
            txt += f"\nCFD {c['cfd_T_peak_opt']:.1f} °C\nref CFD {c['cfd_T_peak_ref']:.1f} °C"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7, color="white")
        ax.set_title(f"D = {c['D']:g}, q = {c['q'] / 1e3:g} kW/m²")
        ax.set_xlabel("PCM volume fraction phi (-)")
        ax.grid(False)
        fig.colorbar(cs, ax=ax, shrink=0.85, label="GP mean T_peak (°C)")
    np.atleast_1d(axes)[0].set_ylabel("fin pitch (mm)")
    np.atleast_1d(axes)[0].legend(loc="lower right", fontsize=7, framealpha=0.8)
    del allv
    return save(fig, out, "fig7_design_maps", dpi, footer_y=-0.06)


def fig_phi_tradeoff(e4: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """GP T_peak and melt amplitude against phi at the smallest pitch, with CFD checks."""
    sl = e4["loads"]["phi_slices"]
    phi = np.array(sl["phi"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.3))
    fig.subplots_adjust(wspace=0.3)
    for (D, d), c in zip(sl["by_D"].items(), (BLUE, AQUA, ORANGE), strict=False):
        a1.plot(phi, d["T_peak"], color=c, label=f"D = {float(D):g}")
        a2.plot(phi, d["fl_amp"], color=c, label=f"D = {float(D):g}")
        case = next(k for k in e4["cases"] if abs(k["D"] - float(D)) < 1e-12)
        if "cfd_T_peak_opt" in case:
            a1.plot(case["x_opt"][0], case["cfd_T_peak_opt"], "o", color=c, mec=INK, ms=5)
            a2.plot(case["x_opt"][0], case["cfd_fl_amp_opt"], "o", color=c, mec=INK, ms=5)
    a1.set_xlabel("PCM volume fraction phi (-)")
    a1.set_ylabel("T_peak (°C)")
    a1.set_title(f"GP T_peak at pitch {1e3 * sl['pitch']:g} mm")
    a2.set_xlabel("PCM volume fraction phi (-)")
    a2.set_ylabel("liquid-fraction amplitude fl_amp (-)")
    a2.set_ylim(0, 1.05)
    a2.set_title("GP melt amplitude over the final cycle")
    a1.legend(title="q = 80 kW/m²; dots: CFD at optimum", title_fontsize=7)
    return save(fig, out, "fig7b_phi_tradeoff", dpi, footer_y=-0.08)


# ---------------------------------------------------------------- Figure 8


def fig_sensitivity(e5: dict[str, Any], labels: dict[str, str], out: Path, dpi: int) -> list[Path]:
    outs = [o for o in ("T_peak", "T_swing") if o in e5]
    fig, axes = plt.subplots(1, len(outs), figsize=(8.4, 3.2), sharey=True)
    for ax, o in zip(np.atleast_1d(axes), outs, strict=True):
        d = e5[o]
        x = np.arange(len(d["names"]))
        ax.bar(
            x - 0.18,
            d["S1"],
            0.36,
            yerr=d["S1_conf"],
            color=BLUE,
            label="first order S1",
            error_kw={"lw": 0.8},
        )
        ax.bar(
            x + 0.18,
            d["ST"],
            0.36,
            yerr=d["ST_conf"],
            color=ORANGE,
            label="total ST",
            error_kw={"lw": 0.8},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(n, n) for n in d["names"]])
        ax.set_title(f"Sobol indices of {o}")
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("index (-)")
    np.atleast_1d(axes)[0].legend()
    return save(fig, out, "fig8_sensitivity", dpi, footer_y=-0.06)


# ---------------------------------------------------------------- Figure 9 (stretch)


def fig_bo(bo: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    hist = bo["history"]
    y = np.array([h["T_peak"] for h in hist])
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    n = np.arange(1, len(y) + 1)
    n_init = sum(1 for h in hist if h["iter"] < 0)
    ax.plot(n[:n_init], y[:n_init], "o", color=MUTED, ms=4, label="initial Sobol runs")
    ax.plot(n[n_init:], y[n_init:], "o", color=BLUE, ms=4, label="EI queries")
    ax.plot(n, np.minimum.accumulate(y), color=ORANGE, label="best so far")
    if "pool_opt_cfd_T_peak" in bo:
        ax.axhline(
            bo["pool_opt_cfd_T_peak"],
            color=INK,
            ls=":",
            lw=1,
            label="pool-based optimum (CFD check)",
        )
    ax.set_xlabel("fresh CFD runs")
    ax.set_ylabel("T_peak (°C)")
    ax.set_title(f"Sequential Bayesian optimisation, D = {bo['D']:g}")
    ax.legend(fontsize=7)
    return save(fig, out, "fig9_bayesian_optimisation", dpi, footer_y=-0.08)
