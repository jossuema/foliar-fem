"""Poster/README versions of paper figures 1, 5 and 6.

Same data as paper/scripts/figs.py (imported from there, nothing re-typed), redrawn for
the poster:
  * drawn at the size they are placed at, so font sizes are real poster points;
  * Arial, regular weight, no bold;
  * no free text or arrows inside the axes: every series is named in a legend that
    sits outside the plotting area, and the key numbers go into the legend labels.

Placed widths (poster.tex): fig1 in column 1 (34 cm column), figs 5 and 6 at the full
inner width of columns 2-3 (432 mm).

The paper figures in paper/fig/ are unchanged (they are what the submitted PDF shows);
these restyled versions are used by the README and the posters.

Run from the repo root:  python3 docs/figs_poster.py            (README figure only)
                         python3 docs/figs_poster.py --all      (figures 1, 5 and 6)
  -> docs/img/pfig5_selfconv.png (+ .pdf), and pfig1/pfig6 with --all
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "scripts"))
import figs as F  # noqa: E402  (sets matplotlib Agg + paper rcParams; overridden below)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = ROOT / "docs" / "img"
MM = 1 / 25.4
INK, GRID = "#1A1A1A", "#D9D9D9"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"],
    "font.weight": "normal", "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial",
    "font.size": 26, "axes.labelsize": 27, "axes.titlesize": 28,
    "xtick.labelsize": 25, "ytick.labelsize": 25, "legend.fontsize": 25,
    "axes.titleweight": "normal", "axes.labelweight": "normal",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": INK, "axes.linewidth": 1.6,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 7, "ytick.major.size": 7,
    "lines.linewidth": 3.0, "lines.markersize": 11,
    "grid.color": GRID, "grid.linewidth": 1.0,
    "legend.frameon": False, "legend.handlelength": 2.6,
    "legend.columnspacing": 1.6, "legend.labelspacing": 0.45,
    "axes.unicode_minus": True,
    "savefig.bbox": None, "pdf.fonttype": 42,
})


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _save(fig, stem):
    path = OUT / (stem + ".pdf")
    fig.savefig(path)
    fig.savefig(OUT / (stem + ".png"), dpi=100)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------
# Figure 1: orientation dependence (computed exactly as in figs.fig1)
# ---------------------------------------------------------------------------
def pfig1(width_mm=215, height_mm=205):
    side, exact = 1.6, 6.4
    X, Y, h = F.node_grid(1600, 1.6)
    angles = np.arange(0.0, 45.001, 1.0)
    err_bin = np.empty_like(angles)
    err_lvl = np.empty_like(angles)
    for i, a in enumerate(angles):
        phi = F.square_phi(X, Y, a, side)
        err_bin[i] = 100.0 * (F.contour_length((phi > 0).astype(float), 0.5, h) / exact - 1.0)
        err_lvl[i] = 100.0 * (F.contour_length(phi, 0.0, h) / exact - 1.0)
    a_fine = np.linspace(0.0, 45.0, 361)
    err_th = 100.0 * (F.proffitt_rosen(a_fine) - 1.0)
    mk = np.isin(angles, np.arange(0.0, 45.001, 5.0))

    fig, ax = plt.subplots(figsize=(width_mm * MM, height_mm * MM), layout="constrained")
    ax.axhline(0.0, color=INK, lw=1.2, zorder=1)
    ax.plot(a_fine, err_th, color="black", ls=(0, (1.2, 1.2)), lw=2.6, zorder=3)
    ax.plot(angles, err_bin, color=F.C_BIN, zorder=4)
    ax.plot(angles[mk], err_bin[mk], ls="none", marker="o", color=F.C_BIN, zorder=5)
    ax.plot(angles, err_lvl, color=F.C_LVL, ls="--", zorder=4)
    ax.plot(angles[mk], err_lvl[mk], ls="none", marker="s", mfc="white",
            mec=F.C_LVL, mew=2.2, zorder=5)
    ax.set_xlabel("square rotation angle (degrees)")
    ax.set_ylabel("perimeter error (%)")
    ax.set_xlim(-1.2, 46.2)
    ax.set_ylim(-1.5, 10.0)
    ax.set_xticks(np.arange(0, 46, 15))
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis="y")
    _style(ax)
    handles = [
        Line2D([], [], color=F.C_BIN, marker="o"),
        Line2D([], [], color=F.C_LVL, ls="--", marker="s", mfc="white", mec=F.C_LVL, mew=2.2),
        Line2D([], [], color="black", ls=(0, (1.2, 1.2)), lw=2.6),
    ]
    labels = [
        "Binary marching squares (max %+.2f %%)" % err_bin.max(),
        "Zero level set (|error| ≤ %.2f %%)" % np.abs(err_lvl).max(),
        "Proffitt–Rosen (1979) closed form",
    ]
    fig.legend(handles, labels, loc="outside lower center", ncol=1)
    _save(fig, "pfig1_orientation")


# ---------------------------------------------------------------------------
# Figure 5: the self-convergence trap (computed exactly as in figs.fig5)
# ---------------------------------------------------------------------------
def pfig5(width_mm=432, height_mm=170):
    tg = F._load_sibling("twogrid")
    ns = np.array(tg.GRIDS, dtype=float)
    P = tg.CANON.exact
    samples = {int(n): tg.CANON.sample(int(n)) for n in ns}
    L = {name: np.array([float(fn(samples[int(n)])) for n in ns]) for name, fn, _ in tg.ESTIMATORS}
    self_d = {k: 100.0 * np.abs(np.diff(v)) / v[1:] for k, v in L.items()}
    err = {k: 100.0 * np.abs(v / P - 1.0) for k, v in L.items()}
    p_self = {k: np.log2(v[0] / v[1]) for k, v in self_d.items()}
    floor = err["marching squares"][-1]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(width_mm * MM, height_mm * MM),
                                   sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, wspace=0.06)
    for ax in (axa, axb):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(320.0, 2000.0)
        ax.set_xticks([400, 800, 1600]); ax.set_xticklabels(["400", "800", "1600"])
        ax.minorticks_off()
        ax.grid(which="major")
        _style(ax)

    labels = {
        "marching squares": "Marching squares: apparent order %.2f" % p_self["marching squares"],
        "skimage.perimeter": "skimage.perimeter",
        "skimage.crofton(4)": "Crofton (4) = marching squares / κ",
        "zero level set": "Zero level set: apparent order %.2f" % p_self["zero level set"],
        "DSS": "DSS (same binary mask)",
    }
    handles, names = [], []
    for _, key, col, ls, mk, filled in F.FIG5_SERIES:
        kw = dict(color=col, ls=ls, marker=mk, mfc=col if filled else "white", mec=col,
                  mew=2.2, zorder=4)
        if key == "skimage.crofton(4)":
            # identical to marching squares in (a): halo underneath keeps both visible
            axa.plot(ns[:-1], self_d[key], color=col, lw=9, alpha=0.45,
                     solid_capstyle="round", zorder=2)
        axa.plot(ns[:-1], self_d[key], **kw)
        axb.plot(ns, err[key], **kw)
        handles.append(Line2D([], [], **kw)); names.append(labels[key])
    axb.axhline(floor, color=F.C_BIN, lw=2.0, ls=(0, (1.5, 1.5)), zorder=2)
    handles.append(Line2D([], [], color=F.C_BIN, lw=2.0, ls=(0, (1.5, 1.5))))
    names.append("marching-squares error floor %+.1f %%" % floor)

    axa.set_ylim(0.006, 25.0)
    axa.set_ylabel("relative change / error (%)")
    axa.set_xlabel("coarser grid n of the pair (n, 2n)")
    axb.set_xlabel("grid resolution n (n × n pixels)")
    axa.set_title("(a) What a self-convergence study sees", loc="left")
    axb.set_title("(b) What the true error does", loc="left")
    fig.legend(handles, names, loc="outside lower center", ncol=2, columnspacing=2.2)
    _save(fig, "pfig5_selfconv")


# ---------------------------------------------------------------------------
# Figure 6: 3D, where radiomics lives (constants from figs.py)
# ---------------------------------------------------------------------------
def pfig6(width_mm=432, height_mm=195):
    # two subfigures of equal width, each with its legend under its own panel
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), layout="constrained")
    sfa, sfb = fig.subfigures(1, 2, wspace=0.04)
    axa, axb = sfa.subplots(), sfb.subplots()

    # (a) surface area
    axa.set_xscale("log"); axa.set_yscale("log")
    open_kw = dict(mfc="white", mew=2.2)
    axa.plot(F.FIG6_N, np.abs(F.FIG6_MCBIN_SPH), color=F.C_BIN, marker="o", mec=F.C_BIN, **open_kw)
    axa.plot(F.FIG6_N, np.abs(F.FIG6_MCBIN_ELL), color=F.C_BIN, marker="s", ms=10)
    axa.plot(F.FIG6_N, np.abs(F.FIG6_MC0_SPH), color=F.C_LVL, ls="--", marker="o", mec=F.C_LVL, **open_kw)
    axa.plot(F.FIG6_N, np.abs(F.FIG6_MC0_ELL), color=F.C_LVL, ls="--", marker="s", ms=10)
    g = np.array([115.0, 620.0])
    axa.plot(g, 0.055 * (g / 100.0) ** -2.0, color="#8C8C8C", lw=2.0, ls=(0, (3, 2)), zorder=1)
    axa.set_xlim(42.0, 2400.0); axa.set_ylim(3.2e-5, 40.0)
    axa.set_xticks(F.FIG6_N); axa.set_xticklabels([str(v) for v in F.FIG6_N])
    axa.minorticks_off()
    axa.set_yticks([1e-4, 1e-2, 1e0])
    axa.set_xlabel("grid resolution n (n³ voxels)")
    axa.set_ylabel("|surface-area error| (%)")
    axa.set_title("(a) Surface area, sphere and ellipsoid", loc="left")
    axa.grid(which="major"); _style(axa)
    sfa.legend(
        [Line2D([], [], color=F.C_BIN),
         Line2D([], [], color=F.C_LVL, ls="--"),
         Line2D([], [], color="#8C8C8C", lw=2.0, ls=(0, (3, 2))),
         Line2D([], [], ls="none", marker="o", mfc="white", mec="#555555", mew=2.2),
         Line2D([], [], ls="none", marker="s", ms=10, color="#555555")],
        ["Binary MC: %+.1f %% plateau" % F.FIG6_PLATEAU, "Signed-field MC: order 2",
         "slope \u22122", "sphere", "ellipsoid"],
        loc="outside lower center", ncol=2, fontsize=24,
        columnspacing=1.2, handlelength=2.0)

    # (b) sphericity
    xs = np.arange(len(F.FIG6_SPH_N), dtype=float)
    gap = 100.0 * (F.FIG6_SPH_PYRAD.mean() / F.FIG6_SPH_TRUE - 1.0)
    axb.axhline(F.FIG6_SPH_TRUE, color="black", lw=2.2, ls=(0, (3, 2)), zorder=2)
    axb.plot(xs, F.FIG6_SPH_PYRAD, color=F.C_BIN, marker="o", zorder=5)
    axb.plot(xs, F.FIG6_SPH_MC0, color=F.C_LVL, ls="--", marker="s", mfc="white",
             mec=F.C_LVL, mew=2.2, zorder=5)
    axb.set_xticks(xs); axb.set_xticklabels(["n = %d" % v for v in F.FIG6_SPH_N])
    axb.set_xlim(-0.35, 2.35); axb.set_ylim(0.905, 1.012)
    axb.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
    axb.set_ylabel("IBSI sphericity")
    axb.set_title("(b) Sphericity of a perfect digital sphere", loc="left")
    axb.grid(axis="y"); _style(axb)
    sfb.legend(
        [Line2D([], [], color=F.C_BIN, marker="o"),
         Line2D([], [], color=F.C_LVL, ls="--", marker="s", mfc="white", mec=F.C_LVL, mew=2.2),
         Line2D([], [], color="black", lw=2.2, ls=(0, (3, 2)))],
        ["PyRadiomics 3.0.1: \u2212%.1f %%" % abs(gap), "Signed-field MC",
         "truth = 1 (exact)"],
        loc="outside lower center", ncol=1, fontsize=24, handlelength=2.2)
    _save(fig, "pfig6_surf3d")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pfig5()
    if "--all" in sys.argv:
        pfig1()
        pfig6()
