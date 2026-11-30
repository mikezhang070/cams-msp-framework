"""Fig. 2. Simulation benchmark of calibration, power, and the design optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

PALETTE = {
    "blue_main": "#0F4D92",
    "green_1": "#DDF3DE",
    "green_dark": "#256D4A",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "highlight": "#FFD700",
    "neutral": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "ink": "#272727",
}


def apply_publication_style() -> None:
    """Locked manuscript style: 10 pt type and 1.8 pt spines."""
    ink = "#272727"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10.0,
            "text.color": ink,
            "text.usetex": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.8,
            "axes.edgecolor": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.color": ink,
            "ytick.color": ink,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def annotate_bars(
    ax,
    bars,
    fmt: str = "{:.2f}",
    fontsize: float = 8.5,
    padding: float = 3.0,
    color: str | None = None,
    fontweight: str = "normal",
    halo: bool = False,
) -> None:
    """Place numeric labels centered above bars, with an optional white pill."""
    txt_color = "#272727" if color is None else color
    bbox_kw = dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1.0) if halo else None
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, padding),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=txt_color,
            fontweight=fontweight,
            bbox=bbox_kw,
            zorder=6,
        )


def finalize_figure(
    fig,
    out_path: str | Path,
    formats: Iterable[str] | None = ("png", "pdf"),
    dpi: int = 300,
    close: bool = True,
    pad: float = 0.12,
    **kwargs,
) -> list[Path]:
    """Save png/pdf (or the requested formats) on a white background."""
    supported = {"pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff"}
    base = Path(out_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    if formats is None:
        ext = base.suffix.lstrip(".").lower()
        fmt_list: Sequence[str] = [ext] if ext in supported else ["png", "pdf"]
        stem_path = base.with_suffix("")
    else:
        fmt_list = [item.lower().lstrip(".") for item in formats]
        stem_path = base.with_suffix("") if base.suffix else base

    saved: list[Path] = []
    for fmt in fmt_list:
        if fmt not in supported:
            raise ValueError(f"Unsupported figure format: {fmt}")
        target = stem_path.with_suffix(f".{fmt}")
        fig.savefig(
            target,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=pad,
            facecolor="white",
            **kwargs,
        )
        saved.append(target)

    if close:
        plt.close(fig)
    return saved


def make_fig2() -> None:
    apply_publication_style()
    df_b = pd.read_csv(RES_DIR / "cams_step1_full_benchmark.csv")
    df_d = pd.read_csv(RES_DIR / "cams_design_optimizer.csv")

    fig = plt.figure(figsize=(13.4, 9.4))
    gs = GridSpec(2, 2, hspace=0.56, wspace=0.28)

    # Panel A: Null Type I Error Calibration
    ax = fig.add_subplot(gs[0, 0])
    null_df = df_b.iloc[:4]
    x = np.arange(len(null_df))
    w = 0.35
    ax.axhspan(
        0.035,
        0.065,
        color=PALETTE["green_1"],
        alpha=0.82,
        label="Acceptable band (0.035–0.065)",
        zorder=0,
    )
    ax.axhline(
        0.05,
        color=PALETTE["green_dark"],
        ls="--",
        lw=1.4,
        label=r"Nominal $\alpha$ = 0.05",
        zorder=2,
    )
    b1 = ax.bar(
        x - w / 2,
        null_df["Old_E0_Perm"],
        width=w,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        hatch="///",
        label="Conventional Unweighted Perm (E0)",
        zorder=3,
    )
    b2 = ax.bar(
        x + w / 2,
        null_df["CAMS_RHB"],
        width=w,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        label="CAMS-RHB (Proposed)",
        zorder=3,
    )
    annotate_bars(
        ax, b1, fmt="{:.3f}", fontsize=8.0, padding=3.0, color=PALETTE["neutral_dark"], halo=True
    )
    annotate_bars(
        ax,
        b2,
        fmt="{:.3f}",
        fontsize=8.0,
        padding=3.0,
        color=PALETTE["blue_main"],
        fontweight="bold",
        halo=True,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "S1: Homo\nNull",
            "S2: Cond-Het\nNull",
            "S3: Dual-Het\n+ Outlier",
            r"S4: Heavy $t_4$" + "\n+ Dual-Het",
        ]
    )
    ax.set_ylim(0, 0.118)
    ax.set_yticks([0.00, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_ylabel("Empirical Type I Error Rate")
    ax.set_title("A. Null Type I Error Calibration (500 reps/scenario)", loc="left", pad=42)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.02),
        ncol=2,
        fontsize=7.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel B: Detection Power (cap y-ticks cleanly at 100%)
    ax = fig.add_subplot(gs[0, 1])
    alt_df = df_b.iloc[4:]
    x = np.arange(len(alt_df))
    b1 = ax.bar(
        x - w / 2,
        alt_df["Old_E0_Perm"] * 100,
        width=w,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        hatch="///",
        label="Conventional Perm (E0)",
        zorder=3,
    )
    b2 = ax.bar(
        x + w / 2,
        alt_df["CAMS_RHB"] * 100,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        label="CAMS-RHB (Proposed)",
        zorder=3,
    )
    ax.axhline(80, color=PALETTE["red_strong"], ls="--", lw=1.5, label="80% power target", zorder=2)
    annotate_bars(
        ax, b1, fmt="{:.1f}%", fontsize=8.2, padding=3.0, color=PALETTE["neutral_dark"], halo=True
    )
    annotate_bars(
        ax,
        b2,
        fmt="{:.1f}%",
        fontsize=8.2,
        padding=3.0,
        color=PALETTE["blue_main"],
        fontweight="bold",
        halo=True,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            r"S5: Moderate" + "\n" + r"($\theta=1.2, N=21$)",
            r"S6: ACLR-Scale" + "\n" + r"($\theta=2.7, N=21$)",
            r"S7: ACLR-Scale" + "\n" + r"($\theta=2.7, N=30$)",
        ]
    )
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Statistical Power (%)")
    ax.set_title("B. Detection Power Under Clinical Heteroscedasticity", loc="left", pad=42)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.02),
        ncol=3,
        fontsize=7.6,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # Panel C: Total Estimation RMSE
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(df_b))
    w3 = 0.27
    ax.bar(
        x - w3,
        df_b["rmse_E0"],
        width=w3,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.1,
        hatch="///",
        label="Moment Sub. (E0)",
        zorder=3,
    )
    ax.bar(
        x,
        df_b["rmse_LMM"],
        width=w3,
        color=PALETTE["red_2"],
        edgecolor=PALETTE["ink"],
        linewidth=1.1,
        hatch="\\\\\\",
        label="Homoscedastic LMM",
        zorder=3,
    )
    b3 = ax.bar(
        x + w3,
        df_b["rmse_HLS"],
        width=w3,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.1,
        label="CAMS-HLS (Proposed)",
        zorder=3,
    )
    for bar in b3:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(3.2, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=PALETTE["blue_main"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.6),
            zorder=6,
        )
    ax.axvline(3.5, color=PALETTE["neutral_mid"], ls=":", lw=1.3, zorder=1)
    ax.text(
        1.5,
        1.94,
        r"Null ($\theta = 0$)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=PALETTE["neutral_dark"],
        fontweight="bold",
    )
    ax.text(
        5.0,
        1.94,
        r"Alternative ($\theta > 0$)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=PALETTE["neutral_dark"],
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["S1", "S2", "S3", "S4", "S5", "S6", "S7"])
    ax.set_ylim(0, 2.08)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel(r"Estimation RMSE ($\times 10^{-3}$ log$^2$ units)")
    ax.set_xlabel("Simulation Scenario (S1–S4 Null; S5–S7 Alternative)")
    ax.set_title("C. Total Excess-Variance Estimation Error (RMSE)", loc="left", pad=26)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.02),
        ncol=3,
        fontsize=7.4,
        columnspacing=0.65,
        handletextpad=0.35,
    )

    # Panel D: Protocol Optimizer Heatmap
    ax = fig.add_subplot(gs[1, 1])
    piv_rmse = df_d.pivot(index="N", columns="k", values="rel_rmse_HLS_pct")
    piv_pow = df_d.pivot(index="N", columns="k", values="power_CAMS_RHB") * 100
    im = ax.imshow(piv_rmse.to_numpy(), cmap="YlGnBu_r", aspect="auto", vmin=15, vmax=70)

    ax.set_xticks(np.arange(-0.5, len(piv_rmse.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(piv_rmse.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.2)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(len(piv_rmse.columns)))
    ax.set_xticklabels([f"k = {k}" for k in piv_rmse.columns])
    ax.set_yticks(range(len(piv_rmse.index)))
    ax.set_yticklabels([f"N = {n}" for n in piv_rmse.index])
    ax.set_xlabel("Trials per Condition (k)")
    ax.set_ylabel("Sample Size (N subjects)")
    ax.set_title("D. Protocol Optimizer: Rel. RMSE% (Power%)", loc="left", pad=26)

    for i in range(len(piv_rmse.index)):
        for j in range(len(piv_rmse.columns)):
            rv = piv_rmse.iloc[i, j]
            pv = piv_pow.iloc[i, j]
            txt_col = "white" if rv < 36 else PALETTE["ink"]
            ax.text(
                j,
                i,
                f"{rv:.1f}%\n({pv:.0f}%)",
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color=txt_col,
            )

    # Highlight recommended N=25, k=3 (row idx 2, col idx 1)
    rec_row = list(piv_rmse.index).index(25)
    rec_col = list(piv_rmse.columns).index(3)
    rec_box = mpatches.Rectangle(
        (rec_col - 0.48, rec_row - 0.48),
        0.96,
        0.96,
        fill=False,
        edgecolor=PALETTE["highlight"],
        linewidth=3.0,
        zorder=6,
    )
    ax.add_patch(rec_box)
    ax.text(
        0.5,
        -0.24,
        "Gold box: recommended minimum protocol (N = 25, k = 3)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        color=PALETTE["neutral_dark"],
        fontstyle="italic",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative RMSE (%)", fontsize=8.8)
    cbar.outline.set_linewidth(1.1)
    for sp in ax.spines.values():
        sp.set_visible(False)

    finalize_figure(
        fig, FIG_DIR / "Fig2_Simulation_Benchmark", formats=("png", "pdf"), dpi=600, pad=0.14
    )


if __name__ == "__main__":
    make_fig2()
