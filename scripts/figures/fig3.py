"""Fig. 3. Multi-cohort external validation of the CAMS action matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_tint": "#E6EFF8",
    "green_1": "#DDF3DE",
    "green_dark": "#256D4A",
    "red_strong": "#B64342",
    "red_tint": "#FCEEEE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "highlight": "#FFD700",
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


def make_fig3() -> None:
    apply_publication_style()
    df_cw = pd.read_csv(RES_DIR / "compwalk_12cell_cams.csv")
    df_cm = pd.read_csv(RES_DIR / "camargo_external_cams.csv")

    fig = plt.figure(figsize=(14.2, 6.2))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.24], wspace=0.25)

    # Panel A: COMPWALK-ACL Cross-Speed Reactivity Gradient
    ax = fig.add_subplot(gs[0])
    cohort_order = ["HK", "HA", "ACLD", "ACLR"]
    cohort_labels = {
        "HK": "Healthy\nAdol (n=12)",
        "HA": "Healthy\nAdult (n=24)",
        "ACLD": "Pre-op\nACLD (n=37)",
        "ACLR": "Post-op\nACLR (n=26)",
    }
    joint_styles = {
        "hip": (PALETTE["teal"], "s", "--", 1.7, "Hip ROM"),
        "knee": (PALETTE["blue_main"], "o", "-", 2.1, "Knee ROM"),
        "ankle": (PALETTE["red_strong"], "^", "-.", 1.7, "Ankle ROM"),
    }
    offsets = {"hip": -0.21, "knee": 0.0, "ankle": 0.21}

    ax.axhspan(0, 2.5, color=PALETTE["green_1"], alpha=0.55, zorder=0)
    ax.axhline(2.5, color=PALETTE["green_dark"], ls=":", lw=1.4, zorder=2)
    ax.text(
        3.38,
        2.70,
        "Q1 threshold (2.5%)",
        ha="right",
        va="bottom",
        fontsize=7.9,
        color=PALETTE["green_dark"],
        fontstyle="italic",
    )

    x_base = np.arange(len(cohort_order))
    for j in ("hip", "knee", "ankle"):
        col, mk, ls, lw, lbl = joint_styles[j]
        sub = df_cw[df_cw["joint"] == j].set_index("cohort").loc[cohort_order]
        xs = x_base + offsets[j]
        ys = sub["hls_rms_pct"].to_numpy()
        lo = (np.exp(np.sqrt(np.maximum(sub["hls_CI_lo"].to_numpy() / 1e3, 0))) - 1) * 100
        hi = (np.exp(np.sqrt(np.maximum(sub["hls_CI_hi"].to_numpy() / 1e3, 0))) - 1) * 100
        ax.errorbar(
            xs,
            ys,
            yerr=[ys - lo, hi - ys],
            fmt=mk,
            color=col,
            markersize=7.5,
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.9,
            elinewidth=1.8,
            capthick=1.6,
            capsize=4.2,
            label=lbl,
            zorder=4,
        )
        ax.plot(xs, ys, color=col, lw=lw, ls=ls, alpha=0.72, zorder=3)

    ax.set_xticks(x_base)
    ax.set_xticklabels([cohort_labels[c] for c in cohort_order])
    ax.set_ylabel("Noise-Adjusted Cross-Speed RMS Drift (%)")
    ax.set_ylim(0, 16.2)
    ax.set_xlim(-0.55, 3.55)
    ax.set_title("A. COMPWALK-ACL (IMU): Cross-Speed Gradient", loc="left", pad=12)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, columnspacing=1.0)

    # Panel B: Empirical 2×2 Action Plane
    ax2 = fig.add_subplot(gs[1])
    ax2.axvspan(0, 2.5, color=PALETTE["green_1"], alpha=0.62, zorder=0)
    ax2.fill_between([2.5, 22.0], 0, 50, color=PALETTE["blue_tint"], alpha=0.78, zorder=0)
    ax2.fill_between([2.5, 22.0], 50, 118, color=PALETTE["red_tint"], alpha=0.80, zorder=0)
    ax2.axvline(2.5, color=PALETTE["neutral_dark"], ls="--", lw=1.3, zorder=2)
    ax2.axhline(50, color=PALETTE["neutral_dark"], ls="--", lw=1.3, zorder=2)

    task_styles = {
        "Levelground_Speed": ("o", 78, PALETTE["blue_main"]),
        "Ramp_Incline": ("D", 72, PALETTE["violet"]),
        "Stair_Height": ("s", 72, PALETTE["teal"]),
        "Cross_Terrain": ("P", 95, PALETTE["highlight"]),
    }

    for _, r in df_cm.iterrows():
        mk, sz, col = task_styles[r["task"]]
        is_q4 = str(r["action_quadrant"]).startswith("Q4")
        ax2.scatter(
            r["hls_rms_pct"],
            r["ind_share_pct"],
            s=sz * (1.15 if is_q4 else 1.0),
            marker=mk,
            facecolor="white" if is_q4 else col,
            edgecolor=col if is_q4 else PALETTE["ink"],
            lw=1.9 if is_q4 else 0.85,
            zorder=5 if is_q4 else 4,
        )

    for _, r in df_cw[df_cw["cohort"] == "ACLR"].iterrows():
        ax2.scatter(
            r["hls_rms_pct"],
            r["ind_share_pct"],
            s=195,
            marker="*",
            color=PALETTE["red_strong"],
            edgecolor=PALETTE["ink"],
            lw=0.90,
            zorder=5,
        )

    annots = [
        (0.95, 100.0, "Stair·Knee\n(Q1,\np=0.195)", (0.18, 66)),
        (2.24, 100.0, "Level·Knee\n(Camargo)", (0.18, 106.5)),
        (2.99, 100.0, "Stair·Hip\n(Q4, p=0.283)", (6.45, 106.5)),
        (19.27, 26.98, "Terrain·Ankle\n(Q2: 73% Shared)", (12.8, 27)),
        (5.02, 73.07, "ACLR·Knee\n(IMU)", (3.15, 54.5)),
        (4.76, 97.02, "ACLR·Hip", (4.55, 83.5)),
        (10.39, 100.0, "ACLR·Ankle", (12.2, 99.5)),
        (6.81, 89.87, "Terrain·Hip", (9.2, 77.5)),
        (7.04, 53.77, "Stair·Ankle", (9.2, 53.5)),
    ]
    for px, py, txt, (tx, ty) in annots:
        is_key = ("ACLR" in txt) or ("Q2" in txt) or ("Q4" in txt)
        ax2.annotate(
            txt,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=7.8,
            fontweight="bold" if is_key else "normal",
            color=PALETTE["ink"],
            arrowprops=dict(
                arrowstyle="-", color=PALETTE["neutral_dark"], lw=0.9, shrinkA=0, shrinkB=5
            ),
            zorder=6,
        )

    ax2.text(
        0.18,
        33,
        "Q1:\nCondition-\nInvariant",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["green_dark"],
        zorder=3,
    )
    ax2.text(
        14.5,
        4.5,
        "Q2: Systematic\nShift",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["blue_main"],
        zorder=3,
    )
    ax2.text(
        14.5,
        71,
        "Q3: Individually\nReactive",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["red_strong"],
        zorder=3,
    )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=PALETTE["red_strong"],
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.9,
            markersize=12,
            label="COMPWALK ACLR (IMU)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=PALETTE["blue_main"],
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.85,
            markersize=7.5,
            label="Camargo Speed (Optical)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=PALETTE["violet"],
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.85,
            markersize=7.0,
            label="Camargo Ramp (Optical)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=PALETTE["teal"],
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.85,
            markersize=7.0,
            label="Camargo Stair (Optical)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="P",
            color="none",
            markerfacecolor=PALETTE["highlight"],
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=0.85,
            markersize=8.2,
            label="Camargo Terrain (Optical)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="white",
            markeredgecolor=PALETTE["teal"],
            markeredgewidth=1.8,
            markersize=7.2,
            label="Hollow = Q4 (Noise-Dominated)",
        ),
    ]
    ax2.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.15, 0.02),
        fontsize=7.8,
        handletextpad=0.4,
    )
    ax2.set_xlim(0, 21.8)
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("Cross-Condition RMS Drift (%)")
    ax2.set_ylabel(r"Individual Reactivity Share (% of $\theta_{\mathrm{tot}}$)")
    ax2.set_title("B. Empirical 2×2 Action Plane (IMU + Optical MoCap)", loc="left", pad=12)

    finalize_figure(
        fig, FIG_DIR / "Fig3_MultiCohort_External", formats=("png", "pdf"), dpi=300, pad=0.14
    )


if __name__ == "__main__":
    make_fig3()
