"""Fig. 5. Clinical phenotypes and the multiverse specification audit."""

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
    "green_dark": "#256D4A",
    "red_1": "#F6CFCB",
    "red_strong": "#B64342",
    "neutral_mid": "#767676",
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


def make_fig5() -> None:
    apply_publication_style()
    fig = plt.figure(figsize=(15.4, 6.5))
    gs = GridSpec(1, 3, width_ratios=[1.25, 1.0, 1.08], wspace=0.52)

    # Panel A: ACLR Knee Patient Phenotyping Heatmap (N=26)
    ax = fig.add_subplot(gs[0])
    df_pk = pd.read_csv(RES_DIR / "aclr_phenotypes_knee.csv")
    order_map = {
        "Stable-Within-Band": 0,
        "Condition-Unstable (Crossing)": 1,
        "Stable-Outside-Band": 2,
    }
    df_pk["ord"] = df_pk["phenotype"].map(order_map)
    df_pk = df_pk.sort_values(["ord", "z_norm"], ascending=[True, False]).reset_index(drop=True)
    mat_z = df_pk[["z_slow", "z_norm", "z_fast"]].to_numpy()

    im = ax.imshow(mat_z, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Slow", "Normal", "Fast"])
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(df_pk), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.85)
    ax.tick_params(which="minor", bottom=False, left=False)

    ylabels = [f"{r['id']}*" if r["masked_at_normal"] else r["id"] for _, r in df_pk.iterrows()]
    ax.set_yticks(range(len(df_pk)))
    ax.set_yticklabels(ylabels, fontsize=7.6)
    for lbl, is_m in zip(ax.get_yticklabels(), df_pk["masked_at_normal"]):
        if is_m:
            lbl.set_color(PALETTE["red_strong"])
            lbl.set_fontweight("bold")

    for i in range(len(df_pk)):
        for j in range(3):
            val = mat_z[i, j]
            fw = "bold" if abs(val) > 1.96 else "normal"
            tc = "white" if abs(val) > 3.6 else PALETTE["ink"]
            ax.text(
                j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.9, fontweight=fw, color=tc
            )

    n_w = int((df_pk["ord"] == 0).sum())
    n_c = int((df_pk["ord"] == 1).sum())
    n_o = len(df_pk) - n_w - n_c
    ax.axhline(n_w - 0.5, color=PALETTE["ink"], lw=1.8)
    ax.axhline(n_w + n_c - 0.5, color=PALETTE["ink"], lw=1.8)

    def _draw_bracket(y0, y1, col, label):
        bx = 2.60
        ax.plot([bx - 0.06, bx, bx, bx - 0.06], [y0, y0, y1, y1], color=col, lw=1.5, clip_on=False)
        ax.text(
            bx + 0.14,
            0.5 * (y0 + y1),
            label,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color=col,
            clip_on=False,
        )

    _draw_bracket(-0.35, n_w - 0.65, PALETTE["green_dark"], f"Within\n(n={n_w})")
    _draw_bracket(
        n_w - 0.35, n_w + n_c - 0.65, PALETTE["red_strong"], f"Crossing\n(n={n_c})\n*6 Masked"
    )
    _draw_bracket(n_w + n_c - 0.35, len(df_pk) - 0.65, PALETTE["blue_main"], f"Outside\n(n={n_o})")

    ax.set_title(
        "A. ACLR Knee Phenotypes (z vs HA)\n(*Normal at N, Abnormal at S/F)",
        loc="left",
        pad=10,
        fontsize=10.2,
    )
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.10)
    cbar.set_ticks([-6, -4, -2, 0, 2, 4, 6])
    cbar.set_label("Standardised z-score (bold: |z| > 1.96)", fontsize=8.0)
    cbar.outline.set_linewidth(1.0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Panel B: Paired Pre→Post 1-Tier Speed Mismatch (N=24)
    ax2 = fig.add_subplot(gs[1])
    joints_l = ["Knee", "Hip", "Ankle"]
    mad_sn = [3.43, 2.94, 8.55]
    mad_nf = [4.93, 4.59, 9.48]
    flip_sn = [12.5, 20.8, 33.3]
    flip_nf = [20.8, 16.7, 16.7]
    x = np.arange(3)
    w = 0.35
    b1 = ax2.bar(
        x - w / 2,
        flip_sn,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        label="Slow(pre) → Norm(post)",
        zorder=3,
    )
    b2 = ax2.bar(
        x + w / 2,
        flip_nf,
        width=w,
        color=PALETTE["red_strong"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        hatch="///",
        label="Norm(pre) → Fast(post)",
        zorder=3,
    )
    for bar, mad in zip(b1, mad_sn):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%\n({mad:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=PALETTE["blue_main"],
            fontweight="bold",
        )
    for bar, mad in zip(b2, mad_nf):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%\n({mad:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=PALETTE["red_strong"],
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(joints_l)
    ax2.set_ylim(0, 44)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_ylabel("Longitudinal Direction-Flip Rate (%)")
    ax2.set_title(
        "B. Paired Pre→Post (n=24) 1-Tier\nSpeed Mismatch [Flip% (MAD%)]",
        loc="left",
        pad=10,
        fontsize=10.2,
    )
    ax2.legend(loc="upper left", fontsize=8.0)

    # Panel C: Multiverse Processing Audit (ACLR n=21)
    ax3 = fig.add_subplot(gs[2])
    df_mv = pd.read_csv(RES_DIR / "compwalk_multiverse_audit.csv")
    sub_mv = df_mv[df_mv["cohort"] == "ACLR_heldout_21"].copy()
    v_labels = {
        "median_all": "Median (all)",
        "mean_all": "Mean (all)",
        "trimmed20": "Trimmed 20%",
        "first10_median": "First 10 cyc",
        "first2_trials": "First 2 trials",
        "metric_LSI": "LSI (%)",
        "metric_SA": "Sym. Angle (%)",
    }
    y_pos = np.arange(len(sub_mv))
    thr = -np.log10(0.05)

    ax3.axvspan(0.8, thr, color=PALETTE["red_1"], alpha=0.45, zorder=0)
    ax3.axvline(thr, color=PALETTE["ink"], ls="--", lw=1.3, label="p = 0.05 threshold", zorder=2)
    ax3.text(
        1.04,
        6.26,
        r"p $\geq$ 0.05",
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["red_strong"],
    )

    for y in y_pos:
        ax3.axhline(y, color="#EAEAEA", lw=1.0, zorder=0)

    ax3.scatter(
        -np.log10(sub_mv["old_E0_p"]),
        y_pos + 0.13,
        s=72,
        color=PALETTE["neutral_mid"],
        edgecolor=PALETTE["ink"],
        lw=0.9,
        marker="o",
        label="Old Perm (3/7 sig)",
        zorder=3,
    )
    ax3.scatter(
        -np.log10(sub_mv["CAMS_RHB_p"]),
        y_pos - 0.13,
        s=82,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        lw=0.9,
        marker="D",
        label="CAMS-RHB (7/7 = 100% sig)",
        zorder=4,
    )
    for i, (_, r) in enumerate(sub_mv.iterrows()):
        ax3.plot(
            [-np.log10(r["old_E0_p"]), -np.log10(r["CAMS_RHB_p"])],
            [i + 0.13, i - 0.13],
            color=PALETTE["neutral_mid"],
            lw=1.5,
            zorder=2,
        )

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([v_labels[v] for v in sub_mv["variant"]], fontsize=8.4)
    ax3.set_ylim(6.6, -0.75)
    ax3.set_xlim(0.8, 4.1)
    ax3.set_xlabel(r"Evidence Strength  $-\log_{10}(p)$")
    ax3.set_title(
        "C. Multiverse Processing Audit\n(ACLR n=21 across 7 definitions)",
        loc="left",
        pad=40,
        fontsize=10.2,
    )
    ax3.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        ncol=2,
        fontsize=7.3,
        columnspacing=0.70,
        handletextpad=0.35,
    )

    finalize_figure(
        fig, FIG_DIR / "Fig5_Clinical_Impact_Multiverse", formats=("png", "pdf"), dpi=600, pad=0.16
    )


if __name__ == "__main__":
    make_fig5()
