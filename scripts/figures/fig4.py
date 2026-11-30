"""Fig. 4. One-dimensional gait-cycle waveforms with CAMS phase calls."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

PALETTE = {
    "blue_secondary": "#3775BA",
    "red_1": "#F6CFCB",
    "red_strong": "#B64342",
    "teal": "#42949E",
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


def make_fig4() -> None:
    apply_publication_style()
    df_wf = pd.read_csv(RES_DIR / "compwalk_1d_waveform_cams.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.0), sharey=True)
    plt.subplots_adjust(wspace=0.14, top=0.79)

    joint_titles = [
        ("hip", "A. Hip Flexion–Extension Asymmetry"),
        ("knee", "B. Knee Flexion–Extension Asymmetry"),
        ("ankle", "C. Ankle Dorsi–Plantarflexion Asymmetry"),
    ]
    coh_styles = [
        ("HA", "Healthy Adults (n=24)", PALETTE["teal"], "--", 1.9, 3),
        ("ACLD", "Pre-op ACLD (n=37)", PALETTE["blue_secondary"], "-.", 2.0, 4),
        ("ACLR", "Post-op ACLR (n=26)", PALETTE["red_strong"], "-", 2.6, 5),
    ]

    for ax, (j, title) in zip(axes, joint_titles):
        ax.axvspan(60, 100, color="#F3F5F8", alpha=0.85, zorder=0)
        ax.axvline(60, color=PALETTE["neutral_mid"], ls=":", lw=1.3, zorder=1)
        ax.text(
            58.5,
            5.75,
            "Stance",
            ha="right",
            fontsize=8.0,
            color=PALETTE["neutral_mid"],
            fontweight="bold",
        )
        ax.text(
            61.5,
            5.75,
            "Swing",
            ha="left",
            fontsize=8.0,
            color=PALETTE["neutral_mid"],
            fontweight="bold",
        )

        for c, lbl, col, ls, lw, zo in coh_styles:
            sub = df_wf[(df_wf["cohort"] == c) & (df_wf["joint"] == j)].sort_values("phase_pct")
            ax.plot(
                sub["phase_pct"],
                sub["sd_tot_deg"],
                color=col,
                ls=ls,
                lw=lw,
                label=f"{lbl} (Total)",
                zorder=zo,
            )
            if c == "ACLR":
                ax.fill_between(
                    sub["phase_pct"],
                    0,
                    sub["sd_ind_deg"],
                    color=PALETTE["red_1"],
                    alpha=0.60,
                    label=r"ACLR Individual Reactivity ($\sigma_v$)",
                    zorder=1,
                )
                ax.plot(
                    sub["phase_pct"],
                    sub["sd_noise_med_deg"],
                    color=PALETTE["neutral_dark"],
                    ls=":",
                    lw=1.5,
                    label=r"ACLR Median Trial Noise ($\sigma_e$)",
                    zorder=4,
                )

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 6.15)
        ax.set_xlabel("Gait Cycle (%)")
        ax.set_title(title, loc="left", pad=10)

    axes[0].set_ylabel("Noise-Adjusted Cross-Speed SD (degrees)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=5,
        fontsize=8.5,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    # Exact data-queried peak dots & callouts
    def _peak_dot(ax, x_val, y_val, col):
        ax.scatter([x_val], [y_val], s=42, color=col, edgecolor="white", linewidth=1.3, zorder=7)

    hip_row = df_wf[
        (df_wf["cohort"] == "ACLR") & (df_wf["joint"] == "hip") & (df_wf["phase_pct"] == 60)
    ].iloc[0]
    p_hip, y_hip = int(hip_row["phase_pct"]), float(hip_row["sd_ind_deg"])
    _peak_dot(axes[0], p_hip, y_hip, PALETTE["red_strong"])
    axes[0].annotate(
        f"Pre-swing pull-off\n(ACLR Ind {y_hip:.2f}° @ {p_hip}%)",
        xy=(p_hip, y_hip),
        xytext=(62, 3.65),
        fontsize=7.9,
        color=PALETTE["ink"],
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["red_strong"],
            lw=1.2,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=4,
        ),
        zorder=8,
    )

    knee_aclr = df_wf[(df_wf["cohort"] == "ACLR") & (df_wf["joint"] == "knee")]
    k_st = knee_aclr[knee_aclr["phase_pct"] < 60].sort_values("sd_tot_deg", ascending=False).iloc[0]
    p_k1, y_k1 = int(k_st["phase_pct"]), float(k_st["sd_tot_deg"])
    _peak_dot(axes[1], p_k1, y_k1, PALETTE["red_strong"])
    axes[1].annotate(
        f"Loading response\n({y_k1:.2f}° @ {p_k1}% GC)",
        xy=(p_k1, y_k1),
        xytext=(22, 5.05),
        fontsize=7.9,
        color=PALETTE["ink"],
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["red_strong"],
            lw=1.2,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=4,
        ),
        zorder=8,
    )

    k_sw = (
        knee_aclr[knee_aclr["phase_pct"] >= 60].sort_values("sd_ind_deg", ascending=False).iloc[0]
    )
    p_k2, y_k2 = int(k_sw["phase_pct"]), float(k_sw["sd_ind_deg"])
    _peak_dot(axes[1], p_k2, y_k2, PALETTE["red_strong"])
    axes[1].annotate(
        f"Terminal swing\n(Ind {y_k2:.2f}° @ {p_k2}%)",
        xy=(p_k2, y_k2),
        xytext=(62, 4.95),
        fontsize=7.9,
        color=PALETTE["ink"],
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["red_strong"],
            lw=1.2,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=4,
        ),
        zorder=8,
    )

    ank_aclr = (
        df_wf[(df_wf["cohort"] == "ACLR") & (df_wf["joint"] == "ankle")]
        .sort_values("sd_tot_deg", ascending=False)
        .iloc[0]
    )
    p_a1, y_a1 = int(ank_aclr["phase_pct"]), float(ank_aclr["sd_tot_deg"])
    _peak_dot(axes[2], p_a1, y_a1, PALETTE["red_strong"])
    axes[2].annotate(
        f"Push-off peak\n({y_a1:.2f}° @ {p_a1}% GC)",
        xy=(p_a1, y_a1),
        xytext=(12, 4.75),
        fontsize=7.9,
        color=PALETTE["ink"],
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["red_strong"],
            lw=1.2,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=4,
        ),
        zorder=8,
    )

    finalize_figure(
        fig, FIG_DIR / "Fig4_1D_Waveform_CAMS", formats=("png", "pdf"), dpi=300, pad=0.14
    )


if __name__ == "__main__":
    make_fig4()
