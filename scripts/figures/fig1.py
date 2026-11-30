"""Generate publication-ready Fig. 1 (CAMS workflow & action matrix) via SVG -> PDF -> PNG.

Exports:
  - figures/Fig1_CAMS_Framework.svg (editable vector master, 1440x880 px)
  - figures/Fig1_CAMS_Framework.pdf (vector PDF via Chrome/Edge headless)
  - figures/Fig1_CAMS_Framework.png (2880x1760 px lossless raster via PyMuPDF)
"""

from __future__ import annotations

import html
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import fitz
from PIL import Image

FIG_DIR = Path(__file__).resolve().parents[2] / "figures"
W = 1440
H = 880
FONT_STACK = "Arial, Helvetica, 'Liberation Sans', sans-serif"
NAVY = "#0F4D92"
BLUE = "#3775BA"
TEAL = "#42949E"
TEAL_DARK = "#0F5257"
CRIMSON = "#B64342"
CRIMSON_DARK = "#991B1B"
GREEN = "#1E6B45"
GOLD = "#FFD700"
INK = "#1E293B"
BODY = "#334155"
MUTED = "#475569"
SLATE = "#64748B"
COL_BG = "#F8FAFC"
COL_BORDER = "#D5DCE6"
CARD_BORDER = "#CBD5E1"
DIVIDER = "#E2E8F0"
ALLOWED_SIZES = frozenset({14, 15, 16, 18, 22})


class SvgCanvas:
    """Builds SVG elements while auditing font sizes and bounding widths."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.defs = []
        self.elements = []
        self.warnings = []
        self.min_font_seen = 999

    def add_def(self, snippet: str) -> None:
        self.defs.append(snippet)

    def add(self, snippet: str) -> None:
        self.elements.append(snippet)

    def fit(self, text_plain: str, size: int, bold: bool, max_w: float, label: str) -> None:
        """Estimate rendered text width and record overflow if > max_w."""
        if size not in ALLOWED_SIZES:
            raise ValueError(
                f"Disallowed font size {size}px on {label}; allowed={sorted(ALLOWED_SIZES)}"
            )
        if size < self.min_font_seen:
            self.min_font_seen = size
        est_w = len(text_plain) * size * (0.6 if bold else 0.54)
        if est_w > max_w:
            self.warnings.append((label, text_plain, est_w, max_w))
            return

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "#FFFFFF",
        stroke: str = "none",
        sw: float = 1.0,
        rx: float = 0,
        dash: str = "",
        opacity: float = 1.0,
        clip_path: str = "",
    ) -> None:
        attrs = [f'x="{x:g}"', f'y="{y:g}"', f'width="{w:g}"', f'height="{h:g}"', f'fill="{fill}"']
        if rx > 0:
            attrs.append(f'rx="{rx:g}"')
        if stroke != "none":
            attrs.append(f'stroke="{stroke}" stroke-width="{sw:g}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'fill-opacity="{opacity:g}"')
        if clip_path:
            attrs.append(f'clip-path="url(#{clip_path})"')
        self.add(f"  <rect {' '.join(attrs)}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = SLATE,
        sw: float = 1.2,
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}"',
            f'stroke="{stroke}" stroke-width="{sw:g}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'stroke-opacity="{opacity:g}"')
        self.add(f"  <line {' '.join(attrs)}/>")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = NAVY,
        stroke: str = "none",
        sw: float = 1.2,
        opacity: float = 1.0,
    ) -> None:
        attrs = [f'cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}"']
        if stroke != "none":
            attrs.append(f'stroke="{stroke}" stroke-width="{sw:g}"')
        if opacity < 1.0:
            attrs.append(f'fill-opacity="{opacity:g}"')
        self.add(f"  <circle {' '.join(attrs)}/>")

    def path(
        self,
        d: str,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 1.5,
        dash: str = "",
        opacity: float = 1.0,
        linecap: str = "round",
        linejoin: str = "round",
    ) -> None:
        attrs = [f'd="{d}" fill="{fill}"']
        if stroke != "none":
            attrs.append(
                f'stroke="{stroke}" stroke-width="{sw:g}" stroke-linecap="{linecap}" stroke-linejoin="{linejoin}"'
            )
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'fill-opacity="{opacity:g}"')
        self.add(f"  <path {' '.join(attrs)}/>")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: int = 15,
        bold: bool = False,
        fill: str = INK,
        anchor: str = "start",
        max_w: float = 500.0,
        label: str = "",
        rotate: str = "",
    ) -> None:
        tag_label = label or content[:28]
        self.fit(content, size, bold, max_w, tag_label)
        weight = "700" if bold else "400"
        esc = html.escape(content, quote=False)
        extra = f' transform="{rotate}"' if rotate else ""
        self.add(
            f'  <text x="{x:g}" y="{y:g}" font-family="{FONT_STACK}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{esc}</text>'
        )

    def step_badge(self, cx: float, cy: float, num: str, fill: str) -> None:
        """26 px circular stage badge with centered crisp numeral."""
        self.circle(cx, cy, r=13, fill=fill)
        self.text(
            cx,
            cy + 5.2,
            num,
            size=15,
            bold=True,
            fill="#FFFFFF",
            anchor="middle",
            max_w=24,
            label=f"badge-{num}",
        )

    def column_container(self, col_id: str, x: float, w: float, accent: str) -> None:
        """Calm #F8FAFC column shell with clipped 4 px top accent stripe."""
        y = 48
        h = 812
        self.add_def(
            f'  <clipPath id="clip-{col_id}"><rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="14"/></clipPath>'
        )
        self.rect(x, y, w, h, fill=COL_BG, stroke="none", rx=14)
        self.rect(x, y, w, 5, fill=accent, stroke="none", clip_path=f"clip-{col_id}")
        self.rect(x, y, w, h, fill="none", stroke=COL_BORDER, sw=1.5, rx=14)

    def chevron(self, cx: float, cy: float) -> None:
        """Uniform 18x28 px horizontal connector chevron centered at (cx, cy)."""
        x0 = cx - 9
        x1 = cx - 2
        x2 = cx + 9
        yt = cy - 14
        yb = cy + 14
        d = f"M {x0:g} {yt:g} L {x1:g} {yt:g} L {x2:g} {cy:g} L {x1:g} {yb:g} L {x0:g} {yb:g} L {cx:g} {cy:g} Z"
        self.path(d, fill="#94A3B8", stroke="none")

    def render(self) -> str:
        defs_block = "<defs>\n" + "\n".join(self.defs) + "\n</defs>" if self.defs else ""
        body = "\n".join(self.elements)
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}">\n  <rect width="{self.width}" height="{self.height}" fill="#FFFFFF"/>\n{defs_block}\n{body}\n</svg>\n'


def draw_panel_titles(c: SvgCanvas) -> None:
    """22 px bold panel headers spanning Col 1-2 (A) and Col 3 (B)."""
    c.text(
        20,
        31,
        "A. Multi-condition workflow and robust statistical engine",
        size=22,
        bold=True,
        fill=INK,
        max_w=840,
        label="Panel-A-title",
    )
    c.text(
        892,
        31,
        "B. Clinical measurement action matrix",
        size=22,
        bold=True,
        fill=INK,
        max_w=520,
        label="Panel-B-title",
    )


def draw_col1(c: SvgCanvas) -> None:
    """Column 1 (x=20..330): Stage 1 data contract, model, and failure box."""
    c.column_container("col1", x=20, w=310, accent=NAVY)
    c.step_badge(47, 74, "1", NAVY)
    c.text(68, 80, "Data contract", size=18, bold=True, fill=INK, max_w=244, label="col1-hdr")
    c.line(34, 96, 316, 96, stroke=DIVIDER, sw=1.2)
    c.rect(34, 108, 282, 330, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(
        46,
        132,
        "Tidy 4-column CSV input",
        size=16,
        bold=True,
        fill=INK,
        max_w=258,
        label="c1-card1-title",
    )
    chips = [] + list(
        (
            (46, 144, "subject_id"),
            (180, 144, "condition"),
            (46, 176, "trial_id"),
            (180, 176, "value"),
        )
    )
    for cx, cy, name in chips:
        c.rect(cx, cy, 124, 26, fill="#EFF6FF", stroke="#BFDBFE", sw=1.1, rx=6)
        c.text(
            cx + 62,
            cy + 18,
            name,
            size=14,
            bold=True,
            fill=NAVY,
            anchor="middle",
            max_w=114,
            label=f"chip-{name}",
        )
    c.add_def(
        '  <clipPath id="clip-csv"><rect x="46" y="212" width="258" height="90" rx="6"/></clipPath>'
    )
    c.rect(46, 212, 258, 90, fill="#FFFFFF", stroke="none", rx=6)
    c.rect(46, 212, 258, 24, fill=NAVY, stroke="none", clip_path="clip-csv")
    col_x = [] + list((46, 106, 174, 220, 304))
    col_centers = [] + list((76, 140, 197, 262))
    headers = [] + list((("sub", 52), ("cond", 58), ("tr", 38), ("val", 74)))
    for idx, (h_txt, h_max) in enumerate(headers):
        c.text(
            col_centers[idx],
            229,
            h_txt,
            size=14,
            bold=True,
            fill="#FFFFFF",
            anchor="middle",
            max_w=h_max,
            label=f"tbl-h-{h_txt}",
        )
    rows = [] + list(
        (
            ("P01", "Normal", "t1", "14.2"),
            ("P01", "Fast", "t2", "19.8"),
            ("P02", "Slow", "t1", "11.5"),
        )
    )
    for r_idx, row in enumerate(rows):
        ry = 236 + r_idx * 22
        bg = "#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF"
        c.rect(46, ry, 258, 22, fill=bg, stroke="none", clip_path="clip-csv")
        for c_idx, val in enumerate(row):
            c.text(
                col_centers[c_idx],
                ry + 16,
                val,
                size=14,
                bold=False,
                fill=BODY,
                anchor="middle",
                max_w=headers[c_idx][1],
                label=f"tbl-r{r_idx}-c{c_idx}",
            )
    for vx in col_x[1:-1]:
        c.line(vx, 212, vx, 302, stroke="#E2E8F0", sw=1.0)
    c.rect(46, 212, 258, 90, fill="none", stroke=CARD_BORDER, sw=1.1, rx=6)
    limb_path = "M 68 318 C 66 336, 72 354, 76 366 C 64 382, 66 398, 76 412 L 74 424 L 122 424 C 122 417, 108 414, 93 409 C 92 396, 95 382, 98 366 C 101 350, 99 332, 92 318 Z"
    c.path(limb_path, fill="#E2E8F0", stroke="#64748B", sw=1.4)
    c.line(81, 326, 88, 366, stroke="#475569", sw=1.5, dash="3,2")
    c.line(88, 366, 84, 412, stroke="#475569", sw=1.5, dash="3,2")
    for jx, jy, jcol in ((81, 326, NAVY), (88, 366, CRIMSON), (84, 412, TEAL)):
        c.circle(jx, jy, 7, fill="#FFFFFF", stroke=jcol, sw=1.6)
        c.circle(jx, jy, 3.5, fill=jcol)
    c.text(
        136, 332, "Hip · knee · ankle", size=15, bold=True, fill=INK, max_w=168, label="c1-joints"
    )
    c.text(
        136,
        354,
        "IMU · optical · EMG",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=168,
        label="c1-sensors",
    )
    c.text(
        136,
        374,
        "Speed · ramp · stair",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=168,
        label="c1-tasks",
    )
    c.rect(136, 386, 170, 34, fill="#F1F5F9", stroke=CARD_BORDER, sw=1.1, rx=7)
    c.text(
        221,
        408,
        "cycle_id · 0–100%",
        size=14,
        bold=True,
        fill=NAVY,
        anchor="middle",
        max_w=160,
        label="c1-cycle",
    )
    c.rect(34, 450, 282, 178, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(
        46,
        474,
        "Observations & error model",
        size=16,
        bold=True,
        fill=INK,
        max_w=258,
        label="c1-card2-title",
    )
    c.rect(46, 484, 258, 50, fill="#EFF6FF", stroke="#BFDBFE", sw=1.1, rx=8)
    c.text(
        175,
        504,
        "Y(i,c,r) = μ(c) + α(i,c) + ε",
        size=14,
        bold=True,
        fill=NAVY,
        anchor="middle",
        max_w=246,
        label="c1-eq1",
    )
    c.text(
        175,
        524,
        "Var(ε) = σ²(i,c) (cell-wise)",
        size=14,
        bold=False,
        fill=BODY,
        anchor="middle",
        max_w=246,
        label="c1-eq2",
    )
    legend_rows = [
        (554, NAVY, "μ(c): cohort condition shift"),
        (579, CRIMSON, "α(i,c): patient reactivity"),
        (604, TEAL, "σ²(i,c): cell trial noise"),
    ]
    for ly, lcol, ltxt in legend_rows:
        c.circle(54, ly - 4, 4.5, fill=lcol)
        c.text(66, ly, ltxt, size=14, bold=False, fill=BODY, max_w=236, label=f"c1-leg-{ly}")
    c.rect(34, 640, 282, 206, fill="#FFF8F8", stroke="#D89A9A", sw=1.5, dash="6,4", rx=10)
    c.path("M 53 652 L 62 669 L 44 669 Z", fill="#FEE2E2", stroke=CRIMSON_DARK, sw=1.5)
    c.line(53, 658, 53, 664, stroke=CRIMSON_DARK, sw=1.6)
    c.circle(53, 666.8, 1.0, fill=CRIMSON_DARK)
    c.text(
        70,
        668,
        "Why standard tests fail",
        size=16,
        bold=True,
        fill=CRIMSON_DARK,
        max_w=236,
        label="c1-fail-title",
    )
    fail_items = [] + list(
        (
            (696, "Single-speed bias:", "Hides asymmetric instability"),
            (744, "Homoscedastic ANOVA:", "Noisy cells inflate F & p"),
            (792, "Unpaired ICC / SEM:", "Conflates drift with reactivity"),
        )
    )
    for fy, fh, fb in fail_items:
        c.circle(52, fy - 4, 3.5, fill=CRIMSON)
        c.text(63, fy, fh, size=14, bold=True, fill=INK, max_w=242, label=f"fail-h-{fy}")
        c.text(63, fy + 19, fb, size=14, bold=False, fill=MUTED, max_w=242, label=f"fail-b-{fy}")


def draw_col2(c: SvgCanvas) -> None:
    """Column 2 (x=356..866): Dual-track engine, 4-way split, 1D phase, multiverse."""
    c.column_container("col2", x=356, w=510, accent=BLUE)
    c.step_badge(384, 74, "2", BLUE)
    c.text(
        406,
        80,
        "Robust dual-track engine",
        size=18,
        bold=True,
        fill=INK,
        max_w=440,
        label="col2-hdr",
    )
    c.line(370, 96, 852, 96, stroke=DIVIDER, sw=1.2)
    c.add_def(
        '  <clipPath id="clip-ta"><rect x="370" y="108" width="234" height="292" rx="10"/></clipPath>'
    )
    c.rect(370, 108, 234, 292, fill="#FFFFFF", stroke="none", rx=10)
    c.rect(370, 108, 234, 36, fill="#EFF6FF", stroke="none", clip_path="clip-ta")
    c.rect(370, 108, 234, 292, fill="none", stroke="#93C5FD", sw=1.4, rx=10)
    c.text(
        487,
        132,
        "Track A: CAMS-RHB",
        size=16,
        bold=True,
        fill=NAVY,
        anchor="middle",
        max_w=214,
        label="ta-title",
    )
    c.text(
        382, 162, "Bounded Welch F-pivot", size=14, bold=False, fill=BODY, max_w=210, label="ta-l1"
    )
    c.text(
        382,
        182,
        "Exact per-cell excess Δ",
        size=14,
        bold=False,
        fill=BODY,
        max_w=210,
        label="ta-l2",
    )
    c.text(
        382,
        202,
        "Residual-shape bootstrap",
        size=14,
        bold=False,
        fill=BODY,
        max_w=210,
        label="ta-l3",
    )
    c.rect(382, 214, 210, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    base_y = 310.0

    def null_pdf(x: float) -> float:
        t = (x - 394.0) / 186.0
        if t <= 0.0 or t >= 1.0:
            return base_y
        val = t**1.7 * (1.0 - t) ** 3.2 * 18.0
        return base_y - min(val, 1.0) * 68.0

    xs_all = [394 + i * 3 for i in range(63)]
    curve_pts = [(x, null_pdf(x)) for x in xs_all]
    full_poly = (
        f"M 394 {base_y:g} "
        + " ".join((f"L {x:g} {y:.1f}" for (x, y) in curve_pts))
        + f" L 580 {base_y:g} Z"
    )
    c.path(full_poly, fill="#DBEAFE", stroke="none", opacity=0.75)
    tail_xs = [x for x in xs_all if x >= 496]
    tail_pts = [(496.0, null_pdf(496.0))] + [(x, null_pdf(x)) for x in tail_xs]
    tail_poly = (
        f"M 496 {base_y:g} "
        + " ".join((f"L {x:g} {y:.1f}" for (x, y) in tail_pts))
        + f" L 580 {base_y:g} Z"
    )
    c.path(tail_poly, fill=CRIMSON, stroke="none", opacity=0.38)
    stroke_d = f"M {curve_pts[0][0]:g} {curve_pts[0][1]:.1f} " + " ".join(
        (f"L {x:g} {y:.1f}" for (x, y) in curve_pts[1:])
    )
    c.path(stroke_d, fill="none", stroke=NAVY, sw=2.0)
    c.line(496, 252, 496, base_y, stroke=CRIMSON, sw=1.8, dash="4,3")
    c.circle(496, base_y, 3.8, fill=CRIMSON)
    c.text(
        446, 232, "Null", size=14, bold=True, fill=NAVY, anchor="middle", max_w=46, label="ta-null"
    )
    c.text(
        534,
        246,
        "ψ_obs",
        size=14,
        bold=True,
        fill=CRIMSON,
        anchor="middle",
        max_w=58,
        label="ta-psi-obs",
    )
    c.line(542, 278, 514, 297, stroke=CRIMSON_DARK, sw=1.1)
    c.text(
        552,
        278,
        "p",
        size=14,
        bold=True,
        fill=CRIMSON_DARK,
        anchor="middle",
        max_w=20,
        label="ta-pval",
    )
    c.line(392, base_y, 582, base_y, stroke=SLATE, sw=1.2)
    c.text(394, 334, "0", size=14, bold=False, fill=MUTED, anchor="middle", max_w=16, label="ta-0")
    c.text(
        487,
        334,
        "ψ ∈ [0, 1]",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=86,
        label="ta-mid",
    )
    c.text(580, 334, "1", size=14, bold=False, fill=MUTED, anchor="middle", max_w=16, label="ta-1")
    c.text(
        487,
        379,
        "Noise-immune p-values",
        size=14,
        bold=True,
        fill=NAVY,
        anchor="middle",
        max_w=210,
        label="ta-foot",
    )
    c.add_def(
        '  <clipPath id="clip-tb"><rect x="618" y="108" width="234" height="292" rx="10"/></clipPath>'
    )
    c.rect(618, 108, 234, 292, fill="#FFFFFF", stroke="none", rx=10)
    c.rect(618, 108, 234, 36, fill="#ECFEFF", stroke="none", clip_path="clip-tb")
    c.rect(618, 108, 234, 292, fill="none", stroke="#67C2CC", sw=1.4, rx=10)
    c.text(
        735,
        132,
        "Track B: CAMS-HLS",
        size=16,
        bold=True,
        fill=TEAL_DARK,
        anchor="middle",
        max_w=214,
        label="tb-title",
    )
    c.text(
        630, 162, "Location–scale REML", size=14, bold=False, fill=BODY, max_w=210, label="tb-l1"
    )
    c.text(
        630,
        182,
        "Empirical-Bayes shrinkage",
        size=14,
        bold=False,
        fill=BODY,
        max_w=210,
        label="tb-l2",
    )
    c.text(
        630,
        202,
        "Separates drift vs noise",
        size=14,
        bold=False,
        fill=BODY,
        max_w=210,
        label="tb-l3",
    )
    c.rect(630, 214, 210, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    pool_x = 736.0
    c.line(pool_x, 224, pool_x, 310, stroke=SLATE, sw=1.2, dash="4,3")
    c.text(
        736,
        238,
        "Cohort μ",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=90,
        label="tb-pool",
    )
    eb_rows = [] + list(((254, 654, 706, 22), (276, 814, 762, 18), (298, 668, 712, 20)))
    for ry, x_raw, x_shr, hw in eb_rows:
        c.line(642, ry, 828, ry, stroke="#E2E8F0", sw=0.9)
        c.line(x_raw, ry, x_shr, ry, stroke="#94A3B8", sw=1.2, dash="3,2")
        c.line(x_shr - hw, ry, x_shr + hw, ry, stroke=TEAL_DARK, sw=2.0)
        c.circle(x_raw, ry, 4.5, fill="#FFFFFF", stroke=SLATE, sw=1.5)
        c.circle(x_shr, ry, 5.0, fill=TEAL, stroke=TEAL_DARK, sw=1.0)
    c.circle(656, 329, 4.5, fill="#FFFFFF", stroke=SLATE, sw=1.5)
    c.text(666, 334, "Raw", size=14, bold=False, fill=MUTED, max_w=46, label="tb-raw")
    c.circle(736, 329, 5.0, fill=TEAL, stroke=TEAL_DARK, sw=1.0)
    c.text(746, 334, "Shrunk", size=14, bold=True, fill=TEAL_DARK, max_w=76, label="tb-shrunk")
    c.text(
        735,
        379,
        "4–10× lower drift RMSE",
        size=14,
        bold=True,
        fill=TEAL_DARK,
        anchor="middle",
        max_w=210,
        label="tb-foot",
    )
    c.rect(370, 414, 482, 212, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.step_badge(395, 440, "3", TEAL)
    c.text(
        416, 446, "Four-way decomposition", size=18, bold=True, fill=INK, max_w=424, label="s3-hdr"
    )
    c.add_def(
        '  <clipPath id="clip-s3bar"><rect x="386" y="466" width="449" height="38" rx="8"/></clipPath>'
    )
    segs = [
        (386, 128, NAVY, "Cohort"),
        (514, 128, CRIMSON, "Individual"),
        (642, 102, TEAL, "Trial SEM"),
        (744, 91, SLATE, "Pipeline"),
    ]
    for sx, sw, scol, slbl in segs:
        c.rect(sx, 466, sw, 38, fill=scol, stroke="none", clip_path="clip-s3bar")
        c.text(
            sx + sw / 2,
            490,
            slbl,
            size=14,
            bold=True,
            fill="#FFFFFF",
            anchor="middle",
            max_w=sw - 8,
            label=f"s3bar-{slbl}",
        )
    for sx in (514, 642, 744):
        c.line(sx, 466, sx, 504, stroke="#FFFFFF", sw=1.8)
    tiles = [
        (386, "#EFF6FF", "#BFDBFE", NAVY, "1. θ_sys", "Shared shift", "across tasks"),
        (499, "#FEF2F2", "#FECACA", CRIMSON_DARK, "2. θ_ind", "Patient-by-", "task drift"),
        (612, "#ECFEFF", "#A5F3FC", TEAL_DARK, "3. σ_it", "Cell trial", "error / SEM"),
        (725, "#F1F5F9", "#CBD5E1", INK, "4. Audit", "Processing", "sensitivity"),
    ]
    for tx, tbg, tbd, tcol, t1, t2, t3 in tiles:
        c.rect(tx, 516, 110, 96, fill=tbg, stroke=tbd, sw=1.1, rx=8)
        c.text(
            tx + 55,
            540,
            t1,
            size=15,
            bold=True,
            fill=tcol,
            anchor="middle",
            max_w=100,
            label=f"t-{t1}-h",
        )
        c.text(
            tx + 55,
            566,
            t2,
            size=14,
            bold=False,
            fill=BODY,
            anchor="middle",
            max_w=100,
            label=f"t-{t1}-l1",
        )
        c.text(
            tx + 55,
            586,
            t3,
            size=14,
            bold=False,
            fill=BODY,
            anchor="middle",
            max_w=100,
            label=f"t-{t1}-l2",
        )
    c.rect(370, 640, 234, 206, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(384, 666, "1D phase profiling", size=16, bold=True, fill=INK, max_w=208, label="c2-1d-t")
    c.text(
        384,
        686,
        "0–100% cycle + BH-FDR",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=208,
        label="c2-1d-s",
    )
    c.rect(384, 698, 206, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    c.text(
        496,
        718,
        "FDR p < 0.05",
        size=14,
        bold=True,
        fill=CRIMSON_DARK,
        anchor="middle",
        max_w=120,
        label="1d-fdr",
    )
    c.rect(466, 725, 60, 75, fill="#FEE2E2", stroke="none")
    c.line(466, 725, 466, 800, stroke=CRIMSON, sw=1.0, dash="3,2")
    c.line(526, 725, 526, 800, stroke=CRIMSON, sw=1.0, dash="3,2")
    c.path(
        "M 392 782 C 424 778, 444 756, 468 756 C 490 756, 514 786, 540 784 C 558 782, 570 778, 582 780",
        fill="none",
        stroke=NAVY,
        sw=2.0,
        dash="5,3",
    )
    c.path(
        "M 392 780 C 424 772, 444 736, 488 730 C 516 728, 534 788, 558 784 C 570 782, 576 778, 582 778",
        fill="none",
        stroke=CRIMSON,
        sw=2.2,
    )
    c.line(392, 800, 582, 800, stroke=SLATE, sw=1.1)
    c.text(392, 822, "0%", size=14, bold=False, fill=MUTED, anchor="start", max_w=32, label="1d-0")
    c.text(
        487,
        822,
        "Cycle",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=54,
        label="1d-cyc",
    )
    c.text(
        582, 822, "100%", size=14, bold=False, fill=MUTED, anchor="end", max_w=46, label="1d-100"
    )
    c.rect(618, 640, 234, 206, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(632, 666, "Multiverse audit", size=16, bold=True, fill=INK, max_w=208, label="c2-mv-t")
    c.text(
        632,
        686,
        "Filter · index · outlier",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=208,
        label="c2-mv-s",
    )
    c.rect(632, 698, 206, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    row_labels = [] + list(("Filt", "Sym", "Out"))
    grid_colors = [
        [GREEN, GREEN, GREEN, BLUE, GREEN, BLUE],
        [GREEN, BLUE, BLUE, BLUE, CRIMSON, BLUE],
        [GREEN, GREEN, BLUE, BLUE, BLUE, GREEN],
    ]
    for r_idx, r_lbl in enumerate(row_labels):
        gy = 710 + r_idx * 28
        c.text(
            668,
            gy + 16,
            r_lbl,
            size=14,
            bold=False,
            fill=MUTED,
            anchor="end",
            max_w=32,
            label=f"mv-r-{r_lbl}",
        )
        for c_idx, gcol in enumerate(grid_colors[r_idx]):
            gx = 676 + c_idx * 25
            c.rect(gx, gy, 21, 21, fill=gcol, stroke="#FFFFFF", sw=1.0, rx=4, opacity=0.88)
    c.text(
        735,
        820,
        "Stable vs fragile specs",
        size=14,
        bold=True,
        fill=TEAL_DARK,
        anchor="middle",
        max_w=196,
        label="mv-foot",
    )


def draw_col3(c: SvgCanvas) -> None:
    """Column 3 (x=892..1420): 2x2 action matrix + phenotypes + (N, k) planner."""
    c.column_container("col3", x=892, w=528, accent=CRIMSON)
    c.step_badge(920, 74, "4", CRIMSON)
    c.text(
        942, 80, "Clinical translation", size=18, bold=True, fill=INK, max_w=460, label="col3-hdr"
    )
    c.line(906, 96, 1406, 96, stroke=DIVIDER, sw=1.2)
    mx = 968
    my = 112
    mw = 436
    mh = 456
    qx = 1186
    qy = 340
    c.add_def(
        f'  <clipPath id="clip-mat"><rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="8"/></clipPath>'
    )
    c.rect(mx, my, 218, 228, fill="#F1F5F9", stroke="none", clip_path="clip-mat")
    c.rect(qx, my, 218, 228, fill="#FEF2F2", stroke="none", clip_path="clip-mat")
    c.rect(mx, qy, 218, 228, fill="#F0FDF4", stroke="none", clip_path="clip-mat")
    c.rect(qx, qy, 218, 228, fill="#EFF6FF", stroke="none", clip_path="clip-mat")
    c.line(qx, my, qx, my + mh, stroke=BODY, sw=1.4, dash="6,4")
    c.line(mx, qy, mx + mw, qy, stroke=BODY, sw=1.4, dash="6,4")
    c.rect(mx, my, mw, mh, fill="none", stroke=INK, sw=1.6, rx=8)
    c.text(
        1077,
        138,
        "Q4 · Noise-dominated",
        size=16,
        bold=True,
        fill=INK,
        anchor="middle",
        max_w=198,
        label="q4-title",
    )
    c.rect(992, 150, 170, 96, fill="#FFFFFF", stroke=DIVIDER, sw=1.0, rx=7)
    c.line(1004, 220, 1150, 220, stroke="#CBD5E1", sw=1.0)
    for tx, mean_y, err, lbl in ((1028, 186, 26, "S"), (1077, 182, 29, "N"), (1126, 188, 25, "F")):
        c.line(tx, mean_y - err, tx, mean_y + err, stroke=SLATE, sw=1.6)
        c.line(tx - 6, mean_y - err, tx + 6, mean_y - err, stroke=SLATE, sw=1.5)
        c.line(tx - 6, mean_y + err, tx + 6, mean_y + err, stroke=SLATE, sw=1.5)
        c.circle(tx - 6, mean_y - 9, 2.2, fill=MUTED, opacity=0.65)
        c.circle(tx + 7, mean_y + 11, 2.2, fill=MUTED, opacity=0.65)
        c.circle(tx, mean_y, 4.2, fill=MUTED)
        c.text(
            tx,
            239,
            lbl,
            size=14,
            bold=False,
            fill=MUTED,
            anchor="middle",
            max_w=20,
            label=f"q4-tick-{lbl}",
        )
    c.text(
        1077,
        270,
        "High SEM, low precision",
        size=14,
        bold=False,
        fill=BODY,
        anchor="middle",
        max_w=198,
        label="q4-desc",
    )
    c.rect(980, 288, 194, 34, fill=MUTED, stroke="none", rx=7)
    c.text(
        1077,
        310,
        "Raise trials (k ≥ 3)",
        size=14,
        bold=True,
        fill="#FFFFFF",
        anchor="middle",
        max_w=184,
        label="q4-act",
    )
    c.text(
        1295,
        138,
        "Q3 · Ind.-reactive",
        size=16,
        bold=True,
        fill=CRIMSON_DARK,
        anchor="middle",
        max_w=198,
        label="q3-title",
    )
    c.rect(1210, 150, 170, 96, fill="#FFFFFF", stroke="#FECACA", sw=1.0, rx=7)
    c.line(1222, 220, 1368, 220, stroke="#CBD5E1", sw=1.0)
    q3_lines = [
        [] + list(((1246, 206), (1295, 184), (1344, 162))),
        [] + list(((1246, 164), (1295, 190), (1344, 210))),
        [] + list(((1246, 194), (1295, 166), (1344, 200))),
        [] + list(((1246, 174), (1295, 204), (1344, 170))),
    ]
    for pts in q3_lines:
        d = f"M {pts[0][0]} {pts[0][1]} L {pts[1][0]} {pts[1][1]} L {pts[2][0]} {pts[2][1]}"
        c.path(d, fill="none", stroke=CRIMSON, sw=1.8)
    for tx, lbl in ((1246, "S"), (1295, "N"), (1344, "F")):
        c.text(
            tx,
            239,
            lbl,
            size=14,
            bold=False,
            fill=MUTED,
            anchor="middle",
            max_w=20,
            label=f"q3-tick-{lbl}",
        )
    c.text(
        1295,
        270,
        "Patient-specific ≥ 50%",
        size=14,
        bold=False,
        fill=BODY,
        anchor="middle",
        max_w=198,
        label="q3-desc",
    )
    c.rect(1198, 288, 194, 34, fill=CRIMSON, stroke="none", rx=7)
    c.text(
        1295,
        310,
        "Multi-condition test",
        size=14,
        bold=True,
        fill="#FFFFFF",
        anchor="middle",
        max_w=184,
        label="q3-act",
    )
    c.text(
        1077,
        366,
        "Q1 · Cond.-invariant",
        size=16,
        bold=True,
        fill=GREEN,
        anchor="middle",
        max_w=198,
        label="q1-title",
    )
    c.rect(992, 378, 170, 96, fill="#FFFFFF", stroke="#BBF7D0", sw=1.0, rx=7)
    c.line(1004, 448, 1150, 448, stroke="#CBD5E1", sw=1.0)
    for hy in (394, 412, 430):
        c.line(1028, hy, 1126, hy, stroke=GREEN, sw=2.0)
    for tx, lbl in ((1028, "S"), (1077, "N"), (1126, "F")):
        c.text(
            tx,
            467,
            lbl,
            size=14,
            bold=False,
            fill=MUTED,
            anchor="middle",
            max_w=20,
            label=f"q1-tick-{lbl}",
        )
    c.text(
        1077,
        498,
        "RMS < 2.5% or p ≥ 0.05",
        size=14,
        bold=False,
        fill=BODY,
        anchor="middle",
        max_w=198,
        label="q1-desc",
    )
    c.rect(980, 516, 194, 34, fill=GREEN, stroke="none", rx=7)
    c.text(
        1077,
        538,
        "Single-test valid",
        size=14,
        bold=True,
        fill="#FFFFFF",
        anchor="middle",
        max_w=184,
        label="q1-act",
    )
    c.text(
        1295,
        366,
        "Q2 · Systematic",
        size=16,
        bold=True,
        fill=NAVY,
        anchor="middle",
        max_w=198,
        label="q2-title",
    )
    c.rect(1210, 378, 170, 96, fill="#FFFFFF", stroke="#BFDBFE", sw=1.0, rx=7)
    c.line(1222, 448, 1368, 448, stroke="#CBD5E1", sw=1.0)
    for y_start, y_end in ((414, 388), (428, 402), (442, 416)):
        c.line(1246, y_start, 1344, y_end, stroke=NAVY, sw=2.0)
    for tx, lbl in ((1246, "S"), (1295, "N"), (1344, "F")):
        c.text(
            tx,
            467,
            lbl,
            size=14,
            bold=False,
            fill=MUTED,
            anchor="middle",
            max_w=20,
            label=f"q2-tick-{lbl}",
        )
    c.text(
        1295,
        498,
        "Cohort-shared (ind < 50%)",
        size=14,
        bold=False,
        fill=BODY,
        anchor="middle",
        max_w=198,
        label="q2-desc",
    )
    c.rect(1198, 516, 194, 34, fill=NAVY, stroke="none", rx=7)
    c.text(
        1295,
        538,
        "Apply normative curve",
        size=14,
        bold=True,
        fill="#FFFFFF",
        anchor="middle",
        max_w=184,
        label="q2-act",
    )
    c.text(
        924,
        340,
        "Individual share / Error",
        size=16,
        bold=True,
        fill=INK,
        anchor="middle",
        max_w=380,
        label="mat-y-title",
        rotate="rotate(-90 924 340)",
    )
    c.text(
        952,
        226,
        "Ind. / noisy",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=180,
        label="mat-y-hi",
        rotate="rotate(-90 952 226)",
    )
    c.text(
        952,
        454,
        "Shared / low SEM",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=180,
        label="mat-y-lo",
        rotate="rotate(-90 952 454)",
    )
    c.text(
        1077,
        588,
        "Low (< 2.5% RMS)",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=200,
        label="mat-x-lo",
    )
    c.text(
        1295,
        588,
        "Substantial (≥ 2.5%)",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=200,
        label="mat-x-hi",
    )
    c.text(
        1186,
        616,
        "Cross-condition magnitude (θ_tot)",
        size=16,
        bold=True,
        fill=INK,
        anchor="middle",
        max_w=420,
        label="mat-x-title",
    )
    c.rect(906, 640, 243, 206, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(920, 666, "Patient phenotypes", size=16, bold=True, fill=INK, max_w=216, label="c3-ph-t")
    c.text(
        920,
        686,
        "Masked asymmetry check",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=216,
        label="c3-ph-s",
    )
    c.rect(920, 698, 215, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    c.rect(932, 706, 96, 46, fill="#FEF2F2", stroke="none", rx=4)
    c.line(932, 752, 1122, 752, stroke=CRIMSON, sw=1.2, dash="4,3")
    c.line(1028, 706, 1028, 804, stroke=SLATE, sw=1.0, dash="3,3")
    c.text(
        980,
        724,
        "Masked",
        size=14,
        bold=True,
        fill=CRIMSON_DARK,
        anchor="middle",
        max_w=86,
        label="ph-masked",
    )
    c.text(
        1118, 744, "10%", size=14, bold=True, fill=CRIMSON, anchor="end", max_w=40, label="ph-10pct"
    )
    for dx, dy in ((948, 788), (976, 778), (1052, 782), (1086, 770), (1106, 790)):
        c.circle(dx, dy, 4.0, fill=BLUE, opacity=0.85)
    c.line(1004, 774, 1065, 729, stroke=CRIMSON, sw=1.8, dash="3,2")
    c.path("M 1068 727 L 1057 729 L 1063 737 Z", fill=CRIMSON, stroke="none")
    c.circle(1004, 774, 4.5, fill=NAVY, stroke="#FFFFFF", sw=1.0)
    c.circle(1072, 724, 5.0, fill=CRIMSON, stroke="#FFFFFF", sw=1.0)
    c.line(932, 804, 1122, 804, stroke=SLATE, sw=1.1)
    c.text(
        978,
        824,
        "Normal",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=72,
        label="ph-norm",
    )
    c.text(
        1076,
        824,
        "Fast",
        size=14,
        bold=False,
        fill=MUTED,
        anchor="middle",
        max_w=64,
        label="ph-fast",
    )
    c.rect(1163, 640, 243, 206, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=10)
    c.text(1177, 666, "(N, k) planner", size=16, bold=True, fill=INK, max_w=216, label="c3-nk-t")
    c.text(
        1177,
        686,
        "Design contour ≥ 80% power",
        size=14,
        bold=False,
        fill=MUTED,
        max_w=216,
        label="c3-nk-s",
    )
    c.rect(1177, 698, 215, 134, fill="#F8FAFC", stroke=DIVIDER, sw=1.0, rx=8)
    c.add_def(
        '  <clipPath id="clip-nk"><rect x="1214" y="708" width="160" height="84" rx="5"/></clipPath>'
    )
    nk_palette = [
        [] + list(("#BAE6FD", "#7DD3FC", "#42949E", "#2D7A5E", "#1E6B45")),
        [] + list(("#DBEAFE", "#93C5FD", "#42949E", "#2D7A5E", "#1E6B45")),
        [] + list(("#EFF6FF", "#BFDBFE", "#7DD3FC", "#42949E", "#2D7A5E")),
        [] + list(("#F1F5F9", "#DBEAFE", "#93C5FD", "#7DD3FC", "#42949E")),
    ]
    cw = 32
    ch = 21
    for r_idx in range(4):
        for c_idx in range(5):
            c.rect(
                1214 + c_idx * cw,
                708 + r_idx * ch,
                cw,
                ch,
                fill=nk_palette[r_idx][c_idx],
                stroke="#FFFFFF",
                sw=0.5,
                clip_path="clip-nk",
            )
    c.rect(1214, 708, 160, 84, fill="none", stroke=CARD_BORDER, sw=1.0, rx=5)
    c.path(
        "M 1272 708 C 1280 738, 1308 764, 1374 776",
        fill="none",
        stroke="#FFFFFF",
        sw=2.0,
        dash="4,3",
    )
    c.text(
        1348,
        723,
        "80%",
        size=14,
        bold=True,
        fill="#FFFFFF",
        anchor="middle",
        max_w=44,
        label="nk-80",
    )
    c.circle(1300, 740, 5.5, fill=GOLD, stroke=INK, sw=1.4)
    c.text(
        1196, 724, "6", size=14, bold=False, fill=MUTED, anchor="middle", max_w=18, label="nk-k6"
    )
    c.text(1196, 755, "k", size=14, bold=True, fill=INK, anchor="middle", max_w=18, label="nk-k")
    c.text(
        1196, 788, "2", size=14, bold=False, fill=MUTED, anchor="middle", max_w=18, label="nk-k2"
    )
    c.text(
        1224, 816, "15", size=14, bold=False, fill=MUTED, anchor="middle", max_w=28, label="nk-n15"
    )
    c.text(
        1294,
        816,
        "N (subjects)",
        size=14,
        bold=True,
        fill=INK,
        anchor="middle",
        max_w=110,
        label="nk-n",
    )
    c.text(
        1366, 816, "50", size=14, bold=False, fill=MUTED, anchor="middle", max_w=28, label="nk-n50"
    )


def find_browser() -> Path:
    """Locate Chrome or Edge executable for deterministic PDF rendering."""
    candidates = [
        Path("C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"),
        Path("C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe"),
        Path("C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"),
        Path("C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    for cmd in ("chrome", "msedge", "google-chrome"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    raise FileNotFoundError("Neither Chrome nor Edge executable was found for SVG -> PDF export.")


def svg_to_pdf_and_png(
    svg_markup: str, svg_path: Path, pdf_path: Path, png_path: Path
) -> Tuple[int, int]:
    """Write SVG master, print single-page PDF via Chrome/Edge, and rasterize to 2880x1760 PNG."""
    svg_path.write_text(svg_markup, encoding="utf-8")
    browser = find_browser()
    html_doc = f'<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8"/>\n<style>\n  @page {{ size: {W}px {H}px; margin: 0; }}\n  @media print {{\n    html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF; }}\n  }}\n  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF; }}\n  svg {{ display: block; width: {W}px; height: {H}px; }}\n</style>\n</head>\n<body>\n{svg_markup}\n</body>\n</html>\n'
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "fig1_print.html"
        profile_dir = tmp / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError(f"Browser PDF export failed (rc={res.returncode}): {res.stderr}")
    doc = fitz.open(str(pdf_path))
    if len(doc) < 1:
        doc.close()
        raise RuntimeError("Rendered PDF contains zero pages.")
    page = doc[0]
    sx = 2880.0 / page.rect.width
    sy = 1760.0 / page.rect.height
    pix = page.get_pixmap(matrix=fitz.Matrix(sx, sy), alpha=False)
    pix.save(str(png_path))
    doc.close()
    with Image.open(png_path) as im:
        return im.size


def build_fig1() -> None:
    """Build and export Fig1_CAMS_Framework.{svg,pdf,png} with layout overflow auditing."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    canvas = SvgCanvas(W, H)
    draw_panel_titles(canvas)
    draw_col1(canvas)
    canvas.chevron(343, 454)
    draw_col2(canvas)
    canvas.chevron(879, 454)
    draw_col3(canvas)
    svg_markup = canvas.render()
    svg_path = FIG_DIR / "Fig1_CAMS_Framework.svg"
    pdf_path = FIG_DIR / "Fig1_CAMS_Framework.pdf"
    png_path = FIG_DIR / "Fig1_CAMS_Framework.png"
    png_size = svg_to_pdf_and_png(svg_markup, svg_path, pdf_path, png_path)
    print(f"OVERFLOW WARNINGS: {len(canvas.warnings)}")
    for lbl, txt, est_w, max_w in canvas.warnings:
        print(f"  WARN [{lbl}] '{txt}': est={est_w:.1f} > max={max_w:.1f}")
    print(f"MIN FONT SIZE: {canvas.min_font_seen} px")
    print(f"Saved SVG: {svg_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path} size={png_size}")


if __name__ == "__main__":
    build_fig1()
