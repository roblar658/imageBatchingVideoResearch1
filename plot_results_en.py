#!/usr/bin/env python3
"""
Generates 6 publication-ready English dark-theme figures in results/charts_en/
for the two-column IEEEtran technical report (dch_batch_ieee_paper.tex).
All data is loaded directly from results/experiment_results.json.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts_en")
os.makedirs(CHART_DIR, exist_ok=True)

# Consistent dark palette matching the repository
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"     # 8-bit  (sky blue)
C_16 = "#10b981"    # 16-bit (emerald)
C_32 = "#f59e0b"    # 32-bit (amber)
C_64 = "#f43f5e"    # 64-bit (rose)
C_PURP = "#a78bfa"  # violet
C_CYAN = "#22d3ee"  # cyan
C_YEL = "#facc15"   # yellow

BIT_COLORS = {8: C_8, 16: C_16, 32: C_32, 64: C_64}
BIT_WIDTHS = [8, 16, 32, 64]

PRESET_ORDER = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]
PRESET_SHORT = {
    "natur_nordlys": "Aurora\n(nature)",
    "natur_fossefall": "Waterfall\n(nature)",
    "natur_solnedgang": "Sunset\n(nature)",
    "dynamisk": "Dynamic\n(synth.)",
    "rolig": "Calm\n(synth.)",
    "stress": "Stress\n(synth.)",
}

plt.rcParams.update({
    "figure.facecolor": BG_ROOT,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": FG_TEXT,
    "axes.titlecolor": FG_TEXT,
    "xtick.color": FG_MUTED,
    "ytick.color": FG_MUTED,
    "text.color": FG_TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": BG_ROOT,
    "savefig.dpi": 210,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="--", alpha=0.35, color=BORDER)
    ax.tick_params(colors=FG_MUTED, labelsize=8.3)


def index_rows(summary: List[dict]) -> Dict[tuple, dict]:
    return {(r["variant"], r["preset"], r["bit_width"]): r for r in summary}


def plot_01_bit_lane_packing_and_protocol() -> None:
    fig = plt.figure(figsize=(15.4, 6.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.22,
                           left=0.02, right=0.98, top=0.87, bottom=0.04)

    # Top panel: Byte-lane packing diagram for W = 8, 16, 32, 64 + partial tail
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(BG_CARD)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(BORDER)

    ax.text(2.0, 91.5,
            "A. Little-Endian Byte-Lane Packing:  $w_i = \\sum_{j=0}^{k-1} (F_j[i] \\ll 8j)$   "
            "(per pixel-channel position $i \\in \\{0, \\dots, 36863\\}$)",
            fontsize=10.2, fontweight="bold", color=FG_TEXT, va="center")

    lane_colors = ["#0ea5e9", "#10b981", "#f59e0b", "#f43f5e",
                   "#a78bfa", "#22d3ee", "#fb923c", "#e879f9"]

    rows = [
        (73, "8-bit  (k = 1)", 1, 1, C_8, "floor = 1.000 b/B  |  L_max = 15  |  LUT = 10-bit"),
        (56, "16-bit (k = 2)", 2, 2, C_16, "floor = 0.500 b/B  |  L_max = 20  |  LUT = 12-bit"),
        (39, "32-bit (k = 4)", 4, 4, C_32, "floor = 0.250 b/B  |  L_max = 20  |  LUT = 12-bit"),
        (22, "64-bit (k = 8)", 8, 8, C_64, "floor = 0.125 b/B  |  L_max = 20  |  LUT = 12-bit"),
        (6,  "Tail   (m = 2/8)", 8, 2, FG_MUTED, "e.g. 90 frames @ 64b: upper 6 lanes zero-padded"),
    ]

    x_left = 18.0
    lane_w = 6.2
    row_h = 11.2
    for y0, label, total_lanes, active_lanes, lcol, meta in rows:
        ax.text(2.2, y0 + row_h / 2, label, fontsize=8.4, fontweight="bold",
                color=lcol, va="center", family="DejaVu Sans Mono")
        # Draw MSB (left) to LSB (right) so bit significance matches hex reading
        for pos in range(total_lanes):
            j = total_lanes - 1 - pos  # lane index j (0 = LSB)
            bx = x_left + (8 - total_lanes + pos) * lane_w
            is_pad = j >= active_lanes
            fc = BG_PANEL if is_pad else lane_colors[j]
            ec = BORDER if is_pad else BG_ROOT
            alpha = 0.7 if is_pad else 0.88
            rect = FancyBboxPatch(
                (bx + 0.18, y0 + 0.6), lane_w - 0.36, row_h - 1.2,
                boxstyle="round,pad=0.15,rounding_size=0.6",
                facecolor=fc, edgecolor=ec, lw=1.0, alpha=alpha,
                linestyle="--" if is_pad else "-"
            )
            ax.add_patch(rect)
            tcol = FG_MUTED if is_pad else "#06101f"
            txt = "0x00" if is_pad else f"F{j}[i]"
            bits_lbl = f"[{8*j+7}:{8*j}]"
            ax.text(bx + lane_w / 2, y0 + row_h * 0.63, txt, fontsize=7.6,
                    fontweight="bold", color=tcol, ha="center", va="center",
                    family="DejaVu Sans Mono")
            ax.text(bx + lane_w / 2, y0 + row_h * 0.27, bits_lbl, fontsize=5.8,
                    color=tcol, ha="center", va="center", alpha=0.9)
        ax.text(x_left + 8 * lane_w + 1.8, y0 + row_h / 2, meta,
                fontsize=7.3, color=FG_MUTED, va="center")

    ax.text(x_left + 0.2, 34.4, "MSB (bit 63)", fontsize=6.7, color=FG_MUTED, ha="left")
    ax.text(x_left + 8 * lane_w - 0.2, 85.2, "LSB (bit 0)", fontsize=6.7, color=FG_MUTED, ha="right")

    # Bottom panel: 32-byte DHVB TCP header + End-to-end streaming pipeline
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(BG_CARD)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")

    ax2.text(2.0, 90.0,
             "B. Binary TCP Framing: 4-Byte Length Prefix + Fixed 32-Byte Big-Endian DHVB Header (>4sIHHBBBBIIII) + Variable Payloads",
             fontsize=9.6, fontweight="bold", color=FG_TEXT, va="center")

    fields = [
        ("Len\n4 B", 5.0, "#334155", FG_TEXT),
        ("Magic\n\"DHVB\"\n4 B [0:4]", 7.4, "#0284c7", "#ffffff"),
        ("batch_id\nuint32\n4 B [4:8]", 7.4, "#0369a1", "#ffffff"),
        ("W\nu16\n2 B", 4.3, "#0d9488", "#ffffff"),
        ("H\nu16\n2 B", 4.3, "#0d9488", "#ffffff"),
        ("C\nu8\n1 B", 3.2, "#059669", "#ffffff"),
        ("bw\nu8\n1 B", 3.5, "#059669", "#ffffff"),
        ("m\nu8\n1 B", 3.2, "#059669", "#ffffff"),
        ("flags\nu8\n1 B", 4.3, "#d97706", "#06101f"),
        ("orig_crc32\nuint32\n4 B [16:20]", 8.0, "#7c3aed", "#ffffff"),
        ("delta_len\nuint32*\n4 B [20:24]", 8.0, "#e11d48", "#ffffff"),
        ("bit_count\nuint32\n4 B [24:28]", 7.6, "#be185d", "#ffffff"),
        ("comp_len\nuint32\n4 B [28:32]", 7.6, "#9333ea", "#ffffff"),
        ("delta_payload\n(0 B / Δ / Full)\nvar bytes", 10.6, "#b45309", "#ffffff"),
        ("compressed_data\n(Huffman + ESC)\nvar bytes", 11.6, "#1d4ed8", "#ffffff"),
    ]
    cx = 2.0
    hy, hh = 56.0, 26.0
    for lbl, fw, fc, tc in fields:
        r = FancyBboxPatch((cx + 0.1, hy), fw - 0.2, hh,
                           boxstyle="round,pad=0.1,rounding_size=0.4",
                           facecolor=fc, edgecolor=BG_ROOT, lw=0.9)
        ax2.add_patch(r)
        ax2.text(cx + fw / 2, hy + hh / 2, lbl, fontsize=5.8,
                 fontweight="bold", color=tc, ha="center", va="center")
        cx += fw

    ax2.text(2.0, 50.5,
             "flags: bits[1:0] = mode (0=KEEP_PREV, 1=DELTA, 2=FULL)   |   bit[2] = temporal_diff   |   "
             "bit[3] = escape_singletons   |   *uint32 delta_len supports >64 KiB sparse 32/64-bit tables",
             fontsize=6.9, color=FG_MUTED, va="center")

    # End-to-end streaming pipeline strip
    stages = [
        ("1. Temporal Diff\n$\\Delta F=(F_t - F_{t-1})$\nmod 256", C_8),
        ("2. Lane Pack\nk frames → N\n8k-bit words", C_16),
        ("3. EMA + Escape\nα=0.35, 0.25·mem\nopt. ESC (c<2)", C_PURP),
        ("4. Kraft Huffman\n$L_{\\max}=15$ or $20$\n$\\sum 2^{-l_s} = 1$", C_32),
        ("5. 3-Way Select\nmin(KEEP, Δ,\nFULL) total B", C_64),
        ("6. TCP + CRC32\n127.0.0.1\nDHVB + verify", C_CYAN),
        ("7. LUT Decode\n10/12b LUT +\ncanon. fallback", C_YEL),
    ]
    sw = 12.2
    gap = 1.75
    px = 2.2
    py, ph = 9.0, 29.0
    for i, (st, sc) in enumerate(stages):
        box = FancyBboxPatch((px, py), sw, ph,
                             boxstyle="round,pad=0.2,rounding_size=1.0",
                             facecolor=BG_PANEL, edgecolor=sc, lw=1.4)
        ax2.add_patch(box)
        ax2.text(px + sw / 2, py + ph / 2, st, fontsize=6.7,
                 fontweight="bold", color=FG_TEXT, ha="center", va="center")
        if i < len(stages) - 1:
            ax2.annotate("", xy=(px + sw + gap - 0.15, py + ph / 2),
                         xytext=(px + sw + 0.15, py + ph / 2),
                         arrowprops=dict(arrowstyle="-|>", color=FG_MUTED, lw=1.3))
        px += sw + gap

    fig.suptitle(
        "Batch Delta-Canonical Huffman (Batch-DCH): Byte-Lane Packing, DHVB Wire Format, and Pipeline",
        fontsize=13.0, fontweight="bold", y=0.955, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "01_bit_lane_packing_and_protocol.png"), bbox_inches="tight")
    plt.close(fig)


def plot_02_compression_ratios(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.985, top=0.82, bottom=0.14)

    panels = [
        ("pure_tdiff", "ratio_wire", "A. Pure Batch-DCH — Total TCP Ratio\n(incl. header + codebook / Δ-table)"),
        ("escape_tdiff", "ratio_wire", "B. Hybrid Escape-DCH — Total TCP Ratio\n(singletons via ESCAPE + raw literal)"),
        ("pure_tdiff", "ratio_payload_only", "C. Payload-Only Ratio (EXCL. Table)\n(empirical entropy illusion at 32/64-bit)"),
    ]

    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for p_i, (var, field, title) in enumerate(panels):
        ax = fig.add_subplot(gs[p_i])
        style_ax(ax)
        max_v = max(idx[(var, pk, bw)][field] for bw in BIT_WIDTHS for pk in PRESET_ORDER)
        for bw, off in zip(BIT_WIDTHS, offsets):
            vals = [idx[(var, pk, bw)][field] for pk in PRESET_ORDER]
            bars = ax.bar(
                x + off, vals, width=w * 0.92, color=BIT_COLORS[bw],
                edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}-bit (k={bw//8})"
            )
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2, v + max_v * 0.015,
                    f"{v:.1f}×" if v >= 10 else f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                    color=BIT_COLORS[bw], rotation=90,
                )
        ax.axhline(1.0, color=FG_MUTED, lw=1.0, ls=":", alpha=0.85, label="1.0× (raw)")
        ax.set_xticks(x)
        ax.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.6, color=FG_TEXT)
        ax.set_ylim(0, max_v * 1.29)
        if p_i == 0:
            ax.set_ylabel("Compression ratio (raw / sent)", fontsize=8.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=10)
        ax.legend(loc="upper left", fontsize=6.9, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"Compression Ratio: 8-, 16-, 32-, and 64-Bit Image Batches ({frames} frames, 128×96 RGB, temporal diff, 0 CRC errors)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "02_compression_ratio_8_16_32_64.png"), bbox_inches="tight")
    plt.close(fig)


def plot_03_alphabet_and_wire_breakdown(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.0, 1.25], wspace=0.27,
                           left=0.055, right=0.985, top=0.82, bottom=0.14)

    # Panel A: Unique symbols per batch (log scale) + Stress peak crossing 2^15!
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    for pk, col, mk, lbl in [
        ("natur_solnedgang", C_64, "o", "Sunset (mean)"),
        ("natur_fossefall", C_32, "s", "Waterfall (mean)"),
        ("natur_nordlys", C_PURP, "^", "Aurora (mean)"),
        ("stress", C_YEL, "D", "Stress (mean)"),
        ("dynamisk", C_8, "v", "Dynamic (mean)"),
        ("rolig", C_16, "P", "Calm (mean)"),
    ]:
        ys = [idx[("pure_tdiff", pk, bw)]["avg_unique_syms"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, ys, marker=mk, lw=1.85, markersize=5.6, color=col, label=lbl)

    # Peak batch line for Stress demonstrating U > 2^15 = 32,768 empirically
    stress_max = [idx[("pure_tdiff", "stress", bw)]["max_unique_syms"] for bw in BIT_WIDTHS]
    ax1.plot(BIT_WIDTHS, stress_max, ls="--", marker="*", lw=1.35, markersize=7.0,
             color="#fde047", alpha=0.95, label="Stress (max batch)")
    ax1.annotate("33,193", xy=(32, 33193), xytext=(23.5, 48000),
                 fontsize=6.1, fontweight="bold", color="#fde047",
                 arrowprops=dict(arrowstyle="->", color="#fde047", lw=0.8))
    ax1.annotate("36,648", xy=(64, 36648), xytext=(52.0, 50500),
                 fontsize=6.1, fontweight="bold", color="#fde047",
                 arrowprops=dict(arrowstyle="->", color="#fde047", lw=0.8))

    ax1.axhline(36864, color=FG_MUTED, lw=1.0, ls="--", alpha=0.85)
    ax1.text(7.5, 40500, "N = 36,864", fontsize=6.3, color=FG_MUTED)
    ax1.axhline(32768, color=C_64, lw=0.95, ls=":", alpha=0.85)
    ax1.text(7.5, 24500, "2¹⁵ = 32,768 (15b cap!)", fontsize=6.1, color=C_64)

    ax1.set_yscale("log")
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax1.set_xlim(5.5, 67.5)
    ax1.set_ylim(15, 85000)
    ax1.set_ylabel("Unique symbols per batch (log scale)", fontsize=8.6)
    ax1.set_title("A. Curse of Dimensionality:\nUnique 8k-Bit Words per Batch", fontsize=9.3, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=6.2, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Singleton share (%)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    for bw, off in zip(BIT_WIDTHS, [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]):
        vals = [idx[("pure_tdiff", pk, bw)]["avg_singleton_pct"] for pk in PRESET_ORDER]
        ax2.bar(x + off, vals, width=w * 0.92, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Share of unique words with count = 1 (%)", fontsize=8.5)
    ax2.set_title("B. Singleton Share (count == 1)\nin Pure Batch-DCH", fontsize=9.3, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: Stacked wire breakdown (MiB) for Sunset vs Calm
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    cats, data_mb, tbl_mb, hdr_mb = [], [], [], []
    for pk, tag in [("natur_solnedgang", "Sun"), ("rolig", "Calm")]:
        for bw in BIT_WIDTHS:
            r = idx[("pure_tdiff", pk, bw)]
            cats.append(f"{tag}\n{bw}b")
            data_mb.append(r["data_bytes"] / (1024 * 1024))
            tbl_mb.append(r["table_bytes"] / (1024 * 1024))
            hdr_mb.append(r["header_bytes"] / (1024 * 1024))
    raw_mb = idx[("pure_tdiff", "natur_solnedgang", 8)]["raw_bytes"] / (1024 * 1024)

    xc = np.arange(len(cats))
    b_d, b_t, b_h = np.array(data_mb), np.array(tbl_mb), np.array(hdr_mb)
    ax3.bar(xc, b_d, color=C_8, edgecolor=BG_ROOT, label="Compressed image data")
    ax3.bar(xc, b_t, bottom=b_d, color=C_32, edgecolor=BG_ROOT, label="Codebook / Δ-table")
    ax3.bar(xc, b_h, bottom=b_d + b_t, color=C_PURP, edgecolor=BG_ROOT, label="DHVB headers (32 B)")
    ax3.axhline(raw_mb, color=C_64, lw=1.3, ls="--", label=f"Uncompressed raw ({raw_mb:.2f} MiB)")
    ax3.axvline(3.5, color=FG_MUTED, lw=0.9, ls=":")
    for xi, tot in zip(xc, b_d + b_t + b_h):
        ax3.text(xi, tot + 0.06, f"{tot:.2f}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=FG_TEXT)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.6, color=FG_TEXT)
    ax3.set_ylabel("Total transferred over TCP [MiB]", fontsize=8.6)
    ax3.set_ylim(0, max(raw_mb, (b_d + b_t + b_h).max()) * 1.19)
    ax3.set_title("C. Wire Breakdown (Pure Batch-DCH):\nNature (Sunset) vs. Calm", fontsize=9.3, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", fontsize=6.7, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        f"Why 32/64-Bit Wins on Calm Scenes but Suffers Table Explosion on Natural Video ({frames} frames)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "03_alphabet_explosion_and_overhead.png"), bbox_inches="tight")
    plt.close(fig)


def plot_04_shannon_floor_and_raw_vs_tdiff(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.3, 5.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.26, left=0.055, right=0.985, top=0.82, bottom=0.14)

    # Panel A: Breaking the 1 bit/byte floor on Calm & Dynamic
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    floors = [1.0, 0.5, 0.25, 0.125]
    ax1.plot(BIT_WIDTHS, floors, ":o", color=FG_MUTED, lw=1.4, markersize=4.5, label="Huffman floor 1/k b/B")
    for pk, col, nm in [("rolig", C_16, "Calm"), ("dynamisk", C_8, "Dynamic")]:
        l_bpb = [idx[("pure_tdiff", pk, bw)]["code_len_bpb"] for bw in BIT_WIDTHS]
        w_bpb = [idx[("pure_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, l_bpb, "-s", color=col, lw=2.0, markersize=5.5, label=f"{nm}: payload L̄/k")
        ax1.plot(BIT_WIDTHS, w_bpb, "--^", color=col, lw=1.5, markersize=5.0, alpha=0.85, label=f"{nm}: total wire b/B")
    ax1.axhline(1.0, color=C_64, lw=0.9, ls="--", alpha=0.65)
    ax1.text(63, 1.03, "8-bit limit (1.0 b/B)", fontsize=6.4, color=C_64, ha="right")
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax1.set_ylabel("Bits per original byte [b/B]", fontsize=8.6)
    ax1.set_ylim(0, 1.85)
    ax1.set_title("A. Breaking the 1 bit/byte Huffman Floor\n(Calm & Dynamic, with temporal diff)", fontsize=9.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Zoomed natural-video wire b/B (Pure vs Escape)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    for pk, col, nm in [
        ("natur_solnedgang", C_64, "Sunset"),
        ("natur_nordlys", C_PURP, "Aurora"),
        ("natur_fossefall", C_32, "Waterfall"),
    ]:
        wp = [idx[("pure_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        we = [idx[("escape_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        ax2.plot(BIT_WIDTHS, wp, "-o", color=col, lw=1.9, label=f"{nm} (pure)")
        ax2.plot(BIT_WIDTHS, we, "--x", color=col, lw=1.5, alpha=0.9, label=f"{nm} (escape)")
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax2.set_ylabel("Total TCP wire [bit/byte]", fontsize=8.6)
    ax2.set_ylim(2.7, 5.65)
    ax2.set_title("B. Natural Video: Total Wire b/B (raw = 8.0)\nPure DCH vs. Hybrid Escape-DCH", fontsize=9.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: Raw pixels (no temporal diff) total compression ratio
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_r = max(idx[("pure_raw", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS for pk in PRESET_ORDER)
    for bw, off in zip(BIT_WIDTHS, [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]):
        vals = [idx[("pure_raw", pk, bw)]["ratio_wire"] for pk in PRESET_ORDER]
        bars = ax3.bar(x + off, vals, width=w * 0.92, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}b")
        for rect, v in zip(bars, vals):
            ax3.text(rect.get_x() + rect.get_width() / 2, v + max_r * 0.016,
                     f"{v:.2f}×" if v < 10 else f"{v:.1f}×",
                     ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                     color=BIT_COLORS[bw], rotation=90)
    ax3.axhline(1.0, color=FG_MUTED, lw=1.0, ls=":", alpha=0.85, label="1.0× (raw)")
    ax3.set_xticks(x)
    ax3.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax3.set_ylim(0, max_r * 1.29)
    ax3.set_ylabel("Total TCP compression ratio", fontsize=8.6)
    ax3.set_title("C. WITHOUT Temporal Diff (Raw Pixels)\n8k-Bit Exploits Multi-Information Directly", fontsize=9.2, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", fontsize=6.9, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"Information Theory in Practice: 1/k Floor, Hybrid Escape, and Raw Pixel Batches ({frames} frames)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "04_shannon_floor_and_entropy.png"), bbox_inches="tight")
    plt.close(fig)


def plot_05_mdl_and_singleton_crossover(idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.27,
                           left=0.055, right=0.985, top=0.82, bottom=0.14)
    N = 128 * 96 * 3
    log2_n = math.log2(N)

    # Panel A: Finite-sample empirical entropy ceiling min(8, log2(N)/k) vs observed H_k/k and total wire
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    caps = [min(8.0, log2_n / (bw // 8)) for bw in BIT_WIDTHS]
    ax1.fill_between(BIT_WIDTHS, caps, 8.2, color=C_64, alpha=0.10, label="Forbidden region > log₂(N)/k")
    ax1.plot(BIT_WIDTHS, caps, "--o", color=C_64, lw=2.0, markersize=5.5,
             label="White-noise cap min(8, 15.17/k)")
    for (var, pk), col, mk, ls, lbl in [
        (("pure_raw", "natur_solnedgang"), C_YEL, "s", "-", "Sunset raw Ĥ/k"),
        (("pure_tdiff", "natur_nordlys"), C_PURP, "^", "-", "Aurora ΔF Ĥ/k"),
        (("pure_tdiff", "natur_nordlys"), C_PURP, "^", ":", "Aurora ΔF total wire b/B"),
        (("pure_raw", "natur_solnedgang"), C_YEL, "s", ":", "Sunset raw total wire b/B"),
    ]:
        field = "wire_bpb" if ls == ":" else "entropy_bpb"
        ys = [idx[(var, pk, bw)][field] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=1.7, markersize=5.0, color=col, label=lbl)
    ax1.annotate("1.896 b/B\n(4.22× fake!)", xy=(64, log2_n / 8), xytext=(45.5, 0.55),
                 fontsize=6.3, fontweight="bold", color=C_64,
                 arrowprops=dict(arrowstyle="->", color=C_64, lw=0.9))
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax1.set_ylim(0, 8.2)
    ax1.set_ylabel("Bits per original byte [b/B]", fontsize=8.6)
    ax1.set_title("A. Finite-Sample Entropy Illusion\nMDL Splits Bits Into Table + Data", fontsize=9.3, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.0, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: 64-bit per-singleton marginal bit cost & Stirling bound
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    targets = [
        ("natur_nordlys", "Aurora\n64b"),
        ("natur_fossefall", "Waterfall\n64b"),
        ("natur_solnedgang", "Sunset\n64b"),
        ("stress", "Stress\n64b"),
    ]
    x = np.arange(len(targets))
    w = 0.25
    stirling_vals, pure_tbl_sym, pure_total_sing, esc_total_sing = [], [], [], []
    for pk, _ in targets:
        rp = idx[("pure_tdiff", pk, 64)]
        u = rp["avg_unique_syms"]
        tbl_b = (rp["table_bytes"] / 11.0) * 8.0 / u
        pure_tbl_sym.append(tbl_b - 5.0)
        stirling_vals.append(64.0 - math.log2(u) + math.log2(math.e))
        pure_total_sing.append(tbl_b + log2_n)
        n_sing = u * (rp["avg_singleton_pct"] / 100.0)
        p_esc = n_sing / N
        esc_total_sing.append(64.0 - math.log2(p_esc))

    b1 = ax2.bar(x - w, pure_tbl_sym, width=w * 0.9, color=C_8, edgecolor=BG_ROOT,
                 label="Pure gap key cost (excl. 5b len)")
    b2 = ax2.bar(x, pure_total_sing, width=w * 0.9, color=C_32, edgecolor=BG_ROOT,
                 label="Pure singleton (table + ~15.2b code)")
    b3 = ax2.bar(x + w, esc_total_sing, width=w * 0.9, color=C_64, edgecolor=BG_ROOT,
                 label="Escape singleton (64b + l_ESC)")
    # Plot Stirling marker on top of key cost bars
    ax2.scatter(x - w, stirling_vals, marker="_", s=340, linewidths=2.6, color=C_YEL,
                zorder=5, label="Uniform Stirling bound log₂C(2⁶⁴,U)/U")

    for bars, col, is_key in [(b1, C_8, True), (b2, C_32, False), (b3, C_64, False)]:
        for i_bar, rect in enumerate(bars):
            v = rect.get_height()
            y_txt = max(v, stirling_vals[i_bar] + 0.8) + 1.1 if (is_key and abs(v - stirling_vals[i_bar]) < 5.0) else v + 1.0
            ax2.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col, rotation=90)

    ax2.annotate("Crossover!\nPure > Escape", xy=(3.0, pure_total_sing[3]), xytext=(2.08, 79.0),
                 fontsize=6.4, fontweight="bold", color=C_16,
                 arrowprops=dict(arrowstyle="->", color=C_16, lw=1.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels([t[1] for t in targets], fontsize=8.0, color=FG_TEXT)
    ax2.set_ylim(0, 91)
    ax2.set_ylabel("Marginal bits per 64-bit symbol", fontsize=8.6)
    ax2.set_title("B. Theorem 5: 64-Bit Singleton Crossover\nVarint-Gap Key Clustering vs. Raw Escape", fontsize=9.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=5.8, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Mode distribution (KEEP / DELTA / FULL) on Aurora & Sunset: Pure vs Escape
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    cats, pk_keep, pk_delta, pk_full = [], [], [], []
    for bw in BIT_WIDTHS:
        for var, vtag in [("pure_tdiff", "P"), ("escape_tdiff", "E")]:
            # Average across the 3 nature videos
            k_sum = sum(idx[(var, pk, bw)]["modes_keep"] for pk in ("natur_nordlys", "natur_fossefall", "natur_solnedgang"))
            d_sum = sum(idx[(var, pk, bw)]["modes_delta"] for pk in ("natur_nordlys", "natur_fossefall", "natur_solnedgang"))
            f_sum = sum(idx[(var, pk, bw)]["modes_full"] for pk in ("natur_nordlys", "natur_fossefall", "natur_solnedgang"))
            tot = max(1, k_sum + d_sum + f_sum)
            cats.append(f"{bw}b\n{vtag}")
            pk_keep.append(100.0 * k_sum / tot)
            pk_delta.append(100.0 * d_sum / tot)
            pk_full.append(100.0 * f_sum / tot)

    xm = np.arange(len(cats))
    ak, ad, af = np.array(pk_keep), np.array(pk_delta), np.array(pk_full)
    ax3.bar(xm, ak, color=C_16, edgecolor=BG_ROOT, label="KEEP_PREV (0 B)")
    ax3.bar(xm, ad, bottom=ak, color=C_8, edgecolor=BG_ROOT, label="DELTA_UPDATE")
    ax3.bar(xm, af, bottom=ak + ad, color=C_64, edgecolor=BG_ROOT, label="FULL_TABLE")
    for sep in (1.5, 3.5, 5.5):
        ax3.axvline(sep, color=FG_MUTED, lw=0.8, ls=":")
    ax3.annotate("59.8% KEEP!\n(table 0.8–2.6%)", xy=(3, 59.8), xytext=(3.85, 70.0),
                 fontsize=6.1, fontweight="bold", color=C_16,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_ROOT, edgecolor=C_16, lw=0.9, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color=C_16, lw=1.0))
    ax3.set_xticks(xm)
    ax3.set_xticklabels(cats, fontsize=7.4, color=FG_TEXT)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Share of batches across 3 nature clips (%)", fontsize=8.4)
    ax3.set_title("C. Codebook Mode Distribution (P=Pure, E=Esc)\nEscape Revives KEEP_PREV at 8 & 16-Bit", fontsize=9.1, fontweight="bold", pad=10)
    ax3.legend(loc="upper center", fontsize=6.1, facecolor=BG_PANEL, edgecolor=BORDER, ncol=3)

    fig.suptitle(
        "Mathematical Mechanics: Finite-Sample Entropy Cap, Singleton Cost Crossover, and Mode Selection",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "05_mdl_and_singleton_crossover.png"), bbox_inches="tight")
    plt.close(fig)


def plot_06_throughput_and_anomaly(data: dict, idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(14.8, 8.6))
    gs = gridspec.GridSpec(2, 2, wspace=0.22, hspace=0.31,
                           left=0.055, right=0.985, top=0.89, bottom=0.07)

    # Panel A: Effective TCP throughput — Pure vs Escape at 8/16/32/64-bit
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_f = max(idx[(v, pk, bw)]["effective_fps"]
                for v in ("pure_tdiff", "escape_tdiff")
                for pk in PRESET_ORDER for bw in BIT_WIDTHS)
    for bw, off in zip(BIT_WIDTHS, [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]):
        vp = [idx[("pure_tdiff", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        ve = [idx[("escape_tdiff", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        ax1.bar(x + off, vp, width=w * 0.90, color=BIT_COLORS[bw], edgecolor=BG_ROOT,
                alpha=0.90, label=f"{bw}b Pure")
        ax1.scatter(x + off, ve, marker="^", s=34, color="#ffffff",
                    edgecolor=BIT_COLORS[bw], linewidths=1.1, zorder=5,
                    label="Escape FPS (▲)" if bw == 8 else None)
    ax1.axhline(15.0, color=C_YEL, lw=1.1, ls="--", alpha=0.88, label="Target FPS (15)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.6, color=FG_TEXT)
    ax1.set_ylim(0, max_f * 1.18)
    ax1.set_ylabel("Effective throughput [FPS]", fontsize=8.7)
    ax1.set_title("A. Live TCP Throughput (Server + TCP + Client)\nBars: Pure Batch-DCH  |  ▲ Markers: Hybrid Escape-DCH", fontsize=9.4, fontweight="bold", pad=9)
    ax1.legend(loc="upper left", fontsize=6.7, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Theorem 6 — Anomaly contrast decay R(k) vs naive 1 + (R(1)-1)/k
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    ks = [1, 2, 4, 8]
    curves = [
        ("pure_tdiff:dynamisk", 30, C_8, "o", "Dynamic f=30 (scene cut)"),
        ("pure_tdiff:dynamisk", 60, C_16, "s", "Dynamic f=60 (scene cut)"),
        ("escape_tdiff:natur_solnedgang", 54, C_64, "^", "Sunset f=54 (lightning)"),
    ]
    for tk, target, col, mk, lbl in curves:
        obs_r = []
        for bw in BIT_WIDTHS:
            rows = data["traces"][tk][str(bw)]
            hit = [r for r in rows if r["f_start"] <= target <= r["f_end"]][0]
            med = sorted(r["wire_per_frame"] for r in rows[1:])[len(rows[1:]) // 2]
            obs_r.append(hit["wire_per_frame"] / med)
        r1 = obs_r[0]
        naive_r = [1.0 + (r1 - 1.0) / k for k in ks]
        ax2.plot(ks, obs_r, "-", marker=mk, lw=2.0, markersize=6.0, color=col, label=f"{lbl}: observed R(k)")
        ax2.plot(ks, naive_r, "--", lw=1.25, color=col, alpha=0.65, label=f"{lbl}: naive 1+(R₁−1)/k")
    ax2.axhline(1.0, color=FG_MUTED, lw=0.9, ls=":", alpha=0.8)
    ax2.set_xticks(ks)
    ax2.set_xticklabels(["k=1\n(8b)", "k=2\n(16b)", "k=4\n(32b)", "k=8\n(64b)"], fontsize=8.2)
    ax2.set_xlabel("Frames per batch (k)", fontsize=8.7)
    ax2.set_ylabel("Peak / median wire ratio R(k)", fontsize=8.7)
    ax2.set_ylim(0.85, 4.25)
    ax2.set_title("B. Theorem 6: Anomaly Contrast Attenuation\nObserved R(k) Exceeds Naive 1/k as S₀(k) Drops", fontsize=9.4, fontweight="bold", pad=9)
    ax2.legend(loc="upper right", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER, ncol=1)

    def plot_step_trace(ax: plt.Axes, trace_dict: dict, title: str, markers: list) -> None:
        style_ax(ax)
        for bw in BIT_WIDTHS:
            rows = trace_dict[str(bw)]
            xs, ys = [], []
            for r in rows:
                xs.extend([r["f_start"], r["f_end"] + 1])
                ys.extend([r["wire_per_frame"] / 1024.0, r["wire_per_frame"] / 1024.0])
            ax.plot(xs, ys, lw=1.65 if bw in (8, 64) else 1.25, color=BIT_COLORS[bw],
                    alpha=0.92, label=f"{bw}-bit (k={bw//8})")
        for fm, lbl in markers:
            ax.axvline(fm, color=C_YEL, lw=1.1, ls=":", alpha=0.9)
            ax.text(fm + 1.4, ax.get_ylim()[1] * 0.92, lbl, fontsize=7.1,
                    color=C_YEL, fontweight="bold", ha="left")
        ax.set_xlim(0, data["meta"]["frames"])
        ax.set_xlabel("Frame index t", fontsize=8.7)
        ax.set_ylabel("Wire per frame [KiB]", fontsize=8.7)
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=9)
        ax.legend(loc="upper right", fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER)

    ax3 = fig.add_subplot(gs[1, 0])
    plot_step_trace(
        ax3, data["traces"]["pure_tdiff:dynamisk"],
        "C. Temporal Smearing: Dynamic Scene Cuts (f=30, f=60, Pure DCH)",
        [(30, "f=30"), (60, "f=60")]
    )

    ax4 = fig.add_subplot(gs[1, 1])
    plot_step_trace(
        ax4, data["traces"]["escape_tdiff:natur_solnedgang"],
        "D. Temporal Smearing: Sunset Lightning Flash (f=54, Escape DCH)",
        [(54, "Lightning f=54")]
    )

    fig.suptitle(
        "Streaming Throughput (FPS) and Anomaly Detection Resolution Under Batching (k = 1, 2, 4, 8)",
        fontsize=13.2, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "06_throughput_and_anomaly_resolution.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    idx = index_rows(data["summary"])
    frames = data["meta"]["frames"]
    plot_01_bit_lane_packing_and_protocol()
    plot_02_compression_ratios(idx, frames)
    plot_03_alphabet_and_wire_breakdown(idx, frames)
    plot_04_shannon_floor_and_raw_vs_tdiff(idx, frames)
    plot_05_mdl_and_singleton_crossover(idx)
    plot_06_throughput_and_anomaly(data, idx)
    print("Saved 6 English IEEE figures to:", CHART_DIR)


if __name__ == "__main__":
    main()
