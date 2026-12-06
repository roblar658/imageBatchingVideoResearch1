#!/usr/bin/env python3
"""
Genererer 4 mørke, publikasjonsklare diagrammer i results/charts/ basert på
results/experiment_results.json fra 8/16/32/64-bit batch-eksperimentene.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# Samme fargepalett som delta_huffman_video_natur GUI
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"     # 8-bit  (himmelblå)
C_16 = "#10b981"    # 16-bit (smaragdgrønn)
C_32 = "#f59e0b"    # 32-bit (rav / oransje)
C_64 = "#f43f5e"    # 64-bit (rødrosa)
C_PURP = "#a78bfa"  # lilla
C_CYAN = "#22d3ee"  # cyan
C_YEL = "#facc15"   # gul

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
    "natur_nordlys": "Nordlys\n(natur)",
    "natur_fossefall": "Fossefall\n(natur)",
    "natur_solnedgang": "Solnedgang\n(natur)",
    "dynamisk": "Dynamisk\n(synt.)",
    "rolig": "Rolig\n(synt.)",
    "stress": "Stress\n(synt.)",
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
    "savefig.dpi": 190,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="--", alpha=0.35, color=BORDER)
    ax.tick_params(colors=FG_MUTED, labelsize=8.4)


def index_rows(summary: List[dict]) -> Dict[tuple, dict]:
    return {(r["variant"], r["preset"], r["bit_width"]): r for r in summary}


def plot_01_compression_ratios(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.985, top=0.82, bottom=0.14)

    panels = [
        ("pure_tdiff", "ratio_wire", "A. Ren Batch-DCH — Total TCP-rate\n(inkl. header + kodebok/Δ-tabell)"),
        ("escape_tdiff", "ratio_wire", "B. Hybrid Escape-DCH — Total TCP-rate\n(singletons via ESCAPE + rå literal)"),
        ("pure_tdiff", "ratio_payload_only", "C. Kun bildedata-payload (UTEN tabell)\n(viser empirisk entropi-illusjon ved 32/64b)"),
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
                    rect.get_x() + rect.get_width() / 2, v + max_v * 0.014,
                    f"{v:.1f}×" if v >= 10 else f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=5.7, fontweight="bold",
                    color=BIT_COLORS[bw], rotation=90,
                )
        ax.axhline(1.0, color=FG_MUTED, lw=1.0, ls=":", alpha=0.85, label="1.0× (rå)")
        ax.set_xticks(x)
        ax.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.6, color=FG_TEXT)
        ax.set_ylim(0, max_v * 1.28)
        if p_i == 0:
            ax.set_ylabel("Kompresjonsrate (rå / sendt)", fontsize=8.8)
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=10)
        ax.legend(loc="upper left", fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"Kompresjonsrate: 8-, 16-, 32- og 64-bits Bilde-Batches ({frames} bilder, 128×96 RGB, temporal diff, 0 CRC-feil)",
        fontsize=13.2, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "01_compression_ratio_8_16_32_64.png"), bbox_inches="tight")
    plt.close(fig)


def plot_02_alphabet_and_wire_breakdown(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.0, 1.25], wspace=0.27, left=0.055, right=0.985, top=0.82, bottom=0.14)

    # Panel A: Unique symbols per batch (log scale)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    for pk, col, mk, lbl in [
        ("natur_solnedgang", C_64, "o", "Solnedgang (natur)"),
        ("natur_fossefall", C_32, "s", "Fossefall (natur)"),
        ("natur_nordlys", C_PURP, "^", "Nordlys (natur)"),
        ("stress", C_YEL, "D", "Stress (synt.)"),
        ("dynamisk", C_8, "v", "Dynamisk (synt.)"),
        ("rolig", C_16, "P", "Rolig (synt.)"),
    ]:
        ys = [idx[("pure_tdiff", pk, bw)]["avg_unique_syms"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, ys, marker=mk, lw=1.9, markersize=6, color=col, label=lbl)
    ax1.axhline(36864, color=FG_MUTED, lw=1.0, ls="--", alpha=0.85)
    ax1.text(8.5, 39500, "Maks posisjoner/batch = 36 864", fontsize=6.7, color=FG_MUTED)
    ax1.axhline(32768, color=C_64, lw=0.9, ls=":", alpha=0.8)
    ax1.text(63, 25000, "2¹⁵ = 32 768 (15-bit grense!)", fontsize=6.3, color=C_64, ha="right")
    ax1.set_yscale("log")
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax1.set_ylim(15, 70000)
    ax1.set_ylabel("Snitt unike symboler per batch (log)", fontsize=8.7)
    ax1.set_title("A. Dimensjonalitetens forbannelse:\nUnike 8k-bits ord per batch", fontsize=9.4, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=6.7, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Singleton share (%)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    for bw, off in zip(BIT_WIDTHS, [-1.5*w, -0.5*w, 0.5*w, 1.5*w]):
        vals = [idx[("pure_tdiff", pk, bw)]["avg_singleton_pct"] for pk in PRESET_ORDER]
        ax2.bar(x + off, vals, width=w*0.92, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Andel unike ord med frekvens = 1 (%)", fontsize=8.6)
    ax2.set_title("B. Singleton-andel (count == 1)\ni ren Batch-DCH", fontsize=9.4, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: Stacked wire breakdown (MB) for Solnedgang vs Rolig (pure_tdiff vs escape_tdiff)
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    cats = []
    data_mb = []
    tbl_mb = []
    hdr_mb = []
    for pk, tag in [("natur_solnedgang", "Sol"), ("rolig", "Rolig")]:
        for bw in BIT_WIDTHS:
            r = idx[("pure_tdiff", pk, bw)]
            cats.append(f"{tag}\n{bw}b")
            data_mb.append(r["data_bytes"] / (1024 * 1024))
            tbl_mb.append(r["table_bytes"] / (1024 * 1024))
            hdr_mb.append(r["header_bytes"] / (1024 * 1024))
    raw_mb = idx[("pure_tdiff", "natur_solnedgang", 8)]["raw_bytes"] / (1024 * 1024)

    xc = np.arange(len(cats))
    b_d = np.array(data_mb)
    b_t = np.array(tbl_mb)
    b_h = np.array(hdr_mb)
    ax3.bar(xc, b_d, color=C_8, edgecolor=BG_ROOT, label="Komprimert bildedata")
    ax3.bar(xc, b_t, bottom=b_d, color=C_32, edgecolor=BG_ROOT, label="Kodebok / Δ-tabell")
    ax3.bar(xc, b_h, bottom=b_d + b_t, color=C_PURP, edgecolor=BG_ROOT, label="DHVB-headere (32 B)")
    ax3.axhline(raw_mb, color=C_64, lw=1.3, ls="--", label=f"Ukomprimert rådata ({raw_mb:.2f} MiB)")
    ax3.axvline(3.5, color=FG_MUTED, lw=0.9, ls=":")
    for xi, tot in zip(xc, b_d + b_t + b_h):
        ax3.text(xi, tot + 0.06, f"{tot:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=FG_TEXT)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.6, color=FG_TEXT)
    ax3.set_ylabel("Total overført over TCP [MiB]", fontsize=8.7)
    ax3.set_ylim(0, max(raw_mb, (b_d + b_t + b_h).max()) * 1.18)
    ax3.set_title("C. Wire-fordeling (ren Batch-DCH):\nNatur (Solnedgang) vs. Rolig", fontsize=9.4, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", fontsize=6.8, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        f"Hvorfor 32/64-bit Vinner på Rolige Scener men Eksploderer på Støyrik Naturvideo ({frames} bilder)",
        fontsize=13.2, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "02_alphabet_explosion_and_overhead.png"), bbox_inches="tight")
    plt.close(fig)


def plot_03_shannon_floor_and_raw_vs_tdiff(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.2, 5.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.26, left=0.055, right=0.985, top=0.82, bottom=0.14)

    # Panel A: Breaking the 1 bit/byte floor on rolig & dynamisk
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    floors = [1.0, 0.5, 0.25, 0.125]
    ax1.plot(BIT_WIDTHS, floors, ":o", color=FG_MUTED, lw=1.4, markersize=4.5, label="Huffman-gulv 1/k bit/B")
    for pk, col, nm in [("rolig", C_16, "Rolig"), ("dynamisk", C_8, "Dynamisk")]:
        l_bpb = [idx[("pure_tdiff", pk, bw)]["code_len_bpb"] for bw in BIT_WIDTHS]
        w_bpb = [idx[("pure_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, l_bpb, "-s", color=col, lw=2.0, markersize=5.5, label=f"{nm}: data L̄/k")
        ax1.plot(BIT_WIDTHS, w_bpb, "--^", color=col, lw=1.5, markersize=5.0, alpha=0.85, label=f"{nm}: total wire b/B")
    ax1.axhline(1.0, color=C_64, lw=0.9, ls="--", alpha=0.65)
    ax1.text(63, 1.03, "8-bit grense (1.0 b/B)", fontsize=6.4, color=C_64, ha="right")
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax1.set_ylabel("Bit per original byte [b/B]", fontsize=8.7)
    ax1.set_ylim(0, 1.85)
    ax1.set_title("A. Bryter 1 bit/byte Huffman-gulvet\n(Rolig & Dynamisk, med temporal diff)", fontsize=9.3, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.5, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Wire bits/byte across all presets (pure_tdiff vs escape_tdiff at 8/16/32/64)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    for pk, col, nm in [
        ("natur_solnedgang", C_64, "Solnedgang"),
        ("natur_nordlys", C_PURP, "Nordlys"),
        ("natur_fossefall", C_32, "Fossefall"),
    ]:
        wp = [idx[("pure_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        we = [idx[("escape_tdiff", pk, bw)]["wire_bpb"] for bw in BIT_WIDTHS]
        ax2.plot(BIT_WIDTHS, wp, "-o", color=col, lw=1.9, label=f"{nm} (ren)")
        ax2.plot(BIT_WIDTHS, we, "--x", color=col, lw=1.5, alpha=0.9, label=f"{nm} (escape)")
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8-bit\n(k=1)", "16-bit\n(k=2)", "32-bit\n(k=4)", "64-bit\n(k=8)"], fontsize=8.0)
    ax2.set_ylabel("Total TCP wire [bit/byte]", fontsize=8.7)
    ax2.set_ylim(2.7, 5.65)
    ax2.set_title("B. Naturvideo: Total wire b/B (rå = 8.0 b/B)\nRen DCH vs. Hybrid Escape-DCH", fontsize=9.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=6.5, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: RAW pixels (no temporal diff) total compression ratio
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_r = max(idx[("pure_raw", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS for pk in PRESET_ORDER)
    for bw, off in zip(BIT_WIDTHS, [-1.5*w, -0.5*w, 0.5*w, 1.5*w]):
        vals = [idx[("pure_raw", pk, bw)]["ratio_wire"] for pk in PRESET_ORDER]
        bars = ax3.bar(x + off, vals, width=w*0.92, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}b")
        for rect, v in zip(bars, vals):
            ax3.text(rect.get_x() + rect.get_width()/2, v + max_r * 0.016, f"{v:.2f}×" if v < 10 else f"{v:.1f}×",
                     ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=BIT_COLORS[bw], rotation=90)
    ax3.axhline(1.0, color=FG_MUTED, lw=1.0, ls=":", alpha=0.85, label="1.0× (rå)")
    ax3.set_xticks(x)
    ax3.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax3.set_ylim(0, max_r * 1.28)
    ax3.set_ylabel("Total TCP-kompresjonsrate", fontsize=8.7)
    ax3.set_title("C. UTEN temporal diff (rå piksler)\n8k-bit utnytter korrelasjon direkte!", fontsize=9.3, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"Informasjonsteori i Praksis: 1/k-Gulv, Hybrid Escape og Rå Piksel-Batches ({frames} bilder)",
        fontsize=13.2, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "03_shannon_floor_and_entropy.png"), bbox_inches="tight")
    plt.close(fig)


def plot_04_throughput_and_anomaly(data: dict, idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.25, left=0.055, right=0.985, top=0.82, bottom=0.14)

    # Panel A: Effective FPS over real TCP
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_f = 0.0
    for bw, off in zip(BIT_WIDTHS, [-1.5*w, -0.5*w, 0.5*w, 1.5*w]):
        vals = [idx[("pure_tdiff", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        max_f = max(max_f, max(vals))
        ax1.bar(x + off, vals, width=w*0.92, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}b")
    ax1.axhline(15.0, color=C_YEL, lw=1.1, ls="--", alpha=0.85, label="Mål-FPS (15)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax1.set_ylim(0, max_f * 1.18)
    ax1.set_ylabel("Effektiv gjennomstrømming [FPS]", fontsize=8.7)
    ax1.set_title("A. TCP-hastighet (bilder/sek)\nRen Batch-DCH (server + TCP + klient)", fontsize=9.3, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    def plot_step_trace(ax: plt.Axes, trace_dict: dict, title: str, markers: list) -> None:
        style_ax(ax)
        for bw in BIT_WIDTHS:
            rows = trace_dict[str(bw)]
            xs = []
            ys = []
            for r in rows:
                xs.extend([r["f_start"], r["f_end"] + 1])
                ys.extend([r["wire_per_frame"] / 1024.0, r["wire_per_frame"] / 1024.0])
            ax.plot(xs, ys, lw=1.6 if bw in (8, 64) else 1.25, color=BIT_COLORS[bw],
                    alpha=0.92, label=f"{bw}-bit (k={bw//8})")
        for fm, lbl in markers:
            ax.axvline(fm, color=C_YEL, lw=1.1, ls=":", alpha=0.9)
            ax.text(fm + 1.5, ax.get_ylim()[1] * 0.92, lbl, fontsize=6.7, color=C_YEL, fontweight="bold", ha="left")
        ax.set_xlim(0, data["meta"]["frames"])
        ax.set_xlabel("Bildenummer t", fontsize=8.6)
        ax.set_ylabel("Wire per bilde [KiB]", fontsize=8.6)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=10)
        ax.legend(loc="upper right", fontsize=6.7, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Dynamisk scene cuts (f=30, f=60)
    ax2 = fig.add_subplot(gs[1])
    plot_step_trace(
        ax2, data["traces"]["pure_tdiff:dynamisk"],
        "B. Anomali-oppløsning: dynamisk\n(sceneskift f=30 og f=60, ren Batch-DCH)",
        [(30, "f=30"), (60, "f=60")]
    )

    # Panel C: Solnedgang lightning flash (f=54) — escape_tdiff so curves share clean scale
    ax3 = fig.add_subplot(gs[2])
    plot_step_trace(
        ax3, data["traces"]["escape_tdiff:natur_solnedgang"],
        "C. Anomali-oppløsning: solnedgang\n(lynblink f=54, Hybrid Escape-DCH)",
        [(54, "Lyn f=54")]
    )

    fig.suptitle(
        "Gjennomstrømming (FPS) og Tidsoppløsning for Anomalideteksjon ved Batching (k = 1, 2, 4, 8)",
        fontsize=13.2, fontweight="bold", y=0.96, color=FG_TEXT
    )
    fig.savefig(os.path.join(CHART_DIR, "04_throughput_and_anomaly_resolution.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    idx = index_rows(data["summary"])
    frames = data["meta"]["frames"]
    plot_01_compression_ratios(idx, frames)
    plot_02_alphabet_and_wire_breakdown(idx, frames)
    plot_03_shannon_floor_and_raw_vs_tdiff(idx, frames)
    plot_04_throughput_and_anomaly(data, idx)
    print("Lagret 4 diagrammer i:", CHART_DIR)


if __name__ == "__main__":
    main()
