"""
Tkinter GUI for Batch Delta-Kanonisk Huffman videostrømming (8, 16, 32 og 64 bit).

Beholder det samme to-fase designet som delta_huffman_video_natur, utvidet for
bit-pakkede bilde-batches w_i = sum_{j=0}^{k-1} (F_j[i] << 8j):

  FASE 1 — BARE VIDEO:
      Viser KUN videoen mens den strømmes i batches på k = bit_width // 8 bilder
      fra Server til Klient over ekte lokal TCP (127.0.0.1), uten grafer eller
      kompresjonstall underveis.

  FASE 2 — SLUTT-OPPSUMMERING MED HIGHLIGHT-GRAFER, BYTE-LANE & BILDEVISNING:
      Når hele videoen er ferdig, bytter vinduet automatisk til oppsummeringen:
        * Valg av bit-bredde (8 / 16 / 32 / 64 bit), hybrid escape-koding for
          singletons (count < 2), temporal diff, gråtone, stabilitet og egen fil.
        * 6 nøkkeltall-kort (rate, wire, tabell, unike/singletons, endringer, CRC32).
        * Samlet oppsummering (Server <-> Batch-DCH <-> Klient) med søyleoversikt.
        * Bilde- & batch-inspeksjon med klikkbar byte-lane-stripe (F0..Fk-1 + 0x00
          padding ved delvis slutt-batch), Server original vs. Klient dekodet,
          piksel-diff-visning og "Topp:"-rullegardin til høyre.
        * 3 klikkbare highlight-grafer med gult batch-vindu og bilde-markør.
        * Live 4-veis sammenligningsvindu (8 vs. 16 vs. 32 vs. 64 bit over TCP).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple

from codec.batch_huffman import (
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    MODE_NAMES,
    SUPPORTED_BIT_WIDTHS,
    max_code_bits_for_width,
)
from network.stream_nodes import (
    BatchChangeEvent,
    BatchDeltaHuffmanStreamSession,
    BatchExperimentReport,
    BatchTelemetry,
    detect_batch_change_events,
    run_batch_stream,
)
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
    frames_diff_to_ppm,
    frames_to_ppm,
)

# Mørkt, tydelig fargetema (identisk med delta_huffman_video_natur)
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BG_INPUT = "#243252"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_SERVER = "#38bdf8"   # Himmelblå (8-bit)
ACCENT_DELTA = "#f59e0b"    # Rav / Oransje (32-bit)
ACCENT_CLIENT = "#10b981"   # Smaragdgrønn (16-bit)
ACCENT_FULL = "#a78bfa"     # Lilla (baseline / full tabell)
ACCENT_SPIKE = "#f43f5e"    # Rødrosa (64-bit / spike highlight)
ACCENT_CYAN = "#22d3ee"
ACCENT_CURSOR = "#facc15"   # Gul markør for valgt bilde i grafene
BG_SPIKE_BAND = "#331424"   # Dempet rødrosa bakgrunnsbånd for highlights
BG_BATCH_BAND = "#2b2a14"   # Dempet gult bånd for valgt batch-vindu

BIT_COLORS = {8: ACCENT_SERVER, 16: ACCENT_CLIENT, 32: ACCENT_DELTA, 64: ACCENT_SPIKE}
LANE_COLORS = [
    "#0ea5e9", "#10b981", "#f59e0b", "#f43f5e",
    "#a78bfa", "#22d3ee", "#fb923c", "#e879f9",
]
BIT_OPTIONS = [
    "8-bit (k=1)",
    "16-bit (k=2)",
    "32-bit (k=4)",
    "64-bit (k=8)",
]
BIT_LABEL_TO_INT = {lbl: bw for lbl, bw in zip(BIT_OPTIONS, SUPPORTED_BIT_WIDTHS)}
BIT_INT_TO_LABEL = {bw: lbl for lbl, bw in zip(BIT_OPTIONS, SUPPORTED_BIT_WIDTHS)}


def _fmt_bytes(n: float) -> str:
    if abs(n) >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{int(round(n))} B"


@dataclass
class BatchGuiRunReport:
    """Samler BatchExperimentReport + rå/dekodede bilder for inspeksjon i Fase 2."""

    report: BatchExperimentReport
    tcp_port: int
    video_path: Optional[str]
    server_frames: List[bytes]
    client_frames: List[bytes]
    scene_labels: List[str]
    frame_to_batch: List[int]
    frame_to_lane: List[int]
    # Visuelle spike-batches (unngår at hele grafen blir rød når alle 32/64b er FULL_TABLE)
    spike_batch_indices: List[int]
    spike_events: List[BatchChangeEvent]
    all_full_table_mode: bool

    @property
    def frame_count(self) -> int:
        return len(self.server_frames)


def _select_visual_spikes(
    report: BatchExperimentReport,
) -> Tuple[List[int], List[BatchChangeEvent], bool]:
    """
    Ved 8-bit (og 16-bit escape) brukes detect_batch_change_events direkte.
    Ved høy churn på 16/32/64-bit (ren DCH) velges FULL_TABLE på nesten alle
    batches; da plukker vi ut statistiske wire-/tabell-topper slik at røde
    highlight-bånd og Topp-menyen faktisk fremhever ekte anomalier (lyn, sceneskift).
    """
    batches = report.batches
    n = len(batches)
    if n == 0:
        return [], [], False

    full_cnt = report.mode_counts.get(MODE_FULL_TABLE, 0)
    all_full = n >= 4 and (full_cnt / float(n)) >= 0.65 and len(report.change_events) >= int(n * 0.65)

    if not all_full:
        evs = list(report.change_events)
        idxs = sorted({e.batch_idx for e in evs})
        return idxs, evs, False

    wpf = [b.total_wire_bytes / max(1.0, float(b.actual_frames)) for b in batches]
    tail = wpf[1:] if n > 2 else wpf
    mean_w = sum(tail) / max(1, len(tail))
    std_w = math.sqrt(sum((x - mean_w) ** 2 for x in tail) / max(1, len(tail)))
    thresh_w = mean_w + 0.85 * std_w

    picked: Dict[int, BatchChangeEvent] = {}
    for i, b in enumerate(batches):
        reasons: List[str] = []
        sev = 0.0
        if i == 0:
            reasons.append("Start-batch")
            sev += 1.5
        if i > 0:
            jump = wpf[i] / max(1.0, wpf[i - 1])
            if jump >= 1.16 and (wpf[i] - wpf[i - 1]) >= 800.0:
                reasons.append(f"Størrelseshopp ({jump:.2f}×)")
                sev += jump * 2.2
        if wpf[i] >= thresh_w and std_w > 1.0:
            reasons.append("Høy wire/bilde")
            sev += (wpf[i] - mean_w) / max(1.0, std_w) + 1.0
        if b.delta_payload_bytes >= report.delta_threshold_bytes and i > 0:
            reasons.append("Stor kodebok")
            sev += 1.0
        if reasons:
            picked[i] = BatchChangeEvent(
                batch_idx=i,
                frame_start=b.frame_start,
                frame_end=b.frame_end,
                reason=" + ".join(reasons[:2]),
                delta_bytes=b.delta_payload_bytes,
                changed_symbols=b.changed_symbol_count,
                wire_bytes=b.total_wire_bytes,
                compression_ratio=b.compression_ratio,
                severity=sev,
            )

    # Sikre minst topp 4 etter b=0 dersom videoen er svært jevn
    if len(picked) <= 1 and n > 1:
        top_k = sorted(range(1, n), key=lambda i: wpf[i], reverse=True)[: min(4, n - 1)]
        for i in top_k:
            b = batches[i]
            picked[i] = BatchChangeEvent(
                batch_idx=i,
                frame_start=b.frame_start,
                frame_end=b.frame_end,
                reason="Topp wire/bilde",
                delta_bytes=b.delta_payload_bytes,
                changed_symbols=b.changed_symbol_count,
                wire_bytes=b.total_wire_bytes,
                compression_ratio=b.compression_ratio,
                severity=wpf[i] / max(1.0, mean_w),
            )

    idxs = sorted(picked.keys())
    evs = [picked[i] for i in idxs]
    return idxs, evs, True


def _build_gui_report(
    batches: List[BatchTelemetry],
    server_frames: List[bytes],
    client_frames: List[bytes],
    scene_labels: List[str],
    wall_ms: float,
    source_name: str,
    preset_key: str,
    video_path: Optional[str],
    width: int,
    height: int,
    channels: int,
    bit_width: int,
    temporal_diff: bool,
    escape_singletons: bool,
    stability: float,
    tcp_port: int,
) -> BatchGuiRunReport:
    mode_counts = {MODE_KEEP_PREV: 0, MODE_DELTA_UPDATE: 0, MODE_FULL_TABLE: 0}
    for b in batches:
        mode_counts[b.update_mode] = mode_counts.get(b.update_mode, 0) + 1
    events, thresh = detect_batch_change_events(batches)

    rep = BatchExperimentReport(
        preset_key=preset_key,
        source_name=source_name,
        bit_width=bit_width,
        frames_per_batch=bit_width // 8,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
        stability=stability,
        width=width,
        height=height,
        channels=channels,
        total_frames=len(server_frames),
        batches=batches,
        wall_time_ms=wall_ms,
        total_encode_ms=sum(b.server_encode_ms for b in batches),
        total_decode_ms=sum(b.client_decode_ms for b in batches),
        total_raw_bytes=sum(b.raw_bytes for b in batches),
        total_wire_bytes=sum(b.total_wire_bytes for b in batches),
        total_compressed_data_bytes=sum(b.compressed_data_bytes for b in batches),
        total_header_bytes=sum(b.header_bytes for b in batches),
        total_delta_payload_bytes=sum(b.delta_payload_bytes for b in batches),
        total_full_table_candidate_bytes=sum(b.full_table_candidate_bytes for b in batches),
        total_pure_single_batch_wire_bytes=sum(b.pure_single_batch_wire_bytes for b in batches),
        crc_failures=sum(1 for b in batches if not b.crc_ok),
        mode_counts=mode_counts,
        change_events=events,
        delta_threshold_bytes=thresh,
    )

    f2b: List[int] = []
    f2l: List[int] = []
    for b_idx, b in enumerate(batches):
        for lane in range(b.actual_frames):
            f2b.append(b_idx)
            f2l.append(lane)

    spike_idxs, spike_evs, all_full = _select_visual_spikes(rep)
    return BatchGuiRunReport(
        report=rep,
        tcp_port=tcp_port,
        video_path=video_path,
        server_frames=server_frames,
        client_frames=client_frames,
        scene_labels=scene_labels,
        frame_to_batch=f2b,
        frame_to_lane=f2l,
        spike_batch_indices=spike_idxs,
        spike_events=spike_evs,
        all_full_table_mode=all_full,
    )


class BatchVideoThenSummaryApp:
    """
    Fase 1: Kjører videoen rent i batches (kun video synlig).
    Fase 2: Viser slutt-oppsummering med highlight-grafer, byte-lane-inspeksjon
            og live 8/16/32/64-bits sammenligning.
    """

    PLAY_ZOOM = 3     # 384 x 288 under ren videoavspilling
    INSPECT_ZOOM = 2  # 256 x 192 i slutt-oppsummeringen

    def __init__(
        self,
        root: tk.Tk,
        preset: str = DEFAULT_PRESET,
        video_path: Optional[str] = None,
        bit_width: int = 16,
        num_frames: int = 88,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
        temporal_diff: bool = True,
        escape_singletons: bool = False,
        stability: float = 0.35,
        target_fps: float = 15.0,
        auto_start: bool = True,
    ) -> None:
        self.root = root
        self.preset = preset if preset in SCENE_PRESETS else DEFAULT_PRESET
        self.video_path = video_path
        self.bit_width = bit_width if bit_width in SUPPORTED_BIT_WIDTHS else 16
        self.num_frames = num_frames
        self.width = width
        self.height = height
        self.channels = channels
        self.temporal_diff = temporal_diff
        self.escape_singletons = escape_singletons
        self.stability = stability
        self.target_fps = max(1.0, target_fps)

        self.closing = False
        self._cancel_run = False
        self._running = False
        self._gui_report: Optional[BatchGuiRunReport] = None
        self._selected_idx: int = 0
        self._spike_batch_set: Set[int] = set()
        self._spike_event_map: Dict[int, BatchChangeEvent] = {}

        # Oppslag for Topp-rullegardin
        self._top_event_lookup: Dict[str, int] = {}
        self._batch_to_top_label: Dict[int, str] = {}

        # X-områder for klikk i de 3 bunngrafene
        self._chart_bounds: Dict[str, Tuple[float, float]] = {
            "bytes": (54.0, 260.0),
            "delta": (54.0, 260.0),
            "ratio": (46.0, 260.0),
        }

        # Kø kun for bildevisning i Fase 1
        self._video_queue: queue.Queue[
            Tuple[int, int, int, int, bytes, bytes, int, int, int]
        ] = queue.Queue(maxsize=2)
        self._done_report: Optional[BatchGuiRunReport] = None
        self._run_error: Optional[str] = None

        self._srv_photo: Optional[tk.PhotoImage] = None
        self._cli_photo: Optional[tk.PhotoImage] = None
        self._sum_srv_photo: Optional[tk.PhotoImage] = None
        self._sum_cli_photo: Optional[tk.PhotoImage] = None
        self._lane_buttons: List[tk.Button] = []

        self.root.title("Batch Delta-Huffman Video — Kjører video...")
        self.root.configure(bg=BG_ROOT)
        self.root.geometry("1440x930")
        self.root.minsize(1180, 770)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()

        self.frame_video_phase = tk.Frame(self.root, bg=BG_ROOT)
        self.frame_summary_phase = tk.Frame(self.root, bg=BG_ROOT)

        self._build_video_phase_ui()
        self._build_summary_phase_ui()

        if auto_start:
            self._start_video_run()
        self.root.after(20, self._poll_playback)

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_PANEL,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_TEXT)],
        )
        style.configure(
            "Video.Horizontal.TProgressbar",
            troughcolor=BG_PANEL,
            background=ACCENT_SERVER,
            bordercolor=BG_ROOT,
            lightcolor=ACCENT_SERVER,
            darkcolor=ACCENT_SERVER,
            thickness=8,
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG_TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0284c7")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # =====================================================================
    # FASE 1: BARE VIDEO SOM KJØRER (ingen tall, grafer eller tabeller)
    # =====================================================================
    def _build_video_phase_ui(self) -> None:
        wrap = tk.Frame(self.frame_video_phase, bg=BG_ROOT)
        wrap.place(relx=0.5, rely=0.5, anchor="center")

        self.lbl_play_header = tk.Label(
            wrap,
            text="Kjører video...",
            bg=BG_ROOT,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        )
        self.lbl_play_header.pack(pady=(0, 4))

        self.lbl_play_sub = tk.Label(
            wrap,
            text="",
            bg=BG_ROOT,
            fg=ACCENT_CLIENT,
            font=("Consolas", 9, "bold"),
        )
        self.lbl_play_sub.pack(pady=(0, 12))

        videos_row = tk.Frame(wrap, bg=BG_ROOT)
        videos_row.pack()

        # Server video
        srv_col = tk.Frame(videos_row, bg=BG_ROOT)
        srv_col.pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(
            srv_col,
            text="SERVER (Original video)",
            bg=BG_ROOT,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))
        srv_border = tk.Frame(
            srv_col, bg="#020617", highlightbackground=ACCENT_SERVER, highlightthickness=2
        )
        srv_border.pack()
        self.lbl_play_srv_video = tk.Label(
            srv_border,
            bg="#020617",
            width=self.width * self.PLAY_ZOOM,
            height=self.height * self.PLAY_ZOOM,
        )
        self.lbl_play_srv_video.pack()

        # Klient video
        cli_col = tk.Frame(videos_row, bg=BG_ROOT)
        cli_col.pack(side=tk.LEFT, padx=(20, 0))
        tk.Label(
            cli_col,
            text="KLIENT (Dekodet batch over TCP)",
            bg=BG_ROOT,
            fg=ACCENT_CLIENT,
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))
        cli_border = tk.Frame(
            cli_col, bg="#020617", highlightbackground=ACCENT_CLIENT, highlightthickness=2
        )
        cli_border.pack()
        self.lbl_play_cli_video = tk.Label(
            cli_border,
            bg="#020617",
            width=self.width * self.PLAY_ZOOM,
            height=self.height * self.PLAY_ZOOM,
        )
        self.lbl_play_cli_video.pack()

        prog_row = tk.Frame(wrap, bg=BG_ROOT)
        prog_row.pack(fill=tk.X, pady=(18, 0))

        self.pb_video = ttk.Progressbar(
            prog_row,
            orient=tk.HORIZONTAL,
            mode="determinate",
            style="Video.Horizontal.TProgressbar",
        )
        self.pb_video.pack(fill=tk.X, pady=(0, 8))

        bot_line = tk.Frame(prog_row, bg=BG_ROOT)
        bot_line.pack(fill=tk.X)
        self.lbl_play_progress = tk.Label(
            bot_line,
            text="Starter...",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Consolas", 10),
        )
        self.lbl_play_progress.pack(side=tk.LEFT)

        tk.Label(
            bot_line,
            text="Oppsummering og endringsgrafer vises når videoen er ferdig",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "italic"),
        ).pack(side=tk.RIGHT)

    # =====================================================================
    # FASE 2: SLUTT-OPPSUMMERING + HIGHLIGHT-GRAFER + BYTE-LANE & BILDE
    # =====================================================================
    def _build_kv_row(self, parent: tk.Frame, label_text: str, value_color: str) -> tk.Label:
        r = tk.Frame(parent, bg=BG_CARD)
        r.pack(fill=tk.X, padx=10, pady=1)
        r.columnconfigure(0, weight=1)
        r.columnconfigure(1, weight=0)
        tk.Label(
            r, text=label_text, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w"
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))
        val = tk.Label(
            r, text="-", bg=BG_CARD, fg=value_color, font=("Consolas", 9, "bold"), anchor="e"
        )
        val.grid(row=0, column=1, sticky="e")
        return val

    def _build_summary_phase_ui(self) -> None:
        # 1. Toppbar + 2 ryddige kontrollrader
        top = tk.Frame(
            self.frame_summary_phase, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        top.pack(fill=tk.X, padx=10, pady=(8, 6))

        t_row = tk.Frame(top, bg=BG_CARD)
        t_row.pack(fill=tk.X, padx=10, pady=(6, 3))
        tk.Label(
            t_row,
            text="SLUTT-OPPSUMMERING — BATCH DELTA-KANONISK HUFFMAN VIDEO (8 / 16 / 32 / 64 BIT)",
            bg=BG_CARD,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_sum_badge = tk.Label(
            t_row,
            text="FERDIG",
            bg="#064e3b",
            fg="#6ee7b7",
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=2,
        )
        self.lbl_sum_badge.pack(side=tk.RIGHT)

        # Kontrollrad 1: Videokilde, filvelger, bit-bredde, antall bilder, handlingsknapper
        ctrl1 = tk.Frame(top, bg=BG_CARD)
        ctrl1.pack(fill=tk.X, padx=10, pady=(2, 2))

        tk.Label(ctrl1, text="Videokilde:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.preset_var = tk.StringVar(value=SCENE_PRESETS[self.preset])
        self._preset_reverse = {v: k for k, v in SCENE_PRESETS.items()}
        self.cmb_scene = ttk.Combobox(
            ctrl1,
            textvariable=self.preset_var,
            values=list(SCENE_PRESETS.values()),
            state="readonly",
            width=37,
            style="Dark.TCombobox",
        )
        self.cmb_scene.pack(side=tk.LEFT, padx=(0, 6))
        self.cmb_scene.bind("<<ComboboxSelected>>", self._on_preset_selected)

        tk.Button(
            ctrl1,
            text="📂 Velg video/GIF",
            command=self._choose_video_file,
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(
            ctrl1,
            text="Batch-bredde:",
            bg=BG_CARD,
            fg=ACCENT_CURSOR,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 4))
        self.var_bit_label = tk.StringVar(value=BIT_INT_TO_LABEL[self.bit_width])
        self.cmb_bits = ttk.Combobox(
            ctrl1,
            textvariable=self.var_bit_label,
            values=BIT_OPTIONS,
            state="readonly",
            width=13,
            style="Dark.TCombobox",
        )
        self.cmb_bits.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(ctrl1, text="Bilder:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=(0, 3)
        )
        self.var_num_frames = tk.IntVar(value=self.num_frames)
        tk.Spinbox(
            ctrl1,
            from_=1,
            to=600,
            increment=8,
            textvariable=self.var_num_frames,
            width=5,
            bg=BG_INPUT,
            fg=FG_TEXT,
            buttonbackground=BG_PANEL,
            insertbackground=FG_TEXT,
            relief=tk.FLAT,
            font=("Consolas", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            ctrl1,
            text="▶ Kjør video på nytt",
            command=self._rerun_from_summary,
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        tk.Button(
            ctrl1,
            text="⚡ Sammenlign 8/16/32/64",
            command=self._open_compare_dialog,
            bg="#4338ca",
            fg="#ffffff",
            activebackground="#3730a3",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=11,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(0, 8))

        # Kontrollrad 2: Avkrysningsbokser + stabilitet-slider + formelhint
        ctrl2 = tk.Frame(top, bg=BG_CARD)
        ctrl2.pack(fill=tk.X, padx=10, pady=(1, 6))

        self.var_tdiff = tk.BooleanVar(value=self.temporal_diff)
        tk.Checkbutton(
            ctrl2,
            text="Temporal Δ-bilde (mod 256)",
            variable=self.var_tdiff,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.var_escape = tk.BooleanVar(value=self.escape_singletons)
        tk.Checkbutton(
            ctrl2,
            text="Escape singletons (hybrid, count < 2)",
            variable=self.var_escape,
            bg=BG_CARD,
            fg=ACCENT_CLIENT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=ACCENT_CLIENT,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.var_gray = tk.BooleanVar(value=(self.channels == 1))
        tk.Checkbutton(
            ctrl2,
            text="Gråtone (1ch)",
            variable=self.var_gray,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(ctrl2, text="EMA-stabilitet (α):", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT
        )
        self.var_stab = tk.DoubleVar(value=self.stability)
        self.lbl_stab_val = tk.Label(
            ctrl2,
            text=f"{self.stability:.2f}",
            bg=BG_CARD,
            fg=ACCENT_DELTA,
            font=("Consolas", 9, "bold"),
            width=4,
        )
        tk.Scale(
            ctrl2,
            from_=0.0,
            to=0.90,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.var_stab,
            command=lambda v: self.lbl_stab_val.configure(text=f"{float(v):.2f}"),
            showvalue=False,
            length=85,
            bg=BG_CARD,
            fg=FG_TEXT,
            troughcolor=BG_INPUT,
            highlightthickness=0,
        ).pack(side=tk.LEFT, padx=(3, 2))
        self.lbl_stab_val.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(
            ctrl2,
            text="w[i] = Σ(Fⱼ[i] << 8j) · DHVB 32B · Lmax=15/20",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Consolas", 8),
        ).pack(side=tk.RIGHT)

        # 2. Rad med 6 nøkkeltall-kort
        kpi_strip = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        kpi_strip.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.kpi_cards: Dict[str, Tuple[tk.Label, tk.Label]] = {}
        card_defs = [
            ("ratio", "TOTAL KOMPRESJON (TCP)", ACCENT_CLIENT),
            ("wire", "RÅ → TCP SENDT", ACCENT_SERVER),
            ("table", "KODEBOK / Δ-TABELL", ACCENT_DELTA),
            ("unique", "UNIKE ORD / SINGLETONS", ACCENT_CYAN),
            ("spikes", "OPPDAGEDE ENDRINGER", ACCENT_SPIKE),
            ("crc", "TAPSFRIHET (CRC32)", ACCENT_CLIENT),
        ]
        for i, (key, title, accent) in enumerate(card_defs):
            kpi_strip.columnconfigure(i, weight=1, uniform="kpi")
            c = tk.Frame(kpi_strip, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 5, 0))
            tk.Label(c, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(
                anchor="w", padx=9, pady=(5, 1)
            )
            big = tk.Label(c, text="-", bg=BG_CARD, fg=accent, font=("Consolas", 13, "bold"))
            big.pack(anchor="w", padx=9)
            sub = tk.Label(c, text="-", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
            sub.pack(anchor="w", padx=9, pady=(1, 5))
            self.kpi_cards[key] = (big, sub)

        # 3. Midtraden: Venstre = Samlet oppsummering, Høyre = Bilde & Batch-lanes
        mid = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))
        mid.columnconfigure(0, weight=5, uniform="midc")
        mid.columnconfigure(1, weight=7, uniform="midc")
        mid.rowconfigure(0, weight=1)

        # --- Venstre: SAMLET OPPSUMMERING ---
        sum_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        sum_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            sum_card,
            text="SAMLET OPPSUMMERING (SERVER ↔ BATCH-DCH ↔ KLIENT)",
            bg=BG_PANEL,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=5,
        ).pack(fill=tk.X)

        self.sum_labels = {
            "mode_cfg": self._build_kv_row(sum_card, "Batch-konfig / L_max / LUT:", ACCENT_CURSOR),
            "srv_time": self._build_kv_row(sum_card, "Server koding (snitt/batch · tot):", ACCENT_SERVER),
            "cli_time": self._build_kv_row(sum_card, "Klient dekoding (snitt/batch · tot):", ACCENT_CLIENT),
            "raw_wire": self._build_kv_row(sum_card, "Rådata → Sendt (effektiv FPS):", FG_TEXT),
            "tbl_cmp": self._build_kv_row(sum_card, "Tabell sendt vs. full (spart):", ACCENT_DELTA),
            "ent_bpb": self._build_kv_row(sum_card, "L̄/k vs. H(X)/k (gulv 1/k):", ACCENT_CYAN),
            "kraft": self._build_kv_row(sum_card, "Kraft-sum (min / maks):", FG_MUTED),
            "modes": self._build_kv_row(sum_card, "Behold 0B / Δ / Full tabell:", ACCENT_CLIENT),
        }

        self.canvas_cmp_bars = tk.Canvas(sum_card, bg=BG_ROOT, height=145, highlightthickness=0)
        self.canvas_cmp_bars.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 8))
        self.canvas_cmp_bars.bind("<Configure>", lambda _e: self._draw_summary_canvases())

        # --- Høyre: BILDE & BYTE-LANE INSPEKSJON ---
        img_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        img_card.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        img_hdr = tk.Frame(img_card, bg=BG_PANEL)
        img_hdr.pack(fill=tk.X)
        tk.Label(
            img_hdr,
            text="BILDE & BATCH DER KOMPRIMERINGEN / ENDRINGEN SKJEDDE",
            bg=BG_PANEL,
            fg=ACCENT_CURSOR,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
        ).pack(side=tk.LEFT)

        self.var_show_diff = tk.BooleanVar(value=False)
        tk.Checkbutton(
            img_hdr,
            text="Vis piksel-endring (Δ mot forrige)",
            variable=self.var_show_diff,
            command=self._refresh_selected_frame,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT, padx=10)

        # Navigasjonsrad + Topp-rullegardin helt til høyre
        nav_row = tk.Frame(img_card, bg=BG_CARD)
        nav_row.pack(fill=tk.X, padx=10, pady=(6, 3))

        tk.Button(
            nav_row,
            text="◀ Forrige endring",
            command=lambda: self._jump_highlight(-1),
            bg="#4c1d34",
            fg="#fda4af",
            activebackground="#6b2144",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            nav_row,
            text="Neste endring ▶",
            command=lambda: self._jump_highlight(1),
            bg="#4c1d34",
            fg="#fda4af",
            activebackground="#6b2144",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            nav_row,
            text="◀ -1",
            command=lambda: self._select_frame(self._selected_idx - 1),
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
            padx=6,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 3))

        tk.Button(
            nav_row,
            text="+1 ▶",
            command=lambda: self._select_frame(self._selected_idx + 1),
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
            padx=6,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        top_dd_wrap = tk.Frame(nav_row, bg=BG_CARD)
        top_dd_wrap.pack(side=tk.RIGHT)

        self.top_event_var = tk.StringVar(value="Ingen endringer")
        self.cmb_top_events = ttk.Combobox(
            top_dd_wrap,
            textvariable=self.top_event_var,
            values=[],
            state="readonly",
            width=36,
            style="Dark.TCombobox",
        )
        self.cmb_top_events.pack(side=tk.RIGHT)
        self.cmb_top_events.bind("<<ComboboxSelected>>", self._on_top_event_selected)

        tk.Label(
            top_dd_wrap,
            text="Topp:",
            bg=BG_CARD,
            fg=ACCENT_DELTA,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.RIGHT, padx=(0, 5))

        # Klikkbar byte-lane-stripe som viser alle k bildene i gjeldende 8k-bits ord
        self.lane_strip_frame = tk.Frame(
            img_card, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1
        )
        self.lane_strip_frame.pack(fill=tk.X, padx=10, pady=(2, 4))
        self.lbl_lane_title = tk.Label(
            self.lane_strip_frame,
            text="BATCH #0 · BYTE-LANES:",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=4,
        )
        self.lbl_lane_title.pack(side=tk.LEFT)
        self.lane_pills_wrap = tk.Frame(self.lane_strip_frame, bg=BG_ROOT)
        self.lane_pills_wrap.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 6), pady=3)

        # Bildevisning: Server original vs Klient dekodet (eller piksel-endring)
        pics_row = tk.Frame(img_card, bg=BG_CARD)
        pics_row.pack(expand=True, pady=(2, 2))

        srv_pic_col = tk.Frame(pics_row, bg=BG_CARD)
        srv_pic_col.pack(side=tk.LEFT, padx=(8, 12))
        self.lbl_sum_srv_title = tk.Label(
            srv_pic_col,
            text="SERVER (Original)",
            bg=BG_CARD,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 8, "bold"),
        )
        self.lbl_sum_srv_title.pack(pady=(0, 2))
        srv_box = tk.Frame(
            srv_pic_col, bg="#020617", highlightbackground=ACCENT_SERVER, highlightthickness=1
        )
        srv_box.pack()
        self.lbl_sum_srv_img = tk.Label(
            srv_box,
            bg="#020617",
            width=self.width * self.INSPECT_ZOOM,
            height=self.height * self.INSPECT_ZOOM,
        )
        self.lbl_sum_srv_img.pack()

        cli_pic_col = tk.Frame(pics_row, bg=BG_CARD)
        cli_pic_col.pack(side=tk.LEFT, padx=(12, 8))
        self.lbl_sum_cli_title = tk.Label(
            cli_pic_col,
            text="KLIENT (Dekodet over TCP)",
            bg=BG_CARD,
            fg=ACCENT_CLIENT,
            font=("Segoe UI", 8, "bold"),
        )
        self.lbl_sum_cli_title.pack(pady=(0, 2))
        cli_box = tk.Frame(
            cli_pic_col, bg="#020617", highlightbackground=ACCENT_CLIENT, highlightthickness=1
        )
        cli_box.pack()
        self.lbl_sum_cli_img = tk.Label(
            cli_box,
            bg="#020617",
            width=self.width * self.INSPECT_ZOOM,
            height=self.height * self.INSPECT_ZOOM,
        )
        self.lbl_sum_cli_img.pack()

        # Kompakt faktastripe nederst i bildekortet
        info_strip = tk.Frame(
            img_card, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        info_strip.pack(fill=tk.X, padx=10, pady=(4, 8))

        self.lbl_sel_badge = tk.Label(
            info_strip,
            text="BILDE #0",
            bg="#4c1d34",
            fg="#fda4af",
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=4,
        )
        self.lbl_sel_badge.pack(side=tk.LEFT)

        self.lbl_sel_facts = tk.Label(
            info_strip,
            text="Klikk i grafene under eller velg i Topp-rullegardinen for å se bildet",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Consolas", 8),
            padx=8,
            pady=4,
            anchor="w",
        )
        self.lbl_sel_facts.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 4. Bunnrad: 3 klikkbare highlight-grafer
        bot = tk.Frame(
            self.frame_summary_phase,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            height=265,
        )
        bot.pack(fill=tk.X, padx=10, pady=(0, 10))
        bot.pack_propagate(False)

        bot_hdr = tk.Frame(bot, bg=BG_CARD)
        bot_hdr.pack(fill=tk.X, padx=10, pady=(5, 2))
        tk.Label(
            bot_hdr,
            text="KOMPRESJONS- & ENDRINGSGRAFER PER BATCH (RØDT BÅND = STOR ENDRING · GULT = VALGT BATCH · KLIKK FOR Å INSPISERE)",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            bot_hdr,
            text="Piltaster ← / → eller klikk direkte i en graf",
            bg=BG_CARD,
            fg=ACCENT_CURSOR,
            font=("Consolas", 8),
        ).pack(side=tk.RIGHT)

        charts = tk.Frame(bot, bg=BG_CARD)
        charts.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))
        charts.columnconfigure(0, weight=1, uniform="ch")
        charts.columnconfigure(1, weight=1, uniform="ch")
        charts.columnconfigure(2, weight=1, uniform="ch")
        charts.rowconfigure(0, weight=1)

        self.canvas_chart_bytes = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_bytes.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        self.canvas_chart_delta = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_delta.grid(row=0, column=1, sticky="nsew", padx=4)

        self.canvas_chart_ratio = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_ratio.grid(row=0, column=2, sticky="nsew", padx=(4, 0))

        self.canvas_chart_bytes.bind("<Configure>", lambda _e: self._draw_summary_canvases())
        self.canvas_chart_delta.bind("<Configure>", lambda _e: self._draw_summary_canvases())
        self.canvas_chart_ratio.bind("<Configure>", lambda _e: self._draw_summary_canvases())

        self.canvas_chart_bytes.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "bytes"))
        self.canvas_chart_delta.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "delta"))
        self.canvas_chart_ratio.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "ratio"))

        self.root.bind("<Left>", self._on_key_left)
        self.root.bind("<Right>", self._on_key_right)

    # =====================================================================
    # Fase-bytte & live TCP batch-kjøring
    # =====================================================================
    def _show_video_phase(self) -> None:
        self.frame_summary_phase.pack_forget()
        self.frame_video_phase.pack(fill=tk.BOTH, expand=True)
        k = self.bit_width // 8
        self.root.title(f"Batch Delta-Huffman Video ({self.bit_width}-bit, k={k}) — Kjører video...")

    def _show_summary_phase(self, gui_rep: BatchGuiRunReport) -> None:
        self._gui_report = gui_rep
        self._spike_batch_set = set(gui_rep.spike_batch_indices)
        self._spike_event_map = {ev.batch_idx: ev for ev in gui_rep.spike_events}

        rep = gui_rep.report
        self.frame_video_phase.pack_forget()
        self.frame_summary_phase.pack(fill=tk.BOTH, expand=True)
        self.root.title(
            f"Batch Delta-Huffman ({rep.bit_width}-bit, k={rep.frames_per_batch}) — "
            f"Slutt-oppsummering, Endringsgrafer & Bildeinspeksjon"
        )
        self._populate_summary(gui_rep)

        # Hopp rett til mest markante endring etter batch #0
        start_idx = 0
        non_zero = [ev for ev in gui_rep.spike_events if ev.batch_idx > 0]
        if non_zero:
            best = max(non_zero, key=lambda ev: (ev.severity, ev.wire_bytes, ev.delta_bytes))
            start_idx = best.frame_start
        elif gui_rep.spike_events:
            start_idx = gui_rep.spike_events[0].frame_start

        self._select_frame(start_idx)
        self.root.after(40, self._draw_summary_canvases)

    def _on_preset_selected(self, _event: object = None) -> None:
        self.video_path = None

    def _choose_video_file(self) -> None:
        init_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos"
        )
        path = filedialog.askopenfilename(
            title="Velg videofil (.mp4 / .dhclip / .gif)",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            filetypes=[
                ("Video / Naturklipp", "*.dhclip *.mp4 *.avi *.mkv *.mov *.gif *.webm"),
                ("Alle filer", "*.*"),
            ],
        )
        if not path:
            return
        self.video_path = path
        self.preset_var.set(f"Fil: {os.path.basename(path)}")

    def _sync_controls_to_state(self) -> bool:
        try:
            self.num_frames = max(1, int(self.var_num_frames.get()))
        except (ValueError, tk.TclError):
            messagebox.showerror("Ugyldig antall bilder", "Skriv inn et gyldig heltall.")
            return False
        self.bit_width = BIT_LABEL_TO_INT.get(self.var_bit_label.get(), 16)
        self.channels = 1 if self.var_gray.get() else 3
        self.temporal_diff = bool(self.var_tdiff.get())
        self.escape_singletons = bool(self.var_escape.get())
        self.stability = float(self.var_stab.get())
        if not self.video_path:
            self.preset = self._preset_reverse.get(self.preset_var.get(), DEFAULT_PRESET)
        return True

    def _rerun_from_summary(self) -> None:
        if self._running:
            return
        if not self._sync_controls_to_state():
            return
        self._start_video_run()

    def _open_source(self) -> Tuple[VideoSource, str, str, int]:
        if self.video_path:
            src: VideoSource = FileVideoSource(
                path=self.video_path,
                width=self.width,
                height=self.height,
                channels=self.channels,
            )
            source_name = f"Fil: {os.path.basename(self.video_path)}"
            preset_key = "custom_file"
            total_frames = self.num_frames if self.num_frames > 0 else src.suggested_frame_count(88)
        else:
            preset_key = self.preset
            src = create_preset_source(
                preset=preset_key,
                width=self.width,
                height=self.height,
                channels=self.channels,
            )
            source_name = SCENE_PRESETS[preset_key]
            total_frames = self.num_frames if self.num_frames > 0 else src.suggested_frame_count(88)
        return src, source_name, preset_key, total_frames

    def _start_video_run(self, pace_playback: bool = True) -> None:
        try:
            source, source_name, preset_key, total_frames = self._open_source()
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne videokilde", str(exc))
            return

        while not self._video_queue.empty():
            try:
                self._video_queue.get_nowait()
            except queue.Empty:
                break

        self._done_report = None
        self._run_error = None
        self._cancel_run = False
        self._running = True

        bw = self.bit_width
        k = bw // 8
        total_batches = (total_frames + k - 1) // k
        mode_tag = "Hybrid Escape-DCH" if self.escape_singletons else "Ren Batch-DCH"
        td_tag = "Temporal Δ" if self.temporal_diff else "Rå piksler"

        self.lbl_play_header.configure(text=source_name)
        self.lbl_play_sub.configure(
            text=f"{bw}-bit (k={k} bilder/batch · {total_batches} batches)  ·  {mode_tag}  ·  {td_tag}  ·  α={self.stability:.2f}",
            fg=BIT_COLORS.get(bw, ACCENT_CLIENT),
        )
        self.pb_video.configure(maximum=total_frames, value=0)
        self.lbl_play_progress.configure(
            text=f"Bilde 0 / {total_frames}  (Batch 0 / {total_batches} · {bw}-bit)"
        )
        self._show_video_phase()

        temporal_diff = self.temporal_diff
        escape_singletons = self.escape_singletons
        stability = self.stability
        video_path = self.video_path
        target_fps = self.target_fps

        def _worker() -> None:
            session = BatchDeltaHuffmanStreamSession(
                bit_width=bw,
                stability=stability,
                temporal_diff=temporal_diff,
                escape_singletons=escape_singletons,
            )
            batches: List[BatchTelemetry] = []
            srv_frames: List[bytes] = []
            cli_frames: List[bytes] = []
            labels: List[str] = []
            port = session.port
            t_wall0 = time.perf_counter()
            frame_budget = (1.0 / target_fps) if pace_playback else 0.0
            try:
                source.reset()
                sent = 0
                b_idx = 0
                while sent < total_frames:
                    if self.closing or self._cancel_run:
                        break
                    t_b0 = time.perf_counter()
                    chunk_sz = min(k, total_frames - sent)
                    chunk_bytes: List[bytes] = []
                    chunk_labels: List[str] = []
                    for _ in range(chunk_sz):
                        fb, lbl = source.next_frame()
                        chunk_bytes.append(fb)
                        chunk_labels.append(lbl)

                    tel, recon = session.process_batch(
                        chunk_bytes, source.width, source.height, source.channels
                    )
                    batches.append(tel)
                    srv_frames.extend(chunk_bytes)
                    cli_frames.extend(recon)
                    labels.extend(chunk_labels)
                    b_idx += 1

                    # Vis hvert dekodet bilde i batchen jevnt i Fase 1
                    proc_dt = time.perf_counter() - t_b0
                    per_frame_wait = max(0.0, (frame_budget * chunk_sz - proc_dt) / max(1, chunk_sz))
                    for j in range(chunk_sz):
                        if self.closing or self._cancel_run:
                            break
                        sent += 1
                        item = (
                            sent,
                            total_frames,
                            b_idx,
                            total_batches,
                            chunk_bytes[j],
                            recon[j],
                            source.width,
                            source.height,
                            source.channels,
                        )
                        while True:
                            try:
                                self._video_queue.put_nowait(item)
                                break
                            except queue.Full:
                                try:
                                    self._video_queue.get_nowait()
                                except queue.Empty:
                                    break
                        if per_frame_wait > 0.001:
                            time.sleep(per_frame_wait)

                wall_ms = (time.perf_counter() - t_wall0) * 1000.0
                if not self.closing and batches:
                    self._done_report = _build_gui_report(
                        batches=batches,
                        server_frames=srv_frames,
                        client_frames=cli_frames,
                        scene_labels=labels,
                        wall_ms=wall_ms,
                        source_name=source_name,
                        preset_key=preset_key,
                        video_path=video_path,
                        width=source.width,
                        height=source.height,
                        channels=source.channels,
                        bit_width=bw,
                        temporal_diff=temporal_diff,
                        escape_singletons=escape_singletons,
                        stability=stability,
                        tcp_port=port,
                    )
            except Exception as exc:
                self._run_error = f"{type(exc).__name__}: {exc}"
            finally:
                session.close()
                self._running = False

        threading.Thread(target=_worker, name="BatchDCHVideoRunner", daemon=True).start()

    def _poll_playback(self) -> None:
        if self.closing:
            return

        if self._run_error:
            err = self._run_error
            self._run_error = None
            messagebox.showerror("Feil under videokjøring", err)

        latest = None
        while True:
            try:
                latest = self._video_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            done_f, tot_f, done_b, tot_b, srv_bytes, cli_bytes, w, h, ch = latest
            srv_ppm = frames_to_ppm(srv_bytes, w, h, ch)
            cli_ppm = frames_to_ppm(cli_bytes, w, h, ch)
            self._srv_photo = tk.PhotoImage(data=srv_ppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            self._cli_photo = tk.PhotoImage(data=cli_ppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            self.lbl_play_srv_video.configure(image=self._srv_photo)
            self.lbl_play_cli_video.configure(image=self._cli_photo)
            self.pb_video.configure(value=done_f)
            self.lbl_play_progress.configure(
                text=f"Bilde {done_f} / {tot_f}  (Batch {done_b} / {tot_b} · {self.bit_width}-bit)"
            )

        if self._done_report is not None:
            rep = self._done_report
            self._done_report = None
            self._show_summary_phase(rep)

        self.root.after(20, self._poll_playback)

    # =====================================================================
    # Live 4-veis sammenligningsvindu (8 / 16 / 32 / 64 bit over TCP)
    # =====================================================================
    def _open_compare_dialog(self) -> None:
        if self._running:
            return
        if not self._sync_controls_to_state():
            return

        try:
            source, source_name, preset_key, total_frames = self._open_source()
            source.reset()
            frames: List[bytes] = []
            for _ in range(total_frames):
                fb, _ = source.next_frame()
                frames.append(fb)
        except Exception as exc:
            messagebox.showerror("Kunne ikke laste video", str(exc))
            return

        win = tk.Toplevel(self.root)
        win.title(f"Sammenligning 8 / 16 / 32 / 64 bit — {source_name}")
        win.configure(bg=BG_ROOT)
        win.geometry("1040x560")
        win.minsize(920, 490)

        mode_str = "Hybrid Escape-DCH" if self.escape_singletons else "Ren Batch-DCH"
        td_str = "Temporal Δ" if self.temporal_diff else "Rå piksler"
        tk.Label(
            win,
            text=f"LIVE TCP-SAMMENLIGNING: 8, 16, 32 OG 64 BIT — {source_name}",
            bg=BG_ROOT,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=14, pady=(10, 2))
        lbl_meta = tk.Label(
            win,
            text=f"{len(frames)} bilder ({source.width}×{source.height}×{source.channels})  ·  {mode_str}  ·  {td_str}  ·  α={self.stability:.2f}",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Consolas", 8),
        )
        lbl_meta.pack(anchor="w", padx=14, pady=(0, 8))

        status_var = tk.StringVar(value="Kjører live TCP-strømming for 8-bit...")
        tk.Label(
            win,
            textvariable=status_var,
            bg=BG_PANEL,
            fg=ACCENT_CURSOR,
            font=("Consolas", 9, "bold"),
            anchor="w",
            padx=10,
            pady=5,
        ).pack(fill=tk.X, padx=14, pady=(0, 8))

        # Tabell-ramme
        tbl_frame = tk.Frame(win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        tbl_frame.pack(fill=tk.X, padx=14, pady=(0, 10))
        headers = [
            "Bit", "k", "Batches", "Sendt TCP", "Total rate", "Payload rate",
            "Wire b/B", "H (b/B)", "L̄/k", "Tabell %", "Unike", "Sing %",
            "K / D / F", "FPS", "CRC",
        ]
        for ci, htxt in enumerate(headers):
            tbl_frame.columnconfigure(ci, weight=1)
            tk.Label(
                tbl_frame,
                text=htxt,
                bg=BG_PANEL,
                fg=FG_TEXT,
                font=("Consolas", 8, "bold"),
                pady=5,
            ).grid(row=0, column=ci, sticky="nsew", padx=1, pady=(0, 1))

        row_cells: Dict[int, List[tk.Label]] = {}
        for ri, bw in enumerate(SUPPORTED_BIT_WIDTHS, start=1):
            cells: List[tk.Label] = []
            for ci in range(len(headers)):
                lbl = tk.Label(
                    tbl_frame,
                    text=f"{bw}b" if ci == 0 else ("..." if ci == 1 else "-"),
                    bg=BG_CARD,
                    fg=BIT_COLORS[bw] if ci == 0 else FG_MUTED,
                    font=("Consolas", 8, "bold" if ci in (0, 4) else "normal"),
                    pady=6,
                )
                lbl.grid(row=ri, column=ci, sticky="nsew", padx=1, pady=1)
                cells.append(lbl)
            row_cells[bw] = cells

        # Søylediagram for sammenligning
        cmp_canvas = tk.Canvas(
            win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, height=230
        )
        cmp_canvas.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

        # Bunnknapper for å kjøre valgt bit-bredde i hovedvinduet
        btn_bar = tk.Frame(win, bg=BG_ROOT)
        btn_bar.pack(fill=tk.X, padx=14, pady=(0, 12))
        tk.Label(
            btn_bar,
            text="Åpne i hovedvinduet:",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 8))

        def _launch_width(bw_choice: int) -> None:
            self.var_bit_label.set(BIT_INT_TO_LABEL[bw_choice])
            self.bit_width = bw_choice
            win.destroy()
            self._start_video_run()

        for bw in SUPPORTED_BIT_WIDTHS:
            tk.Button(
                btn_bar,
                text=f"▶ Kjør {bw}-bit (k={bw // 8})",
                command=lambda b=bw: _launch_width(b),
                bg=BG_PANEL,
                fg=BIT_COLORS[bw],
                activebackground=BG_INPUT,
                activeforeground="#ffffff",
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            btn_bar,
            text="Lukk",
            command=win.destroy,
            bg=BG_INPUT,
            fg=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        results: Dict[int, BatchExperimentReport] = {}
        cancelled = {"flag": False}

        def _on_win_close() -> None:
            cancelled["flag"] = True
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", _on_win_close)

        def _draw_cmp_chart() -> None:
            if not win.winfo_exists():
                return
            c = cmp_canvas
            c.delete("all")
            cw = max(400, c.winfo_width())
            ch = max(160, c.winfo_height())
            if not results:
                c.create_text(
                    cw // 2, ch // 2, text="Beregner 8 / 16 / 32 / 64 bit over lokal TCP...",
                    fill=FG_MUTED, font=("Segoe UI", 10),
                )
                return

            # Venstre: Kompresjonsrate (Total wire vs. Payload-only), Høyre: Tabellandel (%)
            mid_x = int(cw * 0.58)
            pad_t, pad_b = 30, 32
            ph = max(60, ch - pad_t - pad_b)

            # Venstre panel
            lx0, lx1 = 52, mid_x - 24
            lpw = max(80, lx1 - lx0)
            c.create_text(
                lx0, 14,
                text="A. Total TCP-rate (solid) vs. Kun payload uten tabell (lys ramme)",
                fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w",
            )
            max_r = max(2.0, max(max(r.compression_ratio, r.payload_only_ratio) for r in results.values()) * 1.18)
            for frac in (0.0, 0.5, 1.0):
                y = pad_t + ph - int(frac * ph)
                c.create_line(lx0, y, lx1, y, fill="#1e293b")
                c.create_text(lx0 - 6, y, text=f"{max_r * frac:.1f}×", fill=FG_MUTED, font=("Consolas", 7), anchor="e")

            slot = lpw / 4.0
            for idx_b, bw in enumerate(SUPPORTED_BIT_WIDTHS):
                cx = lx0 + (idx_b + 0.5) * slot
                c.create_text(cx, ch - 12, text=f"{bw}-bit (k={bw//8})", fill=BIT_COLORS[bw], font=("Consolas", 8, "bold"))
                r = results.get(bw)
                if r is None:
                    continue
                bw_bar = max(14, slot * 0.30)
                # Total TCP rate
                h1 = (r.compression_ratio / max_r) * ph
                c.create_rectangle(
                    cx - bw_bar - 2, pad_t + ph - h1, cx - 2, pad_t + ph,
                    fill=BIT_COLORS[bw], outline="",
                )
                c.create_text(
                    cx - bw_bar / 2 - 2, pad_t + ph - h1 - 8,
                    text=f"{r.compression_ratio:.2f}×", fill=FG_TEXT, font=("Consolas", 7, "bold"),
                )
                # Payload-only rate
                h2 = (r.payload_only_ratio / max_r) * ph
                c.create_rectangle(
                    cx + 2, pad_t + ph - h2, cx + bw_bar + 2, pad_t + ph,
                    fill=BG_PANEL, outline=BIT_COLORS[bw], width=1.6,
                )
                c.create_text(
                    cx + bw_bar / 2 + 2, pad_t + ph - h2 - 8,
                    text=f"{r.payload_only_ratio:.2f}×", fill=BIT_COLORS[bw], font=("Consolas", 7),
                )

            # Høyre panel: Tabell-overhead (%) og Singleton-andel (%)
            rx0, rx1 = mid_x + 36, cw - 20
            rpw = max(80, rx1 - rx0)
            c.create_text(
                rx0, 14,
                text="B. Tabell-andel av wire (%) vs. Singleton-andel (%)",
                fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w",
            )
            for frac in (0.0, 0.5, 1.0):
                y = pad_t + ph - int(frac * ph)
                c.create_line(rx0, y, rx1, y, fill="#1e293b")
                c.create_text(rx0 - 6, y, text=f"{int(100 * frac)}%", fill=FG_MUTED, font=("Consolas", 7), anchor="e")

            rslot = rpw / 4.0
            for idx_b, bw in enumerate(SUPPORTED_BIT_WIDTHS):
                cx = rx0 + (idx_b + 0.5) * rslot
                c.create_text(cx, ch - 12, text=f"{bw}b", fill=BIT_COLORS[bw], font=("Consolas", 8, "bold"))
                r = results.get(bw)
                if r is None:
                    continue
                bw_bar = max(12, rslot * 0.30)
                ht = (min(100.0, r.table_share_of_wire_pct) / 100.0) * ph
                c.create_rectangle(cx - bw_bar - 2, pad_t + ph - ht, cx - 2, pad_t + ph, fill=ACCENT_DELTA, outline="")
                c.create_text(
                    cx - bw_bar / 2 - 2, pad_t + ph - ht - 8,
                    text=f"{r.table_share_of_wire_pct:.1f}%", fill=ACCENT_DELTA, font=("Consolas", 7),
                )
                hs = (min(100.0, r.avg_singleton_pct) / 100.0) * ph
                c.create_rectangle(cx + 2, pad_t + ph - hs, cx + bw_bar + 2, pad_t + ph, fill=ACCENT_SPIKE, outline="")
                c.create_text(
                    cx + bw_bar / 2 + 2, pad_t + ph - hs - 8,
                    text=f"{r.avg_singleton_pct:.0f}%", fill=ACCENT_SPIKE, font=("Consolas", 7),
                )

        cmp_canvas.bind("<Configure>", lambda _e: _draw_cmp_chart())

        def _update_row(bw: int, rep: BatchExperimentReport) -> None:
            if not win.winfo_exists():
                return
            results[bw] = rep
            kdf = (
                f"{rep.mode_counts.get(MODE_KEEP_PREV, 0)}/"
                f"{rep.mode_counts.get(MODE_DELTA_UPDATE, 0)}/"
                f"{rep.mode_counts.get(MODE_FULL_TABLE, 0)}"
            )
            vals = [
                f"{bw}-bit",
                str(rep.frames_per_batch),
                str(rep.batch_count),
                _fmt_bytes(rep.total_wire_bytes),
                f"{rep.compression_ratio:.2f}×",
                f"{rep.payload_only_ratio:.2f}×",
                f"{rep.total_wire_bpb:.3f}",
                f"{rep.avg_entropy_bpb:.3f}",
                f"{rep.avg_code_len_bpb:.3f}",
                f"{rep.table_share_of_wire_pct:.1f}%",
                f"{rep.avg_unique_symbols:.0f}",
                f"{rep.avg_singleton_pct:.1f}%",
                kdf,
                f"{rep.effective_fps:.1f}",
                "OK" if rep.crc_failures == 0 else f"{rep.crc_failures}!",
            ]
            for ci, (cell, txt) in enumerate(zip(row_cells[bw], vals)):
                col = BIT_COLORS[bw] if ci == 0 else (
                    ACCENT_CLIENT if (ci == 14 and rep.crc_failures == 0)
                    else (ACCENT_SPIKE if ci == 14 else FG_TEXT)
                )
                cell.configure(text=txt, fg=col)
            _draw_cmp_chart()

        def _finish_cmp() -> None:
            if not win.winfo_exists() or not results:
                return
            best_bw = max(results.keys(), key=lambda b: results[b].compression_ratio)
            best_r = results[best_bw]
            for bw, cells in row_cells.items():
                bg_row = "#064e3b" if bw == best_bw else BG_CARD
                for cell in cells:
                    cell.configure(bg=bg_row)
            status_var.set(
                f"FERDIG! Beste total TCP-rate: {best_bw}-bit (k={best_bw//8}) med "
                f"{best_r.compression_ratio:.2f}× ({_fmt_bytes(best_r.total_wire_bytes)}, "
                f"{best_r.table_share_of_wire_pct:.1f}% tabell, {best_r.effective_fps:.1f} FPS, 0 CRC-feil)"
                if best_r.crc_failures == 0
                else f"FERDIG — advarsel: {best_r.crc_failures} CRC-feil på {best_bw}-bit!"
            )

        t_diff = self.temporal_diff
        esc = self.escape_singletons
        stab = self.stability
        w0, h0, c0 = source.width, source.height, source.channels
        cmp_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()

        def _cmp_worker() -> None:
            try:
                for bw in SUPPORTED_BIT_WIDTHS:
                    if cancelled["flag"] or self.closing:
                        return
                    cmp_queue.put(("status", f"Strømmer {bw}-bit (k={bw//8}) over lokal TCP..."))
                    rep = run_batch_stream(
                        frames=frames,
                        width=w0,
                        height=h0,
                        channels=c0,
                        bit_width=bw,
                        stability=stab,
                        temporal_diff=t_diff,
                        escape_singletons=esc,
                        preset_key=preset_key,
                        source_name=source_name,
                    )
                    if cancelled["flag"] or self.closing:
                        return
                    cmp_queue.put(("row", (bw, rep)))
                if not cancelled["flag"] and not self.closing:
                    cmp_queue.put(("done", None))
            except Exception as exc:
                cmp_queue.put(("error", f"{type(exc).__name__}: {exc}"))

        def _poll_cmp() -> None:
            if cancelled["flag"] or self.closing or not win.winfo_exists():
                return
            finished = False
            while True:
                try:
                    kind, payload = cmp_queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "status":
                    status_var.set(str(payload))
                elif kind == "row":
                    bw_r, rep_r = payload  # type: ignore[misc]
                    _update_row(bw_r, rep_r)
                elif kind == "done":
                    _finish_cmp()
                    finished = True
                elif kind == "error":
                    status_var.set(f"Feil: {payload}")
                    finished = True
            if not finished and win.winfo_exists():
                win.after(30, _poll_cmp)

        win.after(30, _poll_cmp)
        threading.Thread(target=_cmp_worker, name="BatchDCHCompare", daemon=True).start()

    # =====================================================================
    # Fase 2: Oppsummering + Topp-rullegardin + Byte-lane + Valg av bilde
    # =====================================================================
    def _populate_summary(self, gui_rep: BatchGuiRunReport) -> None:
        rep = gui_rep.report
        crc_ok_all = rep.crc_failures == 0
        esc_lbl = "Escape" if rep.escape_singletons else "Ren"
        self.lbl_sum_badge.configure(
            text=(
                f"{rep.bit_width}-bit (k={rep.frames_per_batch}) · {esc_lbl} · "
                f"{rep.total_frames} bilder / {rep.batch_count} batches · "
                f"TCP :{gui_rep.tcp_port} · "
                f"{'100% TAPSFRI' if crc_ok_all else f'{rep.crc_failures} CRC-FEIL'}"
            ),
            bg="#064e3b" if crc_ok_all else "#7f1d1d",
            fg="#6ee7b7" if crc_ok_all else "#fca5a5",
        )

        saved_wire_pct = (1.0 - rep.total_wire_bytes / max(1, rep.total_raw_bytes)) * 100.0
        self.kpi_cards["ratio"][0].configure(text=f"{rep.compression_ratio:.2f}×")
        self.kpi_cards["ratio"][1].configure(
            text=f"payload: {rep.payload_only_ratio:.2f}× · {saved_wire_pct:+.1f}%"
        )

        self.kpi_cards["wire"][0].configure(text=_fmt_bytes(rep.total_wire_bytes))
        self.kpi_cards["wire"][1].configure(
            text=f"fra {_fmt_bytes(rep.total_raw_bytes)} · {rep.total_wire_bpb:.3f} b/B"
        )

        avg_t = rep.total_delta_payload_bytes / max(1, rep.batch_count)
        self.kpi_cards["table"][0].configure(text=_fmt_bytes(rep.total_delta_payload_bytes))
        self.kpi_cards["table"][1].configure(
            text=f"{rep.table_share_of_wire_pct:.1f}% av wire · {_fmt_bytes(avg_t)}/batch"
        )

        self.kpi_cards["unique"][0].configure(text=f"{rep.avg_unique_symbols:,.0f}".replace(",", " "))
        self.kpi_cards["unique"][1].configure(
            text=f"maks {rep.max_unique_symbols:,} · {rep.avg_singleton_pct:.1f}% singletons".replace(",", " ")
        )

        n_spk = len(gui_rep.spike_events)
        max_ev = max(
            gui_rep.spike_events, key=lambda e: (e.severity, e.wire_bytes)
        ) if gui_rep.spike_events else None
        self.kpi_cards["spikes"][0].configure(text=f"{n_spk} spikes")
        if max_ev is not None:
            self.kpi_cards["spikes"][1].configure(
                text=(
                    f"topp: B#{max_ev.batch_idx} [f{max_ev.frame_start}..{max_ev.frame_end}]"
                    if rep.frames_per_batch > 1
                    else f"topp: bilde #{max_ev.frame_start} ({_fmt_bytes(max_ev.delta_bytes)})"
                )
            )
        else:
            self.kpi_cards["spikes"][1].configure(text="ingen store spikes")

        self.kpi_cards["crc"][0].configure(
            text="100% OK" if crc_ok_all else f"{rep.crc_failures} FEIL",
            fg=ACCENT_CLIENT if crc_ok_all else ACCENT_SPIKE,
        )
        self.kpi_cards["crc"][1].configure(
            text=f"{rep.batch_count - rep.crc_failures}/{rep.batch_count} batches · {rep.total_frames} bilder"
        )

        # Oppsummeringstabell (venstre)
        l_max = max_code_bits_for_width(rep.bit_width)
        lut_b = 10 if rep.bit_width == 8 else 12
        floor_bpb = 1.0 / rep.frames_per_batch
        avg_enc = rep.total_encode_ms / max(1, rep.batch_count)
        avg_dec = rep.total_decode_ms / max(1, rep.batch_count)
        self.sum_labels["mode_cfg"].configure(
            text=f"{rep.bit_width}-bit (k={rep.frames_per_batch}) · Lmax={l_max} · {lut_b}b LUT",
            fg=BIT_COLORS.get(rep.bit_width, ACCENT_CURSOR),
        )
        self.sum_labels["srv_time"].configure(
            text=f"{avg_enc:.1f} ms · {rep.total_encode_ms / 1000.0:.2f} s"
        )
        self.sum_labels["cli_time"].configure(
            text=f"{avg_dec:.1f} ms · {rep.total_decode_ms / 1000.0:.2f} s"
        )
        # Vis ren kodek-FPS (uten sleep-pacing) så brukeren ser faktisk hastighet
        codec_s = max(1e-6, (rep.total_encode_ms + rep.total_decode_ms) / 1000.0)
        codec_fps = rep.total_frames / codec_s
        self.sum_labels["raw_wire"].configure(
            text=f"{_fmt_bytes(rep.total_raw_bytes)} → {_fmt_bytes(rep.total_wire_bytes)} ({codec_fps:.1f} FPS)"
        )
        self.sum_labels["tbl_cmp"].configure(
            text=f"{_fmt_bytes(rep.total_delta_payload_bytes)} vs {_fmt_bytes(rep.total_full_table_candidate_bytes)} ({rep.table_saved_pct:.1f}%)"
        )
        self.sum_labels["ent_bpb"].configure(
            text=f"{rep.avg_code_len_bpb:.3f} vs {rep.avg_entropy_bpb:.3f} b/B (gulv {floor_bpb:.3f})"
        )
        self.sum_labels["kraft"].configure(
            text=f"{rep.kraft_min:.6f} / {rep.kraft_max:.6f}"
        )
        self.sum_labels["modes"].configure(
            text=(
                f"{rep.mode_counts.get(MODE_KEEP_PREV, 0)} / "
                f"{rep.mode_counts.get(MODE_DELTA_UPDATE, 0)} / "
                f"{rep.mode_counts.get(MODE_FULL_TABLE, 0)}"
            )
        )

        # Fyll Topp-rullegardinen sortert etter alvorlighetsgrad og størrelse
        self._top_event_lookup.clear()
        self._batch_to_top_label.clear()
        ranked = sorted(
            gui_rep.spike_events,
            key=lambda e: (e.severity, e.wire_bytes, e.delta_bytes),
            reverse=True,
        )
        dd_labels: List[str] = []
        for ev in ranked:
            b = rep.batches[ev.batch_idx]
            wpf = b.total_wire_bytes / max(1, b.actual_frames)
            if rep.frames_per_batch > 1:
                lbl = f"B#{ev.batch_idx:02d} [f{ev.frame_start}..{ev.frame_end}] · {_fmt_bytes(wpf)}/f · {ev.reason}"
            else:
                lbl = f"#{ev.frame_start:02d} · Δ {_fmt_bytes(ev.delta_bytes)} ({ev.changed_symbols}s) · {ev.reason}"
            dd_labels.append(lbl)
            self._top_event_lookup[lbl] = ev.frame_start
            self._batch_to_top_label[ev.batch_idx] = lbl

        self.cmb_top_events.configure(values=dd_labels)
        if not dd_labels:
            self.top_event_var.set("Ingen store endringer")

    def _on_top_event_selected(self, _event: object = None) -> None:
        idx = self._top_event_lookup.get(self.top_event_var.get())
        if idx is not None:
            self._select_frame(idx)

    def _on_key_left(self, _event: object = None) -> None:
        if self._gui_report is not None and not self._running:
            self._select_frame(self._selected_idx - 1)

    def _on_key_right(self, _event: object = None) -> None:
        if self._gui_report is not None and not self._running:
            self._select_frame(self._selected_idx + 1)

    def _jump_highlight(self, direction: int) -> None:
        if self._gui_report is None or not self._gui_report.spike_batch_indices:
            return
        rep = self._gui_report.report
        cur_b = self._gui_report.frame_to_batch[self._selected_idx]
        hls = self._gui_report.spike_batch_indices
        if direction > 0:
            nxt = [bi for bi in hls if bi > cur_b]
            target_b = nxt[0] if nxt else hls[0]
        else:
            prv = [bi for bi in hls if bi < cur_b]
            target_b = prv[-1] if prv else hls[-1]
        self._select_frame(rep.batches[target_b].frame_start)

    def _select_frame(self, idx: int) -> None:
        if self._gui_report is None or self._gui_report.frame_count == 0:
            return
        idx = max(0, min(self._gui_report.frame_count - 1, idx))
        self._selected_idx = idx
        self._refresh_selected_frame()
        self._draw_summary_canvases()

    def _rebuild_lane_pills(self, batch: BatchTelemetry, active_lane: int) -> None:
        for w in self.lane_pills_wrap.winfo_children():
            w.destroy()
        self._lane_buttons.clear()

        k = batch.bit_width // 8
        tail_txt = " (DEL-BATCH)" if batch.actual_frames < k else ""
        self.lbl_lane_title.configure(
            text=f"B#{batch.batch_id} [f{batch.frame_start}..{batch.frame_end}]{tail_txt}:"
        )

        show_bits = k <= 4
        # Tegn fra lane 0 (LSB) til k-1 (MSB) så det er naturlig leserekkefølge i tid
        for j in range(k):
            bit_lo, bit_hi = 8 * j, 8 * j + 7
            is_pad = j >= batch.actual_frames
            if is_pad:
                txt_pad = f"0x00 [{bit_hi}:{bit_lo}]" if show_bits else f"F{j}:0x00"
                lbl = tk.Label(
                    self.lane_pills_wrap,
                    text=txt_pad,
                    bg=BG_PANEL,
                    fg=FG_MUTED,
                    font=("Consolas", 7),
                    padx=4,
                    pady=2,
                    highlightbackground=BORDER,
                    highlightthickness=1,
                )
                lbl.pack(side=tk.LEFT, padx=1)
            else:
                f_idx = batch.frame_start + j
                lcol = LANE_COLORS[j % len(LANE_COLORS)]
                is_sel = j == active_lane
                txt_btn = f"F{j}=#{f_idx} [{bit_hi}:{bit_lo}]" if show_bits else f"F{j}:#{f_idx}"
                btn = tk.Button(
                    self.lane_pills_wrap,
                    text=txt_btn,
                    command=lambda fi=f_idx: self._select_frame(fi),
                    bg=lcol if is_sel else BG_PANEL,
                    fg="#06101f" if is_sel else lcol,
                    activebackground=lcol,
                    activeforeground="#06101f",
                    relief=tk.FLAT,
                    font=("Consolas", 7, "bold" if is_sel else "normal"),
                    padx=4,
                    pady=1,
                    cursor="hand2",
                    highlightbackground=ACCENT_CURSOR if is_sel else lcol,
                    highlightthickness=2 if is_sel else 1,
                )
                btn.pack(side=tk.LEFT, padx=1)
                self._lane_buttons.append(btn)

    def _refresh_selected_frame(self) -> None:
        if self._gui_report is None or self._gui_report.frame_count == 0:
            return
        g = self._gui_report
        idx = self._selected_idx
        b_idx = g.frame_to_batch[idx]
        lane = g.frame_to_lane[idx]
        batch = g.report.batches[b_idx]
        srv_bytes = g.server_frames[idx]
        cli_bytes = g.client_frames[idx]
        prev_bytes = g.server_frames[idx - 1] if idx > 0 else None

        # Synk Topp-rullegardin
        if b_idx in self._batch_to_top_label:
            self.top_event_var.set(self._batch_to_top_label[b_idx])
        elif self._top_event_lookup:
            self.top_event_var.set(f"Velg topp-endring ({len(self._top_event_lookup)} stk)")

        # Oppdater klikkbar byte-lane-stripe
        self._rebuild_lane_pills(batch, lane)

        # Venstre bilde: Server original
        srv_ppm = frames_to_ppm(srv_bytes, batch.width, batch.height, batch.channels)
        self._sum_srv_photo = tk.PhotoImage(data=srv_ppm).zoom(self.INSPECT_ZOOM, self.INSPECT_ZOOM)
        self.lbl_sum_srv_title.configure(
            text=f"SERVER Original · Bilde #{idx} (lane F{lane}, bit [{8*lane+7}:{8*lane}])"
        )
        self.lbl_sum_srv_img.configure(
            image=self._sum_srv_photo,
            width=batch.width * self.INSPECT_ZOOM,
            height=batch.height * self.INSPECT_ZOOM,
        )

        # Høyre bilde: Klient dekodet ELLER piksel-diff
        if self.var_show_diff.get():
            cli_ppm = frames_diff_to_ppm(
                srv_bytes, prev_bytes, batch.width, batch.height, batch.channels
            )
            self.lbl_sum_cli_title.configure(
                text=f"PIKSEL-ENDRING (Δ fra bilde #{max(0, idx - 1)} → #{idx})",
                fg=ACCENT_SPIKE,
            )
        else:
            cli_ppm = frames_to_ppm(cli_bytes, batch.width, batch.height, batch.channels)
            self.lbl_sum_cli_title.configure(
                text="KLIENT (Dekodet batch · CRC32 OK)"
                if batch.crc_ok
                else "KLIENT (CRC32 FEIL!)",
                fg=ACCENT_CLIENT if batch.crc_ok else ACCENT_SPIKE,
            )

        self._sum_cli_photo = tk.PhotoImage(data=cli_ppm).zoom(self.INSPECT_ZOOM, self.INSPECT_ZOOM)
        self.lbl_sum_cli_img.configure(
            image=self._sum_cli_photo,
            width=batch.width * self.INSPECT_ZOOM,
            height=batch.height * self.INSPECT_ZOOM,
        )

        # Faktastripe nederst
        ev = self._spike_event_map.get(b_idx)
        if ev is not None:
            short_reason = ev.reason[:26]
            self.lbl_sel_badge.configure(
                text=f"★ B#{batch.batch_id}/f#{idx} · {short_reason.upper()}",
                bg="#7f1d3a",
                fg="#fecdd3",
            )
        elif batch.update_mode == MODE_KEEP_PREV:
            self.lbl_sel_badge.configure(
                text=f"B#{batch.batch_id}/f#{idx} · BEHOLDT 0B",
                bg="#064e3b",
                fg="#6ee7b7",
            )
        else:
            self.lbl_sel_badge.configure(
                text=f"B#{batch.batch_id}/f#{idx} · {MODE_NAMES.get(batch.update_mode, 'DELTA')}",
                bg=BG_INPUT,
                fg=ACCENT_DELTA,
            )

        sing_pct = batch.singleton_count / max(1, batch.unique_symbols) * 100.0
        wpf = batch.total_wire_bytes / max(1, batch.actual_frames)
        esc_info = f" | Esc:{batch.escaped_occurrences}" if batch.escape_singletons else ""
        self.lbl_sel_facts.configure(
            text=(
                f"Tab:{_fmt_bytes(batch.delta_payload_bytes)} ({batch.changed_symbol_count}Δ) | "
                f"U={batch.unique_symbols} ({sing_pct:.0f}%s){esc_info} | "
                f"{_fmt_bytes(wpf)}/f ({batch.compression_ratio:.2f}×) | "
                f"H={batch.entropy_bits_per_byte:.2f}b"
            )
        )

    def _on_chart_click(self, x: float, chart_key: str) -> None:
        if self._gui_report is None or self._gui_report.frame_count <= 1:
            return
        x0, x1 = self._chart_bounds.get(chart_key, (50.0, 260.0))
        if x1 <= x0:
            return
        frac = max(0.0, min(1.0, (x - x0) / (x1 - x0)))
        if chart_key == "delta":
            nb = self._gui_report.report.batch_count
            bi = min(nb - 1, max(0, int(frac * nb)))
            self._select_frame(self._gui_report.report.batches[bi].frame_start)
        else:
            idx = int(round(frac * (self._gui_report.frame_count - 1)))
            self._select_frame(idx)

    # =====================================================================
    # Tegning av oppsummeringssøyler & 3 highlight-grafer
    # =====================================================================
    def _draw_summary_canvases(self) -> None:
        if self._gui_report is None or not self._gui_report.report.batches:
            return
        self._draw_cmp_bars(self._gui_report.report)
        self._draw_bytes_chart(self._gui_report)
        self._draw_delta_chart(self._gui_report)
        self._draw_ratio_chart(self._gui_report)

    def _draw_cmp_bars(self, rep: BatchExperimentReport) -> None:
        c = self.canvas_cmp_bars
        c.delete("all")
        w = max(220, c.winfo_width())
        h = max(120, c.winfo_height())

        pad_l, pad_r = 10, 10
        bw = max(60, w - pad_l - pad_r)
        max_tot = max(1, rep.total_raw_bytes)
        max_wire = max(1, rep.total_wire_bytes)

        rows = [
            ("Rå ukomprimert video", rep.total_raw_bytes, max_tot, "#64748b"),
            ("Enkelt-batch full (α=0)", rep.total_pure_single_batch_wire_bytes, max_tot, ACCENT_FULL),
            (f"Batch-DCH {rep.bit_width}b total (TCP)", rep.total_wire_bytes, max_tot, BIT_COLORS.get(rep.bit_width, ACCENT_SERVER)),
            ("Kun bildedata (uten tabell)", rep.total_compressed_data_bytes, max_tot, ACCENT_CLIENT),
            ("Tabell-andel av TCP-wire", rep.total_delta_payload_bytes, max_wire, ACCENT_DELTA),
        ]

        step_y = max(24, (h - 10) // len(rows))
        y = 6
        for lbl, val, denom, col in rows:
            pct = val / max(1, denom) * 100.0
            c.create_text(pad_l, y + 4, text=lbl, fill=FG_TEXT, font=("Segoe UI", 8), anchor="w")
            c.create_text(
                w - pad_r,
                y + 4,
                text=f"{_fmt_bytes(val)} ({pct:.1f}%)",
                fill=col,
                font=("Consolas", 8, "bold"),
                anchor="e",
            )
            c.create_rectangle(pad_l, y + 13, pad_l + bw, y + 21, fill=BG_PANEL, outline=BORDER)
            fw = max(2, int(bw * min(1.0, val / max(1, denom)))) if val > 0 else 0
            if fw > 0:
                c.create_rectangle(pad_l, y + 13, pad_l + fw, y + 21, fill=col, outline="")
            y += step_y

    def _draw_frame_spike_bands(
        self,
        c: tk.Canvas,
        g: BatchGuiRunReport,
        pad_l: float,
        pw: float,
        pad_t: float,
        ph: float,
    ) -> None:
        nf = max(1, g.frame_count)
        sel_b = g.frame_to_batch[self._selected_idx]
        for bi in g.spike_batch_indices:
            b = g.report.batches[bi]
            x0 = pad_l + (b.frame_start / nf) * pw
            x1 = pad_l + ((b.frame_end + 1) / nf) * pw
            if x1 - x0 < 3.0:
                mid = 0.5 * (x0 + x1)
                x0, x1 = max(pad_l, mid - 1.8), min(pad_l + pw, mid + 1.8)
            c.create_rectangle(x0, pad_t, x1, pad_t + ph, fill=BG_SPIKE_BAND, outline="")
            c.create_rectangle(x0, pad_t, x1, pad_t + 3, fill=ACCENT_SPIKE, outline="")

        # Gult skyggebånd for aktiv batch når k > 1
        sb = g.report.batches[sel_b]
        if sb.actual_frames > 1:
            bx0 = pad_l + (sb.frame_start / nf) * pw
            bx1 = pad_l + ((sb.frame_end + 1) / nf) * pw
            c.create_rectangle(bx0, pad_t, bx1, pad_t + ph, fill=BG_BATCH_BAND, outline="")
            c.create_rectangle(bx0, pad_t, bx1, pad_t + 3, fill=ACCENT_CURSOR, outline="")

    def _draw_bytes_chart(self, g: BatchGuiRunReport) -> None:
        c = self.canvas_chart_bytes
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 54, 12, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["bytes"] = (float(pad_l), float(pad_l + pw))

        rep = g.report
        nf = max(1, g.frame_count)
        self._draw_frame_spike_bands(c, g, pad_l, pw, pad_t, ph)

        c.create_text(
            pad_l, 11,
            text=f"1. Wire per bilde (trapp = {rep.frames_per_batch}-bilders batch)",
            fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w",
        )

        raw_pf = rep.width * rep.height * rep.channels
        wpf_list = [b.total_wire_bytes / max(1, b.actual_frames) for b in rep.batches]
        spf_list = [b.pure_single_batch_wire_bytes / max(1, b.actual_frames) for b in rep.batches]
        max_val = max(raw_pf, max(wpf_list), max(spf_list)) * 1.10

        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph - int(frac * ph)
            c.create_line(pad_l, y, w - pad_r, y, fill="#1e293b")
            c.create_text(
                pad_l - 5, y, text=_fmt_bytes(max_val * frac),
                fill=FG_MUTED, font=("Consolas", 7), anchor="e",
            )

        # Rå referanselinje
        y_raw = pad_t + ph - (raw_pf / max_val) * ph
        c.create_line(pad_l, y_raw, pad_l + pw, y_raw, fill="#64748b", width=1.1, dash=(4, 3))

        # Trappekurve for wire per bilde og enkelt-batch baseline
        pts_wire: List[float] = []
        pts_single: List[float] = []
        for b, wpf, spf in zip(rep.batches, wpf_list, spf_list):
            x0 = pad_l + (b.frame_start / nf) * pw
            x1 = pad_l + ((b.frame_end + 1) / nf) * pw
            yw = pad_t + ph - (wpf / max_val) * ph
            ys = pad_t + ph - (spf / max_val) * ph
            pts_wire.extend((x0, yw, x1, yw))
            pts_single.extend((x0, ys, x1, ys))

        if len(pts_wire) >= 4:
            poly = [pad_l, pad_t + ph] + pts_wire + [pts_wire[-2], pad_t + ph]
            c.create_polygon(*poly, fill="#0c4a6e", outline="")
            c.create_line(*pts_single, fill=ACCENT_FULL, width=1.1, dash=(2, 2))
            c.create_line(*pts_wire, fill=BIT_COLORS.get(rep.bit_width, ACCENT_SERVER), width=2.0)

        for bi in g.spike_batch_indices:
            b = rep.batches[bi]
            hx = pad_l + ((b.frame_start + b.actual_frames * 0.5) / nf) * pw
            hy = pad_t + ph - (wpf_list[bi] / max_val) * ph
            c.create_oval(hx - 3, hy - 3, hx + 3, hy + 3, fill=ACCENT_SPIKE, outline=BG_ROOT)

        sel_b = g.frame_to_batch[self._selected_idx]
        sx = pad_l + ((self._selected_idx + 0.5) / nf) * pw
        sy = pad_t + ph - (wpf_list[sel_b] / max_val) * ph
        c.create_line(sx, pad_t, sx, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))
        c.create_oval(sx - 4.2, sy - 4.2, sx + 4.2, sy + 4.2, fill=ACCENT_CURSOR, outline=BG_ROOT)

        c.create_text(
            pad_l, h - 8,
            text="--- Rå   ·· α=0   ─ Batch-DCH",
            fill=BIT_COLORS.get(rep.bit_width, ACCENT_SERVER),
            font=("Consolas", 7), anchor="w",
        )
        c.create_text(
            w - pad_r, h - 8,
            text=f"f#{self._selected_idx}: {_fmt_bytes(wpf_list[sel_b])}/f",
            fill=ACCENT_CURSOR, font=("Consolas", 7, "bold"), anchor="e",
        )

    def _draw_delta_chart(self, g: BatchGuiRunReport) -> None:
        c = self.canvas_chart_delta
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 54, 38, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["delta"] = (float(pad_l), float(pad_l + pw))

        rep = g.report
        batches = rep.batches
        nb = len(batches)
        step = pw / float(max(1, nb))

        # Spike-bånd per batch
        for bi in g.spike_batch_indices:
            x0 = pad_l + bi * step
            x1 = x0 + step
            c.create_rectangle(x0, pad_t, x1, pad_t + ph, fill=BG_SPIKE_BAND, outline="")
            c.create_rectangle(x0, pad_t, x1, pad_t + 3, fill=ACCENT_SPIKE, outline="")

        c.create_text(
            pad_l, 11,
            text="2. Tabell / Δ-payload per batch & Endrede symboler",
            fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w",
        )

        max_tbl = max(b.delta_payload_bytes for b in batches)
        max_y = max(144.0 if rep.bit_width == 8 else 64.0, max_tbl * 1.18)
        max_sym = max(10, int(max(b.changed_symbol_count for b in batches) * 1.12) + 1)

        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph - int(frac * ph)
            c.create_line(pad_l, y, pad_l + pw, y, fill="#1e293b")
            c.create_text(
                pad_l - 4, y, text=_fmt_bytes(max_y * frac),
                fill=FG_MUTED, font=("Consolas", 7), anchor="e",
            )

        if rep.bit_width == 8 and not rep.escape_singletons and 128 < max_y:
            y128 = pad_t + ph - (128.0 / max_y) * ph
            c.create_line(pad_l, y128, pad_l + pw, y128, fill=ACCENT_FULL, dash=(4, 3))

        sym_top_lbl = f"{max_sym // 1000}ks" if max_sym >= 10000 else f"{max_sym}s"
        c.create_text(pad_l + pw + 4, pad_t + 4, text=sym_top_lbl, fill=ACCENT_CYAN, font=("Consolas", 7), anchor="w")
        c.create_text(pad_l + pw + 4, pad_t + ph, text="0s", fill=ACCENT_CYAN, font=("Consolas", 7), anchor="w")

        bw = max(1.8, step - 1.0)
        pts_sym: List[float] = []
        top_labeled = {
            ev.batch_idx
            for ev in sorted(g.spike_events, key=lambda e: e.delta_bytes, reverse=True)[:4]
        }

        for i, b in enumerate(batches):
            x0 = pad_l + i * step
            x1 = x0 + bw
            bh = (b.delta_payload_bytes / max_y) * ph
            y0 = pad_t + ph - bh

            if b.update_mode == MODE_KEEP_PREV:
                c.create_rectangle(x0, pad_t + ph - 3, x1, pad_t + ph, fill=ACCENT_CLIENT, outline="")
            elif i in self._spike_batch_set and b.update_mode != MODE_FULL_TABLE:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_SPIKE, outline="")
            elif b.update_mode == MODE_FULL_TABLE:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_FULL, outline="")
            else:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_DELTA, outline="")

            if i in top_labeled and b.delta_payload_bytes > 0:
                c.create_text(
                    x0 + bw * 0.5, max(pad_t + 8, y0 - 7),
                    text=_fmt_bytes(b.delta_payload_bytes),
                    fill="#fda4af", font=("Consolas", 6, "bold"), anchor="center",
                )

            sy = pad_t + ph - (b.changed_symbol_count / max_sym) * ph
            pts_sym.extend((x0 + bw * 0.5, sy))

        if nb >= 2:
            c.create_line(*pts_sym, fill=ACCENT_CYAN, width=1.6)

        sel_b = g.frame_to_batch[self._selected_idx]
        sel_x = pad_l + (sel_b + 0.5) * step
        c.create_line(sel_x, pad_t, sel_x, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))

        sb = batches[sel_b]
        c.create_text(
            pad_l, h - 8,
            text="■ Full  ■ Δ-B  ■ 0B  ─ Δ-sym",
            fill=ACCENT_FULL, font=("Consolas", 7), anchor="w",
        )
        c.create_text(
            w - 8, h - 8,
            text=f"B#{sb.batch_id}: {_fmt_bytes(sb.delta_payload_bytes)} / {sb.changed_symbol_count}s",
            fill=ACCENT_CURSOR, font=("Consolas", 7, "bold"), anchor="e",
        )

    def _draw_ratio_chart(self, g: BatchGuiRunReport) -> None:
        c = self.canvas_chart_ratio
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 46, 30, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["ratio"] = (float(pad_l), float(pad_l + pw))

        rep = g.report
        nf = max(1, g.frame_count)
        self._draw_frame_spike_bands(c, g, pad_l, pw, pad_t, ph)

        c.create_text(
            pad_l, 11,
            text="3. Kompresjonsrate (×) & Entropi H(X)/k [b/B]",
            fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w",
        )

        ratios = [b.compression_ratio for b in rep.batches]
        max_r = max(2.0, max(ratios) * 1.18)

        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph - int(frac * ph)
            c.create_line(pad_l, y, pad_l + pw, y, fill="#1e293b")
            c.create_text(
                pad_l - 4, y, text=f"{max_r * frac:.1f}×",
                fill=ACCENT_CLIENT, font=("Consolas", 7), anchor="e",
            )

        c.create_text(pad_l + pw + 4, pad_t + 4, text="8b", fill=ACCENT_FULL, font=("Consolas", 7), anchor="w")
        c.create_text(pad_l + pw + 4, pad_t + ph, text="0b", fill=ACCENT_FULL, font=("Consolas", 7), anchor="w")

        pts_rat: List[float] = []
        pts_ent: List[float] = []
        for b in rep.batches:
            x0 = pad_l + (b.frame_start / nf) * pw
            x1 = pad_l + ((b.frame_end + 1) / nf) * pw
            yr = pad_t + ph - (b.compression_ratio / max_r) * ph
            ye = pad_t + ph - (min(8.0, b.entropy_bits_per_byte) / 8.0) * ph
            pts_rat.extend((x0, yr, x1, yr))
            pts_ent.extend((x0, ye, x1, ye))

        if len(pts_rat) >= 4:
            poly = [pad_l, pad_t + ph] + pts_rat + [pts_rat[-2], pad_t + ph]
            c.create_polygon(*poly, fill="#064e3b", outline="")
            c.create_line(*pts_rat, fill=ACCENT_CLIENT, width=2.0)
            c.create_line(*pts_ent, fill=ACCENT_FULL, width=1.4, dash=(3, 2))

        for bi in g.spike_batch_indices:
            b = rep.batches[bi]
            hx = pad_l + ((b.frame_start + b.actual_frames * 0.5) / nf) * pw
            hy = pad_t + ph - (b.compression_ratio / max_r) * ph
            c.create_oval(hx - 3, hy - 3, hx + 3, hy + 3, fill=ACCENT_SPIKE, outline=BG_ROOT)

        sel_b = g.frame_to_batch[self._selected_idx]
        sb = rep.batches[sel_b]
        sx = pad_l + ((self._selected_idx + 0.5) / nf) * pw
        sy = pad_t + ph - (sb.compression_ratio / max_r) * ph
        c.create_line(sx, pad_t, sx, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))
        c.create_oval(sx - 4.2, sy - 4.2, sx + 4.2, sy + 4.2, fill=ACCENT_CURSOR, outline=BG_ROOT)

        c.create_text(
            pad_l, h - 8,
            text=f"─ Rate (×)  --- H/k  (gulv {1.0/rep.frames_per_batch:.3f} b/B)",
            fill=ACCENT_CLIENT, font=("Consolas", 7), anchor="w",
        )
        c.create_text(
            w - 8, h - 8,
            text=f"B#{sb.batch_id}: {sb.compression_ratio:.2f}× | H={sb.entropy_bits_per_byte:.2f}b",
            fill=ACCENT_CURSOR, font=("Consolas", 7, "bold"), anchor="e",
        )

    def _on_close(self) -> None:
        self.closing = True
        self._cancel_run = True
        self.root.destroy()


def run_app(
    preset: str = DEFAULT_PRESET,
    video_path: Optional[str] = None,
    bit_width: int = 16,
    num_frames: int = 88,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
    temporal_diff: bool = True,
    escape_singletons: bool = False,
    stability: float = 0.35,
    target_fps: float = 15.0,
) -> None:
    root = tk.Tk()
    BatchVideoThenSummaryApp(
        root=root,
        preset=preset,
        video_path=video_path,
        bit_width=bit_width,
        num_frames=num_frames,
        width=width,
        height=height,
        channels=channels,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
        stability=stability,
        target_fps=target_fps,
    )
    root.mainloop()
