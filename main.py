#!/usr/bin/env python3
"""
Batch Delta-Kanonisk Huffman Video Streaming (Server -> TCP -> Klient)
for 8-, 16-, 32- og 64-bits bit-pakkede bilde-batches (k = 1, 2, 4, 8 bilder).

Kjøreflyt i Tkinter GUI (samme to-fase design som originalprosjektet):
  1. FASE 1 — BARE VIDEO:
     Viser kun videoen mens den strømmes i batches fra Server til Klient over
     ekte lokal TCP (127.0.0.1).
  2. FASE 2 — SLUTT-OPPSUMMERING MED HIGHLIGHT-GRAFER, BYTE-LANES & BILDEVISNING:
     Når videoen er ferdig, bytter vinduet automatisk til oppsummeringen med
     valg av bit-bredde (8/16/32/64 bit), hybrid escape-koding, klikkbare
     byte-lanes (F0..Fk-1), piksel-diff, 3 interaktive grafer og live 4-veis
     sammenligning (8 vs. 16 vs. 32 vs. 64 bit).

Eksempler:
  python main.py
  python main.py --preset natur_solnedgang --bits 16 --escape
  python main.py --preset rolig --bits 64
  python main.py --video videos/02_fossefall_skog.dhclip --bits 32
  python main.py --no-gui --preset natur_nordlys --compare
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.batch_huffman import (
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from network.stream_nodes import run_batch_stream
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Kjør Batch Delta-Huffman video (8/16/32/64 bit) med to-fase Tkinter GUI "
            "eller oppsummering i terminal."
        )
    )
    p.add_argument(
        "--preset",
        choices=list(SCENE_PRESETS.keys()),
        default=DEFAULT_PRESET,
        help=f"Innebygd videoklipp/scene dersom --video ikke er oppgitt (standard: {DEFAULT_PRESET}).",
    )
    p.add_argument(
        "--video",
        type=str,
        default=None,
        help="Valgfri sti til egen videofil (.dhclip/.mp4/.avi/.gif) eller bildemappe.",
    )
    p.add_argument(
        "--bits",
        type=int,
        choices=list(SUPPORTED_BIT_WIDTHS),
        default=16,
        help="Ordbredde per pakket batch-symbol: 8 (k=1), 16 (k=2), 32 (k=4), 64 (k=8) (standard: 16).",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=88,
        help="Antall bilder som skal kjøres (0 = alle bilder i fil, standard: 88 — delelig på 1,2,4,8).",
    )
    p.add_argument("--width", type=int, default=128, help="Bildebredde (standard: 128).")
    p.add_argument("--height", type=int, default=96, help="Bildehøyde (standard: 96).")
    p.add_argument("--fps", type=float, default=15.0, help="Mål-FPS under videoavspilling (standard: 15).")
    p.add_argument("--gray", action="store_true", help="Bruk 1-kanals gråtone i stedet for RGB.")
    p.add_argument("--no-temporal", action="store_true", help="Slå av inter-frame temporal diff (rå piksler).")
    p.add_argument(
        "--escape",
        action="store_true",
        help="Aktiver hybrid singleton-escape (count < 2 sendes som ESCAPE + rå literal).",
    )
    p.add_argument("--stability", type=float, default=0.35, help="EMA-stabilitet (0.00 - 0.90, standard: 0.35).")
    p.add_argument("--no-gui", action="store_true", help="Kjør uten GUI og skriv oppsummering i terminal.")
    p.add_argument(
        "--compare",
        action="store_true",
        help="Med --no-gui: sammenlign alle 4 bit-bredder (8, 16, 32, 64) side om side.",
    )
    return p


def _run_cli(args: argparse.Namespace, channels: int, temporal: bool) -> None:
    source: VideoSource
    if args.video:
        source = FileVideoSource(args.video, args.width, args.height, channels)
        source_name = f"Fil: {os.path.basename(args.video)}"
        preset_key = "custom_file"
        num_frames = args.frames if args.frames > 0 else source.suggested_frame_count(88)
    else:
        preset_key = args.preset
        source = create_preset_source(preset_key, args.width, args.height, channels)
        source_name = SCENE_PRESETS[preset_key]
        num_frames = args.frames if args.frames > 0 else source.suggested_frame_count(88)

    source.reset()
    frames: List[bytes] = [source.next_frame()[0] for _ in range(num_frames)]

    widths = list(SUPPORTED_BIT_WIDTHS) if args.compare else [args.bits]
    mode_lbl = "Hybrid Escape-DCH" if args.escape else "Ren Batch-DCH"
    td_lbl = "Temporal Δ" if temporal else "Rå piksler"

    if args.compare:
        print(f"=== SAMMENLIGNING 8/16/32/64 BIT ({num_frames} bilder, {source_name}, {mode_lbl}, {td_lbl}) ===")
        print(
            f"{'Bit':>4} | {'k':>1} | {'Batches':>7} | {'Wire b/B':>8} | {'Rate':>7} | "
            f"{'DataR':>7} | {'Tabell%':>7} | {'Unike':>7} | {'Sing%':>5} | {'K/D/F':<9} | {'FPS':>5} | CRC"
        )
        print("-" * 108)
        for bw in widths:
            rep = run_batch_stream(
                frames=frames,
                width=source.width,
                height=source.height,
                channels=source.channels,
                bit_width=bw,
                stability=args.stability,
                temporal_diff=temporal,
                escape_singletons=args.escape,
                preset_key=preset_key,
                source_name=source_name,
            )
            kdf = (
                f"{rep.mode_counts.get(MODE_KEEP_PREV, 0)}/"
                f"{rep.mode_counts.get(MODE_DELTA_UPDATE, 0)}/"
                f"{rep.mode_counts.get(MODE_FULL_TABLE, 0)}"
            )
            print(
                f"{bw:4d} | {rep.frames_per_batch:1d} | {rep.batch_count:7d} | "
                f"{rep.total_wire_bpb:8.3f} | {rep.compression_ratio:6.2f}x | "
                f"{rep.payload_only_ratio:6.2f}x | {rep.table_share_of_wire_pct:6.1f}% | "
                f"{rep.avg_unique_symbols:7.1f} | {rep.avg_singleton_pct:5.1f} | "
                f"{kdf:<9} | {rep.effective_fps:5.1f} | {'OK' if rep.crc_failures == 0 else rep.crc_failures}"
            )
        return

    rep = run_batch_stream(
        frames=frames,
        width=source.width,
        height=source.height,
        channels=source.channels,
        bit_width=args.bits,
        stability=args.stability,
        temporal_diff=temporal,
        escape_singletons=args.escape,
        preset_key=preset_key,
        source_name=source_name,
    )
    print(f"=== OPPSUMMERING ({rep.total_frames} bilder, {rep.batch_count} batches, {rep.bit_width}-bit k={rep.frames_per_batch}) ===")
    print(f"Kilde          : {rep.source_name} ({mode_lbl}, {td_lbl}, α={rep.stability:.2f})")
    print(f"Rådata         : {rep.total_raw_bytes / 1024:.1f} KiB")
    print(
        f"Sendt over TCP : {rep.total_wire_bytes / 1024:.1f} KiB "
        f"({rep.compression_ratio:.2f}x total, {rep.payload_only_ratio:.2f}x kun payload, {rep.total_wire_bpb:.3f} b/B)"
    )
    print(
        f"Kodebok / Δ    : {rep.total_delta_payload_bytes} B ({rep.table_share_of_wire_pct:.1f}% av wire, "
        f"spart {rep.table_saved_pct:.1f}% vs full kandidat)"
    )
    print(f"Unike / Sing.  : snitt {rep.avg_unique_symbols:.1f} (maks {rep.max_unique_symbols}), {rep.avg_singleton_pct:.1f}% singletons")
    print(
        f"Entropi / L̄/k  : H={rep.avg_entropy_bpb:.3f} b/B, L̄/k={rep.avg_code_len_bpb:.3f} b/B "
        f"(gulv {1.0 / rep.frames_per_batch:.3f} b/B)"
    )
    print(
        f"Moduser K/D/F  : {rep.mode_counts.get(MODE_KEEP_PREV, 0)} / "
        f"{rep.mode_counts.get(MODE_DELTA_UPDATE, 0)} / "
        f"{rep.mode_counts.get(MODE_FULL_TABLE, 0)}"
    )
    print(f"Kraft-sum      : {rep.kraft_min:.6f} .. {rep.kraft_max:.6f}")
    print(f"Gjennomstrøm.  : {rep.effective_fps:.1f} FPS (enc {rep.total_encode_ms:.0f} ms, dec {rep.total_decode_ms:.0f} ms)")
    print(f"CRC32-feil     : {rep.crc_failures}")


def main() -> None:
    args = build_parser().parse_args()
    channels = 1 if args.gray else 3
    temporal = not args.no_temporal

    if args.no_gui:
        _run_cli(args, channels, temporal)
        return

    from gui.app import run_app

    run_app(
        preset=args.preset,
        video_path=args.video,
        bit_width=args.bits,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        channels=channels,
        temporal_diff=temporal,
        escape_singletons=args.escape,
        stability=args.stability,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
