#!/usr/bin/env python3
"""
Komplett eksperimentkjøring for 8-, 16-, 32- og 64-bits batch-pakket
Delta-Kanonisk Huffman over ekte lokal TCP (127.0.0.1).

Kjører 88 bilder (eksakt multiplum av 1, 2, 4 og 8 for rettferdig sammenligning)
på alle 6 forhåndsinnstillinger × 4 bitbredder (8, 16, 32, 64):
  1. Pure DCH + temporal_diff=True   (identisk algoritme som original, bare i batches)
  2. Pure DCH + temporal_diff=False  (rå piksler pakket i 8/16/32/64-bit)
  3. Hybrid Escape DCH + temporal_diff=True  (singleton count==1 via ESCAPE + rå literal)

Lagrer:
  - results/experiment_results.json (inkl. per-batch tidsserier for grafer)
  - results/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from codec.batch_huffman import (
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from network.stream_nodes import BatchExperimentReport, run_batch_stream
from video.loader import PRESET_KEYS, load_preset_frames


def report_to_summary(rep: BatchExperimentReport, variant: str) -> Dict[str, Any]:
    return {
        "variant": variant,
        "preset": rep.preset_key,
        "source_name": rep.source_name,
        "bit_width": rep.bit_width,
        "frames_per_batch": rep.frames_per_batch,
        "batch_count": rep.batch_count,
        "total_frames": rep.total_frames,
        "temporal_diff": rep.temporal_diff,
        "escape_singletons": rep.escape_singletons,
        "stability": rep.stability,
        "raw_bytes": rep.total_raw_bytes,
        "wire_bytes": rep.total_wire_bytes,
        "header_bytes": rep.total_header_bytes,
        "table_bytes": rep.total_delta_payload_bytes,
        "full_table_cand_bytes": rep.total_full_table_candidate_bytes,
        "data_bytes": rep.total_compressed_data_bytes,
        "pure_single_wire_bytes": rep.total_pure_single_batch_wire_bytes,
        "ratio_wire": round(rep.compression_ratio, 4),
        "ratio_payload_only": round(rep.payload_only_ratio, 4),
        "ratio_pure_single": round(rep.pure_single_batch_ratio, 4),
        "table_saved_pct": round(rep.table_saved_pct, 2),
        "table_share_wire_pct": round(rep.table_share_of_wire_pct, 2),
        "entropy_bpb": round(rep.avg_entropy_bpb, 4),
        "code_len_bpb": round(rep.avg_code_len_bpb, 4),
        "wire_bpb": round(rep.total_wire_bpb, 4),
        "huffman_floor_bpb": round(1.0 / rep.frames_per_batch, 4),
        "avg_unique_syms": round(rep.avg_unique_symbols, 1),
        "max_unique_syms": rep.max_unique_symbols,
        "avg_singleton_pct": round(rep.avg_singleton_pct, 2),
        "avg_changed_syms": round(rep.avg_changed_symbols, 1),
        "modes_keep": rep.mode_counts[MODE_KEEP_PREV],
        "modes_delta": rep.mode_counts[MODE_DELTA_UPDATE],
        "modes_full": rep.mode_counts[MODE_FULL_TABLE],
        "events_count": len(rep.change_events),
        "delta_thresh_bytes": round(rep.delta_threshold_bytes, 1),
        "enc_ms_total": round(rep.total_encode_ms, 1),
        "dec_ms_total": round(rep.total_decode_ms, 1),
        "wall_ms": round(rep.wall_time_ms, 1),
        "effective_fps": round(rep.effective_fps, 2),
        "kraft_min": round(rep.kraft_min, 6),
        "kraft_max": round(rep.kraft_max, 6),
        "crc_failures": rep.crc_failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kjør 8/16/32/64-bit batch Delta-Huffman eksperimenter.")
    parser.add_argument("--frames", type=int, default=88, help="Antall bilder (std. 88 = delelig på 1,2,4,8).")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--stability", type=float, default=0.35)
    parser.add_argument("--presets", nargs="*", default=PRESET_KEYS)
    args = parser.parse_args()

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    # Last alle videobilder én gang i minne
    loaded: Dict[str, tuple[List[bytes], str]] = {}
    for pk in args.presets:
        loaded[pk] = load_preset_frames(pk, args.frames, args.width, args.height, 3)

    variants = [
        ("pure_tdiff", True, False),
        ("pure_raw", False, False),
        ("escape_tdiff", True, True),
    ]

    summary_rows: List[Dict[str, Any]] = []
    traces: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    t_all = time.perf_counter()

    hdr = (
        f"{'Variant':<13} | {'Preset':<16} | {'Bit':>3} | {'k':>1} | "
        f"{'H(b/B)':>6} | {'L(b/B)':>6} | {'Wire b/B':>8} | "
        f"{'Rate':>6} | {'DataR':>6} | {'Unike':>7} | {'Sing%':>5} | "
        f"{'Tabell%':>7} | {'K/D/F':<9} | {'FPS':>5} | {'CRC':>3}"
    )
    print(hdr)
    print("-" * len(hdr))

    for var_name, tdiff, esc in variants:
        for pk in args.presets:
            frames, sname = loaded[pk]
            for bw in SUPPORTED_BIT_WIDTHS:
                rep = run_batch_stream(
                    frames=frames,
                    width=args.width,
                    height=args.height,
                    channels=3,
                    bit_width=bw,
                    stability=args.stability,
                    temporal_diff=tdiff,
                    escape_singletons=esc,
                    preset_key=pk,
                    source_name=sname,
                )
                assert rep.crc_failures == 0, f"CRC FEIL på {var_name}/{pk}/{bw}bit!"
                row = report_to_summary(rep, var_name)
                summary_rows.append(row)

                kdf = f"{row['modes_keep']}/{row['modes_delta']}/{row['modes_full']}"
                print(
                    f"{var_name:<13} | {pk:<16} | {bw:3d} | {bw//8:1d} | "
                    f"{row['entropy_bpb']:6.3f} | {row['code_len_bpb']:6.3f} | {row['wire_bpb']:8.3f} | "
                    f"{row['ratio_wire']:5.2f}x | {row['ratio_payload_only']:5.2f}x | "
                    f"{row['avg_unique_syms']:7.1f} | {row['avg_singleton_pct']:5.1f} | "
                    f"{row['table_share_wire_pct']:6.1f}% | {kdf:<9} | {row['effective_fps']:5.1f} | "
                    f"{'OK' if row['crc_failures'] == 0 else 'ERR':>3}"
                )

                # Lagre per-batch tidsserier for anomaligrafer
                if var_name in ("pure_tdiff", "escape_tdiff") and pk in ("natur_solnedgang", "dynamisk", "rolig"):
                    tkey = f"{var_name}:{pk}"
                    traces.setdefault(tkey, {})[str(bw)] = [
                        {
                            "batch_id": b.batch_id,
                            "f_start": b.frame_start,
                            "f_end": b.frame_end,
                            "actual_frames": b.actual_frames,
                            "wire_per_frame": round(b.total_wire_bytes / b.actual_frames, 1),
                            "data_per_frame": round(b.compressed_data_bytes / b.actual_frames, 1),
                            "table_per_frame": round(b.delta_payload_bytes / b.actual_frames, 1),
                            "unique_syms": b.unique_symbols,
                            "singleton_pct": round(b.singleton_count / max(1, b.unique_symbols) * 100.0, 1),
                            "entropy_bpb": round(b.entropy_bits_per_byte, 4),
                            "code_len_bpb": round(b.avg_len_bits_per_byte, 4),
                            "mode": b.update_mode,
                            "changed_syms": b.changed_symbol_count,
                        }
                        for b in rep.batches
                    ]

    # Sjekk også at 90 bilder (ikke delelig på 4 eller 8) gir 0 CRC-feil
    tail_check = []
    f90, sn90 = load_preset_frames("natur_solnedgang", 90, args.width, args.height, 3)
    for bw in SUPPORTED_BIT_WIDTHS:
        r90 = run_batch_stream(f90, args.width, args.height, 3, bit_width=bw, temporal_diff=True, escape_singletons=False, preset_key="natur_solnedgang", source_name=sn90)
        assert r90.crc_failures == 0
        tail_check.append({"bit_width": bw, "frames": 90, "batches": r90.batch_count, "last_batch_frames": r90.batches[-1].actual_frames, "ratio_wire": round(r90.compression_ratio, 4), "crc_failures": r90.crc_failures})

    payload = {
        "meta": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "frames": args.frames,
            "width": args.width,
            "height": args.height,
            "channels": 3,
            "bytes_per_frame": args.width * args.height * 3,
            "stability": args.stability,
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        },
        "summary": summary_rows,
        "traces": traces,
        "tail_check_90": tail_check,
    }

    json_path = os.path.join(out_dir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nFerdig på {payload['meta']['total_elapsed_s']:.1f} s! Totalt {len(summary_rows)} kjøringer, 0 CRC32-feil.")
    print(f"Lagret: {json_path}")
    print(f"Lagret: {csv_path}")


if __name__ == "__main__":
    main()
