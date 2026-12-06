#!/usr/bin/env python3
"""
Enhets- og integrasjonstester for 8-, 16-, 32- og 64-bits batch-pakket
Delta-Kanonisk Huffman (tapsfri roundtrip + bitplassering + ekte TCP + CRC32).
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.batch_huffman import (
    BatchDeltaHuffmanDecoder,
    BatchDeltaHuffmanEncoder,
    SUPPORTED_BIT_WIDTHS,
    build_length_limited_lengths_sparse,
    kraft_sum_sparse,
    pack_frames_to_words,
    unpack_words_to_frames,
)
from network.stream_nodes import BatchDeltaHuffmanStreamSession, run_batch_stream
from video.loader import load_preset_frames


def test_exact_bit_lane_placement() -> None:
    """Bekrefter at bilde j legges i eksakt bit [8j .. 8j+7] i samme tall."""
    f = [bytes([0x10 + j, 0xA0 + j, 0x00, 0xFF]) for j in range(8)]

    w16 = pack_frames_to_words(f[:2], 16)
    assert w16[0] == 0x1110, hex(w16[0])
    assert w16[1] == 0xA1A0, hex(w16[1])
    assert w16[2] == 0x0000
    assert w16[3] == 0xFFFF
    assert unpack_words_to_frames(w16, 16) == f[:2]

    w32 = pack_frames_to_words(f[:4], 32)
    assert w32[0] == 0x13121110, hex(w32[0])
    assert w32[3] == 0xFFFFFFFF
    assert unpack_words_to_frames(w32, 32) == f[:4]

    w64 = pack_frames_to_words(f[:8], 64)
    assert w64[0] == 0x1716151413121110, hex(w64[0])
    assert w64[2] == 0x0000000000000000
    assert w64[3] == 0xFFFFFFFFFFFFFFFF
    assert unpack_words_to_frames(w64, 64) == f[:8]

    # Del-batch (f.eks. 3 bilder i 64-bit)
    w_part = pack_frames_to_words(f[:3], 64)
    assert w_part[0] == 0x0000000000121110, hex(w_part[0])
    assert unpack_words_to_frames(w_part, 64, actual_frames=3) == f[:3]
    print("[OK] test_exact_bit_lane_placement (8/16/32/64-bit + del-batch)")


def test_large_alphabet_kraft_limiting() -> None:
    """Tester > 32 768 unike symboler (36 864 = 128x96x3) med L_max = 20."""
    weights = {i * 104729: (1 if i % 7 else 5) for i in range(36864)}
    lens = build_length_limited_lengths_sparse(weights, max_bits=20)
    assert len(lens) == 36864
    assert max(lens.values()) <= 20
    ks = kraft_sum_sparse(lens)
    assert ks <= 1.0 + 1e-12
    print(f"[OK] test_large_alphabet_kraft_limiting (U=36864, max_len={max(lens.values())}, kraft={ks:.6f})")


def test_random_high_entropy_roundtrip() -> None:
    rng = random.Random(42)
    for bw in SUPPORTED_BIT_WIDTHS:
        k = bw // 8
        for esc in (False, True):
            enc = BatchDeltaHuffmanEncoder(bit_width=bw, stability=0.35, escape_singletons=esc)
            dec = BatchDeltaHuffmanDecoder(bit_width=bw, escape_singletons=esc)
            for bidx in range(4):
                # Blanding av hyppige (0, små verdier) og tilfeldige singleton-ord
                frames = []
                for _ in range(k):
                    arr = bytearray(256)
                    for i in range(256):
                        if i < 120:
                            arr[i] = 0 if rng.random() < 0.85 else rng.randint(1, 3)
                        else:
                            arr[i] = rng.randint(0, 255)
                    frames.append(bytes(arr))
                words = pack_frames_to_words(frames, bw)
                er = enc.encode_words(words)
                dr = dec.decode_words(er.update_mode, er.delta_payload, er.compressed_data, er.bit_count, len(words))
                assert dr.words == words, f"Mismatch bw={bw} esc={esc} batch={bidx}"
                assert unpack_words_to_frames(dr.words, bw) == frames
                assert dr.kraft_value <= 1.0 + 1e-9
    print("[OK] test_random_high_entropy_roundtrip (8/16/32/64-bit, pure & escape)")


def test_tcp_stream_exact_frames_and_tail_batch() -> None:
    """Verifiserer bit-eksakt TCP-rekonstruksjon inkl. ikke-delelig bildelengde (19 bilder)."""
    frames, name = load_preset_frames("dynamisk", num_frames=19, width=64, height=48, channels=3)
    for bw in SUPPORTED_BIT_WIDTHS:
        k = bw // 8
        for tdiff in (True, False):
            for esc in (False, True):
                sess = BatchDeltaHuffmanStreamSession(
                    bit_width=bw, stability=0.35, temporal_diff=tdiff, escape_singletons=esc
                )
                recovered = []
                try:
                    for i in range(0, len(frames), k):
                        tel, rframes = sess.process_batch(frames[i : i + k], 64, 48, 3)
                        assert tel.crc_ok, f"CRC feil bw={bw} tdiff={tdiff} esc={esc}"
                        assert tel.client_kraft_sum <= 1.0 + 1e-9
                        recovered.extend(rframes)
                finally:
                    sess.close()
                assert recovered == frames, f"Frame mismatch bw={bw} tdiff={tdiff} esc={esc}"
    print("[OK] test_tcp_stream_exact_frames_and_tail_batch (19 bilder, alle 16 komboer)")


def test_real_nature_clip_64bit() -> None:
    frames, name = load_preset_frames("natur_solnedgang", num_frames=16, width=128, height=96, channels=3)
    for bw in (8, 16, 32, 64):
        for esc in (False, True):
            rep = run_batch_stream(
                frames, 128, 96, 3, bit_width=bw, stability=0.35,
                temporal_diff=True, escape_singletons=esc,
                preset_key="natur_solnedgang", source_name=name,
            )
            assert rep.crc_failures == 0
            assert rep.kraft_max <= 1.0 + 1e-9
    print("[OK] test_real_nature_clip_64bit (natur_solnedgang 128x96x3, 0 CRC-feil)")


if __name__ == "__main__":
    test_exact_bit_lane_placement()
    test_large_alphabet_kraft_limiting()
    test_random_high_entropy_roundtrip()
    test_tcp_stream_exact_frames_and_tail_batch()
    test_real_nature_clip_64bit()
    print("\nALLE BATCH-TESTER BESTÅTT!")
