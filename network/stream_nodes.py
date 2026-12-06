"""
Ekte lokal TCP Server <-> Klient videostrømming i batches (8-, 16-, 32-, 64-bit).

Fungerer helt likt som delta_huffman_video_natur, bortsett fra at k = bit_width // 8
påfølgende 8-bits bilder pakkes inn i ett 8k-bits heltall per piksel-kanal før
Delta-Kanonisk Huffman-koding og TCP-sending.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import socket
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

from codec.batch_huffman import (
    BatchDecodeResult,
    BatchDeltaHuffmanDecoder,
    BatchDeltaHuffmanEncoder,
    BatchEncodeResult,
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    pack_frames_to_words,
    unpack_words_to_frames,
)
from codec.protocol import (
    BatchPacket,
    HEADER_SIZE,
    compute_crc32,
    pack_batch_packet,
    recv_framed_message,
    send_framed_message,
    temporal_diff_decode,
    temporal_diff_encode,
    unpack_batch_packet,
)


@dataclass
class BatchTelemetry:
    batch_id: int
    frame_start: int
    frame_end: int  # inklusiv
    actual_frames: int
    bit_width: int
    width: int
    height: int
    channels: int
    temporal_diff: bool
    escape_singletons: bool

    raw_bytes: int
    update_mode: int
    delta_payload_bytes: int
    full_table_candidate_bytes: int
    compressed_data_bytes: int
    header_bytes: int
    total_wire_bytes: int
    pure_single_batch_wire_bytes: int
    bit_count: int

    unique_symbols: int
    singleton_count: int
    escaped_occurrences: int
    active_symbol_count: int
    changed_symbol_count: int

    entropy_bits_per_word: float
    entropy_bits_per_byte: float
    avg_len_bits_per_word: float
    avg_len_bits_per_byte: float

    server_encode_ms: float
    client_decode_ms: float
    client_kraft_sum: float
    crc_ok: bool

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.total_wire_bytes)

    @property
    def payload_only_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_data_bytes)


@dataclass
class BatchChangeEvent:
    batch_idx: int
    frame_start: int
    frame_end: int
    reason: str
    delta_bytes: int
    changed_symbols: int
    wire_bytes: int
    compression_ratio: float
    severity: float


@dataclass
class BatchExperimentReport:
    preset_key: str
    source_name: str
    bit_width: int
    frames_per_batch: int
    temporal_diff: bool
    escape_singletons: bool
    stability: float
    width: int
    height: int
    channels: int
    total_frames: int
    batches: List[BatchTelemetry]
    wall_time_ms: float
    total_encode_ms: float
    total_decode_ms: float

    total_raw_bytes: int
    total_wire_bytes: int
    total_compressed_data_bytes: int
    total_header_bytes: int
    total_delta_payload_bytes: int
    total_full_table_candidate_bytes: int
    total_pure_single_batch_wire_bytes: int
    crc_failures: int
    mode_counts: Dict[int, int]
    change_events: List[BatchChangeEvent] = field(default_factory=list)
    delta_threshold_bytes: float = 0.0

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    @property
    def compression_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_wire_bytes)

    @property
    def payload_only_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_compressed_data_bytes)

    @property
    def pure_single_batch_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_pure_single_batch_wire_bytes)

    @property
    def table_saved_pct(self) -> float:
        denom = max(1, self.total_full_table_candidate_bytes)
        return (self.total_full_table_candidate_bytes - self.total_delta_payload_bytes) / denom * 100.0

    @property
    def table_share_of_wire_pct(self) -> float:
        return self.total_delta_payload_bytes / max(1, self.total_wire_bytes) * 100.0

    @property
    def avg_entropy_bpb(self) -> float:
        if not self.batches:
            return 0.0
        return sum(b.entropy_bits_per_byte * b.raw_bytes for b in self.batches) / max(1, self.total_raw_bytes)

    @property
    def avg_code_len_bpb(self) -> float:
        if not self.batches:
            return 0.0
        return sum(b.bit_count for b in self.batches) / max(1, self.total_raw_bytes)

    @property
    def total_wire_bpb(self) -> float:
        return (self.total_wire_bytes * 8.0) / max(1, self.total_raw_bytes)

    @property
    def avg_unique_symbols(self) -> float:
        return sum(b.unique_symbols for b in self.batches) / max(1, len(self.batches))

    @property
    def max_unique_symbols(self) -> int:
        return max((b.unique_symbols for b in self.batches), default=0)

    @property
    def avg_singleton_pct(self) -> float:
        if not self.batches:
            return 0.0
        vals = [b.singleton_count / max(1, b.unique_symbols) * 100.0 for b in self.batches]
        return sum(vals) / len(vals)

    @property
    def avg_changed_symbols(self) -> float:
        return sum(b.changed_symbol_count for b in self.batches) / max(1, len(self.batches))

    @property
    def effective_fps(self) -> float:
        return (self.total_frames / (self.wall_time_ms / 1000.0)) if self.wall_time_ms > 0 else 0.0

    @property
    def kraft_min(self) -> float:
        return min((b.client_kraft_sum for b in self.batches), default=0.0)

    @property
    def kraft_max(self) -> float:
        return max((b.client_kraft_sum for b in self.batches), default=0.0)


def detect_batch_change_events(
    batches: List[BatchTelemetry],
) -> Tuple[List[BatchChangeEvent], float]:
    """Tilsvarende anomalideteksjon som i delta_huffman_video_natur, på batch-nivå."""
    n = len(batches)
    if n == 0:
        return [], 0.0

    deltas = [b.delta_payload_bytes for b in batches]
    chgs = [b.changed_symbol_count for b in batches]
    tail_d = deltas[1:] if n > 2 else deltas
    tail_c = chgs[1:] if n > 2 else chgs

    mean_d = sum(tail_d) / max(1, len(tail_d))
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in tail_d) / max(1, len(tail_d)))
    mean_c = sum(tail_c) / max(1, len(tail_c))
    std_c = math.sqrt(sum((x - mean_c) ** 2 for x in tail_c) / max(1, len(tail_c)))

    delta_thresh = max(18.0, mean_d + 0.95 * std_d)
    chg_thresh = max(14.0, mean_c + 0.95 * std_c)

    events: List[BatchChangeEvent] = []
    for i, b in enumerate(batches):
        reasons: List[str] = []
        sev = 0.0
        if i == 0:
            reasons.append("Starttabell")
            sev += 1.5
        if b.update_mode == MODE_FULL_TABLE:
            reasons.append("Full tabell")
            sev += 3.0
        if b.delta_payload_bytes >= delta_thresh and b.delta_payload_bytes > 0:
            reasons.append("Stor Δ-payload")
            sev += b.delta_payload_bytes / max(1.0, mean_d)
        if b.changed_symbol_count >= chg_thresh and b.changed_symbol_count > 0:
            if "Stor Δ-payload" not in reasons:
                reasons.append("Mange Δ-symboler")
            sev += b.changed_symbol_count / max(1.0, mean_c)
        if i > 0:
            # Normaliser per bilde slik at del-batch på slutten ikke lurer terskelen
            prev_per_f = max(1.0, batches[i - 1].total_wire_bytes / max(1, batches[i - 1].actual_frames))
            curr_per_f = b.total_wire_bytes / max(1, b.actual_frames)
            jump = curr_per_f / prev_per_f
            if jump >= 1.45 and (curr_per_f - prev_per_f) >= 1200.0:
                reasons.append("Sceneskift / Størrelseshopp")
                sev += jump * 1.4
        if reasons:
            events.append(
                BatchChangeEvent(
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
            )
    return events, delta_thresh


class BatchDeltaHuffmanStreamSession:
    """Live lokal TCP Server <-> Klient sesjon for 8/16/32/64-bits bilde-batches."""

    def __init__(
        self,
        bit_width: int = 8,
        stability: float = 0.35,
        temporal_diff: bool = True,
        escape_singletons: bool = False,
    ) -> None:
        self.bit_width = bit_width
        self.frames_per_batch = bit_width // 8
        self.stability = stability
        self.temporal_diff = temporal_diff
        self.escape_singletons = escape_singletons

        self.encoder = BatchDeltaHuffmanEncoder(
            bit_width=bit_width,
            stability=stability,
            escape_singletons=escape_singletons,
        )
        self.decoder = BatchDeltaHuffmanDecoder(
            bit_width=bit_width,
            escape_singletons=escape_singletons,
        )
        self._prev_srv_frame: Optional[bytes] = None
        self._prev_cli_frame: Optional[bytes] = None
        self._batch_id: int = 0
        self._frames_sent: int = 0

        self._listen_sock: Optional[socket.socket] = None
        self._srv_conn: Optional[socket.socket] = None
        self._cli_sock: Optional[socket.socket] = None
        self.port: int = 0
        self._running = False
        self._cli_thread: Optional[threading.Thread] = None
        self._decoded_evt = threading.Event()
        self._last_cli: Optional[Tuple[List[bytes], BatchDecodeResult, float, bool]] = None
        self._cli_err: Optional[str] = None
        self._start()

    def _start(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        self.port = srv.getsockname()[1]
        self._listen_sock = srv

        accepted: List[socket.socket] = []

        def _accept() -> None:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            accepted.append(conn)

        t = threading.Thread(target=_accept, daemon=True)
        t.start()

        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cli.connect(("127.0.0.1", self.port))
        t.join(timeout=5.0)
        if not accepted:
            raise RuntimeError("Klarte ikke koble opp lokal TCP server<->klient")
        self._srv_conn = accepted[0]
        self._cli_sock = cli
        self._running = True
        self._cli_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._cli_thread.start()

    def _recv_loop(self) -> None:
        assert self._cli_sock is not None
        sock = self._cli_sock
        while self._running:
            try:
                raw = recv_framed_message(sock)
                if raw is None:
                    break
                t0 = time.perf_counter()
                pkt = unpack_batch_packet(raw)
                expected_words = pkt.width * pkt.height * pkt.channels
                dec = self.decoder.decode_words(
                    update_mode=pkt.update_mode,
                    delta_payload=pkt.delta_payload,
                    compressed_data=pkt.compressed_data,
                    bit_count=pkt.bit_count,
                    expected_words=expected_words,
                )
                lanes = unpack_words_to_frames(dec.words, pkt.bit_width, pkt.actual_frames)
                recon_frames: List[bytes] = []
                for lane in lanes:
                    if pkt.temporal_diff:
                        rf = temporal_diff_decode(lane, self._prev_cli_frame)
                    else:
                        rf = lane
                    self._prev_cli_frame = rf
                    recon_frames.append(rf)
                decode_ms = (time.perf_counter() - t0) * 1000.0
                crc_ok = compute_crc32(b"".join(recon_frames)) == pkt.orig_crc32
                self._last_cli = (recon_frames, dec, decode_ms, crc_ok)
                self._cli_err = None
                self._decoded_evt.set()
            except Exception as exc:
                if self._running:
                    self._cli_err = f"{type(exc).__name__}: {exc}"
                    self._decoded_evt.set()
                break

    def process_batch(
        self, frames: Sequence[bytes], width: int, height: int, channels: int
    ) -> Tuple[BatchTelemetry, List[bytes]]:
        assert self._srv_conn is not None
        if not (1 <= len(frames) <= self.frames_per_batch):
            raise ValueError(
                f"Batch må ha 1..{self.frames_per_batch} bilder, fikk {len(frames)}"
            )
        bid = self._batch_id
        self._batch_id += 1
        f_start = self._frames_sent
        f_end = f_start + len(frames) - 1
        self._frames_sent += len(frames)

        t0 = time.perf_counter()
        raw_concat = b"".join(frames)
        orig_crc = compute_crc32(raw_concat)

        encoded_lanes: List[bytes] = []
        for fb in frames:
            if self.temporal_diff:
                lane = temporal_diff_encode(fb, self._prev_srv_frame)
            else:
                lane = fb
            self._prev_srv_frame = fb
            encoded_lanes.append(lane)

        words = pack_frames_to_words(encoded_lanes, self.bit_width)
        enc: BatchEncodeResult = self.encoder.encode_words(
            words, actual_raw_bytes=len(raw_concat)
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0

        pkt = BatchPacket(
            batch_id=bid,
            width=width,
            height=height,
            channels=channels,
            bit_width=self.bit_width,
            actual_frames=len(frames),
            update_mode=enc.update_mode,
            temporal_diff=self.temporal_diff,
            escape_singletons=self.escape_singletons,
            orig_crc32=orig_crc,
            bit_count=enc.bit_count,
            delta_payload=enc.delta_payload,
            compressed_data=enc.compressed_data,
        )
        wire = pack_batch_packet(pkt)

        self._decoded_evt.clear()
        send_framed_message(self._srv_conn, wire)
        if not self._decoded_evt.wait(timeout=30.0):
            raise TimeoutError("Tidsavbrudd ved venting på TCP-klientens batch-dekoding")
        if self._cli_err:
            raise RuntimeError(f"Klientfeil: {self._cli_err}")
        assert self._last_cli is not None
        recon_frames, dec, decode_ms, crc_ok = self._last_cli

        tel = BatchTelemetry(
            batch_id=bid,
            frame_start=f_start,
            frame_end=f_end,
            actual_frames=len(frames),
            bit_width=self.bit_width,
            width=width,
            height=height,
            channels=channels,
            temporal_diff=self.temporal_diff,
            escape_singletons=self.escape_singletons,
            raw_bytes=len(raw_concat),
            update_mode=enc.update_mode,
            delta_payload_bytes=len(enc.delta_payload),
            full_table_candidate_bytes=enc.full_table_bytes,
            compressed_data_bytes=len(enc.compressed_data),
            header_bytes=HEADER_SIZE,
            total_wire_bytes=len(wire),
            pure_single_batch_wire_bytes=enc.pure_single_batch_total_bytes + HEADER_SIZE,
            bit_count=enc.bit_count,
            unique_symbols=enc.unique_symbols,
            singleton_count=enc.singleton_count,
            escaped_occurrences=enc.escaped_occurrences,
            active_symbol_count=dec.active_symbol_count,
            changed_symbol_count=enc.changed_symbol_count,
            entropy_bits_per_word=enc.entropy_bits_per_word,
            entropy_bits_per_byte=enc.entropy_bits_per_byte,
            avg_len_bits_per_word=enc.avg_len_bits_per_word,
            avg_len_bits_per_byte=enc.avg_len_bits_per_byte,
            server_encode_ms=encode_ms,
            client_decode_ms=decode_ms,
            client_kraft_sum=dec.kraft_value,
            crc_ok=crc_ok,
        )
        return tel, recon_frames

    def close(self) -> None:
        self._running = False
        for s in (self._srv_conn, self._cli_sock, self._listen_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._srv_conn = None
        self._cli_sock = None
        self._listen_sock = None


def run_batch_stream(
    frames: Sequence[bytes],
    width: int,
    height: int,
    channels: int,
    bit_width: int = 8,
    stability: float = 0.35,
    temporal_diff: bool = True,
    escape_singletons: bool = False,
    preset_key: str = "custom",
    source_name: str = "Video",
) -> BatchExperimentReport:
    """Strømmer alle bilder i batches på k = bit_width // 8 over lokal TCP."""
    k = bit_width // 8
    session = BatchDeltaHuffmanStreamSession(
        bit_width=bit_width,
        stability=stability,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
    )
    tels: List[BatchTelemetry] = []
    t0 = time.perf_counter()
    try:
        for i in range(0, len(frames), k):
            chunk = frames[i : i + k]
            tel, _ = session.process_batch(chunk, width, height, channels)
            tels.append(tel)
    finally:
        session.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    mode_counts = {MODE_KEEP_PREV: 0, MODE_DELTA_UPDATE: 0, MODE_FULL_TABLE: 0}
    for b in tels:
        mode_counts[b.update_mode] = mode_counts.get(b.update_mode, 0) + 1

    events, thresh = detect_batch_change_events(tels)

    return BatchExperimentReport(
        preset_key=preset_key,
        source_name=source_name,
        bit_width=bit_width,
        frames_per_batch=k,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
        stability=stability,
        width=width,
        height=height,
        channels=channels,
        total_frames=len(frames),
        batches=tels,
        wall_time_ms=wall_ms,
        total_encode_ms=sum(b.server_encode_ms for b in tels),
        total_decode_ms=sum(b.client_decode_ms for b in tels),
        total_raw_bytes=sum(b.raw_bytes for b in tels),
        total_wire_bytes=sum(b.total_wire_bytes for b in tels),
        total_compressed_data_bytes=sum(b.compressed_data_bytes for b in tels),
        total_header_bytes=sum(b.header_bytes for b in tels),
        total_delta_payload_bytes=sum(b.delta_payload_bytes for b in tels),
        total_full_table_candidate_bytes=sum(b.full_table_candidate_bytes for b in tels),
        total_pure_single_batch_wire_bytes=sum(b.pure_single_batch_wire_bytes for b in tels),
        crc_failures=sum(1 for b in tels if not b.crc_ok),
        mode_counts=mode_counts,
        change_events=events,
        delta_threshold_bytes=thresh,
    )
