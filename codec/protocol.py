"""
Binær nettverksprotokoll (DHVB — Delta Huffman Video Batch) for TCP-strømming
av 8-, 16-, 32- og 64-bits batch-pakkede videobilder.

Pakkestruktur (Big-Endian, fast 32-byte header):
  Offset  Størrelse  Felt
  0       4 B        Magic: b"DHVB"
  4       4 B        batch_id (uint32)
  8       2 B        width (uint16)
  10      2 B        height (uint16)
  12      1 B        channels (uint8: 1=Gråtone, 3=RGB)
  13      1 B        bit_width (uint8: 8, 16, 32, 64)
  14      1 B        actual_frames (uint8: 1..bit_width//8)
  15      1 B        flags (bits 0..1=update_mode, bit 2=temporal_diff, bit 3=escape_singletons)
  16      4 B        orig_crc32 (uint32: CRC32 over konkatenerte originalbilder i batchen)
  20      4 B        delta_payload_len (uint32: støtter store glisne 32/64-bit tabeller!)
  24      4 B        bit_count (uint32: eksakt antall kodede databit)
  28      4 B        compressed_len (uint32)
  ---------------------------------------------------------
  Header total: 32 bytes
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import struct
from typing import Optional
import zlib

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

MAGIC = b"DHVB"
HEADER_FMT = ">4sIHHBBBBIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32 bytes

FLAG_MODE_MASK = 0x03
FLAG_TEMPORAL_DIFF = 0x04
FLAG_ESCAPE_SINGLETONS = 0x08


@dataclass
class BatchPacket:
    batch_id: int
    width: int
    height: int
    channels: int
    bit_width: int
    actual_frames: int
    update_mode: int
    temporal_diff: bool
    escape_singletons: bool
    orig_crc32: int
    bit_count: int
    delta_payload: bytes
    compressed_data: bytes

    @property
    def header_bytes(self) -> int:
        return HEADER_SIZE

    @property
    def total_wire_bytes(self) -> int:
        return HEADER_SIZE + len(self.delta_payload) + len(self.compressed_data)


def pack_batch_packet(pkt: BatchPacket) -> bytes:
    flags = (
        (pkt.update_mode & FLAG_MODE_MASK)
        | (FLAG_TEMPORAL_DIFF if pkt.temporal_diff else 0)
        | (FLAG_ESCAPE_SINGLETONS if pkt.escape_singletons else 0)
    )
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        pkt.batch_id,
        pkt.width,
        pkt.height,
        pkt.channels,
        pkt.bit_width,
        pkt.actual_frames,
        flags,
        pkt.orig_crc32 & 0xFFFFFFFF,
        len(pkt.delta_payload),
        pkt.bit_count,
        len(pkt.compressed_data),
    )
    return header + pkt.delta_payload + pkt.compressed_data


def unpack_batch_packet(raw: bytes) -> BatchPacket:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Pakke for kort: {len(raw)} < {HEADER_SIZE}")
    (
        magic,
        batch_id,
        width,
        height,
        channels,
        bit_width,
        actual_frames,
        flags,
        orig_crc32,
        delta_len,
        bit_count,
        comp_len,
    ) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])

    if magic != MAGIC:
        raise ValueError(f"Ugyldig pakke-magic: {magic!r}")
    expected_total = HEADER_SIZE + delta_len + comp_len
    if len(raw) != expected_total:
        raise ValueError(f"Pakkelengde stemmer ikke: {len(raw)} != {expected_total}")

    d_end = HEADER_SIZE + delta_len
    return BatchPacket(
        batch_id=batch_id,
        width=width,
        height=height,
        channels=channels,
        bit_width=bit_width,
        actual_frames=actual_frames,
        update_mode=flags & FLAG_MODE_MASK,
        temporal_diff=bool(flags & FLAG_TEMPORAL_DIFF),
        escape_singletons=bool(flags & FLAG_ESCAPE_SINGLETONS),
        orig_crc32=orig_crc32,
        bit_count=bit_count,
        delta_payload=raw[HEADER_SIZE:d_end],
        compressed_data=raw[d_end : d_end + comp_len],
    )


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def temporal_diff_encode(curr: bytes, prev: Optional[bytes]) -> bytes:
    """Tapsfri inter-frame residual: (curr[i] - prev[i]) mod 256."""
    if prev is None or len(prev) != len(curr):
        return curr
    if _HAS_NUMPY:
        a = np.frombuffer(curr, dtype=np.uint8)
        b = np.frombuffer(prev, dtype=np.uint8)
        return np.subtract(a, b, dtype=np.uint8).tobytes()
    return bytes((a - b) & 0xFF for a, b in zip(curr, prev))


def temporal_diff_decode(residual: bytes, prev: Optional[bytes]) -> bytes:
    """Rekonstruerer tapsfritt bilde: (prev[i] + residual[i]) mod 256."""
    if prev is None or len(prev) != len(residual):
        return residual
    if _HAS_NUMPY:
        a = np.frombuffer(prev, dtype=np.uint8)
        b = np.frombuffer(residual, dtype=np.uint8)
        return np.add(a, b, dtype=np.uint8).tobytes()
    return bytes((a + b) & 0xFF for a, b in zip(prev, residual))


def send_framed_message(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_framed_message(sock: socket.socket) -> Optional[bytes]:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    if length == 0:
        return b""
    return _recv_exact(sock, length)
