"""Minimal uncompressed float32 RGB TIFF I/O (what dtduo-cli color-test reads and writes bit-exactly)."""
from __future__ import annotations

import struct

import numpy as np


def write_f32(path, img):
    """img: [H, W, 3] float32 -> uncompressed little-endian TIFF, one strip, contiguous."""
    img = np.ascontiguousarray(img, np.float32)
    H, W, C = img.shape
    data = img.tobytes()
    entries = []

    def ent(tag, typ, count, value):
        entries.append((tag, typ, count, value))

    n_entries = 11
    ifd_off = 8
    ifd_size = 2 + n_entries * 12 + 4
    extra = ifd_off + ifd_size
    bps_off = extra
    sf_off = bps_off + 2 * C
    data_off = (sf_off + 2 * C + 15) // 16 * 16
    ent(256, 4, 1, W)
    ent(257, 4, 1, H)
    ent(258, 3, C, bps_off)
    ent(259, 3, 1, 1)
    ent(262, 3, 1, 2)
    ent(273, 4, 1, data_off)
    ent(277, 3, 1, C)
    ent(278, 4, 1, H)
    ent(279, 4, 1, len(data))
    ent(284, 3, 1, 1)
    ent(339, 3, C, sf_off)
    out = bytearray(b"II*\x00" + struct.pack("<I", ifd_off))
    out += struct.pack("<H", n_entries)
    for tag, typ, count, value in entries:
        if typ == 3 and count == 1:
            out += struct.pack("<HHIHH", tag, typ, count, value, 0)
        else:
            out += struct.pack("<HHII", tag, typ, count, value)
    out += struct.pack("<I", 0)
    out += struct.pack("<" + "H" * C, *([32] * C))
    out += struct.pack("<" + "H" * C, *([3] * C))
    out += b"\x00" * (data_off - len(out))
    out += data
    open(path, "wb").write(bytes(out))


def read_f32(path):
    """Uncompressed float32 (or uint16/uint8) chunky TIFF -> [H, W, C] float32."""
    b = open(path, "rb").read()
    e = "<" if b[:2] == b"II" else ">"
    (off,) = struct.unpack(e + "I", b[4:8])
    (n,) = struct.unpack(e + "H", b[off:off + 2])
    tags = {}
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
    fmt = {1: "B", 2: "c", 3: "H", 4: "I", 11: "f", 12: "d", 16: "Q"}
    for i in range(n):
        p = off + 2 + 12 * i
        tag, typ, cnt = struct.unpack(e + "HHI", b[p:p + 8])
        sz = sizes.get(typ, 1) * cnt
        vp = p + 8 if sz <= 4 else struct.unpack(e + "I", b[p + 8:p + 12])[0]
        if typ in fmt and typ != 2:
            tags[tag] = struct.unpack(e + fmt[typ] * cnt, b[vp:vp + sz])
    W, H = tags[256][0], tags[257][0]
    C = tags.get(277, (1,))[0]
    bps = tags[258][0]
    sf = tags.get(339, (1,))[0]
    assert tags.get(259, (1,))[0] == 1, "compressed TIFF"
    assert tags.get(284, (1,))[0] == 1, "planar TIFF"
    dt = {(32, 3): "f4", (16, 1): "u2", (8, 1): "u1", (16, 3): "f2"}[(bps, sf)]
    raw = b"".join(b[o:o + c] for o, c in zip(tags[273], tags[279]))
    a = np.frombuffer(raw, np.dtype(e + dt)).reshape(H, W, C)
    if dt == "u2":
        return a.astype(np.float32) / 65535
    if dt == "u1":
        return a.astype(np.float32) / 255
    return a.astype(np.float32)
