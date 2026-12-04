"""darktable 5.6.2 raw front-end on the Apple Neural Engine.

develop(raw) returns the image as darktable has it right after `channelmixerrgb` in the default scene-referred
workflow (scene-linear, linear Rec.2020, full resolution, orientation applied):

    rawprepare -> temperature (as shot, "late correction") -> highlights (inpaint opposed) -> demosaic (RCD)
    -> flip -> exposure (+0.7 EV - exif bias, black -0.000244) -> colorin (camera matrix -> Rec.2020)
    -> channelmixerrgb (CAT16, illuminant as shot, gamut compression 1, clip)
    [-> second channelmixerrgb (CAT16 from a custom illuminant xy) when wb_xy is given]

Split of the work
  CPU  raw decode (rawpy/LibRaw), EXIF + cameras.xml metadata, per-photo parameters (darktable's commit_params
       maths), the global statistics of the opposed highlight reconstruction (chrominance offsets), and the
       outermost 12 px frame of the image (PPG border + darktable's RCD tile-edge behaviour, exact NumPy port).
  ANE  one compiled program per (tile size, CFA layout, 2nd-CAT on/off) does, per tile of the polyphase raw:
       white balance, opposed inpainting, the whole RCD demosaic, exposure, colorin, CAT16, gamut compression,
       clipping (and the 2nd CAT). Every per-photo value arrives through the small `z_par` input.

Raw decoding uses LibRaw (rawpy); where it differs from darktable's rawspeed the difference is undone on the CPU
(Sony compressed ARW2: rawspeed's dithered tone-curve lookup is reproduced bit for bit; Sony lossless ARW: the
SonyRawImageSize sub-frame). Black / white levels come from LibRaw (same Sony SR2 tags as rawspeed).

Everything here is a port of darktable's C code; see the comments on each function for the source.

CLI: python fujiane/frontend.py <raw> [--out x.npy|x.tif] [--ev EV] [--black B] [--wb-xy X Y]
"""
from __future__ import annotations

import concurrent.futures as cf
import itertools
import math
import os
import struct
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

F32 = np.float32
CAMERAS_XML = os.environ.get("FUJIANE_CAMERAS_XML",
                             "/Applications/darktable.app/Contents/Resources/share/darktable/rawspeed/cameras.xml")

# ============================================================================ metadata (TIFF / EXIF / cameras.xml)
_TSIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8}
_TFMT = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I", 16: "Q"}


def _tiff_ifds(path):
    """Walks every IFD of a TIFF-based raw (IFD chain, SubIFDs, Exif IFD) -> list of (kind, {tag: values})."""
    out = []
    with open(path, "rb") as f:
        hdr = f.read(8)
        e = "<" if hdr[:2] == b"II" else ">"
        (off0,) = struct.unpack(e + "I", hdr[4:8])

        def val(typ, cnt, raw, f):
            sz = _TSIZE.get(typ, 1) * cnt
            if sz > 4:
                (p,) = struct.unpack(e + "I", raw)
                f.seek(p)
                data = f.read(sz)
            else:
                data = raw[:sz]
            if typ == 2:
                return data.split(b"\0")[0].decode("latin-1", "replace").strip()
            if typ in (5, 10):
                v = struct.unpack(e + ("I" if typ == 5 else "i") * (2 * cnt), data)
                return [v[2 * i] / v[2 * i + 1] if v[2 * i + 1] else 0.0 for i in range(cnt)]
            if typ in _TFMT:
                return list(struct.unpack(e + _TFMT[typ] * cnt, data))
            return data

        seen = set()

        def walk(off, kind, chain):
            while off and off not in seen and len(seen) < 64:
                seen.add(off)
                f.seek(off)
                (n,) = struct.unpack(e + "H", f.read(2))
                ents = f.read(12 * n)
                (nxt,) = struct.unpack(e + "I", f.read(4))
                tags = {}
                for i in range(n):
                    tag, typ, cnt = struct.unpack(e + "HHI", ents[12 * i:12 * i + 8])
                    if cnt > 1 << 20:
                        continue
                    pos = f.tell()
                    try:
                        tags[tag] = val(typ, cnt, ents[12 * i + 8:12 * i + 12], f)
                    except struct.error:
                        pass
                    f.seek(pos)
                out.append((kind, tags))
                for sub in tags.get(0x014A, []) if isinstance(tags.get(0x014A), list) else []:
                    walk(sub, "sub", False)
                if 0x8769 in tags:
                    walk(tags[0x8769][0], "exif", False)
                off = nxt if chain else 0

        walk(off0, "ifd0", True)
    return out


def _cameras_xml(make, model):
    """darktable's rawspeed camera entry: CFA (2x2 colour indices), crop, sensor levels, XYZ->CAM matrix."""
    root = ET.parse(CAMERAS_XML).getroot()
    mk, md = make.upper().strip(), model.strip()
    best = None
    for cam in root.iter("Camera"):
        if cam.get("make", "").upper() == mk and cam.get("model", "") == md and cam.get("supported", "yes") != "no":
            if cam.get("mode") in (None, ""):
                best = cam
                break
            best = best or cam
    if best is None:
        raise RuntimeError(f"camera {make} {model} not in cameras.xml")
    cfa = np.zeros((2, 2), np.int64)
    cmap = {"RED": 0, "GREEN": 1, "BLUE": 2}
    c = best.find("CFA")
    for col in c.findall("Color"):
        cfa[int(col.get("y")), int(col.get("x"))] = cmap[col.text.strip()]
    cr = best.find("Crop")
    crop = tuple(int(cr.get(k)) for k in ("x", "y", "width", "height")) if cr is not None else (0, 0, 0, 0)
    sen = best.find("Sensor")
    m = None
    cm = best.find("ColorMatrices/ColorMatrix")
    if cm is not None:
        rows = sorted(cm.findall("ColorMatrixRow"), key=lambda r: int(r.get("plane")))
        m = np.array([[float(v) / 10000.0 for v in r.text.split()] for r in rows], np.float32)
    return dict(cfa=cfa, crop=crop, sensor=(int(sen.get("black")), int(sen.get("white"))) if sen is not None else None,
                xyz_to_cam=m)


def read_meta(path):
    """EXIF bits darktable uses (orientation, exposure bias) and the raw IFD's size / crop tags."""
    ifds = _tiff_ifds(path)
    t0 = ifds[0][1]
    make = t0.get(0x010F, "")
    model = t0.get(0x0110, "")
    orient = (t0.get(0x0112) or [1])[0]
    bias = None
    for kind, tags in ifds:
        if kind == "exif" and 0x9204 in tags:
            bias = float(np.float32(tags[0x9204][0]))
    raw_ifd = None
    for kind, tags in ifds:
        comp = (tags.get(0x0103) or [0])[0]
        if comp in (7, 32767, 32769, 32770, 1) and 0x0100 in tags and (tags[0x0100][0] > 1000):
            if raw_ifd is None or tags[0x0100][0] > raw_ifd[0x0100][0]:
                raw_ifd = tags
    raw_info = None
    if raw_ifd and 0x0111 in raw_ifd and 0x0117 in raw_ifd:
        raw_info = dict(width=raw_ifd[0x0100][0], height=(raw_ifd.get(0x0101) or [0])[0],
                        offset=raw_ifd[0x0111][0], count=raw_ifd[0x0117][0], sony_curve=raw_ifd.get(0x7010))
    return dict(make=make, model=model, orientation=orient, exposure_bias=bias,
                compression=(raw_ifd.get(0x0103) or [0])[0] if raw_ifd else 0,
                sony_raw_size=tuple(raw_ifd[0x7038][:2]) if raw_ifd and 0x7038 in raw_ifd else None,
                raw_ifd=raw_info)


def _sony_arw2_rawspeed(path, info, full):
    """Sony compressed ARW2 (8 bits per pixel, 11-bit values through a tone curve): LibRaw returns curve[2p],
    rawspeed (darktable) a *dithered* lookup between the neighbouring curve entries (RawImageCurveGuard ->
    setTable(curve, dither=true); SonyArw2Decompressor seeds the generator per row with the first 24 bits of the
    row's data). The dither is on average -0.75 DN in the first curve segment and -0.25 DN above, i.e. a
    visible black offset. This reproduces rawspeed's values bit for bit from LibRaw's output."""
    H, W = full.shape
    if (info is None or info["sony_curve"] is None or info["count"] != H * W or info["width"] != W
            or info["height"] != H or W % 32):
        return full
    sc = [0, 0, 0, 0, 0, 4095]
    for i in range(4):
        sc[i + 1] = (int(info["sony_curve"][i]) >> 2) & 0xFFF
    curve = np.arange(0x4001, dtype=np.int64)
    for i in range(5):
        for j in range(sc[i] + 1, sc[i + 1] + 1):
            curve[j] = curve[j - 1] + (1 << i)
    lower = np.minimum(np.concatenate([curve[:1], curve[:-1]]), curve)
    upper = np.maximum(np.concatenate([curve[1:], curve[-1:]]), curve)
    delta = upper - lower
    base = np.clip(curve - (delta + 2) // 4, 0, 65535)
    idx = np.arange(0, 4096, 2)
    inv = np.full(65536, -1, np.int64)
    inv[curve[idx]] = idx
    if (inv[full[::7, ::5]] < 0).any():  # not curve[2p] (sampled check): some other LibRaw path, leave it
        return full
    Bv = np.where(inv >= 0, base[np.maximum(inv, 0)], 0).astype(np.uint16)
    Dv = np.where(inv >= 0, delta[np.maximum(inv, 0)], 0).astype(np.uint16)
    mm = np.memmap(path, np.uint8, "r", offset=info["offset"], shape=(H, W))
    seed = mm[:, 0].astype(np.uint32) | (mm[:, 1].astype(np.uint32) << 8) | (mm[:, 2].astype(np.uint32) << 16)
    del mm
    # generator state per pixel in decode order: per 32 columns, the 16 even ones then the 16 odd ones
    n = np.arange(W)
    g, j = n // 32, n % 32
    col = np.where(j < 16, 32 * g + 2 * j, 32 * g + 2 * (j - 16) + 1)
    Rt = np.empty((W, H), np.uint16)
    rr = seed
    m16, c15700, s16, m11 = np.uint32(65535), np.uint32(15700), np.uint32(16), np.uint32(2047)
    for k in range(W):
        np.bitwise_and(rr, m11, out=Rt[col[k]], casting="unsafe")
        rr = c15700 * (rr & m16) + (rr >> s16)
    R = np.ascontiguousarray(Rt.T)
    out = np.multiply(Dv[full], R, dtype=np.uint32)
    out += np.uint32(1024)
    out >>= np.uint32(12)
    res = Bv[full]
    res += out.astype(np.uint16)
    return res


# ============================================================================ raw loading
class Raw:
    """The mosaic as darktable's rawprepare sees it, plus the metadata the front-end needs."""


def load_raw(path):
    import rawpy
    t0 = time.perf_counter()
    meta = read_meta(path)
    cam = _cameras_xml(meta["make"], meta["model"])
    t1 = time.perf_counter()
    rp = rawpy.imread(path)
    full = rp.raw_image  # uint16, whole sensor (decodes here)
    if meta["make"].upper().startswith("SONY") and meta["compression"] == 32767:
        full = _sony_arw2_rawspeed(path, meta["raw_ifd"], full)
    t2 = time.perf_counter()
    Hs, Ws = full.shape
    # rawspeed ArwDecoder: compression 7 (lossless JPEG) -> sub-frame (0, 0, SonyRawImageSize), otherwise the
    # cameras.xml crop (width/height <= 0 are relative to the right / bottom edge). rawprepare applies it.
    if meta["compression"] == 7 and meta["sony_raw_size"]:
        x0, y0, w, h = 0, 0, int(meta["sony_raw_size"][0]), int(meta["sony_raw_size"][1])
    else:
        cx, cy, cw, ch = cam["crop"]
        x0, y0 = cx, cy
        w = cw if cw > 0 else Ws - cx + cw
        h = ch if ch > 0 else Hs - cy + ch
    r = Raw()
    r.path, r.meta, r.cam = path, meta, cam
    r.full = full
    r.crop = (x0, y0, w, h)
    r.mosaic = full[y0:y0 + h, x0:x0 + w]
    # CFA of the cropped mosaic (2x2 colour indices 0 R, 1 G, 2 B)
    cfa = np.roll(cam["cfa"], (-y0, -x0), axis=(0, 1))
    r.cfa = cfa
    if sorted(cfa.ravel().tolist()) != [0, 1, 1, 2]:
        raise RuntimeError("only Bayer sensors are supported")
    # black / white: darktable reads Sony's SR2 levels through rawspeed; LibRaw reads the same tags.
    blk = np.asarray(rp.black_level_per_channel, np.float64)
    rpat = np.asarray(rp.raw_pattern)
    black = np.zeros((2, 2), np.float64)
    for yy in range(2):
        for xx in range(2):
            black[yy, xx] = blk[rpat[(yy + y0) % 2, (xx + x0) % 2]]
    r.black = black
    wl = getattr(rp, "camera_white_level_per_channel", None)
    r.white = float(max(wl)) if wl is not None and max(wl) > 0 else float(rp.white_level)
    wb = np.asarray(rp.camera_whitebalance, np.float64)[:3]
    r.wb = wb
    m = cam["xyz_to_cam"]
    if m is None:
        m = np.asarray(rp.rgb_xyz_matrix, np.float32)[:3]
    r.xyz_to_cam = np.asarray(m, np.float32)
    r.t_meta = t1 - t0
    r.t_decode = t2 - t1
    r._rp = rp
    return r


# ============================================================================ colour science (darktable ports)
XYZ_to_CAT16 = np.array([[0.401288, 0.650173, -0.051461], [-0.250268, 1.204414, 0.045854],
                         [-0.002079, 0.048952, 0.953127]], np.float32)
CAT16_to_XYZ = np.array([[1.862068, -1.011255, 0.149187], [0.38752, 0.621447, -0.008974],
                         [-0.015841, -0.034123, 1.049964]], np.float32)
CAT16_D50 = np.array([0.994535, 1.000997, 0.833036], np.float32)
XYZ_to_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]], np.float32)
BRADFORD_to_XYZ = np.array([[0.9870, -0.1471, 0.1600], [0.4323, 0.5184, 0.0493], [-0.0085, 0.0400, 0.9685]], np.float32)
D50_UV = (0.20915914598542354, 0.488075320769787)
NORM_MIN = 1.52587890625e-05


def _xyY2XYZ(xy, Y=1.0):
    return np.array([xy[0] / xy[1] * Y, Y, (1 - xy[0] - xy[1]) / xy[1] * Y])


def _bradford(src, dst):
    chad = XYZ_to_BRADFORD.astype(np.float64)
    s, d = chad @ src, chad @ dst
    return np.linalg.inv(chad) @ np.diag(d / s) @ chad


def _lcms_colorants(wp, prim):
    """cmsCreateRGBProfile colorants (RGB -> XYZ D50), lcms2 _cmsBuildRGB2XYZtransferMatrix + Bradford."""
    P = np.array([[prim[0][0], prim[1][0], prim[2][0]], [prim[0][1], prim[1][1], prim[2][1]],
                  [1 - prim[0][0] - prim[0][1], 1 - prim[1][0] - prim[1][1], 1 - prim[2][0] - prim[2][1]]])
    W = _xyY2XYZ(wp)
    coef = np.linalg.solve(P, W)
    M = P * coef[None, :]
    return _bradford(W, np.array([0.9642, 1.0, 0.8249])) @ M


REC2020_IN = _lcms_colorants((0.31271, 0.32902), [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]).astype(np.float32)
REC2020_OUT = np.linalg.inv(REC2020_IN.astype(np.float64)).astype(np.float32)


def _mat3inv_f32(a):
    """darktable mat3inv (float adjugate / determinant)."""
    a = np.asarray(a, np.float32)
    A = lambda y, x: a[y - 1, x - 1]  # noqa: E731
    det = (A(1, 1) * (A(3, 3) * A(2, 2) - A(3, 2) * A(2, 3)) - A(2, 1) * (A(3, 3) * A(1, 2) - A(3, 2) * A(1, 3))
           + A(3, 1) * (A(2, 3) * A(1, 2) - A(2, 2) * A(1, 3)))
    i = F32(1.0) / det
    b = np.zeros((3, 3), np.float32)
    b[0, 0] = i * (A(3, 3) * A(2, 2) - A(3, 2) * A(2, 3))
    b[0, 1] = -i * (A(3, 3) * A(1, 2) - A(3, 2) * A(1, 3))
    b[0, 2] = i * (A(2, 3) * A(1, 2) - A(2, 2) * A(1, 3))
    b[1, 0] = -i * (A(3, 3) * A(2, 1) - A(3, 1) * A(2, 3))
    b[1, 1] = i * (A(3, 3) * A(1, 1) - A(3, 1) * A(1, 3))
    b[1, 2] = -i * (A(2, 3) * A(1, 1) - A(2, 1) * A(1, 3))
    b[2, 0] = i * (A(3, 2) * A(2, 1) - A(3, 1) * A(2, 2))
    b[2, 1] = -i * (A(3, 2) * A(1, 1) - A(3, 1) * A(1, 2))
    b[2, 2] = i * (A(2, 2) * A(1, 1) - A(2, 1) * A(1, 2))
    return b


def camera_to_rec2020(xyz_to_cam):
    """colorin standard matrix (camera RGB, white balanced -> XYZ D50, via its Lab output) followed by the linear
    Rec.2020 working profile's matrix_out: dt_colorspaces_create_xyzimatrix_profile + lcms2 (darktable Duo port)."""
    imat = _mat3inv_f32(xyz_to_cam)
    prim = []
    for k in range(3):
        n = imat[0, k] + imat[1, k] + imat[2, k]
        prim.append((float(imat[0, k] / n), float(imat[1, k] / n)))
    d65 = np.array([0.95045471, 1.0, 1.08905029])
    cam_xyz = _lcms_colorants((d65[0] / d65.sum(), d65[1] / d65.sum()), prim).astype(np.float32)
    return (REC2020_OUT.astype(np.float64) @ cam_xyz.astype(np.float64)).astype(np.float32)


def d65_coeffs(xyz_to_cam):
    """temperature.c _calculate_bogus_daylight_wb -> dt_colorspaces_conversion_matrices_rgb (sRGB D65 white)."""
    srgb = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
    rgb_to_cam = xyz_to_cam.astype(np.float64) @ srgb
    mul = 1.0 / rgb_to_cam.sum(1)
    return mul / mul[1]


def _pseudoinverse_f32(inp):
    """illuminants.h matrice_pseudoinverse (float)."""
    inp = np.asarray(inp, np.float32)
    size = inp.shape[0]
    work = np.zeros((3, 6), np.float32)
    for i in range(3):
        for j in range(6):
            work[i, j] = 1.0 if j == i + 3 else 0.0
        for j in range(3):
            for k in range(size):
                work[i, j] += inp[k, i] * inp[k, j]
    for i in range(3):
        num = work[i, i]
        work[i, :] /= num
        for k in range(3):
            if k == i:
                continue
            num = work[k, i]
            work[k, :] -= work[i, :] * num
    out = np.zeros((size, 3), np.float32)
    for i in range(size):
        for j in range(3):
            acc = F32(0)
            for k in range(3):
                acc += work[j, k + 3] * inp[i, k]
            out[i, j] = acc
    return out


def wb_to_xy(xyz_to_cam, wb):
    """find_temperature_from_raw_coeffs + WB_coeffs_to_illuminant_xy (camera WB -> illuminant xy, D50 pipe)."""
    cam_to_xyz = _pseudoinverse_f32(xyz_to_cam)
    WB = np.asarray(wb, np.float32)
    XYZ = np.array([cam_to_xyz[0, k] / WB[0] + cam_to_xyz[1, k] / WB[1] + cam_to_xyz[2, k] / WB[2] for k in range(3)],
                   np.float32)
    D65 = np.array([0.941238, 1.040633, 1.088932], np.float32)
    lms = XYZ_to_BRADFORD @ XYZ
    lms = np.array([0.996078, 1.020646, 0.818155], np.float32) * (lms / D65)
    XYZ = (BRADFORD_to_XYZ @ lms).astype(np.float32)
    XYZ = XYZ / XYZ[1]
    s = XYZ.sum()
    return float(F32(XYZ[0] / s)), float(F32(XYZ[1] / s))


def _xy_to_CCT(x, y):
    x, y = F32(x), F32(y)
    n = (x - F32(0.3366)) / (y - F32(0.1735))
    return float(F32(-949.86315) + F32(6253.80338) * np.exp(-n / F32(0.92159), dtype=F32)
                 + F32(28.70599) * np.exp(-n / F32(0.20039), dtype=F32) + F32(0.00004) * np.exp(-n / F32(0.07125), dtype=F32))


def _CCT_to_xy_daylight(t):
    t = F32(t)
    if F32(4000) <= t <= F32(7000):
        x = ((F32(-4.6070e9) / t + F32(2.9678e6)) / t + F32(0.09911e3)) / t + F32(0.244063)
    elif F32(7000) < t <= F32(25000):
        x = ((F32(-2.0064e9) / t + F32(1.9018e6)) / t + F32(0.24748e3)) / t + F32(0.237040)
    else:
        x = F32(0)
    y = (F32(-3) * x + F32(2.87)) * x - F32(0.275)
    return float(x), float(y)


def _CCT_to_xy_blackbody(t):
    t = F32(t)
    x = F32(0)
    y = F32(0)
    if F32(1667) <= t <= F32(4000):
        x = ((F32(-0.2661239e9) / t - F32(0.2343589e6)) / t + F32(0.8776956e3)) / t + F32(0.179910)
    elif F32(4000) < t <= F32(25000):
        x = ((F32(-3.0258469e9) / t + F32(2.1070379e6)) / t + F32(0.2226347e3)) / t + F32(0.240390)
    if F32(1667) <= t <= F32(2222):
        y = ((F32(-1.1063814) * x - F32(1.34811020)) * x + F32(2.18555832)) * x - F32(0.20219683)
    elif F32(2222) < t <= F32(4000):
        y = ((F32(-0.9549476) * x - F32(1.37418593)) * x + F32(2.09137015)) * x - F32(0.16748867)
    elif F32(4000) < t <= F32(25000):
        y = ((F32(3.0817580) * x - F32(5.87338670)) * x + F32(3.75112997)) * x - F32(0.37001483)
    return float(x), float(y)


def _illuminant_xy(kind, t, x=None, y=None):
    """illuminants.h illuminant_to_xy for D (daylight, falls back to black body), BB and CUSTOM."""
    if kind == "D":
        xx, yy = _CCT_to_xy_daylight(t)
        if xx != 0 and yy != 0:
            return xx, yy
        kind = "BB"
    if kind == "BB":
        xx, yy = _CCT_to_xy_blackbody(t)
        if xx != 0 and yy != 0:
            return xx, yy
    return x, y


def _CCT_reverse_lookup(x, y):
    i = np.arange(1 << 16, dtype=np.float32)
    step = np.power(i / F32((1 << 16) - 1), F32(4.0))
    T = F32(1667.0) + step * F32(25000.0 - 1667.0)
    xs = np.zeros_like(T)
    ys = np.zeros_like(T)
    for k, t in enumerate(T):
        xs[k], ys[k] = (_CCT_to_xy_daylight(t) if t >= 4000 else _CCT_to_xy_blackbody(t))
    r = np.hypot(xs - F32(x), ys - F32(y))
    return float(T[int(np.argmin(r))])


def _xy_to_uv(x, y):
    d = F32(12) * F32(y) - F32(1.882) * F32(x) + F32(2.9088)
    return float((F32(5.5932) * F32(x) + F32(1.9116) * F32(y)) / d), float(F32(7.8972) * F32(y) / d)


def camera_illuminant(xyz_to_cam, wb):
    """channelmixerrgb reload_defaults (scene-referred, late correction): illuminant from the camera WB, snapped to
    the daylight / black-body model when within 0.005 uv (_check_if_close_to_daylight), then commit_params' xy."""
    x, y = wb_to_xy(xyz_to_cam, wb)
    t = _xy_to_CCT(x, y)
    if 1667.0 < t < 3000.0:
        t = _CCT_reverse_lookup(x, y)
    u0, v0 = _xy_to_uv(x, y)
    xd, yd = _illuminant_xy("D", t)
    ud, vd = _xy_to_uv(xd, yd)
    xb, yb = _illuminant_xy("BB", t)
    ub, vb = _xy_to_uv(xb, yb)
    dd = math.hypot(ud - u0, vd - v0)
    db = math.hypot(ub - u0, vb - v0)
    if db < 0.005 or dd < 0.005:
        kind = "BB" if db < dd else "D"
    else:
        kind = "CUSTOM"
    xi, yi = _illuminant_xy(kind, t, x, y)
    return dict(kind=kind, temperature=t, x=xi, y=yi, x_cam=x, y_cam=y)


def cat16_ratio(x, y):
    """D50 / illuminant in CAT16 LMS (CAT16_adapt_D50, full adaptation) for an illuminant xy."""
    XYZ = np.array([F32(x) / F32(y), 1.0, (F32(1) - F32(x) - F32(y)) / F32(y)], np.float32)
    lms = (XYZ_to_CAT16 @ XYZ).astype(np.float32)
    return (CAT16_D50 / lms).astype(np.float32)


# ============================================================================ per-photo parameters
def photo_params(r: Raw, ev=0.0, black=0.0, wb_xy=None):
    p = {}
    as_shot = r.wb / r.wb[1]
    D65 = d65_coeffs(r.xyz_to_cam)
    coeffs = as_shot.astype(np.float32)  # temperature: scene-referred default = as shot ("late correction")
    corr = (D65 / as_shot).astype(np.float32)  # colorin & opposed: D65coeffs / as_shot
    p.update(as_shot=as_shot, D65=D65, coeffs=coeffs, corr=corr)
    # rawprepare: (raw - black) / (white - black), float32
    div = (F32(r.white) - r.black.astype(np.float32)).astype(np.float32)
    p["div"] = div
    # highlights opposed: clips = 0.987 * clip(1.0) * coeffs
    clipval = F32(1.0) * F32(0.987)
    p["clips"] = (clipval * coeffs).astype(np.float32)
    # demosaic RCD scaler = processed maximum = max(1, max(coeffs))
    p["scaler"] = float(max(F32(1.0), coeffs.max()))
    # exposure (scene-referred default preset: +0.7 EV, compensate camera exposure bias, black -2^-12)
    bias = r.meta["exposure_bias"]
    bias = 0.0 if bias is None else float(np.clip(bias, -5.0, 5.0))
    expo = F32(0.7 + ev) - F32(bias)
    blk = F32(-0.000244140625 + black)
    scale = F32(1.0) / (np.exp2(-expo, dtype=F32) - blk)
    p.update(exposure=float(expo), exp_black=float(blk), exp_scale=float(scale), exif_bias=bias)
    # colorin
    p["cam_to_rec2020"] = camera_to_rec2020(r.xyz_to_cam)
    # channelmixerrgb
    ill = camera_illuminant(r.xyz_to_cam, r.wb)
    p["illuminant"] = ill
    p["cat_ratio"] = cat16_ratio(ill["x"], ill["y"])
    if wb_xy is not None:
        p["cat2_ratio"] = cat16_ratio(*wb_xy)
    p["wb_xy"] = wb_xy
    return p


# ============================================================================ highlights: opposed (CPU statistics)
def _cfa_map(cfa, H, W):
    return np.tile(cfa, ((H + 1) // 2, (W + 1) // 2))[:H, :W]


def _int_threshold(blk, div, coeff, thr, strict):
    """Smallest integer raw value v with float32(((v - blk) / div) * coeff) >= thr (or > thr when strict),
    emulating darktable's float32 rawprepare + temperature + compare."""
    v0 = int(math.floor(float(thr) / float(coeff) * float(div) + float(blk))) - 3
    for v in range(v0, v0 + 8):
        val = (F32(v) - F32(blk)) / F32(div) * F32(coeff)
        if (val > thr) if strict else (val >= thr):
            return v
    raise RuntimeError("threshold search failed")


def wb_lut(r: Raw, p):
    """Per CFA position LUT uint16 raw -> float32 rawprepare + temperature value (darktable's float32 maths)."""
    if getattr(r, "_lut", None) is None:
        v = np.arange(65536, dtype=np.float32)
        lut = np.empty((4, 65536), np.float32)
        for yy in range(2):
            for xx in range(2):
                c = r.cfa[yy, xx]
                lut[2 * yy + xx] = ((v - F32(r.black[yy, xx])) / p["div"][yy, xx]) * p["coeffs"][c]
        r._lut = lut.ravel()
    return r._lut


def _wb_at(r, p, ys, xs):
    lut = wb_lut(r, p)
    return lut[((ys & 1) * 2 + (xs & 1)) * 65536 + r.mosaic[ys, xs]]


def refavg_at(r, p, ys, xs):
    """segbased.c _calc_refavg (linear) at photosites (ys, xs) of the cropped mosaic: per colour the mean of
    max(0, value) over rows/cols [max(0, r-1), min(H-1, r+2)) (the last row / column never contributes),
    mean -> cbrt(correction * mean), refavg = cube of the mean of the two opposing colours."""
    H, W = r.mosaic.shape
    n = len(ys)
    lut = wb_lut(r, p)
    corr = p["corr"]
    out = np.empty(n, np.float32)
    interior = (ys >= 1) & (xs >= 1) & (ys < H - 2) & (xs < W - 2)
    full, (x0, y0) = r.full, r.crop[:2]
    Ws = full.shape[1]
    flat = full.reshape(-1)
    for cls in range(4):
        py, px = cls >> 1, cls & 1
        sel = np.nonzero(interior & ((ys & 1) == py) & ((xs & 1) == px))[0]
        if not len(sel):
            continue
        base = (ys[sel] + y0) * Ws + (xs[sel] + x0)
        sums = np.zeros((3, len(sel)), np.float32)
        cnt = np.zeros(3, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ph = ((py + dy) & 1) * 2 + ((px + dx) & 1)
                c = r.cfa.ravel()[ph]
                sums[c] += np.maximum(lut[ph * 65536:(ph + 1) * 65536][flat[base + dy * Ws + dx]], 0)
                cnt[c] += 1
        mean = np.cbrt((corr[:, None] * sums) / cnt[:, None]).astype(np.float32)
        c0 = r.cfa[py, px]
        a, b = [k for k in range(3) if k != c0]
        o = F32(0.5) * (mean[a] + mean[b])
        out[sel] = o * o * o
    edge = np.nonzero(~interior)[0]
    if len(edge):
        out[edge] = _refavg_slow(r, p, ys[edge], xs[edge])
    return out


def _refavg_slow(r, p, ys, xs):
    H, W = r.mosaic.shape
    n = len(ys)
    lut = wb_lut(r, p)
    ar = np.arange(n)
    sums = np.zeros(3 * n, np.float64)
    cnts = np.zeros(3 * n, np.float64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (xx >= 0) & (yy < H - 1) & (xx < W - 1)
            yyc, xxc = np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)
            ph = (yyc & 1) * 2 + (xxc & 1)
            v = np.maximum(lut[ph * 65536 + r.mosaic[yyc, xxc]], 0)
            idx = r.cfa.ravel()[ph] * n + ar
            sums += np.bincount(idx, weights=np.where(ok, v, 0), minlength=3 * n)
            cnts += np.bincount(idx, weights=ok, minlength=3 * n)
    sums = sums.astype(np.float32).reshape(3, n)
    cnts = cnts.astype(np.float32).reshape(3, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(cnts > 0, np.cbrt((p["corr"][:, None] * sums) / np.maximum(cnts, 1)), 0).astype(np.float32)
    col = r.cfa[ys & 1, xs & 1]
    opp = np.stack([0.5 * (mean[1] + mean[2]), 0.5 * (mean[0] + mean[2]), 0.5 * (mean[0] + mean[1])])
    o = opp[col, ar]
    return (o * o * o).astype(np.float32)


def _dilate(mask):
    """opposed.c _mask_dilated: 7x7 minus the four corners = (7 rows x 5 cols) | (5 rows x 7 cols)."""
    C, h, w = mask.shape
    pad = np.zeros((C, h + 6, w + 6), bool)
    pad[:, 3:3 + h, 3:3 + w] = mask

    def vor(a, r):  # OR over rows -r..r
        out = a[:, 3 - r:3 - r + h].copy()
        for d in range(-r + 1, r + 1):
            out |= a[:, 3 + d:3 + d + h]
        return out

    def hor(a, r):
        out = a[:, :, 3 - r:3 - r + w].copy()
        for d in range(-r + 1, r + 1):
            out |= a[:, :, 3 + d:3 + d + w]
        return out

    v3 = pad.copy()
    v2 = pad.copy()
    v3[:, 3:3 + h] = vor(pad, 3)
    v2[:, 3:3 + h] = vor(pad, 2)
    return hor(v3, 2)[:, 3:3 + h] | hor(v2, 3)[:, 3:3 + h]


def opposed_chroma(r: Raw, p, timing=None):
    """highlights/opposed.c _process_opposed statistics: the chrominance correction per colour = mean of
    (inval - refavg) over unclipped photosites (0.2 clip < inval < clip) inside the dilated 3x3-block clip mask
    of their colour, used if more than 100 photosites. Exact port (integer thresholds on raw values, darktable's
    flat mask indexing quirks), done only around clipped cells."""
    t0 = time.perf_counter()
    m = r.mosaic
    H, W = m.shape
    cfa = r.cfa
    coeffs, clips, div = p["coeffs"], p["clips"], p["div"]
    T = np.zeros((2, 2), np.int64)
    L = np.zeros((2, 2), np.int64)
    for yy in range(2):
        for xx in range(2):
            c = cfa[yy, xx]
            T[yy, xx] = _int_threshold(r.black[yy, xx], div[yy, xx], coeffs[c], clips[c], False)
            L[yy, xx] = _int_threshold(r.black[yy, xx], div[yy, xx], coeffs[c], F32(0.2) * clips[c], True)
    p["clip_raw"] = T
    mw, mh = W // 3, H // 3
    # 1. clip mask per colour on 3x3 blocks (mrow < mheight-1, mcol < mwidth-1): block max, then exact test
    x = np.maximum(np.maximum(m[:3 * (mh - 1), 0:3 * (mw - 1):3], m[:3 * (mh - 1), 1:3 * (mw - 1):3]),
                   m[:3 * (mh - 1), 2:3 * (mw - 1):3])
    cmax = np.maximum(np.maximum(x[0::3], x[1::3]), x[2::3])
    cr, cc = np.nonzero(cmax >= T.min())
    mask = np.zeros((3, mh, mw), bool)
    o3 = np.arange(3)
    if len(cr):
        Y = (3 * cr)[:, None, None] + o3[None, :, None]
        X = (3 * cc)[:, None, None] + o3[None, None, :]
        v = m[Y, X]
        clip = v >= T[Y & 1, X & 1]
        col = cfa[Y & 1, X & 1]
        for c in range(3):
            mask[c, cr, cc] = (clip & (col == c)).any((1, 2))
    anyclipped = bool(mask.any())
    chroma = np.zeros(3, np.float64)
    cnts = np.zeros(3, np.int64)
    p["n_clipped_cells"] = int(mask.any(0).sum())
    if anyclipped:
        # 2. dilation inside the bounding box (+3) of set cells; outside the "safe" area the mask is copied
        cy, cx = np.nonzero(mask.any(0))
        y0, y1 = max(cy.min() - 3, 0), min(cy.max() + 4, mh)
        x0, x1 = max(cx.min() - 3, 0), min(cx.max() + 4, mw)
        sub = mask[:, y0:y1, x0:x1]
        d = _dilate(sub)
        yy_ = np.arange(y0, y1)[:, None]
        xx_ = np.arange(x0, x1)[None, :]
        safe = (xx_ >= 3) & (yy_ >= 3) & (xx_ < mw - 4) & (yy_ < mh - 4)
        dil = mask.copy()
        dil[:, y0:y1, x0:x1] = np.where(safe[None], d, sub)
        # 3. candidates in dilated cells: cell (dr, dc) holds photosites rows 3dr..3dr+2, cols 3dc..3dc+2; the
        # colours / thresholds of its 9 photosites depend only on (dr & 1, dc & 1)
        dbits = (dil[0].astype(np.uint8) | (dil[1].astype(np.uint8) << 1) | (dil[2].astype(np.uint8) << 2))
        dr, dc = np.nonzero(dbits)
        full, (cx0, cy0) = r.full, r.crop[:2]
        Ws = full.shape[1]
        flat = full.reshape(-1)
        offs = (o3[:, None] * Ws + o3[None, :]).ravel()
        CY, CX = [], []
        for cls in range(4):
            sel = ((dr & 1) == cls >> 1) & ((dc & 1) == cls & 1)
            rr, cc_ = dr[sel], dc[sel]
            if not len(rr):
                continue
            py = ((cls >> 1) * 3 + o3) & 1  # parity of rows 3dr + oy
            px = ((cls & 1) * 3 + o3) & 1
            PY, PX = np.repeat(py, 3), np.tile(px, 3)
            colk = cfa[PY, PX]
            Tk, Lk = T[PY, PX], L[PY, PX]
            vals = flat[((3 * rr + cy0) * Ws + 3 * cc_ + cx0)[:, None] + offs[None, :]]
            bits = dbits[rr, cc_][:, None]
            ok = (vals < Tk[None]) & (vals >= Lk[None]) & (((bits >> colk[None]) & 1) == 1)
            i, j = np.nonzero(ok)
            CY.append(3 * rr[i] + j // 3)
            CX.append(3 * cc_[i] + j % 3)
        # the thin strips past the last full mask column / row: darktable's flat index
        # (row/3)*mwidth + col/3 + colour plane offset wraps onto other cells / the zero padding
        msize = ((mw + 7) // 8 * 8) * ((mh + 7) // 8 * 8)
        dflat = np.zeros(4 * msize, bool)
        for c in range(3):
            dflat[c * msize:c * msize + mh * mw] = dil[c].ravel()
        ex = []
        if 3 * mw < W:
            ex.append(np.meshgrid(np.arange(H), np.arange(3 * mw, W), indexing="ij"))
        if 3 * mh < H:
            ex.append(np.meshgrid(np.arange(3 * mh, H), np.arange(0, 3 * mw), indexing="ij"))
        for a, b in ex:
            Y, X = a.ravel(), b.ravel()
            v = m[Y, X]
            col = cfa[Y & 1, X & 1]
            idx = (Y // 3) * mw + X // 3 + col * msize
            keep = (v < T[Y & 1, X & 1]) & (v >= L[Y & 1, X & 1]) & (idx < 4 * msize)
            keep &= dflat[np.minimum(idx, 4 * msize - 1)]
            CY.append(Y[keep])
            CX.append(X[keep])
        Y, X = np.concatenate(CY), np.concatenate(CX)
        if len(Y):
            col = cfa[Y & 1, X & 1]
            inval = _wb_at(r, p, Y, X)
            ref = refavg_at(r, p, Y, X)
            dif = (inval - ref).astype(np.float64)
            for c in range(3):
                s = col == c
                cnts[c] = int(s.sum())
                chroma[c] = float(dif[s].sum()) / cnts[c] if cnts[c] > 100 else 0.0
    p["chroma"] = chroma.astype(np.float32)
    p["chroma_counts"] = cnts
    p["anyclipped"] = anyclipped
    if timing is not None:
        timing["cpu_opposed_stats"] = time.perf_counter() - t0
    return p


# ============================================================================ exact NumPy ports (CPU frame + tests)
def hl_exact(r: Raw, p, y0, y1, x0, x1):
    """highlights opposed output (float32, white balanced) for the region [y0, y1) x [x0, x1) of the mosaic."""
    lut = wb_lut(r, p)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ph = (ys & 1) * 2 + (xs & 1)
    v = lut[ph * 65536 + r.mosaic[y0:y1, x0:x1]]
    clipped = r.mosaic[y0:y1, x0:x1] >= p["clip_raw"][ys & 1, xs & 1]
    iy, ix = np.nonzero(clipped)
    if len(iy):
        ref = refavg_at(r, p, iy + y0, ix + x0)
        c = r.cfa[(iy + y0) & 1, (ix + x0) & 1]
        v[iy, ix] = np.maximum(v[iy, ix], ref + p["chroma"][c])
    return v.astype(np.float32)


def rcd_exact(cfa_in, cfa, scaler):
    """demosaicing/rcd.c rcd_demosaic for ONE tile = the whole array (origin at even row/col), float32.
    Returns rgb [3, h, w], valid in rows/cols [4, h-4) (darktable outputs rows/cols >= 9 from a tile edge that
    is an image edge, >= 10 elsewhere). Reproduces darktable's tile-edge behaviour: VH_Dir is 0 outside the
    computed area and the P/Q high-pass is stored at odd columns only (read back at the nearest odd column)."""
    f = F32
    h, w = cfa_in.shape
    eps, epssq = f(1e-5), f(1e-10)
    rev = f(1.0) / f(scaler)
    x = np.maximum(cfa_in.astype(np.float32), 0) * rev
    FC = np.tile(cfa, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
    rgb = np.zeros((3, h, w), np.float32)
    rgb[:] = x[None]  # each row inits its own two colours with cfa; other entries are never read where it matters

    def S(a, dy, dx):  # a[r+dy, c+dx] on the region rows/cols [4-?, ...] -> full-size array, zero outside
        out = np.zeros_like(a)
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[ys, xs] = a[yd, xd]
        return out

    # step 1: VH_Dir on rows/cols [4, h-4)
    hpv = (S(x, -3, 0) - S(x, -1, 0) - S(x, 1, 0) + S(x, 3, 0)) - f(3) * (S(x, -2, 0) + S(x, 2, 0)) + f(6) * x
    hph = (S(x, 0, -3) - S(x, 0, -1) - S(x, 0, 1) + S(x, 0, 3)) - f(3) * (S(x, 0, -2) + S(x, 0, 2)) + f(6) * x
    hpv, hph = hpv * hpv, hph * hph
    V = np.maximum(epssq, S(hpv, -1, 0) + hpv + S(hpv, 1, 0))
    Hs = np.maximum(epssq, S(hph, 0, -1) + hph + S(hph, 0, 1))
    VH = np.zeros((h, w), np.float32)
    VH[4:h - 4, 4:w - 4] = (V / (V + Hs))[4:h - 4, 4:w - 4]
    # step 2: low pass at non-green sites
    lpf = x + f(0.5) * (S(x, -1, 0) + S(x, 1, 0) + S(x, 0, -1) + S(x, 0, 1)) + f(0.25) * (
        S(x, -1, -1) + S(x, -1, 1) + S(x, 1, -1) + S(x, 1, 1))
    # step 3: green at R/B
    NG = FC != 1
    Ng = eps + np.abs(S(x, -1, 0) - S(x, 1, 0)) + np.abs(x - S(x, -2, 0)) + np.abs(S(x, -1, 0) - S(x, -3, 0)) + np.abs(S(x, -2, 0) - S(x, -4, 0))
    Sg = eps + np.abs(S(x, 1, 0) - S(x, -1, 0)) + np.abs(x - S(x, 2, 0)) + np.abs(S(x, 1, 0) - S(x, 3, 0)) + np.abs(S(x, 2, 0) - S(x, 4, 0))
    Wg = eps + np.abs(S(x, 0, -1) - S(x, 0, 1)) + np.abs(x - S(x, 0, -2)) + np.abs(S(x, 0, -1) - S(x, 0, -3)) + np.abs(S(x, 0, -2) - S(x, 0, -4))
    Eg = eps + np.abs(S(x, 0, 1) - S(x, 0, -1)) + np.abs(x - S(x, 0, 2)) + np.abs(S(x, 0, 1) - S(x, 0, 3)) + np.abs(S(x, 0, 2) - S(x, 0, 4))
    l2 = lpf + lpf
    with np.errstate(divide="ignore", invalid="ignore"):
        Ne = S(x, -1, 0) * l2 / (eps + lpf + S(lpf, -2, 0))
        Se = S(x, 1, 0) * l2 / (eps + lpf + S(lpf, 2, 0))
        We = S(x, 0, -1) * l2 / (eps + lpf + S(lpf, 0, -2))
        Ee = S(x, 0, 1) * l2 / (eps + lpf + S(lpf, 0, 2))
        Ve = (Sg * Ne + Ng * Se) / (Ng + Sg)
        He = (Wg * Ee + Eg * We) / (Eg + Wg)
    vhn = f(0.25) * (S(VH, -1, -1) + S(VH, -1, 1) + S(VH, 1, -1) + S(VH, 1, 1))
    disc = np.where(np.abs(f(0.5) - VH) < np.abs(f(0.5) - vhn), vhn, VH)
    g3 = np.clip(disc, 0, 1) * (He - Ve) + Ve
    reg = np.zeros((h, w), bool)
    reg[4:h - 4, 4:w - 4] = True
    rgb[1] = np.where(NG & reg, g3, x)
    # step 4.0: P/Q high pass, stored at odd columns only (rows [3, h-3))
    P = (S(x, -3, -3) - S(x, -1, -1) - S(x, 1, 1) + S(x, 3, 3)) - f(3) * (S(x, -2, -2) + S(x, 2, 2)) + f(6) * x
    Q = (S(x, -3, 3) - S(x, -1, 1) - S(x, 1, -1) + S(x, 3, -3)) - f(3) * (S(x, -2, 2) + S(x, 2, -2)) + f(6) * x
    P, Q = P * P, Q * Q
    # step 4.1: stats read at the nearest odd column (even c: c-1/c+1, odd c: c/c+2)
    odd = (np.arange(w) & 1)[None, :] == 1
    Pst = np.where(odd, S(P, -1, 0) + P + S(P, 1, 2), S(P, -1, -1) + S(P, 0, 1) + S(P, 1, 1))
    Qst = np.where(odd, S(Q, -1, 2) + Q + S(Q, 1, 0), S(Q, -1, 1) + S(Q, 0, 1) + S(Q, 1, -1))
    Pst, Qst = np.maximum(epssq, Pst), np.maximum(epssq, Qst)
    PQ = Pst / (Pst + Qst)
    # step 4.2: R at B and B at R
    pqn = f(0.25) * (S(PQ, -1, -1) + S(PQ, -1, 1) + S(PQ, 1, -1) + S(PQ, 1, 1))
    pqd = np.where(np.abs(f(0.5) - PQ) < np.abs(f(0.5) - pqn), pqn, PQ)
    g = rgb[1]
    for k, c in ((0, 2), (2, 0)):  # site colour k, target colour c (values of c at the diagonals are cfa)
        xc = x
        NW = eps + np.abs(S(xc, -1, -1) - S(xc, 1, 1)) + np.abs(S(xc, -1, -1) - S(xc, -3, -3)) + np.abs(g - S(g, -2, -2))
        NE = eps + np.abs(S(xc, -1, 1) - S(xc, 1, -1)) + np.abs(S(xc, -1, 1) - S(xc, -3, 3)) + np.abs(g - S(g, -2, 2))
        SW = eps + np.abs(S(xc, -1, 1) - S(xc, 1, -1)) + np.abs(S(xc, 1, -1) - S(xc, 3, -3)) + np.abs(g - S(g, 2, -2))
        SE = eps + np.abs(S(xc, -1, -1) - S(xc, 1, 1)) + np.abs(S(xc, 1, 1) - S(xc, 3, 3)) + np.abs(g - S(g, 2, 2))
        NWe = S(xc, -1, -1) - S(g, -1, -1)
        NEe = S(xc, -1, 1) - S(g, -1, 1)
        SWe = S(xc, 1, -1) - S(g, 1, -1)
        SEe = S(xc, 1, 1) - S(g, 1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            Pe = (NW * SEe + SE * NWe) / (NW + SE)
            Qe = (NE * SWe + SW * NEe) / (NE + SW)
        val = g + np.clip(pqd, 0, 1) * (Qe - Pe) + Pe
        site = (FC == k) & reg
        rgb[c] = np.where(site, val, rgb[c])
    # step 5: R and B at green sites
    vhn = f(0.25) * (S(VH, -1, -1) + S(VH, -1, 1) + S(VH, 1, -1) + S(VH, 1, 1))
    disc = np.clip(np.where(np.abs(f(0.5) - VH) < np.abs(f(0.5) - vhn), vhn, VH), 0, 1)
    g = rgb[1]
    N1 = eps + np.abs(g - S(g, -2, 0))
    S1 = eps + np.abs(g - S(g, 2, 0))
    W1 = eps + np.abs(g - S(g, 0, -2))
    E1 = eps + np.abs(g - S(g, 0, 2))
    site = (FC == 1) & reg
    for c in (0, 2):
        a = rgb[c].copy()
        SN = np.abs(S(a, -1, 0) - S(a, 1, 0))
        EW = np.abs(S(a, 0, -1) - S(a, 0, 1))
        Ngr = N1 + SN + np.abs(S(a, -1, 0) - S(a, -3, 0))
        Sgr = S1 + SN + np.abs(S(a, 1, 0) - S(a, 3, 0))
        Wgr = W1 + EW + np.abs(S(a, 0, -1) - S(a, 0, -3))
        Egr = E1 + EW + np.abs(S(a, 0, 1) - S(a, 0, 3))
        Ne_ = S(a, -1, 0) - S(g, -1, 0)
        Se_ = S(a, 1, 0) - S(g, 1, 0)
        We_ = S(a, 0, -1) - S(g, 0, -1)
        Ee_ = S(a, 0, 1) - S(g, 0, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            Ve_ = (Ngr * Se_ + Sgr * Ne_) / (Ngr + Sgr)
            He_ = (Egr * We_ + Wgr * Ee_) / (Egr + Wgr)
        rgb[c] = np.where(site, g + disc * (He_ - Ve_) + Ve_, rgb[c])
    return (f(scaler) * np.maximum(rgb, 0)).astype(np.float32)


def ppg_exact(v, cfa, oy, ox, H, W):
    """demosaicing/ppg.c demosaic_ppg(thrs 0, margin RCD_BORDER = 10) as called first by rcd_demosaic, for an
    array v = mosaic rows [oy, oy+h) x cols [ox, ox+w) of an H x W image. Returns rgb [3, h, w]; correct where
    the pixel is within 9 px of an image edge and its PPG neighbourhood lies inside v."""
    f = F32
    h, w = v.shape
    yy = np.arange(oy, oy + h)[:, None]
    xx = np.arange(ox, ox + w)[None, :]
    FC = cfa[yy & 1, xx & 1]
    v = v.astype(np.float32)

    def S(a, dy, dx):
        out = np.zeros_like(a)
        ys = slice(max(0, -dy), a.shape[-2] - max(0, dy))
        xs = slice(max(0, -dx), a.shape[-1] - max(0, dx))
        yd = slice(max(0, dy), a.shape[-2] - max(0, -dy))
        xd = slice(max(0, dx), a.shape[-1] - max(0, -dx))
        out[..., ys, xs] = a[..., yd, xd]
        return out

    # border interpolate (outermost 3 px): 3x3 mean per colour of in-image neighbours
    sums = np.zeros((3, h, w), np.float32)
    cnts = np.zeros((3, h, w), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            inimg = (yy + dy >= 0) & (yy + dy < H) & (xx + dx >= 0) & (xx + dx < W)
            fc = cfa[(yy + dy) & 1, (xx + dx) & 1]
            sv = S(v, dy, dx)
            for c in range(3):
                m_ = inimg & (fc == c)
                sums[c] += np.where(m_, sv, 0)
                cnts[c] += m_
    bi = np.zeros((3, h, w), np.float32)
    for c in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            bi[c] = np.where((FC != c) & (cnts[c] > 0), np.maximum(0, sums[c] / np.maximum(cnts[c], 1)), np.maximum(0, v))
    border3 = (yy < 3) | (yy >= H - 3) | (xx < 3) | (xx >= W - 3)
    # pass 1: green at R/B, copy colour
    pym, pym2, pym3 = S(v, -1, 0), S(v, -2, 0), S(v, -3, 0)
    pyM, pyM2, pyM3 = S(v, 1, 0), S(v, 2, 0), S(v, 3, 0)
    pxm, pxm2, pxm3 = S(v, 0, -1), S(v, 0, -2), S(v, 0, -3)
    pxM, pxM2, pxM3 = S(v, 0, 1), S(v, 0, 2), S(v, 0, 3)
    pc = v
    guessx = (pxm + pc + pxM) * f(2) - pxM2 - pxm2
    diffx = (np.abs(pxm2 - pc) + np.abs(pxM2 - pc) + np.abs(pxm - pxM)) * f(3) + (np.abs(pxM3 - pxM) + np.abs(pxm3 - pxm)) * f(2)
    guessy = (pym + pc + pyM) * f(2) - pyM2 - pym2
    diffy = (np.abs(pym2 - pc) + np.abs(pyM2 - pc) + np.abs(pym - pyM)) * f(3) + (np.abs(pyM3 - pyM) + np.abs(pym3 - pym)) * f(2)
    gy = np.maximum(np.minimum(guessy * f(0.25), np.maximum(pym, pyM)), np.minimum(pym, pyM))
    gx = np.maximum(np.minimum(guessx * f(0.25), np.maximum(pxm, pxM)), np.minimum(pxm, pxM))
    g1 = np.where(FC == 1, pc, np.where(diffx > diffy, gy, gx))
    p1 = np.zeros((3, h, w), np.float32)
    p1[1] = np.maximum(0, g1)
    for c in (0, 2):
        p1[c] = np.where(FC == c, np.maximum(0, pc), 0)
    o = np.where(border3[None], bi, p1)
    # pass 2: R/B (for pixels not on the outermost row/col)
    nt, nb, nl, nr = S(o, -1, 0), S(o, 1, 0), S(o, 0, -1), S(o, 0, 1)
    ntl, ntr, nbl, nbr = S(o, -1, -1), S(o, -1, 1), S(o, 1, -1), S(o, 1, 1)
    col = o.copy()
    g = o[1]
    red_right = cfa[yy & 1, (xx + 1) & 1] == 0
    ggreen = FC == 1
    c2_g = np.where(red_right, (nt[2] + nb[2] + f(2) * g - nt[1] - nb[1]) * f(0.5), (nl[2] + nr[2] + f(2) * g - nl[1] - nr[1]) * f(0.5))
    c0_g = np.where(red_right, (nl[0] + nr[0] + f(2) * g - nl[1] - nr[1]) * f(0.5), (nt[0] + nb[0] + f(2) * g - nt[1] - nb[1]) * f(0.5))

    def diag(cc):
        d1 = np.abs(ntl[cc] - nbr[cc]) + np.abs(ntl[1] - g) + np.abs(nbr[1] - g)
        gu1 = ntl[cc] + nbr[cc] + f(2) * g - ntl[1] - nbr[1]
        d2 = np.abs(ntr[cc] - nbl[cc]) + np.abs(ntr[1] - g) + np.abs(nbl[1] - g)
        gu2 = ntr[cc] + nbl[cc] + f(2) * g - ntr[1] - nbl[1]
        return np.where(d1 > d2, gu2 * f(0.5), np.where(d1 < d2, gu1 * f(0.5), (gu1 + gu2) * f(0.25)))

    col[0] = np.where(ggreen, c0_g, np.where(FC == 2, diag(0), o[0]))
    col[2] = np.where(ggreen, c2_g, np.where(FC == 0, diag(2), o[2]))
    inner = (yy > 0) & (xx > 0) & (yy < H - 1) & (xx < W - 1)
    return np.maximum(0, np.where(inner[None], col, o)).astype(np.float32)


# ============================================================================ the ANE program (DSL, both backends)
K = 16.0                 # RCD works on cfa * K / scaler: keeps eps (1e-5 * K) and squares in fp16 normal range
EPS_K = 1e-5 * K
TINY = 6.2e-5            # smallest fp16 normal; the ANE flushes subnormal results to 0 (measured)
HPC = 140.0              # |high pass| clip before squaring (3 * HPC^2 < 65504)

# z_par layout
# fp16 parameters carry ~2.4e-4 relative rounding, which would show up as per-channel gain biases of ~0.1-0.2 %
# (measured). The colour matrix therefore comes as hi + lo (both fp16), and ane_par() folds the fp16 rounding
# of WB, K/scaler, the CAT ratio and the constant LMS matrices into that exact matrix.
P_WB, P_CLIP, P_CHROMA, P_CORR, P_KS, P_M, P_B, P_CAT1, P_CAT2, P_MLO, P_CAT2LO = 0, 4, 8, 12, 15, 16, 25, 28, 31, 34, 43
NPAR = 46

PH4 = [(0, 0), (0, 1), (1, 0), (1, 1)]


class TT:
    """A DSL value whose channels are labelled (name, phase)."""

    def __init__(self, v, keys):
        self.v, self.keys = v, list(keys)
        assert v.shape[0] == len(self.keys), (v.shape, self.keys)


def stencil(B, src, outs, bias=None):
    """Linear stencils on polyphase tensors -> one conv ("same" zero padding). outs: list of (key, phase, terms)
    with terms [(name, dy, dx, w)]: w * plane `name` at full-resolution offset (dy, dx) from a site of `phase`."""
    if isinstance(src, (list, tuple)):
        src = TT(B.concat([s.v for s in src]) if len(src) > 1 else src[0].v, sum([s.keys for s in src], []))
    terms = []
    R = 0
    for n, (key, p, ts) in enumerate(outs):
        for name, dy, dx, w in ts:
            q = ((p[0] + dy) % 2, (p[1] + dx) % 2)
            sy, sx = (p[0] + dy) // 2, (p[1] + dx) // 2
            ci = src.keys.index((name, q))
            terms.append((n, ci, sy, sx, w))
            R = max(R, abs(sy), abs(sx))
    Wt = np.zeros((len(outs), len(src.keys), 2 * R + 1, 2 * R + 1), np.float32)
    for n, ci, sy, sx, w in terms:
        Wt[n, ci, sy + R, sx + R] += w
    b = None if bias is None else np.broadcast_to(np.asarray(bias, np.float32), (len(outs),)).copy()
    v = B.conv(src.v, Wt, b, pad=(R, R, R, R))
    return TT(v, [(k, p) for k, p, _ in outs])


def _hp(name, ax):
    """darktable RCD high-pass taps along a direction ax = (ay, ax): (x-3 - x-1 - x+1 + x+3) - 3 (x-2 + x+2) + 6 x."""
    ay, axx = ax
    return [(name, -3 * ay, -3 * axx, 1.0), (name, -1 * ay, -1 * axx, -1.0), (name, ay, axx, -1.0),
            (name, 3 * ay, 3 * axx, 1.0), (name, -2 * ay, -2 * axx, -3.0), (name, 2 * ay, 2 * axx, -3.0),
            (name, 0, 0, 6.0)]


def frontend_fn(B, x, par, cfa, hp, th, tw, cat2=False, debug=False):
    """x: [4, th+2hp, tw+2hp] raw - black per CFA position (polyphase, channel 2*py+px), negated where the
    photosite is clipped (raw >= highlights threshold).
    Returns [("o00_y", rgb [3, 2th, 2tw])] (+ debug outputs, polyphase, cropped to the tile)."""
    pv = B.split(par)
    vec = lambda idx: B.concat([pv[i] for i in idx])  # noqa: E731
    col = {p: int(cfa[p]) for p in PH4}
    NG = [p for p in PH4 if col[p] != 1]
    GP = [p for p in PH4 if col[p] == 1]
    X = TT(x, [("raw", p) for p in PH4])
    outs = []

    # ---- rawprepare + temperature + highlights (inpaint opposed)
    # clipped photosites arrive negated (CPU integer test raw >= darktable's float threshold, exact): decode
    xr = B.where_gt(-1024.0, X.v, X.v * -1.0, X.v)
    xwb = xr * vec([P_WB + i for i in range(4)])
    pos = TT(B.relu(xwb), [("w", p) for p in PH4])
    mo = []
    corr_idx = []
    for p in PH4:
        for k in range(3):
            if k == col[p]:
                continue
            ts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if col[((p[0] + dy) % 2, (p[1] + dx) % 2)] == k]
            mo.append((f"m{k}", p, [("w", dy, dx, 1.0 / len(ts)) for dy, dx in ts]))
            corr_idx.append(P_CORR + k)
    means = stencil(B, pos, mo)
    cb = B.pow(B.relu(means.v * vec(corr_idx)), 1.0 / 3.0)
    half = TT(cb, means.keys)
    s = stencil(B, half, [("s", p, [(f"m{k}", 0, 0, 0.5) for k in range(3) if k != col[p]]) for p in PH4])
    ref = s.v * s.v * s.v
    hl = B.maximum(xwb, ref + vec([P_CHROMA + i for i in range(4)]))
    hl = B.where_gt(-1024.0, X.v, hl, xwb)  # inval >= clip -> max(inval, refavg + chroma)
    cfa_k = B.relu(hl) * pv[P_KS]
    C = TT(cfa_k, [("x", p) for p in PH4])

    # ---- RCD step 1: V/H direction from high-pass energy
    hpvh = stencil(B, C, [("hv", p, _hp("x", (1, 0))) for p in PH4] + [("hh", p, _hp("x", (0, 1))) for p in PH4])
    sq = B.clip(hpvh.v, -HPC, HPC)
    sq = TT(sq * sq, hpvh.keys)
    # half sums: the ratio is unchanged and vst + hst stays below 65504 (3 * HPC^2 each)
    vst = B.maximum(stencil(B, sq, [("v", p, [("hv", -1, 0, 0.5), ("hv", 0, 0, 0.5), ("hv", 1, 0, 0.5)]) for p in PH4]).v, TINY)
    hst = B.maximum(stencil(B, sq, [("h", p, [("hh", 0, -1, 0.5), ("hh", 0, 0, 0.5), ("hh", 0, 1, 0.5)]) for p in PH4]).v, TINY)
    VH = TT(vst / (vst + hst), [("vh", p) for p in PH4])

    def disc(D, name, phases):
        c = stencil(B, D, [("c", p, [(name, 0, 0, 1.0)]) for p in phases]).v
        n = stencil(B, D, [("n", p, [(name, dy, dx, 0.25) for dy in (-1, 1) for dx in (-1, 1)]) for p in phases]).v
        ac = B.abs(c - 0.5)
        an = B.abs(n - 0.5)
        return B.clip(B.where_gt(an, ac, n, c), 0.0, 1.0)

    # ---- step 2: low pass at R/B
    LP = stencil(B, C, [("lpf", p, [("x", 0, 0, 1.0)] + [("x", dy, dx, 0.5) for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
                         + [("x", dy, dx, 0.25) for dy in (-1, 1) for dx in (-1, 1)]) for p in NG])
    # ---- step 3: green at R/B
    D2 = stencil(B, C, [("d2v", p, [("x", 0, 0, 1.0), ("x", -2, 0, -1.0)]) for p in PH4]
                 + [("d2h", p, [("x", 0, 0, 1.0), ("x", 0, -2, -1.0)]) for p in PH4])
    D2 = TT(B.abs(D2.v), D2.keys)
    gN = lambda: [("d2v", 1, 0, 1.0), ("d2v", 0, 0, 1.0), ("d2v", -1, 0, 1.0), ("d2v", -2, 0, 1.0)]  # noqa: E731
    gS = lambda: [("d2v", 1, 0, 1.0), ("d2v", 2, 0, 1.0), ("d2v", 3, 0, 1.0), ("d2v", 4, 0, 1.0)]  # noqa: E731
    gW = lambda: [("d2h", 0, 1, 1.0), ("d2h", 0, 0, 1.0), ("d2h", 0, -1, 1.0), ("d2h", 0, -2, 1.0)]  # noqa: E731
    gE = lambda: [("d2h", 0, 1, 1.0), ("d2h", 0, 2, 1.0), ("d2h", 0, 3, 1.0), ("d2h", 0, 4, 1.0)]  # noqa: E731
    dirs = [("N", (-1, 0), gS), ("S", (1, 0), gN), ("W", (0, -1), gE), ("E", (0, 1), gW)]  # weight of X_Est = opposite grad
    # eps is added elementwise and the denominators are sums of the very same weights: the ANE applies a small
    # conv bias with only a few mantissa bits (1.6e-4 -> 1.526e-4 measured), which broke the normalisation in
    # flat regions (blown highlights 5 % too dark)
    wsw = stencil(B, D2, [(d, p, g()) for d, _, g in dirs for p in NG])
    wsw = TT(wsw.v + EPS_K, wsw.keys)
    nb = stencil(B, C, [(d, p, [("x", o[0], o[1], 1.0)]) for d, o, _ in dirs for p in NG])
    den = stencil(B, LP, [(d, p, [("lpf", 0, 0, 1.0), ("lpf", 2 * o[0], 2 * o[1], 1.0)]) for d, o, _ in dirs for p in NG]).v + EPS_K
    l2 = stencil(B, LP, [(d, p, [("lpf", 0, 0, 2.0)]) for d, o, _ in dirs for p in NG])
    est = nb.v * l2.v / den
    prod = TT(wsw.v * est, nb.keys)
    vnum = stencil(B, prod, [("v", p, [("N", 0, 0, 1.0), ("S", 0, 0, 1.0)]) for p in NG]).v
    hnum = stencil(B, prod, [("h", p, [("W", 0, 0, 1.0), ("E", 0, 0, 1.0)]) for p in NG]).v
    vden = stencil(B, wsw, [("v", p, [("N", 0, 0, 1.0), ("S", 0, 0, 1.0)]) for p in NG]).v
    hden = stencil(B, wsw, [("h", p, [("W", 0, 0, 1.0), ("E", 0, 0, 1.0)]) for p in NG]).v
    ve = vnum / vden
    he = hnum / hden
    dvh = disc(VH, "vh", NG)
    green = TT(dvh * (he - ve) + ve, [("g", p) for p in NG])

    # ---- step 4: R at B, B at R
    PX1 = [p for p in PH4 if p[1] == 1]
    pq = stencil(B, C, [("P", p, _hp("x", (1, 1))) for p in PX1] + [("Q", p, _hp("x", (1, -1))) for p in PX1])
    pq2 = B.clip(pq.v, -HPC, HPC)
    pq2 = TT(pq2 * pq2, pq.keys)

    def pst(p):  # half sums as for V/H
        if p[1] == 0:
            return [("P", -1, -1, 0.5), ("P", 0, 1, 0.5), ("P", 1, 1, 0.5)]
        return [("P", -1, 0, 0.5), ("P", 0, 0, 0.5), ("P", 1, 2, 0.5)]

    def qst(p):
        if p[1] == 0:
            return [("Q", -1, 1, 0.5), ("Q", 0, 1, 0.5), ("Q", 1, -1, 0.5)]
        return [("Q", -1, 2, 0.5), ("Q", 0, 0, 0.5), ("Q", 1, 0, 0.5)]

    ps = B.maximum(stencil(B, pq2, [("p", p, pst(p)) for p in NG]).v, TINY)
    qs = B.maximum(stencil(B, pq2, [("q", p, qst(p)) for p in NG]).v, TINY)
    PQ = TT(ps / (ps + qs), [("pq", p) for p in NG])
    dpq = disc(PQ, "pq", NG)
    DD = stencil(B, C, [("d1", p, [("x", 0, 0, 1.0), ("x", -2, -2, -1.0)]) for p in NG]
                 + [("d2", p, [("x", 0, 0, 1.0), ("x", -2, 2, -1.0)]) for p in NG])
    GD = stencil(B, green, [("e1", p, [("g", 0, 0, 1.0), ("g", -2, -2, -1.0)]) for p in NG]
                 + [("e2", p, [("g", 0, 0, 1.0), ("g", -2, 2, -1.0)]) for p in NG])
    DG = TT(B.abs(B.concat([DD.v, GD.v])), DD.keys + GD.keys)
    gNW = [("d1", 1, 1, 1.0), ("d1", -1, -1, 1.0), ("e1", 0, 0, 1.0)]
    gNE = [("d2", 1, -1, 1.0), ("d2", -1, 1, 1.0), ("e2", 0, 0, 1.0)]
    gSW = [("d2", 1, -1, 1.0), ("d2", 3, -3, 1.0), ("e2", 2, -2, 1.0)]
    gSE = [("d1", 1, 1, 1.0), ("d1", 3, 3, 1.0), ("e1", 2, 2, 1.0)]
    ddirs = [("NW", (-1, -1), gSE), ("NE", (-1, 1), gSW), ("SW", (1, -1), gNE), ("SE", (1, 1), gNW)]
    wsw4 = stencil(B, DG, [(d, p, g) for d, _, g in ddirs for p in NG])
    wsw4 = TT(wsw4.v + EPS_K, wsw4.keys)
    sel = stencil(B, C, [("cd", p, [("x", 0, 0, 1.0)]) for p in NG])
    CD = TT(sel.v - green.v, [("cd", p) for p in NG])
    est4 = stencil(B, CD, [(d, p, [("cd", o[0], o[1], 1.0)]) for d, o, _ in ddirs for p in NG])
    prod4 = TT(wsw4.v * est4.v, est4.keys)
    pnum = stencil(B, prod4, [("p", p, [("NW", 0, 0, 1.0), ("SE", 0, 0, 1.0)]) for p in NG]).v
    qnum = stencil(B, prod4, [("q", p, [("NE", 0, 0, 1.0), ("SW", 0, 0, 1.0)]) for p in NG]).v
    pden = stencil(B, wsw4, [("p", p, [("NW", 0, 0, 1.0), ("SE", 0, 0, 1.0)]) for p in NG]).v
    qden = stencil(B, wsw4, [("q", p, [("NE", 0, 0, 1.0), ("SW", 0, 0, 1.0)]) for p in NG]).v
    pe = pnum / pden
    qe = qnum / qden
    opp = TT(green.v + dpq * (qe - pe) + pe, [("o", p) for p in NG])

    # ---- step 5: R and B at green sites
    cn = {0: "R", 2: "B"}
    sel2 = TT(sel.v, [("cfa", p) for p in NG])
    planes = stencil(B, [sel2, opp], [(cn[c], q, [("cfa" if col[q] == c else "o", 0, 0, 1.0)]) for c in (0, 2) for q in NG])
    g2 = TT(B.concat([green.v, green.v]), [(cn[c], q) for c in (0, 2) for q in NG])
    cdp = TT(planes.v - g2.v, [("c" + cn[c], q) for c in (0, 2) for q in NG])
    cvh = stencil(B, planes, [(f"cv{cn[c]}", q, [(cn[c], 0, 0, 1.0), (cn[c], -2, 0, -1.0)]) for c in (0, 2) for q in NG]
                  + [(f"ch{cn[c]}", q, [(cn[c], 0, 0, 1.0), (cn[c], 0, -2, -1.0)]) for c in (0, 2) for q in NG])
    A5 = TT(B.concat([D2.v, B.abs(cvh.v)]), D2.keys + cvh.keys)

    def g5(d, c):
        n = cn[c]
        return {"N": [("d2v", 0, 0, 1.0), (f"cv{n}", 1, 0, 1.0), (f"cv{n}", -1, 0, 1.0)],
                "S": [("d2v", 2, 0, 1.0), (f"cv{n}", 1, 0, 1.0), (f"cv{n}", 3, 0, 1.0)],
                "W": [("d2h", 0, 0, 1.0), (f"ch{n}", 0, 1, 1.0), (f"ch{n}", 0, -1, 1.0)],
                "E": [("d2h", 0, 2, 1.0), (f"ch{n}", 0, 1, 1.0), (f"ch{n}", 0, 3, 1.0)]}[d]

    opp_d = {"N": "S", "S": "N", "W": "E", "E": "W"}
    offs = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
    ks5 = [(d, c, p) for d in "NSWE" for c in (0, 2) for p in GP]
    wsw5 = stencil(B, A5, [(f"{d}{c}", p, g5(opp_d[d], c)) for d, c, p in ks5])
    wsw5 = TT(wsw5.v + EPS_K, wsw5.keys)
    est5 = stencil(B, cdp, [(f"{d}{c}", p, [("c" + cn[c], offs[d][0], offs[d][1], 1.0)]) for d, c, p in ks5])
    prod5 = TT(wsw5.v * est5.v, est5.keys)
    kc = [(c, p) for c in (0, 2) for p in GP]
    vnum5 = stencil(B, prod5, [("v", p, [(f"N{c}", 0, 0, 1.0), (f"S{c}", 0, 0, 1.0)]) for c, p in kc]).v
    hnum5 = stencil(B, prod5, [("h", p, [(f"W{c}", 0, 0, 1.0), (f"E{c}", 0, 0, 1.0)]) for c, p in kc]).v
    vden5 = stencil(B, wsw5, [("v", p, [(f"N{c}", 0, 0, 1.0), (f"S{c}", 0, 0, 1.0)]) for c, p in kc]).v
    hden5 = stencil(B, wsw5, [("h", p, [(f"W{c}", 0, 0, 1.0), (f"E{c}", 0, 0, 1.0)]) for c, p in kc]).v
    ve5 = vnum5 / vden5
    he5 = hnum5 / hden5
    dg = disc(VH, "vh", GP)
    dg2 = B.concat([dg, dg])
    xg = stencil(B, C, [("g", p, [("x", 0, 0, 1.0)]) for c, p in kc]).v
    rb5 = TT(xg + dg2 * (he5 - ve5) + ve5, [(f"rb{c}", p) for c, p in kc])

    # ---- assemble R, G, B at every phase (channel = colour * 4 + 2 py + px, pixel_shuffle order)
    gsel = TT(green.v, [("gi", p) for p in NG])
    asm = []
    for c in range(3):
        for p in PH4:
            if col[p] == c:
                t = [("x", 0, 0, 1.0)]
            elif c == 1:
                t = [("gi", 0, 0, 1.0)]
            elif col[p] == 1:
                t = [(f"rb{c}", 0, 0, 1.0)]
            else:
                t = [("o", 0, 0, 1.0)]
            asm.append((f"c{c}", p, t))
    rgb12 = stencil(B, [C, gsel, opp, rb5], asm)
    rgb12c = B.crop(rgb12.v, hp, hp, th, tw)
    rgbK = B.relu(B.pixel_shuffle(rgb12c, 2))
    out = color_chain(B, rgbK, pv, cat2)
    outs.append(("o00_y", out))
    if debug:
        outs.append(("o01_hl", B.crop(hl, hp, hp, th, tw)))
        outs.append(("o02_rgbk", rgb12c))
    if debug == 2:  # RCD internals (polyphase, tile area)
        taps = [("o03_ve", ve), ("o04_he", he), ("o05_dvh", dvh), ("o06_vnum", vnum), ("o07_vden", vden),
                ("o08_est", est), ("o09_wsw", wsw.v), ("o10_lp", LP.v), ("o11_vh", VH.v)]
        outs += [(n, B.crop(v, hp, hp, th, tw)) for n, v in taps]
    return outs


def color_chain(B, rgb, pv, cat2):
    """exposure + colorin (one 3x3 matrix + bias from z_par: M' = cam_to_rec2020 diag(a), bias = cam_to_rec2020 b)
    then channelmixerrgb (CAT16, gamut compression 1, clip) [twice when cat2]."""
    vec = lambda idx: B.concat([pv[i] for i in idx])  # noqa: E731
    col = lambda base, c: vec([base + c, base + 3 + c, base + 6 + c])  # noqa: E731
    r, g, b = B.split(rgb)
    hi = r * col(P_M, 0) + g * col(P_M, 1) + b * col(P_M, 2)
    lo = r * col(P_MLO, 0) + g * col(P_MLO, 1) + b * col(P_MLO, 2)
    cam = hi + (lo + vec([P_B, P_B + 1, P_B + 2]))
    out = cat16_chain(B, cam, vec([P_CAT1, P_CAT1 + 1, P_CAT1 + 2]))
    if cat2:
        out = cat16_chain(B, out, vec([P_CAT2, P_CAT2 + 1, P_CAT2 + 2]), vec([P_CAT2LO + i for i in range(3)]))
    return out


RGB_TO_LMS = (XYZ_to_CAT16.astype(np.float64) @ REC2020_IN.astype(np.float64))
LMS_TO_XYZ = CAT16_to_XYZ.astype(np.float64)
_f16 = lambda v: np.asarray(v, np.float64).astype(np.float16).astype(np.float64)  # noqa: E731
RGB_TO_LMS16 = _f16(RGB_TO_LMS)   # the first CAT uses fp16-exact matrices; ane_par() compensates the rounding
LMS_TO_XYZ16 = _f16(LMS_TO_XYZ)


def cat16_chain(B, rgb, ratio, ratio_lo=None):
    """channelmixerrgb _loop_switch, DT_ADAPTATION_CAT16, identity mix, no saturation/lightness, clip on.
    The LMS clip after the gamut mapping is applied as a correction (XYZ + M^-1 relu(-LMS)), exact in maths and
    free of the fp16 round trip through M and M^-1 when nothing is clipped.
    ratio_lo None: first CAT (fp16-exact matrices, rounding folded into the colour matrix by ane_par);
    else: second CAT on its own (hi/lo matrices and ratio)."""
    t = B.relu(rgb)
    if ratio_lo is None:
        lms = B.mat(t, RGB_TO_LMS16) * ratio
        xyz = B.relu(B.mat(lms, LMS_TO_XYZ16))
    else:
        lms = B.mat_hl(t, RGB_TO_LMS)
        lms = lms * ratio + lms * ratio_lo
        xyz = B.relu(B.mat_hl(lms, LMS_TO_XYZ))
    xyz = gamut_map(B, xyz)
    neg = B.relu(B.mat(xyz, -XYZ_to_CAT16.astype(np.float64)))
    xyz = B.relu(xyz + B.mat(neg, CAT16_to_XYZ))
    return B.relu(B.mat_hl(xyz, REC2020_OUT))


def gamut_map(B, xyz):
    """channelmixerrgb _gamut_mapping (compression 1, clip): in u'v' move towards D50 by k = min(Y |uv - D50|^2, 1).
    Written as a correction of XYZ without u, v divisions (identity when k = 0, overflow-safe in fp16):
    D = X + 15Y + 3Z, du = u0 D - 4X, dv = v0 D - 9Y, s = 1 / (36Y + 4 k dv),
    X' = X + k s (9 Y du - 4 X dv), Z' = max(0, Z - k s (Y (3 du + 20 dv) + 4 Z dv)); Y = 0 -> X' = Z' = 0."""
    u0, v0 = D50_UV
    du_r = [u0 - 4.0, 15.0 * u0, 3.0 * u0]
    dv_r = [v0, 15.0 * v0 - 9.0, 3.0 * v0]
    aux = B.mat(xyz, [[1.0, 15.0, 3.0], du_r, dv_r, [3 * a + 20 * b for a, b in zip(du_r, dv_r)]])
    D, du, dv, dz = B.split(aux)
    X, Y, Z = B.split(xyz)
    q = B.recip(B.maximum(D, TINY))
    a = du * q
    c = dv * q
    k = B.minimum(Y * (a * a + c * c), 1.0)
    s = B.recip(B.maximum(Y * 36.0 + k * dv * 4.0, TINY))
    ks = k * s
    wy = ks * Y
    kd = ks * dv * 4.0
    Xo = X + wy * du * 9.0 - X * kd
    Zo = B.relu(Z - wy * dz - Z * kd)
    Xo = B.where_gt(Y, 0.0, Xo, 0.0)
    Zo = B.where_gt(Y, 0.0, Zo, 0.0)
    return B.concat([Xo, Y, Zo])


# ============================================================================ program, parameters, tile runner
def ane_par(r: Raw, p, kdomain=True):
    """z_par vector. kdomain: the RCD output arrives as rgb * K / scaler (ANE); else in darktable units (CPU)."""
    par = np.zeros(NPAR, np.float64)
    for yy in range(2):
        for xx in range(2):
            c = r.cfa[yy, xx]
            ph = 2 * yy + xx
            par[P_WB + ph] = p["coeffs"][c] / p["div"][yy, xx]
            par[P_CLIP + ph] = p["clips"][c]
            par[P_CHROMA + ph] = p["chroma"][c]
    par[P_CORR:P_CORR + 3] = p["corr"]
    par[P_KS] = K / p["scaler"]
    a = p["corr"].astype(np.float64) * p["exp_scale"] * ((p["scaler"] / K) if kdomain else 1.0)
    b = -p["corr"].astype(np.float64) * p["exp_scale"] * p["exp_black"]
    if kdomain:
        # the ANE multiplies by fp16(wb) and fp16(K/scaler): fold the rounding into the colour matrix columns
        g = np.zeros(3)
        n = np.zeros(3)
        for yy in range(2):
            for xx in range(2):
                c = r.cfa[yy, xx]
                ph = 2 * yy + xx
                g[c] += par[P_WB + ph] * par[P_KS] / (_f16(par[P_WB + ph]) * _f16(par[P_KS]))
                n[c] += 1
        a = a * g / n
    Mc = p["cam_to_rec2020"].astype(np.float64)
    ratio = np.asarray(p["cat_ratio"], np.float64)
    ratio16 = _f16(ratio)
    # first CAT runs with fp16 matrices and ratio: pre-correct in camera RGB (exact for cam >= 0; for negative
    # components the relu sees a value changed by ~1e-4 relative)
    C = np.linalg.solve(LMS_TO_XYZ16 @ np.diag(ratio16) @ RGB_TO_LMS16, LMS_TO_XYZ @ np.diag(ratio) @ RGB_TO_LMS)
    M = C @ (Mc * a[None, :])
    Mhi = _f16(M)
    par[P_M:P_M + 9] = Mhi.ravel()
    par[P_MLO:P_MLO + 9] = (M - Mhi).ravel()
    par[P_B:P_B + 3] = C @ (Mc @ b)
    par[P_CAT1:P_CAT1 + 3] = ratio16
    r2 = np.asarray(p.get("cat2_ratio", np.ones(3)), np.float64)
    par[P_CAT2:P_CAT2 + 3] = _f16(r2)
    par[P_CAT2LO:P_CAT2LO + 3] = r2 - _f16(r2)
    if kdomain:  # what the ANE sees (so the NumPy reference of the program uses the same values)
        lo = np.zeros(NPAR, bool)
        lo[P_MLO:P_MLO + 9] = lo[P_CAT2LO:P_CAT2LO + 3] = True
        par[~lo] = _f16(par[~lo])
    return par


class FrontendProgram:
    """One compiled ANE program: tile (th x tw polyphase sites = 2th x 2tw pixels), halo hp, CFA layout, 2nd CAT."""

    def __init__(self, cfa, th=256, tw=256, hp=6, cat2=False, debug=False):
        self.cfa, self.th, self.tw, self.hp, self.cat2, self.debug = np.asarray(cfa), th, tw, hp, cat2, debug
        tag = "".join(str(int(v)) for v in self.cfa.ravel())
        self.name = f"frontend-{tag}-{th}x{tw}h{hp}{'-cat2' if cat2 else ''}{'-dbg' if debug else ''}"
        self.in_shape = (4, th + 2 * hp, tw + 2 * hp)

    def fn(self, B, x, par):
        return frontend_fn(B, x, par, self.cfa, self.hp, self.th, self.tw, self.cat2, self.debug)

    def build(self, copies=1):
        from dsl import MILB
        from kernel import compile_program
        ins = [("a00_x", self.in_shape), ("z_par", (NPAR, 1, 1))]
        progs = []
        for _ in range(copies):
            b = MILB("p00_main", ins)
            outs = self.fn(b, b.ins[0], b.ins[1])
            for n, v in outs:
                b.output(v, n)
            self.out_shapes = [(n, v.shape) for n, v in outs]
            progs.append(compile_program(self.name, [(b, "p00_main", ins, self.out_shapes)], b.w))
        return progs

    def ref(self, x, par, dtype=np.float32):
        from dsl import NP
        B = NP(dtype)
        outs = self.fn(B, B.input(np.asarray(x, dtype)), B.input(np.asarray(par, dtype).reshape(-1, 1, 1)))
        return {n: v.x for n, v in outs}


_PROGS = {}
_PROG_LOCK = threading.Lock()


def get_programs(cfa, th, tw, hp, cat2, copies=2, debug=False):
    key = (tuple(np.asarray(cfa).ravel()), th, tw, hp, cat2, debug)
    with _PROG_LOCK:
        if key not in _PROGS or len(_PROGS[key][1]) < copies:
            fp = FrontendProgram(cfa, th, tw, hp, cat2, debug)
            _PROGS[key] = (fp, fp.build(copies))
        return _PROGS[key]


def _reflect_idx(i, n):
    """np.pad 'reflect' index map (keeps the CFA phase)."""
    i = np.asarray(i)
    period = 2 * (n - 1)
    i = np.abs(i) % period
    return np.where(i >= n, period - i, i)


def input_lut(r: Raw, p, dtype=np.float16):
    """Per CFA phase: raw value -> program input (raw - black in float32, negated where raw >= the highlights
    clip threshold, which is an exact integer test), as [4, 65536] of dtype."""
    key = ("input_lut", np.dtype(dtype).str, p["clip_raw"].tobytes())
    if getattr(r, "_in_lut_key", None) != key:
        v = np.arange(65536, dtype=np.float32)
        lut = np.empty((4, 65536), dtype)
        for py in range(2):
            for px in range(2):
                f = v - F32(r.black[py, px])
                T = int(p["clip_raw"][py, px])
                if T - float(r.black[py, px]) <= 1024:
                    raise RuntimeError("white level too low for the clipped-photosite encoding")
                f[T:] = -f[T:]
                lut[2 * py + px] = f
        r._in_lut, r._in_lut_key = lut, key
    return r._in_lut


def fill_tile(r: Raw, p, dst, y0, x0, th, tw, hp):
    """Writes the polyphase input tile (raw - black, negated where clipped) for the polyphase tile origin
    (y0, x0) with halo hp into dst [4, th+2hp, tw+2hp] (any float view, e.g. the program's fp16 surface).
    Outside the image: reflect padding (keeps the CFA phase; only reaches outputs the CPU frame replaces)."""
    m = r.mosaic
    H, W = m.shape
    ry0, ry1 = 2 * (y0 - hp), 2 * (y0 + th + hp)
    rx0, rx1 = 2 * (x0 - hp), 2 * (x0 + tw + hp)
    if ry0 >= 0 and rx0 >= 0 and ry1 <= H and rx1 <= W:
        blk = m[ry0:ry1, rx0:rx1]
    else:
        blk = m[np.ix_(_reflect_idx(np.arange(ry0, ry1), H), _reflect_idx(np.arange(rx0, rx1), W))]
    lut = input_lut(r, p, dst.dtype)
    for py in range(2):
        for px in range(2):
            ph = 2 * py + px
            dst[ph] = lut[ph][blk[py::2, px::2]]


def _orient_view(out, orientation):
    """View of the oriented output array [C, Ho, Wo] in sensor (unrotated) axes."""
    o = orientation
    if o == 2:
        return out[:, :, ::-1]
    if o == 3:
        return out[:, ::-1, ::-1]
    if o == 4:
        return out[:, ::-1, :]
    if o == 5:
        return out.transpose(0, 2, 1)
    if o == 6:  # displayed = stored rotated 90 deg clockwise
        return np.rot90(out, 1, axes=(1, 2))
    if o == 7:
        return out.transpose(0, 2, 1)[:, ::-1, ::-1]
    if o == 8:  # displayed = stored rotated 90 deg counter-clockwise
        return np.rot90(out, -1, axes=(1, 2))
    return out


def oriented_shape(H, W, orientation):
    return (W, H) if orientation in (5, 6, 7, 8) else (H, W)


# ============================================================================ CPU frame (outer FRAME px)
FRAME = 12   # outer px computed on the CPU: PPG border (0..8), darktable's RCD tile-edge rows (9), opposed refavg
STRIP = 28   # with its image-edge window (rows/cols 0..11 depend on the edge); exact port on strips of STRIP px


def color_np(rgb, par, cat2):
    """colour chain in float32 NumPy (same code as the ANE program, NP backend). rgb [3, h, w] darktable units."""
    from dsl import NP
    B = NP(np.float32)
    pv = B.split(B.input(np.asarray(par, np.float32).reshape(-1, 1, 1)))
    return color_chain(B, B.input(rgb), pv, cat2).x


def frame_strips(H, W):
    """(strip rows, strip cols, output rows, output cols) for the four CPU strips."""
    F, S = FRAME, STRIP
    return [((0, S), (0, W), (0, F), (0, W)),
            ((H - S, H), (0, W), (H - F, H), (0, W)),
            ((0, H), (0, S), (F, H - F), (0, F)),
            ((0, H), (W - S, W), (F, H - F), (W - F, W))]


# ============================================================================ develop
TILE = (256, 256)   # polyphase sites per ANE tile (512 x 512 pixels)
HALO = 6


def _frame_job(r, p, par_cpu, cat2, H, W):
    res = []
    for (sy0, sy1), (sx0, sx1), (oy0, oy1), (ox0, ox1) in frame_strips(H, W):
        hl = hl_exact(r, p, sy0, sy1, sx0, sx1)
        cfa_ph = np.roll(r.cfa, (-(sy0 & 1), -(sx0 & 1)), axis=(0, 1))
        rcd = rcd_exact(hl, cfa_ph, p["scaler"])
        ppg = ppg_exact(hl, r.cfa, sy0, sx0, H, W)
        yy = np.arange(sy0, sy1)[:, None]
        xx = np.arange(sx0, sx1)[None, :]
        dist = np.minimum(np.minimum(yy, H - 1 - yy), np.minimum(xx, W - 1 - xx))
        rgb = np.where((dist <= 8)[None], ppg, rcd)
        sub = rgb[:, oy0 - sy0:oy1 - sy0, ox0 - sx0:ox1 - sx0]
        res.append(((oy0, oy1, ox0, ox1), color_np(sub, par_cpu, cat2)))
    return res


def run_tiles(r: Raw, p, fp, progs, par, view, transposed=False):
    """Runs every tile through the ANE: one CPU worker per program copy fills its input surface, evaluates
    (the ANE is serial: one eval at a time) and writes the result into view (sensor axes, any orientation)."""
    H, W = r.mosaic.shape
    th, tw, hp = fp.th, fp.tw, fp.hp
    tiles = [(y, x) for y in range(0, H // 2, th) for x in range(0, W // 2, tw)]
    par16 = par.astype(np.float16).reshape(1, -1, 1, 1)
    for pr in progs:
        pr.set("p00_main", "z_par", par16)
    nxt = itertools.count()
    ane_lock = threading.Lock()
    stats = [[0.0, 0.0, 0.0] for _ in progs]

    def worker(k):
        pr = progs[k]
        xin = pr["p00_main", "a00_x"][0]
        yo = pr["p00_main", "o00_y"][0]
        st = stats[k]
        while True:
            i = next(nxt)
            if i >= len(tiles):
                return
            y, x = tiles[i]
            t = time.perf_counter()
            fill_tile(r, p, xin, y, x, th, tw, hp)
            t1 = time.perf_counter()
            with ane_lock:
                t2 = time.perf_counter()
                pr.eval("p00_main")
                t3 = time.perf_counter()
            hh = min(2 * th, H - 2 * y)
            ww = min(2 * tw, W - 2 * x)
            dst = view[:, 2 * y:2 * y + hh, 2 * x:2 * x + ww]
            if transposed:  # numpy walks the first operand's order: make it the output's memory order (2x faster)
                np.copyto(dst.transpose(0, 2, 1), yo[:, :hh, :ww].transpose(0, 2, 1))
            else:
                dst[...] = yo[:, :hh, :ww]
            st[0] += t1 - t
            st[1] += t3 - t2
            st[2] += time.perf_counter() - t3

    with cf.ThreadPoolExecutor(len(progs)) as ex:
        list(ex.map(worker, range(len(progs))))
    st = np.sum(stats, axis=0)
    return len(tiles), dict(ane_eval_sum=st[1], cpu_tile_fill_sum=st[0], cpu_tile_write_sum=st[2])


def develop(raw_path, ev=0.0, black=0.0, wb_xy=None, out_dtype=np.float16, tile=TILE, copies=3):
    """darktable 5.6.2 scene-referred front-end up to channelmixerrgb (rawprepare, temperature, highlights opposed,
    demosaic RCD, flip, exposure, colorin, channelmixerrgb [+ a 2nd CAT to wb_xy]) with the per-pixel work on the ANE.
    Returns (rgb [3, H, W] linear Rec.2020 in display orientation, meta dict with sizes and timings in s)."""
    T = {}
    t_all = time.perf_counter()
    cat2 = wb_xy is not None
    th, tw = tile
    pool = cf.ThreadPoolExecutor(2)
    r = load_raw(raw_path)
    T["cpu_raw_decode"] = r.t_decode
    T["cpu_metadata"] = r.t_meta
    H, W = r.mosaic.shape
    if H % 2 or W % 2:
        raise RuntimeError("odd image dimensions are not supported")
    # programs load (aned cache) while the CPU computes the highlight statistics
    fut_prog = pool.submit(get_programs, r.cfa, th, tw, HALO, cat2, copies)
    t1 = time.perf_counter()
    p = photo_params(r, ev, black, wb_xy)
    T["cpu_params"] = time.perf_counter() - t1
    st = {}
    opposed_chroma(r, p, st)
    T["cpu_opposed_stats"] = st.get("cpu_opposed_stats", sum(st.values()))
    par = ane_par(r, p, kdomain=True)
    par_cpu = ane_par(r, p, kdomain=False)
    fut_frame = pool.submit(lambda: (time.perf_counter(), _frame_job(r, p, par_cpu, cat2, H, W), time.perf_counter()))
    Ho, Wo = oriented_shape(H, W, r.meta["orientation"])
    out = np.empty((3, Ho, Wo), out_dtype)
    view = _orient_view(out, r.meta["orientation"])
    t2 = time.perf_counter()
    fp, progs = fut_prog.result()
    T["program_load_wait"] = time.perf_counter() - t2
    t3 = time.perf_counter()
    ntiles, ts = run_tiles(r, p, fp, progs, par, view, transposed=r.meta["orientation"] in (5, 6, 7, 8))
    T["ane_tiles_wall"] = time.perf_counter() - t3
    T.update(ts)
    tf0, res, tf1 = fut_frame.result()
    T["cpu_frame"] = tf1 - tf0
    for (oy0, oy1, ox0, ox1), v in res:
        view[:, oy0:oy1, ox0:ox1] = v
    pool.shutdown()
    T["total"] = time.perf_counter() - t_all
    meta = dict(path=str(raw_path), camera=f"{r.meta['make']} {r.meta['model']}", sensor_size=tuple(r.full.shape[::-1]),
                crop=tuple(int(v) for v in r.crop), size=(Wo, Ho), orientation=r.meta["orientation"],
                exif_bias=float(p["exif_bias"]), exposure=float(p["exposure"]), as_shot=p["as_shot"].tolist(),
                D65=p["D65"].tolist(), illuminant=p["illuminant"], chroma=p["chroma"].tolist(),
                chroma_counts=p["chroma_counts"].tolist(), tiles=ntiles, tile=(2 * th, 2 * tw), program=fp.name,
                timings=T)
    try:                                   # for the tone equalizer (darktable runs it on camera RGB)
        from toneequal import cam_from_out
        meta["cam_from_out"] = np.asarray(cam_from_out(p))
    except Exception:
        pass
    return out, meta


def write_tiff_f32(path, rgb):
    """[3, H, W] -> float32 RGB TIFF (uncompressed, chunky)."""
    from tiffio import write_f32
    write_f32(path, np.ascontiguousarray(np.moveaxis(np.asarray(rgb, np.float32), 0, -1)))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="darktable raw front-end (up to channelmixerrgb) on the ANE")
    ap.add_argument("raw")
    ap.add_argument("--out", help="output .npy (float16 [3,H,W]) or .tif (float32 RGB)")
    ap.add_argument("--ev", type=float, default=0.0)
    ap.add_argument("--black", type=float, default=0.0)
    ap.add_argument("--wb-xy", type=float, nargs=2, default=None)
    a = ap.parse_args(argv)
    rgb, meta = develop(a.raw, a.ev, a.black, tuple(a.wb_xy) if a.wb_xy else None)
    for k, v in meta["timings"].items():
        print(f"  {k:22s} {v * 1000:8.1f} ms")
    print({k: v for k, v in meta.items() if k != "timings"})
    if a.out:
        if a.out.endswith(".npy"):
            np.save(a.out, rgb)
        else:
            write_tiff_f32(a.out, rgb)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
