"""darktable 5.6.2 "tone equalizer" (src/iop/toneequal.c, guided-filter mask) on the CPU + Apple Neural Engine.

API
    out = toneequal(rgb, weight, cam_from_out)        # the skill's sign recovery (fuji_look.p_toneequal(weight))
    te = ToneEqualizer(); out = te(rgb, params, cam_from_out, backend="ane" | "np")
    M = cam_from_out(p)                               # p = frontend.photo_params(raw, ev, black, wb_xy)
    ref_toneequal(rgb, params, cam_from_out)          # straight float32 port of darktable (validation)
    ref_toneequal_cam(cam, params)                    # the same on camera RGB (what darktable sees)
rgb: [3, H, W] linear Rec.2020 as frontend.develop returns it (after colorin + channelmixerrgb [+ 2nd CAT]),
float16 or float32. params: TEParams (or the skill's weight). Output: same space, float16 (ANE) / float32 (np).

Where it runs in darktable. In the v5.0 iop order (the order the skill writes) toneequal sits after exposure and
BEFORE colorin, on camera RGB (white balanced as shot, demosaiced, exposure applied). Its output is
cam * g(mask(cam)) with one gain per pixel for all channels. colorin (matrix), the CAT16 of channelmixerrgb
and its negative clips are linear / positively homogeneous, so g can be applied after them:
F(g cam) = g F(cam). The exception is channelmixerrgb's gamut compression (compression 1):
uv' = uv + min(Y |D50 - uv|^2, 1) (D50 - uv) depends on Y, so a pixel darkened by g is compressed less in
darktable than here (chroma ratio (1 - g k) / (1 - k), k = Y |D50 - uv|^2). See `gamut_effect` and the test
results (tests/test_toneequal.py): it matters only for bright, saturated pixels that the equalizer darkens.
The mask is computed from camera RGB reconstructed from the output: cam = cam_from_out @ rgb, with
cam_from_out the inverse of the linear chain colorin -> CAT16 [-> 2nd CAT16] (exact wherever no gamut
compression / clipping happened).

Algorithm (export path, details = guided filter, luminance estimator = RGB euclidean norm):
    L       = max((exposure_boost * ||cam||_2 - 2^-4) * contrast_boost + 2^-4, 2^-16)      luminance_mask
    Ld      = interpolate_bilinear(L -> floor(W/4) x floor(H/4))        point-sampled at (4i, 4j) when W, H % 4 == 0
    a, b    = guided filter of Ld on itself: box means (radius r4 = int(int((blending/100 * max(iw, ih) - 1) / 2) / 4)
              with iw, ih the RAW BUFFER size (9728 x 6656 for the A7CR: r4 = 121), darktable's clipped windows),
              d = var + 1 / feathering, a = cov / d, b = mean - a mean, then box mean of (a, b)
    mask    = max(L * up(a) + up(b), 2^-16)        up = interpolate_bilinear back to full size (top-left aligned)
    e       = clamp(log2(mask), -8, 0)
    g       = clamp(sum_i f_i exp(-(e - c_i)^2 / (2 sigma^2)), 0.25, 4)     c_i = -8 + 8 i / 7, i = 0..7
    out     = rgb * g
f = least-squares fit of the 8 gaussians to the 9 band gains 2^band at -8..0 EV (build_interpolation_matrix,
pseudo_solve = Cholesky of A'A in float32, as darktable). darktable reads g from an 80001-entry LUT
(1e-4 EV steps); here the sum is evaluated analytically (difference < 1e-5).

Split of the work (61 MP):
  CPU   L at the 1/16 sampled pixels only (cam from the fp16 rgb, strided view), the box means / a, b on the
        1/4-size grid (float64 running sums, threaded; darktable uses float32 running sums: differences ~1e-6),
        the per-photo factors. ~0.19 s at 61 MP.
  ANE   one program for every photo (per-photo values in z_par: the cam_from_out matrix and the 8 RBF factors,
        both used as runtime 1x1-conv weights, hi + lo fp16 parts): per pixel the camera-RGB norm, the bilinear x4
        upsampling of (a, b) (MIL resize_bilinear, sampling DEFAULT = darktable's top-left aligned j / 4), log, the
        8-gaussian curve, the clamp and the gain. ~0.1 s of ANE time at 61 MP, 0.12-0.19 s wall with 4 instances.
  Total at 61 MP ~0.33-0.44 s (darktable's own CPU toneequal: 0.30-0.89 s in the same runs).

Parameters (dt_iop_toneequalizer_params_t v2, "<15f3i", checked against toneequal.c): noise, ultra_deep_blacks,
deep_blacks, blacks, shadows, midtones, highlights, whites, speculars (EV at mask -8..0 EV), blending (smoothing
diameter, % of the largest side), smoothing (curve sigma), feathering, quantization, contrast_boost, exposure_boost
(EV), details (0 none, 1 avg guided, 2 guided, 3 avg EIGF, 4 EIGF), method (0 mean, 1 HSL lightness, 2 HSV value,
3 L1, 4 L2 euclidean norm, 5 power norm, 6 geometric mean), iterations. commit_params: blending / 100,
feathering -> 1 / feathering, boosts -> exp2f. d->scale is never set (calloc: 0) and fast_surface_blur ignores it.
The ANE path implements details 0 / 2 (linear blending), method 4, quantization 0 (the skill's settings); the
NumPy reference implements every guided mode / estimator / quantization / iteration count (not EIGF).
"""
from __future__ import annotations

import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsl import MILB, NP, V  # noqa: E402,F401

F32 = np.float32
CHANNELS = 9
PIXEL_CHAN = 8
LUT_RESOLUTION = 10000
MIN_EV, MAX_EV = -8.0, 0.0
MIN_FLOAT = float(2.0 ** -16)
CONTRAST_FULCRUM = float(2.0 ** -4)
CENTERS_OPS = np.array([-56, -48, -40, -32, -24, -16, -8, 0], F32) / F32(7.0)
CENTERS_PARAMS = np.arange(-8, 1, dtype=F32)
NONE, AVG_GUIDED, GUIDED, AVG_EIGF, EIGF = range(5)
MEAN, LIGHTNESS, VALUE, NORM_1, NORM_2, NORM_POWER, GEOMEAN = range(7)
SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the skill's scripts/
# fuji_look.SIGN_BANDS / SIGN_MASK_EV (copies, used when the skill is not importable)
_SIGN_BANDS = (0.0, 0.0, 0.0, 0.0, 0.0, -0.1, -0.5, -1.5, -2.8)
_SIGN_MASK_EV = -2.0


# ======================================================================== parameters
@dataclass
class TEParams:
    bands: list = field(default_factory=lambda: [0.0] * 9)   # EV at mask exposure -8, -7, ..., 0 EV
    blending: float = 5.0
    smoothing: float = math.sqrt(2.0)
    feathering: float = 1.0
    quantization: float = 0.0
    contrast_boost: float = 0.0
    exposure_boost: float = 0.0
    details: int = EIGF
    method: int = NORM_2
    iterations: int = 1

    FMT = "<15f3i"

    def pack(self) -> bytes:
        return struct.pack(self.FMT, *[float(b) for b in self.bands], self.blending, self.smoothing, self.feathering,
                           self.quantization, self.contrast_boost, self.exposure_boost, int(self.details),
                           int(self.method), int(self.iterations))

    @classmethod
    def unpack(cls, blob: bytes) -> "TEParams":
        v = struct.unpack(cls.FMT, blob)
        return cls(list(v[:9]), *v[9:15], *v[15:18])


def _skill():
    if SKILL_DIR not in sys.path:
        sys.path.insert(0, SKILL_DIR)
    import fuji_look  # noqa: E402
    return fuji_look


def sign_params(weight: float) -> TEParams:
    """The skill's sign-recovery instance (fuji_look.p_toneequal(weight)), parsed from the skill's own blob."""
    try:
        return TEParams.unpack(_skill().p_toneequal(weight))
    except ImportError:
        return TEParams([b * weight for b in _SIGN_BANDS], 10.0, math.sqrt(2.0), 5.0, 0.0, 0.0, _SIGN_MASK_EV,
                        GUIDED, NORM_2, 1)


def _as_params(p) -> TEParams:
    if isinstance(p, TEParams):
        return p
    if isinstance(p, (bytes, bytearray)):
        return TEParams.unpack(bytes(p))
    return sign_params(float(p))


# ======================================================================== commit_params (float32, as darktable)
def _pseudo_solve_f32(A, y):
    """choleski.h pseudo_solve: least squares A x = y via A'A (lower triangle), Cholesky-Banachiewicz, float32."""
    A = np.asarray(A, F32)
    y = np.asarray(y, F32)
    m, n = A.shape
    As = np.zeros((n, n), F32)
    ys = np.zeros(n, F32)
    for i in range(n):
        for j in range(i + 1):
            s = F32(0)
            for k in range(m):
                s = F32(s + A[k, i] * A[k, j])
            As[i, j] = s
        s = F32(0)
        for k in range(m):
            s = F32(s + A[k, i] * y[k])
        ys[i] = s
    L = np.zeros((n, n), F32)
    for i in range(n):
        for j in range(i + 1):
            s = F32(0)
            for k in range(j):
                s = F32(s + L[i, k] * L[j, k])
            if i == j:
                t = F32(As[i, i] - s)
                if t < 0:
                    return y[:n]                      # darktable keeps y (and logs) on failure
                L[i, j] = np.sqrt(t, dtype=F32)
            else:
                L[i, j] = F32((As[i, j] - s) / L[j, j])
    b = np.zeros(n, F32)
    for i in range(n):
        s = ys[i]
        for j in range(i):
            s = F32(s - L[i, j] * b[j])
        b[i] = F32(s / L[i, i])
    x = np.zeros(n, F32)
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(n - 1, i, -1):
            s = F32(s - L[j, i] * x[j])
        x[i] = F32(s / L[i, i])
    return x


def interpolation_matrix(sigma):
    den = F32(2.0) * F32(sigma) * F32(sigma)
    r = (CENTERS_PARAMS[:, None] - CENTERS_OPS[None, :]).astype(F32)
    return np.exp((-r * r) / den, dtype=F32)


def factors(p) -> np.ndarray:
    """RBF weights of the 8 gaussians (commit_params without GUI: get_channels_factors + pseudo_solve)."""
    p = _as_params(p)
    y = np.exp2(np.asarray(p.bands, F32), dtype=F32)
    return _pseudo_solve_f32(interpolation_matrix(p.smoothing), y)


def correction_lut(f, sigma):
    """compute_correction_lut: 80001 entries over [-8, 0] EV, clamped to [0.25, 4] (float32)."""
    den = F32(2.0) * F32(sigma) * F32(sigma)
    e = (np.arange(PIXEL_CHAN * LUT_RESOLUTION + 1, dtype=F32) / F32(LUT_RESOLUTION)) + F32(MIN_EV)
    res = np.zeros_like(e)
    for i in range(PIXEL_CHAN):
        r = (e - CENTERS_OPS[i]).astype(F32)
        res = (res + np.exp((-r * r) / den, dtype=F32) * F32(f[i])).astype(F32)
    return np.clip(res, F32(0.25), F32(4.0))


def correction(e, f, sigma):
    """pixel_correction (analytic, float64): gain for mask exposure e (EV)."""
    e = np.clip(np.asarray(e, np.float64), MIN_EV, MAX_EV)
    den = 2.0 * float(sigma) ** 2
    r = e[..., None] - CENTERS_OPS.astype(np.float64)
    return np.clip((np.exp(-r * r / den) * np.asarray(f, np.float64)).sum(-1), 0.25, 4.0)


def window_radius(p, W, H, roi_scale=1.0):
    """modify_roi_in: radius of the box window in full-resolution pixels (export: roi scale 1). W, H are
    piece->iwidth / iheight = pipe->iwidth / iheight: the size of the pipe's INPUT buffer (the whole raw as
    rawspeed decodes it, before rawprepare's crop, unrotated), not the size of the image toneequal processes.
    A7CR lossless ARW: 9728 x 6656 (image 9568 x 6376) -> radius 485 (477 with the image size)."""
    p = _as_params(p)
    diameter = F32(F32(p.blending) / F32(100.0)) * F32(max(W, H)) * F32(roi_scale)
    return int((diameter - F32(1.0)) / F32(2.0))


def ds_radius(radius):
    """fast_surface_blur: box radius on the 1/4 grid."""
    return 1 if radius < 4 else int(radius / 4.0)


# ======================================================================== darktable reference (NumPy float32)
def luminance_mask(cam, method, exposure_boost, fulcrum, contrast_boost):
    """luminance_mask.h on [3, ...] (float32). exposure_boost / contrast_boost are linear (exp2f of the params)."""
    c = np.asarray(cam, F32)
    eb, fu, cb = F32(exposure_boost), F32(fulcrum), F32(contrast_boost)
    if method == MEAN:
        lum = eb * ((c[0] + c[1]) + c[2]) / F32(3)
    elif method == LIGHTNESS:
        lum = eb * (c.max(0) + c.min(0)) / F32(2)
    elif method == VALUE:
        lum = eb * c.max(0)
    elif method == NORM_1:
        lum = eb * np.abs(c).sum(0, dtype=F32)
    elif method == NORM_2:
        lum = eb * np.sqrt((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2], dtype=F32)
    elif method == NORM_POWER:
        a = np.abs(c)
        a2 = a * a
        with np.errstate(divide="ignore", invalid="ignore"):
            lum = eb * (a2 * a).sum(0, dtype=F32) / a2.sum(0, dtype=F32)
    elif method == GEOMEAN:
        lum = eb * np.cbrt(np.abs(c[0] * c[1] * c[2]))
    else:
        raise ValueError(method)
    return np.maximum((lum.astype(F32) - fu) * cb + fu, F32(MIN_FLOAT)).astype(F32)


def bilinear_taps(n_in, n_out):
    """interpolate_bilinear coordinates along one axis (float32, as darktable): prev, next, w_prev, w_next."""
    j = np.arange(n_out, dtype=F32)
    x_in = (j / F32(n_out)) * F32(n_in)
    prev = np.floor(x_in).astype(np.int64)
    nxt = prev + 1
    prev = np.minimum(prev, n_in - 1)
    nxt = np.minimum(nxt, n_in - 1)
    w_next_tap = (nxt.astype(F32) - x_in).astype(F32)     # Dx_next: weight of the PREVIOUS sample
    w_prev_tap = (F32(1.0) - w_next_tap).astype(F32)      # Dx_prev: weight of the NEXT sample
    return prev, nxt, w_next_tap, w_prev_tap


def interpolate_bilinear(img, w_out, h_out, rows=None):
    """fast_guided_filter.h interpolate_bilinear on [C, h, w] (float32) -> [C, h_out, w_out] (or the output rows
    `rows` = slice)."""
    img = np.asarray(img, F32)
    _, h_in, w_in = img.shape
    yp, yn, dyn, dyp = bilinear_taps(h_in, h_out)
    xp, xn, dxn, dxp = bilinear_taps(w_in, w_out)
    if rows is not None:
        yp, yn, dyn, dyp = yp[rows], yn[rows], dyn[rows], dyp[rows]
    rp, rn = img[:, yp], img[:, yn]                       # [C, h, w_in]
    nw, ne, sw, se = rp[:, :, xp], rp[:, :, xn], rn[:, :, xp], rn[:, :, xn]
    dxn, dxp = dxn[None, None, :], dxp[None, None, :]
    dyn, dyp = dyn[None, :, None], dyp[None, :, None]
    return (dyp * (sw * dxn + se * dxp) + dyn * (nw * dxn + ne * dxp)).astype(F32)


def _box_axis(a, r, out, axis):
    """darktable box mean of a 2-D float32 array along axis 0 or 1: mean over [x - r, x + r] clipped to the
    image (running sums in float64 here, float32 in darktable). Writes float32 into out."""
    if axis == 0:
        a, out = a.T, out.T
    n = a.shape[1]
    c = np.empty((a.shape[0], n + 1), np.float64)
    c[:, 0] = 0
    np.cumsum(a, axis=1, dtype=np.float64, out=c[:, 1:])
    if 2 * r + 1 <= n:
        k = np.arange(r)
        out[:, r:n - r] = (c[:, 2 * r + 1:] - c[:, :n - 2 * r]) * (1.0 / (2 * r + 1))
        out[:, :r] = c[:, r + 1:2 * r + 1] / (r + 1 + k)
        out[:, n - r:] = (c[:, n:n + 1] - c[:, n - 2 * r:n - r]) / (2 * r - k)
    else:
        x = np.arange(n)
        lo, hi = np.clip(x - r, 0, n), np.clip(x + r + 1, 0, n)
        out[...] = (c[:, hi] - c[:, lo]) / (hi - lo)
    return out


_POOL = ThreadPoolExecutor(8)


def box_mean(a, r, threads=8):
    """dt_box_mean(iterations 1) on [C, h, w]: horizontal then vertical pass, each stored as float32, window clipped
    at the borders and normalised by its pixel count (darktable keeps float32 running sums; float64 sums here:
    differences ~3e-6 relative, see box_mean_f32_exact). Rows / columns are split across threads."""
    a = np.asarray(a, F32)
    C, h, w = a.shape
    tmp, out = np.empty_like(a), np.empty_like(a)
    nb = max(1, threads // C)
    jobs = [(c, s) for c in range(C) for s in np.array_split(np.arange(h), nb) if len(s)]
    list(_POOL.map(lambda j: _box_axis(a[j[0], j[1][0]:j[1][-1] + 1], r, tmp[j[0], j[1][0]:j[1][-1] + 1], 1), jobs))
    jobs = [(c, s) for c in range(C) for s in np.array_split(np.arange(w), nb) if len(s)]
    list(_POOL.map(lambda j: _box_axis(tmp[j[0], :, j[1][0]:j[1][-1] + 1], r, out[j[0], :, j[1][0]:j[1][-1] + 1], 0),
                   jobs))
    return out


def _box1d_f32_exact(a, r, axis):
    """Exact emulation of darktable's float32 running-sum box mean along one axis (slow; tests only)."""
    a = np.moveaxis(np.asarray(a, F32), axis, -1)
    n = a.shape[-1]
    out = np.empty_like(a)
    L = np.zeros(a.shape[:-1], F32)
    hits = 0
    for x in range(min(r, n)):
        hits += 1
        L = (L + a[..., x]).astype(F32)
    x = 0
    while x <= r and x + r < n:
        hits += 1
        L = (L + a[..., x + r]).astype(F32)
        out[..., x] = L / F32(hits)
        x += 1
    while x <= r and x < n:
        out[..., x] = L / F32(hits)
        x += 1
    while x + r < n:
        L = (L - a[..., x - r - 1]).astype(F32)
        L = (L + a[..., x + r]).astype(F32)
        out[..., x] = L / F32(hits)
        x += 1
    while x < n:
        hits -= 1
        L = (L - a[..., x - r - 1]).astype(F32)
        out[..., x] = L / F32(hits)
        x += 1
    return np.moveaxis(out, -1, axis)


def box_mean_f32_exact(a, r):
    return _box1d_f32_exact(_box1d_f32_exact(a, r, 2), r, 1)


def quantize(img, sampling, lo=2.0 ** -14, hi=4.0):
    img = np.asarray(img, F32)
    if sampling == 0.0:
        return img.copy()
    if sampling == 1.0:
        return np.clip(np.exp2(np.floor(np.log2(img))), lo, hi).astype(F32)
    s = F32(sampling)
    return np.clip(np.exp2(np.floor(np.log2(img) / s) * s), lo, hi).astype(F32)


def variance_analyse(guide, mask, r, feathering):
    """fast_guided_filter.h variance_analyse on [h, w] -> ab [2, h, w]. When guide is mask (quantization 0) the
    4 box-mean channels are 2 distinct ones (bit-identical pairs in darktable too): only those are filtered."""
    g, m = np.asarray(guide, F32), np.asarray(mask, F32)
    if g is m or np.array_equal(g, m):
        m0, m2 = box_mean(np.stack([g, g * g]), r)
        m1, m3 = m0, m2
    else:
        m0, m1, m2, m3 = box_mean(np.stack([g, m, g * g, g * m]), r)
    d = np.maximum((m2 - m0 * m0) + F32(feathering), F32(1e-15))
    a = (m3 - m0 * m1) / d
    b = m1 - a * m0
    return np.stack([a, b]).astype(F32)


def guided_ab(ds_image, r4, feathering, iterations=1, quantization=0.0):
    """fast_surface_blur up to the upsampling: (a, b) on the 1/4 grid [2, h4, w4]."""
    img = np.asarray(ds_image, F32).copy()
    ab = None
    for i in range(iterations):
        q = img if quantization == 0.0 else quantize(img, quantization)
        ab = box_mean(variance_analyse(q, img, r4, feathering), r4)
        if i != iterations - 1:
            img = np.maximum(img * ab[0] + ab[1], F32(MIN_FLOAT)).astype(F32)
    return ab


_COMMIT = {}


def commit(p):
    """dt_iop_toneequalizer_data_t from params (float32 values as commit_params computes them; cached)."""
    p = _as_params(p)
    key = p.pack()
    if key not in _COMMIT:
        if len(_COMMIT) > 64:
            _COMMIT.clear()
        _COMMIT[key] = _commit(p)
    return _COMMIT[key]


def _commit(p):
    f = factors(p)
    return dict(params=p, factors=f, lut=correction_lut(f, p.smoothing), smoothing=float(p.smoothing),
                feathering=float(F32(1.0) / F32(p.feathering)), exposure_boost=float(np.exp2(F32(p.exposure_boost))),
                contrast_boost=float(np.exp2(F32(p.contrast_boost))), quantization=float(p.quantization))


def _mask_args(d):
    p = d["params"]
    if p.details in (GUIDED, EIGF):
        return d["exposure_boost"], CONTRAST_FULCRUM, d["contrast_boost"]
    return d["exposure_boost"], 0.0, 1.0


def lut_gain(lum, lut):
    """apply_toneequalizer (LUT version): gain for luminance mask values."""
    e = np.clip(np.log2(np.asarray(lum, F32)), F32(MIN_EV), F32(MAX_EV)).astype(F32)
    idx = np.floor(((e - F32(MIN_EV)) * F32(LUT_RESOLUTION)).astype(F32).astype(np.float64) + 0.5).astype(np.int64)
    return lut[idx]


def ref_gain_cam(cam, p, chunk=512, sensor_size=None):
    """Per-pixel gain darktable's tone equalizer computes on camera RGB [3, H, W] (float32 [H, W]).
    sensor_size: (w, h) of darktable's pipe input (the raw buffer, frontend.develop meta["sensor_size"]); None =
    the image size (radius slightly too small for raws with a crop)."""
    d = commit(p)
    P = d["params"]
    if P.details in (AVG_EIGF, EIGF):
        raise NotImplementedError("EIGF modes are not ported")
    _, H, W = cam.shape
    eb, fu, cb = _mask_args(d)

    def lum_rows(r0, r1):
        return luminance_mask(np.asarray(cam[:, r0:r1], F32), P.method, eb, fu, cb)

    gain = np.empty((H, W), F32)
    if P.details == NONE:
        for r0 in range(0, H, chunk):
            gain[r0:r0 + chunk] = lut_gain(lum_rows(r0, min(r0 + chunk, H)), d["lut"])
        return gain
    r4 = ds_radius(window_radius(P, *(sensor_size or (W, H))))
    h4, w4 = int(H / 4.0), int(W / 4.0)
    yp, yn, dyn, dyp = bilinear_taps(H, h4)
    xp, xn, dxn, dxp = bilinear_taps(W, w4)
    ys = np.unique(np.concatenate([yp, yn]))
    rows = {}
    for y in ys:                                        # L only on the rows the downsampling reads
        rows[int(y)] = lum_rows(int(y), int(y) + 1)[0]
    Lp = np.stack([rows[int(y)] for y in yp])
    Ln = np.stack([rows[int(y)] for y in yn])
    ds = (dyp[:, None] * (Ln[:, xp] * dxn + Ln[:, xn] * dxp) + dyn[:, None] * (Lp[:, xp] * dxn + Lp[:, xn] * dxp))
    ab = guided_ab(ds.astype(F32), r4, d["feathering"], P.iterations, d["quantization"])
    for r0 in range(0, H, chunk):
        r1 = min(r0 + chunk, H)
        L = lum_rows(r0, r1)
        abf = interpolate_bilinear(ab, W, H, rows=slice(r0, r1))
        m = (L * abf[0] + abf[1]).astype(F32)
        if P.details == GUIDED:
            mask = np.maximum(m, F32(MIN_FLOAT))
        else:   # AVG_GUIDED: geometric mean with the input
            mask = np.sqrt(L * np.maximum(m, F32(MIN_FLOAT)))
        gain[r0:r1] = lut_gain(mask, d["lut"])
    return gain


def ref_toneequal_cam(cam, p, sensor_size=None):
    """darktable's tone equalizer on camera RGB [3, H, W] -> (out, gain)."""
    g = ref_gain_cam(cam, p, sensor_size=sensor_size)
    return (np.asarray(cam, F32) * g[None]).astype(F32), g


def ref_toneequal(rgb, p, cam_from_out, chunk=512, sensor_size=None):
    """Straight port on the front-end output: camera RGB reconstructed by cam_from_out (float32), darktable's
    gain, applied to rgb. Returns (out float32, gain)."""
    rgb = np.asarray(rgb)
    M = np.asarray(cam_from_out, np.float64).astype(F32)
    _, H, W = rgb.shape

    class _Cam:          # lazy camera-RGB view (rows on demand, keeps memory at one chunk)
        shape = rgb.shape

        def __getitem__(self, idx):
            _, rs = idx
            return np.tensordot(M, np.asarray(rgb[:, rs], F32), axes=([1], [0])).astype(F32)

    g = ref_gain_cam(_Cam(), p, chunk, sensor_size)
    out = np.empty(rgb.shape, F32)
    for r0 in range(0, H, chunk):
        out[:, r0:r0 + chunk] = np.asarray(rgb[:, r0:r0 + chunk], F32) * g[None, r0:r0 + chunk]
    return out, g


# ======================================================================== camera RGB <-> front-end output
def out_from_cam(p):
    """Linear part of colorin + channelmixerrgb (+ the 2nd CAT instance) as darktable applies it to the camera RGB
    toneequal sees: out = M @ cam. p: frontend.photo_params(...) (keys corr, cam_to_rec2020, cat_ratio,
    cat2_ratio when wb_xy was given)."""
    import frontend as fe
    Rin, Rout = fe.REC2020_IN.astype(np.float64), fe.REC2020_OUT.astype(np.float64)
    toL, fromL = fe.XYZ_to_CAT16.astype(np.float64), fe.CAT16_to_XYZ.astype(np.float64)

    def cat(ratio):
        return Rout @ fromL @ np.diag(np.asarray(ratio, np.float64)) @ toL @ Rin

    M = np.asarray(p["cam_to_rec2020"], np.float64) @ np.diag(np.asarray(p["corr"], np.float64))
    M = cat(p["cat_ratio"]) @ M
    if p.get("cat2_ratio") is not None:
        M = cat(p["cat2_ratio"]) @ M
    return M


def cam_from_out(p):
    """Inverse of out_from_cam: camera RGB (as toneequal sees it in darktable) from the front-end output."""
    return np.linalg.inv(out_from_cam(p))


def cam_from_out_raw(raw_path, ev=0.0, black=0.0, wb_xy=None):
    """cam_from_out for a RAW file without developing it (decodes the raw through frontend.load_raw: ~1 s; the
    pipeline should take it from the photo_params it already has)."""
    import frontend as fe
    r = fe.load_raw(raw_path)
    return cam_from_out(fe.photo_params(r, ev, black, wb_xy))


def gamut_effect(cam, g, p):
    """How far g * F(cam) (this port) is from F(g * cam) (darktable), F = colorin + channelmixerrgb (+ 2nd CAT)
    with gamut compression, float32 NumPy (frontend.cat16_chain with exact matrices). cam [3, ...]."""
    import frontend as fe
    B = NP(F32)
    M = (np.asarray(p["cam_to_rec2020"], np.float64) @ np.diag(np.asarray(p["corr"], np.float64))).astype(F32)

    def F(x):
        v = B.input(np.tensordot(M, np.asarray(x, F32), axes=([1], [0])))
        r = lambda q: B.input(np.asarray(q, F32).reshape(3, *([1] * (v.x.ndim - 1))))  # noqa: E731
        z = r(np.zeros(3))
        y = fe.cat16_chain(B, v, r(p["cat_ratio"]), z)
        if p.get("cat2_ratio") is not None:
            y = fe.cat16_chain(B, y, r(p["cat2_ratio"]), z)
        return y.x

    g = np.asarray(g, F32)
    return g[None] * F(cam), F(g[None] * np.asarray(cam, F32))


# ======================================================================== ANE program
S_NORM = 4.0        # the program carries n = S_NORM L (with eb = 1/4 the norm matrix is cam_from_out itself);
                    # (S_NORM eb cam)^2 is a normal fp16 number for 0.008 < cam < 256. Measured on 5253 (61 MP) vs the
                    # straight port, mean / p99 |dlog2 g|: S_NORM 16 4.6e-4 / 1.6e-3, 8 4.3e-4 / 1.5e-3,
                    # 4 4.1e-4 / 1.4e-3, 2^1.5 6.6e-4 / 2.0e-3
LN2 = math.log(2.0)


def _raw(B, op, x):
    """unary op without the DSL's guards (both backends)."""
    if B.is_np:
        f = {"sqrt": np.sqrt, "log": np.log, "exp2": np.exp2}[op]
        with np.errstate(divide="ignore", invalid="ignore"):
            return B._v(f(x.x))
    return B._un(op, x, f"epsilon = {B._c(0.0)}, " if op == "log" else "")


def _up4(B, x):
    """[C, h+1, w+1] -> [C, 4h, 4w]: darktable's interpolate_bilinear for an exact factor 4 (fine pixel j reads coarse
    j / 4: q = j // 4, q + 1 with weights 1 - (j % 4) / 4, (j % 4) / 4, top-left aligned). On the ANE MIL
    resize_bilinear(sampling_mode DEFAULT) maps output j to input j * n_in / n_out = j / 4 for n_out = 4 n_in:
    exactly this (within 1 fp16 ulp, measured), 7 ms per 61 MP cheaper than a 2x2 depthwise conv to 16 phases +
    pixel_shuffle (upsample_bilinear does not compile; UNALIGN_CORNERS is half-pixel centred)."""
    C, h1, w1 = x.shape
    if B.is_np:
        ip = lambda v, n: (lambda q, f: v.take(q, -1) * (1 - f) + v.take(np.minimum(q + 1, n - 1), -1) * f)  # noqa
        j = np.arange(4 * (w1 - 1))
        y = ip(x.x, w1)(j // 4, (j % 4) / 4.0)
        i = np.arange(4 * (h1 - 1))
        y = np.moveaxis(ip(np.moveaxis(y, 1, 2), h1)(i // 4, (i % 4) / 4.0), 2, 1)
        return B._v(y)
    f = B.fn
    y = f.op([1, C, 4 * h1, 4 * w1], f"resize_bilinear(sampling_mode = {f.strc('DEFAULT')}, "
             f"target_size_height = {f.int1(4 * h1)}, target_size_width = {f.int1(4 * w1)}, x = {x.x})")
    return B.crop(V(B, y, (C, 4 * h1, 4 * w1)), 0, 0, 4 * (h1 - 1), 4 * (w1 - 1))


# z_par layout (per-photo values only; the 3x3 matrix and the 8 factors are used as runtime 1x1-conv weights)
P_M = 0          # 9: Mn = S_NORM eb cb cam_from_out, row-major [3 out, 3 in], fp16 part (||Mn rgb|| = S_NORM L)
P_MLO = 9        # 9: Mn - fp16(Mn)
P_F = 18         # 8: RBF factors, fp16 part
P_FLO = 26       # 8: factors - fp16(factors)
P_OFF = 34       # 1: S_NORM fulcrum (1 - cb)  (contrast boost offset; 0 for the skill)
NPAR = 35
_PAR_CHUNKS = [9, 9, 8, 8, 1]


def _dconv(B, x, wv, cout):
    """1x1 conv of x [cin, ...] with runtime weights wv (a z_par chunk [cout * cin, 1, 1], row-major [cout, cin]).
    The ANE compiles conv weights that are tensors (measured: exact sum of products, one rounding): per-photo
    matrices cost a conv instead of cout * cin elementwise ops."""
    cin = x.shape[0]
    if B.is_np:
        return B._v(np.tensordot(wv.x.reshape(cout, cin), x.x, axes=([1], [0])))
    f = B.fn
    w = f.op([cout, cin, 1, 1], f"reshape(shape = {f.ints([cout, cin, 1, 1])}, x = {wv.x})")
    y = f.op([1, cout, *x.shape[1:]],
             f"conv(dilations = {f.ints([1, 1])}, groups = {f.int1(1)}, pad = {f.ints([0, 0, 0, 0])}, "
             f"pad_type = {f.strc('custom')}, strides = {f.ints([1, 1])}, weight = {w}, x = {x.x})")
    return V(B, y, (cout, *x.shape[1:]))


def gain_dsl(B, n, ab, f_hi, f_lo, sigma=math.sqrt(2.0), s_norm=None, off=None):
    """The per-pixel tone equalizer gain as a DSL function (usable inside any tile program, e.g. the front end's,
    to apply the gain on camera RGB before channelmixerrgb exactly as darktable does):
      n       [1, T, T]  s_norm * eb * cb * ||cam||_2  (s_norm L before the contrast offset)
      ab      [2, T/4 + 1, T/4 + 1]  (a, s_norm b) on the 1/4 grid (ToneEqualizer.coarse_ab), window origin at the
              tile origin / 4 (tiles at multiples of 4)
      f_hi, f_lo  z_par chunks [8, 1, 1]: RBF factors, fp16 part and remainder (ane_par)
      off     z_par chunk [1, 1, 1] (s_norm fulcrum (1 - cb)) or None for contrast boost 1
    Returns the gain [1, T, T] in [0.25, 4]."""
    s_norm = S_NORM if s_norm is None else s_norm
    sk = math.sqrt(math.log2(math.e) / (2.0 * sigma * sigma))   # g_i = 2^(-u_i^2), u_i = (e - c_i) sk
    t_lo, t_hi = math.log(s_norm * 2.0 ** MIN_EV), math.log(s_norm * 2.0 ** MAX_EV)
    wu = np.full((PIXEL_CHAN, 1), sk / LN2)
    bu = -(math.log2(s_norm) + CENTERS_OPS.astype(np.float64)) * sk
    if off is not None:
        n = n + off
    a, bs = B.split(_up4(B, ab))                                 # upsampled a, s_norm b
    m = B.maximum(a * n + bs, s_norm * 2.0 ** -10)              # s_norm mask (floor below the -8 EV clamp: no log 0)
    t = B.clip(_raw(B, "log", m), t_lo, t_hi)                    # ln(s_norm mask); the clamp = e in [-8, 0]
    u = B.mat(t, wu, bias=bu)                                     # [8] (a 16-channel conv to [u, -u] spills: 2x)
    gs = _raw(B, "exp2", (u * u) * -1.0)                          # 8 gaussians exp(-(e - c_i)^2 / (2 sigma^2))
    S = _dconv(B, gs, f_hi, 1) + _dconv(B, gs, f_lo, 1)
    return B.clip(S, 0.25, 4.0)


def make_apply_fn(sigma, contrast=False, s_norm=None):
    """Per-pixel program on a sub-tile: (rgb [3, T, T], ab [2, T/4+1, T/4+1], z_par) -> rgb * gain [3, T, T].
    Measured per 61 MP (M4, 512^2 super-tiles of 4 x 256^2): I/O floor (read 3 + write 3 planes) 28 ms, camera norm
    +22, upsampling +9, gaussians +22, the rest ~15: ~95 ms of ANE time."""
    s_norm = S_NORM if s_norm is None else s_norm

    def fn(B, ins, par):
        rgb, ab = ins
        m_hi, m_lo, f_hi, f_lo, off = B.chunks(par, _PAR_CHUNKS)
        c = _dconv(B, rgb, m_hi, 3) + _dconv(B, rgb, m_lo, 3)   # s_norm eb cb cam  [3]
        n = _raw(B, "sqrt", B.mat(c * c, np.ones((1, 3))))       # s_norm L (before the contrast offset)
        return [rgb * gain_dsl(B, n, ab, f_hi, f_lo, sigma, s_norm, off if contrast else None)]

    return fn


def ane_par(p, cam_from_out_m, contrast=False, s_norm=None):
    """z_par for one photo: per-photo values only (norm matrix, RBF factors, contrast offset)."""
    d = commit(p)
    eb, fu, cb = _mask_args(d)
    if not contrast and abs(cb - 1.0) > 1e-7:
        raise ValueError("contrast boost needs the contrast program variant")
    s_norm = S_NORM if s_norm is None else s_norm
    M = np.asarray(cam_from_out_m, np.float64) * (s_norm * eb * cb)
    par = np.zeros(NPAR, np.float64)
    for (a, b), v in (((P_M, P_MLO), M.ravel()), ((P_F, P_FLO), d["factors"].astype(np.float64))):
        hi = v.astype(np.float16).astype(np.float64)
        par[a:a + v.size] = hi
        par[b:b + v.size] = v - hi
    par[P_OFF] = s_norm * fu * (1.0 - cb)
    return par


class ToneEqualizer:
    """Tone equalizer for the front-end output on the CPU (statistics) + ANE (per pixel).
      sigma     curve smoothing (compile-time; the skill uses sqrt 2)
      tile      sub-tile edge inside the program (multiple of 4), k: sub-tiles per program side (super-tile k*tile)
      workers   ANE program instances / threads (61 MP, loaded machine: ANE stage min / median 170 / 204 ms with 3,
                128 / 191 with 4, 106 / 151 with 5: the tile copies in and out are CPU-bound; tile 512, k 1-4 no better)"""

    def __init__(self, sigma=math.sqrt(2.0), tile=256, k=2, workers=4, contrast=False, s_norm=S_NORM):
        from localcontrast import TileProg, _super
        assert tile % 4 == 0
        self.sigma, self.T, self.k, self.workers, self.contrast = float(sigma), tile, k, workers, contrast
        self.s_norm = float(s_norm)
        fn = make_apply_fn(self.sigma, contrast, self.s_norm)
        S = k * tile
        self.S = S
        tag = f"s{self.sigma:.6g}_n{self.s_norm:.4g}_T{tile}_k{k}{'_c' if contrast else ''}"
        self.prog = TileProg(f"te_apply_{tag}", _super(fn, tile, k, [(1, 0), (0.25, 1)]),
                             [(3, S, S), (2, S // 4 + 1, S // 4 + 1)], npar=NPAR)
        self.timing = {}

    def build(self):
        t0 = time.time()
        self.prog.build(self.workers)
        self.timing["build"] = time.time() - t0
        return self

    # ---------------------------------------------------------------- CPU statistics
    def coarse_ab(self, rgb, p, M, sensor_size=None):
        """(a, S_NORM b) on the 1/4 grid from the front-end output (float32 [2, h4, w4])."""
        t_s = time.time()
        d = commit(p)
        P = d["params"]
        eb, fu, cb = _mask_args(d)
        _, H, W = rgb.shape
        h4, w4 = int(H / 4.0), int(W / 4.0)
        yp, yn, dyn, dyp = bilinear_taps(H, h4)
        xp, xn, dxn, dxp = bilinear_taps(W, w4)
        Mf = np.asarray(M, np.float64).astype(F32)

        def lum_at(ys, xs):
            if np.array_equal(ys, 4 * np.arange(h4)) and np.array_equal(xs, 4 * np.arange(w4)):
                px = rgb[:, 0:4 * h4:4, 0:4 * w4:4]                           # strided view, no gather
            else:
                px = rgb[:, ys[:, None], xs[None, :]]                          # [3, h4, w4] gathered
            if P.method == NORM_2:                                             # ||M x|| = ||R x||, R triangular
                _, R = np.linalg.qr(np.asarray(M, np.float64))
                R = R.astype(F32)
                r, g, b = (np.asarray(px[c], F32) for c in range(3))
                c0 = R[0, 0] * r + R[0, 1] * g + R[0, 2] * b
                c1 = R[1, 1] * g + R[1, 2] * b
                c2 = R[2, 2] * b
                lum = F32(eb) * np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
                return np.maximum((lum - F32(fu)) * F32(cb) + F32(fu), F32(MIN_FLOAT))
            return luminance_mask(np.tensordot(Mf, np.asarray(px, F32), axes=([1], [0])), P.method, eb, fu, cb)

        # for an exact factor 4 darktable samples x_in = float32(j / w4) * W = 4j up to float rounding (up to ~4e-4 px
        # at 61 MP): the neighbour's weight is <= 1e-3, i.e. a change <= 1e-3 |L(4j +- 1) - L(4j)| of one sample
        # before 240 x 240 box means. Read only the dominant sample then (strided view, ~10 ms instead of 4 gathers).
        near = lambda w: np.all(np.minimum(np.abs(w), np.abs(1 - w)) < 2e-3)  # noqa: E731
        if near(dyn) and near(dxn):
            ys = np.where(dyn > 0.5, yp, yn)
            xs = np.where(dxn > 0.5, xp, xn)
            ds = lum_at(ys, xs)
        else:  # (not an exact factor 4: never for the ANE path, kept for completeness)
            ds = (dyp[:, None] * (lum_at(yn, xp) * dxn + lum_at(yn, xn) * dxp)
                  + dyn[:, None] * (lum_at(yp, xp) * dxn + lum_at(yp, xn) * dxp)).astype(F32)
        r4 = ds_radius(window_radius(P, *(sensor_size or (W, H))))
        self.timing["cpu_sample"] = time.time() - t_s
        t_s = time.time()
        ab = guided_ab(ds, r4, d["feathering"], P.iterations, d["quantization"])
        self.timing["cpu_guided"] = time.time() - t_s
        ab[1] *= F32(self.s_norm)
        return ab

    # ---------------------------------------------------------------- main
    def __call__(self, rgb, p=1.0, cam_from_out_m=None, backend="ane", out=None, sensor_size=None):
        """rgb [3, H, W] front-end output; p TEParams / weight; cam_from_out_m 3x3; sensor_size (w, h) of the raw
        buffer darktable's pipe starts from (frontend.develop meta["sensor_size"]: sets the window radius)."""
        rgb = np.asarray(rgb)
        assert rgb.ndim == 3 and rgb.shape[0] == 3
        P = _as_params(p)
        if P.details not in (NONE, GUIDED) or P.method != NORM_2 or P.quantization != 0.0:
            raise NotImplementedError("ANE path: details none/guided, euclidean norm, no quantization "
                                      "(use ref_toneequal)")
        if abs(P.smoothing - self.sigma) > 1e-6:
            raise ValueError(f"program compiled for smoothing {self.sigma}, params have {P.smoothing}")
        if cam_from_out_m is None:
            raise ValueError("cam_from_out matrix required")
        _, H, W = rgb.shape
        tm = self.timing
        t_all = time.time()
        t0 = time.time()
        if P.details == GUIDED:
            if H % 4 or W % 4:
                raise NotImplementedError("image sides must be multiples of 4 (exact x4 bilinear phases)")
            ab = self.coarse_ab(rgb, P, cam_from_out_m, sensor_size)
        else:                                    # no guided filter: mask = L  (a = 1, b = 0)
            ab = np.zeros((2, H // 4, W // 4), F32)
            ab[0] = 1.0
        tm["cpu_stats"] = time.time() - t0
        par = ane_par(P, cam_from_out_m, self.contrast, self.s_norm)
        dt = F32 if backend == "np" else np.float16
        ab = ab.astype(dt)
        if out is None:
            out = np.empty((3, H, W), dt)
        if backend != "np":
            self.build()
        S = self.S
        tiles = [(y, x) for y in range(0, H, S) for x in range(0, W, S)]
        t0 = time.time()
        prog = self.prog

        def win(y, x):
            return [(rgb, y, x), (ab, y // 4, x // 4)]

        if backend == "np":
            for y, x in tiles:
                o = prog.ref_windows(win(y, x), par)[0]
                _put(out, y, x, o)
        else:
            prog.set_par(par)
            nw = min(self.workers, len(tiles))

            def worker(i):
                for j in range(i, len(tiles), nw):
                    y, x = tiles[j]
                    o = prog.run(i, win(y, x))[0]
                    _put(out, y, x, o)

            with ThreadPoolExecutor(nw) as ex:
                list(ex.map(worker, range(nw)))
        tm["ane_tiles"] = time.time() - t0
        tm["total"] = time.time() - t_all
        return out


def _put(dst, r0, c0, src):
    _, n, m = dst.shape
    _, h, w = src.shape
    h, w = min(h, n - r0), min(w, m - c0)
    dst[:, r0:r0 + h, c0:c0 + w] = src[:, :h, :w]


_shared = {}
_shared_lock = threading.Lock()


def toneequal(rgb, weight, cam_from_out_m, sensor_size=None, backend="ane", out=None):
    """The skill's sign recovery (fuji_look.p_toneequal(weight)) on the front-end output rgb [3, H, W] (linear
    Rec.2020, float16) with the camera-RGB reconstruction matrix cam_from_out_m (see cam_from_out).
    sensor_size: frontend.develop meta["sensor_size"] (darktable sizes the window from the raw buffer)."""
    p = _as_params(weight)
    key = round(p.smoothing, 6)
    with _shared_lock:
        if key not in _shared:
            _shared[key] = (ToneEqualizer(sigma=p.smoothing), threading.Lock())
        te, lock = _shared[key]
    with lock:                     # one compiled instance set (IOSurfaces): one image at a time
        return te(rgb, p, cam_from_out_m, backend, out, sensor_size)
