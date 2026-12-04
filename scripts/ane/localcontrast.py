"""darktable 5.6.2 "local contrast" (src/iop/bilat.c, local laplacian mode) on the Apple Neural Engine.

API
    lc = LocalContrast()                          # sigma (midtone) / shadows / highlights are compile-time
    out = lc(rgb, detail=0.35)                    # rgb: [3, H, W] float16/float32 linear Rec.2020 -> same
    out = lc(rgb, detail, backend="np")           # same tiling / same DSL code, NumPy float32 (reference)
    local_contrast(rgb, detail)                   # module-level convenience (shared LocalContrast instance)
    ref_local_contrast(rgb, detail)               # independent straight port of darktable (full padded grid)

The street look packs bilat params (mode=1, sigma_r=0.5, sigma_s=0.5, detail, midtone=0.5)
(fuji_look.p_bilat); bilat.c passes them as local_laplacian(sigma=midtone, shadows=sigma_s,
highlights=sigma_r, clarity=detail). `detail` is a per-photo value and travels in z_par, so one compiled
program set serves every photo; sigma / shadows / highlights are fixed by the look and baked in.

Algorithm (src/common/locallaplacian.c, export path b = NULL). darktable:
    L = Lab(rgb).L / 100, padded by S = 2^last on every side (replication), last = floor(log2 min(H, W)) - 1;
    v_l = gaussian pyramid (gauss_reduce: 1 4 6 4 1 / 16 at even pixels, 1-px replicated border);
    buf_k = pyramid of curve(L, gamma_k), gamma_k = (k + .5) / 6;  output[last] = v_last;
    output[l] = U(output[l+1]) + sum_k w_k(v_l) (buf_k[l] - U(buf_k[l+1]))   (U = ll_expand_gaussian, x4);
    w_k = linear interpolation weights of v_l between the gammas;  L' = 100 output[0], a, b kept.
Exact rewrite used here (better in fp16, all quantities small):
    d_k[l] = R^l(curve_k(L) - L),  delta[l] = output[l] - v_l:
    delta[last] = 0,  delta[l] = U(delta[l+1]) + dlap[l],  dlap[l] = sum_k w_k(v_l) (d_k[l] - U(d_k[l+1])),
    L' = L + 100 delta[0]  ->  new Lab -> rgb, written as rgb + M^-1 (XYZ(L', a, b) - XYZ(L, a, b)).

Geometry (why no seams and no 2^last padding). The buffers that get pyramided (L and the curves of L)
are edge-replicated beyond the image, so at every level they are constant more than 2 px outside the
image ("deep padding": u <= -2 and u >= c_l with c_0 = n - 1, c_{l+1} = ceil((c_l + 2) / 2), u = image
coordinate at level l). Each level is stored on A_l = [-2, c_l] only (n_l = c_l + 3 samples per axis);
edge-clamped reads of A_l reproduce darktable's padded pyramid exactly. The output recursion (delta) is
not constant in the padding, but the image needs delta[l] only on u >= -2 and u <= c_l, which A_l
covers, so it is exact as well. Levels 0 .. cpu_level-1 run on the ANE in fixed-size tiles with a 4-px
halo (every input a tile needs is read from the complete level below, so tiles never see a seam);
levels >= cpu_level (<= 140 k px at 61 MP) run on the CPU in float32 on darktable's full padded grid,
including its boundary clamps, which matter only there. The hand-off level is capped at last - 2: from
there on darktable's fill_boundary1 copies a non-deep pixel into the outermost one (padding <= 2 px).

ANE programs (one compiled set for all photos; 4 programs, `workers` loaded instances of each). Each is
built from a sub-tile graph of edge T (default 256) repeated K x K times inside one program ("super-tile",
K = k_fine = 4 at level 0, k_coarse = 2 above), S = K T:
    lc_a0   rgb [3, S+8, S+8]                 -> dlap0 [1, S, S], next [7, S/2, S/2]   level 0
    lc_al   (d_0..5, v) [7, S+8, S+8]         -> dlap  [1, S, S], next [7, S/2, S/2]   levels 1..
    lc_as   delta_{l+1} [1, S/2+2, S/2+2], dlap_l [1, S, S] -> delta_l [1, S, S]       collapse
    lc_fin  rgb [3, S, S], delta_1 [1, S/2+2, S/2+2], dlap0 [1, S, S] -> rgb' [3, S, S] level 0 + colour
Why: a 7-channel 512^2 tile spills the ANE's on-chip memory (2x slower per op), 256^2 sub-graphs stay
resident; one call per S^2 cuts the ~0.09 ms dispatch overhead and the Python work 16x, and 2-4 threads
submitting to their own instances hide the rest. Tile windows (edge-clamped) are copied straight into
the input IOSurfaces (no temporaries).
61 MP (M4, `tests/test_localcontrast.py bench` / `full`): ANE eval 455 ms serial (lc_a0 281, lc_fin 108,
lc_al 57, lc_as 9), ~490-530 ms wall end to end with 4 workers (level 0 ~265, final ~105-150, levels 1-4
~70, CPU levels 5-11 ~40, collapse ~17). darktable-cli (CPU, 10 cores): 4.26 s for this module.
The level-0 remap (6 gamma channels x ~10 elementwise ops for curve + dt_fast_expf) dominates.

Primitives built here from DSL ones (dsl.py untouched): channel concat (NP.concat broadcasts to the first
input's shape), H/W concat for the super-tiles, raw exp2 without the DSL's overflow clamp, the 5-tap reduce
(depthwise stride-2 conv) and darktable's expand (4-phase 3x3 depthwise conv + pixel_shuffle).
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsl import MILB, NP, V  # noqa: E402

F32 = np.float32
NUM_GAMMA = 6
GAMMA = ((np.arange(NUM_GAMMA, dtype=F32) + F32(0.5)) / F32(NUM_GAMMA)).astype(F32)  # (k + .5f) / 6
LAB_EPS = 216.0 / 24389.0
LAB_KAPPA = 24389.0 / 27.0
FINV_EPS = 6.0 / 29.0                       # lab_f_inv threshold (= cbrt(LAB_EPS))
D50 = np.array([0.9642, 1.0, 0.8249])
FEXP_SLOPE = 11401300.0 / 8388608.0         # dt_fast_expf: 2^y-ish with y = x * (0x402DF854 - 0x3f800000) / 2^23
HALO = 4                                    # fine-level halo of the analysis programs
PAD = 2                                     # A_l starts 2 px before the image at every level


# ======================================================================== working profile
def _rec2020_profile():
    """linear Rec.2020 -> XYZ D50 (lcms2 / darktable: primaries + Bradford), as fujiane/params.py."""
    try:
        import params as P
        return P.WORK["matrix_in"], P.WORK["matrix_out"]
    except Exception:  # standalone use
        r, g, b, wxy = (0.708, 0.292), (0.170, 0.797), (0.131, 0.046), (0.31271, 0.32902)
        Pm = np.array([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [1 - sum(r), 1 - sum(g), 1 - sum(b)]])
        W = np.array([wxy[0] / wxy[1], 1.0, (1 - wxy[0] - wxy[1]) / wxy[1]])
        M = Pm * np.linalg.solve(Pm, W)[None, :]
        brad = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
        A = np.linalg.inv(brad) @ np.diag((brad @ D50) / (brad @ W)) @ brad
        return (A @ M).astype(F32).astype(np.float64), np.linalg.inv(A @ M).astype(F32).astype(np.float64)


M_IN, M_OUT = _rec2020_profile()
M_IN_N = np.diag(1.0 / D50) @ M_IN          # rgb -> (X/Xn, Y, Z/Zn)
M_OUT_N = M_OUT @ np.diag(D50)              # (X/Xn, Y, Z/Zn) -> rgb


# ======================================================================== darktable reference (NumPy fp32)
def rgb_to_lab(rgb):
    """[3, H, W] linear Rec.2020 -> Lab D50 (darktable dt_XYZ_to_Lab, float32)."""
    x = np.tensordot(M_IN_N.astype(F32), np.asarray(rgb, F32), axes=([1], [0]))
    f = np.where(x > LAB_EPS, np.cbrt(np.maximum(x, 0)), (F32(LAB_KAPPA) * x + 16) / 116).astype(F32)
    return np.stack([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])]).astype(F32)


def lab_to_rgb(lab):
    lab = np.asarray(lab, F32)
    fy = (lab[0] + 16) / 116
    f = np.stack([fy + lab[1] / 500, fy, fy - lab[2] / 200])
    xyz = np.where(f > FINV_EPS, f * f * f, (116 * f - 16) / F32(LAB_KAPPA)).astype(F32)
    return np.tensordot(M_OUT_N.astype(F32), xyz, axes=([1], [0])).astype(F32)


def dt_fast_expf(x):
    """darktable dt_fast_expf (bit trick), exact emulation."""
    k0 = F32(1065353216.0) + np.asarray(x, F32) * F32(11401300.0)
    return np.maximum(k0, 0).astype(np.int32).view(F32)


def dt_curve(x, g, sigma, shadows, highlights, clarity):
    """locallaplacian.c curve_scalar, vectorised (float32)."""
    x = np.asarray(x, F32)
    g, sigma, shadows, highlights, clarity = (F32(v) for v in (g, sigma, shadows, highlights, clarity))
    c = x - g
    t = np.clip(np.abs(c) / (F32(2) * sigma), 0, 1).astype(F32)
    t2, mt = t * t, F32(1) - t
    val = np.where(c > 0, g + sigma * F32(2) * mt * t + t2 * (sigma + sigma * shadows),
                   g - sigma * F32(2) * mt * t + t2 * (-sigma - sigma * highlights))
    val = np.where(c > 2 * sigma, g + sigma + shadows * (c - sigma), val)
    val = np.where(c < -2 * sigma, g - sigma + highlights * (c + sigma), val)
    val = val + clarity * c * dt_fast_expf(-c * c / (F32(2) * sigma * sigma / F32(3)))
    return val.astype(F32)


def dl(size, level):
    for _ in range(level):
        size = (size - 1) // 2 + 1
    return size


def num_levels(H, W):
    return min(30, int(math.floor(math.log2(min(H, W)))))


def gauss_reduce(f):
    """locallaplacian.c gauss_reduce on [..., h, w] (float32): 1 4 6 4 1 at even pixels, fill_boundary1."""
    f = np.asarray(f, F32)
    h, w = f.shape[-2:]
    ch, cw = (h - 1) // 2 + 1, (w - 1) // 2 + 1
    n, m = ch - 2, cw - 2
    r = [f[..., a:a + 2 * n - 1:2, :] for a in range(5)]
    v = (r[0] + r[4]) + F32(4) * (r[1] + r[2] + r[3]) + F32(2) * r[2]
    c = [v[..., :, a:a + 2 * m - 1:2] for a in range(5)]
    out = np.empty(f.shape[:-2] + (ch, cw), F32)
    out[..., 1:-1, 1:-1] = ((c[0] + c[4]) + F32(4) * (c[1] + c[3]) + F32(6) * c[2]) / F32(256)
    out[..., 1:-1, 0] = out[..., 1:-1, 1]
    out[..., 1:-1, -1] = out[..., 1:-1, -2]
    out[..., 0, :] = out[..., 1, :]
    out[..., -1, :] = out[..., -2, :]
    return out


def _expand_axis(c, n_fine, axis):
    imax = ((n_fine - 1) & ~1) - 1
    i = np.clip(np.arange(n_fine), 1, imax)
    cx = i // 2
    cm, c0, cp = (np.take(c, cx + o, axis=axis) for o in (-1, 0, 1))
    shape = [1] * c.ndim
    shape[axis] = n_fine
    even = (i % 2 == 0).reshape(shape)
    return np.where(even, (cm + F32(6) * c0 + cp) / F32(8), (c0 + cp) / F32(2)).astype(F32)


def gauss_expand(c, ph, pw):
    """ll_expand_gaussian (x4) at every fine pixel of a (ph, pw) level with darktable's border clamp."""
    return _expand_axis(_expand_axis(np.asarray(c, F32), ph, c.ndim - 2), pw, c.ndim - 1)


def gamma_weights(v):
    """[6, ...] linear-interpolation weights of darktable's assemble loop (hi / lo / a)."""
    v = np.asarray(v, F32)
    hi = np.ones(v.shape, np.int64)
    for k in range(1, NUM_GAMMA - 1):
        hi += (GAMMA[k] <= v)
    lo = hi - 1
    a = np.clip((v - GAMMA[lo]) / (GAMMA[hi] - GAMMA[lo]), 0, 1).astype(F32)
    k = np.arange(NUM_GAMMA).reshape((-1,) + (1,) * v.ndim)
    return np.where(k == lo, 1 - a, 0).astype(F32) + np.where(k == hi, a, 0).astype(F32)


def ref_local_laplacian(L, sigma=0.5, shadows=0.5, highlights=0.5, clarity=0.35):
    """Straight port of local_laplacian_internal (export path) on Lab L [H, W] (0..100) -> new L.
    Runs on the full 2^last padded grid: memory ~ 60 bytes per padded pixel (use crops)."""
    H, W = L.shape
    nl = num_levels(H, W)
    last = nl - 1
    S = 1 << last
    pad0 = np.pad(np.asarray(L, F32) * F32(0.01), S, mode="edge")
    padded = [pad0]
    for _ in range(1, last):
        padded.append(gauss_reduce(padded[-1]))
    out = gauss_reduce(padded[last - 1])
    buf = [[dt_curve(pad0, g, sigma, shadows, highlights, clarity)] for g in GAMMA]
    for k in range(NUM_GAMMA):
        for _ in range(1, last + 1):
            buf[k].append(gauss_reduce(buf[k][-1]))
    for l in range(last - 1, -1, -1):
        ph, pw = padded[l].shape
        out = gauss_expand(out, ph, pw)
        w = gamma_weights(padded[l])
        for k in range(NUM_GAMMA):
            out += w[k] * (buf[k][l] - gauss_expand(buf[k][l + 1], ph, pw))
        for k in range(NUM_GAMMA):
            buf[k][l + 1] = None
    return (F32(100) * out[S:S + H, S:S + W]).astype(F32)


def ref_local_contrast(rgb, detail=0.35, sigma=0.5, shadows=0.5, highlights=0.5):
    """darktable bilat (local laplacian) on linear Rec.2020 [3, H, W]: Lab -> local laplacian on L -> rgb."""
    lab = rgb_to_lab(rgb)
    lab[0] = ref_local_laplacian(lab[0], sigma, shadows, highlights, detail)
    return lab_to_rgb(lab)


# ======================================================================== DSL helpers (both backends)
def _cat(B, vs):
    """channel concat (dsl NP.concat broadcasts every input to the first one's shape: wrong for [6] + [1])."""
    if B.is_np:
        return B._v(np.concatenate([v.x for v in vs], 0))
    return B.concat(vs)


def _exp2(B, x):
    """2^x without the DSL's overflow clamp (x <= 0 here)."""
    if B.is_np:
        return B._v(np.exp2(x.x))
    return B._un("exp2", x)


_K5 = np.array([1, 4, 6, 4, 1], np.float64) / 16
_KE = np.array([[1, 6, 1], [0, 4, 4]], np.float64) / 8      # expand taps, even / odd phase (x2 each axis)


def _reduce(B, x):
    """gauss_reduce: [C, h, w] -> [C, (h-5)//2+1, ...]; output q centred on input 2q + 2."""
    C = x.shape[0]
    W = np.zeros((C, 1, 5, 5))
    W[:, 0] = np.outer(_K5, _K5)
    return B.conv(x, W, stride=(2, 2), groups=C)


def _expand(B, x):
    """ll_expand_gaussian x4: coarse [C, n+2, m+2] -> fine [C, 2n, 2m]. Fine pixel i uses coarse taps
    i//2 + (0, 1, 2) (even i: 1 6 1 / 8; odd i: 0 4 4 / 8), i.e. coarse index 0 is one pixel before
    the fine tile's first coarse centre."""
    C = x.shape[0]
    W = np.zeros((4 * C, 1, 3, 3))
    for c in range(C):
        for i in range(2):
            for j in range(2):
                W[4 * c + 2 * i + j, 0] = np.outer(_KE[i], _KE[j])
    return B.pixel_shuffle(B.conv(x, W, groups=C), 2)


def _lab_L01(B, rgb):
    """L / 100 of darktable's Lab (D50) from linear Rec.2020 [3, ...] -> [1, ...]."""
    Y = B.mat(rgb, M_IN_N[1:2])
    cub = B.pow(B.maximum(Y, LAB_EPS), 1.0 / 3.0)
    f = B.where_gt(Y, LAB_EPS, cub, Y * (LAB_KAPPA / 116.0) + 16.0 / 116.0)
    return f * 1.16 - 0.16


def _hat7(B, Z, src_ch):
    """darktable's gamma interpolation weights w_k(v), v = channel src_ch of Z -> [7] (w_6 = 0).
    darktable clamps a to [0, 1] = clamps v to [gamma_0, gamma_5]; then w_k = relu(1 - 6 |v - gamma_k|)."""
    sel = np.zeros((1, Z.shape[0]))
    sel[0, src_ch] = 1.0
    v = B.clip(B.mat(Z, sel), float(GAMMA[0]), float(GAMMA[-1]))
    q = B.mat(v, np.ones((7, 1)), -np.concatenate([GAMMA.astype(np.float64), [10.0]]))
    return B.relu(1.0 - B.abs(q) * float(NUM_GAMMA))


class _Curve:
    """Remap deltas phi_k(L) = curve(L, gamma_k) - L for the 6 gammas, darktable's curve_scalar incl.
    the dt_fast_expf bit trick: fexp(x) = 2^floor(y) (1 + frac(y)), y = 1.35914 x."""

    def __init__(self, sigma=0.5, shadows=0.5, highlights=0.5):
        self.sigma, self.shadows, self.highlights = float(sigma), float(shadows), float(highlights)
        self.fast = 2 * self.sigma >= GAMMA[-1] - GAMMA[0]      # clamp L instead of the |c| > 2 sigma branches

    def __call__(self, B, L, D):
        """L [1, ...] (L/100), D [1, 1, 1] (detail) -> [6, ...]."""
        s, sh, hi = self.sigma, self.shadows, self.highlights
        if self.fast:
            # |L - gamma_k| <= 2 sigma for all k: no linear branches (L outside [-1/12, 13/12] saturates)
            L = B.clip(L, float(GAMMA[-1]) - 2 * s, float(GAMMA[0]) + 2 * s)
        c = B.mat(L, np.ones((NUM_GAMMA, 1)), -GAMMA.astype(np.float64))
        if self.fast and sh == hi:
            a = B.abs(c)
            base = (c * a) * ((sh - 1) / (4 * s))
            c2 = a * a
        else:
            cm = B.clip(c, -2 * s, 2 * s) if not self.fast else c
            rp, rn = B.relu(cm), B.relu(-cm)
            base = (rp * rp) * ((sh - 1) / (4 * s)) - (rn * rn) * ((hi - 1) / (4 * s))
            if not self.fast:   # linear continuation beyond |c| = 2 sigma: (q - 1)(c - c_m)
                ex = c - cm
                base = base + B.relu(ex) * (sh - 1) - B.relu(-ex) * (hi - 1)
            c2 = c * c
        y = c2 * (-FEXP_SLOPE * 3.0 / (2 * s * s))
        fl = B.floor(y)
        E = _exp2(B, fl) * ((y - fl) + 1.0)
        return base + (c * E) * D


# ======================================================================== tile programs
def _analysis(B, Z, T, wsrc):
    """Z [7, T+8, T+8] = (d_0..5, v) at fine-tile rows y0-4 .. y0+T+3 -> [dlap [1, T, T], next [7, T/2, T/2]]."""
    Rz = _reduce(B, Z)                                         # [7, T/2+2, T/2+2], coarse rows from y0/2
    nxt = B.crop(Rz, 0, 0, T // 2, T // 2)
    Ud = _expand(B, Rz)                                        # [7, T, T] (channel 6 = U(R v), unused)
    Zc = B.crop(Z, HALO, HALO, T, T)
    w = _hat7(B, Zc, wsrc)                                     # w_6 = 0
    dl = B.mat(w * (Zc - Ud), np.ones((1, 7)))
    return [dl, nxt]


def make_fns(curve, T):
    def fn_a0(B, ins, par):
        rgb = ins[0]
        D = par
        L = _lab_L01(B, rgb)
        Z = _cat(B, [curve(B, L, D), L])                     # (phi_0..5, v_0 = L)
        return _analysis(B, Z, T, 6)

    def fn_al(B, ins, par):
        return _analysis(B, ins[0], T, 6)

    def fn_as(B, ins, par):
        Dn, dlp = ins
        return [_expand(B, Dn) + dlp]

    def fn_fin(B, ins, par):
        rgb, Dn, dlp = ins
        d = (_expand(B, Dn) + dlp) * (100.0 / 116.0)          # change of f_y (= of f_x, f_z)
        x = B.mat(rgb, M_IN_N)
        f = B.where_gt(x, LAB_EPS, B.pow(B.maximum(x, LAB_EPS), 1.0 / 3.0),
                       x * (LAB_KAPPA / 116.0) + 16.0 / 116.0)
        # exact lab_f_inv(f + d) - lab_f_inv(f) for both branches, written with small quantities only
        t0 = B.maximum(f, FINV_EPS)
        t1 = B.maximum(f + d, FINV_EPS)
        e = t1 - t0
        e3 = 3.0 * FINV_EPS * FINV_EPS
        dxyz = e * ((t0 * t1) * 3.0 + e * e - e3) + d * e3
        return [rgb + B.mat(dxyz, M_OUT_N)]

    return fn_a0, fn_al, fn_as, fn_fin


def _cat_hw(B, vs, axis):
    """concat along H (axis 1) or W (axis 2) of [C, H, W] values."""
    if B.is_np:
        return B._v(np.concatenate([v.x for v in vs], axis))
    shape = list(vs[0].shape)
    shape[axis] = sum(v.shape[axis] for v in vs)
    return V(B, B.fn.concat([v.x for v in vs], axis + 1, [1, *shape]), shape)


def _super(fn, T, K, specs):
    """K x K sub-tiles of edge T inside one program. specs[i] = (scale, extra) of input i: sub-tile (a, b)
    reads rows a*T*scale .. + T*scale + extra. Outputs are concatenated back (sub-tile outputs are T*s).
    Each sub-graph is small enough to stay in the ANE's on-chip memory (one 512^2 tile of 7 channels
    spills to DRAM and is 2x slower), while Python and the per-eval dispatch see K^2 fewer tiles."""
    if K == 1:
        return fn

    def f(B, ins, par):
        rows = []
        for a in range(K):
            cols = []
            for b in range(K):
                sub = []
                for x, (sc, ex) in zip(ins, specs):
                    t = int(T * sc)
                    sub.append(B.crop(x, a * t, b * t, t + ex, t + ex))
                cols.append(fn(B, sub, par))
            rows.append([_cat_hw(B, [c[o] for c in cols], 2) for o in range(len(cols[0]))])
        return [_cat_hw(B, [r[o] for r in rows], 1) for o in range(len(rows[0]))]
    return f


class TileProg:
    """A tile program with fixed input/output shapes; the same fn runs as NumPy fp32 (ref) or on the ANE.
    Several ANE instances (same compiled model, own IOSurfaces) let tiles overlap copy and compute."""

    def __init__(self, name, fn, in_shapes, npar=1):
        self.name, self.fn, self.in_shapes, self.npar = name, fn, [tuple(s) for s in in_shapes], npar
        self.progs = []
        self.out_shapes = None
        self.lock = threading.Lock()

    def _in_names(self):
        return [f"a{i:02d}_x" for i in range(len(self.in_shapes))] + (["z_par"] if self.npar else [])

    def build(self, copies=1):
        from kernel import compile_program
        with self.lock:
            while len(self.progs) < copies:
                ins = [(n, s) for n, s in zip(self._in_names(), self.in_shapes)]
                if self.npar:
                    ins.append(("z_par", (self.npar, 1, 1)))
                b = MILB("p00_main", ins)
                par = b.ins[-1] if self.npar else None
                outs = self.fn(b, b.ins[:len(self.in_shapes)], par)
                oshapes = []
                for i, v in enumerate(outs):
                    b.output(v, f"o{i:02d}_y")
                    oshapes.append((f"o{i:02d}_y", v.shape))
                self.out_shapes = [s for _, s in oshapes]
                p = compile_program(self.name, [(b, "p00_main", ins, oshapes)], b.w)
                p.eval("p00_main")   # warm-up (first eval after load is slow)
                self.progs.append(p)
        return self

    def ref(self, arrays, par):
        B = NP(F32)
        vs = [B.input(np.asarray(a, F32)) for a in arrays]
        p = B.input(np.asarray(par, F32).reshape(-1, 1, 1)) if self.npar else None
        return [o.x for o in self.fn(B, vs, p)]

    def set_par(self, par):
        if self.npar:
            for p in self.progs:
                p.set("p00_main", "z_par", np.asarray(par, np.float16).reshape(1, -1, 1, 1))

    def run(self, i, windows):
        """instance i: windows = [(array, r0, c0)] -> copy each clamped window straight into the input
        surface, eval, return output views (valid until the next run on instance i)."""
        p = self.progs[i]
        for n, (a, r0, c0) in zip(self._in_names(), windows):
            _fill(p["p00_main", n][0], a, r0, c0)
        p.eval("p00_main")
        return [p["p00_main", f"o{k:02d}_y"][0] for k in range(len(self.out_shapes))]

    def ref_windows(self, windows, par):
        arrays = []
        for (a, r0, c0), shp in zip(windows, self.in_shapes):
            t = np.empty(shp, F32)
            _fill(t, a, r0, c0)
            arrays.append(t)
        return self.ref(arrays, par)


# ======================================================================== geometry
def _extent(n):
    """per level: (c_l, n_l) for an image axis of n pixels (see module doc)."""
    cs, c = [], n - 1
    for _ in range(31):
        cs.append(c)
        c = -(-(c + 2) // 2)
    return [(c, c + 1 + PAD) for c in cs]


def _fill(dst, a, r0, c0):
    """dst[:] = a[:, r0:r0+h, c0:c0+w] with edge clamping (replication) outside `a`; no temporaries."""
    _, h, w = dst.shape
    _, n, m = a.shape
    i0, i1 = min(max(-r0, 0), h), max(min(n - r0, h), 0)
    j0, j1 = min(max(-c0, 0), w), max(min(m - c0, w), 0)
    if i1 <= i0 or j1 <= j0:            # window entirely outside: nearest pixel
        dst[...] = a[:, min(max(r0, 0), n - 1), min(max(c0, 0), m - 1)][:, None, None]
        return
    dst[:, i0:i1, j0:j1] = a[:, r0 + i0:r0 + i1, c0 + j0:c0 + j1]
    if i0 > 0:
        dst[:, :i0, j0:j1] = a[:, 0:1, c0 + j0:c0 + j1]
    if i1 < h:
        dst[:, i1:, j0:j1] = a[:, n - 1:n, c0 + j0:c0 + j1]
    if j0 > 0:
        dst[:, :, :j0] = dst[:, :, j0:j0 + 1]
    if j1 < w:
        dst[:, :, j1:] = dst[:, :, j1 - 1:j1]


def _put(dst, r0, c0, src):
    """dst[:, r0:, c0:] = src, clipped to dst (r0/c0 may be negative)."""
    _, n, m = dst.shape
    _, h, w = src.shape
    a0, b0 = max(r0, 0), max(c0, 0)
    a1, b1 = min(r0 + h, n), min(c0 + w, m)
    if a1 > a0 and b1 > b0:
        dst[:, a0:a1, b0:b1] = src[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0]


def _grid(n_rows, n_cols, S):
    return [(y, x) for y in range(0, -(-n_rows // S) * S, S) for x in range(0, -(-n_cols // S) * S, S)]


# ======================================================================== the module
class LocalContrast:
    """bilat local laplacian on the ANE. sigma (= midtone), shadows (= sigma_s), highlights (= sigma_r)
    are compile-time; detail is per call.
      tile       sub-tile edge inside the programs (multiple of 4; 256 keeps 7-channel tensors on-chip)
      k_fine     sub-tiles per program side at level 0 (analysis + final): super-tile = k_fine * tile
      k_coarse   same for levels >= 1 (analysis + collapse; smaller = less waste on small levels)
      cpu_level  first level computed on the CPU (darktable's full padded grid; capped at last - 2)
      workers    ANE program instances / threads (overlap copies with compute, hide dispatch latency)"""

    def __init__(self, sigma=0.5, shadows=0.5, highlights=0.5, tile=256, k_fine=4, k_coarse=2, cpu_level=5,
                 workers=4):
        assert tile % 4 == 0
        self.curve = _Curve(sigma, shadows, highlights)
        self.T, self.kf, self.kc = tile, k_fine, k_coarse
        self.cpu_level = cpu_level
        self.workers = workers
        T, h = tile, 2 * HALO
        fa0, fal, fas, ffin = make_fns(self.curve, T)
        tag = f"s{sigma:g}_sh{shadows:g}_hi{highlights:g}_T{T}"
        kf, kc = k_fine, k_coarse
        Sf, Sc = kf * T, kc * T
        self.p_a0 = TileProg(f"lc_a0_{tag}_k{kf}", _super(fa0, T, kf, [(1, h)]), [(3, Sf + h, Sf + h)])
        self.p_al = TileProg(f"lc_al_{tag}_k{kc}", _super(fal, T, kc, [(1, h)]), [(7, Sc + h, Sc + h)], npar=0)
        self.p_as = TileProg(f"lc_as_{tag}_k{kc}", _super(fas, T, kc, [(0.5, 2), (1, 0)]),
                             [(1, Sc // 2 + 2, Sc // 2 + 2), (1, Sc, Sc)], npar=0)
        self.p_fin = TileProg(f"lc_fin_{tag}_k{kf}", _super(ffin, T, kf, [(1, 0), (0.5, 2), (1, 0)]),
                              [(3, Sf, Sf), (1, Sf // 2 + 2, Sf // 2 + 2), (1, Sf, Sf)], npar=0)
        self.timing = {}

    # ---------------------------------------------------------------- build
    def build(self):
        t0 = time.time()
        for p in (self.p_a0, self.p_al, self.p_as, self.p_fin):
            p.build(self.workers)
        self.timing["build"] = time.time() - t0
        return self

    # ---------------------------------------------------------------- tile loop
    def _tiles(self, prog, backend, tiles, get, sink, par=None):
        """run prog on every tile origin: inputs get(y, x) -> [(array, r0, c0)] windows (clamped at the
        array edges), outputs sink(y, x, outs). ANE:
        `workers` threads, each with its own program instance; NumPy: sequential."""
        par = par if par is not None else [0.0]
        if backend == "np":
            for y, x in tiles:
                sink(y, x, prog.ref_windows(get(y, x), par))
            return
        prog.set_par(par)
        nw = min(self.workers, len(tiles))

        def worker(i):
            for j in range(i, len(tiles), nw):
                y, x = tiles[j]
                sink(y, x, prog.run(i, get(y, x)))

        if nw <= 1:
            worker(0)
            return
        with ThreadPoolExecutor(nw) as ex:
            list(ex.map(worker, range(nw)))

    # ---------------------------------------------------------------- main
    def __call__(self, rgb, detail=0.35, backend="ane"):
        rgb = np.asarray(rgb)
        assert rgb.ndim == 3 and rgb.shape[0] == 3
        _, H, W = rgb.shape
        nl = num_levels(H, W)
        last = nl - 1
        # hand-off level: darktable's fill_boundary1 copies a non-constant pixel into the outermost one once
        # the padding of a level is <= 2 px (levels last-1, last), so the CPU must take over by last-2
        Lc = min(self.cpu_level, last - 2)
        if Lc < 1:                                  # tiny image (min side < 8 px): straight port
            return ref_local_contrast(rgb, detail, self.curve.sigma, self.curve.shadows, self.curve.highlights)
        dt = F32 if backend == "np" else np.float16
        src = rgb                                   # tiles are converted on copy
        if backend != "np":
            self.build()
        tm = self.timing
        n_r = [e[1] for e in _extent(H)]
        n_c = [e[1] for e in _extent(W)]
        t_all = time.time()

        # ---- level 0: rgb -> dlap0 (image frame), A_1 = (d_0..5, v) at level 1
        t0 = time.time()
        S = self.kf * self.T
        DL = [np.empty((1, H, W), dt)]
        A = [None, np.empty((7, n_r[1], n_c[1]), dt)]

        def get0(y, x):
            return [(src, y - HALO - PAD, x - HALO - PAD)]

        def sink0(y, x, o):
            _put(DL[0], y - PAD, x - PAD, o[0])
            _put(A[1], y // 2, x // 2, o[1])
        self._tiles(self.p_a0, backend, _grid(max(n_r[0], 2 * n_r[1]), max(n_c[0], 2 * n_c[1]), S),
                    get0, sink0, [float(detail)])
        tm["level0"] = time.time() - t0

        # ---- levels 1 .. Lc-1
        t0 = time.time()
        S = self.kc * self.T
        for l in range(1, Lc):
            DL.append(np.empty((1, n_r[l], n_c[l]), dt))
            A.append(np.empty((7, n_r[l + 1], n_c[l + 1]), dt))

            def get(y, x, l=l):
                return [(A[l], y - HALO, x - HALO)]

            def sink(y, x, o, l=l):
                _put(DL[l], y, x, o[0])
                _put(A[l + 1], y // 2, x // 2, o[1])
            self._tiles(self.p_al, backend, _grid(max(n_r[l], 2 * n_r[l + 1]), max(n_c[l], 2 * n_c[l + 1]), S),
                        get, sink)
            A[l] = None
        tm["levels1+"] = time.time() - t0

        # ---- CPU: levels >= Lc on darktable's full padded grid
        t0 = time.time()
        delta = self._coarse(A[Lc], H, W, last, Lc, n_r[Lc], n_c[Lc])
        A[Lc] = None
        tm["cpu"] = time.time() - t0

        # ---- collapse Lc-1 .. 1
        t0 = time.time()
        Dn = delta.astype(dt)[None]
        for l in range(Lc - 1, 0, -1):
            Dl = np.empty((1, n_r[l], n_c[l]), dt)

            def get(y, x, l=l, Dn=Dn):
                return [(Dn, y // 2, x // 2), (DL[l], y, x)]

            def sink(y, x, o, Dl=Dl):
                _put(Dl, y, x, o[0])
            self._tiles(self.p_as, backend, _grid(n_r[l], n_c[l], S), get, sink)
            Dn = Dl
            DL[l] = None
        tm["collapse"] = time.time() - t0

        # ---- level 0 collapse + colour (image frame; A_0 row = image row + 2)
        t0 = time.time()
        S = self.kf * self.T
        out = np.empty((3, H, W), dt)

        def getf(y, x):
            return [(src, y, x), (Dn, (y + PAD) // 2, (x + PAD) // 2), (DL[0], y, x)]

        def sinkf(y, x, o):
            _put(out, y, x, o[0])
        self._tiles(self.p_fin, backend, _grid(H, W, S), getf, sinkf)
        tm["final"] = time.time() - t0
        tm["total"] = time.time() - t_all
        return out

    # ---------------------------------------------------------------- CPU coarse levels
    def _coarse(self, A, H, W, last, Lc, nr, nc):
        """A: (d_0..5, v) at level Lc on A_Lc -> delta[Lc] on A_Lc (float32), darktable's full grid."""
        S = 1 << last
        SL = S >> Lc
        gh, gw = dl(H + 2 * S, Lc), dl(W + 2 * S, Lc)
        ri = np.clip(np.arange(gh) - SL + PAD, 0, nr - 1)
        ci = np.clip(np.arange(gw) - SL + PAD, 0, nc - 1)
        g = np.asarray(A, F32)[:, ri][:, :, ci]
        d = [g[:6]]
        v = [g[6]]
        for l in range(Lc, last):
            d.append(gauss_reduce(d[-1]))
            if l + 1 < last:
                v.append(gauss_reduce(v[-1]))
        delta = np.zeros(d[-1].shape[1:], F32)
        for l in range(last - 1, Lc - 1, -1):
            i = l - Lc
            ph, pw = v[i].shape
            lap = d[i] - gauss_expand(d[i + 1], ph, pw)
            delta = gauss_expand(delta, ph, pw) + (gamma_weights(v[i]) * lap).sum(0)
        return delta[SL - PAD:SL - PAD + nr, SL - PAD:SL - PAD + nc]


_shared = {}


def local_contrast(rgb, detail=0.35, sigma=0.5, shadows=0.5, highlights=0.5, backend="ane"):
    """darktable bilat (local laplacian) on linear Rec.2020 [3, H, W] (float16/32) -> same space (float16
    on the ANE, float32 with backend="np")."""
    key = (sigma, shadows, highlights)
    if key not in _shared:
        _shared[key] = LocalContrast(sigma, shadows, highlights)
    return _shared[key](rgb, detail, backend)
