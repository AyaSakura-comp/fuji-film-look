"""darktable 5.6.2 "shadows and highlights" (src/iop/shadhi.c, bilateral algorithm) on the ANE + CPU.

API
    shadhi(rgb, shadows, highlights, backend="ane", **look) -> rgb'
        rgb [3, H, W] float16 / float32, linear Rec.2020, display-referred (after sigmoid, before bilat), export
        path (roi scale 1). "ane" returns float16; "np" runs the same DSL graph in NumPy float32 (reference).
        look (darktable UI units): radius 100, compress 50, shadows_ccorrect 100, highlights_ccorrect 50.
        whitepoint 0, flags 127 (unbound), low_approximation 1e-6 and algo bilateral are fixed (street look).
    Shadhi(tile=(256, 512), sup=(2, 2), workers=4): instance holding the compiled programs (build() ~0.3 s from
        the program cache, ~3 s on first compile). Per-photo values (shadows, highlights, compress, colour
        corrections) go in z_par and radius only changes CPU-made weight matrices: one program pair serves
        every photo. Kernels: "merged" (compress >= 50, |shadows|, |highlights| <= 50: the street look) and
        "sequential" (compress < 50, or more overlay iterations; built on first use).
    ref_shadhi(rgb, shadows, highlights, **look): straight float32 port of the C code (validation reference).

Algorithm (process(), bilateral branch): Lab D50 (cbrtf) -> bilateral base layer of L (dt_bilateral_*:
    sigma_s = radius (grid <= 3000 cells), sigma_r = 25 (100 / 4 z cells), detail -1, Lout = max(0, base)) ->
    overlay highlights then shadows, each ceil(x^2) times (x = 2 value / 100) with chunk min(x^2, 1) -> rgb.

ANE design: pass 1 (ANE, splat) per 256 x 512 tile: z ramps R_k = clip(L / 25 - k, 0, 1), k = 0..3, then
    Wy @ R @ Wx with the tile's bilinear y / x weight matrices (CPU-made inputs) -> partial grid [4, NY, NX]; the
    CPU sums the tiles and takes the z hats as ramp differences (level 0 from the separable grid of ones).
    Blur (CPU): darktable's float32 [1 4 6 4 1] / 16 x, y and z-derivative code on the ~98 x 65 x 5 grid.
    Pass 2 (ANE): Ay @ P @ Ax (level 0 + 4 z differences) with the same ramps = trilinear slice, overlay in
    closed form, Lab change -> rgb' = rgb + M_out (XYZ' - XYZ). 2 x 2 tiles per program call (130 calls at
    61 MP), 4 program instances on 4 threads.
    Select-free (the ANE's greater + select costs ~5 muls a plane):
      lab_f   f = cbrt(max(x, eps)) + kappa / 116 (min(x, eps) - eps) (the linear branch is the cube root's tangent)
      overlay la = L / 100, lo = Lout / 100, u = clip(1 - 2 lo, -1, 1), q = optrans sign u sign(1 - la),
              m = min(la, 1 - la): L' = la + q m, chroma x 1 + optrans q (1 - la - w1) / max(la, 1 - la)
              (darktable's lref / href form without its 1e-6 clamps); sign(1 - la) = two clips (_sign1)
      merged  for compress >= 50 the highlights (lo > c) and shadows (lo < 1 - c) weights never overlap: one pass
      Lab^-1  exact delta g(f1) - g(f0) = (df + nd)(Q - 3 t^2) + 3 t^2 df, Q = F0^2 + F0 F1 + F1^2, F = max(f, t),
              nd = (F1 - f1) - (F0 - f0): no fp16 cancellation of XYZ' - XYZ, exact across the Lab threshold t;
              deltas carried x SC = 64 (fp16 subnormals are flushed; M_out / 64 stays normal)

Accuracy vs darktable-cli 5.6.2 (dE76, CIE Lab D50; tests/test_shadhi.py; S 30 / H -25 street case):
    straight port and NumPy DSL: dL max 0.0005, dE max 0.0062 (darktable's own float noise) on every case
    ANE (fp16 in / out): dL mean 0.005 p99 0.017 max 0.06, dE mean 0.022 p99 0.06 max 0.17; fp16 storage of the
        input alone costs dE mean 0.01 p99 0.04. No tile seams. 61 MP (p0c tiled, darktable untiled):
        straight port dE max 0.0009; ANE dL mean 0.005 p99 0.015 max 0.044, dE mean 0.018 p99 0.050 max 0.105.
    Other settings (S 45, S -20 / H 40, compress 30 + radius 60 + colour corrections 80 / 30): ANE dE p99
        0.06-0.08, max 0.11-0.31; S 70 / H -60 (two iterations each): p99 0.13-0.20, max 1.7 (see landmines).

Speed (Mac mini M4, 9568 x 6376 = 61 MP, float16 in / out): ~250 ms wall (splat 55-75 incl. 367 MB of
    input copies, blur 3, slice + overlay + Lab 200); pure ANE time splat 41 + mix 235 ms (4 threads overlap the
    copies). darktable-cli 5.6.2 CPU: shadhi 1.9 s at 61 MP. NumPy reference (ref_shadhi): 24 s.

Landmines
    - darktable's chroma is discontinuous at L = 100 exactly (href = 1 / low_approximation; (1 - L') = 0): the
      ANE uses the limit in the first overlay iteration and darktable's value from the second on (an earlier
      iteration maps L > 100 with blurred L >= 100 to exactly 100). With |shadows| or |highlights| > 50 and
      input L > 100, fp16 la near 1 flips between the two: dE up to ~1.5 on those pixels. The la = 0 twin
      (shadows <= -50 on pixels whose blurred L is 0) is not emulated (chroma is ~0 there).
    - fp16 resolution of la near 1 is 5e-4 (L 0.05): sign(1 - la) and the L > 100 branch switch on fp16 values.
    - an effective grid spacing below 48 px (SIGMA_MIN: radius < ~48, or both sides < 192 px) does not fit the
      compiled tile programs: falls back to the CPU reference (ref_shadhi; 24 s at 61 MP).
    - whitepoint != 0, bounded flags (!= 127), algo gaussian: not ported (assert).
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
from dsl import NP, V  # noqa: E402

F32 = np.float32
LAB_EPS = 216.0 / 24389.0
LAB_KAPPA = 24389.0 / 27.0
D50 = np.array([0.9642, 1.0, 0.8249])
MAX_RES_S, MAX_RES_R = 3000, 50          # DT_COMMON_BILATERAL_MAX_RES_S / _R
UNBOUND_DEFAULT = 127
UNBOUND_BILATERAL = 128


def _profile():
    import params as P
    return P.WORK["matrix_in"], P.WORK["matrix_out"]


M_IN, M_OUT = _profile()                    # linear Rec.2020 <-> XYZ D50 (float32 values, as darktable)
M_IN_N = np.diag(1.0 / D50) @ M_IN          # rgb -> (X/Xn, Y, Z/Zn)
M_OUT_N = M_OUT @ np.diag(D50)


# ======================================================================== parameters (process() prologue)
class Params:
    """dt_iop_shadhi_params_t v5 -> the values process() derives (float32 like the C code). Street look:
    radius 100, compress 50, shadows_ccorrect 100, highlights_ccorrect 50, whitepoint 0, flags 127,
    low_approximation 1e-6, bilateral; shadows / highlights per photo."""

    def __init__(self, shadows=50.0, highlights=-50.0, radius=100.0, whitepoint=0.0, compress=50.0,
                 shadows_ccorrect=100.0, highlights_ccorrect=50.0, flags=UNBOUND_DEFAULT,
                 low_approximation=1e-6, scale=1.0):
        f = F32
        self.radius = max(f(0.1), f(radius))
        self.sigma = f(self.radius * f(scale))               # radius * roi_in->scale / piece->iscale
        self.shadows = f(2.0 * min(max(-1.0, float(f(f(shadows) / f(100.0)))), 1.0))
        self.highlights = f(2.0 * min(max(-1.0, float(f(f(highlights) / f(100.0)))), 1.0))
        self.whitepoint = f(max(float(f(1.0) - f(whitepoint) / f(100.0)), 0.01))
        self.compress = f(min(max(0.0, float(f(compress) / f(100.0))), 0.99))
        sgn = lambda x: f(-1.0) if x < 0 else f(1.0)
        self.shadows_ccorrect = f((f(min(max(0.0, float(f(shadows_ccorrect) / f(100.0))), 1.0)) - f(0.5))
                                  * sgn(self.shadows) + f(0.5))
        self.highlights_ccorrect = f((f(min(max(0.0, float(f(highlights_ccorrect) / f(100.0))), 1.0)) - f(0.5))
                                     * sgn(-self.highlights) + f(0.5))
        self.flags = int(flags)
        self.unbound_mask = bool(self.flags & UNBOUND_BILATERAL)      # bilateral algo
        self.low_approximation = f(low_approximation)

    def chunks(self, which):
        """the per-iteration chunk of the overlay loop (while(x2 > 0) { chunk = min(x2, 1); x2 -= 1 })."""
        x2 = F32(self.highlights * self.highlights) if which == "h" else F32(self.shadows * self.shadows)
        out = []
        while x2 > 0:
            out.append(F32(1.0) if x2 > 1 else x2)
            x2 = F32(x2 - F32(1.0))
        return out


# ======================================================================== bilateral grid (common/bilateral.c)
class Grid:
    """dt_bilateral_grid_size + image_to_grid, float32 like the C code (export: sigma_s = radius)."""

    def __init__(self, H, W, sigma_s, sigma_r=100.0, L_range=100.0):
        f = F32
        ss = f(sigma_s)
        if ss < 0.5:
            ss = f(0.5)
        rnd = lambda v: int(math.floor(float(v) + 0.5))       # roundf (positive arguments)
        cl = lambda v, lo, hi: min(max(v, lo), hi)
        _x = f(cl(rnd(f(W) / ss), 4, MAX_RES_S))
        _y = f(cl(rnd(f(H) / ss), 4, MAX_RES_S))
        _z = f(cl(rnd(f(L_range) / f(sigma_r)), 4, MAX_RES_R))
        self.sigma_s = max(f(H) / _y, f(W) / _x)
        self.sigma_r = f(f(L_range) / _z)
        self.s_inv = f(f(1.0) / self.sigma_s)
        self.r_inv = f(f(1.0) / self.sigma_r)
        self.nx = int(math.ceil(float(f(W) * self.s_inv))) + 1
        self.ny = int(math.ceil(float(f(H) * self.s_inv))) + 1
        self.nz = int(math.ceil(float(f(L_range) * self.r_inv))) + 1
        self.H, self.W = H, W

    def axis(self, n, size):
        """pixel index -> (node index i0, fraction) along x or y (CLAMPS, MIN(size - 2))."""
        x = np.clip(np.arange(n, dtype=F32) * self.s_inv, F32(0), F32(size - 1)).astype(F32)
        xi = np.minimum(x.astype(np.int64), size - 2)
        return xi, (x - xi.astype(F32)).astype(F32)

    def zcoord(self, L):
        z = np.clip(np.asarray(L, F32) * self.r_inv, F32(0), F32(self.nz - 1)).astype(F32)
        zi = np.minimum(z.astype(np.int64), self.nz - 2)
        return zi, (z - zi.astype(F32)).astype(F32)

    def axis_weights(self, n, size):
        """dense [n, size] splat / slice weights of one axis (2 non-zeros per pixel)."""
        xi, xf = self.axis(n, size)
        Wm = np.zeros((n, size), np.float64)
        r = np.arange(n)
        Wm[r, xi] += 1.0 - xf.astype(np.float64)
        Wm[r, xi + 1] += xf.astype(np.float64)
        return Wm


def blur_grid(buf):
    """dt_bilateral_blur on buf[y, x, z] (float32): 1 4 6 4 1 / 16 along x then y (zero outside),
    then the z derivative 4/16 (b[k+1] - b[k-1]) + 2/16 (b[k+2] - b[k-2]) (zero outside)."""
    b = np.asarray(buf, F32)
    w0, w1, w2 = F32(6 / 16), F32(4 / 16), F32(1 / 16)

    def line(a, axis):
        p = np.pad(a, [(2, 2) if i == axis else (0, 0) for i in range(3)])
        s = lambda k: np.take(p, np.arange(2 + k, 2 + k + a.shape[axis]), axis=axis)
        return (a * w0 + w1 * (s(1) + s(-1)) + w2 * (s(2) + s(-2))).astype(F32)

    b = line(b, 1)
    b = line(b, 0)
    p = np.pad(b, [(0, 0), (0, 0), (2, 2)])
    n = b.shape[2]
    s = lambda k: p[:, :, 2 + k:2 + k + n]
    v1, v2 = F32(4 / 16), F32(2 / 16)
    return (v1 * (s(1) - s(-1)) + v2 * (s(2) - s(-2))).astype(F32)


def splat_ref(L, g):
    """dt_bilateral_splat (float64 accumulation; darktable sums float32 per thread slice)."""
    H, W = L.shape
    xi, xf = g.axis(W, g.nx)
    yi, yf = g.axis(H, g.ny)
    zi, zf = g.zcoord(L)
    k = 100.0 / float(F32(g.sigma_s * g.sigma_s))
    xf64, yf64, zf64 = (a.astype(np.float64) for a in (xf, yf, zf))
    # x / z first per row: A[j, gx, gz]
    A = np.zeros(H * g.nx * g.nz, np.float64)
    rows = np.arange(H)[:, None]
    for dx, wx in ((0, 1.0 - xf64), (1, xf64)):
        for dz, wz in ((0, 1.0 - zf64), (1, zf64)):
            idx = (rows * g.nx + (xi + dx)[None, :]) * g.nz + (zi + dz)
            A += np.bincount(idx.ravel(), weights=(wx[None, :] * wz).ravel(), minlength=A.size)
    A = A.reshape(H, g.nx, g.nz)
    buf = np.zeros((g.ny, g.nx, g.nz), np.float64)
    np.add.at(buf, yi, A * (1.0 - yf64)[:, None, None])
    np.add.at(buf, yi + 1, A * yf64[:, None, None])
    return (buf * k).astype(F32)


def slice_ref(L, g, buf, norm=1.0):
    """dt_bilateral_slice (detail = -1): max(0, L + norm * trilinear(buf))."""
    H, W = L.shape
    xi, xf = g.axis(W, g.nx)
    yi, yf = g.axis(H, g.ny)
    out = np.empty((H, W), F32)
    b = buf.astype(np.float64)
    for r0 in range(0, H, 256):
        r1 = min(r0 + 256, H)
        Lr = L[r0:r1]
        zi, zf = g.zcoord(Lr)
        yy, yw = yi[r0:r1, None], yf[r0:r1, None].astype(np.float64)
        xx, xw = xi[None, :], xf[None, :].astype(np.float64)
        zw = zf.astype(np.float64)
        acc = np.zeros(Lr.shape, np.float64)
        for dy, wy in ((0, 1 - yw), (1, yw)):
            for dx, wx in ((0, 1 - xw), (1, xw)):
                for dz, wz in ((0, 1 - zw), (1, zw)):
                    acc += b[yy + dy, xx + dx, zi + dz] * (wy * wx * wz)
        out[r0:r1] = np.maximum(F32(0), (Lr + F32(norm) * acc.astype(F32))).astype(F32)
    return out


def rgb_to_lab(rgb):
    """[3, ...] linear Rec.2020 -> Lab D50 (dt_ioppr rgb -> XYZ matrix, dt_XYZ_to_Lab), float32."""
    x = np.tensordot(M_IN_N.astype(F32), np.asarray(rgb, F32), axes=([1], [0])).astype(F32)
    f = np.where(x > F32(LAB_EPS), np.cbrt(np.maximum(x, 0)), (F32(LAB_KAPPA) * x + F32(16)) / F32(116)).astype(F32)
    return np.stack([F32(116) * f[1] - F32(16), F32(500) * (f[0] - f[1]), F32(200) * (f[1] - f[2])]).astype(F32)


def lab_to_rgb(lab):
    lab = np.asarray(lab, F32)
    fy = (lab[0] + F32(16)) / F32(116)
    f = np.stack([fy + lab[1] / F32(500), fy, fy - lab[2] / F32(200)])
    xyz = np.where(f > F32(0.20689655172413796), f * f * f, (F32(116) * f - F32(16)) / F32(LAB_KAPPA)).astype(F32)
    return np.tensordot(M_OUT_N.astype(F32), xyz, axes=([1], [0])).astype(F32)


def mix_ref(lab, Lout, p: Params):
    """shadhi.c process() after the blur: overlay highlights then shadows (float32, the C loops)."""
    f = F32
    one, half = f(1.0), f(0.5)
    ta0 = lab[0] / f(100.0)
    ta1 = lab[1] / f(128.0)
    ta2 = lab[2] / f(128.0)
    tb0 = (f(100.0) - Lout) / f(100.0)
    wp = p.whitepoint
    ta0 = np.where(ta0 > 0, ta0 / wp, ta0).astype(F32)
    tb0 = np.where(tb0 > 0, tb0 / wp, tb0).astype(F32)
    low = p.low_approximation
    c = p.compress
    sgn = lambda x: np.where(x < 0, f(-1.0), f(1.0)).astype(F32)
    s_ = lambda x: f(-1.0) if x < 0 else f(1.0)

    def overlay(ta0, ta1, ta2, chunks, xform, sg, cc, ccw_hi, unb_la, unb_L, unb_A, unb_B):
        np.seterr(divide="ignore")                  # 1 / |la| at la = 0 (np.where evaluates both sides)
        for chunk in chunks:
            la = ta0 if unb_la else np.clip(ta0, 0, 1)
            lb = (tb0 - half) * sg * sgn(one - la) + half
            lb = lb if p.unbound_mask else np.clip(lb, 0, 1)
            lref = np.copysign(np.where(np.abs(la) > low, one / np.abs(la), one / low), la).astype(F32)
            href = np.copysign(np.where(np.abs(one - la) > low, one / np.abs(one - la), one / low),
                               one - la).astype(F32)
            optrans = f(chunk) * xform
            ta0 = (la * (one - optrans) + np.where(la > half, one - (one - f(2) * (la - half)) * (one - lb),
                                                   f(2) * la * lb) * optrans).astype(F32)
            ta0 = ta0 if unb_L else np.clip(ta0, 0, 1)
            if ccw_hi:   # highlights: ta0 lref (1 - cc) + (1 - ta0) href cc
                cf = ta0 * lref * (one - cc) + (one - ta0) * href * cc
            else:        # shadows: ta0 lref cc + (1 - ta0) href (1 - cc)
                cf = ta0 * lref * cc + (one - ta0) * href * (one - cc)
            ta1 = ta1 * (one - optrans) + (ta1 + f(0)) * cf * optrans
            ta1 = ta1 if unb_A else np.clip(ta1, -1, 1)
            ta2 = ta2 * (one - optrans) + (ta2 + f(0)) * cf * optrans
            ta2 = ta2 if unb_B else np.clip(ta2, -1, 1)
        return ta0.astype(F32), ta1.astype(F32), ta2.astype(F32)

    fl = p.flags
    hx = np.clip(one - tb0 / (one - c), 0, 1).astype(F32)
    ta0, ta1, ta2 = overlay(ta0, ta1, ta2, p.chunks("h"), hx, s_(-p.highlights), p.highlights_ccorrect, True,
                            fl & 8, fl & 8, fl & 16, fl & 32)
    sx = np.clip(tb0 / (one - c) - c / (one - c), 0, 1).astype(F32)
    # (darktable clamps la with UNBOUND_HIGHLIGHTS_L in the shadows loop too)
    ta0, ta1, ta2 = overlay(ta0, ta1, ta2, p.chunks("s"), sx, s_(p.shadows), p.shadows_ccorrect, False,
                            fl & 8, fl & 1, fl & 2, fl & 4)
    return np.stack([ta0 * f(100), ta1 * f(128), ta2 * f(128)]).astype(F32)


def ref_shadhi(rgb, shadows, highlights, **kw):
    """Straight float32 port of darktable (rgb -> Lab, bilateral base layer of L, overlay, Lab -> rgb).
    rgb [3, H, W] linear Rec.2020 -> same."""
    p = Params(shadows, highlights, **kw)
    lab = rgb_to_lab(rgb)
    H, W = lab.shape[1:]
    g = Grid(H, W, p.sigma)
    buf = blur_grid(splat_ref(lab[0], g))
    norm = F32(F32(1.0) * g.sigma_r) * F32(0.04)          # -detail * sigma_r * 0.04f, detail = -1
    Lout = slice_ref(lab[0], g, buf, norm)
    return lab_to_rgb(mix_ref(lab, Lout, p))


# ======================================================================== ANE / DSL version
SC = 64.0             # deltas are carried x SC (the ANE flushes fp16 subnormals < 6.1e-5 to zero;
                      # M_out / SC must stay normal: smallest entry 0.0106 / 64)
T_LAB = 6.0 / 29.0    # cbrt(LAB_EPS)
SIGMA_MIN = 48.0      # smallest effective grid spacing the compiled tile programs cover


def zpar(p: Params, nh, ns, merged=False):
    """per-photo scalars (z_par). Sequential kernel: 1/(1-c), 1-1/(1-c), (1 - w) of the highlights and
    shadows overlays, then per iteration (chunk, chunk * sign * SC) for nh highlights and ns shadows
    iterations (unused iterations: chunk 0 = identity). Merged kernel (compress >= 50, one iteration each):
    1/(1-c), 1-1/(1-c), then (chunk, chunk * sign * SC, chunk * (1 - w)) for highlights and shadows."""
    ch, cs = p.chunks("h"), p.chunks("s")
    assert len(ch) <= nh and len(cs) <= ns, (len(ch), len(cs), nh, ns)
    inv = 1.0 / (1.0 - float(p.compress))
    sg = {"h": -1.0 if -p.highlights < 0 else 1.0, "s": -1.0 if p.shadows < 0 else 1.0}   # sign(-h), sign(s)
    w1 = {"h": float(p.highlights_ccorrect), "s": 1.0 - float(p.shadows_ccorrect)}       # 1 - weight of lref
    v = [inv, 1.0 - inv]
    if merged:
        assert float(p.compress) >= 0.5 and nh == ns == 1
        for t, chunks in (("h", ch), ("s", cs)):
            c = float(chunks[0]) if chunks else 0.0
            v += [c, c * sg[t] * SC, c * w1[t]]
        return np.array(v, np.float32)
    v += [w1["h"], w1["s"]]
    for t, chunks, n in (("h", ch, nh), ("s", cs, ns)):
        for i in range(n):
            c = float(chunks[i]) if i < len(chunks) else 0.0
            v += [c, c * sg[t] * SC]
    return np.array(v, np.float32)


def npar(nh, ns, merged):
    return 8 if merged else 4 + 2 * (nh + ns)


def _mm(B, a, b):
    """batched matmul, channel (batch) dim broadcast: a [Ca, M, K] @ b [Cb, K, N] -> [max(Ca, Cb), M, N]."""
    shape = (max(a.C, b.C), a.shape[1], b.shape[2])
    if B.is_np:
        return B._v(np.matmul(a.x, b.x))
    return V(B, B.fn.matmul(a.x, b.x, [1, *shape]), shape)


def _lab_f(B, rgb, rows):
    """darktable lab_f of rows of M_IN_N applied to rgb, select-free (the ANE's greater + select costs
    ~5 muls): the linear branch is the tangent of the cube root at eps, so
        f = F + kappa/116 (min(x, eps) - eps),   F = cbrt(max(x, eps)) = max(f, 6/29).
    Returns (f, F, f - F <= 0)."""
    k = LAB_KAPPA / 116.0
    x = B.mat(rgb, M_IN_N[rows])
    F = B.pow(B.maximum(x, LAB_EPS), 1.0 / 3.0)
    mlin = B.minimum(x, LAB_EPS) * k - k * LAB_EPS
    return F + mlin, F, mlin


def _ramps(B, z):
    """clip(z - k, 0, 1), k = 0..3 (4 channels; z need not be clamped to [0, 4])."""
    return B.clip(z - B.const(np.arange(4, dtype=np.float32).reshape(4, 1, 1)), 0.0, 1.0)


def _sign1(B, oml):
    """darktable's sign(1 - la) (+1 at 0), select-free: slope 2^24 in two fp16-safe steps, exact for every
    fp32 |1 - la| >= 1.2e-7 (fp16 values next to 1 are >= 4.9e-4 away)."""
    return B.clip(B.clip(oml * 4096.0, -0.0625, 0.0625) * 4096.0 + 1.0, -1.0, 1.0)


def splat_fn(r_inv):
    """pass 1 (per tile): rgb [3, TH, TW], Wy [1, NY, TH], Wx [1, TW, NX] -> partial grids [4, NY, NX] of
    the ramps clip(z - k, 0, 1), k = 0..3 (two matmuls). The hat weights of the 5 z levels are their
    differences (1 - r0, r0 - r1, r1 - r2, r2 - r3, r3); the grid of ones is separable and exact on the CPU."""
    a, b = 116.0 * r_inv, -16.0 * r_inv

    def fn(B, ins, par):
        rgb, wy, wx = ins
        fy, _, _ = _lab_f(B, rgb, [1])
        R = _ramps(B, fy * a + b)
        if wy.shape[1] <= wx.shape[2]:
            return [_mm(B, _mm(B, wy, R), wx)]
        return [_mm(B, wy, _mm(B, R, wx))]
    return fn


def mix_fn(r_inv, nh, ns, merged=False):
    """pass 2 (per tile): rgb [3, TH, TW], P [5, NY, NX] (blurred grid patch / 100, z-differenced:
    level 0, then level k - level k-1), Ay [1, TH, NY], Ax [1, NX, TW], z_par -> rgb' [3, TH, TW].

    Bilateral slice: S = Ay P Ax (two matmuls) gives level 0 and the 4 level differences at every pixel;
    base = S_0 + sum_k D_k clip(z - k, 0, 1) (= trilinear in z). Overlay (shadhi.c, unbound): with
    la = L/100, lo = Lout/100, u = clip(1 - 2 lo, -1, 1), q = chunk sign xform u sign(1 - la) (= optrans
    (2 lb - 1)), m = min(la, 1 - la):  L' = la + q m  and  chroma factor - 1 = optrans q (1 - la - w1) /
    max(la, 1 - la) (exact algebra of darktable's lref / href form, without its 1e-6 clamps).
    merged: with compress >= 50 the highlights (lo > c) and shadows (lo < 1 - c) transfer functions never
    overlap, so one iteration with per-pixel mixed parameters is exactly the two sequential ones.
    Output = rgb + M_out (XYZ(L', a k, b k) - XYZ(L, a, b)) from the f-space change df:
    g(f + df) - g(f) = df Q + nd (Q - 3 t^2), Q = F0^2 + F0 F1 + F1^2, F = max(f, t), t = 6/29,
    nd = (F1 - f1) - (F0 - f0) (exact for both branches of darktable's lab_f_inv and across t)."""
    assert abs(r_inv - 0.04) < 1e-7          # z = L / 25 = 4 la
    k_lab = 100.0 / 116.0
    t2 = 3.0 * T_LAB * T_LAB

    def overlay_seq(B, la, xf, uc, pv):
        w1 = {"h": pv[2], "s": pv[3]}
        it = pv[4:]
        acc_l, acc_e = None, None
        k = 0
        for typ, n in (("h", nh), ("s", ns)):
            xu = xf[typ] * uc
            for _ in range(n):
                chunk, chunk_sg = it[k], it[k + 1]
                k += 2
                oml = 1.0 - la
                s1 = _sign1(B, oml)
                q = xu * s1 * chunk_sg                              # x SC (in z_par)
                m = B.minimum(la, oml)
                dla = q * m                                         # x SC
                op = xf[typ] * chunk
                if k == 2:      # first iteration: (chroma factor - 1) x SC, the limit at la = 1
                    e = (q * op) * ((oml - w1[typ]) * B.recip(1.0 - m))
                else:
                    # an earlier iteration maps la > 1 (lo >= 1, optrans 1) to exactly 1, where darktable's
                    # href term (1 - L') / low_approximation is 0, not its limit: chroma factor - 1 = -w1 there
                    # (|1 - la| <= 2^-20 ~ its 1e-6 test; the min keeps the product inside fp16)
                    ind = B.clip(1.0 - B.minimum(B.abs(oml) * 1024.0, 16.0) * 1024.0, 0.0, 1.0)
                    e = op * ((q * (oml - w1[typ])) * B.recip(1.0 - m) - ind * w1[typ] * (SC - q))
                la = la + dla * (1.0 / SC)
                acc_l = dla if acc_l is None else acc_l + dla
                acc_e = e if acc_e is None else acc_e + e + acc_e * e * (1.0 / SC)
        return acc_l, acc_e

    def overlay_merged(B, la, xf, uc, pv):
        ch_h, csg_h, chw_h, ch_s, csg_s, chw_s = pv[2:8]
        xh, xs = xf["h"], xf["s"]
        op = xh * ch_h + xs * ch_s
        opw = xh * chw_h + xs * chw_s
        oml = 1.0 - la
        s1 = _sign1(B, oml)
        q = (xh * csg_h + xs * csg_s) * (uc * s1)                  # x SC
        m = B.minimum(la, oml)
        e = q * ((op * oml - opw) * B.recip(1.0 - m))
        return q * m, e

    def fn(B, ins, par):
        rgb, Pg, ay, ax = ins
        pv = B.split(par)
        inv1mc, bh = pv[:2]
        f, F0, mlin = _lab_f(B, rgb, [0, 1, 2])
        fy = B.split(f)[1]
        la = fy * 1.16 - 0.16
        S = _mm(B, ay, _mm(B, Pg, ax))
        s0, D = B.chunks(S, [1, 4])
        lo = B.maximum(la + s0 + B.mat(D * _ramps(B, la * 4.0), np.ones((1, 4))), 0.0)
        v = lo * inv1mc
        xf = {"h": B.clip(v + bh, 0.0, 1.0), "s": B.clip(1.0 - v, 0.0, 1.0)}
        uc = B.clip(1.0 - lo * 2.0, -1.0, 1.0)
        acc_l, acc_e = (overlay_merged if merged else overlay_seq)(B, la, xf, uc, pv)
        df = (f - fy) * acc_e + acc_l * k_lab                       # [3] x SC
        f1 = f + df * (1.0 / SC)
        F1 = B.maximum(f1, T_LAB)
        Qp = F0 * (F0 + F1) + F1 * F1 - t2
        # g(f1) - g(f0) = (df + nd) (Q - 3 t^2) + 3 t^2 df, nd = (F1 - f1) - (F0 - f0): 0 unless f <= t
        nd = (F1 - f1) + mlin
        dxyz = (df + nd * SC) * Qp + df * t2                        # x SC
        return [rgb + B.mat(dxyz, M_OUT_N / SC)]
    return fn


def _super(fn, kind, Ky, Kx):
    """Ky x Kx sub-tiles in one program (one dispatch; each sub-graph keeps its tensors on-chip).
    Inputs: rgb of every sub-tile, then (mix) P of every sub-tile, Ay per sub-row, Ax per sub-column /
    (splat) Wy per sub-row, Wx per sub-column. Outputs: one per sub-tile (row-major)."""
    K = Ky * Kx

    def f(B, ins, par):
        outs = []
        for i in range(Ky):
            for j in range(Kx):
                k = i * Kx + j
                if kind == "mix":
                    sub = [ins[k], ins[K + k], ins[2 * K + i], ins[2 * K + Ky + j]]
                else:
                    sub = [ins[k], ins[K + i], ins[K + Ky + j]]
                outs += fn(B, sub, par)
        return outs
    return f


# ======================================================================== tile programs and driver
class _TileProg:
    """A tile program (fixed shapes) that runs as NumPy float32 (same DSL code) or on the ANE; `copies`
    ANE instances (same compiled model, own IOSurfaces) let worker threads overlap copies and evals."""

    def __init__(self, name, fn, in_shapes, npar=0):
        self.name, self.fn, self.in_shapes, self.npar = name, fn, [tuple(s) for s in in_shapes], npar
        self.progs, self.out_shapes = [], None
        self.lock = threading.Lock()

    def names(self):
        return [f"a{i:02d}_x" for i in range(len(self.in_shapes))]

    def build(self, copies=1):
        from dsl import MILB
        from kernel import compile_program
        with self.lock:
            while len(self.progs) < copies:
                ins = list(zip(self.names(), self.in_shapes))
                if self.npar:
                    ins.append(("z_par", (self.npar, 1, 1)))
                b = MILB("p00_main", ins)
                outs = self.fn(b, b.ins[:len(self.in_shapes)], b.ins[-1] if self.npar else None)
                osh = []
                for i, v in enumerate(outs):
                    b.output(v, f"o{i:02d}_y")
                    osh.append((f"o{i:02d}_y", v.shape))
                self.out_shapes = [sh for _, sh in osh]
                pr = compile_program(self.name, [(b, "p00_main", ins, osh)], b.w)
                pr.eval("p00_main")                      # warm-up (first eval after load is slow)
                self.progs.append(pr)
        return self

    def set_par(self, par):
        for pr in self.progs:
            pr.set("p00_main", "z_par", np.asarray(par, np.float16).reshape(1, -1, 1, 1))

    def views(self, i):
        pr = self.progs[i]
        return ([pr["p00_main", n][0] for n in self.names()],
                [pr["p00_main", f"o{k:02d}_y"][0] for k in range(len(self.out_shapes))])

    def eval(self, i):
        self.progs[i].eval("p00_main")

    def ref(self, arrays, par):
        B = NP(F32)
        vs = [B.input(np.asarray(a, F32)) for a in arrays]
        pv = B.input(np.asarray(par, F32).reshape(-1, 1, 1)) if self.npar else None
        return [o.x for o in self.fn(B, vs, pv)]


def _window(dst, a, r0, c0):
    """dst[:] = a[:, r0:r0+h, c0:c0+w], zero beyond `a` (bottom / right edge tiles)."""
    _, h, w = dst.shape
    hh, ww = max(min(h, a.shape[1] - r0), 0), max(min(w, a.shape[2] - c0), 0)
    if hh == 0 or ww == 0:
        dst[...] = 0
        return
    dst[:, :hh, :ww] = a[:, r0:r0 + hh, c0:c0 + ww]
    if hh < h:
        dst[:, hh:, :] = 0
    if ww < w:
        dst[:, :hh, ww:] = 0


def _axis_tiles(n, T, NT, xi, xf):
    """per tile origin along one axis: (origin, first node, weights [T, NT]) -- pixel t of the tile
    splats to / slices from nodes xi - first (1 - xf) and xi - first + 1 (xf); zero beyond the image."""
    out = []
    for o in range(0, n, T):
        m = min(T, n - o)
        g0 = int(xi[o])
        Wt = np.zeros((T, NT), np.float32)
        loc = xi[o:o + m] - g0
        assert loc.max() + 1 < NT, f"tile spans {loc.max() + 2} grid nodes > {NT}"
        Wt[np.arange(m), loc] += 1.0 - xf[o:o + m]
        Wt[np.arange(m), loc + 1] += xf[o:o + m]
        out.append((o, g0, Wt))
    return out


class Shadhi:
    """darktable shadows & highlights (bilateral, export path) on the ANE.

      tile     (TH, TW) pixels per sub-graph (256 x 512 keeps every tensor on-chip)
      sup      (Ky, Kx) sub-tiles per program call (amortises the ~0.08 ms per-eval cost)
      workers  ANE program instances / threads (4 saturates the ANE)
      nh, ns   overlay iterations compiled in (darktable loops ceil(x^2) times, x = 2 value / 100:
               |shadows|, |highlights| <= 50 -> 1 each; more -> another instance is built on demand)
    Look settings (radius, compress, colour corrections) and shadows / highlights are per-call values
    (z_par, CPU geometry); only the iteration counts and compress >= 50 ("merged" kernel) select programs."""

    def __init__(self, tile=(256, 512), sup=(2, 2), workers=4, nh=1, ns=1, merged=True):
        self.TH, self.TW = tile
        self.Ky, self.Kx = sup
        self.NY = int(math.ceil((self.TH - 1) / SIGMA_MIN)) + 2
        self.NX = int(math.ceil((self.TW - 1) / SIGMA_MIN)) + 2
        self.workers, self.nh, self.ns = workers, nh, ns
        self.allow_merged = merged                        # False: always the sequential kernel (tests)
        self.merged = merged and nh == 1 and ns == 1
        r_inv = float(Grid(64, 64, 100.0).r_inv)          # sigma_r = 100 / 4 cells: 0.04 (fixed in shadhi)
        TH, TW, NY, NX, Ky, Kx = self.TH, self.TW, self.NY, self.NX, self.Ky, self.Kx
        K = Ky * Kx
        tag = f"T{TH}x{TW}_N{NY}x{NX}_K{Ky}x{Kx}"
        self.p1 = _TileProg(f"shadhi_splat_{tag}", _super(splat_fn(r_inv), "splat", Ky, Kx),
                            [(3, TH, TW)] * K + [(1, NY, TH)] * Ky + [(1, TW, NX)] * Kx)
        mt = "m" if self.merged else f"h{nh}s{ns}"
        self.p2 = _TileProg(f"shadhi_mix_{tag}_{mt}", _super(mix_fn(r_inv, nh, ns, self.merged), "mix", Ky, Kx),
                            [(3, TH, TW)] * K + [(5, NY, NX)] * K + [(1, TH, NY)] * Ky + [(1, NX, TW)] * Kx,
                            npar=npar(nh, ns, self.merged))
        self.timing = {}
        self._other = {}

    def build(self):
        t0 = time.time()
        self.p1.build(self.workers)
        self.p2.build(self.workers)
        self.timing["build"] = time.time() - t0
        return self

    def _variant(self, p):
        """the instance whose compiled programs fit this photo's parameters."""
        nh, ns = len(p.chunks("h")), len(p.chunks("s"))
        merged = self.allow_merged and float(p.compress) >= 0.5 and nh <= 1 and ns <= 1
        if merged == self.merged and nh <= self.nh and ns <= self.ns:
            return self
        key = (max(nh, 1), max(ns, 1), merged)
        if key not in self._other:
            self._other[key] = Shadhi((self.TH, self.TW), (self.Ky, self.Kx), self.workers, *key)
            self._other[key].allow_merged = self.allow_merged
        return self._other[key]

    # ---------------------------------------------------------------- tile loop
    def _loop(self, prog, backend, tiles, fill, sink, par=None):
        if backend == "np":
            for t in tiles:
                arrays = [np.zeros(s, F32) for s in prog.in_shapes]
                fill(t, arrays)
                sink(t, prog.ref(arrays, par))
            return
        if par is not None:
            prog.set_par(par)
        nw = min(self.workers, len(tiles))

        def worker(i):
            vin, vout = prog.views(i)
            for t in tiles[i::nw]:
                fill(t, vin)
                prog.eval(i)
                sink(t, vout)

        with ThreadPoolExecutor(nw) as ex:
            list(ex.map(worker, range(nw)))

    def __call__(self, rgb, shadows, highlights, backend="ane", **look):
        """rgb [3, H, W] float16/float32 linear Rec.2020 -> float16 (ANE) / float32 (np)."""
        p = Params(shadows, highlights, **look)
        assert p.whitepoint == 1.0 and (p.flags & 63) == 63 and not p.unbound_mask, "ported: street settings"
        m = self._variant(p)
        if m is not self:
            return m(rgb, shadows, highlights, backend, **look)
        _, H, W = rgb.shape
        g = Grid(H, W, p.sigma)
        if float(g.sigma_s) < SIGMA_MIN:                    # tiny image: the tile programs cannot span it
            return ref_shadhi(rgb, shadows, highlights, **look)
        if backend == "ane":
            self.build()
        tm = {}
        t0 = time.time()
        TH, TW, NY, NX, Ky, Kx = self.TH, self.TW, self.NY, self.NX, self.Ky, self.Kx
        K = Ky * Kx
        rows = _axis_tiles(H, TH, NY, *g.axis(H, g.ny))
        cols = _axis_tiles(W, TW, NX, *g.axis(W, g.nx))
        dummy_r, dummy_c = (H, 0, np.zeros((TH, NY), F32)), (W, 0, np.zeros((TW, NX), F32))
        rows += [dummy_r] * (-len(rows) % Ky)
        cols += [dummy_c] * (-len(cols) % Kx)
        tiles = [(rows[r:r + Ky], cols[c:c + Kx]) for r in range(0, len(rows), Ky) for c in range(0, len(cols), Kx)]
        # ---- pass 1: splat (ANE), summed per worker on the CPU
        nw = 1 if backend == "np" else min(self.workers, len(tiles))
        acc = np.zeros((nw, g.ny + NY, g.nx + NX, 4), np.float32)
        owner = {}

        def fill1(t, vin):
            rs, cs = t
            for i, (y0, _, wy) in enumerate(rs):
                for j, (x0, _, wx) in enumerate(cs):
                    _window(vin[i * Kx + j], rgb, y0, x0)
            for i, (_, _, wy) in enumerate(rs):
                vin[K + i][0] = wy.T
            for j, (_, _, wx) in enumerate(cs):
                vin[K + Ky + j][0] = wx

        def sink1(t, vout):
            a = acc[owner.setdefault(threading.get_ident(), len(owner))]
            rs, cs = t
            for i, (_, gy0, _) in enumerate(rs):
                for j, (_, gx0, _) in enumerate(cs):
                    a[gy0:gy0 + NY, gx0:gx0 + NX] += np.moveaxis(np.asarray(vout[i * Kx + j], F32), 0, -1)

        self._loop(self.p1, backend, tiles, fill1, sink1)
        tm["splat"] = time.time() - t0
        # ---- blur (CPU, darktable's float32 code), z-differenced and in L / 100 units for the slice
        t1 = time.time()
        R = acc.sum(0)[:g.ny, :g.nx]
        ones = np.outer(g.axis_weights(H, g.ny).sum(0), g.axis_weights(W, g.nx).sum(0)).astype(F32)
        Z = np.concatenate([ones[..., None] - R[..., :1], R[..., :-1] - R[..., 1:], R[..., -1:]], -1)
        buf = Z * F32(100.0 / float(F32(g.sigma_s * g.sigma_s)))
        blurred = blur_grid(buf)
        norm = float(F32(F32(1.0) * g.sigma_r) * F32(0.04))
        Gd = np.zeros((5, g.ny + NY, g.nx + NX), np.float32)
        lv = np.moveaxis(blurred, -1, 0) * F32(norm / 100.0)
        Gd[0, :g.ny, :g.nx] = lv[0]
        Gd[1:, :g.ny, :g.nx] = lv[1:] - lv[:-1]
        tm["blur"] = time.time() - t1
        # ---- pass 2: slice + overlay + Lab -> rgb (ANE)
        t2 = time.time()
        out = np.empty((3, H, W), F32 if backend == "np" else np.float16)

        def fill2(t, vin):
            rs, cs = t
            for i, (y0, gy0, wy) in enumerate(rs):
                for j, (x0, gx0, wx) in enumerate(cs):
                    k = i * Kx + j
                    _window(vin[k], rgb, y0, x0)
                    vin[K + k][...] = Gd[:, gy0:gy0 + NY, gx0:gx0 + NX]
            for i, (_, _, wy) in enumerate(rs):
                vin[2 * K + i][0] = wy
            for j, (_, _, wx) in enumerate(cs):
                vin[2 * K + Ky + j][0] = wx.T

        def sink2(t, vout):
            rs, cs = t
            for i, (y0, _, _) in enumerate(rs):
                for j, (x0, _, _) in enumerate(cs):
                    hh, ww = min(TH, H - y0), min(TW, W - x0)
                    if hh > 0 and ww > 0:
                        out[:, y0:y0 + hh, x0:x0 + ww] = vout[i * Kx + j][:, :hh, :ww]

        self._loop(self.p2, backend, tiles, fill2, sink2, par=zpar(p, self.nh, self.ns, self.merged))
        tm["mix"] = time.time() - t2
        tm["total"] = time.time() - t0
        self.timing.update(tm)
        return out


_DEFAULT = None


def shadhi(rgb, shadows, highlights, backend="ane", **look):
    """darktable 5.6.2 shadows & highlights (bilateral, export path) on [3, H, W] linear Rec.2020."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Shadhi()
    return _DEFAULT(rgb, shadows, highlights, backend, **look)
