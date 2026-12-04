"""Two-backend tensor DSL: the same module code runs as a NumPy float32 reference (NP) and emits a MIL
program for the Apple Neural Engine (MILB).

Values are images [C, H, W] (NumPy) / [1, C, H, W] (MIL). Module code uses V operators (+ - * / unary -)
and the backend methods (exp2, pow, where_gt, mat3, conv, ...). Only ops that compile and run on the ANE
with fp16-level accuracy are exposed (see tests/probe_ops.py): no atan (coarse) -> atan2 polynomial,
no native sigmoid (coarse).
"""
from __future__ import annotations

import math

import numpy as np

from mil import Fn, Weights, f16, ty

FP16_MAX = 65504.0
TINY = 6.2e-5  # smallest fp16 normal: replaces FLT_MIN guards


class V:
    __slots__ = ("b", "x", "shape")

    def __init__(self, b, x, shape):
        self.b, self.x, self.shape = b, x, tuple(shape)

    @property
    def C(self):
        return self.shape[0]

    def __add__(self, o): return self.b.add(self, o)
    def __radd__(self, o): return self.b.add(self, o)
    def __sub__(self, o): return self.b.sub(self, o)
    def __rsub__(self, o): return self.b.rsub(self, o)
    def __mul__(self, o): return self.b.mul(self, o)
    def __rmul__(self, o): return self.b.mul(self, o)
    def __truediv__(self, o): return self.b.div(self, o)
    def __rtruediv__(self, o): return self.b.rdiv(self, o)
    def __neg__(self): return self.b.mul(self, -1.0)


def _bshape(a, b):
    sa, sb = a, b
    n = max(len(sa), len(sb))
    sa = (1,) * (n - len(sa)) + tuple(sa)
    sb = (1,) * (n - len(sb)) + tuple(sb)
    return tuple(max(x, y) for x, y in zip(sa, sb))


# ======================================================================== common helpers (backend-agnostic)
class Ops:
    """Composite ops written once on top of the primitives."""

    def sq(self, a): return a * a

    def clamp(self, a, lo, hi): return self.clip(a, lo, hi)

    def hypot(self, x, y, scale=1.0):
        """sqrt(x^2 + y^2); scale ~ the typical magnitude keeps the squares inside fp16 (max 65504)."""
        if scale == 1.0:
            return self.sqrt(x * x + y * y)
        xs, ys = x * (1.0 / scale), y * (1.0 / scale)
        return self.sqrt(xs * xs + ys * ys) * scale

    def hypot_mm(self, x, y):
        """sqrt(x^2 + y^2) as max * sqrt(1 + (min / max)^2): no overflow, and no squares of small values
        (the ANE flushes fp16 subnormals to zero)."""
        ax, ay = self.abs(x), self.abs(y)
        mx = self.maximum(ax, ay)
        r = self.minimum(ax, ay) / self.maximum(mx, TINY)
        return self.sqrt(r * r + 1.0) * mx

    def safe_div(self, a, d, eps=TINY):
        """a / d with |d| >= eps (sign kept)."""
        dd = self.where_gt(d, 0.0, self.maximum(d, eps), self.minimum(d, -eps))
        return a / dd

    def pos_pow(self, x, y):
        """darktable dtcs_pow for y > 0: x <= 0 -> 0."""
        return self.pow(self.maximum(x, 0.0), y)

    def atan2(self, y, x):
        """atan2 with |error| < 1e-5 rad (fp32), 0 at the origin; polynomial on min/max ratio."""
        ax, ay = self.abs(x), self.abs(y)
        mx = self.maximum(ax, ay)
        mn = self.minimum(ax, ay)
        a = mn / self.maximum(mx, 1e-20 if self.is_np and self.dt != np.float16 else TINY)
        s = a * a
        r = ((((-0.0117212 * s + 0.05265332) * s - 0.11643287) * s + 0.19354346) * s - 0.33262347) * s * a + a
        r = self.where_gt(ay, ax, math.pi / 2 - r, r)
        r = self.where_gt(0.0, x, math.pi - r, r)
        r = self.where_gt(0.0, y, -r, r)
        return r

    def soft_clip(self, x, soft, hard):
        """darktable dtcs_soft_clip: soft + (1 - exp(-(x - soft) / (hard - soft))) * (hard - soft) above soft."""
        norm = hard - soft
        e = self.exp2(-(x - soft) / norm * (1.0 / math.log(2.0)))
        return self.where_gt(x, soft, soft + (1.0 - e) * norm, x)

    def mat3_list(self, M, v):
        """3x3 matrix (rows) times a list of three 1-channel values."""
        return [M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3)]

    def mat_hl(self, a, M, bias=None):
        """mat() with fp16-exact weights: M = M_hi + M_lo (M_hi = fp16(M)), one conv to 2N channels, then
        hi + lo. Use where outputs are small differences of large terms (e.g. chroma deltas from white)."""
        M = np.asarray(M, np.float64)
        Mh = M.astype(np.float16).astype(np.float64)
        b = np.zeros(M.shape[0]) if bias is None else np.asarray(bias, np.float64)
        bh = b.astype(np.float16).astype(np.float64)
        y = self.mat(a, np.concatenate([Mh, M - Mh]), bias=np.concatenate([bh, b - bh]))
        h, l = self.chunks(y, [M.shape[0], M.shape[0]])
        return h + l

    def pwl(self, x, xs, ys):
        """Piecewise-linear interpolation through (xs[i], ys[i][:]) (clamped at the ends), ys: [N] or [N, K]
        -> K outputs. Clamped-ramp basis: y = y0 + sum_i dy_i clip((x - x_i) / h_i, 0, 1) -- 1x1 convs
        1 -> N -> K; every ramp is in [0, 1], so fp16 keeps ~1e-3 of each step (a ReLU basis sums large
        terms that cancel: 10x worse in fp16)."""
        xs = np.asarray(xs, np.float64)
        ys = np.asarray(ys, np.float64)
        if ys.ndim == 1:
            ys = ys[:, None]
        h = np.diff(xs)
        r = self.clip(self.mat(x, (1.0 / h)[:, None], bias=-xs[:-1] / h), 0.0, 1.0)
        return self.split(self.mat(r, np.diff(ys, axis=0).T, bias=ys[0]))


    def pcubic(self, x, basis):
        """Piecewise cubic (params.cubic_basis) applied to every channel of x: Cx * K outputs, channel-major.
        T_j = clip((x - a_j) / w_j, 0, 1); y = y0 + sum_j (C1 T_j + C2 T_j^2 + C3 T_j^3) -- 1x1 convs."""
        st, w, C, y0 = basis["starts"], basis["widths"], basis["C"], basis["y0"]
        Cx, J, K = x.C, len(st), C.shape[0]
        if J == 0:
            return [self.mat(x, np.zeros((1, Cx)), bias=[y0[k]]) for _ in range(Cx) for k in range(K)]
        A = np.zeros((Cx * J, Cx))
        bias = np.zeros(Cx * J)
        W = np.zeros((Cx * K, 3 * Cx * J))
        for c in range(Cx):
            A[c * J:(c + 1) * J, c] = 1.0 / w
            bias[c * J:(c + 1) * J] = -st / w
            for p in range(3):
                W[c * K:(c + 1) * K, p * Cx * J + c * J:p * Cx * J + (c + 1) * J] = C[:, :, p]
        T = self.clip(self.mat(x, A, bias=bias), 0.0, 1.0)
        T2 = T * T
        T3 = T2 * T
        return self.split(self.mat_cat([T, T2, T3], W, bias=np.tile(y0, Cx)))

    def mat_cat(self, xs, M, bias=None):
        """mat(concat(xs), M, bias) as a sum of per-input convs when that writes fewer planes than the concat
        (a concat is a real copy on the ANE; each extra conv output costs one add of N planes)."""
        M = np.asarray(M, np.float64)
        N, Cs = M.shape[0], [x.C for x in xs]
        if (len(xs) - 1) * N >= sum(Cs):
            return self.mat(self.concat(xs), M, bias=bias)
        o = np.cumsum([0] + Cs)
        out = None
        for i, x in enumerate(xs):
            y = self.mat(x, M[:, o[i]:o[i + 1]], bias=bias if i == 0 else None)
            out = y if out is None else out + y
        return out


# ======================================================================== NumPy backend
class NP(Ops):
    is_np = True

    def __init__(self, dtype=np.float32):
        self.dt = dtype

    def _v(self, a):
        a = np.asarray(a, self.dt)
        return V(self, a, a.shape)

    def _x(self, o):
        return o.x if isinstance(o, V) else self.dt(o)

    def input(self, arr):
        return self._v(arr)

    def const(self, arr):
        return self._v(arr)

    def add(self, a, b): return self._v(self._x(a) + self._x(b))
    def sub(self, a, b): return self._v(self._x(a) - self._x(b))
    def rsub(self, a, b): return self._v(self._x(b) - self._x(a))
    def mul(self, a, b): return self._v(self._x(a) * self._x(b))

    def div(self, a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._v(self._x(a) / self._x(b))

    def rdiv(self, a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._v(self._x(b) / self._x(a))

    def maximum(self, a, b): return self._v(np.maximum(self._x(a), self._x(b)))
    def minimum(self, a, b): return self._v(np.minimum(self._x(a), self._x(b)))
    def clip(self, a, lo, hi): return self._v(np.clip(self._x(a), lo, hi))
    def abs(self, a): return self._v(np.abs(a.x))
    def sign(self, a): return self._v(np.sign(a.x))
    def floor(self, a): return self._v(np.floor(a.x))
    def sqrt(self, a): return self._v(np.sqrt(np.maximum(a.x, 0)))
    def rsqrt(self, a): return self._v(1.0 / np.sqrt(a.x))
    def recip(self, a): return self._v(1.0 / a.x)
    def exp2(self, a): return self._v(np.exp2(np.minimum(a.x, 126)))
    def log2(self, a): return self._v(np.log2(np.maximum(a.x, 1e-30)))
    def sin(self, a): return self._v(np.sin(a.x))
    def cos(self, a): return self._v(np.cos(a.x))
    def tanh(self, a): return self._v(np.tanh(a.x))
    def relu(self, a): return self._v(np.maximum(a.x, 0))

    def pow(self, a, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._v(np.power(self._x(a), self._x(y)))

    def where_gt(self, a, b, x, y):
        return self._v(np.where(self._x(a) > self._x(b), self._x(x), self._x(y)))

    def split(self, a):
        return [self._v(a.x[i:i + 1]) for i in range(a.shape[0])]

    def chunks(self, a, sizes):
        o = np.cumsum([0] + list(sizes))
        return [self._v(a.x[o[i]:o[i + 1]]) for i in range(len(sizes))]

    def concat(self, vs):
        sp = max((v.shape[1:] for v in vs), key=lambda t: int(np.prod(t)))      # broadcast spatial dims only
        xs = [np.broadcast_to(v.x, (v.shape[0], *sp)) if v.x.ndim == 3 else v.x for v in vs]
        return self._v(np.concatenate(xs, 0))

    def mat(self, a, M, bias=None):
        """per-pixel matrix [N, C] applied to a [C, H, W] value (1x1 conv)."""
        M = np.asarray(M, np.float64)
        y = np.tensordot(M.astype(self.dt), a.x, axes=([1], [0]))
        if bias is not None:
            y = y + np.asarray(bias, self.dt)[:, None, None]
        return self._v(y)

    def relu_basis(self, x, knots, coef, base):
        """sum_i coef[i, :] * relu(x - knots[i]) + base -> list of K values."""
        xv = x.x[0]
        acc = np.zeros((coef.shape[1],) + xv.shape, np.float64)
        for i, k in enumerate(knots):
            r = np.maximum(xv - k, 0)
            acc += coef[i][:, None, None] * r
        acc += np.asarray(base)[:, None, None]
        return [self._v(acc[j:j + 1].astype(self.dt)) for j in range(coef.shape[1])]

    def crop(self, a, top, left, h, w):
        return self._v(a.x[:, top:top + h, left:left + w])

    def pixel_shuffle(self, a, r=2):
        """[C*r*r, H, W] -> [C, H*r, W*r] (MIL pixel_shuffle / depth_to_space order: c*r*r + i*r + j)."""
        C4, H, W = a.shape
        C = C4 // (r * r)
        x = a.x.reshape(C, r, r, H, W).transpose(0, 3, 1, 4, 2).reshape(C, H * r, W * r)
        return self._v(x)

    def space_to_depth(self, a, r=2):
        """[C, H*r, W*r] -> [C*r*r, H, W], inverse of pixel_shuffle."""
        C, Hr, Wr = a.shape
        H, W = Hr // r, Wr // r
        x = a.x.reshape(C, H, r, W, r).transpose(0, 2, 4, 1, 3).reshape(C * r * r, H, W)
        return self._v(x)

    def upsample_nn(self, a, r=2):
        return self._v(np.repeat(np.repeat(a.x, r, 1), r, 2))

    def conv(self, a, W, b=None, pad=(0, 0, 0, 0), stride=(1, 1), groups=1):
        """2-D conv like MIL (cross-correlation), W [N, C/groups, kh, kw], pad (top, bottom, left, right)."""
        W = np.asarray(W, np.float32)
        x = np.pad(a.x, ((0, 0), (pad[0], pad[1]), (pad[2], pad[3])))
        N, Cg, kh, kw = W.shape
        C, Hp, Wp = x.shape
        Ho = (Hp - kh) // stride[0] + 1
        Wo = (Wp - kw) // stride[1] + 1
        out = np.zeros((N, Ho, Wo), np.float32)
        ng = N // groups
        for g in range(groups):
            for n in range(g * ng, (g + 1) * ng):
                acc = np.zeros((Ho, Wo), np.float32)
                for c in range(Cg):
                    xc = x[g * Cg + c]
                    for i in range(kh):
                        for j in range(kw):
                            w = W[n, c, i, j]
                            if w != 0:
                                acc += w * xc[i:i + Ho * stride[0]:stride[0], j:j + Wo * stride[1]:stride[1]]
                out[n] = acc
        if b is not None:
            out += np.asarray(b, np.float32)[:, None, None]
        return self._v(out)


# ======================================================================== MIL backend
class MILB(Ops):
    dt = np.float16
    is_np = False

    def __init__(self, name, inputs, weights: Weights | None = None):
        """inputs: list of (name, [C, H, W]); names sort alphabetically = surface order (use a_, b_ ...)."""
        self.w = weights or Weights()
        self.fn = Fn(name, [(n, [1, *s]) for n, s in inputs], self.w)
        self.ins = [V(self, n, s) for n, s in inputs]
        self._cid = 0
        self._consts = {}

    # ---- plumbing
    def _ty(self, shape):
        return ty([1, *shape])

    def _op(self, shape, call, name=None):
        return V(self, self.fn.op([1, *shape], call, name), shape)

    def _c(self, val):
        """scalar fp16 const (cached)."""
        key = float(np.float16(val))
        if key not in self._consts:
            self._consts[key] = self.fn.scalar(key)
        return self._consts[key]

    def _arg(self, o):
        if isinstance(o, V):
            return o.x, o.shape
        return self._c(o), ()

    def _bin(self, op, a, b):
        xa, sa = self._arg(a)
        xb, sb = self._arg(b)
        shape = _bshape(sa, sb) if sa and sb else (sa or sb)
        return self._op(shape, f"{op}(x = {xa}, y = {xb})")

    def tensor_const(self, arr):
        a = np.asarray(arr, np.float32)
        self._cid += 1
        nm = self.w.fp16(f"k{self._cid}", a.reshape((1,) + a.shape) if a.ndim == 3 else a)
        return V(self, nm, a.shape if a.ndim == 3 else a.shape[1:])

    def const(self, arr):
        return self.tensor_const(arr)

    def output(self, v, name):
        o = self.fn.op([1, *v.shape], f"identity(x = {v.x})", name=name)
        self.fn.output(o)
        return o

    # ---- elementwise
    def add(self, a, b): return self._bin("add", a, b)
    def sub(self, a, b): return self._bin("sub", a, b)
    def rsub(self, a, b): return self._bin("sub", b, a)
    def mul(self, a, b): return self._bin("mul", a, b)

    def div(self, a, b):
        if not isinstance(b, V):
            return self.mul(a, 1.0 / float(b))
        return self._bin("real_div", a, b)

    def rdiv(self, a, b):
        return self._bin("real_div", b, a)

    def maximum(self, a, b): return self._bin("maximum", a, b)
    def minimum(self, a, b): return self._bin("minimum", a, b)

    def clip(self, a, lo, hi):
        return self._op(a.shape, f"clip(alpha = {self._c(lo)}, beta = {self._c(hi)}, x = {a.x})")

    def _un(self, op, a, extra=""):
        return self._op(a.shape, f"{op}({extra}x = {a.x})")

    def abs(self, a): return self._un("abs", a)
    def sign(self, a): return self._un("sign", a)
    def floor(self, a): return self._un("floor", a)
    def sqrt(self, a): return self._un("sqrt", self.maximum(a, 0.0))
    def rsqrt(self, a): return self._un("rsqrt", a, f"epsilon = {self._c(0.0)}, ")
    def recip(self, a): return self._un("inverse", a, f"epsilon = {self._c(0.0)}, ")
    def exp2(self, a): return self._un("exp2", self.minimum(a, 15.9))
    def sin(self, a): return self._un("sin", a)
    def cos(self, a): return self._un("cos", a)
    def tanh(self, a): return self._un("tanh", a)
    def relu(self, a): return self._un("relu", a)

    def log2(self, a):
        l = self._un("log", a, f"epsilon = {self._c(0.0)}, ")
        return self.mul(l, 1.0 / math.log(2.0))

    def pow(self, a, y):
        xa, sa = self._arg(a)
        xb, sb = self._arg(y)
        return self._op(sa or sb, f"pow(x = {xa}, y = {xb})")

    def where_gt(self, a, b, x, y):
        xa, sa = self._arg(a)
        xb, sb = self._arg(b)
        cs = _bshape(sa, sb) if sa and sb else (sa or sb)
        cname = f"g{self.fn._v('')}"
        self.fn.line(f'{ty([1, *cs], "bool")} {cname} = greater(x = {xa}, y = {xb})[name = string("{cname}")];')
        # select needs tensor operands of the full shape
        xs = x if isinstance(x, V) else None
        ys = y if isinstance(y, V) else None
        shape = cs
        for v in (xs, ys):
            if v is not None:
                shape = _bshape(shape, v.shape)
        xx = x.x if xs is not None else self._c(x)
        yy = y.x if ys is not None else self._c(y)
        return self._op(shape, f"select(a = {xx}, b = {yy}, cond = {cname})")

    # ---- channels
    def split(self, a):
        if a.C == 1:
            return [a]
        names = self.fn.split(a.x, 1, [1] * a.C, [[1, 1, *a.shape[1:]]] * a.C)
        return [V(self, n, (1, *a.shape[1:])) for n in names]

    def chunks(self, a, sizes):
        names = self.fn.split(a.x, 1, list(sizes), [[1, c, *a.shape[1:]] for c in sizes])
        return [V(self, n, (c, *a.shape[1:])) for n, c in zip(names, sizes)]

    def concat(self, vs):
        C = sum(v.C for v in vs)
        shape = (C, *vs[0].shape[1:])
        return V(self, self.fn.concat([v.x for v in vs], 1, [1, *shape]), shape)

    def mat(self, a, M, bias=None):
        M = np.asarray(M, np.float32)
        N, K = M.shape
        self._cid += 1
        wn = self.w.fp16(f"m{self._cid}", M.reshape(N, K, 1, 1))
        bn = None
        if bias is not None:
            self._cid += 1
            bn = self.w.fp16(f"mb{self._cid}", np.asarray(bias, np.float32))
        shape = (N, *a.shape[1:])
        return V(self, self.fn.conv_ex(a.x, wn, bn, [1, *shape], pad=(0, 0, 0, 0)), shape)

    def relu_basis(self, x, knots, coef, base):
        N, K = coef.shape
        h = self.mat(x, np.ones((N, 1)), bias=-np.asarray(knots, np.float64))
        h = self.relu(h)
        y = self.mat(h, coef.T, bias=np.asarray(base, np.float64))
        return self.split(y)

    def crop(self, a, top, left, h, w):
        shape = (a.C, h, w)
        bg = self.fn.ints([0, 0, top, left])
        sz = self.fn.ints([1, a.C, h, w])
        return self._op(shape, f"slice_by_size(begin = {bg}, size = {sz}, x = {a.x})")

    def pixel_shuffle(self, a, r=2):
        f = self.fn.int1(r)
        shape = (a.C // (r * r), a.shape[1] * r, a.shape[2] * r)
        return self._op(shape, f"pixel_shuffle(upscale_factor = {f}, x = {a.x})")

    def space_to_depth(self, a, r=2):
        f = self.fn.int1(r)
        shape = (a.C * r * r, a.shape[1] // r, a.shape[2] // r)
        return self._op(shape, f"space_to_depth(block_size = {f}, x = {a.x})")

    def upsample_nn(self, a, r=2):
        f = self.fn.int1(r)
        shape = (a.C, a.shape[1] * r, a.shape[2] * r)
        return self._op(shape, f"upsample_nearest_neighbor(scale_factor_height = {f}, scale_factor_width = {f}, x = {a.x})")

    def conv(self, a, W, b=None, pad=(0, 0, 0, 0), stride=(1, 1), groups=1):
        W = np.asarray(W, np.float32)
        self._cid += 1
        wn = self.w.fp16(f"cw{self._cid}", W)
        bn = None
        if b is not None:
            self._cid += 1
            bn = self.w.fp16(f"cb{self._cid}", np.asarray(b, np.float32))
        N, _, kh, kw = W.shape
        Ho = (a.shape[1] + pad[0] + pad[1] - kh) // stride[0] + 1
        Wo = (a.shape[2] + pad[2] + pad[3] - kw) // stride[1] + 1
        shape = (N, Ho, Wo)
        return V(self, self.fn.conv_ex(a.x, wn, bn, [1, *shape], pad=tuple(pad), strides=tuple(stride),
                                       groups=groups), shape)
