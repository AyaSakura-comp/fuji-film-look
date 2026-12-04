"""Build, cache and run DSL programs on the ANE.

PointKernel: a per-pixel program. Pixels are processed as a flat stream cut into tiles of TH x TW pixels
(spatial position does not matter), so any image size works without halos. Per-image parameters are
passed as a small input tensor ("z_par", [P, 1, 1]) so one compiled program serves every photo.
"""
from __future__ import annotations

import hashlib
import os
import threading

import numpy as np

import ane
from dsl import MILB, NP, V
from mil import program_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("FUJIANE_CACHE", os.path.join(ROOT, "cache", "programs"))


def compile_program(name, fns, weights):
    """fns: list of (MILB, proc_name, inputs [(name, shape)], outputs [(name, shape)]) -> ane.Program."""
    text = program_text([b.fn for b, *_ in fns])
    blob = weights.blob.finish()
    h = hashlib.sha256(text.encode() + blob).hexdigest()[:16]
    d = os.path.join(CACHE, f"{name}-{h}")
    os.makedirs(d, exist_ok=True)
    mp, wp = os.path.join(d, "model.mil"), os.path.join(d, "weight.bin")
    if not os.path.exists(mp):
        open(wp, "wb").write(blob)
        open(mp + ".tmp", "w").write(text)
        os.replace(mp + ".tmp", mp)
    procs = []
    for _, pname, ins, outs in fns:
        procs.append(dict(name=pname, inputs=[[n, [1, *s]] for n, s in ins],
                          outputs=[[n, [1, *s]] for n, s in outs]))
    return ane.Program(dict(name=name, mil="model.mil", bin="weight.bin", procs=procs), d)


class PointKernel:
    """fn(B, ins: list[V], par: V | None) -> list[V] (each [C, TH, TW]).

    in_ch / out_ch: channels per input / output. npar: length of the per-image parameter vector."""

    def __init__(self, name, fn, in_ch, out_ch, npar=0, tile=(256, 1024)):
        self.name, self.fn, self.in_ch, self.out_ch, self.npar = name, fn, list(in_ch), list(out_ch), npar
        self.th, self.tw = tile
        self.prog = None
        self.lock = threading.Lock()

    # names sort alphabetically: inputs a00_.., z_par last; outputs o00_..
    def _in_names(self):
        return [f"a{i:02d}_x" for i in range(len(self.in_ch))] + (["z_par"] if self.npar else [])

    def _out_names(self):
        return [f"o{i:02d}_y" for i in range(len(self.out_ch))]

    def build(self):
        if self.prog is not None:
            return self
        ins = [(n, (c, self.th, self.tw)) for n, c in zip(self._in_names(), self.in_ch)]
        if self.npar:
            ins.append(("z_par", (self.npar, 1, 1)))
        b = MILB("p00_main", ins)
        vs = b.ins[:len(self.in_ch)]
        par = b.ins[-1] if self.npar else None
        outs = self.fn(b, vs, par)
        assert len(outs) == len(self.out_ch), (len(outs), self.out_ch)
        onames = self._out_names()
        oshapes = []
        for v, n, c in zip(outs, onames, self.out_ch):
            assert v.shape[0] == c, (n, v.shape, c)
            if v.shape[1:] != (self.th, self.tw):  # broadcast constant outputs (rare)
                v = v + b.const(np.zeros((1, self.th, self.tw), np.float32))
            b.output(v, n)
            oshapes.append((n, (c, self.th, self.tw)))
        self.prog = compile_program(self.name, [(b, "p00_main", ins, oshapes)], b.w)
        return self

    # ---- reference
    def ref(self, arrays, par=None, dtype=np.float32):
        B = NP(dtype)
        vs = [B.input(np.asarray(a, dtype)) for a in arrays]
        p = B.input(np.asarray(par, dtype).reshape(-1, 1, 1)) if self.npar else None
        return [o.x for o in self.fn(B, vs, p)]

    # ---- ANE
    def run(self, arrays, par=None):
        """arrays: list of [C, H, W] (or [C, N]) float arrays -> list of float16 outputs, same pixel shape."""
        self.build()
        shp = arrays[0].shape[1:]
        n = int(np.prod(shp))
        T = self.th * self.tw
        flat = [np.asarray(a).reshape(a.shape[0], n) for a in arrays]
        outs = [np.empty((c, n), np.float16) for c in self.out_ch]
        p = self.prog
        inames, onames = self._in_names(), self._out_names()
        with self.lock:
            if self.npar:
                p.set("p00_main", "z_par", np.asarray(par, np.float16).reshape(1, -1, 1, 1))
            views_in = [p["p00_main", nm] for nm in inames[:len(self.in_ch)]]
            views_out = [p["p00_main", nm] for nm in onames]
            for s in range(0, n, T):
                e = min(s + T, n)
                k = e - s
                for v, f, c in zip(views_in, flat, self.in_ch):
                    vv = v.reshape(c, T) if v.flags.c_contiguous else None
                    if vv is not None:
                        vv[:, :k] = f[:, s:e]
                        if k < T:
                            vv[:, k:] = 0
                    else:
                        tmp = np.zeros((c, T), np.float16)
                        tmp[:, :k] = f[:, s:e]
                        v[...] = tmp.reshape(v.shape)
                p.eval("p00_main")
                for v, o, c in zip(views_out, outs, self.out_ch):
                    vv = v.reshape(c, T) if v.flags.c_contiguous else np.asarray(v).reshape(c, T)
                    o[:, s:e] = vv[:, :k]
        return [o.reshape((o.shape[0],) + shp) for o in outs]


class SpatialKernel:
    """A program on 2-D tiles with a halo: fn(B, ins: list[V] each [C, TH + 2h, TW + 2h], par) ->
    list[V] each [C, TH * s, TW * s] (the tile's own pixels; s = out_scale, e.g. 1, or 0.5 for a
    stride-2 program). Inputs are edge-padded by h around the image; `align` keeps tile origins on a
    multiple (2 for Bayer data so the CFA phase is the same in every tile)."""

    def __init__(self, name, fn, in_ch, out_ch, halo, npar=0, tile=(256, 512), out_scale=1, pad_mode="edge"):
        self.name, self.fn, self.in_ch, self.out_ch, self.halo = name, fn, list(in_ch), list(out_ch), halo
        self.npar, self.th, self.tw, self.os, self.pad_mode = npar, tile[0], tile[1], out_scale, pad_mode
        self.prog = None
        self.lock = threading.Lock()

    def _in_names(self):
        return [f"a{i:02d}_x" for i in range(len(self.in_ch))] + (["z_par"] if self.npar else [])

    def _out_names(self):
        return [f"o{i:02d}_y" for i in range(len(self.out_ch))]

    def _oshape(self, c):
        return (c, int(self.th * self.os), int(self.tw * self.os))

    def build(self):
        if self.prog is not None:
            return self
        h = self.halo
        ins = [(n, (c, self.th + 2 * h, self.tw + 2 * h)) for n, c in zip(self._in_names(), self.in_ch)]
        if self.npar:
            ins.append(("z_par", (self.npar, 1, 1)))
        b = MILB("p00_main", ins)
        par = b.ins[-1] if self.npar else None
        outs = self.fn(b, b.ins[:len(self.in_ch)], par)
        oshapes = []
        for v, n, c in zip(outs, self._out_names(), self.out_ch):
            assert v.shape == self._oshape(c), (n, v.shape, self._oshape(c))
            b.output(v, n)
            oshapes.append((n, v.shape))
        self.prog = compile_program(self.name, [(b, "p00_main", ins, oshapes)], b.w)
        return self

    def _tiles(self, H, W):
        for y in range(0, H, self.th):
            for x in range(0, W, self.tw):
                yield y, x

    def _padded(self, arrays):
        h = self.halo
        ph = [(0, 0), (h, h + self.th), (h, h + self.tw)]  # extra bottom/right so edge tiles are full
        return [np.pad(np.asarray(a), ph, mode=self.pad_mode) for a in arrays]

    def ref(self, arrays, par=None, dtype=np.float32):
        """Whole-image NumPy reference through the same tiling (slow; use on crops)."""
        return self._run(arrays, par, np_dtype=dtype)

    def run(self, arrays, par=None):
        self.build()
        return self._run(arrays, par)

    def _run(self, arrays, par, np_dtype=None):
        H, W = arrays[0].shape[1:]
        h = self.halo
        pad = self._padded(arrays)
        s = self.os
        outs = [np.zeros((c, int(H * s), int(W * s)), np.float32 if np_dtype else np.float16) for c in self.out_ch]
        TH, TW = self.th + 2 * h, self.tw + 2 * h
        if np_dtype is None:
            p = self.prog
            if self.npar:
                p.set("p00_main", "z_par", np.asarray(par, np.float16).reshape(1, -1, 1, 1))
            vin = [p["p00_main", n] for n in self._in_names()[:len(self.in_ch)]]
            vout = [p["p00_main", n] for n in self._out_names()]
        else:
            B = NP(np_dtype)
            pv = B.input(np.asarray(par, np_dtype).reshape(-1, 1, 1)) if self.npar else None
        with self.lock:
            for y, x in self._tiles(H, W):
                tiles = [a[:, y:y + TH, x:x + TW] for a in pad]
                if np_dtype is None:
                    for v, t in zip(vin, tiles):
                        v[0] = t
                    p.eval("p00_main")
                    res = [np.asarray(v[0]) for v in vout]
                else:
                    res = [o.x for o in self.fn(B, [B.input(t) for t in tiles], pv)]
                oy, ox = int(y * s), int(x * s)
                for o, r in zip(outs, res):
                    hh = min(r.shape[1], o.shape[1] - oy)
                    ww = min(r.shape[2], o.shape[2] - ox)
                    o[:, oy:oy + hh, ox:ox + ww] = r[:, :hh, :ww]
        return outs
