"""The colour part of a Fuji look as two ANE point programs (one compiled program per look, reused for
every photo; per-photo values come in through z_par).

  P1  scene-linear Rec.2020 (after colour calibration) -> colorzones "reds first" -> color balance rgb
      -> sigmoid -> display-linear Rec.2020            z_par = [chroma_global, saturation_global,
                                                                chroma_highlights, saturation_highlights, shadows_Y]
  (local contrast / shadows & highlights run between P1 and P2: spatial programs)
  P2  colorzones (hue) -> colorzones (highlight shoulder) -> vignette -> rgb curve -> colorout sRGB
      inputs: rgb [3], vignette weight [1]           z_par = [k]  (night chroma_keep)
"""
from __future__ import annotations

import numpy as np

import color
import params as P
from kernel import PointKernel

P1_PAR = ("chroma_global", "saturation_global", "chroma_highlights", "saturation_highlights", "shadows_Y")


def p1_fn(st):
    def fn(B, ins, par):
        x = ins[0]
        pv = B.split(par)
        dyn = dict(zip(P1_PAR, pv))
        if st["cz_pre"] is not None:
            x = color.colorzones(B, x, st["cz_pre"], hdr=True)
        x = color.colorbalancergb(B, x, st["cb"], dyn=dyn)
        x = color.sigmoid(B, x, st["sg"])
        return [x]
    return fn


def p2_fn(st, srgb=True):
    vb, _ = st["vignette"]

    def fn(B, ins, par):
        x, w = ins
        k = par if par.shape[0] == 1 else B.split(par)[0]
        # colorzones (hue) -> colorzones (highlight shoulder): one Lab conversion, like darktable
        x = color.colorzones_chain(B, x, [st["cz"]] + ([st["hi"]] if st["hi"] is not None else []), k=k)
        x = color.vignette(B, x, w, dict(brightness=vb, saturation=-0.10))
        x = color.rgbcurve(B, x, st["rc"])
        return [color.colorout_srgb(B, x) if srgb else x]
    return fn


def p1_par(dyn):
    return np.array([dyn[k] for k in P1_PAR], np.float32)


def p2_par(dyn):
    return np.array([dyn["k"]], np.float32)


def build(look="street", s=1.0, tile=(256, 1024)):
    st, _, _ = P.look_setup(look, s=s)
    p1 = PointKernel(f"{look}-p1", p1_fn(st), [3], [3], npar=len(P1_PAR), tile=tile)
    p2 = PointKernel(f"{look}-p2", p2_fn(st), [3, 1], [3], npar=1, tile=tile)
    return st, p1, p2


def vignette_weight(st, H, W):
    vb, (vs, vf) = st["vignette"]
    return P.vignette_weight(P.vignette(vb, vs, vf, W=W, H=H), H, W)[None]
