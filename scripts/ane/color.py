"""darktable colour modules of the Fuji looks in the DSL (one code path: NumPy reference + ANE MIL).

Spec: darktable Duo's Metal ports (validated vs darktable-cli 5.6.2): Core/Shaders/ColorZones.metal,
ColorBalanceRGB.metal (darktable UCS saturation), Sigmoid.metal (per channel), Vignette.metal,
RGBCurve.metal; colour helpers DTColorSpace.h. Colour values travel as one [3, H, W] tensor (linear
Rec.2020, darktable's working space); 1-D LUTs are evaluated as piecewise-linear ReLU bases (1x1 convs).
"""
from __future__ import annotations

import math

import numpy as np

import params as P
from dsl import TINY, V

TWO_PI = 2 * math.pi
LAB_EPS = 216.0 / 24389.0
LAB_KAPPA = 24389.0 / 27.0


# ------------------------------------------------------------------ helpers
def rgb3(B, v):
    return B.split(v)


def lab_f(B, rgb):
    """linear Rec.2020 -> the CIE Lab f() of X / Xn, Y / Yn, Z / Zn (D50), [3]."""
    M = np.diag([1 / 0.9642, 1.0, 1 / 0.8249]) @ P.WORK["matrix_in"]
    x = B.mat(rgb, M)
    cub = B.pos_pow(x, 1.0 / 3.0)
    lin = x * (LAB_KAPPA / 116.0) + 16.0 / 116.0
    return B.where_gt(x, LAB_EPS, cub, lin)


def lab_f_inv_delta(B, f0, df):
    """g(f0 + df) - g(f0) for g = darktable's Lab f^-1 (cube above t = 6/29, linear below), precise for small df,
    one branch-free path: g(f) = max(f, t)^3 + (min(f, t) - t) 116 / kappa, and with e = t - f0
    du = max(f1, t) - max(f0, t) = max(df - max(e, 0), min(e, 0)), dv = min(f1, t) - min(f0, t) =
    min(df - min(e, 0), max(e, 0)); u^3 difference = du (3 u0 (u0 + du) + du^2)."""
    t = 0.20689655172413796
    e = f0 * -1.0 + t
    ep, en = B.maximum(e, 0.0), B.minimum(e, 0.0)
    du = B.maximum(df - ep, en)
    dv = B.minimum(df - en, ep)
    u0 = B.maximum(f0, t)
    return du * ((u0 + du) * u0 * 3.0 + du * du) + dv * (116.0 / LAB_KAPPA)


def lab_from_rgb(B, rgb):
    """linear Rec.2020 -> CIE Lab D50 (darktable dt_XYZ_to_Lab). Returns [3] tensor (L, a, b)."""
    M = np.diag([1 / 0.9642, 1.0, 1 / 0.8249]) @ P.WORK["matrix_in"]
    x = B.mat(rgb, M)
    cub = B.pos_pow(x, 1.0 / 3.0)
    lin = x * (LAB_KAPPA / 116.0) + 16.0 / 116.0
    f = B.where_gt(x, LAB_EPS, cub, lin)
    return B.mat(f, [[0, 116, 0], [500, -500, 0], [0, 200, -200]], bias=[-16, 0, 0])


def rgb_from_lab(B, lab):
    """CIE Lab D50 -> linear Rec.2020 (dt_Lab_to_XYZ then matrix_out)."""
    f = B.mat(lab, [[1 / 116, 1 / 500, 0], [1 / 116, 0, 0], [1 / 116, 0, -1 / 200]], bias=[16 / 116] * 3)
    cube = f * f * f
    lin = f * (116.0 / LAB_KAPPA) - 16.0 / LAB_KAPPA
    xyz = B.where_gt(f, 0.20689655172413796, cube, lin)
    M = P.WORK["matrix_out"] @ np.diag([0.9642, 1.0, 0.8249])
    return B.mat(xyz, M)


def lut_knots_periodic(lut, n, lo=-math.pi, hi=math.pi, to_index=None):
    """Sample a periodic LUT at n+1 uniform knots over [lo, hi] (angle domain)."""
    xs = np.linspace(lo, hi, n + 1)
    return xs, np.array([to_index(x) for x in xs])


def colorzones_lookup(lut, sel):
    """darktable colorzones lookup(): linear interpolation in the 65536 LUT."""
    fi = 65536.0 * np.asarray(sel, np.float64)
    ti = np.clip(fi, -1e7, 1e7).astype(np.int64)
    b0 = np.clip(ti, 0, 65535)
    b1 = np.clip(ti + 1, 0, 65535)
    f = fi - b0
    return lut[b1] * f + lut[b0] * (1 - f)


# ------------------------------------------------------------------ color zones
def _const_lut(lut):
    return lut is not None and float(np.ptp(lut)) < 1e-7


def colorzones(B, rgb, cz, k=None, hdr=False):
    """process_v3 mode "smooth" (darktable colorzones v5, splines v2). cz from params.colorzones_hue /
    colorzones_hi; k: per-photo scalar (V or float) for the dynamic chroma part Cn; hdr: scene-linear input
    (Lab a, b up to ~1000: the chroma is computed on a / 16, b / 16 so the squares fit fp16). The catmull-rom
    curves are evaluated exactly as piecewise cubics (darktable samples them into 64k LUTs)."""
    return colorzones_chain(B, rgb, [cz], k=k, hdr=hdr)


def colorzones_chain(B, rgb, czs, k=None, hdr=False):
    """Consecutive colorzones instances on one Lab conversion (darktable passes the Lab buffer straight from
    one Lab module to the next). output = input + M (XYZ(Lab') - XYZ(Lab)), the change accumulated from
    small quantities (fp16: no Lab round trip error on colours that do not change)."""
    f0 = lab_f(B, rgb)
    L, a, b = B.split(B.mat(f0, [[0, 116, 0], [500, -500, 0], [0, 200, -200]], bias=[-16, 0, 0]))
    dL = da = db = None
    for cz in czs:
        Lc = L if dL is None else L + dL
        ac = a if da is None else a + da
        bc = b if db is None else b + db
        r = _cz_change(B, Lc, ac, bc, cz, k, hdr)
        if r is None:
            continue
        dL1, da1, db1 = r
        dL = dL1 if dL is None else (dL if dL1 is None else dL + dL1)
        da = da1 if da is None else (da if da1 is None else da + da1)
        db = db1 if db is None else (db if db1 is None else db + db1)
    if dL is None and da is None and db is None:
        return rgb
    fy = dL * (1.0 / 116.0) if dL is not None else L * 0.0
    dfx = fy if da is None else fy + da * (1 / 500.0)
    dfz = fy if db is None else fy - db * (1 / 200.0)
    dg = lab_f_inv_delta(B, f0, B.concat([dfx, fy, dfz]))
    M = P.WORK["matrix_out"] @ np.diag([0.9642, 1.0, 0.8249])
    return rgb + B.mat_hl(dg, M)


def _cz_change(B, L, a, b, cz, k, hdr):
    """One colorzones instance on Lab (L, a, b) -> (dL, da, db) (None = unchanged), or None."""
    hue = cz["channel"] == 2
    pcs = cz["pieces"]
    names, curves_in, scale, offset, consts = [], [], [], [], {}
    for nm, f, off in (("L", 1.0, -0.5), ("C", 2.0, 0.0), ("Cn", 2.0, 0.0), ("h", 1.0, -0.5)):
        if pcs.get(nm) is not None:
            names.append(nm)
            curves_in.append(P.pieces_shift(pcs[nm], 0.5) if hue else pcs[nm])
            scale.append(f)
            offset.append(off)
        elif cz.get(nm) is not None and _const_lut(cz[nm]):
            consts[nm] = f * float(cz[nm][0]) + off
    curves = {}
    if names:
        if hue:
            C = B.hypot(a, b, 16.0 if hdr else 1.0)
            v = B.atan2(b, a) * (1.0 / TWO_PI) + 0.5           # hue - 0.5 (mod 1), continuous in [0, 1]
        else:
            assert "L" not in names and "h" not in names, "only the chroma-by-lightness curve is ported"
            v = B.clip(L * (1 / 100.0), 0.0, 1.0)
        basis = P.cubic_basis(curves_in, scale=scale, offset=offset)
        curves = dict(zip(names, B.pcubic(v, basis)))
    curves.update({n: c for n, c in consts.items() if abs(c) > 1e-9 or n == "C"})
    if not curves:
        return None
    if hue:
        t = 1.0 - C * (1 / 128.0)
        keep = 1.0 - t * t                                      # 1 - blend
    dL = None
    if "L" in curves:
        Lm = curves["L"] * keep if hue else curves["L"]
        mL = B.exp2(B.clip(Lm * 4.0, -15.0, 15.0))
        dL = B.clip(L * (mL - 1.0), -6e4, 6e4)
    Cm = curves.get("C", 1.0)
    if "Cn" in curves:
        Cm = curves["Cn"] * (1.0 if k is None else k) + Cm
    dC = (Cm - 1.0) if isinstance(Cm, V) else (Cm - 1.0 if abs(Cm - 1.0) > 1e-9 else None)
    da = db = None
    if "h" in curves:
        phi = (curves["h"] * keep if hue else curves["h"]) * TWO_PI
        sh2 = B.sin(phi * 0.5)
        Cc1 = sh2 * sh2 * -2.0 if dC is None else dC - Cm * (sh2 * sh2 * 2.0)   # Cm cos(phi) - 1
        Cs = B.sin(phi) if dC is None else Cm * B.sin(phi)                   # Cm sin(phi)
        da, db = a * Cc1 - b * Cs, a * Cs + b * Cc1
    elif dC is not None:
        da, db = a * dC, b * dC
    if dL is None and da is None:
        return None
    return dL, da, db


# ------------------------------------------------------------------ color balance rgb (darktable UCS)
D65_R, D65_G = 0.21902143, 0.54371398


def _LMS_to_Yrg(B, LMS):
    """[3] LMS -> (Y, r, g) list."""
    Y = B.mat(LMS, [[0.68990272, 0.34832189, 0.0]])
    s = B.mat(LMS, [[1.0, 1.0, 1.0]])
    rg = B.mat(LMS, P.LMS_to_FILMLIGHT_RGB[:2])              # unnormalised r, g
    # darktable: LMS / (L + M + S), 0 when the sum is 0. In fp16 the reciprocal of a tiny sum overflows:
    # below 1e-4 (~ -13 EV, the sigmoid's black floor) the pixel is taken as neutral (D65 white).
    ok = B.abs(s)
    inv = B.recip(B.where_gt(ok, 1e-4, s, 1.0))
    r, g = B.split(rg * inv)
    return Y, B.where_gt(ok, 1e-4, r, D65_R), B.where_gt(ok, 1e-4, g, D65_G)


def _Yrg_to_LMS(B, Y, r, g):
    rgb = B.concat([r, g, 1.0 - r - g])
    lms = B.mat(rgb, P.FILMLIGHT_RGB_to_LMS)
    den = B.mat(lms, [[0.68990272, 0.34832189, 0.0]])
    a = B.where_gt(B.abs(den), 0.0, Y / B.where_gt(B.abs(den), 0.0, den, 1.0), 0.0)
    return lms * a


def _opacities(B, Y, cb):
    x = B.pos_pow(Y, 0.4101205819200422)
    mgf = cb["mask_grey_fulcrum"]
    xo = x - mgf
    xn = xo * (1.0 / mgf)
    # 1 / (1 + exp(z)) = 0.5 - 0.5 tanh(z / 2): the ANE's tanh is accurate, its sigmoid is not
    alpha = 0.5 - 0.5 * B.tanh(B.clip(xn * (0.5 * cb["shadows_weight"]), -40.0, 40.0))
    beta = 0.5 + 0.5 * B.tanh(B.clip(xn * (0.5 * cb["highlights_weight"]), -40.0, 40.0))
    e = B.exp2(xo * xo * (-cb["midtones_weight"] / 4.0 / math.log(2.0)))
    oa, ob = 1.0 - alpha, 1.0 - beta
    gamma = e * (oa * oa) * (ob * ob) * 8.0
    return alpha, gamma, beta


def _dot_op(alpha, gamma, beta, v, base=0.0):
    """base + alpha v0 + gamma v1 + beta v2; coefficients may be floats or per-photo scalars (V)."""
    out = base
    for o, k in ((alpha, v[0]), (gamma, v[1]), (beta, v[2])):
        if isinstance(k, V):
            out = o * k + out
        elif abs(k) > 0:
            out = o * float(k) + out
    return out


def _vmax(B, x, lo):
    return B.maximum(x, lo) if isinstance(x, V) else max(x, lo)


def colorbalancergb(B, rgb, cb, dyn=None, gamut_knots=0):
    """darktable color balance rgb (v5, darktable UCS saturation) rewritten for fp16: every quantity that
    is near zero for neutral colours (Yrg r - r_white, xy - xy_white, UCS U*, V*) is produced directly
    by one 1x1 conv as a difference from white (no cancellation), the second Yrg round trip is a scale
    of LMS, and colourfulness is a scaled hypot (no squares in the fp16 subnormal range, which the ANE
    flushes to zero). Algebraically identical to darktable's process().

    dyn: per-photo scalars (V) overriding chroma_global, saturation_global, chroma_highlights,
    saturation_highlights, shadows_Y (the values the night plan / shadow lift change)."""
    dyn = dyn or {}
    chroma = [cb["chroma"][0], cb["chroma"][1], dyn.get("chroma_highlights", cb["chroma"][2])]
    saturation = [cb["saturation"][0], cb["saturation"][1], dyn.get("saturation_highlights", cb["saturation"][2])]
    FILM, FILM_INV = P.LMS_to_FILMLIGHT_RGB, P.FILMLIGHT_RGB_to_LMS
    ones = np.ones(3)
    pix = B.maximum(rgb, 0.0)
    inM = np.asarray(cb["in_m"])
    # Y (Yrg), L + M + S, (r - r_white) (L + M + S), (g - g_white) (L + M + S): one conv from the pixel
    W1 = np.stack([YRG_Y @ inM, ones @ inM, (FILM[0] - D65_R * ones) @ inM, (FILM[1] - D65_G * ones) @ inM])
    Y, s, nr, ng = B.split(B.mat_hl(pix, W1))
    inv = B.recip(B.where_gt(s, 1e-4, s, 1.0))
    rr, gg = nr * inv, ng * inv                          # r - r_white, g - g_white (tiny sums -> ~neutral)
    Y = B.maximum(Y, 0.0)
    alpha, gamma, beta = _opacities(B, Y, cb)
    hr = cb["hue_rot"]
    if abs(hr[0] - 1) > 1e-7 or abs(hr[1]) > 1e-7:
        rr, gg = rr * hr[0] + gg * hr[1], rr * hr[2] + gg * hr[3]
    cf = 1.0 + _dot_op(alpha, gamma, beta, chroma, dyn.get("chroma_global", cb["chroma_global"]))
    if abs(cb["vibrance"]) > 0:
        cf = cf + (1.0 - B.pos_pow(B.hypot(rr, gg, 1.0 / 16), abs(cb["vibrance"]))) * cb["vibrance"]
    f = _vmax(B, cf, 0.0)
    # gamut_check_Yrg as a limit on the chroma factor: r, g, 1 - r - g >= 0
    big = 1e4
    lim_r = B.where_gt(-1e-4, rr, (-D65_R) / B.minimum(rr, -1e-4), big)
    lim_g = B.where_gt(-1e-4, gg, (-D65_G) / B.minimum(gg, -1e-4), big)
    t = rr + gg
    lim_s = B.where_gt(t, 1e-4, (1.0 - D65_R - D65_G) / B.maximum(t, 1e-4), big)
    f = B.minimum(B.minimum(lim_r, lim_g), B.minimum(lim_s, f))
    rr, gg = rr * f, gg * f
    # Yrg -> LMS -> grading RGB: grading RGB = (r, g, 1 - r - g) * Y / (Yrg luminance of that lms)
    rg = B.concat([rr, gg])
    Dm = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    wv = np.array([D65_R, D65_G, 1 - D65_R - D65_G])
    den = B.mat_hl(rg, [YRG_Y @ FILM_INV @ Dm], bias=[YRG_Y @ FILM_INV @ wv])
    Yd = Y / B.maximum(den, 1e-4)
    go = np.asarray(cb["global_offset"])
    oa, ob = 1.0 - alpha, 1.0 - beta
    hi = np.asarray(cb["highlights"])
    sY = dyn.get("shadows_Y")
    sh = np.asarray(cb["shadows"]) if sY is None else np.asarray(cb["shadows_base"])
    mid = np.asarray(cb["midtones"])
    wf = cb["white_fulcrum"]
    # after the grading: LMS = FILM_INV RGB; Yrg Y; XYZ = LMS_to_XYZ LMS; (X + Y + Z, X - x_w S, Y - y_w S)
    MX = P.LMS_2006_D65_to_XYZ_D65 @ FILM_INV
    # + the pipeline RGB of the graded colour (out_m XYZ): the UCS stage returns it scaled plus a correction
    W2 = np.concatenate([np.stack([YRG_Y @ FILM_INV, MX[1], ones @ MX, (np.array([1 - XW, -XW, -XW])) @ MX,
                                   (np.array([-YW, 1 - YW, -YW])) @ MX]), np.asarray(cb["out_m"]) @ MX])
    if not np.any(np.abs(go) > 0) and not np.any(np.abs(mid - 1) > 1e-7):
        # RGB_i = Yd mult_i (w_i + delta_i), mult_i = m0 + ob alpha e_i + beta f_i with e = shadows - 1,
        # f = highlights - 1, m0 = 1 + ob alpha shadows_Y: W2 RGB / Yd is bilinear in (m0, ob alpha, beta) x
        # (1, r - r_w, g - g_w) -> one conv from those 9 features (the chroma never sits in a large RGB).
        e, fh = sh - 1.0, hi - 1.0
        oba = ob * alpha
        m0 = 1.0 if sY is None else oba * sY + 1.0
        cols, feats, bias = [], [], np.zeros(8)
        for gfac, vec in ((m0, np.ones(3)), (oba, e), (beta, fh)):
            c0 = W2 @ (vec * wv)                     # x 1
            cr = W2 @ (vec * Dm[:, 0])               # x (r - r_w)
            cg = W2 @ (vec * Dm[:, 1])               # x (g - g_w)
            if isinstance(gfac, V):
                feats += [gfac, gfac * rr, gfac * gg]
                cols += [c0, cr, cg]
            else:
                bias += gfac * c0
                feats += [rr, gg]
                cols += [gfac * cr, gfac * cg]
        Q = B.mat_hl(B.concat(feats), np.stack(cols, 1), bias=bias)
        Y2, Yx, S, ndx, ndy, rgbm = B.chunks(Q, [1, 1, 1, 1, 1, 3])
        Y2, Yx, rgbm = Y2 * Yd, Yx * Yd, rgbm * Yd
    else:
        rgbv = B.mat_hl(rg, Dm, bias=wv)
        mult = B.concat([ob * (oa + alpha * float(sh[i]) + (alpha * sY if sY is not None else 0.0))
                         + beta * float(hi[i]) for i in range(3)])
        RGB = (rgbv * Yd + B.const(go.reshape(3, 1, 1))) * mult if np.any(np.abs(go) > 0) else rgbv * (Yd * mult)
        if np.any(np.abs(mid - 1) > 1e-7):
            sg_ = B.sign(RGB)
            a = B.abs(RGB) * (1.0 / wf)
            RGB = sg_ * B.concat([B.pos_pow(ai, float(mid[i])) for i, ai in enumerate(B.split(a))]) * wf
        Y2, Yx, S, ndx, ndy, rgbm = B.chunks(B.mat_hl(RGB, W2), [1, 1, 1, 1, 1, 3])
    ratio = None
    if abs(cb["midtones_Y"] - 1) > 1e-7 or abs(cb["contrast"] - 1) > 1e-7:
        gf = cb["grey_fulcrum"]
        Y2p = B.maximum(Y2, 1e-6)
        Yn = Y2p
        if abs(cb["midtones_Y"] - 1) > 1e-7:
            Yn = B.pos_pow(Yn * (1 / wf), cb["midtones_Y"]) * wf
        if abs(cb["contrast"] - 1) > 1e-7:
            Yn = B.pos_pow(Yn * (1 / gf), cb["contrast"]) * gf
        ratio = Yn / Y2p
    if ratio is not None:
        Yx, rgbm = Yx * ratio, rgbm * ratio
    invS = B.recip(B.where_gt(S, 1e-4, S, 1.0))
    dx, dy = ndx * invS, ndy * invS
    return B.maximum(_ucs_saturation(B, dx, dy, Yx, rgbm, cb, alpha, gamma, beta, gamut_knots, saturation,
                                     dyn.get("saturation_global", cb["saturation_global"])), 0.0)


YRG_Y = np.array([0.68990272, 0.34832189, 0.0])
XW, YW = P.D65XY
UV_XF = np.array([-0.783941002840055, 0.745273540913283, 0.318707282433486])
UV_YF = np.array([0.277512987809202, -0.205375866083878, 2.16743692732158])
UV_OF = np.array([0.153836578598858, -0.165478376301988, 0.291320554395942])
UV_FAC = (1.39656225667, 1.4513954287)
UV_HALF = (1.49217352929, 1.52488637914)
UV_M = np.array([[-1.124983854323892, -0.980483721769325], [1.86323315098672, 1.971853092390862]])
UV_MI = np.array([[-5.037522385190711, -2.504856328185843], [4.760029407436461, 2.874012963239247]])
UF = P.UCS_UF
VF = P.UCS_VF
OF = P.UCS_OF
L_RANGE = 2.098883786377
CB_EXP = 1.33654221029386


def _ucs_saturation(B, dx, dy, Yv, rgb_in, cb, alpha, gamma, beta, gamut_knots, saturation, sat_global):
    """dt UCS saturation / brilliance + gamut soft clip on (x - x_w, y - y_w, Y) of the graded colour whose
    pipeline RGB is rgb_in; returns pipeline RGB (before the >= 0 clamp)."""
    Lw = cb["L_white"]
    # xy -> UCS. UVD = xf x + yf y + of = xf dx + yf dy + UVD(white); U* = UVD.x / D; the compression
    # s(U*) = fac U* / (|U*| + half) = (fac / half) U* + corr; UV' = UV_M s. UV_M and the xy -> U*V* map are
    # both ill-conditioned (cond ~25) but their product is not (1.8): the linear part of UV' comes from
    # (dx, dy) in one conv, the 2nd-order correction from U*, V*.
    dxy = B.concat([dx, dy])
    UVD = B.mat_hl(dxy, np.stack([UV_XF, UV_YF], 1), bias=UV_XF * XW + UV_YF * YW + UV_OF)
    U, V, D = B.split(UVD)
    D = B.where_gt(D, 0.0, B.maximum(D, 1e-4), B.minimum(D, -1e-4))
    invD = B.recip(D)
    U, V = U * invD, V * invD
    kd = np.diag([UV_FAC[0] / UV_HALF[0], UV_FAC[1] / UV_HALF[1]])
    A = UV_M @ kd @ np.stack([UV_XF, UV_YF], 1)[:2]
    a0 = UV_M @ kd @ (UV_XF * XW + UV_YF * YW + UV_OF)[:2]
    aU, aV = B.abs(U), B.abs(V)
    cU = U * aU * (-UV_FAC[0] / UV_HALF[0]) / (aU + UV_HALF[0])
    cV = V * aV * (-UV_FAC[1] / UV_HALF[1]) / (aV + UV_HALF[1])
    UVp = B.mat_hl(dxy, A, bias=a0) * invD + B.mat(B.concat([cU, cV]), UV_M)
    Up, Vp = B.split(UVp)
    Mlen = B.hypot_mm(Up, Vp)                            # colourfulness M (darktable: sqrt(M2))
    Mpos = B.maximum(Mlen, TINY)
    cosH, sinH = Up / Mpos, Vp / Mpos
    Yc = B.clip(Yv, 0.0, 6e4)
    Yh = B.pos_pow(Yc, 0.631651345306265)
    Ls = Yh * L_RANGE / (Yh + 1.12426773749357)
    J = Ls * (1 / Lw)
    C = B.pos_pow(Ls, 0.6523997524738018) * B.pos_pow(Mlen, 2 * 0.6007557017508491) * (15.932993652962535 / Lw)
    # JCH -> HCB -> saturation -> gamut -> JCH in ratio form: every quantity below is (new / old - 1), so a
    # colour the module leaves alone comes out unchanged and small changes keep fp16 precision (darktable
    # computes absolute J, C, M and pow()s them back and forth; on the ANE each pow costs up to ~8 ulps).
    Ce = B.pos_pow(C, CB_EXP)
    Bb = J * (Ce + 1.0)
    rad = B.hypot(C, Bb)
    radp = B.where_gt(rad, 0.0, rad, 1.0)
    sin_T = B.where_gt(rad, 0.0, C / radp, 0.0)
    cos_T = B.where_gt(rad, 0.0, Bb / radp, 0.0)
    Pp = B.maximum(C, 1e-4)
    # a = 1 + dlt (saturation), soft-clipped at max_a = hypot(P, W) / P (W = sin_T C + cos_T Bb = rad)
    dlt = _vmax(B, _dot_op(alpha, gamma, beta, saturation, sat_global), -1.0)
    if isinstance(dlt, (int, float)):
        dlt = B.const(np.full((1, 1, 1), dlt, np.float32))
    max_a = B.hypot(Pp, rad) / Pp
    soft = max_a * 0.5
    zc = B.clip(((dlt + 1.0) - soft) / B.maximum(soft, 1e-3), 0.0, 20.0)
    ec = B.exp2(zc * (-1.0 / math.log(2.0)))
    dlt = B.where_gt(dlt + 1.0, soft, (soft - 1.0) + (1.0 - ec) * soft, dlt)
    # Wn / W = sqrt(1 - (P / W)^2 (2 dlt + dlt^2)) = 1 + om
    tt = (Pp / radp) * (Pp / radp) * (dlt * (dlt + 2.0))
    om = (tt * -1.0) / (B.sqrt(B.maximum(1.0 - tt, 0.0)) + 1.0)
    br = cb["brilliance"]
    if np.any(np.abs(br) > 0) or abs(cb["brilliance_global"]) > 0:
        bm1 = _vmax(B, _dot_op(alpha, gamma, beta, br, cb["brilliance_global"]), -1.0)
        om = om * (bm1 + 1.0) + bm1
    # Cn = C (1 + om) + dlt cos_T P, Bn = Bb (1 + om) - dlt sin_T P
    rC = B.maximum(om + dlt * cos_T, -1.0)                 # P / max(C, 1e-4) = 1
    rB = B.clip(om - dlt * sin_T * B.minimum(Pp / B.where_gt(Bb, 1e-6, Bb, 1.0), 1e4), -1.0, 1e4)
    Cn = C * (rC + 1.0)
    Bn = Bb * (rB + 1.0)
    Jn = Bn / (B.pos_pow(Cn, CB_EXP) + 1.0)
    if gamut_knots:
        xs, ys = cb["gamut_pwl"] if "gamut_pwl" in cb else _gamut_lut_knots(cb["gamut_lut"], gamut_knots)
        maxcf_pow = B.pos_pow(B.pwl(B.atan2(Vp, Up), xs, ys)[0], 0.6007557017508491)
    else:
        # d = (H + pi) / 511 only needs ~1e-5 rad: a 3rd-order atan (|err| < 2e-3 rad -> 4e-6 after / 511)
        d = _atan2_lo(B, sinH, cosH) * (1.0 / 511.0) + math.pi / 511.0
        cw = cosH - d * sinH
        sw = sinH + d * cosH
        uv1 = B.mat(B.concat([cw, sw]), P.UCS_UV_MI)
        u1, v1 = B.split(uv1)
        au, av = B.split(B.abs(uv1))
        F = B.concat([u1 * av, v1 * au, au * av, uv1, au, av])
        bq = B.split(B.mat(F, cb["gamut_coeffs"]))
        bb, q = B.concat(bq[:3]), B.concat(bq[3:])
        Dq = bb * bb - q
        s_ = B.where_gt(Dq, 0.0, bb + B.sqrt(Dq), 0.0)
        s0, s1, s2 = B.split(s_)
        s_max = B.maximum(B.maximum(s0, s1), s2)
        maxcf_pow = B.pow(B.maximum(s_max, 1e-3), -2 * 0.6007557017508491)   # (1 / s^2)^0.6
    maxC = B.pos_pow(Jn * Lw, 0.6523997524738018) * maxcf_pow * (15.932993652962535 / Lw)
    Bg = Jn * (B.pos_pow(maxC, CB_EXP) + 1.0)
    Sg = B.where_gt(Bg, 0.0, maxC / B.where_gt(Bg, 0.0, Bg, 1.0), 0.0)
    S = B.where_gt(Bn, 0.0, Cn / B.where_gt(Bn, 0.0, Bn, 1.0), 0.0)
    # soft clip of S at (0.8 Sg, Sg) as a ratio S' / S - 1
    sft, nrm = Sg * 0.8, Sg * 0.2
    zg = B.clip((S - sft) / B.maximum(nrm, 1e-3), 0.0, 20.0)
    eg = B.exp2(zg * (-1.0 / math.log(2.0)))
    rS = B.where_gt(S, sft, (sft + (1.0 - eg) * nrm) / B.where_gt(S, 0.0, S, 1.0) - 1.0, 0.0)
    rC2 = rC + rS + rC * rS                                  # C2 / C - 1
    # J2 / J = (Bn / Bb) (C^e + 1) / (C2^e + 1) = (1 + rB) / (1 + q)
    q = Ce * _pow1p_m1(B, rC2, CB_EXP) / (Ce + 1.0)
    rL = (rB - q) / (q + 1.0)                                # Ls2 / Ls - 1
    # Y = (c Ls / (LR - Ls))^p, c Ls / (LR - Ls) = Yh: Yo / Y = (1 + rL (1 + g) / (1 - rL g))^p, g = Yh / c
    g = Yh * (1.0 / 1.12426773749357)
    u = rL * (g + 1.0) / B.maximum(1.0 - rL * g, 1e-3)
    fY = B.minimum(_pow1p_m1(B, u, 1.5831518565279648) + 1.0, 6e4)       # Yo / Y
    Yo = Yc * fY
    # M ~ (C / Ls^0.652)^0.8323: Mm / M = (1 + rC2)^0.8323 (1 + rL)^-0.543
    a1 = _pow1p_m1(B, rC2, 0.8322850678616855)
    a2 = _pow1p_m1(B, rL, -0.6523997524738018 * 0.8322850678616855)
    rM = a1 + a2 + a1 * a2                                   # M_out / M_in - 1 (hue kept)
    # output = rgb_in Yo / Y + Yo out_m (c_out - c_in), c = (x, y, z) / y. UV' scales by 1 + rM, so does
    # U* = UV_MI UV'; the uncompressed U = half U* / (fac - |U*|) then changes by exactly
    # dU = rM U (|U| + half) / (half - rM |U|), and (x - x_w) D, (y - y_w) D, D are linear in (U, V): only
    # the change goes through the inverse transform (a colour the stage leaves alone is passed through).
    # the changes are carried x SC (= 1024): small products would otherwise land in the fp16 subnormal
    # range, which the ANE flushes to zero, and get amplified by the divisions below
    SC = 1024.0
    dUs = []
    for Uc, h in ((U, UV_HALF[0]), (V, UV_HALF[1])):
        aUc = B.abs(Uc)
        dUs.append(B.clip((Uc * SC) * (aUc + h) * rM, -2 * SC, 2 * SC) / B.maximum(h - rM * aUc, 0.05))
    Nm = np.array([[UF[0] - XW * UF[2], VF[0] - XW * VF[2]], [UF[1] - YW * UF[2], VF[1] - YW * VF[2]], [UF[2], VF[2]]])
    dnx, dny, ddd = B.split(B.mat_hl(B.concat(dUs), Nm))     # x SC
    dd0 = B.mat_hl(B.concat([U, V]), Nm[2:], bias=[OF[2]])
    den = dd0 + ddd * (1.0 / SC)
    den = B.where_gt(den, 0.0, B.maximum(den, 1e-4), B.minimum(den, -1e-4))
    ex = (dnx - dx * ddd) / den                              # (x_out - x_in) SC
    ey = (dny - dy * ddd) / den
    xi, yi = dx + XW, B.maximum(dy + YW, 1e-3)
    zi = (1.0 - XW - YW) - dx - dy
    w = Yo / (B.maximum(yi + ey * (1.0 / SC), 1e-3) * yi)
    dcx = ((ex * yi - xi * ey) * w) * (1.0 / SC)             # Yo (x_o / y_o - x_i / y_i)
    dcz = (((ex + ey) * yi + zi * ey) * w) * (-1.0 / SC)     # Yo (z_o / y_o - z_i / y_i)
    om_ = np.asarray(cb["out_m"])
    fYp = B.where_gt(Yv, 0.0, fY, 0.0)
    return rgb_in * fYp + B.mat(B.concat([dcx, dcz]), om_[:, [0, 2]])


def _pow1p_m1(B, r, p):
    """(1 + r)^p - 1, precise for small r (3-term binomial series below |r| < 1/32: error < 1e-7), r >= -1."""
    c1, c2 = p, p * (p - 1) / 2
    c3 = c2 * (p - 2) / 3
    ser = r * ((r * c3 + c2) * r + c1)
    big = B.pos_pow(B.maximum(r + 1.0, 1e-4), p) - 1.0
    return B.where_gt(B.abs(r), 0.03125, big, ser)


def _atan2_lo(B, y, x):
    """atan2 to ~2e-3 rad (cubic on the octant ratio); x, y = cos, sin of the angle (any scale)."""
    ax, ay = B.abs(x), B.abs(y)
    a = B.minimum(ax, ay) / B.maximum(B.maximum(ax, ay), TINY)
    r = a * (0.9724 - 0.1919 * (a * a))
    r = B.where_gt(ay, ax, math.pi / 2 - r, r)
    r = B.where_gt(0.0, x, math.pi - r, r)
    return B.where_gt(0.0, y, r * -1.0, r)


def _gamut_lut_knots(lut, n):
    xs = np.linspace(-math.pi, math.pi, n + 1)
    xt = 512.0 * (xs + math.pi) / TWO_PI
    xp, xn = np.floor(xt), np.ceil(xt)
    i0, i1 = xp.astype(int) & 511, xn.astype(int) & 511
    return xs, lut[i0] + np.where(i0 != i1, (xt - xp) * (lut[i1] - lut[i0]), 0.0)


def _soft_clip_v(B, x, soft, hard):
    """dtcs_soft_clip with tensor thresholds (ratio clamped before the exp: no fp16 overflow)."""
    norm = hard - soft
    z = B.clip((x - soft) / B.maximum(norm, 1e-3), 0.0, 20.0)
    e = B.exp2(z * (-1.0 / math.log(2.0)))
    return B.where_gt(x, soft, soft + (1.0 - e) * norm, x)


# ------------------------------------------------------------------ sigmoid (per channel, hue preservation)
def sigmoid(B, rgb, sg):
    eye = np.eye(3)
    if not np.allclose(sg["pipe_to_base"], eye, atol=1e-7):
        rgb = B.mat(rgb, sg["pipe_to_base"])
    # desaturate negative values
    avg = B.maximum(B.mat(rgb, [[1 / 3, 1 / 3, 1 / 3]]), 0.0)
    r, g, b = B.split(rgb)
    mn0 = B.minimum(B.minimum(r, g), b)
    fac = B.where_gt(0.0, mn0, B.clip(avg / B.maximum(avg - mn0, 6.1e-5), 0.0, 1.0), 1.0)
    rgb = avg + fac * (rgb - avg)
    if not np.allclose(sg["base_to_rendering"], eye, atol=1e-6):
        rgb = B.mat(rgb, sg["base_to_rendering"])
    r, g, b = B.split(rgb)
    mx = B.maximum(B.maximum(r, g), b)
    mn = B.minimum(B.minimum(r, g), b)
    md = B.maximum(B.minimum(r, g), B.minimum(B.maximum(r, g), b))   # exact median of three
    pix = B.concat([mn, md, mx])
    x = B.maximum(pix, 0.0) + sg["film_fog"]
    t = B.clip(math.log2(sg["paper_exp"]) - B.log2(B.maximum(x, 1e-7)) * sg["contrast_power"], -14.0, 14.0)
    per = B.exp2(B.log2(1.0 + B.exp2(t)) * (-sg["skew_power"])) * sg["white_target"]
    pmn, pmd, pmx = B.split(per)
    hp = sg["hue_preservation"]
    chroma = mx - mn
    midscale = B.where_gt(chroma, 0.0, (md - mn) / B.where_gt(chroma, 0.0, chroma, 1.0), 0.0)
    full = pmn + (pmx - pmn) * midscale
    naive_mid = pmd * (1 - hp) + full * hp
    energy = pmn + pmd + pmx
    naive_energy = pmn + naive_mid + pmx
    s2 = mn + md
    blend = B.where_gt(B.abs(s2), 0.0, mn * 2.0 / B.where_gt(B.abs(s2), 0.0, s2, 1.0), 0.0)
    target = blend * energy + (1.0 - blend) * naive_energy
    # branch A (naive_mid <= per[md])
    midA = (pmd * (1 - hp) + (midscale * pmx + (1.0 - midscale) * (target - pmx)) * hp) / (1.0 + (1.0 - midscale) * hp)
    mnA = target - pmx - midA
    # branch B
    midB = (pmd * (1 - hp) + (pmn * (1.0 - midscale) + midscale * (target - pmn)) * hp) / (1.0 + midscale * hp)
    mxB = target - pmn - midB
    useB = naive_mid - pmd        # > 0 -> branch B
    nmn = B.where_gt(useB, 0.0, pmn, mnA)
    nmd = B.where_gt(useB, 0.0, midB, midA)
    nmx = B.where_gt(useB, 0.0, mxB, pmx)
    outs = []
    for cch in (r, g, b):
        t1 = B.where_gt(cch, mn, nmd, nmn)
        outs.append(B.where_gt(mx, cch, t1, nmx))
    o = B.concat(outs)
    return B.mat(o, sg["rendering_to_pipe"])


# ------------------------------------------------------------------ vignette / rgb curve / colorout
def vignette(B, rgb, weight, vp):
    """weight: [1] tensor (0 inside the ellipse), from params.vignette_weight. brightness < 0 path,
    no dithering, unbound."""
    br, sat = vp["brightness"], vp["saturation"]
    col = rgb * (1.0 + weight * br) if br < 0 else rgb + weight * br
    mv = B.mat(col, [[1 / 3, 1 / 3, 1 / 3]])
    return col - (mv - col) * (weight * sat)


def rgbcurve(B, rgb, rc):
    """linked RGB (R curve on every channel), preserve colours none: the monotone-hermite curve exactly
    below xm (darktable: 64k table), power-law extrapolation above."""
    v = B.pcubic(rgb, P.cubic_basis([rc["pieces"]]))
    x0inv, y0, gexp = rc["coeffs"]
    out = []
    for ch, vc in zip(B.split(rgb), v):
        ext = B.exp2(B.log2(B.maximum(ch * x0inv, 1.0)) * gexp) * y0
        out.append(B.where_gt(ch, rc["xm"], ext, vc))
    return B.concat(out)


def colorout_srgb(B, rgb):
    """linear Rec.2020 -> sRGB (darktable colorout matrix path + sRGB TRC), clipped to [0, 1]."""
    M = P.SRGB["matrix_out"] @ P.WORK["matrix_in"]
    o = B.clip(B.mat(rgb, M), 0.0, 1.0)
    hi = B.pos_pow(o, 1 / 2.4) * 1.055 - 0.055
    return B.where_gt(o, 0.0031308, hi, o * 12.92)
