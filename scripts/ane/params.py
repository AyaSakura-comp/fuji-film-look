"""darktable 5.6.2 commit_params ports (CPU side) for the colour modules of the Fuji looks.

Spec: darktable Duo (~/ExtDev/darktable-duo/Core/Pipeline/Modules/*.swift), itself validated against
darktable-cli. Everything returns plain numpy arrays / floats for the DSL kernels.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

F32 = np.float32

# ---------------------------------------------------------------- profiles (lcms2 + Bradford to D50)
D65XY = (0.31271, 0.32902)
D50XYZ = np.array([0.9642, 1.0, 0.8249])


def make_profile(r, g, b, white=D65XY):
    P = np.array([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [1 - r[0] - r[1], 1 - g[0] - g[1], 1 - b[0] - b[1]]])
    W = np.array([white[0] / white[1], 1.0, (1 - white[0] - white[1]) / white[1]])
    coef = np.linalg.solve(P, W)
    M = P * coef[None, :]
    brad = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    src, dst = brad @ W, brad @ D50XYZ
    adapt = np.linalg.inv(brad) @ np.diag(dst / src) @ brad
    m_in = (adapt @ M).astype(F32).astype(np.float64)
    m_out = np.linalg.inv(adapt @ M).astype(F32).astype(np.float64)
    prim = [(c[0] / c.sum(), c[1] / c.sum()) for c in (adapt @ M).T]
    wp = (D50XYZ[0] / D50XYZ.sum(), D50XYZ[1] / D50XYZ.sum())
    return dict(matrix_in=m_in, matrix_out=m_out, primaries=prim, whitepoint=wp)


REC2020 = make_profile((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))
SRGB = make_profile((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))
WORK = REC2020

XYZ_D50_to_D65_CAT16 = np.array([[9.89466254e-01, -4.00304626e-02, 4.40530317e-02],
                                 [-5.40518733e-03, 1.00666069e+00, -1.75551955e-03],
                                 [-4.03920992e-04, 1.50768030e-02, 1.30210211e+00]])
XYZ_D65_to_D50_CAT16 = np.array([[1.01085433e+00, 4.07086103e-02, -3.41445825e-02],
                                 [5.42814201e-03, 9.93581926e-01, 1.15592039e-03],
                                 [2.50722468e-04, -1.14918759e-02, 7.67964947e-01]])
XYZ_D65_to_LMS_2006_D65 = np.array([[0.257085, 0.859943, -0.031061],
                                    [-0.394427, 1.175800, 0.106423],
                                    [0.064856, -0.076250, 0.559067]])
LMS_2006_D65_to_XYZ_D65 = np.array([[1.80794659, -1.29971660, 0.34785879],
                                    [0.61783960, 0.39595453, -0.04104687],
                                    [-0.12546960, 0.20478038, 1.74274183]])
FILMLIGHT_RGB_to_LMS = np.array([[0.95, 0.38, 0.00], [0.05, 0.62, 0.03], [0.00, 0.00, 0.97]])
LMS_to_FILMLIGHT_RGB = np.array([[1.0877193, -0.66666667, 0.02061856],
                                 [-0.0877193, 1.66666667, -0.05154639],
                                 [0.0, 0.0, 1.03092784]])


# ---------------------------------------------------------------- Yrg helpers (CPU)
def Yrg_to_LMS(Yrg):
    rgb = np.array([Yrg[1], Yrg[2], 1 - Yrg[1] - Yrg[2]])
    lms = FILMLIGHT_RGB_to_LMS @ rgb
    den = 0.68990272 * lms[0] + 0.34832189 * lms[1]
    return lms * (0 if den == 0 else Yrg[0] / den)


def make_Ych(Y, c, h):
    return (Y, c, math.cos(h), math.sin(h))


def Ych_to_Yrg(Ych):
    return (Ych[0], Ych[1] * Ych[2] + 0.21902143, Ych[1] * Ych[3] + 0.54371398)


def Ych_to_gradingRGB(Ych):
    return LMS_to_FILMLIGHT_RGB @ Yrg_to_LMS(Ych_to_Yrg(Ych))


def Y_to_UCS_L_star(Y):
    Yh = Y ** 0.631651345306265
    return 2.098883786377 * Yh / (Yh + 1.12426773749357)


def xyY_to_UCS_UV(x, y):
    xf = np.array([-0.783941002840055, 0.745273540913283, 0.318707282433486])
    yf = np.array([0.277512987809202, -0.205375866083878, 2.16743692732158])
    of = np.array([0.153836578598858, -0.165478376301988, 0.291320554395942])
    UVD = xf * x + yf * y + of
    div = max(1.17549435e-38, UVD[2]) if UVD[2] >= 0 else min(-1.17549435e-38, UVD[2])
    U, V = UVD[0] / div, UVD[1] / div
    fac, half = (1.39656225667, 1.4513954287), (1.49217352929, 1.52488637914)
    s0 = fac[0] * U / (abs(U) + half[0])
    s1 = fac[1] * V / (abs(V) + half[1])
    return (-1.124983854323892 * s0 - 0.980483721769325 * s1, 1.86323315098672 * s0 + 1.971853092390862 * s1)


def ucs_gamut_lut(M):
    """dt_UCS_22_build_gamut_LUT: max colourfulness^2 per UCS hue (512 entries over [-pi, pi])."""
    N = 512
    lut = np.zeros(N)
    cnt = np.zeros(N)
    D65 = np.array(D65XY, dtype=F32)

    def xy(v):
        c = np.maximum(v, 0)
        s = c.sum()
        return c[:2] / s if s > 0 else D65

    red, green, blue = xy(M @ [1, 0, 0]), xy(M @ [0, 1, 0]), xy(M @ [0, 0, 1])
    hR = math.atan2(red[1] - D65[1], red[0] - D65[0])
    hG = math.atan2(green[1] - D65[1], green[0] - D65[0])
    hB = math.atan2(blue[1] - D65[1], blue[0] - D65[0])

    def dH(a, b):
        d = a - b
        d += 2 * math.pi if d < -math.pi else 0
        d -= 2 * math.pi if d > math.pi else 0
        return d

    for i in range(50 * N):
        ang = -math.pi + i / (50 * N) * 2 * math.pi
        ta = math.tan(ang)
        t1 = dH(ang, hB) / dH(hR, hB)
        t2 = dH(ang, hR) / dH(hG, hR)
        t3 = dH(ang, hG) / dH(hB, hG)
        xt = yt = 0.0
        if 0 <= t1 <= 1:
            t = (D65[1] - blue[1] + ta * (blue[0] - D65[0])) / (red[1] - blue[1] + ta * (blue[0] - red[0]))
            xt, yt = blue[0] + t * (red[0] - blue[0]), blue[1] + t * (red[1] - blue[1])
        elif 0 <= t2 <= 1:
            t = (D65[1] - red[1] + ta * (red[0] - D65[0])) / (green[1] - red[1] + ta * (red[0] - green[0]))
            xt, yt = red[0] + t * (green[0] - red[0]), red[1] + t * (green[1] - red[1])
        elif 0 <= t3 <= 1:
            t = (D65[1] - green[1] + ta * (green[0] - D65[0])) / (blue[1] - green[1] + ta * (green[0] - blue[0]))
            xt, yt = green[0] + t * (blue[0] - green[0]), green[1] + t * (blue[1] - green[1])
        u, v = xyY_to_UCS_UV(xt, yt)
        hue = math.atan2(v, u)
        idx = int(round((N - 1) * (hue + math.pi) / (2 * math.pi)))
        idx += N if idx < 0 else 0
        idx -= N if idx >= N else 0
        lut[idx] += u * u + v * v
        cnt[idx] += 1
    return lut / np.maximum(1, cnt)


# ---------------------------------------------------------------- color balance rgb
def colorbalancergb(look, s=1.0, brightness=0.0, shadows_lift=0.0, highlights_gain=0.0):
    """fuji_look.p_colorbalancergb settings -> commit_params (UCS saturation formula)."""
    return commit_colorbalancergb(colorbalancergb_settings(look, s, brightness, shadows_lift, highlights_gain))


def colorbalancergb_settings(look, s=1.0, brightness=0.0, shadows_lift=0.0, highlights_gain=0.0):
    sh_h, sh_c = look["shadows"]
    hi_h, hi_c = look["highlights"]
    p = dict(shadows_Y=shadows_lift, shadows_C=sh_c * s, shadows_H=sh_h, midtones_Y=brightness, midtones_C=0.0,
             midtones_H=0.0, highlights_Y=highlights_gain, highlights_C=hi_c * s, highlights_H=hi_h,
             global_Y=0.0, global_C=0.0, global_H=0.0, shadows_weight=1.0, white_fulcrum=0.0, highlights_weight=1.0,
             chroma_shadows=look.get("chroma_shadows", 0.0) * s, chroma_highlights=look.get("chroma_highlights", 0.0) * s,
             chroma_global=look["chroma_global"] * s, chroma_midtones=0.0,
             saturation_global=look["saturation_global"] * s, saturation_highlights=look["saturation_highlights"] * s,
             saturation_midtones=0.0, saturation_shadows=look["saturation_shadows"] * s, hue_angle=0.0,
             brilliance_global=0.0, brilliance_highlights=0.0, brilliance_midtones=0.0, brilliance_shadows=0.0,
             mask_grey_fulcrum=0.1845, vibrance=look["vibrance"] * s, grey_fulcrum=0.1845, contrast=look["contrast"] * s,
             saturation_formula=1)
    return p


def commit_colorbalancergb(p, profile=WORK):
    def yrg_rad(d):
        return math.radians(d - 30)

    RGB_norm = Ych_to_gradingRGB((1, 0, 1, 0))
    gl = Ych_to_gradingRGB(make_Ych(1, p["global_C"], yrg_rad(p["global_H"])))
    glob = (gl - RGB_norm) + RGB_norm * p["global_Y"]
    sh = Ych_to_gradingRGB(make_Ych(1, p["shadows_C"], yrg_rad(p["shadows_H"])))
    shadows = 1 + (sh - RGB_norm) + p["shadows_Y"]
    hi = Ych_to_gradingRGB(make_Ych(1, p["highlights_C"], yrg_rad(p["highlights_H"])))
    highlights = 1 + (hi - RGB_norm) + p["highlights_Y"]
    md = Ych_to_gradingRGB(make_Ych(1, p["midtones_C"], yrg_rad(p["midtones_H"])))
    midtones = 1 / (1 + (md - RGB_norm))
    sw = 2 + p["shadows_weight"] * 2
    hw = 2 + p["highlights_weight"] * 2
    white_fulcrum = 2.0 ** p["white_fulcrum"]
    hue = math.radians(p["hue_angle"])
    inM = XYZ_D65_to_LMS_2006_D65 @ XYZ_D50_to_D65_CAT16 @ profile["matrix_in"]
    outM = profile["matrix_out"] @ XYZ_D65_to_D50_CAT16
    return dict(
        in_m=inM, out_m=outM, global_offset=glob, shadows=shadows, highlights=highlights, midtones=midtones,
        shadows_base=1 + (sh - RGB_norm), shadows_Y=p["shadows_Y"],
        chroma=np.array([p["chroma_shadows"], p["chroma_midtones"], p["chroma_highlights"]]),
        saturation=np.array([p["saturation_shadows"], p["saturation_midtones"], p["saturation_highlights"]]),
        brilliance=np.array([p["brilliance_shadows"], p["brilliance_midtones"], p["brilliance_highlights"]]),
        hue_rot=(math.cos(hue), -math.sin(hue), math.sin(hue), math.cos(hue)),
        shadows_weight=sw, highlights_weight=hw, midtones_weight=sw * sw * hw * hw / (sw * sw + hw * hw),
        mask_grey_fulcrum=p["mask_grey_fulcrum"] ** 0.4101205819200422,
        chroma_global=p["chroma_global"], vibrance=p["vibrance"], white_fulcrum=white_fulcrum,
        midtones_Y=1 / (1 + p["midtones_Y"]), grey_fulcrum=p["grey_fulcrum"], contrast=1 + p["contrast"],
        brilliance_global=p["brilliance_global"], saturation_global=p["saturation_global"],
        L_white=Y_to_UCS_L_star(white_fulcrum),
        gamut_lut=ucs_gamut_lut_cached(XYZ_D50_to_D65_CAT16 @ profile["matrix_in"]),
        gamut_coeffs=gamut_boundary_coeffs(XYZ_D50_to_D65_CAT16 @ profile["matrix_in"]))


_GAMUT = {}


def ucs_gamut_lut_cached(M):
    k = tuple(np.round(M, 9).ravel())
    if k not in _GAMUT:
        _GAMUT[k] = ucs_gamut_lut(M)
    return _GAMUT[k]


# ---------------------------------------------------------------- sigmoid
def _loglogistic(v, mag, pe, ff, fp, pp):
    film = (ff + max(v, 0)) ** fp
    return mag * (film / (pe + film)) ** pp


def rotate_and_scale_primary(profile, scaling, rotation, index):
    wp = np.array(profile["whitepoint"])
    pr = [np.array(p) for p in profile["primaries"]]
    d = pr[index] - wp
    ang = math.atan2(d[1], d[0]) + rotation
    ca, sa = math.cos(ang), math.sin(ang)

    def inter(x1, y1, x2, y2, x3, y3, x4, y4):
        den = (x1 - x2) * (y3 - y4) - (x3 - x4) * (y1 - y2)
        if den == 0:
            return float("inf")
        t = ((x1 - x3) * (y3 - y4) - (x3 - x4) * (y1 - y3)) / den
        return t if t >= 0 else float("inf")

    dist = min(inter(wp[0], wp[1], wp[0] + ca, wp[1] + sa, *pr[i], *pr[(i + 1) % 3]) for i in range(3))
    return (scaling * dist * ca + wp[0], scaling * dist * sa + wp[1])


def rgb_to_xyz(primaries, wp):
    cols = [np.array([p[0] / p[1], 1, (1 - p[0] - p[1]) / p[1]]) for p in primaries]
    P = np.stack(cols, 1)
    W = np.array([wp[0] / wp[1], 1, (1 - wp[0] - wp[1]) / wp[1]])
    sc = np.linalg.solve(P, W)
    return P * sc[None, :]


def sigmoid(middle_grey_contrast=1.5, contrast_skewness=0.0, display_white_target=100.0,
            display_black_target=0.0152, hue_preservation=100.0, insets=(0, 0, 0), rotations=(0, 0, 0),
            purity=0.0, film_power=None):
    """darktable 5.6.2 sigmoid defaults (per channel, hue preservation 100 %, work-profile primaries)
    as auto-applied by the scene-referred (sigmoid) workflow. film_power overrides the slope estimate."""
    grey = 0.1845
    rfp = middle_grey_contrast
    rpe = grey ** rfp * ((1 / grey) - 1)
    dl = 1e-6
    rslope = (_loglogistic(grey + dl, 1, rpe, 0, rfp, 1) - _loglogistic(grey - dl, 1, rpe, 0, rfp, 1)) / 2 / dl
    pp = 5.0 ** (-contrast_skewness)
    twt = 0.01 * display_white_target
    twg = (twt / grey) ** (1 / pp) - 1
    tpe = grey * twg
    tslope = (_loglogistic(grey + dl, twt, tpe, 0, 1, pp) - _loglogistic(grey - dl, twt, tpe, 0, 1, pp)) / 2 / dl
    fp = film_power if film_power is not None else rslope / tslope
    wt, bt = 0.01 * display_white_target, 0.01 * display_black_target
    wg = (wt / grey) ** (1 / pp) - 1
    wb = (bt / wt) ** (-1 / pp) - 1
    ff = grey * wg ** (1 / fp) / (wb ** (1 / fp) - wg ** (1 / fp))
    pe = (ff + grey) ** fp * wg
    base = WORK
    pipe_to_base = np.eye(3)
    custom = [rotate_and_scale_primary(base, 1 - insets[i], rotations[i], i) for i in range(3)]
    base_to_rendering = base["matrix_out"] @ rgb_to_xyz(custom, base["whitepoint"])
    custom2 = [rotate_and_scale_primary(base, 1 - purity * insets[i], rotations[i], i) for i in range(3)]
    rendering_to_pipe = np.linalg.inv(base["matrix_out"] @ rgb_to_xyz(custom2, base["whitepoint"]))
    return dict(white_target=wt, black_target=bt, paper_exp=pe, film_fog=ff, contrast_power=fp, skew_power=pp,
                hue_preservation=min(max(0.01 * hue_preservation, 0), 1),
                pipe_to_base=pipe_to_base, base_to_rendering=base_to_rendering, rendering_to_pipe=rendering_to_pipe)


# ---------------------------------------------------------------- curves (curve_tools.c V1, splines.cpp V2)
def _q16(v):
    """dt_draw_curve sample quantisation: uint16 / 0x10000."""
    return np.asarray(v, np.float64) / 65536.0


def sample_v1_monotone(nodes, res=0x10000):
    """CurveDataSample with MONOTONE_HERMITE (rgb curve)."""
    x = np.array([n[0] for n in nodes], np.float32)
    y = np.array([n[1] for n in nodes], np.float32)
    n = len(x)
    delta = np.zeros(n, np.float32)
    m = np.zeros(n + 1, np.float32)
    for i in range(n - 1):
        delta[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    delta[n - 1] = delta[n - 2]
    m[0], m[n - 1] = delta[0], delta[n - 1]
    for i in range(1, n - 1):
        m[i] = (delta[i - 1] + delta[i]) * 0.5
    eps = 2 * 1.17549435e-38
    for i in range(n):
        if abs(delta[i]) < eps:
            m[i] = 0
            m[i + 1] = 0
        else:
            a, b = m[i] / delta[i], m[i + 1] / delta[i]
            tau = a * a + b * b
            if tau > 9:
                m[i] = 3 * a * delta[i] / np.sqrt(tau)
                m[i + 1] = 3 * b * delta[i] / np.sqrt(tau)
    out = np.zeros(res, np.int64)
    fx, fy = int(x[0] * (res - 1)), int(y[0] * 65535)
    lx, ly = int(x[-1] * (res - 1)), int(y[-1] * 65535)
    xv = (np.arange(res) * np.float32(1.0 / (res - 1))).astype(np.float32)
    iv = np.full(res, n - 2)
    for i in range(n - 2, -1, -1):
        iv = np.where(xv < x[i + 1], i, iv)
    iv = np.minimum(iv, n - 2)
    h = x[iv + 1] - x[iv]
    dx = (xv - x[iv]) / h
    dx2, dx3 = dx * dx, dx * dx * dx
    h00 = 2 * dx3 - 3 * dx2 + 1
    h10 = dx3 - 2 * dx2 + dx
    h01 = -2 * dx3 + 3 * dx2
    h11 = dx3 - dx2
    v = h00 * y[iv] + h10 * h * m[iv] + h01 * y[iv + 1] + h11 * h * m[iv + 1]
    val = np.clip(np.floor(v.astype(np.float64) * 65535 + 0.5), 0, 65535).astype(np.int64)
    idx = np.arange(res)
    out = np.where(idx < fx, fy, np.where(idx > lx, ly, val))
    return _q16(out)


def sample_v2_catmull(nodes, periodic, res=0x10000, exact=True):
    """CurveDataSampleV2(Periodic) with CATMULL_ROM in the box [0,1]^2 (color zones, splines v2)."""
    pts = sorted(((n[0] % 1.0) if periodic else n[0], n[1]) for n in nodes)
    X = np.array([p[0] for p in pts], np.float64)
    Y = np.array([p[1] for p in pts], np.float64)
    N = len(X)
    dy = np.zeros(N)
    if periodic:
        per = 1.0
        dy[0] = (Y[1] - Y[N - 1]) / (X[1] - X[N - 1] + per)
        for i in range(1, N - 1):
            dy[i] = (Y[i + 1] - Y[i - 1]) / (X[i + 1] - X[i - 1])
        dy[N - 1] = (Y[0] - Y[N - 2]) / (X[0] - X[N - 2] + per)
    else:
        dy[0] = (Y[1] - Y[0]) / (X[1] - X[0])
        for i in range(1, N - 1):
            dy[i] = (Y[i + 1] - Y[i - 1]) / (X[i + 1] - X[i - 1])
        dy[N - 1] = (Y[N - 1] - Y[N - 2]) / (X[N - 1] - X[N - 2])
    xs = np.arange(res) * (1.0 / (res - 1))

    def ev(x):
        if periodic:
            x = np.mod(x, 1.0)
            x = np.where(x < X[0], x + 1.0, x)
            ub = np.searchsorted(X, x, side="right")  # first index with X > x
            n0 = np.where(ub > 0, ub - 1, N - 1)
            n1 = np.where(n0 + 1 < N, n0 + 1, 0)
            h = np.where(n1 > n0, X[n1] - X[n0], X[n1] - (X[n0] - 1.0))
            xx = x
        else:
            xx = np.clip(x, X[0], X[-1])
            ub = np.searchsorted(X, xx, side="right")
            n0 = np.where(xx >= X[0], np.minimum(np.maximum(ub - 1, 0), N - 2), 0)
            n1 = n0 + 1
            h = X[n1] - X[n0]
        d = (xx - X[n0]) / h
        d2, d3 = d * d, d * d * d
        y = ((2 * d3 - 3 * d2 + 1) * Y[n0] + (d3 - 2 * d2 + d) * h * dy[n0] + (-2 * d3 + 3 * d2) * Y[n1]
             + (d3 - d2) * h * dy[n1])
        if not periodic:
            y = np.where(xx <= X[0], Y[0] + (xx - X[0]) * dy[0], y)
            y = np.where(xx >= X[-1], Y[-1] + (xx - X[-1]) * dy[-1], y)
        return np.clip(y, 0, 1) if exact else y

    if not exact:   # the spline itself (linear in the node values): dynamic parts of a curve
        return ev(xs) * (65535.0 / 65536.0)
    vals = np.rint(ev(xs) * 65535)
    if not periodic:
        fx, fy = int(nodes[0][0] * (res - 1)), int(nodes[0][1] * 65535)
        lx, ly = int(nodes[-1][0] * (res - 1)), int(nodes[-1][1] * 65535)
        idx = np.arange(res)
        vals = np.where(idx < fx, fy, np.where(idx > lx, ly, np.clip(vals, 0, 65535)))
    return _q16(np.clip(vals, 0, 65535))


# ---------------------------------------------------------------- color zones
HUE_X = [0.02, 0.10, 0.17, 0.27, 0.36, 0.54, 0.72, 0.84, 0.93]
HI_CHROMA = [(0.0, 1.0), (0.55, 1.0), (0.66, 0.98), (0.76, 0.92), (0.86, 0.83), (1.0, 0.70)]


def _flat(offs):
    return all(abs(o) < 1e-9 for o in offs)


def colorzones_hue(zone_L, zone_C, zone_h, s=1.0, dyn_C=False):
    """p_colorzones (hue select, catmull-rom, splines v2) -> LUTs over hue in [0, 1] (65536):
    L, C, h (None when flat). dyn_C: the negative chroma offsets (scaled per photo by chroma_keep k)
    go to a separate linear LUT Cn: chroma LUT(k) = C + k * Cn."""
    def lut(offs):
        return None if _flat(offs) else sample_v2_catmull([(x, 0.5 + o * s) for x, o in zip(HUE_X, offs)], True)

    def pcs(offs, base=0.5):
        return None if _flat(offs) and base == 0.5 else catmull_pieces([(x, base + o * s) for x, o in zip(HUE_X, offs)], True)
    out = dict(channel=2, L=lut(zone_L), h=lut(zone_h), C=None, Cn=None,
               pieces=dict(L=pcs(zone_L), h=pcs(zone_h)))
    if dyn_C:
        pos = [max(c, 0.0) for c in zone_C]
        neg = [min(c, 0.0) for c in zone_C]
        out["C"] = sample_v2_catmull([(x, 0.5 + o * s) for x, o in zip(HUE_X, pos)], True)
        out["Cn"] = None if _flat(neg) else sample_v2_catmull([(x, o * s) for x, o in zip(HUE_X, neg)], True,
                                                              exact=False)
        out["pieces"]["C"] = catmull_pieces([(x, 0.5 + o * s) for x, o in zip(HUE_X, pos)], True)
        out["pieces"]["Cn"] = None if _flat(neg) else pcs(neg, 0.0)
    else:
        out["C"] = lut(zone_C)
        out["pieces"]["C"] = pcs(zone_C)
    return out


def colorzones_hi(hi=HI_CHROMA, s=1.0, dyn=False):
    """p_colorzones_hi (lightness select, chroma only). dyn: chroma_keep k applied per photo:
    hi' = 1 - (1 - c) k  ->  LUT(k) = 0.5 + k * Cn."""
    if dyn:
        npts = [(x, -(1 - c) / 2 * s) for x, c in hi]
        return dict(channel=0, L=None, h=None, C=np.full(0x10000, 0.5),
                    Cn=sample_v2_catmull(npts, False, exact=False),
                    pieces=dict(L=None, h=None, C=None, Cn=catmull_pieces(npts, False)))
    cpts = [(x, 0.5 + (k / 2 - 0.5) * s) for x, k in hi]
    return dict(channel=0, L=None, h=None, C=sample_v2_catmull(cpts, False), Cn=None,
                pieces=dict(L=None, h=None, C=catmull_pieces(cpts, False), Cn=None))


# ---------------------------------------------------------------- rgb curve
def rgbcurve(curve, s=1.0):
    """p_rgbcurve: perceptual nodes -> linear, monotone hermite, linked RGB, preserve colors none."""
    nodes = []
    for x, y in curve:
        y = min(max(x + (y - x) * s, 0.0), 1.0)
        nodes.append((float(np.float32(x ** 2.2)), float(np.float32(y ** 2.2))))
    t = sample_v1_monotone(nodes)
    N = 0x10000
    xm = nodes[-1][0]
    xs = [0.7 * xm, 0.8 * xm, 0.9 * xm, 1.0 * xm]
    ys = [t[min(max(int(np.float32(v) * N), 0), N - 1)] for v in xs]
    x0, y0 = xs[3], ys[3]
    g, cnt = 0.0, 0
    for k in range(3):
        if ys[k] / y0 > 0 and xs[k] / x0 > 0:
            g += math.log(ys[k] / y0) / math.log(xs[k] / x0)
            cnt += 1
    g = g / cnt if cnt else 1.0
    return dict(table=t, xm=xm, coeffs=(1 / x0, y0, g), nodes=nodes, pieces=monotone_v1_pieces(nodes))


# ---------------------------------------------------------------- vignette
def vignette(brightness, shape_scale=80.0, falloff=60.0, saturation=-0.10, W=None, H=None):
    """p_vignette (autoratio, centred, shape 1, no dithering, unbound) -> per-image constants."""
    w, h = float(W), float(H)
    center = (w * 0.5, h * 0.5)
    xscale, yscale = 2 / w, 2 / h
    minf = 100 / min(w, h)
    shape = 1.0
    return dict(center=center, scale=(xscale, yscale), exp1=2 / shape, exp2=shape / 2, dscale=shape_scale / 100,
                fscale=max(falloff, minf) / 100, brightness=brightness, saturation=saturation)


def vignette_weight(vp, H, W, y0=0, x0=0):
    """Per-pixel vignette weight (CPU, separable inputs): pos = integer pixel coordinate."""
    ys = (np.arange(y0, y0 + H, dtype=np.float32))
    xs = (np.arange(x0, x0 + W, dtype=np.float32))
    px = np.abs(xs - vp["center"][0]) * vp["scale"][0]
    py = np.abs(ys - vp["center"][1]) * vp["scale"][1]
    # exp1 = 2, exp2 = 0.5 -> euclidean length (shape 1)
    cplen = np.sqrt(py[:, None] ** 2 + px[None, :] ** 2)
    wgt = np.clip((cplen - vp["dscale"]) / vp["fscale"], 0, 1)
    return np.where(cplen >= vp["dscale"], wgt, 0).astype(np.float32)


# ---------------------------------------------------------------- the street look (and friends)
def fuji_looks():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the skill's scripts/
    import fuji_look  # noqa: E402
    return fuji_look


# ---------------------------------------------------------------- darktable-duo JSON settings (validation)
def _nodes_json(pts):
    return [dict(x=float(x), y=float(y)) for x, y in pts]


def colorzones_json(channel, curves):
    return dict(channel=channel, curve=[_nodes_json(c) for c in curves], curve_num_nodes=[len(c) for c in curves],
                curve_type=[1, 1, 1], mode=0, splines_version=1, strength=0.0)


def rgbcurve_json(nodes):
    ident = [(0.0, 0.0), (1.0, 1.0)]
    return dict(curve_nodes=[_nodes_json(nodes), _nodes_json(ident), _nodes_json(ident)],
                curve_num_nodes=[len(nodes), 2, 2], curve_type=[2, 2, 2], curve_autoscale=0,
                compensate_middle_grey=False, preserve_colors=0)


def look_setup(look_name="street", s=1.0, k=1.0, shadows_add=0.0):
    """Everything the colour stages need for one look.

    Returns (static, dynamic, ref_json):
      static: the per-look constants the ANE programs are compiled with (k-independent),
      dynamic: per-photo scalars (z_par values) for chroma_keep k / shadow lift,
      ref_json: darktable-duo settings for the same photo (validation)."""
    fl = fuji_looks()
    base = fl.LOOKS[look_name]
    look = fl.adjusted_look(base, {"chroma_keep": k} if k < 0.999 else None)
    hi_base = base.get("hi_chroma", fl.HI_CHROMA)
    hi_look = look.get("hi_chroma", hi_base)
    cbs = colorbalancergb_settings(look, s, 0.0, shadows_add, 0.0)
    static = dict(
        cz_pre=(colorzones_hue(base["pre_zone_L"], [0.0] * 9, [0.0] * 9, s) if base.get("pre_zone_L") else None),
        cb=commit_colorbalancergb(colorbalancergb_settings(base, s)),
        sg=sigmoid(),
        cz=colorzones_hue(base["zone_L"], base["zone_C"], base["zone_h"], s, dyn_C=True),
        hi=colorzones_hi(hi_base, s, dyn=True) if hi_base else None,
        rc=rgbcurve(base["curve"], s),
        vignette=(base["vignette"], base.get("vignette_shape", (80.0, 60.0))),
    )
    dynamic = dict(chroma_global=cbs["chroma_global"], saturation_global=cbs["saturation_global"],
                   chroma_highlights=cbs["chroma_highlights"], saturation_highlights=cbs["saturation_highlights"],
                   shadows_Y=cbs["shadows_Y"], k=float(k))
    zone = lambda offs: [(x, 0.5 + o * s) for x, o in zip(HUE_X, offs)]
    keep = [(0.0, 0.5), (1.0, 0.5)]
    vb, (vs, vf) = static["vignette"]
    rc_nodes = [(float(np.float32(x ** 2.2)), float(np.float32(min(max(x + (y - x) * s, 0.0), 1.0) ** 2.2)))
                for x, y in base["curve"]]
    ref = dict(
        cz_pre=(colorzones_json(2, [zone(base["pre_zone_L"]), zone([0.0] * 9), zone([0.0] * 9)])
                if base.get("pre_zone_L") else None),
        cb=cbs,
        sg={},
        cz=colorzones_json(2, [zone(look["zone_L"]), zone(look["zone_C"]), zone(look["zone_h"])]),
        hi=colorzones_json(0, [keep, [(x, 0.5 + (c / 2 - 0.5) * s) for x, c in hi_look], keep]) if hi_look else None,
        vignette=dict(scale=vs, falloff_scale=vf, brightness=vb, saturation=-0.10, center=dict(x=0, y=0),
                      autoratio=True, whratio=1.0, shape=1.0, dithering=0, unbound=True),
        rc=rgbcurve_json(rc_nodes),
    )
    return static, dynamic, ref


def look_dynamic(look_name="street", s=1.0, k=1.0, shadows_add=0.0):
    """Only the per-photo z_par values of look_setup (cheap: no gamut LUT, no curve fits)."""
    fl = fuji_looks()
    look = fl.adjusted_look(fl.LOOKS[look_name], {"chroma_keep": k} if k < 0.999 else None)
    cbs = colorbalancergb_settings(look, s, 0.0, shadows_add, 0.0)
    return dict(chroma_global=cbs["chroma_global"], saturation_global=cbs["saturation_global"],
                chroma_highlights=cbs["chroma_highlights"], saturation_highlights=cbs["saturation_highlights"],
                shadows_Y=cbs["shadows_Y"], k=float(k))


# ---------------------------------------------------------------- curves as exact piecewise cubics
# A Hermite segment [a, b] with end values y0, y1 and tangents m0, m1 (dy/dx), local t = (x - a) / (b - a):
#   y(t) = y0 + h m0 t + (3 (y1 - y0) - 2 h m0 - h m1) t^2 + (2 (y0 - y1) + h m0 + h m1) t^3
# The kernels evaluate sum_j P_j(clip((x - a_j) / w_j, 0, 1)) over pieces: exact, ramps in [0, 1].
def _hermite_poly(y0, y1, m0, m1, h):
    return np.array([y0, h * m0, 3 * (y1 - y0) - 2 * h * m0 - h * m1, 2 * (y0 - y1) + h * m0 + h * m1])


def catmull_pieces(nodes, periodic):
    """darktable splines v2 CATMULL_ROM (Spline.initCatmullRom) -> [(a, b, poly[4])]; periodic: period 1,
    the wrap piece runs from the last node to the first + 1."""
    pts = sorted(((n[0] % 1.0) if periodic else n[0], n[1]) for n in nodes)
    X = np.array([p[0] for p in pts])
    Y = np.array([p[1] for p in pts])
    N = len(X)
    dy = np.zeros(N)
    if periodic:
        dy[0] = (Y[1] - Y[N - 1]) / (X[1] - X[N - 1] + 1.0)
        dy[N - 1] = (Y[0] - Y[N - 2]) / (X[0] - X[N - 2] + 1.0)
    else:
        dy[0] = (Y[1] - Y[0]) / (X[1] - X[0])
        dy[N - 1] = (Y[N - 1] - Y[N - 2]) / (X[N - 1] - X[N - 2])
    for i in range(1, N - 1):
        dy[i] = (Y[i + 1] - Y[i - 1]) / (X[i + 1] - X[i - 1])
    out = []
    for i in range(N - 1):
        h = X[i + 1] - X[i]
        out.append((X[i], X[i + 1], _hermite_poly(Y[i], Y[i + 1], dy[i], dy[i + 1], h)))
    if periodic:
        h = X[0] + 1.0 - X[N - 1]
        out.append((X[N - 1], X[0] + 1.0, _hermite_poly(Y[N - 1], Y[0], dy[N - 1], dy[0], h)))
    return out


def monotone_v1_pieces(nodes):
    """darktable curve_tools MONOTONE_HERMITE (rgb curve, sampleV1) -> [(a, b, poly[4])]."""
    x = np.array([n[0] for n in nodes], np.float32).astype(np.float64)
    y = np.array([n[1] for n in nodes], np.float32).astype(np.float64)
    n = len(x)
    delta = np.zeros(n)
    m = np.zeros(n + 1)
    delta[:n - 1] = np.diff(y) / np.diff(x)
    delta[n - 1] = delta[n - 2]
    m[0], m[n - 1] = delta[0], delta[n - 1]
    for i in range(1, n - 1):
        m[i] = (delta[i - 1] + delta[i]) * 0.5
    for i in range(n):
        if abs(delta[i]) < 2 * 1.17549435e-38:
            m[i] = m[i + 1] = 0
        else:
            a, b = m[i] / delta[i], m[i + 1] / delta[i]
            tau = a * a + b * b
            if tau > 9:
                m[i], m[i + 1] = 3 * a * delta[i] / math.sqrt(tau), 3 * b * delta[i] / math.sqrt(tau)
    return [(x[i], x[i + 1], _hermite_poly(y[i], y[i + 1], m[i], m[i + 1], x[i + 1] - x[i])) for i in range(n - 1)]


def _compose(poly, t0, t1):
    """poly(t) on t in [t0, t1] re-parametrised to u in [0, 1]."""
    from numpy.polynomial import Polynomial as Pn
    q = Pn(poly)(Pn([t0, t1 - t0]))
    c = np.zeros(4)
    c[:len(q.coef)] = q.coef
    return c


def pieces_shift(pieces, shift):
    """Periodic pieces over x (period 1) -> pieces over v = (x - shift) mod 1 in [0, 1], split at 0 / 1."""
    out = []
    for a, b, p in pieces:
        a2 = (a - shift) % 1.0
        b2 = a2 + (b - a)
        if b2 <= 1.0 + 1e-12:
            out.append((a2, min(b2, 1.0), p))
        else:
            tc = (1.0 - a2) / (b2 - a2)
            out.append((a2, 1.0, _compose(p, 0.0, tc)))
            out.append((0.0, b2 - 1.0, _compose(p, tc, 1.0)))
    return sorted(out, key=lambda q: q[0])


def cubic_basis(curves, lo=0.0, hi=1.0, scale=None, offset=None):
    """curves: K lists of pieces over [lo, hi] (each list tiles the range) -> (breaks [J + 1], C [K, J, 3], y0 [K])
    on the union of the break points: y_k(v) = y0_k + sum_j sum_p C[k, j, p - 1] T_j^p, T_j = clip((v - b_j) / w_j).
    scale / offset: per-curve affine map of the output (e.g. 2 * lut, lut - 0.5). Pieces with no effect dropped."""
    K = len(curves)
    scale = np.ones(K) if scale is None else np.asarray(scale, np.float64)
    offset = np.zeros(K) if offset is None else np.asarray(offset, np.float64)
    br = sorted({round(float(v), 12) for c in curves for a, b, _ in c for v in (a, b)} | {lo, hi})
    br = [v for v in br if lo - 1e-12 <= v <= hi + 1e-12]
    J = len(br) - 1
    C = np.zeros((K, J, 3))
    y0 = np.zeros(K)
    for k, c in enumerate(curves):
        for j in range(J):
            u0, u1 = br[j], br[j + 1]
            mid = 0.5 * (u0 + u1)
            a, b, p = next(q for q in c if q[0] - 1e-12 <= mid <= q[1] + 1e-12)
            q = _compose(p, (u0 - a) / (b - a), (u1 - a) / (b - a)) * scale[k]
            if j == 0:
                y0[k] = q[0] + offset[k]
            C[k, j] = q[1:]
    keep = np.abs(C).max(axis=(0, 2)) > 1e-9
    idx = np.nonzero(keep)[0]
    starts = np.array(br[:-1])[idx]
    widths = (np.array(br[1:]) - np.array(br[:-1]))[idx]
    return dict(starts=starts, widths=widths, C=C[:, idx], y0=y0)


def dp_knots(xs, ys, tol):
    """Douglas-Peucker on a polyline (xs, ys) [N] with a relative tolerance |dy| <= tol * |y| (+1e-9):
    indices of the kept points (always the two ends)."""
    keep = {0, len(xs) - 1}
    stack = [(0, len(xs) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        t = (xs[i + 1:j] - xs[i]) / (xs[j] - xs[i])
        chord = ys[i] + t * (ys[j] - ys[i])
        err = np.abs(chord - ys[i + 1:j]) / (np.abs(ys[i + 1:j]) * tol + 1e-9)
        m = int(np.argmax(err))
        if err[m] > 1.0:
            k = i + 1 + m
            keep.add(k)
            stack += [(i, k), (k, j)]
    return np.array(sorted(keep))


def gamut_knots(lut, tol):
    """The darktable lookup (512 entries, linear, periodic) as pwl knots over H in [-pi, pi]."""
    N = len(lut)
    xs = -math.pi + 2 * math.pi * np.arange(N + 1) / N
    ys = np.concatenate([lut, lut[:1]])
    idx = dp_knots(xs, ys, tol)
    return xs[idx], ys[idx]


# ---------------------------------------------------------------- analytic UCS gamut boundary
UCS_UV_MI = np.array([[-5.037522385190711, -2.504856328185843], [4.760029407436461, 2.874012963239247]])
UCS_FAC = (1.39656225667, 1.4513954287)
UCS_HALF = (1.49217352929, 1.52488637914)
UCS_UF = np.array([0.167171472114775, -0.150959086409163, 0.940254742367256])
UCS_VF = np.array([0.141299802443708, -0.155185060382272, 1.0])
UCS_OF = np.array([-0.00801531300850582, -0.00843312433578007, -0.0256325967652889])


def gamut_boundary_coeffs(M):
    """dt UCS gamut boundary of the RGB space whose RGB -> XYZ D65 matrix is M, in closed form.

    Along the UCS hue direction (cos H, sin H), UV' = m (cos H, sin H); with (u1, v1) = UV_MI (cos H, sin H)
    the uncompressed UV are U = hu m u1 / (fu - m |u1|), V = hv m v1 / (fv - m |v1|), and a primaries edge
    n . (x, y) = c becomes a quadratic in s = 1 / m:  C s^2 + B s + A = 0 with A, B linear in the features
    F = [u1 |v1|, v1 |u1|, |u1| |v1|, u1, v1, |u1|, |v1|] and C constant. The largest root of each edge,
    s = b + sqrt(b^2 - q) (b = -sgn(C) B / 2|C|, q = A / C), is the first crossing; the boundary colourfulness^2
    (darktable's gamut LUT value) is 1 / max_edges(s)^2. Returns the [6, 7] matrix mapping F -> (b, q) x 3."""
    def xy(v):
        return v[:2] / v.sum()
    prim = [xy(M @ e) for e in np.eye(3)]
    fu, fv = UCS_FAC
    hu, hv = UCS_HALF
    rows_b, rows_q = [], []
    for i in range(3):
        a, b = prim[i], prim[(i + 1) % 3]
        n = np.array([b[1] - a[1], a[0] - b[0]])
        c = n @ a
        al = n[0] * UCS_UF[0] + n[1] * UCS_UF[1] - c * UCS_UF[2]
        be = n[0] * UCS_VF[0] + n[1] * UCS_VF[1] - c * UCS_VF[2]
        ga = n[0] * UCS_OF[0] + n[1] * UCS_OF[1] - c * UCS_OF[2]
        # A = -al hu u1|v1| - be hv v1|u1| + ga |u1||v1| ; B = al hu fv u1 + be hv fu v1 - ga fu |v1| - ga fv |u1|
        Arow = np.array([-al * hu, -be * hv, ga, 0, 0, 0, 0])
        Brow = np.array([0, 0, 0, al * hu * fv, be * hv * fu, -ga * fv, -ga * fu])
        C = ga * fu * fv
        rows_b.append(-np.sign(C) * Brow / (2 * abs(C)))
        rows_q.append(Arow / C)
    return np.array(rows_b + rows_q)
