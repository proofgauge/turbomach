"""Dark propulsion cutaway renderer, proof sheet and demo GIF for turbomach."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .physics import EngineResult
from .presets import PRESET_LIST, Preset, simulate

BG = (6, 7, 11)
PANEL = (12, 14, 21)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
ACCENT = (255, 150, 60)
CYAN = (80, 220, 240)
AMBER = (255, 184, 72)
HOT = (255, 110, 60)
METAL = (118, 126, 146)
METAL_DARK = (52, 58, 74)
GRID = (30, 35, 50)

THERMAL = [
    (0.00, (20, 60, 150)),
    (0.12, (30, 150, 220)),
    (0.24, (70, 225, 240)),
    (0.40, (255, 196, 80)),
    (0.55, (255, 140, 50)),
    (0.72, (255, 92, 36)),
    (0.86, (255, 170, 90)),
    (1.00, (255, 246, 220)),
]


def _font(size: float, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + name)
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _mono(size: float):
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + "DejaVuSansMono.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _ramp(stops, t: float):
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:], strict=True):
        if t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return _lerp(c0, c1, f)
    return stops[-1][1]


def thermal_color(temp_k: float, t_cold: float = 220.0, t_hot: float = 2300.0):
    return _ramp(THERMAL, (temp_k - t_cold) / (t_hot - t_cold))


def _background(w: int, h: int) -> Image.Image:
    y = np.linspace(0.0, 1.0, h)[:, None]
    x = np.linspace(0.0, 1.0, w)[None, :]
    base = np.zeros((h, w, 3), dtype=np.float64)
    base[..., 0] = 6 + 6 * (1 - y)
    base[..., 1] = 7 + 7 * (1 - y)
    base[..., 2] = 11 + 12 * (1 - y)
    glow = np.exp(-(((x - 0.62) / 0.45) ** 2 + ((y - 0.38) / 0.35) ** 2))
    base[..., 0] += 16 * glow
    base[..., 1] += 8 * glow
    base[..., 2] += 4 * glow
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")


class Ax:
    """Maps engine axial coordinate x in [0, 1] and radius r (fraction of length) to pixels."""

    def __init__(self, x0: float, x1: float, yc: float):
        self.x0, self.x1, self.yc = x0, x1, yc
        self.length = x1 - x0

    def x(self, u: float) -> float:
        return self.x0 + u * self.length

    def y(self, r: float) -> float:
        return self.yc - r * self.length

    def r(self, px: float) -> float:
        return px / self.length


# ---------------------------------------------------------------- geometry

def _station_temp_profile(res: EngineResult, bypass: bool = False):
    sts = res.bypass_stations if bypass else res.stations
    xs = np.array([s.x for s in sts])
    ts = np.array([s.tt for s in sts])
    return xs, ts


def _temp_at(res: EngineResult, u: float, bypass: bool = False) -> float:
    xs, ts = _station_temp_profile(res, bypass)
    t = float(np.interp(u, xs, ts))
    # display colour is relative to ram-heated freestream Tt, so hypersonic intakes still read
    # as cold cyan and only compression / combustion glow amber and white-hot
    return t - max(0.0, res.stations[0].tt - 280.0)


def _flow_band(img: Image.Image, ax: Ax, u0: float, u1: float, r_in, r_out, res: EngineResult,
               bypass: bool = False, sign: int = -1, alpha: int = 235, n: int = 90,
               tint: tuple[int, int, int] | None = None) -> None:
    """Fill an annular flow passage with the axial thermal gradient."""
    d = ImageDraw.Draw(img, "RGBA")
    us = np.linspace(u0, u1, n)
    for a, b in zip(us[:-1], us[1:], strict=True):
        um = 0.5 * (a + b)
        col = thermal_color(_temp_at(res, um, bypass))
        if tint is not None:
            col = _lerp(col, tint, 0.35)
        ri_a, ro_a = r_in(a), r_out(a)
        ri_b, ro_b = r_in(b), r_out(b)
        if sign < 0:
            pts = [(ax.x(a), ax.y(ro_a)), (ax.x(b), ax.y(ro_b)), (ax.x(b), ax.y(ri_b)), (ax.x(a), ax.y(ri_a))]
        else:
            pts = [(ax.x(a), ax.y(-ro_a)), (ax.x(b), ax.y(-ro_b)), (ax.x(b), ax.y(-ri_b)), (ax.x(a), ax.y(-ri_a))]
        d.polygon(pts, fill=(*col, alpha))


def _wall(d: ImageDraw.ImageDraw, ax: Ax, pts_u_r, width: float, fill=METAL, mirror: bool = True) -> None:
    top = [(ax.x(u), ax.y(r)) for u, r in pts_u_r]
    d.line(top, fill=fill, width=max(1, int(round(width))), joint="curve")
    if mirror:
        bot = [(ax.x(u), ax.y(-r)) for u, r in pts_u_r]
        d.line(bot, fill=fill, width=max(1, int(round(width))), joint="curve")


def _casing(img: Image.Image, ax: Ax, pts_u_r, thick: float, s: float) -> None:
    """Draw a metallic nacelle/casing wall with a highlight."""
    d = ImageDraw.Draw(img, "RGBA")
    _wall(d, ax, pts_u_r, thick * s * 1.0, fill=(34, 38, 50))
    _wall(d, ax, pts_u_r, thick * s * 0.62, fill=(96, 104, 124))
    hi = [(u, r + 0.002) for u, r in pts_u_r]
    _wall(d, ax, hi, max(1.0, thick * s * 0.18), fill=(170, 178, 198))


def _blade_row(d: ImageDraw.ImageDraw, ax: Ax, u: float, r0: float, r1: float, phase: float,
               color, width: float, lean: float = 0.012) -> None:
    """One rotor/stator row drawn as a slightly curved blade in the cutaway (upper and lower)."""
    sway = lean * math.sin(phase)
    for sgn in (-1, 1):
        p0 = (ax.x(u - lean * 0.6), ax.y(sgn * r0))
        pm = (ax.x(u + sway), ax.y(sgn * 0.5 * (r0 + r1)))
        p1 = (ax.x(u + lean * 0.6), ax.y(sgn * r1))
        d.line([p0, pm, p1], fill=color, width=max(1, int(round(width))), joint="curve")


def _spool(d: ImageDraw.ImageDraw, ax: Ax, u0: float, u1: float, r: float, s: float) -> None:
    x0, x1 = ax.x(u0), ax.x(u1)
    d.rounded_rectangle([x0, ax.y(r), x1, ax.y(-r)], radius=int(r * ax.length * 0.8),
                        fill=(70, 76, 94), outline=(150, 158, 178), width=max(1, int(s)))
    d.line([(x0, ax.y(r * 0.35)), (x1, ax.y(r * 0.35))], fill=(190, 196, 212), width=max(1, int(s)))


def _hub(d: ImageDraw.ImageDraw, ax: Ax, pts_u_r, fill=(58, 64, 82)) -> None:
    """Solid centre body / spool drawn as shaded turned metal (lighter band near the axis)."""
    top = [(ax.x(u), ax.y(r)) for u, r in pts_u_r]
    bot = [(ax.x(u), ax.y(-r)) for u, r in reversed(pts_u_r)]
    d.polygon(top + bot, fill=_lerp(fill, (20, 22, 30), 0.25), outline=(150, 158, 178))
    for frac, alpha in ((0.80, 18), (0.45, 30), (0.18, 55)):
        band_top = [(ax.x(u), ax.y(r * frac)) for u, r in pts_u_r]
        band_bot = [(ax.x(u), ax.y(-r * frac)) for u, r in reversed(pts_u_r)]
        d.polygon(band_top + band_bot, fill=(255, 255, 255, alpha))
    srt = sorted(pts_u_r)
    line = []
    for u in np.linspace(srt[0][0], srt[-1][0], 40):
        rr = float(np.interp(u, [q[0] for q in srt], [q[1] for q in srt]))
        line.append((ax.x(u), ax.y(0.55 * rr)))
    d.line(line, fill=(205, 212, 228, 150), width=1)


def _spool(d: ImageDraw.ImageDraw, ax: Ax, u0: float, u1: float, r: float, s: float) -> None:
    x0, x1 = ax.x(u0), ax.x(u1)
    d.rounded_rectangle([x0, ax.y(r), x1, ax.y(-r)], radius=int(r * ax.length * 0.8),
                        fill=(70, 76, 94), outline=(150, 158, 178), width=max(1, int(s)))
    d.line([(x0, ax.y(r * 0.35)), (x1, ax.y(r * 0.35))], fill=(190, 196, 212), width=max(1, int(s)))


def _hub(d: ImageDraw.ImageDraw, ax: Ax, pts_u_r, fill=(58, 64, 82)) -> None:
    top = [(ax.x(u), ax.y(r)) for u, r in pts_u_r]
    bot = [(ax.x(u), ax.y(-r)) for u, r in reversed(pts_u_r)]
    d.polygon(top + bot, fill=fill, outline=(140, 148, 168))


def _plume(img: Image.Image, ax: Ax, u0: float, r0: float, length: float, res: EngineResult,
           s: float, spread: float = 0.12, diamonds: bool = False, tint=None, vertical: bool = False,
           cx_px: float | None = None, y_start: float | None = None, strength: float = 1.0) -> None:
    """Glowing exhaust plume with optional shock diamonds, drawn on a blurred glow layer."""
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow, "RGBA")
    core = Image.new("RGBA", img.size, (0, 0, 0, 0))
    c = ImageDraw.Draw(core, "RGBA")
    t_exit = res.stations[-1].tt
    base = thermal_color(max(t_exit + 350.0, 900.0))
    if tint is not None:
        base = tint
    n = 60
    for i in range(n):
        f0 = i / n
        f1 = (i + 1) / n
        a = int(200 * strength * (1 - f0) ** 1.3)
        col = _lerp(base, (255, 240, 210), max(0.0, 0.6 - f0))
        if vertical:
            rr0 = r0 * (1 + spread * f0 * 3)
            rr1 = r0 * (1 + spread * f1 * 3)
            y0 = y_start + f0 * length * ax.length
            y1 = y_start + f1 * length * ax.length
            g.polygon([(cx_px - rr0 * ax.length * 1.5, y0), (cx_px + rr0 * ax.length * 1.5, y0),
                       (cx_px + rr1 * ax.length * 1.5, y1), (cx_px - rr1 * ax.length * 1.5, y1)],
                      fill=(*col, a // 2))
            c.polygon([(cx_px - rr0 * ax.length * 0.7, y0), (cx_px + rr0 * ax.length * 0.7, y0),
                       (cx_px + rr1 * ax.length * 0.7, y1), (cx_px - rr1 * ax.length * 0.7, y1)],
                      fill=(*_lerp(col, (255, 255, 240), 0.5), min(255, a + 30)))
        else:
            rr0 = r0 * (1 + spread * f0 * 3 * (1 if not diamonds else 0.3))
            rr1 = r0 * (1 + spread * f1 * 3 * (1 if not diamonds else 0.3))
            xa, xb = ax.x(u0 + f0 * length), ax.x(u0 + f1 * length)
            g.polygon([(xa, ax.y(rr0 * 1.6)), (xb, ax.y(rr1 * 1.6)), (xb, ax.y(-rr1 * 1.6)), (xa, ax.y(-rr0 * 1.6))],
                      fill=(*col, a // 2))
            c.polygon([(xa, ax.y(rr0 * 0.65)), (xb, ax.y(rr1 * 0.65)), (xb, ax.y(-rr1 * 0.65)), (xa, ax.y(-rr0 * 0.65))],
                      fill=(*_lerp(col, (255, 255, 240), 0.45), min(255, a + 30)))
    if diamonds and not vertical:
        nd = 5
        for k in range(nd):
            fa = (k + 0.05) / nd * 0.85
            fb = (k + 0.95) / nd * 0.85
            fm = 0.5 * (fa + fb)
            xa, xb, xm = ax.x(u0 + fa * length), ax.x(u0 + fb * length), ax.x(u0 + fm * length)
            rr = r0 * 0.62 * (1 - 0.5 * fm)
            fade = int(235 * (1 - fm) ** 0.8)
            c.polygon([(xa, ax.yc), (xm, ax.y(rr)), (xb, ax.yc), (xm, ax.y(-rr))],
                      fill=(255, 236, 190, fade))
            g.polygon([(xa, ax.yc), (xm, ax.y(rr * 1.5)), (xb, ax.yc), (xm, ax.y(-rr * 1.5))],
                      fill=(255, 170, 80, fade // 2))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=6 * s))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
    img.paste(Image.alpha_composite(img.convert("RGBA"), core.filter(ImageFilter.GaussianBlur(radius=1.2 * s))).convert("RGB"))


def _shock_lines(d: ImageDraw.ImageDraw, ax: Ax, lines, color=(120, 230, 255, 190), width: float = 1.5) -> None:
    for (ua, ra), (ub, rb) in lines:
        d.line([(ax.x(ua), ax.y(ra)), (ax.x(ub), ax.y(rb))], fill=color, width=max(1, int(round(width))))
        d.line([(ax.x(ua), ax.y(-ra)), (ax.x(ub), ax.y(-rb))], fill=color, width=max(1, int(round(width))))


def _streamlines(d: ImageDraw.ImageDraw, ax: Ax, paths, phase: float, color=(170, 240, 255, 120)) -> None:
    for pts in paths:
        d.line([(ax.x(u), ax.y(r)) for u, r in pts], fill=color, width=1)
        # moving dashes
        us = np.linspace(0, 1, 60)
        pu = np.array([p[0] for p in pts])
        pr = np.array([p[1] for p in pts])
        for k in range(3):
            t = ((phase / (2 * math.pi)) * 0.5 + k / 3.0) % 1.0
            uu = float(np.interp(t, us, pu)) if len(pu) == len(us) else float(np.interp(t, np.linspace(0, 1, len(pu)), pu))
            rr = float(np.interp(t, np.linspace(0, 1, len(pr)), pr))
            x, y = ax.x(uu), ax.y(rr)
            d.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=(220, 250, 255, 220))


# ---------------------------------------------------------------- architectures

def _draw_turbofan(img, p: Preset, res: EngineResult, ax: Ax, s: float, phase: float, x_limit: float) -> dict:
    d = ImageDraw.Draw(img, "RGBA")
    hb = p.bpr >= 4.0
    rf = 0.215 if hb else 0.13  # fan tip radius
    rc = 0.105 if hb else 0.095  # core outer radius
    nac_end = 0.62 if hb else 0.50
    ab = res.metrics["afterburner"]

    # bypass flow (between core casing and fan nacelle)
    if hb:
        for sg in (-1, 1):
            _flow_band(img, ax, 0.19, 0.622, lambda u: _core_case(u, hb) + 0.004, lambda u: _nac_in(u) - 0.004,
                       res, bypass=True, sign=sg, tint=(90, 200, 240))
    # intake flow (inside the inlet lip, ahead of the fan)
    for sg in (-1, 1):
        _flow_band(img, ax, 0.0, 0.135, lambda u: 0.0, lambda u: (rf - 0.004) if hb else (rf - 0.002), res, sign=sg)
    # fan stage: flow through the fan rotor / stator disc (full face for the military fan)
    for sg in (-1, 1):
        _flow_band(img, ax, 0.135, 0.19, lambda u: 0.030,
                   lambda u: (_nac_in(u) - 0.004) if hb else (_core_outer(u, hb)), res, sign=sg)
    if not hb:
        # low-bypass military turbofan: thin bypass annulus around the core up to the mixer
        for sg in (-1, 1):
            _flow_band(img, ax, 0.19, 0.62, lambda u: _core_case(u, hb) + 0.003, lambda u: _core_case(u, hb) + 0.012,
                       res, bypass=False, sign=sg, tint=(90, 200, 240))
    # core flow: from behind the fan / booster through compressor, combustor, turbine and core nozzle
    for sg in (-1, 1):
        _flow_band(img, ax, 0.135, 0.93, lambda u: _core_hub(u, hb) if u > 0.2 else 0.030,
                   lambda u: _core_outer(u, hb), res, sign=sg)
    if not hb:
        # afterburner duct flow fills full duct
        pass
    d = ImageDraw.Draw(img, "RGBA")

    # fan spinner
    _hub(d, ax, [(0.03, 0.0), (0.07, 0.024), (0.13, 0.030), (0.13, 0.0)])
    # core hub / spool
    hub_pts = [(u, _core_hub(u, hb)) for u in np.linspace(0.13, 0.80, 30)]
    _hub(d, ax, hub_pts + [(0.80, 0.0), (0.13, 0.0)])

    # fan blades
    _blade_row(d, ax, 0.145, 0.030, rf - 0.012, phase, (205, 214, 232), 3.2 * s, lean=0.014)
    _blade_row(d, ax, 0.185, 0.034 if hb else 0.03, rf - 0.012 if hb else rc - 0.01, phase + 1.3,
               (140, 150, 172), 2.2 * s)
    # core compressor stages
    n_st = 8 if hb else 6
    for i in range(n_st):
        u = 0.25 + i * (0.16 / n_st)
        ro = _core_outer(u, hb) - 0.004
        ri = _core_hub(u, hb) + 0.002
        _blade_row(d, ax, u, ri, ro, phase * 1.4 + i, (220, 190, 140) if i % 2 == 0 else (170, 150, 120),
                   1.8 * s, lean=0.006)
    # combustor liner glow
    for sgn in (-1, 1):
        y_a, y_b = sorted([ax.y(sgn * (_core_hub(0.47, hb))), ax.y(sgn * _core_outer(0.47, hb))])
        d.rectangle([ax.x(0.435), y_a, ax.x(0.505), y_b], outline=(255, 220, 150, 200), width=max(1, int(s)))
        # fuel injectors
        d.line([(ax.x(0.425), ax.y(sgn * _core_outer(0.425, hb))), (ax.x(0.44), ax.y(sgn * (_core_outer(0.44, hb) - 0.012)))],
               fill=(255, 210, 120), width=max(1, int(2 * s)))
    # turbine stages
    for i in range(4 if hb else 3):
        u = 0.53 + i * 0.022
        _blade_row(d, ax, u, _core_hub(u, hb) + 0.002, _core_outer(u, hb) - 0.004, -phase * 1.4 + i,
                   (255, 170, 120) if i % 2 == 0 else (220, 130, 100), 2.0 * s, lean=0.006)

    # core casing
    core_case = [(0.13, 0.030)] + [(u, _core_case(u, hb)) for u in np.linspace(0.15, 0.90, 40)]
    _casing(img, ax, core_case, 4.0, s)
    # nacelle
    if hb:
        nac = [(0.0, rf + 0.012), (0.03, rf + 0.03), (0.12, rf + 0.034), (0.40, rf + 0.03), (0.52, rf + 0.018),
               (nac_end, rf - 0.012)]
    else:
        nac = [(0.0, rf + 0.01), (0.03, rf + 0.022), (0.15, rf + 0.024), (0.40, rf + 0.02)]
        # military: outer casing continues to nozzle
        nac += [(0.62, rc + 0.012), (0.80, rc + 0.010), (0.88, rc + 0.016), (0.93, (rc + 0.03) if ab else rc + 0.004)]
    _casing(img, ax, nac, 6.0 if hb else 5.0, s)
    d = ImageDraw.Draw(img, "RGBA")

    # exhaust cone
    _hub(d, ax, [(0.80, _core_hub(0.80, hb)), (0.90, 0.0)], fill=(92, 70, 64))

    # station markers
    marks = [("0", 0.0), ("2", 0.12), ("13", 0.20), ("3", 0.42), ("4", 0.50), ("5", 0.61), ("7", 0.80), ("9", 0.93)]
    r_top = (rf + 0.034) if hb else (rf + 0.024)
    exit_r = (rf - 0.02) if hb else (rc + 0.02 if ab else rc)
    _plume(img, ax, 0.935, _core_outer(0.93, hb) * 0.9, (0.30 if ab else 0.16) * (x_limit - ax.x(0.93)) / (0.3 * ax.length) + 0.05,
           res, s, diamonds=ab or p.mach > 1.2, strength=1.0 if ab else 0.75)
    if hb:
        # bypass plumes
        _plume(img, ax, nac_end + 0.005, 0.035, 0.20, res, s, strength=0.45, tint=(120, 220, 255))
    _ = exit_r
    return {"marks": marks, "r_top": r_top + 0.02}


def _nac_in(u: float) -> float:
    """Inner surface of the fan nacelle (high bypass)."""
    pts = [(0.0, 0.215), (0.03, 0.222), (0.12, 0.226), (0.40, 0.222), (0.52, 0.208), (0.62, 0.178)]
    return float(np.interp(u, [a for a, _ in pts], [b for _, b in pts]))


def _core_case(u: float, hb: bool) -> float:
    if hb:
        pts = [(0.0, 0.030), (0.13, 0.030), (0.20, 0.111), (0.42, 0.076), (0.52, 0.080),
               (0.64, 0.086), (0.86, 0.082), (0.93, 0.062)]
    else:
        pts = [(0.0, 0.030), (0.13, 0.030), (0.20, 0.101), (0.42, 0.081), (0.86, 0.087), (0.93, 0.075)]
    return float(np.interp(u, [a for a, _ in pts], [b for _, b in pts]))


def _core_outer(u: float, hb: bool) -> float:
    return _core_case(u, hb) - 0.006


def _core_hub(u: float, hb: bool) -> float:
    if u < 0.2:
        return 0.030
    if u < 0.42:
        return 0.030 + 0.008 * (u - 0.2) / 0.22
    if u < 0.64:
        return 0.038
    if u < 0.80:
        return 0.038 - 0.012 * (u - 0.64) / 0.16
    return 0.026 * max(0.0, 1 - (u - 0.80) / 0.10)


def _draw_turbojet(img, p: Preset, res: EngineResult, ax: Ax, s: float, phase: float, x_limit: float) -> dict:
    d = ImageDraw.Draw(img, "RGBA")
    ri = 0.10
    # intake ramp (variable ramp) - rectangular intake top & bottom wedges
    _flow_band(img, ax, 0.0, 0.95, lambda u: _tj_hub(u), lambda u: _tj_outer(u), res)
    _flow_band(img, ax, 0.0, 0.95, lambda u: _tj_hub(u), lambda u: _tj_outer(u), res, sign=1)
    d = ImageDraw.Draw(img, "RGBA")
    # ramps
    ramp = [(0.0, ri + 0.055), (0.10, ri + 0.02), (0.20, ri + 0.004)]
    _wall(d, ax, ramp, 4 * s, fill=(150, 156, 176))
    # oblique shocks from ramp corners into intake
    _shock_lines(d, ax, [((0.0, ri + 0.055), (0.17, 0.0)), ((0.10, ri + 0.02), (0.24, -0.0))],
                 color=(120, 230, 255, 200), width=1.6 * s)
    _shock_lines(d, ax, [((0.24, 0.0), (0.27, ri))], color=(160, 240, 255, 160), width=1.2 * s)
    _hub(d, ax, [(u, _tj_hub(u)) for u in np.linspace(0.2, 0.86, 30)] + [(0.86, 0.0), (0.2, 0.0)])
    for i in range(7):
        u = 0.24 + i * 0.024
        _blade_row(d, ax, u, _tj_hub(u) + 0.002, _tj_outer(u) - 0.004, phase * 1.3 + i,
                   (225, 195, 140) if i % 2 == 0 else (170, 150, 120), 1.8 * s, lean=0.006)
    for sgn in (-1, 1):
        ya, yb = sorted([ax.y(sgn * _tj_hub(0.46)), ax.y(sgn * _tj_outer(0.46))])
        d.rectangle([ax.x(0.42), ya, ax.x(0.50), yb], outline=(255, 220, 150, 200), width=max(1, int(s)))
    for i in range(2):
        u = 0.525 + i * 0.025
        _blade_row(d, ax, u, _tj_hub(u) + 0.002, _tj_outer(u) - 0.004, -phase * 1.3 + i, (255, 170, 120), 2.0 * s)
    case = [(0.20, ri + 0.012)] + [(u, _tj_outer(u) + 0.008) for u in np.linspace(0.22, 0.95, 30)]
    _casing(img, ax, case, 5.0, s)
    d = ImageDraw.Draw(img, "RGBA")
    _hub(d, ax, [(0.80, _tj_hub(0.80)), (0.90, 0.0)], fill=(92, 70, 64))
    plen = 0.9 * (x_limit - ax.x(0.95)) / ax.length
    _plume(img, ax, 0.955, 0.055, max(plen, 0.1), res, s, diamonds=True, strength=0.9)
    marks = [("0", 0.0), ("2", 0.2), ("3", 0.41), ("4", 0.50), ("5", 0.58), ("7", 0.76), ("9", 0.95)]
    return {"marks": marks, "r_top": ri + 0.075}


def _tj_outer(u: float) -> float:
    if u < 0.2:
        return 0.10 - 0.0 * u
    if u < 0.41:
        return 0.10 - 0.025 * (u - 0.2) / 0.21
    if u < 0.80:
        return 0.078
    return 0.078 - 0.022 * (u - 0.80) / 0.10 + 0.012 * max(0.0, (u - 0.90) / 0.05)


def _tj_hub(u: float) -> float:
    if u < 0.2:
        return 0.0
    if u < 0.24:
        return 0.04 * (u - 0.2) / 0.04
    if u < 0.80:
        return 0.042
    return 0.042 * max(0.0, 1 - (u - 0.80) / 0.08)


def _draw_ramjet(img, p: Preset, res: EngineResult, ax: Ax, s: float, phase: float, x_limit: float) -> dict:
    d = ImageDraw.Draw(img, "RGBA")
    scram = p.kind == "scramjet"
    _flow_band(img, ax, 0.0, 0.97, lambda u: _rj_hub(u, scram), lambda u: _rj_outer(u, scram), res)
    _flow_band(img, ax, 0.0, 0.97, lambda u: _rj_hub(u, scram), lambda u: _rj_outer(u, scram), res, sign=1)
    d = ImageDraw.Draw(img, "RGBA")
    if scram:
        # wedge forebody compression ramps (lower body) and cowl shocks
        body = [(0.0, 0.0), (0.12, -0.035), (0.26, -0.07), (0.40, -0.075), (0.62, -0.07), (0.80, -0.03), (0.97, 0.10)]
        # draw forebody as filled wedge below center (scramjet is asymmetric): draw centerbody instead
        _hub(d, ax, [(0.0, 0.0), (0.18, 0.03), (0.32, 0.045), (0.62, 0.045), (0.80, 0.03), (0.97, 0.0)], fill=(64, 60, 70))
        _shock_lines(d, ax, [((0.0, 0.0), (0.20, 0.10)), ((0.18, 0.03), (0.30, 0.10))], color=(120, 230, 255, 210), width=1.6 * s)
        # shock train in isolator 0.30-0.42
        train = []
        for k in range(5):
            ua = 0.30 + k * 0.024
            train.append(((ua, 0.10 if k % 2 == 0 else 0.045), (ua + 0.024, 0.045 if k % 2 == 0 else 0.10)))
        _shock_lines(d, ax, train, color=(255, 220, 150, 190), width=1.3 * s)
        # hydrogen injectors
        for u in (0.44, 0.47):
            for sgn in (-1, 1):
                x = ax.x(u)
                y = ax.y(sgn * 0.10)
                d.polygon([(x - 4 * s, y), (x + 4 * s, y), (x, ax.y(sgn * 0.075))], fill=(170, 230, 255))
        _ = body
    else:
        # inlet spike
        _hub(d, ax, [(0.0, 0.0), (0.30, 0.055), (0.40, 0.05), (0.40, 0.0)], fill=(70, 74, 92))
        _shock_lines(d, ax, [((0.0, 0.0), (0.19, 0.125)), ((0.19, 0.125), (0.30, 0.06))],
                     color=(120, 230, 255, 210), width=1.6 * s)
        # flame holders (V-gutters)
        for sgn in (-1, 1):
            for rr in (0.055, 0.095):
                x = ax.x(0.47)
                y = ax.y(sgn * rr)
                d.polygon([(x, y - 4 * s), (x, y + 4 * s), (x + 7 * s, y)], outline=(255, 220, 160), width=max(1, int(s)))
        _hub(d, ax, [(0.40, 0.05), (0.62, 0.05), (0.80, 0.035), (0.84, 0.0), (0.40, 0.0)], fill=(70, 60, 60))
    outer = [(0.19 if not scram else 0.20, 0.125 if not scram else 0.10)]
    outer += [(u, _rj_outer(u, scram) + 0.008) for u in np.linspace(0.22 if not scram else 0.21, 0.97, 30)]
    _casing(img, ax, outer, 5.0, s)
    if not scram:
        lip = [(0.15, 0.15), (0.19, 0.125)]
        _wall(ImageDraw.Draw(img, "RGBA"), ax, lip, 3 * s, fill=(150, 156, 176))
    plen = 0.9 * (x_limit - ax.x(0.97)) / ax.length
    _plume(img, ax, 0.975, 0.07, max(plen, 0.1), res, s, diamonds=not scram, strength=1.0,
           tint=(170, 200, 255) if scram else None)
    marks = [("0", 0.0), ("2", 0.30), ("3", 0.42), ("4", 0.66), ("7", 0.80), ("9", 0.97)]
    return {"marks": marks, "r_top": 0.17}


def _rj_outer(u: float, scram: bool) -> float:
    if scram:
        if u < 0.20:
            return 0.10 + 0.03 * (1 - u / 0.20)  # capture stream tube (drawn as open flow)
        if u < 0.66:
            return 0.10
        return 0.10 + 0.05 * (u - 0.66) / 0.31
    if u < 0.19:
        return 0.125
    if u < 0.40:
        return 0.125 - 0.02 * (u - 0.19) / 0.21
    if u < 0.80:
        return 0.105
    return 0.105 - 0.03 * (u - 0.80) / 0.08 + 0.035 * max(0.0, (u - 0.88) / 0.09)


def _rj_hub(u: float, scram: bool) -> float:
    if scram:
        if u < 0.18:
            return 0.0
        if u < 0.32:
            return 0.03 + 0.015 * (u - 0.18) / 0.14
        if u < 0.62:
            return 0.045
        if u < 0.80:
            return 0.045 - 0.015 * (u - 0.62) / 0.18
        return 0.03 * max(0.0, 1 - (u - 0.80) / 0.17)
    if u < 0.30:
        return 0.055 * u / 0.30
    if u < 0.40:
        return 0.055
    if u < 0.42:
        return 0.05
    return 0.0


def _draw_liftfan(img, p: Preset, res: EngineResult, ax: Ax, s: float, phase: float, x_limit: float,
                  view_bot: float) -> dict:
    d = ImageDraw.Draw(img, "RGBA")
    # horizontal engine core from u=0.30 to 0.86, lift fan housed vertically at u ~ 0.17
    rc = 0.085
    _flow_band(img, ax, 0.30, 0.88, lambda u: _lf_hub(u), lambda u: rc, res)
    _flow_band(img, ax, 0.30, 0.88, lambda u: _lf_hub(u), lambda u: rc, res, sign=1)
    d = ImageDraw.Draw(img, "RGBA")
    # intake lip at front of core
    _hub(d, ax, [(0.30, 0.0), (0.36, 0.035), (0.80, 0.035), (0.84, 0.0)], fill=(64, 70, 88))
    _blade_row(d, ax, 0.375, 0.035, rc - 0.004, phase, (205, 214, 232), 2.6 * s)
    for i in range(6):
        u = 0.41 + i * 0.022
        _blade_row(d, ax, u, 0.037, rc - 0.004, phase * 1.4 + i, (225, 195, 140) if i % 2 == 0 else (170, 150, 120),
                   1.6 * s, lean=0.005)
    for sgn in (-1, 1):
        ya, yb = sorted([ax.y(sgn * 0.035), ax.y(sgn * rc)])
        d.rectangle([ax.x(0.555), ya, ax.x(0.62), yb], outline=(255, 220, 150, 200), width=max(1, int(s)))
    for i in range(3):
        u = 0.64 + i * 0.022
        _blade_row(d, ax, u, 0.037, rc - 0.004, -phase * 1.4 + i, (255, 170, 120), 2.0 * s)
    _casing(img, ax, [(0.30, rc + 0.008), (0.86, rc + 0.008)], 5.0, s)
    d = ImageDraw.Draw(img, "RGBA")

    # lift fan: vertical duct ahead of the core
    fx = ax.x(0.16)
    fw = 0.11 * ax.length  # half width
    top = ax.y(rc + 0.05)
    bot = ax.y(-(rc + 0.10))
    fan_t = res.bypass_stations[0].tt if res.bypass_stations else 300.0
    col_in = thermal_color(res.stations[1].tt)
    col_out = thermal_color(fan_t + 40)
    d.polygon([(fx - fw, top), (fx + fw, top), (fx + fw * 0.92, bot), (fx - fw * 0.92, bot)], fill=(*col_in, 200))
    ymid = 0.5 * (top + bot) + 6 * s
    d.polygon([(fx - fw * 0.97, ymid), (fx + fw * 0.97, ymid), (fx + fw * 0.92, bot), (fx - fw * 0.92, bot)],
              fill=(*col_out, 220))
    # fan blades (horizontal rotor seen edge-on) with phase-dependent apparent width
    for k, yy in enumerate((ymid - 5 * s, ymid + 5 * s)):
        span = fw * (0.55 + 0.4 * abs(math.cos(phase + k * 0.8)))
        d.line([(fx - fw * 0.95, yy), (fx - fw * 0.95 + (fw * 0.95 - span * 0.0), yy)], fill=(0, 0, 0, 0))
        d.polygon([(fx - span, yy - 2.2 * s), (fx + span, yy - 2.2 * s), (fx + span * 0.9, yy + 2.2 * s),
                   (fx - span * 0.9, yy + 2.2 * s)], fill=(210, 218, 234) if k == 0 else (160, 170, 192))
    d.ellipse([fx - 7 * s, ymid - 9 * s, fx + 7 * s, ymid + 9 * s], fill=(80, 86, 104), outline=(170, 178, 198))
    # duct walls
    for sgn in (-1, 1):
        d.line([(fx + sgn * (fw + 3 * s), top - 8 * s), (fx + sgn * (fw + 3 * s), bot)], fill=(40, 44, 58), width=int(7 * s))
        d.line([(fx + sgn * (fw + 3 * s), top - 8 * s), (fx + sgn * (fw + 3 * s), bot)], fill=(104, 112, 132), width=int(4 * s))
    d.arc([fx - fw - 8 * s, top - 16 * s, fx - fw + 12 * s, top + 4 * s], 180, 270, fill=(150, 158, 178), width=int(3 * s))
    # drive shaft from core to lift fan (with clutch)
    d.line([(fx, ymid), (ax.x(0.33), ymid)], fill=(190, 196, 212), width=max(2, int(3 * s)))
    d.rectangle([ax.x(0.27), ymid - 6 * s, ax.x(0.30), ymid + 6 * s], fill=(120, 128, 150), outline=(200, 206, 220))
    d.line([(ax.x(0.33), ymid), (ax.x(0.33), ax.yc)], fill=(190, 196, 212), width=max(2, int(3 * s)))

    # lift fan downwash plume
    lf_len = max(10.0, view_bot - bot - 4 * s)
    _plume(img, ax, 0, 0.085, 0.1, res, s, vertical=True, cx_px=fx, y_start=bot + 2 * s, strength=0.8,
           tint=(110, 215, 250))
    _ = lf_len

    # vectored rear nozzle: bends downward 90 degrees
    nx = ax.x(0.90)
    ny_top = ax.y(rc + 0.008)
    bend_r = 0.11 * ax.length
    hot = thermal_color(res.stations[-2].tt)
    path_outer = []
    path_inner = []
    for a in np.linspace(0, math.pi / 2, 24):
        path_outer.append((nx + (bend_r + rc * ax.length) * math.sin(a) * 0.9, ax.yc - (rc + 0.008) * ax.length * math.cos(a) + 0))
        path_inner.append((nx + max(bend_r - rc * ax.length, 4) * math.sin(a) * 0.9, ax.yc + (rc + 0.008) * ax.length * math.cos(a)))
    d.polygon(path_outer + path_inner[::-1], fill=(*hot, 230))
    # lower duct continuation
    yb1 = ax.yc + bend_r * 0.9
    xo0 = path_outer[-1][0]
    xi0 = path_inner[-1][0]
    y_exit = min(view_bot - 2 * s, yb1 + 0.06 * ax.length)
    d.polygon([(xi0, yb1), (xo0, yb1), (xo0, y_exit), (xi0, y_exit)], fill=(*thermal_color(res.stations[-1].tt + 200), 230))
    d.line(path_outer + [(xo0, y_exit)], fill=(104, 112, 132), width=int(5 * s), joint="curve")
    d.line(path_inner + [(xi0, y_exit)], fill=(104, 112, 132), width=int(5 * s), joint="curve")
    _ = ny_top
    _plume(img, ax, 0, 0.04, 0.1, res, s, vertical=True, cx_px=0.5 * (xi0 + xo0), y_start=y_exit + 2 * s, strength=0.9)
    marks = [("0", 0.30), ("2", 0.37), ("3", 0.53), ("4", 0.61), ("5", 0.70), ("7", 0.82)]
    return {"marks": marks, "r_top": rc + 0.06, "fan_label": (fx, top - 20 * s)}


def _lf_hub(u: float) -> float:
    if u < 0.36:
        return 0.035 * max(0.0, (u - 0.30) / 0.06)
    if u < 0.80:
        return 0.035
    return 0.035 * max(0.0, 1 - (u - 0.80) / 0.05)


# ---------------------------------------------------------------- plots

def _plot_strip(img: Image.Image, p: Preset, res: EngineResult, box, s: float) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    gap = 14 * s
    w = (x1 - x0 - gap) * 0.58
    a = [x0, y0, x0 + w, y1]
    b = [x0 + w + gap, y0, x1, y1]
    for bx in (a, b):
        d.rounded_rectangle(bx, radius=int(5 * s), fill=(10, 12, 18, 235), outline=(38, 44, 62, 255))

    # --- station plot
    px0, py0, px1, py1 = a[0] + 40 * s, a[1] + 24 * s, a[2] - 44 * s, a[3] - 20 * s
    d.text((a[0] + 10 * s, a[1] + 6 * s), "Station total temperature Tt (K)  &  total pressure Pt (kPa)",
           fill=MUTED, font=_font(10.5 * s, bold=True))
    sts = res.stations
    labels = [st.sid for st in sts]
    tt = np.array([st.tt for st in sts])
    pt = np.array([st.pt / 1000.0 for st in sts]) / 1.0
    pt_plot = np.log10(np.maximum(pt, 0.5))
    n = len(sts)
    xs = np.linspace(px0, px1, n)
    tmin, tmax = 0.0, max(tt.max() * 1.12, 600)
    pmin, pmax = pt_plot.min() - 0.15, pt_plot.max() + 0.15
    for g in range(4):
        yy = py0 + (py1 - py0) * g / 3
        d.line([(px0, yy), (px1, yy)], fill=(*GRID, 255))
        tv = tmax - (tmax - tmin) * g / 3
        d.text((px0 - 5 * s, yy), f"{tv:.0f}", fill=(255, 170, 110), font=_mono(8.5 * s), anchor="rm")
        pv = 10 ** (pmax - (pmax - pmin) * g / 3)
        d.text((px1 + 5 * s, yy), f"{pv:.0f}" if pv >= 10 else f"{pv:.1f}", fill=CYAN, font=_mono(8.5 * s), anchor="lm")
    tpts = [(x, py1 - (py1 - py0) * (t - tmin) / (tmax - tmin)) for x, t in zip(xs, tt, strict=True)]
    ppts = [(x, py1 - (py1 - py0) * (q - pmin) / (pmax - pmin)) for x, q in zip(xs, pt_plot, strict=True)]
    # thermal bars
    bw = (px1 - px0) / n * 0.42
    for x, (_xx, yy), t in zip(xs, tpts, tt, strict=True):
        col = thermal_color(t)
        d.rectangle([x - bw / 2, yy, x + bw / 2, py1], fill=(*col, 110))
    d.line(tpts, fill=(255, 170, 100), width=max(2, int(2.2 * s)), joint="curve")
    d.line(ppts, fill=CYAN, width=max(1, int(1.8 * s)), joint="curve")
    for (x, y) in tpts:
        d.ellipse([x - 2.6 * s, y - 2.6 * s, x + 2.6 * s, y + 2.6 * s], fill=(255, 210, 150))
    for (x, y) in ppts:
        d.rectangle([x - 2.2 * s, y - 2.2 * s, x + 2.2 * s, y + 2.2 * s], fill=CYAN)
    for x, lab in zip(xs, labels, strict=True):
        d.text((x, py1 + 4 * s), lab, fill=TEXT, font=_mono(9 * s), anchor="ma")
    if res.bypass_stations:
        bs = res.bypass_stations
        bx = [float(np.interp(st.x, [s_.x for s_ in sts], xs)) for st_ in [0] for st in bs]
        bt = [(x, py1 - (py1 - py0) * (st.tt - tmin) / (tmax - tmin)) for x, st in zip(bx, bs, strict=True)]
        d.line(bt, fill=(120, 220, 255), width=max(1, int(1.4 * s)))
        for (x, y), _st in zip(bt, bs, strict=True):
            d.ellipse([x - 2 * s, y - 2 * s, x + 2 * s, y + 2 * s], outline=(160, 235, 255), width=max(1, int(s)))

    # --- T-s diagram
    qx0, qy0, qx1, qy1 = b[0] + 40 * s, b[1] + 24 * s, b[2] - 12 * s, b[3] - 20 * s
    d.text((b[0] + 10 * s, b[1] + 6 * s), "Brayton cycle  T–s diagram", fill=MUTED, font=_font(10.5 * s, bold=True))
    ts = res.ts_core
    ss = np.array([q[0] for q in ts])
    tt2 = np.array([q[1] for q in ts])
    smin, smax = ss.min(), ss.max()
    span = max(smax - smin, 1.0)
    smin -= 0.06 * span
    smax += 0.06 * span
    tlo, thi = tt2.min() * 0.92, tt2.max() * 1.08
    for g in range(4):
        yy = qy0 + (qy1 - qy0) * g / 3
        d.line([(qx0, yy), (qx1, yy)], fill=(*GRID, 255))
        tv = thi - (thi - tlo) * g / 3
        d.text((qx0 - 5 * s, yy), f"{tv:.0f}", fill=MUTED, font=_mono(8.5 * s), anchor="rm")
    pts = [(qx0 + (qx1 - qx0) * (q[0] - smin) / (smax - smin), qy1 - (qy1 - qy0) * (q[1] - tlo) / (thi - tlo)) for q in ts]
    # cycle fill
    d.polygon(pts, fill=(255, 140, 60, 40))
    for (xa, ya), (xb, yb), qa, qb in zip(pts[:-1], pts[1:], ts[:-1], ts[1:], strict=True):
        col = thermal_color(0.5 * (qa[1] + qb[1]))
        d.line([(xa, ya), (xb, yb)], fill=col, width=max(2, int(2.2 * s)))
    names = [st.sid for st in res.stations if st.sid != "9"]
    names = ["0"] + names + ["9"]
    for i, ((x, y), nm) in enumerate(zip(pts, names, strict=False)):
        d.ellipse([x - 2.6 * s, y - 2.6 * s, x + 2.6 * s, y + 2.6 * s], fill=(255, 236, 210))
        if i == 0:
            continue
        dy = -11 * s if i % 2 == 1 else 3 * s
        d.text((x + 3 * s, y + dy), nm, fill=TEXT, font=_mono(8.5 * s))
    d.text(((qx0 + qx1) / 2, qy1 + 4 * s), "specific entropy s →", fill=MUTED, font=_font(8.5 * s), anchor="ma")


# ---------------------------------------------------------------- frame

def render_frame(p: Preset, res: EngineResult, width: int = 960, height: int = 600, phase: float = 0.0,
                 banner: str | None = None) -> Image.Image:
    s = width / 960.0
    img = _background(width, height)
    d = ImageDraw.Draw(img, "RGBA")
    m = res.metrics

    d.text((18 * s, 10 * s), p.title, fill=TEXT, font=_font(21 * s, bold=True))
    d.text((18 * s, 37 * s), p.tagline, fill=MUTED, font=_font(12 * s))
    brand = "turbomach"
    bf = _font(13 * s, bold=True)
    d.text((width - 18 * s - d.textlength(brand, font=bf), 13 * s), brand, fill=ACCENT, font=bf)

    hud_h = 60 * s
    hud_y0 = height - hud_h - 10 * s
    strip_h = 124 * s
    strip_y1 = hud_y0 - 8 * s
    strip_y0 = strip_y1 - strip_h
    view_top = 78 * s
    view_bot = strip_y0 - 8 * s

    # engine axis mapping: leave room for plume on the right
    plume_room = 0.0 if p.kind == "liftfan" else 0.26
    left = 0.05 if p.kind != "liftfan" else 0.02
    x_limit = width - 22 * s
    avail = width - 50 * s
    length_px = avail / (1.0 + plume_room) * (1 - left)
    x0 = 30 * s + left * avail
    yc = 0.5 * (view_top + view_bot) + (6 * s if p.kind != "liftfan" else -22 * s)
    # limit by vertical space
    max_r = 0.27
    if (view_bot - view_top) / 2 < max_r * length_px:
        length_px = (view_bot - view_top) / 2 / max_r
    ax = Ax(x0, x0 + length_px, yc)

    if p.kind == "turbofan":
        info = _draw_turbofan(img, p, res, ax, s, phase, x_limit)
    elif p.kind == "turbojet":
        info = _draw_turbojet(img, p, res, ax, s, phase, x_limit)
    elif p.kind in ("ramjet", "scramjet"):
        info = _draw_ramjet(img, p, res, ax, s, phase, x_limit)
    else:
        info = _draw_liftfan(img, p, res, ax, s, phase, x_limit, view_bot)
    d = ImageDraw.Draw(img, "RGBA")

    # station labels above engine
    lab_y = view_top - 14 * s
    last_x = -1e9
    for sid, u in info["marks"]:
        x = ax.x(u)
        if x - last_x < 16 * s:
            continue
        last_x = x
        d.line([(x, lab_y + 12 * s), (x, ax.y(info["r_top"]) - 2 * s)], fill=(90, 100, 125, 160), width=1)
        d.text((x, lab_y), sid, fill=(200, 210, 230), font=_mono(10 * s), anchor="ma")

    # status badge (top-right of view)
    if p.kind in ("ramjet", "scramjet"):
        badge = "NO ROTATING MACHINERY · 0 COMPRESSOR STAGES"
        if p.kind == "scramjet":
            badge = f"SUPERSONIC COMBUSTION · COMBUSTOR MACH {m['combustor_mach']:.1f} · LH2"
    elif m["afterburner"]:
        badge = f"AFTERBURNER LIT · {p.ab_temp:.0f} K · SHOCK DIAMONDS"
    elif p.kind == "liftfan":
        badge = "HOVER · LIFT FAN + VECTORED REAR NOZZLE DOWN"
    elif p.kind == "turbojet":
        badge = "DRY SUPERCRUISE · REHEAT OFF · VARIABLE-RAMP INTAKE"
    else:
        badge = "CRUISE · SEPARATE-FLOW BYPASS NOZZLES"
    rf = _font(10.5 * s, bold=True)
    tw = d.textlength(badge, font=rf)
    rx = width - 22 * s - tw
    ry = view_top - 17 * s
    col = HOT if m["afterburner"] else CYAN
    d.rounded_rectangle([rx - 8 * s, ry - 3 * s, rx + tw + 8 * s, ry + 15 * s], radius=int(4 * s),
                        fill=(8, 10, 16, 210), outline=(50, 56, 74, 255))
    d.text((rx, ry), badge, fill=col, font=rf)
    if banner:
        bf2 = _font(11 * s, bold=True)
        d.rounded_rectangle([18 * s, ry - 3 * s, 26 * s + d.textlength(banner, font=bf2), ry + 15 * s],
                            radius=int(4 * s), fill=(8, 10, 16, 220), outline=(80, 90, 120, 255))
        d.text((22 * s, ry), banner, fill=AMBER, font=bf2)

    _plot_strip(img, p, res, [14 * s, strip_y0, width - 14 * s, strip_y1], s)

    # HUD
    d = ImageDraw.Draw(img, "RGBA")
    cells = [
        ("FLIGHT MACH", f"{m['mach']:.2f}"),
        ("ALTITUDE", f"{m['altitude_km']:.0f} km"),
        ("NET THRUST", f"{m['net_thrust_kn']:.1f} kN"),
        ("TSFC", f"{m['tsfc_g_kn_s']:.1f} g/kN·s"),
        ("OPR / BPR", f"{m['overall_pressure_ratio']:.1f} / {m['bypass_ratio']:.2f}"),
        ("OVERALL EFF", f"{100 * m['overall_efficiency']:.1f} %"),
    ]
    d.rounded_rectangle([14 * s, hud_y0, width - 14 * s, hud_y0 + hud_h], radius=int(6 * s),
                        fill=(10, 12, 18, 240), outline=(40, 46, 64, 255))
    cw = (width - 28 * s) / len(cells)
    for i, (k, val) in enumerate(cells):
        cx = 14 * s + i * cw
        if i:
            d.line([(cx, hud_y0 + 10 * s), (cx, hud_y0 + hud_h - 10 * s)], fill=(40, 46, 64, 255), width=1)
        d.text((cx + 12 * s, hud_y0 + 8 * s), k, fill=MUTED, font=_font(9.5 * s, bold=True))
        d.text((cx + 12 * s, hud_y0 + 25 * s), val, fill=TEXT if i != 3 else (255, 190, 120), font=_mono(18 * s))
    return img


def render_preset(key: str, width: int = 960, height: int = 600, **overrides) -> Image.Image:
    p, res = simulate(key, **overrides)
    return render_frame(p, res, width, height)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    tw, th, pad, header, cols = 960, 600, 16, 84, 3
    rows = 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, header + rows * th + (rows + 1) * pad), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 16), "turbomach · Brayton-cycle jet engine station solver & propulsion cutaways",
           fill=TEXT, font=_font(28, bold=True))
    d.text((pad + 4, 54),
           "ISA atmosphere · station-by-station Tt / Pt · thrust, TSFC, OPR/BPR, ηth · ηp · high-bypass, afterburner, supercruise, ramjet, scramjet, VTOL lift fan · MIT",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(PRESET_LIST):
        pr, res = simulate(p.key)
        tile = render_frame(pr, res, tw, th, phase=0.6 * i)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def demo_frames(n: int = 60) -> list[Image.Image]:
    """Mach sweep on the military turbofan, then afterburner ignition."""
    frames = []
    n_sweep = int(n * 0.5)
    for k in range(n_sweep):
        t = k / max(1, n_sweep - 1)
        mach = 0.4 + 1.6 * (0.5 - 0.5 * math.cos(math.pi * t))
        p, res = simulate("supersonic-afterburner", mach=mach, afterburner=False)
        frames.append(render_frame(p, res, 480, 270, phase=k * 0.7,
                                   banner=f"Mach sweep  M {mach:.2f}  ·  afterburner OFF"))
    n_ab = n - n_sweep
    for k in range(n_ab):
        t = k / max(1, n_ab - 1)
        tit_ab = 1300.0 + 800.0 * min(1.0, t * 1.6)
        p, res = simulate("supersonic-afterburner", mach=2.0, afterburner=True)
        lit = t > 0.12
        if not lit:
            p, res = simulate("supersonic-afterburner", mach=2.0, afterburner=False)
        frames.append(render_frame(p, res, 480, 270, phase=(n_sweep + k) * 0.7,
                                   banner="AFTERBURNER IGNITION" if lit else "Mach 2.00 · afterburner OFF"))
        _ = tit_ab
    frames += [frames[-1]] * 8
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    imgs = demo_frames()
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet", "thermal_color"]
