"""Declarative propulsion preset table and simulation entry points for turbomach."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .physics import EngineResult, isa_atmosphere, solve_engine


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    kind: str  # turbofan | turbojet | ramjet | scramjet | liftfan
    mach: float
    alt_km: float
    opr: float
    bpr: float
    fan_pr: float
    tit: float
    afterburner: bool
    ab_temp: float
    mdot: float
    fuel: str = "jet-a"
    mixed: bool = False
    cd_nozzle: bool = False
    inlet_quality: float = 0.99
    comb_mach: float = 0.05
    stages: int = 14


PRESET_LIST: tuple[Preset, ...] = (
    Preset(
        "high-bypass-airliner", "High-Bypass Airliner Turbofan",
        "BPR 10.5 geared turbofan · Mach 0.85 at 11 km · ultra-low TSFC cruise",
        "turbofan", 0.85, 11.0, 45.0, 10.5, 1.45, 1650.0, False, 2000.0, 520.0, stages=16,
    ),
    Preset(
        "supersonic-afterburner", "Supersonic Afterburning Turbofan",
        "Low-bypass military turbofan · Mach 2.0 · lit 2,100 K afterburner & shock diamonds",
        "turbofan", 2.0, 12.0, 26.0, 0.35, 3.6, 1850.0, True, 2100.0, 110.0,
        mixed=True, cd_nozzle=True, inlet_quality=0.97, stages=9,
    ),
    Preset(
        "concorde-supercruise", "Concorde Supercruise Turbojet",
        "Dry-cruise Mach 2.02 at 18 km · variable-ramp intake · Olympus 593 class",
        "turbojet", 2.02, 18.0, 11.3, 0.0, 1.0, 1450.0, False, 2000.0, 186.0,
        cd_nozzle=True, inlet_quality=1.04, stages=14,
    ),
    Preset(
        "ramjet-mach3", "Mach 3.2 Ramjet",
        "No moving parts · oblique-shock ram compression · Mach 3.2 at 21 km",
        "ramjet", 3.2, 21.0, 1.0, 0.0, 1.0, 2300.0, False, 2300.0, 60.0,
        cd_nozzle=True, inlet_quality=0.92, stages=0,
    ),
    Preset(
        "scramjet-mach6", "Mach 6.0 Scramjet",
        "Supersonic combustion · oblique shock train & isolator · hydrogen burn at 28 km",
        "scramjet", 6.0, 28.0, 1.0, 0.0, 1.0, 2900.0, False, 2900.0, 40.0,
        fuel="lh2", cd_nozzle=True, inlet_quality=0.80, comb_mach=2.4, stages=0,
    ),
    Preset(
        "vtol-liftfan", "VTOL Lift-Fan Hover",
        "Shaft-driven vertical lift fan + vectored rear nozzle · hover at 0 km / Mach 0",
        "liftfan", 0.0, 0.0, 28.0, 1.3, 2.2, 1800.0, False, 2000.0, 420.0, stages=10,
    ),
)
PRESET_KEYS: tuple[str, ...] = tuple(p.key for p in PRESET_LIST)
_BY_KEY = {p.key: p for p in PRESET_LIST}


def get_preset(key: str) -> Preset:
    try:
        return _BY_KEY[key]
    except KeyError:
        raise KeyError(f"unknown preset {key!r}; choose from {', '.join(PRESET_KEYS)}") from None


def list_presets() -> list[Preset]:
    return list(PRESET_LIST)


def simulate(
    key: str,
    *,
    mach: float | None = None,
    alt_km: float | None = None,
    opr: float | None = None,
    bpr: float | None = None,
    tit: float | None = None,
    afterburner: bool | None = None,
) -> tuple[Preset, EngineResult]:
    p = get_preset(key)
    over = {}
    if mach is not None:
        over["mach"] = float(mach)
    if alt_km is not None:
        over["alt_km"] = float(alt_km)
    if opr is not None and p.kind not in ("ramjet", "scramjet"):
        over["opr"] = float(opr)
    if bpr is not None and p.kind in ("turbofan", "liftfan"):
        over["bpr"] = float(bpr)
    if tit is not None:
        over["tit"] = float(tit)
    if afterburner is not None and p.kind in ("turbofan", "turbojet", "liftfan"):
        over["afterburner"] = bool(afterburner)
        if afterburner and not p.afterburner:
            over["mixed"] = p.mixed or p.bpr > 0 and p.kind == "turbofan" and p.bpr < 2
    p2 = replace(p, **over)
    # fixed-geometry engine: captured mass flow scales with ambient density
    rho_ratio = isa_atmosphere(p2.alt_km)[2] / isa_atmosphere(p.alt_km)[2]
    p2 = replace(p2, mdot=p.mdot * rho_ratio)
    res = solve_engine(
        kind=p2.kind, mach=p2.mach, alt_km=p2.alt_km, opr=p2.opr, bpr=p2.bpr, fan_pr=p2.fan_pr,
        tit=p2.tit, afterburner=p2.afterburner, ab_temp=p2.ab_temp, mdot=p2.mdot, fuel=p2.fuel,
        mixed=p2.mixed, cd_nozzle=p2.cd_nozzle, inlet_quality=p2.inlet_quality, comb_mach=p2.comb_mach,
    )
    res.metrics["compressor_stages"] = p2.stages
    res.metrics["kind"] = p2.kind
    return p2, res


def telemetry(p: Preset, res: EngineResult) -> dict:
    m = res.metrics
    out = {"preset": p.key, "title": p.title, "architecture": p.kind}
    for k, v in m.items():
        out[k] = round(v, 5) if isinstance(v, float) else v
    return out


def analysis_json(p: Preset, res: EngineResult) -> dict:
    out = telemetry(p, res)
    out["stations"] = [
        {"station": s.sid, "name": s.name, "x": s.x, "total_temperature_k": round(s.tt, 2),
         "total_pressure_kpa": round(s.pt / 1000.0, 3)}
        for s in res.stations
    ]
    out["bypass_stations"] = [
        {"station": s.sid, "name": s.name, "x": s.x, "total_temperature_k": round(s.tt, 2),
         "total_pressure_kpa": round(s.pt / 1000.0, 3)}
        for s in res.bypass_stations
    ]
    out["brayton_ts"] = [{"entropy_j_kg_k": round(s, 2), "temperature_k": round(t, 2)} for s, t in res.ts_core]
    return out
