"""Station-by-station Brayton-cycle solver for turbofans, turbojets, ramjets and scramjets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

G0 = 9.80665
R_AIR = 287.05
GAMMA_C = 1.40
GAMMA_H = 1.33
CP_C = GAMMA_C * R_AIR / (GAMMA_C - 1.0)
CP_H = 1156.0
R_H = CP_H * (GAMMA_H - 1.0) / GAMMA_H
FUEL_LHV = {"jet-a": 43.0e6, "lh2": 120.0e6}


def isa_atmosphere(alt_km: float) -> tuple[float, float, float]:
    """International Standard Atmosphere: returns (T [K], P [Pa], rho [kg/m3])."""
    h = max(0.0, alt_km) * 1000.0
    if h <= 11000.0:
        t = 288.15 - 0.0065 * h
        p = 101325.0 * (t / 288.15) ** 5.25588
    elif h <= 20000.0:
        t = 216.65
        p11 = 101325.0 * (216.65 / 288.15) ** 5.25588
        p = p11 * math.exp(-G0 * (h - 11000.0) / (R_AIR * t))
    elif h <= 32000.0:
        t = 216.65 + 0.001 * (h - 20000.0)
        p11 = 101325.0 * (216.65 / 288.15) ** 5.25588
        p20 = p11 * math.exp(-G0 * 9000.0 / (R_AIR * 216.65))
        p = p20 * (t / 216.65) ** (-G0 / (0.001 * R_AIR))
    else:
        t32 = 228.65
        t = t32 + 0.0028 * (h - 32000.0)
        p11 = 101325.0 * (216.65 / 288.15) ** 5.25588
        p20 = p11 * math.exp(-G0 * 9000.0 / (R_AIR * 216.65))
        p32 = p20 * (t32 / 216.65) ** (-G0 / (0.001 * R_AIR))
        p = p32 * (t / t32) ** (-G0 / (0.0028 * R_AIR))
    return t, p, p / (R_AIR * t)


def inlet_recovery(mach: float, design_recovery: float = 1.0) -> float:
    """MIL-E-5008B total-pressure recovery with a design-quality multiplier."""
    if mach <= 1.0:
        base = 1.0
    elif mach <= 5.0:
        base = 1.0 - 0.075 * (mach - 1.0) ** 1.35
    else:
        base = 800.0 / (mach**4 + 935.0)
    return max(0.05, base * design_recovery)


@dataclass
class Station:
    sid: str
    name: str
    x: float  # normalized axial position 0..1
    tt: float  # total temperature [K]
    pt: float  # total pressure [Pa]


@dataclass
class EngineResult:
    stations: list[Station]
    bypass_stations: list[Station]
    metrics: dict
    ts_core: list[tuple[float, float]] = field(default_factory=list)


def _nozzle(tt: float, pt: float, pa: float, mdot: float, cd_nozzle: bool, eta_n: float = 0.97):
    """Expand a nozzle to ambient (CD) or to the choked/unchoked convergent exit.

    Returns (velocity, exit_pressure, exit_area, exit_mach, exit_static_T).
    """
    if cd_nozzle:
        pe = pa
    else:
        crit = ((GAMMA_H + 1.0) / 2.0) ** (GAMMA_H / (GAMMA_H - 1.0))
        pe = max(pa, pt / crit)
    pr = min(pe / pt, 0.9999)
    te_ideal = tt * pr ** ((GAMMA_H - 1.0) / GAMMA_H)
    ve = math.sqrt(max(0.0, 2.0 * eta_n * CP_H * (tt - te_ideal)))
    te = tt - ve * ve / (2.0 * CP_H)
    rho = pe / (R_H * te)
    ae = mdot / max(rho * ve, 1e-9)
    me = ve / math.sqrt(GAMMA_H * R_H * te)
    return ve, pe, ae, me, te


def solve_engine(
    *,
    kind: str,
    mach: float,
    alt_km: float,
    opr: float,
    bpr: float,
    fan_pr: float,
    tit: float,
    afterburner: bool,
    ab_temp: float,
    mdot: float,
    fuel: str = "jet-a",
    mixed: bool = False,
    cd_nozzle: bool = False,
    inlet_quality: float = 0.99,
    eta_fan: float = 0.90,
    eta_comp: float = 0.88,
    eta_turb: float = 0.90,
    eta_comb: float = 0.995,
    eta_mech: float = 0.99,
    comb_pr: float = 0.95,
    duct_pr: float = 0.98,
    comb_mach: float = 0.0,
) -> EngineResult:
    """Solve the cycle station by station. `kind` is turbofan | turbojet | ramjet | scramjet | liftfan."""
    t0, p0, _ = isa_atmosphere(alt_km)
    a0 = math.sqrt(GAMMA_C * R_AIR * t0)
    v0 = mach * a0
    ram = 1.0 + 0.5 * (GAMMA_C - 1.0) * mach * mach
    tt0 = t0 * ram
    pt0 = p0 * ram ** (GAMMA_C / (GAMMA_C - 1.0))
    lhv = FUEL_LHV[fuel]
    no_rotor = kind in ("ramjet", "scramjet")

    # 0 -> 2 intake / diffuser (ram compression + shock recovery)
    pid = inlet_recovery(mach, inlet_quality)
    tt2, pt2 = tt0, pt0 * pid

    mdot_core = mdot / (1.0 + bpr)
    mdot_byp = mdot - mdot_core

    # 2 -> 13 fan (core stream passes through the fan too)
    fpr_core = fan_pr if bpr > 0.0 or kind == "liftfan" else 1.0
    tt13 = tt2 * (1.0 + (fpr_core ** ((GAMMA_C - 1.0) / GAMMA_C) - 1.0) / eta_fan)
    pt13 = pt2 * fpr_core

    # 13 -> 3 core compressor: OPR is Pt3/Pt2
    if no_rotor:
        opr = 1.0
        fpr_core = 1.0
        tt13, pt13 = tt2, pt2
        tt3, pt3 = tt2, pt2
    else:
        pt3 = pt2 * opr
        pr_hpc = max(1.0, opr / fpr_core)
        tt3 = tt13 * (1.0 + (pr_hpc ** ((GAMMA_C - 1.0) / GAMMA_C) - 1.0) / eta_comp)

    # 3 -> 4 combustor
    tt4 = max(tit, tt3 + 20.0)
    pt4 = pt3 * comb_pr
    f = (CP_H * tt4 - CP_C * tt3) / (eta_comb * lhv - CP_H * tt4)
    f = max(f, 0.0)

    # 4 -> 5 turbine: power balance with fan + compressor (+ lift fan via bpr)
    if no_rotor:
        tt5, pt5 = tt4, pt4
    else:
        work = CP_C * (tt3 - tt13) + (bpr + 1.0) * CP_C * (tt13 - tt2) * (fpr_core > 1.0)
        tt5 = tt4 - work / (eta_mech * (1.0 + f) * CP_H)
        tt5s = tt4 - (tt4 - tt5) / eta_turb
        pt5 = pt4 * max(tt5s / tt4, 1e-3) ** (GAMMA_H / (GAMMA_H - 1.0))

    # mixing of bypass and core before the afterburner (low-bypass military engines)
    if mixed and bpr > 0:
        mc = mdot_core * (1.0 + f)
        tt6 = (mc * CP_H * tt5 + mdot_byp * CP_C * tt13) / (mc * CP_H + mdot_byp * CP_C)
        pt6 = duct_pr * (mc * pt5 + mdot_byp * pt13 * 0.98) / (mc + mdot_byp)
        mdot_noz = mc + mdot_byp
        f * mdot_core / mdot_noz
    else:
        tt6, pt6 = tt5, pt5 * (duct_pr if kind != "ramjet" else 0.97)
        mdot_noz = mdot_core * (1.0 + f)

    # 6 -> 7 afterburner / reheat
    ab_on = bool(afterburner) and not no_rotor
    if ab_on:
        tt7 = max(ab_temp, tt6 + 10.0)
        pt7 = pt6 * 0.94
        fab = (CP_H * tt7 - CP_H * tt6) / (0.95 * lhv - CP_H * tt7)
        fab = max(fab, 0.0)
    else:
        tt7, pt7, fab = tt6, pt6, 0.0
    mdot_exit = mdot_noz * (1.0 + fab)

    # 7 -> 9 nozzle
    v9, p9, a9, m9, t9 = _nozzle(tt7, pt7, p0, mdot_exit, cd_nozzle or ab_on or mach > 1.2)
    inlet_air = mdot if mixed else mdot_core
    thrust = mdot_exit * v9 - inlet_air * v0 + (p9 - p0) * a9

    # bypass nozzle (separate exhaust)
    byp_st: list[Station] = []
    v19 = 0.0
    if bpr > 0 and not mixed:
        pt19 = pt13 * duct_pr
        tt19 = tt13
        v19, p19, a19, m19, t19 = _nozzle(tt19, pt19, p0, mdot_byp, False, eta_n=0.98)
        if kind == "liftfan":
            # lift fan exhaust is vectored down; gross thrust equals jet momentum (V0 ~ 0)
            thrust += mdot_byp * v19 + (p19 - p0) * a19
        else:
            thrust += mdot_byp * (v19 - v0) + (p19 - p0) * a19
        byp_st = [
            Station("13", "Fan exit", 0.22, tt13, pt13),
            Station("16", "Bypass duct", 0.55, tt13, pt19),
            Station("19", "Bypass nozzle", 0.86, tt19 * (1 - v19 * v19 / (2 * CP_C * tt19)), p19),
        ]

    fuel_flow = f * mdot_core + fab * mdot_noz
    thrust = max(thrust, 1.0)
    tsfc = fuel_flow / thrust * 1e6  # g / (kN s)

    q_in = fuel_flow * lhv
    if v0 > 1.0:
        # overall efficiency = thrust power / fuel power; thermal = overall / propulsive
        eta_o_direct = thrust * v0 / q_in if q_in > 0 else 0.0
    else:
        jet_ke = 0.5 * mdot_exit * v9 * v9 + (0.5 * mdot_byp * v19 * v19 if (bpr > 0 and not mixed) else 0.0)
        eta_o_direct = jet_ke / q_in if q_in > 0 else 0.0
    if v0 > 1.0:
        # ideal propulsive efficiency 2 V0 / (Ve + V0), mass-flow weighted over the exhaust streams
        num = mdot_exit * v9 + (mdot_byp * v19 if (bpr > 0 and not mixed) else 0.0)
        den = mdot_exit * (v9 + v0) + (mdot_byp * (v19 + v0) if (bpr > 0 and not mixed) else 0.0)
        eta_p = 2.0 * v0 * (den - num) / (v0 * den) if den > 0 else 0.0
        eta_p = min(1.0, max(0.0, eta_p))
    else:
        eta_p = 0.0
    eta_o = max(0.0, eta_o_direct)
    eta_th = min(1.0, eta_o / eta_p) if (v0 > 1.0 and eta_p > 0) else min(1.0, eta_o)

    stations = [
        Station("0", "Freestream", 0.0, tt0, pt0),
        Station("2", "Intake exit", 0.14, tt2, pt2),
        Station("13", "Fan / LPC exit", 0.26, tt13, pt13),
        Station("3", "Compressor exit", 0.42, tt3, pt3),
        Station("4", "Combustor exit", 0.52, tt4, pt4),
        Station("5", "Turbine exit", 0.62, tt5, pt5),
        Station("7", "Afterburner exit" if ab_on else "Jet pipe", 0.78, tt7, pt7),
        Station("9", "Nozzle exit", 1.0, t9, p9),
    ]
    if no_rotor:
        stations = [
            Station("0", "Freestream", 0.0, tt0, pt0),
            Station("2", "Shock intake", 0.30, tt2, pt2),
            Station("3", "Isolator exit" if kind == "scramjet" else "Diffuser exit", 0.42, tt2, pt2 * 0.97),
            Station("4", "Combustor exit", 0.66, tt4, pt4),
            Station("7", "Nozzle entry", 0.80, tt4, pt4 * 0.98),
            Station("9", "Nozzle exit", 1.0, t9, p9),
        ]

    # T-s diagram (specific entropy relative to ambient)
    def ds(ta, pa_, tb, pb, cp, rr):
        return cp * math.log(tb / ta) - rr * math.log(pb / pa_)

    ts: list[tuple[float, float]] = []
    s = 0.0
    t_prev, p_prev = t0, p0
    ts.append((s, t0))
    path = [(st.tt, st.pt) for st in stations if st.sid != "9"]
    for tt, pt in path:
        s += ds(t_prev, p_prev, tt, pt, CP_C if tt < tt4 or tt == tt2 else CP_H, R_AIR)
        ts.append((s, tt))
        t_prev, p_prev = tt, pt
    s += ds(t_prev, p_prev, t9, p9, CP_H, R_H)
    ts.append((s, t9))

    metrics = {
        "mach": mach,
        "altitude_km": alt_km,
        "ambient_temperature_k": t0,
        "ambient_pressure_kpa": p0 / 1000.0,
        "flight_speed_m_s": v0,
        "net_thrust_kn": thrust / 1000.0,
        "specific_thrust_n_s_kg": thrust / mdot,
        "tsfc_g_kn_s": tsfc,
        "fuel_flow_kg_s": fuel_flow,
        "fuel_air_ratio": f,
        "afterburner_fuel_air_ratio": fab,
        "overall_pressure_ratio": (pt2 / p0) if no_rotor else opr,
        "bypass_ratio": bpr,
        "fan_pressure_ratio": fpr_core,
        "turbine_inlet_temperature_k": tt4,
        "afterburner": ab_on,
        "thermal_efficiency": eta_th,
        "propulsive_efficiency": eta_p,
        "overall_efficiency": eta_o,
        "intake_recovery": pid,
        "core_exit_velocity_m_s": v9,
        "bypass_exit_velocity_m_s": v19,
        "core_exit_mach": m9,
        "mass_flow_kg_s": mdot,
        "compressor_stages": 0 if no_rotor else None,
        "combustor_mach": comb_mach,
        "fuel": fuel,
    }
    return EngineResult(stations, byp_st, metrics, ts)
