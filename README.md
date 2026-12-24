# turbomach

**Jet-engine Brayton-cycle station-by-station thermodynamic solver and propulsion cutaway thermal-flow visualizer.**

CPU-only, pure Python + NumPy + Pillow, MIT licensed.

![turbomach demo — Mach sweep and afterburner ignition on a supersonic military turbofan](docs/demo.gif)

## What it simulates

- **Station-by-station Brayton cycle** — freestream 0 → intake/diffuser 2 → fan / bypass 13 → 19 → core compressor 3 → combustor 4 → turbine 5 → afterburner 7 → nozzle 9, with the ISA standard atmosphere (troposphere, tropopause and stratosphere) setting ambient `T`, `p` and density at the flight altitude.
- **Intake recovery** — ram compression `Tt0/T0 = 1 + 0.2 M²` with MIL-E-5008B shock total-pressure recovery, including variable-ramp supersonic intakes.
- **Component thermodynamics** — fan and compressor with isentropic efficiency, fuel–air ratio from the combustor energy balance (Jet-A or LH2), turbine power balance against fan + compressor + bypass work, mixed or separate-flow bypass streams, reheat to a 2,100 K afterburner, and convergent or convergent-divergent nozzles with pressure thrust.
- **Performance metrics** — net thrust (kN), specific thrust (N·s/kg), **TSFC (g/kN·s)**, overall pressure ratio (OPR), bypass ratio (BPR), turbine inlet temperature (TIT), thermal, propulsive and overall efficiency.
- **Ramjets and scramjets** — no rotating machinery (0 compressor stages); compression comes only from oblique-shock ram recovery, and the scramjet burns hydrogen in a supersonic combustor.

## Propulsion presets

| Preset | Engine | Mach | Altitude | OPR | BPR |
|---|---|---|---|---|---|
| `high-bypass-airliner` | Ultra-high-bypass commercial turbofan, ultra-low TSFC cruise | 0.85 | 11 km | 45 | 10.5 |
| `supersonic-afterburner` | Low-bypass military turbofan, lit 2,100 K afterburner, shock diamonds | 2.00 | 12 km | 26 | 0.35 |
| `concorde-supercruise` | Dry-cruise supersonic transport turbojet, variable-ramp intake | 2.02 | 18 km | 11.3 | 0 |
| `ramjet-mach3` | No-moving-parts ramjet with oblique-shock ram compression | 3.20 | 21 km | ram | 0 |
| `scramjet-mach6` | Hypersonic scramjet, shock train + isolator, hydrogen combustion | 6.00 | 28 km | ram | 0 |
| `vtol-liftfan` | Shaft-driven lift fan + vectored rear nozzle, hover | 0.00 | 0 km | 28 | 1.3 |

![All six engines](docs/proof-sheet.png)

## Install

```bash
pip install .
```

## CLI

```bash
turbomach list
turbomach render --preset high-bypass-airliner -o airliner.png
turbomach render --preset supersonic-afterburner --mach 1.6 --no-afterburner -o dry.png
turbomach analyze --preset scramjet-mach6 --stations -o scramjet.json
turbomach sheet -o docs/proof-sheet.png
turbomach demo -o docs/demo.gif
turbomach studio --port 8765
```

`render` and `analyze` accept `--mach`, `--alt` (km), `--opr`, `--bpr`, `--tit` (K), `--afterburner` and `--no-afterburner`. When the altitude changes, the captured mass flow scales with ambient density.

## Studio

`turbomach studio` serves a dark local web UI at `http://127.0.0.1:8765` with a preset selector and sliders for flight Mach, altitude (km), OPR, bypass ratio and TIT (K), an afterburner toggle, and one-click PNG and JSON export.

## Python API

```python
from turbomach import simulate, telemetry

p, res = simulate("high-bypass-airliner", alt_km=12.0)
print(telemetry(p, res)["tsfc_g_kn_s"])
for st in res.stations:
    print(st.sid, st.name, round(st.tt), "K", round(st.pt / 1000, 1), "kPa")
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT © 2026 proofgauge
