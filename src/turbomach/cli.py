"""Command-line interface for turbomach."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .presets import PRESET_KEYS, analysis_json, list_presets, simulate, telemetry
from .renderer import render_demo_gif, render_frame, render_proof_sheet
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="high-bypass-airliner", choices=PRESET_KEYS, help="Engine preset")
    p.add_argument("--mach", type=float, default=None, help="Flight Mach override")
    p.add_argument("--alt", type=float, default=None, help="Altitude override (km)")
    p.add_argument("--opr", type=float, default=None, help="Overall pressure ratio override")
    p.add_argument("--bpr", type=float, default=None, help="Bypass ratio override")
    p.add_argument("--tit", type=float, default=None, help="Turbine inlet temperature override (K)")
    ab = p.add_mutually_exclusive_group()
    ab.add_argument("--afterburner", dest="afterburner", action="store_true", default=None, help="Light the afterburner")
    ab.add_argument("--no-afterburner", dest="afterburner", action="store_false", help="Extinguish the afterburner")


def _kw(args: argparse.Namespace) -> dict:
    return {"mach": args.mach, "alt_km": args.alt, "opr": args.opr, "bpr": args.bpr, "tit": args.tit,
            "afterburner": args.afterburner}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbomach",
        description="Jet-engine Brayton-cycle station solver and propulsion cutaway visualizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six propulsion presets")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_an = sub.add_parser("analyze", help="Print or export engine telemetry as JSON")
    _sim_args(p_an)
    p_an.add_argument("--stations", action="store_true", help="Include station Tt/Pt table and T-s path")
    p_an.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all engines")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the Mach-sweep / afterburner demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:24s} | {p.kind:9s} | M {p.mach:4.2f} | {p.alt_km:4.1f} km | OPR {p.opr:5.1f} | "
                  f"BPR {p.bpr:5.2f} | {p.title}")
        return 0
    if args.command == "render":
        p, res = simulate(args.preset, **_kw(args))
        img = render_frame(p, res, args.width, args.height)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(p, res))}")
        return 0
    if args.command == "analyze":
        p, res = simulate(args.preset, **_kw(args))
        data = analysis_json(p, res) if args.stations else telemetry(p, res)
        text = json.dumps(data, indent=1)
        if args.output:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"Exported analysis JSON: {out}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        print(f"Rendered proof sheet: {render_proof_sheet(args.output)}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output)
        print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
        return 0
    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
