"""Dark-mode local propulsion web studio for turbomach (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_LIST, analysis_json, get_preset, simulate, telemetry
from .renderer import render_frame

_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>turbomach Studio — Brayton-Cycle Propulsion Lab</title>
<style>
:root{--bg:#07080c;--panel:#0d0f16;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#ff9640;--cyan:#50dcf0}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#090c13;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.chk{flex-direction:row;align-items:center;gap:8px;color:var(--text);font-size:13px}.chk input{accent-color:var(--accent);width:16px;height:16px}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#161c2a;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#d9762a;border-color:var(--accent);color:#120a02}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#090c13;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
</style></head><body>
<aside>
<div><h1>TURBOMACH STUDIO</h1><div class="sub">Brayton Cycle · Turbofan · Afterburner · Ramjet · Scramjet · MIT</div></div>
<label>Propulsion Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Flight Mach</span><span id="v_mach">preset</span></span><input id="mach" type="range" min="0" max="7" step="0.05" value="0.85"/></label>
<label><span class="row"><span>Altitude</span><span id="v_alt">preset</span></span><input id="alt" type="range" min="0" max="32" step="0.5" value="11"/></label>
<label><span class="row"><span>Overall Pressure Ratio</span><span id="v_opr">preset</span></span><input id="opr" type="range" min="2" max="70" step="0.5" value="45"/></label>
<label><span class="row"><span>Bypass Ratio</span><span id="v_bpr">preset</span></span><input id="bpr" type="range" min="0" max="15" step="0.1" value="10.5"/></label>
<label><span class="row"><span>Turbine Inlet Temperature</span><span id="v_tit">preset</span></span><input id="tit" type="range" min="1100" max="3200" step="10" value="1650"/></label>
<label class="chk"><input id="ab" type="checkbox"/> Afterburner (reheat to 2,100 K)</label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats">Loading telemetry...</div>
</aside>
<main><img id="preview" alt="Jet engine Brayton-cycle simulation"/></main>
<script>
const ids=["preset","mach","alt","opr","bpr","tit"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
const ab=document.getElementById("ab");
let touched={mach:false,alt:false,opr:false,bpr:false,tit:false,ab:false};
const units={mach:["",2],alt:[" km",1],opr:["",1],bpr:["",1],tit:[" K",0]};
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["mach","alt","opr","bpr","tit"]) if(touched[k]) p.set(k,el[k].value);
 if(touched.ab) p.set("ab",ab.checked?"1":"0");
 return p.toString();}
function refresh(){
 for(const k of ["mach","alt","opr","bpr","tit"]) document.getElementById("v_"+k).textContent=touched[k]?Number(el[k].value).toFixed(units[k][1])+units[k][0]:"preset";
 const s=q(); document.getElementById("preview").src="/api/render.png?"+s;
 document.getElementById("dlPng").href="/api/render.png?"+s+"&download=1";
 document.getElementById("dlJson").href="/api/analysis.json?"+s;
 fetch("/api/analyze?"+s).then(r=>r.json()).then(d=>{
  if(!touched.ab) ab.checked=!!d.afterburner;
  document.getElementById("stats").textContent=
  "ENGINE: "+d.preset+"\nARCHITECTURE: "+d.architecture+"   FUEL: "+d.fuel+
  "\nMACH: "+d.mach.toFixed(2)+"   ALT: "+d.altitude_km.toFixed(1)+" km"+
  "\nAMBIENT: "+d.ambient_temperature_k.toFixed(1)+" K  "+d.ambient_pressure_kpa.toFixed(2)+" kPa"+
  "\nNET THRUST: "+d.net_thrust_kn.toFixed(1)+" kN\nSPECIFIC THRUST: "+d.specific_thrust_n_s_kg.toFixed(0)+" N·s/kg"+
  "\nTSFC: "+d.tsfc_g_kn_s.toFixed(2)+" g/kN·s\nOPR: "+d.overall_pressure_ratio.toFixed(1)+"   BPR: "+d.bypass_ratio.toFixed(2)+
  "\nTIT: "+d.turbine_inlet_temperature_k.toFixed(0)+" K   AFTERBURNER: "+(d.afterburner?"LIT":"off")+
  "\nETA thermal: "+(100*d.thermal_efficiency).toFixed(1)+"%   propulsive: "+(100*d.propulsive_efficiency).toFixed(1)+"%"+
  "\nOVERALL EFF: "+(100*d.overall_efficiency).toFixed(1)+"%\nEXIT VELOCITY: "+d.core_exit_velocity_m_s.toFixed(0)+" m/s";}).catch(()=>{});
}
for(const k of ids){el[k].addEventListener("input",()=>{if(k!=="preset")touched[k]=true; if(k==="preset"){for(const t in touched)touched[t]=false;} refresh();});}
ab.addEventListener("change",()=>{touched.ab=true;refresh();});
document.getElementById("resetBtn").onclick=()=>{for(const t in touched)touched[t]=false;refresh();};
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["high-bypass-airliner"])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        return float(query[name][0])

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    ab = None
    if "ab" in query and query["ab"][0] != "":
        ab = query["ab"][0] in ("1", "true", "on")
    return {
        "preset": preset,
        "mach": clamp(f("mach"), 0.0, 8.0),
        "alt_km": clamp(f("alt"), 0.0, 40.0),
        "opr": clamp(f("opr"), 1.5, 80.0),
        "bpr": clamp(f("bpr"), 0.0, 20.0),
        "tit": clamp(f("tit"), 900.0, 3400.0),
        "afterburner": ab,
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm = parse_params(query)
            p, res = simulate(prm["preset"], mach=prm["mach"], alt_km=prm["alt_km"], opr=prm["opr"],
                              bpr=prm["bpr"], tit=prm["tit"], afterburner=prm["afterburner"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_frame(p, res, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(p, res), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(p, res)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"turbomach studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
