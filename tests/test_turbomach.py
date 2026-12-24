import io
import json
import urllib.request

import numpy as np
import pytest
from PIL import Image

from turbomach import PRESET_KEYS, get_preset, isa_atmosphere, simulate, telemetry
from turbomach.cli import main
from turbomach.physics import inlet_recovery
from turbomach.renderer import demo_frames, render_frame, render_proof_sheet
from turbomach.studio import create_server, parse_params, studio_html

EXPECTED = {
    "high-bypass-airliner",
    "supersonic-afterburner",
    "concorde-supercruise",
    "ramjet-mach3",
    "scramjet-mach6",
    "vtol-liftfan",
}


def test_preset_keys():
    assert set(PRESET_KEYS) == EXPECTED
    assert len(PRESET_KEYS) == 6
    with pytest.raises(KeyError):
        get_preset("nope")


def test_isa_reference_points():
    t, p, rho = isa_atmosphere(0.0)
    assert t == pytest.approx(288.15)
    assert p == pytest.approx(101325.0)
    assert rho == pytest.approx(1.225, rel=1e-3)
    t11, p11, _ = isa_atmosphere(11.0)
    assert t11 == pytest.approx(216.65)
    assert p11 == pytest.approx(22632.0, rel=2e-3)
    t20, _, _ = isa_atmosphere(20.0)
    assert t20 == pytest.approx(216.65)


def test_inlet_recovery_decreases_with_mach():
    vals = [inlet_recovery(m) for m in (0.8, 1.5, 2.0, 3.0, 4.0, 6.0)]
    assert vals[0] == 1.0
    assert all(b < a for a, b in zip(vals[:-1], vals[1:], strict=True))


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_station_order_and_positive_thrust(key):
    _, res = simulate(key)
    m = res.metrics
    assert m["net_thrust_kn"] > 0
    assert m["tsfc_g_kn_s"] > 0
    assert m["fuel_flow_kg_s"] > 0
    ids = [s.sid for s in res.stations]
    assert ids[0] == "0" and ids[-1] == "9"
    xs = [s.x for s in res.stations]
    assert xs == sorted(xs)
    # compressor raises core total pressure above intake exit (except ram/scramjets)
    st = {s.sid: s for s in res.stations}
    if m["compressor_stages"] > 0:
        assert st["3"].pt > st["2"].pt
        assert st["3"].pt / st["2"].pt == pytest.approx(m["overall_pressure_ratio"], rel=1e-6)
    # combustor is the hottest station
    hottest = st["7"].tt if m["afterburner"] else st["4"].tt
    assert hottest == max(s.tt for s in res.stations)


def test_high_bypass_airliner_has_lower_tsfc_than_afterburner():
    a = simulate("high-bypass-airliner")[1].metrics
    b = simulate("supersonic-afterburner")[1].metrics
    assert a["tsfc_g_kn_s"] < b["tsfc_g_kn_s"]
    assert a["bypass_ratio"] == pytest.approx(10.5)
    assert a["propulsive_efficiency"] > b["propulsive_efficiency"]
    assert 12.0 < a["tsfc_g_kn_s"] < 25.0


def test_afterburner_increases_thrust_and_tsfc():
    dry = simulate("supersonic-afterburner", afterburner=False)[1].metrics
    wet = simulate("supersonic-afterburner", afterburner=True)[1].metrics
    assert wet["afterburner"] and not dry["afterburner"]
    assert wet["net_thrust_kn"] > dry["net_thrust_kn"]
    assert wet["tsfc_g_kn_s"] > dry["tsfc_g_kn_s"]


def test_higher_altitude_lowers_thrust():
    thrusts = [simulate("high-bypass-airliner", alt_km=a)[1].metrics["net_thrust_kn"] for a in (0, 5, 11, 14)]
    assert all(b < a for a, b in zip(thrusts[:-1], thrusts[1:], strict=True))


def test_scramjet_operates_at_mach_6_with_zero_compressor_stages():
    p, res = simulate("scramjet-mach6")
    m = res.metrics
    assert p.mach == 6.0 and m["mach"] == 6.0
    assert m["compressor_stages"] == 0
    assert m["combustor_mach"] > 1.0
    assert m["fuel"] == "lh2"
    assert simulate("ramjet-mach3")[1].metrics["compressor_stages"] == 0


def test_higher_opr_improves_thermal_efficiency_trend():
    lo = simulate("high-bypass-airliner", opr=20.0)[1].metrics["tsfc_g_kn_s"]
    hi = simulate("high-bypass-airliner", opr=50.0)[1].metrics["tsfc_g_kn_s"]
    assert hi < lo


def test_vtol_hover_static_thrust():
    m = simulate("vtol-liftfan")[1].metrics
    assert m["mach"] == 0.0 and m["altitude_km"] == 0.0
    assert m["bypass_exit_velocity_m_s"] > 0
    assert m["propulsive_efficiency"] == 0.0


def test_brayton_ts_path_closes_cycle_shape():
    _, res = simulate("concorde-supercruise")
    ts = res.ts_core
    temps = [t for _, t in ts]
    assert max(temps) == pytest.approx(1450.0)
    assert len(ts) >= 6


def test_telemetry_json_serializable():
    p, res = simulate("ramjet-mach3")
    d = telemetry(p, res)
    json.dumps(d)
    assert d["preset"] == "ramjet-mach3"


def test_render_frame_size():
    p, res = simulate("supersonic-afterburner")
    img = render_frame(p, res, 960, 600)
    assert img.size == (960, 600)
    arr = np.asarray(img)
    assert arr.std() > 10


def test_proof_sheet(tmp_path):
    out = render_proof_sheet(tmp_path / "sheet.png")
    img = Image.open(out)
    assert img.size[0] > 2000 and img.size[1] > 1000


def test_demo_frames_small():
    frames = demo_frames(6)
    assert len(frames) >= 6
    assert frames[0].size == (480, 270)


def test_cli_list_analyze_render(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "scramjet-mach6" in out
    assert main(["analyze", "--preset", "high-bypass-airliner", "--stations"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["bypass_ratio"] == pytest.approx(10.5)
    assert len(data["stations"]) >= 6
    png = tmp_path / "a.png"
    assert main(["render", "--preset", "ramjet-mach3", "--mach", "3.0", "-o", str(png), "--width", "480",
                 "--height", "300"]) == 0
    assert Image.open(png).size == (480, 300)
    js = tmp_path / "a.json"
    assert main(["analyze", "--preset", "supersonic-afterburner", "--no-afterburner", "-o", str(js)]) == 0
    assert json.loads(js.read_text())["afterburner"] is False


def test_studio_params_and_html():
    html = studio_html()
    for key in EXPECTED:
        assert key in html
    prm = parse_params({"preset": ["vtol-liftfan"], "mach": ["99"], "ab": ["1"]})
    assert prm["mach"] == 8.0
    assert prm["afterburner"] is True
    with pytest.raises(KeyError):
        parse_params({"preset": ["bad"]})


def test_studio_http_endpoints():
    server = create_server("127.0.0.1", 0)
    import threading

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    port = server.server_address[1]
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"TURBOMACH STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=scramjet-mach6").read()
        assert Image.open(io.BytesIO(png)).size == (960, 600)
        d = json.loads(urllib.request.urlopen(base + "/api/analyze?preset=high-bypass-airliner&bpr=8").read())
        assert d["bypass_ratio"] == 8.0
        j = json.loads(urllib.request.urlopen(base + "/api/analysis.json?preset=ramjet-mach3").read())
        assert "brayton_ts" in j
    finally:
        server.shutdown()
        server.server_close()
