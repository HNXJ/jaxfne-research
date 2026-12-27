"""LANSA P20 and P21: engine invariants, stored-result arithmetic and the declared closing rules."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p20_passive_geometry as p20  # noqa: E402

P20 = json.loads(p20.OUT_JSON.read_text(encoding="utf-8"))
P21_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p21_corrected_depth_v1.json"
COUNTS = {f"{lay}_{ct}": (30 if ct == "E" else 4) for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")}


def test_cable_currents_sum_to_zero_and_match_a_dense_solve():
    length, d, x = np.array([0.35, 0.85]), np.array([2.0, 3.2]), np.array([[0.1, 0.8, 0.0, 0.9]] * 2)
    im = p20.cable_currents(length, d, 22.0, x)
    assert np.abs(im.sum(axis=2)).max() < 1e-9 * np.abs(im).max()
    dx, dm = length[1] * 1e-3 / p20.N_SEG, d[1] * 1e-6
    ga = np.pi * dm**2 / (4 * 1.5 * dx)
    for fi in (0, -1):
        y = 1 + 2j * np.pi * p20.FREQS[fi] * 2.0 * 0.01
        lap = ga * (np.diag([1.0] + [2.0] * (p20.N_SEG - 2) + [1.0]) - np.eye(p20.N_SEG, k=1) - np.eye(p20.N_SEG, k=-1))
        a = lap + np.eye(p20.N_SEG) * np.pi * dm * dx / 2.0 * y
        a[0, 0] += np.pi * 22e-6**2 / 2.0 * y
        rhs = np.zeros(p20.N_SEG)
        rhs[round(0.8 * (p20.N_SEG - 1))] = 1.0
        np.testing.assert_allclose(im[1, 1, :, fi], -lap @ np.linalg.solve(a, rhs), rtol=1e-6, atol=1e-9)


def test_capped_cables_end_at_the_pia_and_uncapped_ones_pass_it():
    geo = p20.draw_geometry(COUNTS, 3, 5)
    for g in geo.values():
        capped = np.minimum(g["L"] * 1.0, g["z"] - p20.PIA)
        assert (g["z"] - capped >= p20.PIA - 1e-12).all()
        np.testing.assert_allclose(np.hypot(g["x_mm"], g["y_mm"]), g["rho"])
    assert (geo["S"]["z"] - geo["S"]["L"] < p20.PIA).any()


def test_far_line_source_equals_a_point_source():
    z_all, z_seg, ds = np.array([0.0]), np.array([[0.3]]), np.array([0.01])
    line = p20.transfer(z_all, z_seg, ds, np.array([2.0]), "lsa")
    assert line[0, 0, 0] == pytest.approx(1 / (4 * np.pi * p20.SIGMA * np.hypot(2.0, 0.3)), rel=1e-4)


def test_control_reproduces_p8():
    for o in p20.OPERATORS:
        assert P20["Q0_control"][o]["rel_err_same_rates"] < 1e-4 and P20["Q0_control"][o]["rel_err_stored_map"] < 1e-4


def test_stored_medians_follow_from_stored_draws():
    for key, arm in P20.items():
        if key.startswith(("Q1_", "Q3_")):
            for s in arm.values():
                for k in ("r_ab", "r_gm40", "ssim_100"):
                    assert s[k]["median"] == pytest.approx(np.median(s[k]["values"]), abs=1e-4) and len(s[k]["values"]) == s["n"]


def test_sign_flip_is_exact():
    assert p20.sign_flip_p(np.ones(11)) == 2 / 2**11
    assert p20.sign_flip_p([1.0, -1.0]) == 1.0


def test_p21_verdicts_follow_from_the_stored_intervals():
    d = json.loads(P21_JSON.read_text(encoding="utf-8"))
    b = [d["table"]["B"]["pia"][f"network/{o}/pia"] for o in p20.OPERATORS]
    gain = [d["network_minus"]["B"]["pia"][f"self/{o}"]["ssim_100"] for o in p20.OPERATORS]
    r1 = "improves" if all(g["lo"] > 0 for g in gain) else "worsens" if all(g["hi"] < 0 for g in gain) else "not determined"
    assert d["verdict"]["R1"] == r1
    assert (d["verdict"]["R2"] == "survives") == all(x[k]["lo"] > 0 for x in b for k in ("r_ab", "r_gm40"))
    assert (d["verdict"]["R4"] == "present") == all(x["d_theta"]["lo"] > 0 for x in b)
    for x in b:
        for v in x.values():
            assert v["mean"] == pytest.approx(np.mean(v["values"]), abs=1e-4) and len(v["values"]) == 5


def test_p21_table_and_failed_checks_follow_from_the_seed_files():
    d = json.loads(P21_JSON.read_text(encoding="utf-8"))
    runs = [json.loads((P21_JSON.parent / "p21" / f"seed{s}.json").read_text(encoding="utf-8"))["arms"] for s in range(1001, 1006)]
    for arm, views in d["table"].items():
        for view, sources in views.items():
            for src, scores in sources.items():
                for k, v in scores.items():
                    np.testing.assert_allclose(v["values"], [r[arm]["scores"][view][src][k] for r in runs], atol=1e-4)
    p18 = json.loads(p20.P18_JSON.read_text(encoding="utf-8"))["summary"]["S1_PerSeedWiring_n8"]
    off = [r["A"]["centre_probe"]["published"]["network/lsa/pia"][k] - p18[k]["values"][i]
           for i, r in enumerate(runs[:3]) for k in ("r_ab", "r_gm40", "ssim_100")]
    assert sum(abs(x) > 0.05 for x in off) == 3 and d["verdict"]["R0"] == "differs from P18"
    fall = {a: max(1 - np.mean([r[a]["rates_hz"][p] / r["A"]["rates_hz"][p] for r in runs]) for p in runs[0]["A"]["rates_hz"]) for a in ("A1", "A05")}
    assert fall["A1"] < 0.10 < fall["A05"] and d["verdict"]["R3"] == {"A1": "small enough", "A05": "changes the result"}
