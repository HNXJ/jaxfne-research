"""LANSA P27: the montages, the equal counts and the scores do what the plan says, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p27 = pytest.importorskip("run_lansa_p27_reference_and_counts")
p20 = p27.p20


def test_montages():
    v = np.random.default_rng(0).normal(size=p27.N + 3)
    out = {k: w @ v for k, w in p27.MONTAGES.items()}
    assert np.allclose(out["none"], v[:21]) and np.allclose(out["pia"], v[:21] - v[21]) and np.allclose(out["guide"], v[:21] - v[22]) and np.allclose(out["deep"], v[:21] - v[23])
    assert np.allclose(out["mean"], v[:21] - v[:21].mean()) and np.allclose(out["csd"], -np.diff(v[:21], 2))


def test_equal_counts_per_layer_and_back():
    f = p27.p22.p6._compute_macaque_counts
    kw = {"density_mode": "chen2023", "include_vip": True}
    base = f(5000, **kw)
    with p27.equal_counts(True):
        c = p27.p22.p6._compute_macaque_counts(5000, **kw)
    assert p27.p22.p6._compute_macaque_counts is f
    for ct in ("E", "PV", "SST", "VIP"):
        assert len({c[(lay, ct)] for lay in "SMD"}) == 1 and abs(sum(c[(x, ct)] - base[(x, ct)] for x in "SMD")) <= 1
    assert base[("S", "E")] > 1.2 * base[("D", "E")]


def test_scores_agree_with_the_earlier_series_and_ignore_the_scale_of_each_frequency():
    power = np.random.default_rng(1).random((7, 21, p20.FREQS.size)) + p20.PROTO
    s, old = p27.scores(power), p27.p21.score((power / power.max(axis=1, keepdims=True)).mean(axis=0))
    assert s["r_ab"] == pytest.approx(old["r_ab"]) and s["r_gm40"] == pytest.approx(old["r_gm40"])
    scaled = p27.scores(power / p20.FREQS**2)
    assert scaled["r_ab"] == pytest.approx(s["r_ab"]) and scaled["r_ab_raw"] != pytest.approx(s["r_ab_raw"], abs=1e-6)
    assert p27.scores(power[:, 1:-1])["r_gm40"] > 0


@pytest.mark.parametrize("arm", ["base", "equal_counts"])
def test_field_agrees_with_the_earlier_code_for_any_counts(arm):
    sp = p27.build(arm, 3)
    n = sum(sp["counts"][f"{lay}_E"] for lay in "SMD")
    rng = np.random.default_rng(4)
    q = (rng.normal(size=(1, n, 4, p20.FREQS.size)) + 1j * rng.normal(size=(1, n, 4, p20.FREQS.size))).astype(np.complex64)
    geo = p27.p22.geometry(sp, 3)
    new, old = p27.field_power(geo, q), p27.p21.cell_sums(geo, q, depth=p27.p22.DEPTH, cap=True, length_scale=1.0)
    assert max(np.abs(new[k] / old[k] - 1).max() for k in old) < 1e-3


def fake(none=0.5, equal=0.5, raw=0.5, noise=0.01):
    rng = np.random.default_rng(2)

    def arm(gamma, **by_ref):
        def one(m):
            g = by_ref.get(m, gamma) + noise * rng.normal()
            return {"r_ab": 0.8 + 0.01 * rng.normal(), "r_gm40": g, "r_ab_raw": 0.8 + 0.01 * rng.normal(), "r_gm40_raw": raw + 0.01 * rng.normal()}
        return {"scores": {f"{s}/{o}/{m}": one(m) for s in p27.SOURCES for o in p20.OPERATORS for m in p27.MONTAGES}, "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}, "counts": {}, "inputs_per_e_cell": {}}
    return [{"arms": {"base": arm(0.5, none=none), **{a: arm(equal) for a in p27.ARMS[1:]}}} for _ in p27.SEEDS]


def test_rules_can_go_either_way():
    v = p27.analyse(fake())["verdict"]
    assert v["Q1"]["none"]["r_gm40"] == v["Q2"]["r_gm40"] == v["Q3"]["equal_all"]["r_gm40"] == "present" and "within the limit" in v["Q4"]["r_gm40"]
    v = p27.analyse(fake(none=-0.1, equal=-0.2, raw=-0.3))["verdict"]
    assert v["Q1"]["none"]["r_gm40"] == v["Q2"]["r_gm40"] == v["Q3"]["equal_counts"]["r_gm40"] == "not shown" and v["Q4"]["r_gm40"] == "changed"
    assert v["Q1"]["mean"]["r_gm40"] == "present" and v["Q1"]["none"]["r_ab"] == "present"
    assert p27.analyse(fake(noise=0.4))["verdict"]["Q4"]["r_gm40"] == "not settled"
