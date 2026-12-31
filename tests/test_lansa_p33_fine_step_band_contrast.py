"""LANSA P33: the external current enters the field once and in the right place, and every rule can come out each way."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p33 = pytest.importorskip("run_lansa_p33_fine_step_band_contrast")
OPS = tuple(p33.p20.OPERATORS)


def test_external_current_is_the_recorded_one_and_the_simulator_comes_back(monkeypatch):
    import run_lansa_p1_unified_circuit_and_ephaptic as p1

    i5 = np.random.default_rng(0).normal(size=(30, 4, 5))
    monkeypatch.setattr(p1, "_simulate_cached_p1", lambda: {"I_5comp_1ms": i5})
    fake = p1._simulate_cached_p1

    def simulate(sp, hz, seed, dt, duration_ms):
        return p1._simulate_cached_p1()["I_5comp_1ms"][10:][:, :, [0, 1, 3, 4]], {}, None
    monkeypatch.setattr(p33.p21, "simulate", simulate)
    cur, ext, _, _ = p33.simulate(None, None, 1, 0.05, 30)
    np.testing.assert_array_equal(ext[:, :, 0], i5[10:, :, 2])
    assert not ext[:, :, 1:].any() and cur.shape == ext.shape and p1._simulate_cached_p1 is fake


def test_fields_of_the_base_and_of_the_cuts():
    sp = p33.p24.build_base(3)[0]
    n = sum(sp["counts"][f"{lay}_E"] for lay in p33.p20.em.LAYERS)
    rng = np.random.default_rng(1)
    q, x = (np.asarray(rng.normal(size=(1, n, 4, p33.p20.FREQS.size)), dtype=np.complex64) for _ in range(2))
    x[:, :, 1:] = 0
    found, maps = p33.observe(sp, q, x, 3, True)
    assert {k.split("/")[1] for k in found} == set(p33.FIELDS)
    alone = p33.observe(sp, q, 0 * x, 3, False)[1]
    assert {k.split("/")[1] for k in alone} == {"network", "full"}
    for k in (k for k in alone if "/network/" in k):
        np.testing.assert_allclose(alone[k], maps[k], rtol=1e-5)
        np.testing.assert_allclose(alone[k.replace("/network/", "/full/")], maps[k], rtol=1e-5)
        assert not np.allclose(maps[k.replace("/network/", "/full/")], maps[k], rtol=1e-2)
        assert not np.allclose(maps[k.replace("/network/", "/same/")], maps[k], rtol=1e-2)


def runs(slope=None, power=None, view=None, point=None):
    """Eight made-up seeds; `slope` {arm/field: value}, `view` changes uniform/pia only, `point` the second electrode model only."""
    rng, out = np.random.default_rng(2), []
    hz = {"base": 40.0, "loop_open": 3.0, "no_middle_e": 3.0, "base_coarse": 40.0} | (power or {})
    for i, seed in enumerate(p33.SEEDS):
        arms = {}
        for a in p33.ARMS:
            scores = {}
            for f in p33.FIELDS if a == "base" else p33.FIELDS[:2]:
                for m in p33.MEDIA:
                    for o in OPS:
                        for r in p33.MONTAGES:
                            key = f"{a}/{f}"
                            s = (slope or {}).get(key, 0.3) + (view or {}).get(key, 0) * (f"{m}/{r}" == "uniform/pia") + (point or {}).get(key, 0) * (o == OPS[1]) + rng.normal(0, 0.01)
                            scores[f"{m}/{f}/{o}/{r}"] = {k: s for k in p33.KEYS}
            h = hz[a][i] if isinstance(hz[a], list) else hz[a] + rng.normal(0, 0.05)
            arms[a] = {"scores": scores, "spikes": {"M_E": np.full(100, h).tolist()}, "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}}
        out.append({"seed": seed, "arms": arms})
    return out


def verdict(**kw):
    return p33.analyse(runs(**kw))["verdict"]


def test_presence_step_and_external_input():
    v = verdict()
    assert v["title stays"] and set(v["Z1"]["network"].values()) == set(v["Z1"]["full"].values()) == {"present"}
    assert v["Z2"]["csf/none"] == v["Z3"]["csf/none"] == {"contrast": "within the limit", "slope": "within the limit"}
    v = verdict(slope={"base/full": 0.0})
    assert set(v["Z1"]["full"].values()) == {"not shown"} and not v["title stays"] and v["Z3"]["csf/none"]["slope"] == "changed"
    assert not verdict(view={"base/full": -0.3})["title stays"] and not verdict(view={"base/network": -0.3})["title stays"]
    assert verdict(slope={"base_coarse/network": 0.25})["Z2"]["csf/pia"]["slope"] == "changed and within the limit"
    assert verdict(slope={"base_coarse/network": 0.1})["Z2"]["csf/pia"]["slope"] == "changed"
    assert verdict(point={"base/network": -0.3})["Z1"]["network"]["csf/none"] == "not shown"


def test_dendrites():
    v = verdict(slope={"base/same": 0.02, "base/full_same": 0.2})["Z4"]
    assert v["same"]["csf/none"] == ["lowered", "small"] and v["full_same"]["csf/none"] == ["lowered", "not small"]
    assert verdict()["Z4"]["same"]["csf/none"][0] == "not shown" and verdict(slope={"base/same": 0.5})["Z4"]["same"]["csf/none"][0] == "not shown"
    assert verdict(slope={"base/full": 0.0})["Z4"]["full_same"]["csf/none"] == ["not answered"]
    r = p33.analyse(runs(slope={"base/same": 0.2}, point={"base/same": 0.3}))
    assert r["verdict"]["Z4"]["same"]["csf/none"][0] == "not shown" and r["p_holm"]["same/csf/none"] == 1.0


def test_the_rhythm_rule_asks_for_the_mean_and_for_every_seed_against_base():
    v = verdict()
    assert v["rhythm"] == {"base": "present", "loop_open": "removed", "no_middle_e": "removed"} and v["Z5"]["loop_open"]["full"]["csf/none"]["difference"] == "present"
    one = [3.0, 3.1, 2.9, 5.2, 3.0, 3.1, 2.9, 3.0]
    assert verdict(power={"loop_open": one})["rhythm"]["loop_open"] == "removed"
    assert verdict(power={"loop_open": [x + 1.7 for x in one]})["rhythm"]["loop_open"] == "not removed"  # the interval of the mean reaches 5
    assert verdict(power={"loop_open": [3.0] * 7 + [9.0]})["rhythm"]["loop_open"] == "not removed"  # one seed kept more than a fifth
    assert verdict(power={"loop_open": 6.0})["Z5"]["loop_open"]["network"]["csf/none"] == "not answered"
    assert verdict(power={"base": [40.0] * 7 + [4.0]})["rhythm"]["base"] == "not present"
    assert verdict(slope={"loop_open/network": 0.0})["Z5"]["loop_open"]["network"]["csf/none"]["difference"] == "not shown"
