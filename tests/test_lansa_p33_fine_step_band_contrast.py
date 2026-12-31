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
    with pytest.raises(ZeroDivisionError), p33.recorded():
        1 / 0
    assert p1._simulate_cached_p1 is fake


def test_without_connections_only_the_external_current_is_left_in_the_real_simulator():
    sp = p33.p24.build_base(3)[0]
    alone = {**sp, "edge_weight_nS": 0 * np.asarray(sp["edge_weight_nS"])}
    cur, ext, _, spikes = p33.simulate(alone, dict.fromkeys(sp["pop_slices"], 500.0), 3, 0.2, 1020)
    assert cur.shape[0] == 20 and spikes.shape[0] == 100
    assert not cur.any() and not ext[:, :, 1:].any() and ext[:, :, 0].mean() > 0  # an excitatory current of a cell near rest is positive, as in column 0


def test_fields_of_the_base_and_of_the_cuts():
    sp = p33.p24.build_base(3)[0]
    n = sum(sp["counts"][f"{lay}_E"] for lay in p33.p20.em.LAYERS)
    rng = np.random.default_rng(1)
    q, x = (np.asarray(rng.normal(size=(1, n, 4, p33.p20.FREQS.size)), dtype=np.complex64) for _ in range(2))
    x[:, :, 1:] = 0
    found, maps = p33.observe(sp, q, x, 3, True)
    assert not any(np.allclose(maps[k], maps[k.replace("uniform/", "csf/")], rtol=1e-2) for k in maps if k.startswith("uniform/"))
    assert {k.split("/")[1] for k in found} == set(p33.FIELDS)
    alone = p33.observe(sp, q, 0 * x, 3, False)[1]
    assert {k.split("/")[1] for k in alone} == {"network", "full"}
    for k in (k for k in alone if "/network/" in k):
        np.testing.assert_allclose(alone[k], maps[k], rtol=1e-5)
        np.testing.assert_allclose(alone[k.replace("/network/", "/full/")], maps[k], rtol=1e-5)
        assert not np.allclose(maps[k.replace("/network/", "/full/")], maps[k], rtol=1e-2)
        assert not np.allclose(maps[k.replace("/network/", "/same/")], maps[k], rtol=1e-2)


def test_the_external_current_is_added_once_and_the_apical_half_is_moved():
    sp = p33.p24.build_base(3)[0]
    n = [sp["counts"][f"{lay}_E"] for lay in p33.p20.em.LAYERS]
    x = np.zeros((1, sum(n), 4, p33.p20.FREQS.size), dtype=np.complex64)
    x[:, :, 0] = np.random.default_rng(1).normal(size=x[:, :, 0].shape)
    half = p33.half_apical(sp, x)
    np.testing.assert_allclose(half.sum(axis=2), x.sum(axis=2), rtol=1e-6)
    share = [float(np.abs(h[:, :, 1]).sum() / np.abs(h).sum()) for h in np.split(half, np.cumsum(n)[:-1], axis=1)]
    assert dict(zip(p33.p20.em.LAYERS, share, strict=True)) == pytest.approx({"S": 0.5, "M": 0.0, "D": 0.5})
    with pytest.raises(ValueError):
        p33.half_apical(sp, x[:, :-1])
    q = np.random.default_rng(4).normal(size=x.shape).astype(np.complex64)
    whole, by_hand = p33.observe(sp, q, x, 3, True)[1], p33.observe(sp, q + half, 0 * x, 3, False)[1]
    for k in (k for k in by_hand if "/network/" in k):
        np.testing.assert_allclose(whole[k.replace("/network/", "/full_apical/")], by_hand[k], rtol=1e-4)
    _, maps = p33.observe(sp, x, x, 3, True)
    for k in (k for k in maps if "/network/" in k):
        def of(f, k=k):
            return maps[k.replace("/network/", f"/{f}/")]
        np.testing.assert_allclose(of("external"), maps[k], rtol=1e-5)
        np.testing.assert_allclose(of("full"), 4 * maps[k], rtol=1e-5)
        np.testing.assert_allclose(of("full_same"), 4 * of("same"), rtol=1e-5)
        assert not np.allclose(of("full_apical"), of("full"), rtol=1e-2)


GOOD = {"base/same": 0.02, "base/full_same": 0.02}


def runs(slope=None, power=None, view=None, point=None, contrast=None, noise=0.01, rates=None):
    """Eight made-up seeds. `slope` {arm/field: value} sets both scores, `contrast` that one alone, `view` changes uniform/pia only, `point` the second electrode model only."""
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
                            s = (slope or {}).get(key, 0.3) + (view or {}).get(key, 0) * (f"{m}/{r}" == "uniform/pia") + (point or {}).get(key, 0) * (o == OPS[1]) + rng.normal(0, noise)
                            scores[f"{m}/{f}/{o}/{r}"] = {k: s for k in p33.KEYS} | ({"contrast": contrast[key] + rng.normal(0, noise)} if key in (contrast or {}) else {})
            h = hz[a][i] if isinstance(hz[a], list) else hz[a] + rng.normal(0, 0.05)
            arms[a] = {"scores": scores, "spikes": {"M_E": np.where(p33.rhythm.BAND, h, 900.0).tolist(), "M_PV": [1e4] * p33.rhythm.BAND.size},
                       "rates_hz": {"M_E": 4.0 + (rates or {}).get(a, 0)}, "drive_hz": {"M_E": 1.0}}
        out.append({"seed": seed, "arms": arms})
    return out


def verdict(**kw):
    return p33.analyse(runs(**kw))["verdict"]


def test_presence_step_and_external_input():
    v = verdict(slope=GOOD)
    assert v["title stays"] and {x for f in ("network", "full", "full_apical") for x in v["Z1"][f].values()} == {"present"}
    assert v["Z2"]["csf/none"] == v["Z3"]["full"]["csf/none"] == {"contrast": "within the limit", "slope": "within the limit"}
    v = verdict(slope={**GOOD, "base/full": 0.0})
    assert set(v["Z1"]["full"].values()) == {"not shown"} and v["Z3"]["full"]["csf/none"]["slope"] == "changed" and v["Z3"]["full_apical"]["csf/none"]["slope"] == "within the limit"
    assert verdict(slope={"base_coarse/network": 0.25})["Z2"]["csf/pia"]["slope"] == "changed and within the limit"
    assert verdict(slope={"base_coarse/network": 0.1})["Z2"]["csf/pia"]["slope"] == "changed"
    assert verdict(noise=0.3)["Z2"]["csf/pia"]["slope"] == "not settled"
    assert verdict(slope={"base_coarse/network": 0.1}, point={"base_coarse/network": 0.4})["Z2"]["csf/pia"]["slope"] == "not settled"  # the models change in opposite directions
    assert verdict(point={"base/network": -0.3})["Z1"]["network"]["csf/none"] == "not shown"


def test_changes_have_the_stated_sign():
    r = p33.analyse(runs(slope={"base/network": 0.3, "base_coarse/network": 0.1, "base/full": 0.8, "base_coarse/full": 0.7, "base/full_apical": 0.9, "loop_open/network": 0.25, "base/same": 0.05, "base/full_same": 0.2}))
    want = {"step": 0.2, "step_full": 0.1, "external/full": 0.5, "external/full_apical": 0.6, "same": -0.25, "full_same": -0.6, "loop_open/network": -0.05, "no_middle_e/full": -0.5}
    for c, x in want.items():
        assert r["change"][c]["csf/shank"][OPS[0]]["slope"]["mean"] == pytest.approx(x, abs=0.03), c


def test_presence_needs_both_scores_and_each_reading_uses_its_own():
    v = verdict(contrast={"base/network": 0.0})
    assert v["Z1"]["network"]["csf/none"] == "not shown" and v["Z2"]["csf/none"] == {"contrast": "changed", "slope": "within the limit"}
    v = verdict(slope={"base/network": 0.0}, contrast={"base/network": 0.3})
    assert v["Z1"]["network"]["csf/none"] == "not shown" and v["Z2"]["csf/none"] == {"contrast": "within the limit", "slope": "changed"}


def test_dendrites():
    v = verdict(slope={"base/same": 0.02, "base/full_same": 0.2})["Z4"]
    assert v["same"]["csf/none"] == ["lowered", "small"] and v["full_same"]["csf/none"] == ["lowered", "not small"]
    assert verdict(contrast={"base/same": 0.0})["Z4"]["same"]["csf/none"][0] == "not shown"  # the rule is about the slope
    assert verdict()["Z4"]["same"]["csf/none"][0] == "not shown" and verdict(slope={"base/same": 0.5})["Z4"]["same"]["csf/none"][0] == "not shown"
    assert verdict(slope={"base/full": 0.0})["Z4"]["full_same"]["csf/none"] == ["not answered"]
    r = p33.analyse(runs(slope={"base/same": 0.2}, point={"base/same": 0.3}))
    assert r["verdict"]["Z4"]["same"]["csf/none"][0] == "not shown" and r["p_holm"]["same/csf/none"] == 1.0


def test_the_dendrite_family_has_twelve_tests_and_takes_the_larger_p():
    r = p33.analyse(runs(slope={"base/same": 0.24, "base/full_same": 0.24}, noise=0.05))
    ps = {}
    for key in r["p_holm"]:
        c, v = key.split("/", 1)
        x = [r["change"][c][v][o]["slope"] for o in OPS]
        ps[key] = max(q["p"] for q in x) if x[0]["mean"] * x[1]["mean"] > 0 else 1.0
    assert len(ps) == 12 and any(0.05 < x < 1 for x in ps.values())  # a test that misses the level keeps its own p
    np.testing.assert_allclose(list(r["p_holm"].values()), p33.p22.holm(list(ps.values())))


def test_the_rhythm_rule_asks_for_the_mean_and_for_every_seed_against_base():
    v = verdict()
    assert v["rhythm"] == {"base": "present", "loop_open": "reduced", "no_middle_e": "reduced"} and v["Z5"]["loop_open"]["full"]["csf/none"]["difference"] == "present"
    one = [3.0, 3.1, 2.9, 5.2, 3.0, 3.1, 2.9, 3.0]
    r = p33.analyse(runs(power={"loop_open": one}))
    assert r["verdict"]["rhythm"]["loop_open"] == "reduced" and r["seeds_above_the_limit"] == {"loop_open": [2404], "no_middle_e": []}
    assert verdict(power={"loop_open": [x + 1.7 for x in one]})["rhythm"]["loop_open"] == "not reduced"  # the interval of the mean reaches 5
    assert verdict(power={"loop_open": [3.0] * 7 + [9.0]})["rhythm"]["loop_open"] == "not reduced"  # one seed kept more than a fifth
    v = verdict(power={"loop_open": 6.0})["Z5"]
    assert v["loop_open"]["network"]["csf/none"] == "not answered" and v["no_middle_e"]["network"]["csf/none"] != "not answered"
    v = verdict(power={"base": [40.0] * 7 + [4.0]})
    assert v["rhythm"] == {"base": "not present", "loop_open": "not reduced", "no_middle_e": "not reduced"} and v["Z5"]["loop_open"]["network"]["csf/none"] == "not answered"
    assert verdict(slope={"base/full": 0.0})["Z5"]["loop_open"]["full"]["csf/none"] == "not answered"
    v = verdict(slope={"loop_open/network": 0.0, "no_middle_e/network": 0.5})
    assert v["Z5"]["loop_open"]["network"]["csf/none"] == {"difference": "not shown", "contrast": "changed", "slope": "changed"}
    assert len(v["depends on the cut connections"]) == 6 and all(x.startswith("loop_open/network/") for x in v["depends on the cut connections"])
    # not shown because of the other score, with an unchanged slope: no dependence
    v = verdict(contrast={"loop_open/network": 0.0})
    assert v["Z5"]["loop_open"]["network"]["csf/none"]["difference"] == "not shown" and not v["depends on the cut connections"]
    # base, not base_coarse, is what the cuts are compared with
    v = verdict(power={"base_coarse": 1.0}, slope={"base_coarse/network": 0.0})
    assert v["rhythm"]["loop_open"] == "reduced" and v["Z5"]["loop_open"]["network"]["csf/none"]["slope"] == "within the limit"


def test_the_title_needs_every_part():
    for bad in ({"view": {"base/network": -0.3}}, {"view": {"base/full": -0.3}}, {"view": {"base/full_apical": -0.3}}, {"view": {"base/same": 0.4}}, {"view": {"base/full_same": 0.4}},
                {"view": {"loop_open/network": -0.4}}, {"view": {"loop_open/full": -0.4}}, {"view": {"no_middle_e/network": -0.4}}):
        assert not verdict(**{"slope": GOOD, **bad})["title stays"], bad
    assert verdict(slope={**GOOD, "no_middle_e/network": 0.0}, power={"no_middle_e": 30.0})["title stays"]  # a cut that keeps the rhythm says nothing


def test_rates_that_differ_are_listed():
    off = p33.analyse(runs(rates={"base_coarse": -4.0, "loop_open": -0.5}))["rates_off_by_more_than_10_percent"]
    assert off == {"base against base_coarse": ["M_E"], "loop_open against base": ["M_E"], "no_middle_e against base": []}  # also with a silent group
    assert p33.analyse(runs(rates={"no_middle_e": 0.5}))["rates_off_by_more_than_10_percent"] == {"base against base_coarse": [], "loop_open against base": [], "no_middle_e against base": ["M_E"]}


def test_smoke_and_scored_seeds_do_not_mix():
    for seed, smoke in ((2401, True), (2499, False), (2409, False)):
        with pytest.raises(SystemExit, match="own seed"):
            p33.run_seed(seed, smoke)


def test_highest_power_is_taken_from_10_to_30_hz_and_from_e_cells():
    made = runs()
    for r in made:
        x = np.ones(100)
        x[[8, 9, 29, 30]] = 90, 7, 5, 80  # 9, 10, 30 and 31 Hz
        r["arms"]["base"]["spikes"]["M_E"] = x.tolist()
    r = p33.analyse(made)
    assert r["highest_10_30_hz"]["base"]["M_E"]["mean"] == 7 and set(r["highest_10_30_hz"]["base"]) == {"M_E"} and set(r["mean_spike_spectra"]["base"]) == {"M_E", "M_PV"}


def test_a_seed_runs_every_circuit_at_its_step(monkeypatch, tmp_path):
    seen, looked = [], []
    base = {"pop_slices": {"M_E": slice(0, 2), "M_PV": slice(2, 3)}, "name": "base"}
    monkeypatch.setattr(p33, "OUT_DIR", tmp_path)
    monkeypatch.setattr(p33.p25, "ENGINE", (__import__("jaxfne").__version__, __import__("jax").default_backend()))
    monkeypatch.setattr(p33.p24, "build_base", lambda seed: (base, None))
    monkeypatch.setattr(p33.p26, "cut", lambda sp, pairs: {**sp, "name": pairs})
    monkeypatch.setattr(p33.p25, "calibrate", lambda sp, dt, n: {"n": n, "dt": dt})
    monkeypatch.setattr(p33.p21, "taper_spectra", lambda x: x)

    def simulate(sp, hz, seed, dt, duration_ms):
        seen.append((sp["name"], hz, seed, dt, duration_ms))
        return "recurrent", "external", {"M_E": 4.0}, np.ones((int(1000 / dt), 3))

    def observe(sp, q, q_ext, seed, with_all):
        looked.append((sp["name"], q, q_ext, seed, with_all))
        return {}, {"m": np.zeros(1)}
    monkeypatch.setattr(p33, "simulate", simulate)
    monkeypatch.setattr(p33, "observe", observe)
    p33.run_seed(2401, False)
    cuts = p33.p26.CUTS
    order = [("base", 0.05), (cuts["loop_open"], 0.05), (cuts["no_middle_e"], 0.05), ("base", 0.2)]
    assert seen == [(name, {"n": 8, "dt": dt}, 2401, dt, 5000) for name, dt in order]
    assert looked == [(name, "recurrent", "external", 2401, i == 0) for i, (name, _) in enumerate(order)]
    stored = p33.json.loads((tmp_path / "seed2401.json").read_text(encoding="utf-8"))
    assert list(stored["arms"]) == list(p33.ARMS) and set(stored["arms"]["base"]["spikes"]) == {"M_E", "M_PV"} and stored["code_sha256"]
    with pytest.raises(SystemExit, match="finished"):
        p33.run_seed(2401, False)
