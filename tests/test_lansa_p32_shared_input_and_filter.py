"""LANSA P32: without a filter there is no difference between the bands, the arms are what the plan says, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p32 = pytest.importorskip("run_lansa_p32_shared_input_and_filter")
p31, p20, p22, p28, shared = p32.p31, p32.p20, p32.p22, p32.p28, p32.shared


@pytest.fixture(scope="module")
def small():
    """60 E cells, 20 per layer, and 30 presynaptic cells of three kinds with random targets, classes, weights and delays."""
    sp = p32.p24.build_base(3)[0]
    geo = {k: {n: v[:20] for n, v in g.items()} for k, g in p22.geometry(sp, 3).items()}
    rng = np.random.default_rng(2)
    n = 900
    cls = rng.integers(4, size=n)
    e = {"pre": rng.integers(30, size=n), "post": rng.integers(60, size=n), "cls": cls, "amp": rng.uniform(20, 90, n), "tau": np.array([2.0, 2.0, 4.0, 15.0])[cls], "delay": rng.uniform(1, 9, n)}
    return geo, e


def power(geo, e, kind="own", medium="uniform", o="lsa"):
    with p32.cables(kind), p28.medium(medium):
        return shared.power(shared.transfer(geo, o), e, np.full(30, 5e-3), np.zeros(30, dtype=int), 1)


def off(e, t=True, d=True):
    charge = e["amp"] / (1 - np.exp(-1 / e["tau"]))
    return {**e, **({"tau": np.full_like(e["tau"], 6.0), "amp": charge * (1 - np.exp(-1 / 6))} if t else {}), **({"delay": 0 * e["delay"]} if d else {})}


def test_fixed_cables_are_the_solution_of_one_frequency_and_the_real_ones_come_back():
    args = (np.array([0.3, 0.8]), np.array([2.0, 3.2]), 16.0, np.array([[0.1, 0.8, 0.02, 0.7]] * 2))
    own = p20.cable_currents(*args)
    with p32.cables("static"):
        static = p20.cable_currents(*args)
    assert static.shape == own.shape and np.ptp(static, axis=-1).max() == 0 and abs(static.imag).max() == 0
    np.testing.assert_allclose(static[..., 0], own[..., 0], atol=0.1)  # 1 Hz lies near 0 Hz
    assert abs(own[..., 80] - static[..., 80]).max() > 0.05
    with p32.cables("frozen"):
        frozen = p20.cable_currents(*args)
    i = int(np.flatnonzero(p20.FREQS == 35)[0])
    np.testing.assert_allclose(frozen, np.repeat(own[..., i:i + 1], own.shape[-1], axis=-1), rtol=1e-12)
    np.testing.assert_array_equal(own, p20.cable_currents(*args))
    soma = dict(p20.SOMA_UM)
    with p32.cables("same"):
        assert len(set(p20.SOMA_UM.values())) == 1
    assert p20.SOMA_UM == soma


@pytest.mark.parametrize("medium", p31.MEDIA)
def test_without_filter_time_courses_and_delays_the_profile_is_alike_at_every_frequency(small, medium):
    geo, e = small
    for o in p20.OPERATORS:
        for v in [x for kind in ("frozen", "static") for x in power(geo, off(e), kind, medium, o).values()]:
            rel = v[0] / v[0].max(axis=1, keepdims=True)
            np.testing.assert_allclose(rel, np.broadcast_to(rel[..., :1], rel.shape), rtol=1e-3, atol=1e-6)
            assert abs(p31.scores(v[0])["slope"]) < 1e-4
    for changed, kind in ((off(e), "own"), (off(e, t=False), "frozen"), (off(e, d=False), "frozen")):  # each of the three alone can break it
        v = power(geo, changed, kind, medium)["none"][0]
        rel = v / v.max(axis=1, keepdims=True)
        assert np.ptp(rel, axis=-1).max() > 1e-2


def test_splits_lie_between_one_source_per_cell_and_one_per_connection(small):
    geo, e = small
    full = power(geo, e)["shank"]
    one = power(geo, {**e, "source": e["pre"] * 1})["shank"]
    np.testing.assert_array_equal(full, one)
    alone = power(geo, {**e, "source": np.arange(e["pre"].size)})["shank"]
    # one connection at a time, added by hand
    few = {k: v[:12] for k, v in e.items()}
    by_hand = sum(power(geo, {k: v[i:i + 1] for k, v in few.items()})["shank"] for i in range(12))
    np.testing.assert_allclose(power(geo, {**few, "source": np.arange(12)})["shank"], by_hand, rtol=1e-4)
    assert not np.allclose(full, alone, rtol=0.05)


def test_shared_power_is_that_of_p31():
    sp = p32.p24.build_base(3)[0]
    keep = np.random.default_rng(0).permutation(np.asarray(sp["edge_pre"]).size)[:20000]
    few = {**sp, **{k: np.asarray(sp[k])[keep] for k in ("edge_pre", "edge_post", "edge_receptor", "edge_weight_nS", "edge_delay_steps")}}
    rates = {p: 1.0 + i for i, p in enumerate(sp["pop_slices"])}
    geo = p22.geometry(sp, 3)
    hz, group = np.zeros(sp["n_total"]), np.zeros(sp["n_total"], dtype=int)
    for p, sl in sp["pop_slices"].items():
        hz[sl] = rates[p] * 1e-3
    want = p31.shared_power(geo, few, rates)
    got = shared.power(shared.transfer(geo, "lsa"), shared.edges(few), hz, group, 1)
    for m in p31.MONTAGES:
        np.testing.assert_allclose(got[m][0], want["shared", "lsa", m], rtol=1e-4)


def test_arms_are_those_of_the_plan():
    sp = p32.p24.build_base(3)[0]
    e = shared.edges(sp)
    own = dict(p32.wirings(sp, 3, "own"))
    assert set(own) == {"FTD", "FT", "FD", "F", "split2", "split4", "split8", "own_cell"}
    assert set(dict(p32.wirings(sp, 3, "frozen"))) == {"TD", "T", "D", "none"} and set(dict(p32.wirings(sp, 3, "same"))) == {"same"} and set(dict(p32.wirings(sp, 3, "static"))) == {"static"}
    assert np.unique(own["F"]["tau"]).tolist() == [6.0] and not own["F"]["delay"].any() and not own["FT"]["delay"].any() and own["FD"]["delay"].any()
    f = np.arange(10, 101)
    for i in (0, 5000, 60000, -1):  # the same mean power gain from 10 to 100 Hz
        a, b = (np.mean(x["amp"][i] ** 2 / np.abs(1 - np.exp(-1 / x["tau"][i] - 2j * np.pi * f / 1000)) ** 2) for x in (own["F"], e))
        assert a == pytest.approx(b, rel=1e-5)
    n = [np.unique(own[k].get("source", e["pre"])).size for k in ("FTD", "split2", "split4", "split8", "own_cell")]
    assert n == sorted(n) and n[1] > 1.9 * n[0] and n[-1] == e["pre"].size
    assert (own["split8"]["source"] // 8 == e["pre"]).all()


def fake(**slope):
    rng = np.random.default_rng(3)
    arms = {**{f"shared/{a}": 0.25 for a in ("FTD", "FT", "FD", "F", "split2", "split4", "split8")}, **{f"shared/{a}": 0.0 for a in ("own_cell", "TD", "T", "D", "none", "same", "static")},
            "network/own": 0.3, "network/frozen": 0.02, "network/static": 0.02, "network/same": 0.03, **{k.replace("_", "/", 1): v for k, v in slope.items()}}
    return [{"scores": {f"{m}/{a}/{o}/{r}": {k: x + 0.005 * rng.normal() for k in p32.KEYS} for a, x in arms.items() for m in p31.MEDIA for o in p20.OPERATORS for r in p31.MONTAGES},
             "rates_hz": {"S_E": 2.0}, "drive_hz": {"S_E": 1.0}} for _ in p32.SEEDS]


def test_rules_can_go_either_way():
    v = p32.analyse(fake())["verdict"]
    assert all(x for s in v["joint"].values() for x in s.values()) and all(x == ["lowered", "small"] for t in p32.TESTS for x in v[t].values())
    v = p32.analyse(fake(network_frozen=0.3))["verdict"]
    assert all(v["joint"]["shared"].values()) and not any(v["joint"]["network"].values())
    v = p32.analyse(fake(network_frozen=0.3, shared_own_cell=0.2))["verdict"]
    assert not any(v["joint"]["shared"].values()) and all(x == ["not shown", "not small"] for x in v["Y2/network"].values()) and all(x == ["lowered", "not small"] for x in v["Y1/shared"].values())
    v = p32.analyse(fake(shared_F=0.0))["verdict"]
    assert all(x == ["not shown", "small"] for x in v["Y4"].values()) and not any(v["joint"]["shared"].values())
    v = p32.analyse(fake(shared_F=0.04))["verdict"]
    assert all(x == ["present", "small"] for x in v["Y4"].values()) and not any(v["joint"]["shared"].values())
    v = p32.analyse(fake(network_own=0.0))["verdict"]
    assert all(x == ["not answered"] for x in v["Y3/network"].values()) and not any(v["joint"]["network"].values())
