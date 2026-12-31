"""SCZ M4: the arms are what the plan says, the spike measures have no floor and no count effect, and every rule can come out each way."""
import copy
import pathlib
import sys

import numpy as np
import pytest
from scipy.signal import lfilter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
m4 = pytest.importorskip("run_scz_m4_density_efficacy")


@pytest.fixture(scope="module")
def base():
    return m4.p25.p24.build_base(5)[0]


def test_arms_change_what_the_plan_says(base):
    pre, post, w0 = base["edge_pre"], base["edge_post"], base["edge_weight_nS"]
    ctype, layer = np.array(base["neuron_ctype"]), np.array(base["neuron_layer"])
    s_pv = (ctype == "PV") & (layer == "S")
    half = None
    for (n, g), arm in m4.FACTORIAL.items():
        sp, alive, changed = m4.build(base, arm, 5)
        assert alive[~s_pv].all() and alive[s_pv].sum() == (s_pv.sum() if n == 1 else s_pv.sum() // 2)
        half = half if n == 1 or half is not None else alive
        assert n == 1 or np.array_equal(half, alive)
        want = w0 * np.where(s_pv[pre], g, 1) * (alive[pre] & alive[post])
        np.testing.assert_allclose(sp["edge_weight_nS"], want, rtol=1e-6)
        assert (changed == 0) == (arm == m4.BASE)
    sp, alive, _ = m4.build(base, "pan_N05_g2", 5)
    assert np.array_equal(alive[s_pv], half[s_pv]) and alive[ctype != "PV"].all()
    for lay in m4.em.LAYERS:
        here = (ctype == "PV") & (layer == lay)
        assert alive[here].sum() == here.sum() // 2
    np.testing.assert_allclose(sp["edge_weight_nS"], w0 * np.where(ctype[pre] == "PV", 2, 1) * (alive[pre] & alive[post]), rtol=1e-6)
    np.testing.assert_allclose(m4.build(base, "drive_half", 5)[0]["edge_weight_nS"], w0 * np.where((ctype[pre] == "E") & s_pv[post], 0.5, 1), rtol=1e-6)
    np.testing.assert_allclose(m4.build(base, "sst_half", 5)[0]["edge_weight_nS"], w0 * np.where((ctype == "SST")[pre] & (layer == "S")[pre], 0.5, 1), rtol=1e-6)
    assert not m4.stimulus(base, alive, 3, True)[:, ~alive].any() and m4.stimulus(base, alive, 3, True).any() and not m4.stimulus(base, alive, 3, False).any()


def population(rng, n, rate, drive):
    """Spikes of `n` cells whose common rate follows `drive` [ms]."""
    return rng.poisson(np.clip(rate * 1e-3 * (1 + drive), 0, None)[:, None], size=(drive.size, n)).astype(np.uint8)


def made(case, seed, n_pv=63):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 1.0, (2, 8000))
    if case == "sloped":  # strong slow rhythm of its own in each population
        a, b = (1.5 * x / x.std() for x in (lfilter([1], [1, -1.9, 0.95], v) for v in (a, b)))
    e = population(rng, 400, 5.0, {"none": 0 * a, "within": a, "sloped": a, "shared": a}[case])
    return e, population(rng, n_pv, 15.0, {"none": 0 * a, "within": b, "sloped": b, "shared": a}[case])


@pytest.mark.parametrize("case", ("none", "within", "sloped"))
@pytest.mark.parametrize("n", (31, 63))
def test_without_a_relation_the_measures_are_zero(case, n):
    got = [m4.measures(*(m4.spectra(s) for s in made(case, k, n)), 31, k) for k in range(24)]
    for key in ("coh", "pair"):
        v = np.array([g[key] for g in got])
        assert abs(v.mean()) < 3.5 * v.std(ddof=1) / np.sqrt(v.size), (key, v.mean())
    assert np.mean([g["coh_raw"] for g in got]) > 0.85 / 24  # the floor that is removed


def test_products_of_tapers_of_one_window_are_left_out():
    rng = np.random.default_rng(0)
    e, p = (rng.normal(size=(24, 3)) + 1j * rng.normal(size=(24, 3)) for _ in range(2))
    c = e * p.conj()
    want = sum(c[i] * c[j].conj() for i in range(24) for j in range(24) if i % 8 != j % 8).real / (9 * 8 * 7)
    np.testing.assert_allclose(m4.cross_squared(e, p), want, atol=1e-12)


def test_cell_count_changes_only_the_old_measure():
    many, few = [], []
    for k in range(12):
        e, p = made("shared", k)
        se, sp = m4.spectra(e), m4.spectra(p)
        many.append(m4.measures(se, sp, 31, k))
        few.append(m4.measures(se, sp[:, :, :31], 31, k))
    mean = {key: [np.mean([g[key] for g in x]) for x in (many, few)] for key in ("coh", "pair", "coh_all")}
    assert mean["coh"][1] == pytest.approx(mean["coh"][0], rel=0.08) and mean["coh"][0] > 0.05
    assert mean["pair"][1] == pytest.approx(mean["pair"][0], rel=0.08) and mean["pair"][0] > 0
    assert mean["coh_all"][0] > 1.2 * mean["coh_all"][1]


def test_null_pairs_other_seconds_and_thinning_reaches_the_rate():
    e, p = made("shared", 3)
    out = m4.spike_scores([e, p], [e.mean() * 1000, p.mean() * 500], 31, 3)
    assert abs(out["coh_null"]) < 0.25 * out["coh"] and abs(out["pair_null"]) < 0.25 * out["pair"]
    assert out["pair_EE"] > 0 and out["pair_PP"] > 0 and 0 < out["coh_thin"] < out["coh"] and 0 < out["pair_thin"] < out["pair"]
    twos = m4.thin(np.full((4000, 5), 2, dtype=np.uint8), 0.5, np.random.default_rng(0))
    assert set(np.unique(twos)) == {0, 1, 2} and twos.mean() == pytest.approx(1, rel=0.05) and np.array_equal(m4.thin(p, 1.7, np.random.default_rng(0)), p)
    assert m4.thin(p, 0.5, np.random.default_rng(0)).mean() == pytest.approx(p.mean() / 2, rel=0.05)


def arms_from(f):
    return {a: np.array([f(n, g)]) for (n, g), a in m4.FACTORIAL.items()} | {"pan_N05_g2": np.zeros(1)}


def test_each_interaction_contrast_is_blind_to_its_own_form_only():
    additive = m4.contrasts(arms_from(lambda n, g: 3 * n + g**2))
    conductance = m4.contrasts(arms_from(lambda n, g: 3 * n + np.sqrt(n * g)))
    both = m4.contrasts(arms_from(lambda n, g: n * g**2))
    assert additive["I_g"][0] == pytest.approx(0) and abs(additive["I_c"][0]) > 0.1
    assert conductance["I_c"][0] == pytest.approx(0) and abs(conductance["I_g"][0]) > 0.05
    assert abs(both["I_g"][0]) > 0.1 and abs(both["I_c"][0]) > 0.1
    assert m4.contrasts(arms_from(lambda n, g: np.sqrt(n * g)))["D"][0] == pytest.approx(0)
    assert m4.contrasts(arms_from(lambda n, g: g))["D_fixed_g"][0] == pytest.approx(0) and m4.contrasts(arms_from(lambda n, g: n))["G_fixed_N"][0] == pytest.approx(0)


def test_simple_contrasts_have_the_right_sign():
    c = m4.contrasts(arms_from(lambda n, g: 10 * n + g))
    assert {k: float(c[k][0]) for k in ("R", "W", "U", "R_pan")} == {"R": -4.0, "W": -0.5, "U": -5.0, "R_pan": -11.0}


def runs(coh=None, slope=None, thin=1.0, pv_rate=None, gamma=None, pair=None, point=None, view=None, pop="S_PV", thin_pair=1.0):
    """Ten made-up seeds; `coh` and `slope` give the shift of an arm from the base."""
    rng, out = np.random.default_rng(1), []
    for seed in m4.SEEDS:
        arms = {}
        for a in (*m4.ARMS, "rest"):
            c, s = 0.2 + (coh or {}).get(a, 0) + rng.normal(0, 0.003), -0.4 + (slope or {}).get(a, 0) + rng.normal(0, 0.004)
            c_thin = 0.2 + thin * (c - 0.2)
            spikes = {"coh": c, "pair": (c + (pair or {}).get(a, 0)) / 50, "coh_thin": c_thin, "pair_thin": (0.2 + thin_pair * (c_thin - 0.2)) / 50}
            field = {f"{m}/{src}/{o}/{r}": {"slope": 0.1, "slope_ab": -0.3, "slope_gm": s + rng.normal(0, 0.002) + (o == m4.OPS[1]) * (point or {}).get(a, 0) + (f"{m}/{r}" == "uniform/pia") * (view or {}).get(a, 0)} for m in m4.p30.MEDIA for src in ("network", "self") for o in m4.OPS for r in m4.p30.MONTAGES}
            hz = dict.fromkeys((*m4.MATCHED, "S_SST"), 10.0) | {pop: (pv_rate or {}).get(a, 10.0)}
            arms[a] = {"spikes": spikes, "field": field, "gamma_pv": 1 + (gamma or {}).get(a, 0) + rng.normal(0, 0.01), "rates_hz": hz, "drive_hz": hz, "changed": 0}
        out.append({"seed": seed, "arms": arms})
    return out


LOSS = {"N05_g05": -0.05, "N05_g1": -0.05, "N05_g2": -0.05}
FLAT = {"N1_g05": 0.15, "N05_g1": 0.15}


def test_dissociation_needs_every_part():
    v = m4.analyse(runs(LOSS, FLAT))["verdict"]
    assert v["M4-1"] == "lower" and v["M4-2"] == "not shown" and v["M4-5"] == "lower" and v["title stays"]
    assert set(v["M4-4"].values()) == {"flatter"} and set(v["M4-3"].values()) == {"kept"}
    assert set(m4.analyse(runs(LOSS, {"N1_g05": -0.15}))["verdict"]["M4-4"].values()) == {"steeper"}
    no_effect = m4.analyse(runs(LOSS))["verdict"]
    assert set(no_effect["M4-3"].values()) == {"not answered"} and not no_effect["title stays"]
    lost = m4.analyse(runs(LOSS, {**FLAT, "N05_g2": 0.12}))["verdict"]
    assert set(lost["M4-3"].values()) == {"changed"} and not lost["title stays"]
    small = m4.analyse(runs(LOSS, {**FLAT, "N05_g2": 0.02}))["verdict"]
    assert set(small["M4-3"].values()) == {"kept and changed"} and small["title stays"]
    assert set(m4.analyse(runs(LOSS, {**FLAT, "N05_g2": 0.05}))["verdict"]["M4-3"].values()) <= {"changed", "kept and changed"}
    same = m4.analyse(runs(None, FLAT))["verdict"]
    assert same["M4-5"] == same["M4-1"] == "not shown" and not same["title stays"]
    raised = m4.analyse(runs({k: -x for k, x in LOSS.items()}, FLAT))["verdict"]
    assert raised["M4-1"] == "higher" and raised["M4-5"] == "not shown"


def test_every_measure_model_and_view_counts():
    opposite = m4.analyse(runs(LOSS, FLAT, pair={a: 0.1 for a in LOSS}))
    assert opposite["verdict"]["M4-5"] == opposite["verdict"]["M4-1"] == "not shown" and opposite["p_holm"]["M4-5"] == 1
    assert m4.analyse(runs(LOSS, FLAT, thin_pair=0.0))["verdict"]["M4-5"] == "depends on rates"
    models = m4.analyse(runs(LOSS, FLAT, point={"N1_g05": -0.3}))
    assert set(models["verdict"]["M4-4"].values()) == {"not shown"} and set(models["p_holm"]["M4-4"].values()) == {1.0}
    assert set(m4.analyse(runs(LOSS, FLAT, point={"N05_g2": 0.15}))["verdict"]["M4-3"].values()) == {"not settled"}
    one = m4.analyse(runs(LOSS, FLAT, view={"N05_g2": 0.12}))["verdict"]
    assert one["dissociated"]["csf/none"] and not one["dissociated"]["uniform/pia"] and not one["title stays"]
    steep = m4.analyse(runs(LOSS, {"N1_g05": -0.15}))["verdict"]
    assert set(steep["M4-3"].values()) == {"kept"} and steep["title stays"]
    assert set(m4.analyse(runs(LOSS, {"N1_g05": -0.15, "N05_g2": -0.12}))["verdict"]["M4-3"].values()) == {"changed"}


def test_a_test_with_the_wrong_sign_does_not_help_the_others():
    up = m4.analyse(runs({"N05_g2": 0.05}, FLAT))["p_holm"]
    assert up["M4-5"] == 1.0
    assert m4.analyse(runs(LOSS, FLAT, pv_rate={"N1_g05": 11.0}))["p_holm"]["M4-1"] == 1.0


@pytest.mark.parametrize("pop", m4.MATCHED)
def test_every_population_has_to_be_matched(pop):
    for x in (9.5, 10.51):
        assert m4.analyse(runs(LOSS, FLAT, pv_rate={"N05_g2": x}, pop=pop))["verdict"]["M4-5"] == "not at matched rates"


def test_rates_can_stop_or_qualify_a_verdict():
    off = m4.analyse(runs(LOSS, FLAT, pv_rate={"N05_g2": 10.6}))["verdict"]
    assert off["M4-1"] == off["M4-5"] == off["M4-2"] == "not at matched rates" and set(off["M4-3"].values()) == {"not at matched rates"}
    assert set(off["M4-4"].values()) == {"flatter"} and not off["title stays"]
    apart = m4.analyse(runs(LOSS, FLAT, pv_rate={"N05_g2": 9.7, "N1_g05": 10.3}))["verdict"]
    assert apart["M4-5"] == "lower" and apart["M4-1"] == "not at matched rates"  # each within 5% of the base, not of one another
    assert m4.analyse(runs(LOSS, FLAT, thin=0.0))["verdict"]["M4-5"] == "depends on rates"


def test_interaction_needs_both_contrasts():
    both = {"N1_g2": 0.06, "N1_g05": -0.05, "N05_g2": -0.05, "N05_g1": 0.0}  # I_g and I_c differ from zero
    assert m4.analyse(runs(both, FLAT))["verdict"]["M4-2"] == "interaction"
    curve = {(n, g): a for (n, g), a in m4.FACTORIAL.items()}
    only_g = {a: 0.05 * (np.sqrt(n * g) - 1) for (n, g), a in curve.items()}
    assert m4.analyse(runs(only_g, FLAT))["verdict"]["M4-2"] == "not shown"


def test_deficits_are_told_apart_only_by_what_differs():
    v = m4.analyse(runs({"drive_half": -0.05}, None, gamma={"N1_g05": -0.5}))["verdict"]["M4-6"]
    assert v["N1_g05 / N05_g2"] == ["gamma_pv"] and v["N05_g2 / drive_half"] == ["coh"] and v["N05_g2 / sst_half"] == "not told apart"
    assert v["N1_g05 / drive_half"] == ["coh", "gamma_pv"]
    v = m4.analyse(runs(None, {"sst_half": 0.1}, pv_rate={"N1_g05": 11.0}))["verdict"]["M4-6"]
    assert v["N05_g2 / sst_half"] == ["slope_gm"] and v["N1_g05 / sst_half"] == "not at matched rates"


def test_runs_are_not_changed_by_the_analysis():
    r = runs(LOSS, FLAT)
    before = copy.deepcopy(r)
    m4.analyse(r)
    assert r == before
