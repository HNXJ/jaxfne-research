"""LANSA P31: sources of power agree with the earlier code and with each other where they must; the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p31 = pytest.importorskip("run_lansa_p31_correlated_currents")
p20, p21, p22, p27, p28 = p31.p20, p31.p21, p31.p22, p31.p27, p31.p28


@pytest.fixture(scope="module")
def small():
    geo = {k: {n: v[:20] for n, v in g.items()} for k, g in p22.geometry(p27.build("base", 3), 3).items()}
    rng = np.random.default_rng(1)
    q = rng.normal(size=(2, 60, 4, p20.FREQS.size)) + 1j * rng.normal(size=(2, 60, 4, p20.FREQS.size))
    spectra = rng.uniform(0.5, 2, size=(3, 4, p20.FREQS.size))
    return geo, q, spectra


@pytest.mark.parametrize("medium", p31.MEDIA)
def test_network_self_and_noise_agree_with_the_earlier_code(small, medium):
    geo, q, spectra = small
    with p28.medium(medium):
        new = p31.field_power(geo, q, spectra)
        old = p27.field_power(geo, q, p31.MONTAGES, p28.REFS)
        for k, v in old.items():
            np.testing.assert_allclose(new[k], v, rtol=1e-9)
        x, y = p21.PROBES[1]
        noise = p20.passive_maps({lay: {**g, "rho": np.hypot(g["x_mm"] - x, g["y_mm"] - y)} for lay, g in geo.items()}, spectra, thickness=p22.DEPTH, cap=True)
    for o in p20.OPERATORS:
        for ref in ("pia", "none"):
            np.testing.assert_allclose(new["noise", o, ref][1], noise[o, ref], rtol=1e-9)


def test_layers_adds_the_power_of_each_layer(small):
    geo, q, _ = small
    full = p31.field_power(geo, q, None)
    parts = []
    for i in range(3):
        one = np.zeros_like(q)
        one[:, 20 * i:20 * (i + 1)] = q[:, 20 * i:20 * (i + 1)]
        parts.append(p31.field_power(geo, one, None))
    for o in p20.OPERATORS:
        np.testing.assert_allclose(full["layers", o, "shank"], sum(p["network", o, "shank"] for p in parts), rtol=1e-9)
        assert not np.allclose(full["layers", o, "shank"], full["network", o, "shank"], rtol=1e-2)


def small_circuit(pre, post, cls, delay, n_pre=40, weight=None):
    """`n_pre` presynaptic S_PV cells and 60 E cells, 20 per layer; the input class sets the receptor."""
    slices = {"S_E": slice(0, 20), "M_E": slice(20, 40), "D_E": slice(40, 60), "S_PV": slice(60, 60 + n_pre)}
    receptor = np.array([0, 5, 1, 2])[cls]
    return {"n_total": 60 + n_pre, "pop_slices": slices, "edge_pre": 60 + pre, "edge_post": post, "edge_receptor": receptor, "edge_delay_steps": delay,
            "edge_weight_nS": np.ones(pre.size) if weight is None else weight, "receptor_tau_ms": (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0)}


RATES = {"S_E": 0.0, "M_E": 0.0, "D_E": 0.0, "S_PV": 5.0}


def test_connections_carry_the_input_of_the_earlier_noise():
    """Summed over the connections, amplitude, time constant and class give the input spectra of `noise` for the real circuit."""
    sp = p27.build("base", 3)
    pre, post, cls, amp, tau, _ = p31.inputs_to_e(sp)
    rates = {p: 1.0 + i for i, p in enumerate(sp["pop_names"])}
    hz = np.concatenate([np.full(sp["counts"][p], rates[p]) for p in sp["pop_names"]])
    n = [sp["counts"][f"{lay}_E"] for lay in p20.em.LAYERS]
    layer, got = np.repeat(np.arange(3), n)[post], np.zeros((3, 4, p20.FREQS.size))
    for fi, f in enumerate(p20.FREQS):
        p = hz[pre] * 1e-3 * amp**2 / np.abs(1 - np.exp(-1 / tau - 2j * np.pi * f / 1000)) ** 2
        got[:, :, fi] = np.bincount(layer * 4 + cls, p, minlength=12).reshape(3, 4) / np.array(n)[:, None]
    np.testing.assert_allclose(got, p22.input_spectra(sp, rates, "base"), rtol=1e-6)


def test_shared_input_without_shared_targets_is_noise_and_with_them_is_a_coherent_sum(small):
    geo = small[0]
    n = np.arange(240)
    alone = small_circuit(n, n // 4, n % 4, 5 + n % 7, n_pre=240)  # each presynaptic cell has one target
    got = p31.shared_power(geo, alone, RATES)
    spectra = np.zeros((3, 4, p20.FREQS.size))
    for c, (a, tau) in enumerate([(58, 2), (58, 2), (22, 4), (22, 15)]):
        spectra[:, c] = 5e-3 * a**2 / np.abs(1 - np.exp(-1 / tau - 2j * np.pi * p20.FREQS / 1000)) ** 2
    want = p31.field_power(geo, np.zeros((1, 60, 4, p20.FREQS.size), dtype=complex), spectra)
    for o in p20.OPERATORS:
        for m in p31.MONTAGES:
            np.testing.assert_allclose(got["shared", o, m], want["noise", o, m], rtol=1e-4)
    # one cell that reaches every E cell: the same as currents with these amplitudes and phases
    rng = np.random.default_rng(5)
    post, delay, weight = np.arange(60), rng.integers(5, 45, 60), rng.uniform(1, 3, 60)
    got = p31.shared_power(geo, small_circuit(np.zeros(60, dtype=int), post, np.full(60, 2), delay, 1, weight), RATES)
    q = np.zeros((1, 60, 4, p20.FREQS.size), dtype=complex)
    q[0, :, 2] = np.sqrt(5e-3) * 22 * weight[:, None] * np.exp(-2j * np.pi * p20.FREQS * delay[:, None] * 2e-4) / (1 - np.exp(-1 / 4 - 2j * np.pi * p20.FREQS / 1000))
    want = p31.field_power(geo, q, None)
    for o in p20.OPERATORS:
        np.testing.assert_allclose(got["shared", o, "shank"], want["network", o, "shank"], rtol=1e-4)



def test_shared_input_of_two_groups_and_mixed_classes(small):
    """An E cell that reaches basal and apical sites and a PV and an SST cell at other rates: the power of three coherent sums, added."""
    geo, rng = small[0], np.random.default_rng(6)
    rates = {"S_E": 3.0, "M_E": 0.0, "D_E": 0.0, "S_PV": 5.0, "S_SST": 7.0}
    slices = {"S_E": slice(0, 20), "M_E": slice(20, 40), "D_E": slice(40, 60), "S_PV": slice(60, 61), "S_SST": slice(61, 62)}
    post = np.tile(np.arange(60), 3)
    pre = np.repeat([4, 60, 61], 60)
    cls = np.concatenate([np.repeat([0, 0, 1], 20), np.repeat([2, 2, 2], 20), np.repeat([3, 3, 3], 20)])
    rec = np.concatenate([np.repeat([0, 0, 5], 20), np.repeat([1, 1, 6], 20), np.repeat([2, 2, 2], 20)])
    delay, weight = rng.integers(5, 45, 180), rng.uniform(1, 3, 180)
    sp = {"n_total": 62, "pop_slices": slices, "edge_pre": pre, "edge_post": post, "edge_receptor": rec, "edge_delay_steps": delay, "edge_weight_nS": weight,
          "receptor_tau_ms": (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0)}
    got = p31.shared_power(geo, sp, rates)
    tau, want = np.array(sp["receptor_tau_ms"])[rec], 0
    for cell, hz in ((4, 3.0), (60, 5.0), (61, 7.0)):
        q, m = np.zeros((1, 60, 4, p20.FREQS.size), dtype=complex), pre == cell
        q[0, post[m], cls[m]] = np.sqrt(hz * 1e-3) * (np.where(cls < 2, -58, 22) * weight)[m, None] * np.exp(-2j * np.pi * p20.FREQS * delay[m, None] * 2e-4) / (1 - np.exp(-1 / tau[m, None] - 2j * np.pi * p20.FREQS / 1000))
        want = want + p31.field_power(geo, q, None)["network", "lsa", "shank"]
    np.testing.assert_allclose(got["shared", "lsa", "shank"], want, rtol=1e-4)


def test_scores_of_the_template_and_without_the_band():
    s = p31.scores(np.broadcast_to(p20.PROTO, (7, *p20.PROTO.shape)))
    assert s["contrast"] == pytest.approx(1) and s["contrast_no_band"] == pytest.approx(1) and s["slope_no_band"] > 0.25
    peak = np.ones((7, *p20.PROTO.shape))
    peak[:, :, p20.AB & ~p31.NO_BAND] *= 10 ** np.linspace(0, 1, 21)[None, :, None]
    s = p31.scores(peak)
    assert s["slope"] > 0.2 and abs(s["slope_no_band"]) < 1e-9


def test_circuits_are_those_of_the_plan():
    n = {a: sp["edge_pre"].size for a, sp in p31.circuits(3)}
    assert tuple(n) == p31.ARMS and n["base"] == n["both_kept"] == n["layer_lost"] > n["loop_open"] > n["no_middle_e"]


def fake(network=0.3, single=0.0, cut=0.0, lost=0.0, tilt=0.5, left=0.05):
    rng = np.random.default_rng(3)

    def one(arm, src):
        x = single if src in ("self", "noise", "shared") else network + (cut if arm in p31.CUTS else lost if arm == "layer_lost" else 0)
        return {k: x + (tilt if k == "tilt" and arm == "layer_lost" else 0) + 0.005 * rng.normal() for k in p31.KEYS}

    def arm(a):
        s = {f"{m}/{src}/{o}/{r}": one(a, src) for m in p31.MEDIA for src in (*p31.SOURCES, *p31.UNCOUPLED) for o in p20.OPERATORS for r in p31.MONTAGES}
        return {"scores": s, "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}, "spikes": {"M_E": [40.0 * (left if a in p31.CUTS else 1)] * 100}}
    return [{"arms": {a: arm(a) for a in p31.ARMS}} for _ in p31.SEEDS]


def test_rules_can_go_either_way():
    words = lambda x: {w for v in x.values() for w in (words(v) if isinstance(v, dict) else v if isinstance(v, list) else [v])}
    v = p31.analyse(fake())["verdict"]
    assert v["rhythm"] == {"base": "present", "loop_open": "removed", "no_middle_e": "removed"} and "not shown" not in words(v["W1"]) and "present" in words(v["W1"])
    assert words(v["W3"]) == {"added"} and all(x[1] == "small" for s in v["W2"].values() for x in s.values()) and set(v["W5"].values()) == {"present"}
    assert all(x["tilt"] == "steeper" and x["slope"].endswith("within the limit") for x in v["W4"].values())
    v = p31.analyse(fake(network=0.0, single=0.2, tilt=-0.5, lost=-0.3))["verdict"]
    assert all(x["difference"] == "not answered" for a in v["W1"].values() for x in a.values()) and words(v["W2"]) == {"present", "not small"} and words(v["W3"]) == {"not shown"}
    assert all(x["tilt"] == "flatter" and x["slope"] == x["contrast"] == "changed" for x in v["W4"].values())
    v = p31.analyse(fake(cut=-0.3))["verdict"]
    assert all(x["difference"] == "not shown" for a in v["W1"].values() for x in a.values())
    assert all(x[1] == "not small" for s in p31.analyse(fake(single=-0.3))["verdict"]["W2"].values() for x in s.values())
    v = p31.analyse(fake(left=0.5, cut=-0.3))["verdict"]
    assert all(x["difference"] == "not answered" and x["slope"] == "changed" for a in v["W1"].values() for x in a.values())
