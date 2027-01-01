"""LANSA P26: the cut removes only the named connections, the spike spectrum has the right level, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p26 = pytest.importorskip("run_lansa_p26_rhythm_removed")


def test_cut_removes_only_the_named_connections():
    sp = {"n_total": 6, "pop_slices": {"M_E": slice(0, 3), "M_PV": slice(3, 6)}, "edge_pre": np.array([0, 0, 3, 4]), "edge_post": np.array([1, 4, 0, 5]),
          **{k: np.arange(4) for k in p26.EDGE_KEYS[2:]}}
    out = p26.cut(sp, p26.CUTS["loop_open"])
    assert out["edge_pre"].tolist() == [0, 3, 4] and out["edge_weight_nS"].tolist() == [0, 2, 3]
    assert p26.cut(sp, p26.CUTS["no_middle_e"])["edge_pre"].tolist() == [3, 4]
    assert sp["edge_pre"].size == 4


def test_spike_spectrum_is_one_for_independent_cells_and_finds_a_rhythm():
    rng = np.random.default_rng(0)
    flat = rng.random((20000, 400)) < 0.002
    assert p26.rhythm.count_spectrum(flat, 0.2).mean() == pytest.approx(1, abs=0.1)
    drive = 0.002 * (1 + 0.8 * np.sin(2 * np.pi * 25 * np.arange(20000) * 0.2e-3))
    s = p26.rhythm.count_spectrum(rng.random((20000, 400)) < drive[:, None], 0.2)
    assert p26.rhythm.HZ[s.argmax()] in (24, 25, 26) and s.max() > 10


def fake(gamma_after, power_after, gamma_base=0.5, power_base=40.0, noise=0.01, rate_after=4.0):
    rng = np.random.default_rng(1)

    def arm(gamma, power, rate=4.0):
        s = {k: 0.5 + 0.01 * rng.normal() for k in p26.SCORES}
        s = {o: {**s, "r_gm40": gamma + noise * rng.normal()} for o in p26.p20.OPERATORS}
        return {"scores": s, "scores_self": s, "rates_hz": {"M_E": rate}, "drive_hz": {"M_E": 1.0}, "spikes": {"M_E": [power] * 100},
                "field_band_over_flanks": {"network/lsa": {"middle": 2.0}}}
    return [{"arms": {"base": arm(gamma_base, power_base), "loop_open": arm(gamma_after, power_after, rate_after), "no_middle_e": arm(0.5, 3.0)}} for _ in p26.SEEDS]


def test_rules_can_go_either_way():
    v = p26.analyse(fake(0.5, 3.0))["verdict"]
    assert v["R1"]["loop_open"] == "removed" and v["R2"]["loop_open"]["r_gm40"] == "present" and "within the limit" in v["R3"]["loop_open"]["r_gm40"]
    v = p26.analyse(fake(-0.2, 3.0))["verdict"]
    assert v["R2"]["loop_open"]["r_gm40"] == "not shown" and v["R3"]["loop_open"]["r_gm40"] == "changed"
    v = p26.analyse(fake(0.5, 30.0))["verdict"]
    assert v["R1"]["loop_open"] == "not removed" and v["R2"]["loop_open"]["r_gm40"] == "not answered"
    v = p26.analyse(fake(0.5, 7.0))["verdict"]  # 80% lower, yet still a rhythm
    assert v["R1"]["loop_open"] == "not removed"
    v = p26.analyse(fake(0.5, 0.5, power_base=4.0))["verdict"]
    assert v["R1"]["base"] == "not present" and v["R2"]["loop_open"]["r_gm40"] == "not answered"
    v = p26.analyse(fake(0.5, 3.0, gamma_base=-0.2))["verdict"]
    assert v["R2"]["loop_open"] == {"r_ab": "present", "r_gm40": "not answered"}
    v = p26.analyse(fake(0.45, 3.0, noise=0.3, rate_after=5.0))["verdict"]
    assert v["R3"]["loop_open"]["r_gm40"] == "not settled" and v["R4"]["loop_open"] == {"M_E": 0.25}


def test_score_without_the_band_ignores_the_band():
    rng = np.random.default_rng(2)
    f = p26.p20.FREQS
    m = p26.p20.PROTO + 0.01 * rng.random(p26.p20.PROTO.shape)
    turned = np.where((f >= 20) & (f <= 28), m[::-1], m)
    a, b = p26.scores(m), p26.scores(turned)
    assert a["r_ab_no_band"] == pytest.approx(b["r_ab_no_band"]) and a["r_ab"] > b["r_ab"] + 0.1
