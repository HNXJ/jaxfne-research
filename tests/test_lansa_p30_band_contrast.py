"""LANSA P30: the contrast ignores a depth profile shared by all frequencies and sees a difference between bands; the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p30 = pytest.importorskip("run_lansa_p30_band_contrast")
p20, p27 = p30.p20, p30.p27


def test_contrast_of_the_template_is_one_and_changes_sign_with_the_bands():
    x = np.broadcast_to(p20.PROTO, (7, *p20.PROTO.shape))
    s = p30.contrast(x)
    assert s["contrast"] == pytest.approx(1) and s["slope"] == pytest.approx(p30.slope(p30.TEMPLATE_DIFF)) and 0.25 < s["slope"] < 0.35 and s["slope_ab"] > 0 > s["slope_gm"]
    swapped = np.ones_like(p20.PROTO)
    swapped[:, p20.AB] = p20.PROTO[:, p20.GM].mean(axis=1, keepdims=True)
    swapped[:, p20.GM] = p20.PROTO[:, p20.AB].mean(axis=1, keepdims=True)
    got = p30.contrast(np.broadcast_to(swapped, x.shape))
    assert got["contrast"] < -0.9 and got["slope"] < 0


def test_a_depth_factor_shared_by_all_frequencies_cancels():
    rng = np.random.default_rng(2)
    band = np.exp(rng.normal(size=(7, 21, p20.FREQS.size)) + np.linspace(-1, 1, 21)[None, :, None] * np.linspace(1, -1, p20.FREQS.size))
    shared = np.exp(np.linspace(0, -4, 21) * rng.uniform(0.5, 1.5, size=(7, 1)))[..., None]
    a, b = p30.contrast(band), p30.contrast(band * shared)
    assert a["contrast"] == pytest.approx(b["contrast"]) and a["slope"] == pytest.approx(b["slope"]) and abs(a["contrast_rel"] - b["contrast_rel"]) > 0.05
    assert b["tilt"] < a["tilt"] - 1


def test_a_shared_depth_profile_gives_no_contrast():
    rng = np.random.default_rng(0)
    shared = np.linspace(0.2, 1, 21)[None, :, None] * np.ones((7, 21, p20.FREQS.size))
    many = [p30.contrast(shared * (1 + 0.05 * rng.normal(size=shared.shape))) for _ in range(200)]
    assert abs(np.mean([m["contrast"] for m in many])) < 0.1 and max(abs(m["slope"]) for m in many) < 0.03
    assert np.mean([p27.scores(shared * (1 + 0.05 * rng.normal(size=shared.shape)))["r_ab"] for _ in range(20)]) > 0.9


def test_observe_scores_every_view(monkeypatch):
    real = p30.p22.geometry
    monkeypatch.setattr(p30.p22, "geometry", lambda *a: {k: {n: v[:20] for n, v in g.items()} for k, g in real(*a).items()})
    rng = np.random.default_rng(1)
    q = (rng.normal(size=(1, 60, 4, p20.FREQS.size)) + 1j * rng.normal(size=(1, 60, 4, p20.FREQS.size))).astype(np.complex64)
    scores, maps = p30.observe(p27.build("base", 3), q, 3)
    assert len(scores) == 2 * 2 * 2 * 3 and len(maps) == 12
    assert all(set(s) == set(p30.KEYS) and np.isfinite(list(s.values())).all() for s in scores.values())


def fake(base=0.8, equal=0.0, lower=-0.4, point=0.0, tilt=0.5):
    rng = np.random.default_rng(3)

    def one(arm, op):
        shift = {"equal_counts": equal, "base": 0.0}.get(arm, lower) + (point if op == "point" else 0.0)
        return {k: base + shift + (tilt if k == "tilt" and arm == "equal_counts" else 0) + 0.01 * rng.normal() for k in p30.KEYS}
    return [{"arms": {a: {"scores": {f"{m}/{s}/{o}/{r}": one(a, o) for m in p30.MEDIA for s in p27.SOURCES for o in p20.OPERATORS for r in p30.MONTAGES}, "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}}
                      for a in p30.ARMS}} for _ in p30.SEEDS]


def test_rules_can_go_either_way():
    v = p30.analyse(fake())["verdict"]
    assert set(v["V1"].values()) == {"present"} and all("within the limit" in y for x in v["V2"].values() for y in x.values())
    assert all(set(x.values()) == {"lowered"} and len(x) == 4 for x in v["V3"].values()) and set(v["V4"].values()) == {"steeper"}
    v = p30.analyse(fake(base=0.0, equal=-0.3, lower=0.0, point=-0.1, tilt=0.3))["verdict"]
    assert set(v["V1"].values()) == {"not shown"} and {y for x in v["V2"].values() for y in x.values()} == {"changed"} and all(set(x.values()) == {"no difference to lower"} for x in v["V3"].values())
    assert set(v["V4"].values()) == {"not shown"}
    v = p30.analyse(fake(lower=0.0, tilt=-0.5))["verdict"]
    assert all(set(x.values()) == {"not shown"} for x in v["V3"].values()) and set(v["V4"].values()) == {"flatter"}
