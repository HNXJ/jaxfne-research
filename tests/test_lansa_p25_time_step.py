"""LANSA P25: the verdict rules on made-up seeds, and the calibration against the one of P5."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lansa_p25_time_step as p25  # noqa: E402

GROUPS = [f"{lay}_{ct}" for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")]


def seeds(effect=-0.5, fine_effect=None, fine_base=0.0, fine_rate=1.0, share=(0.3, -0.2)):
    """Eight seeds with gamma 0.5 in the reference circuits and `effect` added in the others."""
    rng, out = np.random.default_rng(0), []
    fine_effect = effect if fine_effect is None else fine_effect
    for _ in range(8):
        arms = {}
        for dt in p25.STEPS:
            fine = dt == p25.STEPS[1]
            for arm in (*p25.CIRCUITS, "same_dendrites"):
                g = 0.5 + fine * fine_base + (0 if arm in ("base", "both_kept") else fine_effect if fine else effect)
                arms[f"{arm}@{dt}"] = {"scores": {o: {k: v + rng.normal(0, 0.01) for k, v in (("r_ab", 0.8), ("r_gm40", g), ("ssim_100", 0.3), ("r_ab_V1", 0.8), ("r_gm40_V1", 0.7), ("ssim_V1", 0.4))} for o in ("lsa", "point")}}
                if arm != "same_dendrites":
                    arms[f"{arm}@{dt}"]["rates_hz"] = {x: 5.0 * (fine_rate if fine else 1.0) for x in GROUPS}
            arms[f"base@{dt}"]["pv_sst_share"] = {"lsa/pia": {b: s + rng.normal(0, 0.01) for b, s in zip(("theta", "ab"), share)}}
        out.append({"arms": arms})
    return out


def test_everything_holds() -> None:
    v = p25.analyse(seeds())["verdict"]
    assert (v["T1"], v["T2"], v["T6"]) == ("matched", "present", "same signs")
    assert set(v["T4"].values()) == {"holds"} and set(v["T4"]) == set(p25.EFFECTS)
    assert set(v["T3"].values()) == set(v["T5"].values()) == {"within the limit"}


def test_an_effect_that_vanishes_at_the_small_step_is_not_shown() -> None:
    v = p25.analyse(seeds(fine_effect=0.0))["verdict"]
    assert set(v["T4"].values()) == {"not shown"} and set(v["T5"].values()) == {"differs"}


def test_effects_are_read_at_the_small_step_and_not_at_the_large_one() -> None:
    v = p25.analyse(seeds(effect=0.0, fine_effect=-0.5))["verdict"]
    assert set(v["T4"].values()) == {"holds"} and set(v["T5"].values()) == {"differs"}


def test_a_positive_effect_does_not_hold() -> None:
    assert set(p25.analyse(seeds(effect=0.3))["verdict"]["T4"].values()) == {"not shown"}


def test_lost_gradient_rates_and_signs() -> None:
    out = p25.analyse(seeds(fine_base=-0.5, fine_rate=0.85, share=(0.3, 0.2)))
    v = out["verdict"]
    assert (v["T1"], v["T2"], v["T3"]["r_gm40"], v["T6"]) == ("not matched", "not shown", "differs", "not shown")
    assert v["T3"]["r_ab"] == "within the limit"
    assert set(out["rates_off_by_more_than_10_percent"]["base"]) == set(GROUPS)


def test_one_operator_alone_is_not_enough() -> None:
    runs = copy.deepcopy(seeds())
    for r in runs:
        r["arms"]["mouse@0.05"]["scores"]["point"]["r_gm40"] = r["arms"]["base@0.05"]["scores"]["point"]["r_gm40"]
    v = p25.analyse(runs)["verdict"]["T4"]
    assert v.pop("mouse") == "not shown" and set(v.values()) == {"holds"}


@pytest.mark.parametrize("lo,hi,lo90,hi90,said", [(-0.2, 0.2, -0.15, 0.15, "not settled"), (0.01, 0.05, 0.02, 0.04, "within the limit and differs"), (0.2, 0.4, 0.25, 0.35, "differs")])
def test_step_reading(lo, hi, lo90, hi90, said) -> None:
    x = {"lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90}
    assert p25.step_reading(x, x) == said


def test_calibration_equals_the_one_of_p5_at_its_step() -> None:
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive

    base = p25.p24.build_base(1)[0]
    old, new = calibrate_rate_matched_drive(base, n_iters=2), p25.calibrate(base, 0.2, 2)
    assert set(old) == set(new)
    for k, v in old.items():
        assert new[k] == pytest.approx(v, rel=1e-9), k


@pytest.mark.parametrize("dt", p25.STEPS)
def test_one_cell_keeps_its_times_at_both_steps(dt) -> None:
    """Refractory time, passive decay and spike threshold of the engine do not depend on the step."""
    import jax.numpy as jnp
    from jaxfne import emitters_adex as ea

    p = ea.make_adex_params(["E", "PV"])
    v = w = jnp.zeros(2)
    state, held = (v + 100.0, w, w), 0
    state, spk = ea.adex_step(state, w, p, dt)
    assert bool(spk.all())
    while float(state[2].max()) > 0:
        state, spk = ea.adex_step(state, w, p, dt)
        held += 1
    assert held * dt == pytest.approx(5.0)
    pv = (jnp.full(2, -60.0), w, w)
    for _ in range(int(round(20.0 / dt))):
        pv, _ = ea.adex_step(pv, w, p, dt)
    assert float(pv[0][1]) + 65.0 == pytest.approx(5.0 * np.exp(-1.0), rel=0.02)
    below, at = (ea.adex_step((jnp.array([-40.0 + d, -47.5 + d]), w, w), jnp.zeros(2), p, 1e-9)[1] for d in (-0.01, 0.01))
    assert not below.any() and at.all()


def test_code_digest_covers_the_reused_modules(monkeypatch) -> None:
    old = p25.code_sha256()
    monkeypatch.delitem(sys.modules, "run_lansa_p22_corrected_circuit")
    assert p25.code_sha256() != old
