"""OM-SPK-1 circuit: the plant and measure agree with the protocol, no label leaks in, stop rules fire."""
from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_omission_spk1 as runner  # noqa: E402
from jomission.omission import spiking_v1 as m  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

P, C, ARMS = op.OmissionProtocol(), m.SpikingConfig(), list(m.ARMS)


@cache
def run(trials: tuple[tuple[str, str], ...], plastic: bool) -> dict[str, np.ndarray]:
    return m.run_trials(P, C, list(trials), [plastic] * len(trials), wiring_seed=0, arms=ARMS)[1]


def test_untrained_impulse_equals_the_protocol_plant() -> None:
    out = run((("AAAO", "AAAA"),), False)
    want = op.omission_impulse(P, op.simulate_plant(P, op.trial_force(P, "AAAO"))["u"])
    for arm in ("cue_and_force", "force_only", "cue_and_force_no_memory"):
        assert out["E"][ARMS.index(arm), 0] == pytest.approx(want, abs=2e-3)
    assert np.abs(out["E"][ARMS.index("cue_only"), 0]).max() < 1e-6
    assert (out["W_norm"] == 0).all()


def test_the_context_label_never_reaches_the_circuit() -> None:
    a, b = run((("AAAO", "AAAA"),), False), run((("AAAO", "AAAB"),), False)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_training_reduces_the_error_only_where_there_is_a_force() -> None:
    out = run((("AAAA", "AAAA"),) * 6, True)
    for arm in ("cue_and_force", "force_only"):
        r = out["err2"][ARMS.index(arm)] / out["force2"][ARMS.index(arm)]
        assert r[-1] < 0.7 * r[0]
    assert (out["W_norm"][ARMS.index("cue_only")] < 1e-6).all()
    assert (out["ctx_slot4"][ARMS.index("cue_and_force_no_memory")] == 0).all()
    assert (out["rate_e_hz"] > 0.5).all() and (out["rate_e_hz"] < 30).all()


def synthetic(d: float) -> dict:
    trials, _, phase = m.session(P, 8018)
    n = len(trials)
    rng = np.random.default_rng(1)
    out = {k: np.full((len(ARMS), n), v) for k, v in (
        ("sat_slot4", 0.0), ("rate_e_hz", 8.0), ("rate_pv_hz", 30.0), ("err2", 0.1), ("force2", 1.0),
        ("ctx_slot4", 0.0), ("max_abs_x", 0.2), ("W_norm", 1.0))}
    ctx_a = np.array([t[1] == "AAAA" for t in trials])
    out["E"] = rng.normal(0, 0.01, (len(ARMS), n, 2)) + d * np.stack([ctx_a, ~ctx_a], axis=1)
    return m.summarise(P, C, 8018, trials, phase, ARMS, out)["arms"]


def test_contrasts_and_leak_rule_on_planted_values() -> None:
    planted, null = synthetic(0.3), synthetic(0.0)
    assert planted["force_only"]["d_A"] == pytest.approx(0.3, abs=0.02)
    assert planted["force_only"]["d_B"] == pytest.approx(0.3, abs=0.02)
    assert planted["force_only"]["n_omitted_per_context"] == [12, 12]
    assert planted["force_only"]["stop"] == []
    assert planted["cue_and_force_no_memory"]["stop"] == ["S4 context difference without memory"]
    assert abs(null["force_only"]["d_A"]) < 0.02
    assert null["cue_and_force_no_memory"]["stop"] == []


@pytest.mark.parametrize("change, rule", [
    ({"finite": False}, "S1"), ({"rate_e_hz": [0.1, 5.0]}, "S2"), ({"rate_pv_hz": [20.0, 90.0]}, "S2"),
    ({"sat_slot4_mean": 0.06}, "S3"), ({"intact_residual_by_block": [0.9] * 13}, "S5"), ({"W_norm_end": 1.1}, "S6"),
])
def test_every_other_stop_rule_fires(change: dict, rule: str) -> None:
    r = synthetic(0.0)["force_only"] | change
    assert [h[:2] for h in m.stop_rules("force_only", r)] == [rule]


def test_guards() -> None:
    for seed in (0, 2026, 8017, 8026):
        with pytest.raises(RuntimeError):
            m.run_seed(seed)
    assert runner.PILOT_SEED == 8018
    with pytest.raises(SystemExit):
        runner.pilot("HEAD")  # not the vlix GPU, or sealed files not committed
