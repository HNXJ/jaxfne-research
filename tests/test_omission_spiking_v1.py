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
    assert (out["W_norm"] == 0).all() and (out["P"] == 0).all()


def test_the_context_label_never_reaches_the_circuit() -> None:
    a, b = run((("AAAO", "AAAA"),), False), run((("AAAO", "AAAB"),), False)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_training_reduces_the_error_only_where_there_is_a_force() -> None:
    fast = op.replace(C, eta=5.0)  # the sealed rate needs many blocks
    out = m.run_trials(P, fast, [("AAAA", "AAAA")] * 6, [True] * 6, wiring_seed=0, arms=ARMS)[1]
    for arm in ("cue_and_force", "force_only"):
        r = out["err2"][ARMS.index(arm)] / out["force2"][ARMS.index(arm)]
        assert r[-1] < 0.7 * r[0]
    assert (out["W_norm"][ARMS.index("cue_only")] < 1e-6).all()
    assert (out["ctx_slot4"][ARMS.index("cue_and_force_no_memory")] == 0).all()
    assert (out["rate_e_hz"] > 0.5).all() and (out["rate_e_hz"] < 30).all()


def synthetic(d: float, edit=None) -> dict:
    trials, _, phase = m.session(P, 8018)
    n = len(trials)
    rng = np.random.default_rng(1)
    out = {k: np.full((len(ARMS), n), v) for k, v in (
        ("sat_slot4", 0.0), ("rate_e_hz", 8.0), ("rate_pv_hz", 30.0), ("err2", 0.1), ("force2", 1.0), ("err2_slot4", 0.025), ("force2_slot4", 0.25),
        ("peak_e_hz", 20.0), ("peak_pv_hz", 60.0),
        ("ctx_slot4", 0.0), ("max_abs_x", 0.2), ("W_norm", 1.0))}
    ctx_a = np.array([t[1] == "AAAA" for t in trials])
    out["E"] = rng.normal(0, 0.01, (len(ARMS), n, 2)) + d * np.stack([ctx_a, ~ctx_a], axis=1)
    if edit:
        edit(out, np.array(phase), ctx_a)
    out["P"] = out["E"] / 2
    return m.summarise(P, C, 8018, trials, phase, ARMS, out)["arms"]


def test_contrasts_and_leak_rule_on_planted_values() -> None:
    planted, null = synthetic(0.3), synthetic(0.0)
    assert planted["force_only"]["d_A"] == pytest.approx(0.3, abs=0.02)
    assert planted["force_only"]["d_B"] == pytest.approx(0.3, abs=0.02)
    assert planted["force_only"]["n_omitted_per_context"] == [12, 12]
    assert planted["force_only"]["prediction_only"]["d_A"] == pytest.approx(planted["force_only"]["d_A"] / 2)
    assert planted["force_only"]["prediction_only"]["d_B"] == pytest.approx(planted["force_only"]["d_B"] / 2)
    assert planted["force_only"]["stop"] == []
    assert planted["cue_and_force_no_memory"]["stop"] == ["S4 context difference without memory"]
    assert abs(null["force_only"]["d_A"]) < 0.02
    assert null["cue_and_force_no_memory"]["stop"] == []


@pytest.mark.parametrize("change, rule", [
    ({"finite": False}, "S1"), ({"rate_e_hz": [0.1, 5.0]}, "S2"), ({"rate_pv_hz": [20.0, 90.0]}, "S2"),
    ({"sat_slot4_mean": 0.06}, "S3"), ({"W_norm_end": 1.1}, "S6"),
])
def test_every_other_stop_rule_fires(change: dict, rule: str) -> None:
    r = synthetic(0.0)["force_only"] | change
    assert [h[:2] for h in m.stop_rules("force_only", r)] == [rule]


def slot4_never_learned(out: dict, phase: np.ndarray, ctx_a: np.ndarray) -> None:
    out["err2"][:], out["err2_slot4"][:] = 0.25, 0.25


def first_context_forgotten(out: dict, phase: np.ndarray, ctx_a: np.ndarray) -> None:
    out["err2"][:, ctx_a], out["err2_slot4"][:, ctx_a] = 1.0, 0.25


@pytest.mark.parametrize("edit", [slot4_never_learned, first_context_forgotten])
def test_learning_rule_sees_slot_4_and_each_context(edit) -> None:
    arms = synthetic(0.0, edit)
    for arm in ("cue_and_force", "force_only"):
        assert [h[:2] for h in arms[arm]["stop"]] == ["S5"]


@pytest.fixture
def armed(monkeypatch, tmp_path):
    """The runner with every guard but one open. The circuit is stubbed: no test may ever start the session."""
    import jax
    import jaxfne

    def never(*a, **k):
        raise AssertionError("a test reached the circuit through the pilot runner")

    monkeypatch.setattr(runner.m, "run_trials", never)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jaxfne, "__version__", "0.5.19")
    monkeypatch.setattr(runner, "git", lambda *a: "")
    monkeypatch.setattr(runner, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(runner, "START", tmp_path / "start.json")
    monkeypatch.setattr(runner, "START_HOST", tmp_path / "host.json")
    monkeypatch.setenv("OM_SPK1_GO", "abc")
    return monkeypatch, tmp_path


def test_pilot_guards_each_refuse(armed) -> None:
    import jax

    mp, tmp = armed
    with pytest.raises(AssertionError, match="reached the circuit"):  # positive control: all guards open
        runner.pilot("abc")
    assert not (tmp / "start.json").exists() and not (tmp / "host.json").exists()  # the preflight comes before the start record
    with pytest.raises(SystemExit, match="OM_SPK1_GO"):
        runner.pilot("other")
    for name in ("start.json", "out.json", "host.json"):
        (tmp / name).write_text("{}")
        with pytest.raises(SystemExit, match="runs once"):
            runner.pilot("abc")
        (tmp / name).unlink()
    with mp.context() as c:
        c.setattr(runner, "git", lambda *a: "jomission/x.py")
        with pytest.raises(SystemExit, match="sealed files differ"):
            runner.pilot("abc")
    with mp.context() as c:
        c.setattr(jax, "default_backend", lambda: "cpu")
        with pytest.raises(SystemExit, match="GPU"):
            runner.pilot("abc")


def test_pilot_is_locked_by_default(monkeypatch) -> None:
    monkeypatch.delenv("OM_SPK1_GO", raising=False)
    monkeypatch.setattr(runner.m, "run_trials", lambda *a, **k: pytest.fail("reached the circuit"))
    assert runner.PILOT_SEED == 8018
    with pytest.raises(SystemExit, match="OM_SPK1_GO"):
        runner.pilot("HEAD")
