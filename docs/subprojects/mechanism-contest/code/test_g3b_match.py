"""Checks of the adjusted background input. Run: PYTHONPATH=<jaxfne clone> python -m pytest -q test_g3b_match.py"""
import inspect

import circuits as c
import g3b_match as m
import numpy as np
import pytest
from g2_run import BASE

P = dict(BASE, wiring_seed=4)


def test_the_input_of_inhibitory_cells_is_its_own_and_defaults_to_the_shared_one():
    rest = [(0, 0)] * 8
    same, given, more = (c.run_batch([q], rest, 3) for q in (P, dict(P, ext_i_hz=P["ext_hz"]), dict(P, ext_i_hz=2.0 * P["ext_hz"])))
    assert np.array_equal(same, given)
    free = dict(P, w_ee=0.0, w_ei=0.0, w_ie=0.0, w_ii=0.0)
    x, y = (c.run_batch([q], rest, 3)[0] for q in (free, dict(free, ext_i_hz=2.0 * P["ext_hz"])))
    assert y[..., c.OBS_E:].sum() > 1.3 * x[..., c.OBS_E:].sum()  # the inhibitory cells fire more
    assert np.array_equal(x[..., :c.OBS_E], y[..., :c.OBS_E])  # and, unconnected, the excitatory ones the same
    assert not np.array_equal(same, more)


def stand_in(gain, seen=None):
    """Log rates that depend on the log inputs through a known, slightly curved map; no simulation."""
    def rates(circuits, seconds, noise_seed):
        if seen is not None:
            seen.append(noise_seed)
        u = np.log([[p["ext_hz"], p["ext_i_hz"]] for p in circuits]) - np.log(BASE["ext_hz"])
        return u @ np.asarray(gain).T + 0.1 * u ** 2
    return rates


GAIN = [[2.96, -1.48], [1.28, -0.03]]  # about that of one circuit


def test_the_adjustment_meets_its_targets_with_new_noise_in_every_run(monkeypatch):
    seen = []
    monkeypatch.setattr(m, "log_rates", stand_in(GAIN, seen))
    start = [dict(P, ext_i_hz=P["ext_hz"]) for _ in range(5)]
    target = np.random.default_rng(0).uniform(-.2, .2, (5, 2))
    done, trace = m.adjust(start, target, np.array(GAIN), noise_seeds=range(100, 100 + m.STEPS + 1))
    assert np.abs(trace[-1] - target).max() < 0.005
    assert len(trace) == m.STEPS + 1 and len(set(seen)) == len(seen) == m.STEPS + 1
    assert [p["ext_hz"] for p in start] == [P["ext_hz"]] * 5  # the input list is not changed
    assert all(p["ext_hz"] != P["ext_hz"] for p in done)


def test_a_circuit_three_times_as_steep_as_expected_still_settles(monkeypatch):
    """As with strong excitation between excitatory cells, where full steps swung from side to side in the first stage 1."""
    monkeypatch.setattr(m, "log_rates", stand_in(3 * np.array(GAIN)))
    target = np.array([[.1, -.05], [-.2, .1]])
    _, trace = m.adjust([dict(P, ext_i_hz=P["ext_hz"])] * 2, target, np.array(GAIN), noise_seeds=range(m.STEPS + 1))
    assert np.abs(trace[-1] - target).max() < 0.02


def test_every_pair_takes_every_step_even_when_it_starts_on_target(monkeypatch):
    calls = []
    monkeypatch.setattr(m, "log_rates", lambda circuits, seconds, noise_seed: calls.append(len(circuits)) or np.zeros((len(circuits), 2)))
    m.adjust([dict(P, ext_i_hz=P["ext_hz"])] * 3, np.zeros((3, 2)), np.array(GAIN), noise_seeds=range(m.STEPS + 1))
    assert calls == [3] * (m.STEPS + 1)


def test_a_step_is_limited(monkeypatch):
    monkeypatch.setattr(m, "log_rates", lambda circuits, seconds, noise_seed: np.full((len(circuits), 2), -9.0))
    done, _ = m.adjust([dict(P, ext_i_hz=P["ext_hz"])], np.zeros((1, 2)), np.array(GAIN), noise_seeds=range(m.STEPS + 1))
    moved = np.abs(np.log([done[0]["ext_hz"], done[0]["ext_i_hz"]]) - np.log(P["ext_hz"]))
    assert moved.max() <= m.STEPS * m.MAX_STEP + 1e-9


def test_the_adjustment_is_not_told_the_answer():
    """It takes circuits, targets, a matrix and seeds; and a circuit holds parameters only."""
    assert list(inspect.signature(m.adjust).parameters) == ["circuits", "target", "jacobian", "noise_seeds"]
    runs, plan = m.feasibility_plan(np.random.default_rng(1), 2)
    assert set(runs[0]) == set(c.PARAMS) | {"wiring_seed", "ext_i_hz"} and all(set(r) == set(runs[0]) for r in runs)
    assert len(plan) == 26 and sum(p["answer"] == "none" for p in plan) == 2
    assert sorted(np.sign(p["log_factor"]) for p in plan if p["answer"] == "w_ee") == [-1, -1, 1, 1]


def test_drops_follow_the_error_and_the_range_of_the_inputs():
    a = [dict(P, ext_i_hz=P["ext_hz"])] * 3
    b = [dict(P, ext_i_hz=P["ext_hz"]), dict(P, ext_i_hz=P["ext_hz"]), dict(P, ext_i_hz=3 * P["ext_hz"])]
    error = np.array([[.01, .02], [.06, .0], [.0, .0]])
    assert m.dropped(a, b, error).tolist() == [False, True, True]


def test_the_jacobian_of_a_known_map_is_found(monkeypatch):
    monkeypatch.setattr(m, "log_rates", stand_in(GAIN))
    j = m.jacobians([dict(P, ext_i_hz=P["ext_hz"])] * 2, noise_seed=1)
    assert j.shape == (2, 2, 2) and j[0] == pytest.approx(np.array(GAIN), abs=1e-6)
