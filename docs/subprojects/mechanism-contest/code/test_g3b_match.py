"""Checks of the adjusted background input. Run: PYTHONPATH=<jaxfne clone> python -m pytest -q test_g3b_match.py"""
import inspect

import circuits as c
import g3b_match as m
import g3b_run as r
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


@pytest.mark.parametrize("steepness", [0.4, 1, 3, 5])
def test_circuits_that_respond_more_or_less_than_expected_settle(monkeypatch, steepness):
    """Strong excitation between excitatory cells makes a circuit steep: with one fixed matrix, two runs of stage 1 swung from side to side."""
    true, rng = stand_in(steepness * np.array(GAIN)), np.random.default_rng(3)
    monkeypatch.setattr(m, "log_rates", lambda *a: true(*a) + rng.normal(0, .01, (len(a[0]), 2)))  # with the noise of a run of 20 s
    target = np.array([[.1, -.05], [-.2, .1]])
    _, trace = m.adjust([dict(P, ext_i_hz=P["ext_hz"])] * 2, target, np.array(GAIN), noise_seeds=range(m.STEPS + 1))
    assert np.abs(trace[-1] - target).max() < 0.045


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
    """It takes circuits, targets, a matrix, seeds and the simulator; and a circuit holds parameters only."""
    assert list(inspect.signature(m.adjust).parameters) == ["circuits", "target", "jacobian", "noise_seeds", "rates"]
    for which in r.ROOT:
        states, _ = r.make_batch(which, 0)
        assert all(set(p) == set(c.PARAMS) | {"wiring_seed", "ext_i_hz"} for p in states)


def test_drops_follow_the_error_and_the_range_of_the_inputs():
    q = dict(P, ext_i_hz=P["ext_hz"])
    b = [q, q, dict(q, ext_i_hz=3 * P["ext_hz"]), q]
    error = np.array([[.01, .02], [.06, .0], [.0, .0], [np.nan, .0]])
    assert m.dropped([q] * 4, b, error).tolist() == [False, True, True, True]


def test_the_plans_have_the_stated_numbers():
    flat = {w: [x for g in r.make_plan(w) for x in g] for w in r.ROOT}
    assert [len(flat[w]) for w in ("stage1", "train", "test")] == [104, 1120, 600]
    assert all(sum(a == m for a, _ in flat["train"]) == 160 for m in r.ANSWERS)
    for m in r.ANSWERS[1:]:
        for size in (1.2, 1.4):
            got = [lf for a, lf in flat["test"] if a == m and abs(abs(lf) - np.log(size)) < 1e-9]
            assert len(got) == 40 and sum(x > 0 for x in got) == 20
    assert sum(a == "none" for a, _ in flat["test"]) == 120


def test_shifts_do_not_depend_on_the_answer_and_noise_seeds_are_never_shared():
    pairs = [p for b in range(r.n_batches("train")) for p in r.make_batch("train", b)[1]]
    shift = np.array([p[3] for p in pairs])
    assert (np.abs(shift) <= r.OFFSET).all()
    for m in r.ANSWERS:  # 160 draws: the mean of a uniform draw has a standard error of 0.046 half widths
        assert (np.abs(shift[[p[1] == m for p in pairs]].mean(0)) < 0.2 * r.OFFSET).all()
    blocks = [(r.ROOT[w] * 1000 + b) * 20 for w in r.ROOT for b in range(r.n_batches(w))]
    assert len(set(blocks)) == len(blocks) and max(blocks) + 20 < 2 ** 32 and min(np.diff(sorted(blocks))) >= 20


def test_a_stopped_run_goes_on_from_its_last_simulation(tmp_path, monkeypatch):
    calls, true = [], stand_in(GAIN)

    def rates(circuits, seconds, noise_seed):
        if len(calls) == 4:
            raise KeyboardInterrupt
        calls.append(noise_seed)
        return true(circuits, seconds, noise_seed)
    monkeypatch.setattr(r, "log_rates", rates)
    with pytest.raises(KeyboardInterrupt):
        r.run("stage1", 0, tmp_path / "a")
    monkeypatch.setattr(r, "log_rates", lambda *a: calls.append(a[2]) or true(*a))
    got = r.run("stage1", 0, tmp_path / "a")
    assert len(calls) == len(set(calls)) == m.STEPS + 2  # nothing was simulated twice
    whole = r.run("stage1", 0, tmp_path / "b")
    assert np.array_equal(got["error"], whole["error"]) and np.array_equal(got["input_change"], whole["input_change"])


def test_kept_rates_of_other_circuits_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "log_rates", stand_in(GAIN))
    q = dict(P, ext_i_hz=P["ext_hz"])
    r.kept(tmp_path)([q], 8, 5)
    with pytest.raises(SystemExit, match="other circuits"):
        r.kept(tmp_path)([dict(q, w_ee=2.0)], 8, 5)


def test_a_batch_runs_through(tmp_path, monkeypatch):
    """The whole path of a training batch, with short stand-ins for the simulations."""
    monkeypatch.setattr(r, "log_rates", stand_in(GAIN))
    monkeypatch.setattr(r, "run_batch", lambda runs, protocol, noise_seed: np.random.default_rng(noise_seed).poisson(
        .01, (len(runs), len(protocol), 250, 125)).astype(np.uint8))
    got = r.run("train", 0, tmp_path)
    assert got["X"].shape == (140, 250) and len(got["names"]) == 250 and not got["dropped"].any()
    assert got["error"].shape == (m.STEPS + 1, 140, 2)
