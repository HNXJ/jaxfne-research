"""Checks of G3C_SPEC.md. Run: PYTHONPATH=<jaxfne clone> python -m pytest -q test_g3c_solve.py"""
import json

import g3b_run as r
import g3c_solve as s
import numpy as np
import pytest
from test_g3b_solve import NAMES, made_up


def test_the_new_test_set_has_its_own_circuits_noise_and_order():
    old, new = r.make_batch("test", 0), r.make_batch("test2", 0)
    assert len(r.make_plan("test2")) == 600 and r.n_batches("test2") == r.n_batches("test")
    assert sorted(x[0] for x in r.make_plan("test2")) == sorted(x[0] for x in r.make_plan("test"))
    assert [p[1] for p in old[1]] != [p[1] for p in new[1]]
    assert not {p["ext_hz"] for p in old[0]} & {p["ext_hz"] for p in new[0]}
    blocks = {(r.ROOT[w] * 1000 + b) * 20 for w in r.ROOT for b in range(r.n_batches(w))}
    assert len(blocks) == sum(r.n_batches(w) for w in r.ROOT) and max(blocks) + 20 < 2**32


def test_pooled_circuits_are_not_mixed_up_and_dropped_pairs_are_left_out(monkeypatch):
    sets = {"train": made_up("train", np.random.default_rng(0), drop=(3,)), "test": made_up("test", np.random.default_rng(1), drop=(0, 1))}
    monkeypatch.setattr(s, "read", lambda folder, which: (NAMES, sets[which]))
    _, d = s.pool("")
    assert len(d["y"]) == 1720 - 3 and len(set(d["base"].tolist())) == 160 + 598 and d["first"].sum() == 1119
    assert not set(d["base"][d["first"]].tolist()) & set(d["base"][~d["first"]].tolist())


def test_the_threshold_keeps_the_false_alarms_at_the_target():
    p0 = np.linspace(0, 1, 101)  # probability of "none" of unchanged pairs
    p = np.c_[p0, np.repeat((1 - p0)[:, None] / 6, 6, 1)]
    y = np.zeros(101, int)
    assert s.threshold(p, y) == .1  # 10 of 101 lie below 0.10, 15 below 0.15
    assert s.threshold(np.c_[np.zeros(9), np.ones(9), np.zeros((9, 5))], y[:9]) == .05


def passing():
    ok, none = dict(share=.02, lo=0, hi=.05), dict(share=0.0, lo=0, hi=.03)
    return dict(drops=dict(all=ok, by_answer={m: none for m in r.ANSWERS}), test=dict(
        R=dict(changed_forced=dict(lo=.12)), F={"1.4": dict(lo=.8), "false_alarm": dict(hi=.18)}))


@pytest.mark.parametrize("change, failed, word", [
    (lambda o: None, [], "pass"),
    (lambda o: o["drops"]["all"].update(share=.051), ["H1"], "no conclusion"),
    (lambda o: o["drops"]["by_answer"].update(w_ee=dict(share=.11)), ["H1"], "no conclusion"),
    (lambda o: o["test"]["R"]["changed_forced"].update(lo=.17), ["H2"], "no conclusion"),
    (lambda o: o["test"]["F"]["1.4"].update(lo=.40), ["H3"], "fail"),
    (lambda o: o["test"]["F"]["false_alarm"].update(hi=.25), ["H4"], "fail"),
])
def test_every_criterion_can_fail(change, failed, word):
    o = json.loads(json.dumps(passing()))
    change(o)
    out = s.verdict(o)
    assert [h for h in ("H1", "H2", "H3", "H4") if not out[h]] == failed and out["verdict"] == word


def test_no_go_if_the_solver_cannot_keep_the_false_alarms_down(monkeypatch):
    monkeypatch.setattr(s, "read", lambda folder, which: (NAMES, made_up(which, np.random.default_rng(4))))
    for name, value in dict(STARTS=1, ALPHAS=(.1,), JOBS=1, MAX_ITER=60).items():
        monkeypatch.setattr(s, name, value)
    assert not s.make_rule(*s.pool(""))["go"]


def test_rule_and_score_from_end_to_end(tmp_path, monkeypatch):
    sets = {"train": made_up("train", np.random.default_rng(4), signal=6.0), "test": made_up("test", np.random.default_rng(5), signal=6.0),
            "test2": made_up("test2", np.random.default_rng(6), signal=6.0, drop=(7,))}
    monkeypatch.setattr(s, "read", lambda folder, which: (NAMES, sets[which]))
    for name, value in dict(STARTS=2, ALPHAS=(3.0,), JOBS=1, MAX_ITER=60, FALSE_ALARMS=.45).items():
        monkeypatch.setattr(s, name, value)
    monkeypatch.setattr(s, "RESULTS", tmp_path)
    monkeypatch.setattr(s, "committed", lambda path: False)
    rule, result = tmp_path / "g3c_rule.json", tmp_path / "g3c.json"

    def call(*args):
        monkeypatch.setattr("sys.argv", ["g3c_solve.py", *map(str, args)])
        s.main()
    call("rule", tmp_path)
    got = json.loads(rule.read_text())
    assert got["pairs"] == 1720 and got["go"] and got["solvers"]["F"]["false_alarm"]["share"] <= .45  # few statistics are informative here
    with pytest.raises(SystemExit, match="not committed"):
        call("score", tmp_path)
    monkeypatch.setattr(s, "committed", lambda path: True)
    call("score", tmp_path)
    out = json.loads(result.read_text())
    assert out["test"]["F"]["1.4"]["share"] > out["test"]["R"]["1.4"]["share"] + .2 and out["drops"]["all"]["k"] == 1
    assert out["test"]["F"]["threshold"] == got["solvers"]["F"]["threshold"]
    with pytest.raises(SystemExit, match="exists already"):
        call("score", tmp_path)
    result.unlink()
    rule.write_text(json.dumps(dict(got, go=False)))
    with pytest.raises(SystemExit, match="did not work"):
        call("score", tmp_path)
    rule.unlink()
    (tmp_path / "test2_0000.npz").touch()
    with pytest.raises(SystemExit, match="before the new pairs"):
        call("rule", tmp_path)


@pytest.mark.parametrize("leak, holds", [(0.0, True), (0.5, False)])
def test_a_leak_in_the_resting_rates_fails_h2_whatever_the_rule_for_none(monkeypatch, leak, holds):
    sets = {w: made_up(w, np.random.default_rng(i), leak=leak) for i, w in enumerate(("train", "test", "test2"))}
    monkeypatch.setattr(s, "read", lambda folder, which: (NAMES, sets[which]))
    for name, value in dict(STARTS=1, JOBS=1, SOLVERS=("R", "V", "F"), MAX_ITER=60).items():
        monkeypatch.setattr(s, name, value)
    names, d = s.pool("")
    rule = dict(solvers={k: dict(alpha=3.0, threshold=.05) for k in s.SOLVERS})  # the strictest rule
    assert s.verdict(s.score(names, d, sets["test2"], rule))["H2"] == holds


def test_a_rule_counts_only_if_it_is_committed(tmp_path):
    assert s.committed(s.RESULTS / "g3b.json") and not s.committed(s.RESULTS / "no_such_file.json")
