"""Checks of the solvers and criteria of G3B_SPEC.md. Run: PYTHONPATH=<jaxfne clone> python -m pytest -q test_g3b_solve.py"""
import json

import features as f
import g3b_run as r
import g3b_solve as s
import numpy as np
import pytest

NAMES = f.pair_features(*np.random.default_rng(0).poisson(.02, (2, 88, 250, 125)), 40)[0]


def made_up(which, rng, leak=0.0, signal=0.0, drop=()):
    """Pairs of the real plan with random statistics; the answer shifts a resting rate (leak) or a correlation (signal)."""
    plan = [(g, m, lf) for g, x in enumerate(r.make_plan(which)) for m, lf in x]
    y = np.array([r.ANSWERS.index(m) for _, m, _ in plan])
    X = rng.normal(size=(len(y), len(NAMES)))
    names = list(NAMES)
    code = np.random.default_rng(1).normal(size=(7, 4)) * 2
    code[0] = 0
    X[:, names.index("D:rate_E")] += leak * code[y, 0]
    X[:, names.index("D:rate_I")] += leak * code[y, 1]
    for k, n in enumerate(("D:cv_E", "D:cv_I", "D:cross_0", "D:fano50_E")):
        X[:, names.index(n)] += signal * code[y, k] * np.sign([lf for *_, lf in plan])
    gone = np.isin(np.arange(len(y)), drop)
    return dict(answer=np.array([m for _, m, _ in plan]), log_factor=np.array([lf for *_, lf in plan]), base=np.array([g for g, *_ in plan]),
                offset=rng.uniform(-.1, .1, (len(y), 2)), dropped=gone, input_change=rng.normal(size=(len(y), 2)), X=X, y=y)


def test_the_statistics_of_every_solver():
    kept = {w: [str(n) for n in np.array(NAMES)[s.columns(NAMES, w)]] for w in "RVF"}
    assert kept["R"] == ["A:rate_E", "A:rate_I", "D:rate_E", "D:rate_I"]
    assert set(kept["R"]) < set(kept["V"]) and len(kept["V"]) == 116 and len(kept["F"]) == len(NAMES)
    assert not any(x in n for n in kept["V"] for x in ("fano", "cv", "psd", "auto", "cross", "sync", "spread", "slope", "offset"))


def test_resting_rates_that_give_the_answer_away_are_found_and_random_ones_are_not():
    c = s.columns(NAMES, "R")
    hits = {}
    for leak in (0.0, 1.0):
        d = made_up("train", np.random.default_rng(2), leak=leak)
        hits[leak] = s.share(s.held_out(d["X"][:, c], d["y"], d["log_factor"], d["base"]))
    assert hits[0.0]["hi"] < .19 and hits[1.0]["lo"] > .30


def test_drops_are_counted_by_answer():
    d = made_up("test", np.random.default_rng(3))
    d["dropped"] = (d["answer"] == "w_ee") & (np.cumsum(d["answer"] == "w_ee") <= 9)
    got = s.drops(d)
    assert got["all"]["k"] == 9 and got["by_answer"]["w_ee"] == s.share(np.arange(80) < 9) and got["by_answer"]["none"]["k"] == 0


def test_drops_and_accepted_shifts_are_reported_by_answer_and_size():
    d = made_up("test", np.random.default_rng(3))
    on = np.flatnonzero((d["answer"] == "w_ee") & (np.abs(d["log_factor"]) > .3))
    d["offset"][on], d["dropped"][on[:5]] = [.2, -.1], True
    d["offset"][on[:5]] = 9  # shifts of dropped pairs do not count
    t = {(x["answer"], x["size"]): x for x in s.drops(d)["by_answer_and_size"]}
    assert len(t) == 13 and sum(x["pairs"] for x in t.values()) == 600 and t["none", "none"]["pairs"] == 120
    assert t["w_ee", "1.4"] == dict(answer="w_ee", size="1.4", pairs=40, dropped=5, mean_d_E_I=[.2, -.1], sd_d_E_I=[0, 0])
    assert t["w_ee", "1.2"]["dropped"] == 0
    train = s.drops(made_up("train", np.random.default_rng(3)))["by_answer_and_size"]
    assert len(train) == 13 and sum(x["pairs"] for x in train) == 1120


def passing():
    good, none = dict(share=.02, hi=.05, lo=.0), dict(share=.0, hi=.02, lo=.0)
    drops = dict(all=good, by_answer={m: none for m in r.ANSWERS})
    return dict(drops=dict(train=drops, test=drops), R_train_held_out=dict(share=.14, hi=.16, lo=.12), R_unadjusted=dict(share=.6, hi=.65, lo=.55),
                test=dict(F={"1.4": dict(share=.5, lo=.44, hi=.56), "false_alarm": dict(share=.1, lo=.05, hi=.17)}))


@pytest.mark.parametrize("change, failed", [
    (lambda o: None, []),
    (lambda o: o["drops"]["test"].update(all=dict(share=.051)), ["H1"]),
    (lambda o: o["drops"]["train"]["by_answer"].update(w_ee=dict(share=.11)), ["H1"]),
    (lambda o: o["R_train_held_out"].update(hi=.19), ["H2"]),
    (lambda o: o["R_unadjusted"].update(share=.40), ["H2"]),
    (lambda o: o["test"]["F"]["1.4"].update(lo=.40), ["H3"]),
    (lambda o: o["test"]["F"]["false_alarm"].update(hi=.25), ["H4"]),
])
def test_every_criterion_can_fail(change, failed):
    o = json.loads(json.dumps(passing()))
    change(o)
    out = s.verdict(o)
    assert [h for h in ("H1", "H2", "H3", "H4") if not out[h]] == failed and out["verdict"] == ("no conclusion" if "H1" in failed else "fail" if failed else "pass")


def test_the_whole_scoring_and_that_it_runs_once(tmp_path, monkeypatch):
    data = {"train": made_up("train", np.random.default_rng(4), signal=1.0, drop=(3,)), "test": made_up("test", np.random.default_rng(5), signal=1.0)}
    monkeypatch.setattr(s, "read", lambda folder, which: (NAMES, data[which]))
    old = made_up("train", np.random.default_rng(6), leak=1.0)
    monkeypatch.setattr(s, "load", lambda folder, which: (NAMES, old["X"], old["y"], old["log_factor"], old["base"]))
    monkeypatch.setattr("sys.argv", ["g3b_solve.py", str(tmp_path), str(tmp_path), "--out", str(tmp_path / "o.json")])
    s.main()
    out = json.loads((tmp_path / "o.json").read_text())
    assert out["R_train_held_out"]["n"] == 1120 - 7  # the circuit with a dropped pair is left out whole
    assert out["H2"] and out["test"]["F"]["1.4"]["share"] > out["test"]["R"]["1.4"]["share"] + .2
    assert max(out["inputs_from_F_r2"]) < .1  # the made-up inputs are not in the statistics
    assert out["test"]["F_minus_V"]["1.4"] == round(out["test"]["F"]["1.4"]["share"] - out["test"]["V"]["1.4"]["share"], 4)
    assert "g3b_solve.py" in out["versions"]["code"]
    with pytest.raises(SystemExit, match="scored already"):
        s.main()
