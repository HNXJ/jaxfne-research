"""The verdict program on planted weights. Run: python -m pytest test_verdict.py"""

import numpy as np
import pytest

import stream
import verdict


def planted(rule, order, seed, kind=None, noise=0.03, **state):
    """A run whose weights follow the probability that ``kind`` (default: the rule itself) stores, plus background and noise."""
    seq = stream.sequence(order, seed, verdict.TRIALS)
    n = np.zeros((8, 8))
    np.add.at(n, (seq[:, 0], seq[:, 1]), 1)
    i, j = np.maximum(n.sum(1, keepdims=True), 1), np.maximum(n.sum(0, keepdims=True), 1)
    m = 2 * n / j + 0.7 if (kind or rule) == "target" else 2 * n / i + 0.7 * j / i
    m = m + noise * np.random.default_rng(seed).standard_normal((8, 8))
    good = dict(E=5.4, sd=0.5)
    return dict(rule=rule, order=order, seed=seed, trials=verdict.TRIALS, count=n.tolist(), links=m.tolist(), rest_links=m.tolist(),
                before=dict(E=5.0, sd=2.0), after={**good, **state}, rest=good)


def every(**kw):
    return [planted(r, o, s, **kw) for r in ("target", "source") for o in ("ordered", "permuted") for s in verdict.SEEDS]


def test_each_rule_with_its_own_probability_is_supported():
    out = verdict.verdict(every())
    assert [out[r]["verdict"] for r in ("target", "source")] == ["supported"] * 2


def test_swapped_probabilities_are_refuted():
    runs = [planted(r, o, s, kind=verdict.OTHER[r]) for r in verdict.OTHER for o in ("ordered", "permuted") for s in verdict.SEEDS]
    out = verdict.verdict(runs)
    for r in verdict.OTHER:
        assert out[r]["verdict"] == "refuted"
        assert {"direction", "own probability", "not the other"} <= set(out[r]["networks"][111]["missed"])


def test_an_ordered_stream_that_taught_nothing_is_refuted():
    runs = every()
    for r in runs:
        if r["order"] == "ordered":
            twin = planted(r["rule"], "permuted", r["seed"])
            r["links"] = r["rest_links"] = twin["links"]
    out = verdict.verdict(runs)
    assert all("order" in out[r]["networks"][111]["missed"] and out[r]["verdict"] == "refuted" for r in verdict.OTHER)


@pytest.mark.parametrize("state, miss", [(dict(sd=1.2), "quiet"), (dict(E=9.0), "rate")])
def test_restless_networks_fail(state, miss):
    out = verdict.verdict(every(**state))
    assert all(out[r]["verdict"] == "refuted" and miss in out[r]["networks"][111]["missed"] for r in verdict.OTHER)


def test_a_missing_run_gives_no_verdict():
    assert verdict.verdict(every()[1:])["target"]["verdict"] == "no verdict"


def test_labels():
    assert [verdict.label(k) for k in (0, 1, 2, 3)] == ["supported", "undetermined", "undetermined", "refuted"]
