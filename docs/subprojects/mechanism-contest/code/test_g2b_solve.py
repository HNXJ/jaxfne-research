"""Checks of the second run of gate G2 on made-up statistics with a known answer."""
import hashlib

import g2_run as r
import g2b_solve as b
import numpy as np
from g2_solve import MECHANISMS, check_complete

K = b.K


def planned(which):
    plan = r.make_plan(which)
    return np.array([MECHANISMS.index(m) for m, _ in plan]), np.array([f for _, f in plan])


Y, LF = planned("test2")
SIZE = np.exp(np.abs(LF)).round(2)
YS, _ = planned("sham2")


def probs(said):
    return np.eye(K)[said] * .9 + .1 / K


def verdict(said=Y, scrambled=0 * Y, sham=0 * YS):
    return b.score(probs(said), Y, SIZE, probs(scrambled), probs(sham), YS)


def test_plan():
    assert len(Y) == 600 and (Y == 0).sum() == 120 and len(YS) == 240 and Y.max() == YS.max() == K - 1 == 6
    assert set(np.unique(np.c_[Y, np.round(LF, 6)][Y > 0], axis=0, return_counts=True)[1]) == {20}
    for which in ("test2", "sham2"):
        y, lf = planned(which)
        check_complete(which, y, lf, np.arange(len(y)))
        runs, pairs = r.make_batch(which, 0)
        for i, j, m, _, _ in pairs:
            assert [k for k in runs[i] if runs[i][k] != runs[j][k]] == ([m] if which == "test2" and m != "none" else [])
    seeds = [q["wiring_seed"] for w in ("train", "test", "sham", "test2", "sham2") for n in range(60) for q in r.make_batch(w, n)[0][:1]]
    assert len(set(seeds)) == len(seeds)


def test_first_run_is_unchanged():
    """Hashes of the plans from the code of the first run, commit d5340d3d."""
    for which, want in (("test", "f68f21dc232d5629"), ("sham", "cb13391706e9ff46")):
        plan = repr([(m, round(float(f), 9)) for m, f in r.make_plan(which)])
        assert hashlib.sha256(plan.encode()).hexdigest()[:16] == want


def test_limit_of_false_alarms():
    assert b.share(np.arange(120) < 20)["hi"] < .25 < b.share(np.arange(120) < 21)["hi"]


def test_each_criterion_can_fail():
    assert verdict()["verdict"] == "pass"
    rng = np.random.default_rng(0)
    small = np.where((SIZE == 1.2) & (rng.random(Y.size) < .5), 0, Y)
    v = verdict(small)
    assert not v["B1"] and v["accuracy"]["1.4"]["share"] == 1 and v["verdict"] == "fail"
    v = verdict(np.where((Y == 1) & (SIZE == 1.2), 3, Y))
    assert v["B1"] and not v["B2"] and v["verdict"] == "fail"
    false = Y.copy()
    false[np.flatnonzero(Y == 0)[:22]] = 1  # 22 of 120 is 18 %, upper bound 26 %
    v = verdict(false)
    assert not v["B3"] and v["false_alarm"]["share"] < .19 and v["verdict"] == "fail"
    v = verdict(scrambled=Y)
    assert not v["B4"] and v["verdict"] == "fail"
    v = verdict(sham=YS)
    assert not v["B5"] and v["verdict"] == "fail"


def test_direction_classes_add_up_to_the_mechanism():
    rng = np.random.default_rng(1)
    n = 60
    y = np.repeat(np.arange(K), n)
    lf = np.where(y == 0, 0.0, np.tile([.3, -.3], K * n // 2))
    X = np.zeros((y.size, K))
    X[np.arange(y.size), y] = 4 * np.sign(lf)  # up and down are opposite, so their mean is that of no change
    X += rng.normal(size=X.shape)
    p = b.predict(b.fit(1.0, X, y, lf), X)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == y).mean() > .9
