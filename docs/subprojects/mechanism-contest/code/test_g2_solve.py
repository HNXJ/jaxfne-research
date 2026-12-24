"""The verdict and the solver on made-up statistics with a known answer."""
import g2_run as r
import g2_solve as s
import numpy as np
import pytest
from circuits import MECHANISMS

K = len(MECHANISMS)
GOOD, BAD = dict(share=.1), dict(share=.4)
Y = np.repeat(np.arange(1, K), 40)


def probs(said):
    return np.eye(K)[said] * .9 + .1 / K


def verdict(p, alarm=GOOD, scrambled=GOOD, sham=GOOD):
    return s.verdict(p, Y, alarm, scrambled, sham)["verdict"]


def test_verdicts():
    small = "provisional: smaller list, needs the confirmation set"
    assert verdict(probs(Y)) == "pass"
    assert verdict(probs(Y), alarm=BAD) == "fail"
    assert verdict(probs(Y), scrambled=BAD) == "fail"
    assert verdict(probs(Y), sham=BAD) == "fail"
    assert verdict(probs(np.random.default_rng(0).integers(0, K, Y.size))) == "fail"
    lost = np.where(Y == 7, 0, Y)  # one mechanism looks like no change: removed, not merged
    v = s.verdict(probs(lost), Y, GOOD, GOOD, GOOD)
    assert v["verdict"] == small and not v["groups"]["delay_ms"]["kept"] and v["C1"] and not v["C2"]
    swapped = np.where(Y == 7, 6, Y)  # one looks like another mechanism: merged
    v = s.verdict(probs(swapped), Y, GOOD, GOOD, GOOD)
    assert v["verdict"] == small and v["groups"]["delay_ms+tau_i_ms"]["share"] == 1
    assert v["kept_groups_best_constant"] == round(2 / 7, 4)
    assert verdict(probs(np.where(Y >= 5, 0, Y))) == "fail"  # four mechanisms left
    said = Y.copy()  # six mechanisms at 45 %, the rest called "delay", itself called "none": must not be masked to 100 %
    for i in range(1, 7):
        said[np.flatnonzero(Y == i)[18:]] = 7
    said[Y == 7] = 0
    v = s.verdict(probs(said), Y, GOOD, GOOD, GOOD)
    assert v["verdict"] == "fail" and v["kept_groups_accuracy"]["share"] == .45


def test_merging():
    said = Y.copy()
    k = np.flatnonzero(Y == 5)
    said[k[:20]], said[k[20:]] = 0, 6  # tie between "no change" and a mechanism: merged
    assert [5, 6] in s.merge_once(probs(said), Y)
    said = np.where(Y == 7, 6, np.where(Y == 6, 5, Y))  # a chain ends at two members
    assert max(map(len, s.merge_once(probs(said), Y))) == 2


def test_only_the_whole_plan_is_scored():
    for which in ("test", "sham"):
        plan = r.make_plan(which)
        y, lf, base = np.array([MECHANISMS.index(m) for m, _ in plan]), np.array([f for _, f in plan]), np.arange(len(plan))
        s.check_complete(which, y, lf, base)
        for bad in ((y[:-2], lf[:-2], base[:-2]), (np.roll(y, 1), lf, base)):
            with pytest.raises(SystemExit):
                s.check_complete(which, *bad)
    y, base = np.tile(np.arange(K), r.TRAIN_BASES), np.repeat(np.arange(r.TRAIN_BASES), K)
    s.check_complete("train", y, None, base)
    with pytest.raises(SystemExit):
        s.check_complete("train", y[:-K], None, base[:-K])


def test_cross_validation_keeps_circuits_apart():
    """Statistics that only identify the circuit must not help, and a planted signal must."""
    rng = np.random.default_rng(1)
    base = np.repeat(np.arange(40), K)
    y = np.tile(np.arange(K), 40)
    tag = rng.normal(size=(40, 20))[base] + .01 * rng.normal(size=(320, 20))
    _, _, acc = s.choose(tag, y, base)
    assert max(acc.values()) < .2
    _, _, acc = s.choose(np.c_[tag, 3 * np.eye(K)[y] + rng.normal(size=(320, K))], y, base)
    assert max(acc.values()) > .6


def test_plan():
    plan = r.make_plan("test")
    assert len(plan) == 640
    count = {(m, round(float(np.exp(abs(lf))), 2), int(np.sign(lf))): 0 for m, lf in plan}
    for m, lf in plan:
        count[m, round(float(np.exp(abs(lf))), 2), int(np.sign(lf))] += 1
    assert count.pop(("none", 1.0, 0)) == 80 and set(count.values()) == {20} and len(count) == 28
    runs, pairs = r.make_batch("test", 0)
    for i, j, m, lf, _ in pairs:
        diff = [k for k in runs[i] if runs[i][k] != runs[j][k]]
        assert diff == ([] if m == "none" else [m])
    assert len(r.make_plan("sham")) == 280
    runs, pairs = r.make_batch("sham", 0)
    assert all(runs[i] == runs[j] and m != "none" for i, j, m, _, _ in pairs)
    seeds = {q["wiring_seed"] for w in ("dev", "train", "test", "sham") for b in range(3) for q in r.make_batch(w, b)[0]}
    assert len(seeds) == 3 * 5 + 3 * 5 + 2 * 3 * 22


def test_labels_survive_saving(tmp_path):
    np.savez(tmp_path / "train_0000.npz", names=np.array(["a"]), X=np.arange(K)[:, None], mechanism=np.array(MECHANISMS), log_factor=np.zeros(K), base=np.zeros(K))
    assert np.array_equal(s.load(tmp_path, "train")[2], np.arange(K))
