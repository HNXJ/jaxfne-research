"""Why solver F of G3B_SPEC.md calls unchanged pairs changed. Exploratory, written after the verdict; training pairs only.

    python g3b_false_alarms.py DATA_DIR --out RESULT.json

Every circuit is judged by a solver that was not trained on it (five folds), with the penalty that the frozen scoring chose. Two
questions: do false alarms fall with more training circuits, and what does a stricter threshold for "changed" cost?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from g2_solve import share
from g2b_solve import K, fit, predict
from g3b_run import ANSWERS
from g3b_solve import read
from sklearn.model_selection import GroupKFold

ALPHA = 3.0  # chosen for F on the training pairs, results/g3b.json


def held_out(d, circuits):
    """Probabilities for all pairs, from solvers trained on that many circuits of the other folds."""
    p = np.zeros((len(d["y"]), K))
    for f, (a, b) in enumerate(GroupKFold(5).split(d["X"], d["y"], d["base"])):
        chosen = np.random.default_rng([71016, f]).permutation(np.unique(d["base"][a]))[:circuits]  # nested: 40 is part of 80
        a = a[np.isin(d["base"][a], chosen)]
        p[b] = predict(fit(ALPHA, d["X"][a], d["y"][a], d["log_factor"][a]), d["X"][b])
    return p


def with_threshold(p, t):
    """The answer is "none" if its probability is at least t, else the most probable mechanism."""
    return np.where(p[:, 0] >= t, 0, 1 + p[:, 1:].argmax(1))


def summary(answer, y, size):
    out = dict(false_alarm=share(answer[y == 0] != 0))
    for name, on in (("1.1-1.25", size < 1.25), ("1.25-1.45", size >= 1.25)):
        on = on & (y > 0)
        out[name] = dict(named=share(answer[on] == y[on]), called_none=share(answer[on] == 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    _, d = read(a.data, "train")
    ok = ~d["dropped"]
    d = {k: v[ok] for k, v in d.items()}
    y, size, out = d["y"], np.exp(np.abs(d["log_factor"])), dict(by_training_circuits={}, by_threshold={})
    for n in (40, 80, 128):
        p = held_out(d, n)
        out["by_training_circuits"][n] = summary(p.argmax(1), y, size)
    wrong = p[y == 0].argmax(1)
    out["unchanged_pairs_are_called"] = {m: int((wrong == i).sum()) for i, m in enumerate(ANSWERS)}
    for t in (.5, .3, .2, .1, .05):
        out["by_threshold"][t] = summary(with_threshold(p, t), y, size)
    text = json.dumps(out, indent=1) + "\n"
    a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
