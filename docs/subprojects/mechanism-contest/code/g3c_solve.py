"""Solvers and criteria of G3C_SPEC.md, the second attempt at the harder tasks.

    python g3c_solve.py rule DATA_DIR      # training pairs only: penalty and rule for "none", results/g3c_rule.json
    python g3c_solve.py score DATA_DIR     # scores the new test set once, results/g3c.json

DATA_DIR holds the pairs of G3B (train_*, test_*), which are all training pairs now, and the new ones (test2_*).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
from g2_solve import brier, provenance, share
from g3b_false_alarms import with_threshold
from g3b_run import ANSWERS
from g3b_solve import columns, drops, read
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = len(ANSWERS)
SOLVERS = ("R", "V", "F", "X")
ALPHAS = (.1, .3, 1.0, 3.0, 10.0)
STARTS = 5  # networks per solver, their probabilities are averaged
MAX_ITER = 2000
THRESHOLDS = tuple(np.arange(1, 11) / 20)  # 0.05 to 0.5
FALSE_ALARMS = .10  # target on the training pairs; H4 fails at 21 of 120 (0.175)
JOBS = 6
RESULTS = Path(__file__).resolve().parents[1] / "results"


def pool(folder):
    """All accepted pairs of G3B. The circuits of its test set get ids of their own."""
    names, a = read(folder, "train")
    names_b, b = read(folder, "test")
    if not np.array_equal(names, names_b):
        raise SystemExit("the data sets have different statistics")
    b = dict(b, base=b["base"] + 1000)
    d = {k: np.concatenate([a[k], b[k]]) for k in a}
    d["first"] = np.arange(len(d["y"])) < len(a["y"])  # pairs with sizes spread from 1.1 to 1.45
    ok = ~d["dropped"]
    return names, {k: v[ok] for k, v in d.items()}


def inputs(names, d, solver):
    X = d["X"][:, columns(names, "R" if solver == "X" else solver)]
    return np.c_[X, d["input_change"]] if solver == "X" else X


def one(alpha, start, X, y, lf, Xt):
    """Probabilities of the answers from one network, and whether it converged. Up and down are separate classes in training."""
    t = np.where(y == 0, 0, 2 * y - (lf > 0))
    model = make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=alpha, max_iter=MAX_ITER, random_state=start))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # counted through n_iter_
        model.fit(X, t)
    p = np.zeros((len(Xt), K))
    for c, q in zip(model[-1].classes_, model.predict_proba(Xt).T):
        p[:, (c + 1) // 2] += q
    return p, model[-1].n_iter_ < MAX_ITER


def held_out(X, y, lf, base):
    """Per penalty, the probabilities of every pair from networks that saw no pair of its circuit."""
    folds = list(GroupKFold(5).split(X, y, base))
    jobs = [(alpha, f, s) for alpha in ALPHAS for f in range(5) for s in range(STARTS)]
    got = Parallel(n_jobs=JOBS)(delayed(one)(alpha, s, X[folds[f][0]], y[folds[f][0]], lf[folds[f][0]], X[folds[f][1]]) for alpha, f, s in jobs)
    p = {alpha: np.zeros((len(y), K)) for alpha in ALPHAS}
    for (alpha, f, _), (q, _) in zip(jobs, got):
        p[alpha][folds[f][1]] += q / STARTS
    return p, sum(c for _, c in got), len(got)


def threshold(p, y):
    """The largest threshold with at most FALSE_ALARMS among the unchanged pairs; the smallest one if there is none."""
    fits = [t for t in THRESHOLDS if (with_threshold(p[y == 0], t) != 0).mean() <= FALSE_ALARMS]
    return float(max(fits, default=min(THRESHOLDS)))


def make_rule(names, d):
    y, lf, size = d["y"], d["log_factor"], np.exp(np.abs(d["log_factor"])).round(6)
    out = dict(pairs=len(y), circuits=len(set(d["base"].tolist())), solvers={})
    for solver in SOLVERS:
        p, converged, fits = held_out(inputs(names, d, solver), y, lf, d["base"])
        loss = {a: float(-np.log(np.maximum(q[np.arange(len(y)), y], 1e-9)).mean()) for a, q in p.items()}
        alpha = min(loss, key=loss.get)
        t = threshold(p[alpha], y)
        answer = with_threshold(p[alpha], t)
        got = dict(alpha=alpha, threshold=t, log_loss=loss, converged=f"{converged} of {fits}", false_alarm=share(answer[y == 0] != 0),
                   false_alarm_by_threshold={f"{u:.2f}": share(with_threshold(p[alpha][y == 0], u) != 0)["share"] for u in THRESHOLDS})
        for name, on in (("spread_1.1-1.25", d["first"] & (size < 1.25)), ("spread_1.25-1.45", d["first"] & (size >= 1.25)),
                         ("1.2", ~d["first"] & (size == 1.2)), ("1.4", ~d["first"] & (size == 1.4))):
            on = on & (y > 0)
            got[name] = share(answer[on] == y[on])
        out["solvers"][solver] = got
    f = out["solvers"]["F"]
    out["go"] = f["false_alarm"]["share"] <= FALSE_ALARMS and f["spread_1.25-1.45"]["lo"] > .40  # else nothing is simulated
    return out


def forced(p):
    """The most probable mechanism, "none" not allowed. The rule for "none" would hide what the resting rates give away."""
    return 1 + p[:, 1:].argmax(1)


def verdict(out):
    d, f = out["drops"], out["test"]["F"]
    out["H1"] = d["all"]["share"] <= .05 and all(v["share"] <= .10 for v in d["by_answer"].values())
    out["H2"] = out["test"]["R"]["changed_forced"]["lo"] <= 1 / 6
    out["H3"] = f["1.4"]["lo"] > .40
    out["H4"] = f["false_alarm"]["hi"] < .25
    out["verdict"] = "no conclusion" if not (out["H1"] and out["H2"]) else "pass" if out["H3"] and out["H4"] else "fail"
    return out


def score(names, d, te, rule):
    ok = ~te["dropped"]
    y, size = te["y"][ok], np.exp(np.abs(te["log_factor"][ok])).round(2)
    out = dict(drops=drops(te), test={})
    for solver in SOLVERS:
        alpha, t = rule["solvers"][solver]["alpha"], rule["solvers"][solver]["threshold"]
        X, Xt = inputs(names, d, solver), inputs(names, te, solver)[ok]
        got = Parallel(n_jobs=JOBS)(delayed(one)(alpha, s, X, d["y"], d["log_factor"], Xt) for s in range(STARTS))
        each = [q for q, _ in got]
        p = np.mean(each, 0)
        answer = with_threshold(p, t)
        hit = answer == y
        res = dict(alpha=alpha, threshold=t, converged=f"{sum(c for _, c in got)} of {STARTS}", false_alarm=share(~hit[y == 0]),
                   false_alarm_as={m: int((answer[y == 0] == i).sum()) for i, m in enumerate(ANSWERS) if i}, changed=share(hit[y > 0]),
                   changed_forced=share((forced(p) == y)[y > 0]),
                   false_alarm_of_single_networks=[int((with_threshold(q, t)[y == 0] != 0).sum()) for q in each],
                   false_alarm_without_rule=share(p.argmax(1)[y == 0] != 0))
        for s in (1.2, 1.4):
            on = size == s
            res[str(s)] = share(hit[on])
            res[f"called_none_{s}"] = share(answer[on] == 0)
            res[f"recall_{s}"] = {m: share(hit[on & (y == i)]) for i, m in enumerate(ANSWERS) if i}
            res[f"brier_{s}"] = round(float(brier(p[on], y[on]).mean()), 4)
        out["test"][solver] = res
    at = [list(names).index(f"{k}:sync5_E") for k in "AD"]
    sync = np.exp(te["X"][ok][:, at].sum(1)) > 5
    out["strongly_synchronous_in_B"] = {f"{m} {s}": int((sync & (y == i) & (size == s)).sum())
                                        for i, m in enumerate(ANSWERS) for s in (1.0, 1.2, 1.4) if (s == 1.0) == (i == 0)}
    out["test"]["F_minus_V"] = {s: round(out["test"]["F"][s]["share"] - out["test"]["V"][s]["share"], 4) for s in ("1.2", "1.4")}
    model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))).fit(d["X"], d["input_change"])
    u = te["input_change"][ok]
    out["inputs_from_F_r2"] = (1 - ((model.predict(te["X"][ok]) - u) ** 2).sum(0) / ((u - u.mean(0)) ** 2).sum(0)).round(3).tolist()
    return out


def committed(path):
    """True if the file is in the last commit as it is on disk."""
    git = ["git", "-C", str(path.parent)]
    return subprocess.run([*git, "cat-file", "-e", f"HEAD:./{path.name}"], capture_output=True).returncode == 0 and \
        subprocess.run([*git, "diff", "--quiet", "HEAD", "--", path.name]).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rule", "score"])
    ap.add_argument("data", type=Path)
    a = ap.parse_args()
    rule_path = RESULTS / "g3c_rule.json"
    path = rule_path if a.what == "rule" else RESULTS / "g3c.json"
    if path.exists():
        raise SystemExit("the result exists already")
    names, d = pool(a.data)
    if a.what == "rule":
        if list(a.data.glob("test2_*")):
            raise SystemExit("the rule has to be fixed before the new pairs exist")
        out = make_rule(names, d)
    else:
        names_t, te = read(a.data, "test2")
        if not np.array_equal(names, names_t):
            raise SystemExit("the data sets have different statistics")
        if not committed(rule_path):
            raise SystemExit("the rule is not committed")
        rule = json.loads(rule_path.read_text())
        if not rule["go"]:
            raise SystemExit("the rule did not work on the training pairs")
        out = verdict(score(names, d, te, rule))
    text = json.dumps(dict(out, versions=provenance()), indent=1) + "\n"
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
