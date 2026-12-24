"""Solver and criteria of the second run of gate G2 (G2B_SPEC.md): no delay, and up and down as separate classes.

    python g2b_solve.py DATA_DIR --out result.json    # train, then score the test2 and sham2 sets once
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from g2_run import MECHANISMS_2
from g2_solve import MECHANISMS, brier, check_complete, load, provenance, share
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = len(MECHANISMS_2)
assert MECHANISMS[:K] == MECHANISMS_2  # the delay is the last mechanism, so the indices stay the same
ALPHAS = (.1, .3, 1.0, 3.0, 10.0)


def fit(alpha, X, y, lf):
    """Classes: 0 no change, 2k - 1 mechanism k up, 2k mechanism k down."""
    t = np.where(y == 0, 0, 2 * y - (lf > 0))
    return make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=alpha, max_iter=400, random_state=0)).fit(X, t)


def predict(model, X):
    """Probability of each mechanism, up and down added."""
    p = np.zeros((len(X), K))
    for c, q in zip(model[-1].classes_, model.predict_proba(X).T):
        p[:, (c + 1) // 2] += q
    return p


def choose(X, y, lf, base):
    loss = {}
    for alpha in ALPHAS:
        p = np.zeros((len(y), K))
        for a, b in GroupKFold(5).split(X, y, base):
            p[b] = predict(fit(alpha, X[a], y[a], lf[a]), X[b])
        loss[alpha] = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean())
    return min(loss, key=loss.get), loss


def score(q, y, size, scrambled, sham, y_sham):
    """Criteria B1 to B5."""
    hit = q.argmax(1) == y
    out = dict(accuracy={}, recall={}, brier={}, brier_floor={}, confusion={})
    for s in (1.2, 1.4):
        g, k = size == s, str(s)
        out["accuracy"][k] = share(hit[g])
        out["recall"][k] = {MECHANISMS_2[i]: share(hit[g & (y == i)]) for i in range(1, K)}
        out["brier"][k] = round(float(brier(q[g], y[g]).mean()), 4)
        out["brier_floor"][k] = round(1 - 1 / (K - 1), 4)
        out["confusion"][k] = [[int((g & (y == i) & (q.argmax(1) == j)).sum()) for j in range(K)] for i in range(1, K)]
    out["brier"]["unchanged"] = round(float(brier(q[y == 0], y[y == 0]).mean()), 4)
    out["false_alarm"] = share(~hit[y == 0])
    out["false_alarm_as"] = {MECHANISMS_2[i]: int((q[y == 0].argmax(1) == i).sum()) for i in range(1, K)}
    out["scrambled"] = {str(s): share((scrambled.argmax(1) == y)[size == s]) for s in (1.2, 1.4)}
    out["sham"] = dict(nominal=share(sham.argmax(1) == y_sham), called_changed=share(sham.argmax(1) != 0))
    out["B1"] = all(a["share"] >= .60 for a in out["accuracy"].values())
    out["B2"] = all(r["lo"] > .25 for d in out["recall"].values() for r in d.values())
    out["B3"] = out["false_alarm"]["hi"] < .25
    out["B4"] = all(a["share"] < .25 for a in out["scrambled"].values())
    out["B5"] = out["sham"]["nominal"]["share"] < .20
    out["verdict"] = "pass" if all(out[f"B{i}"] for i in range(1, 6)) else "fail"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        ap.error("the result exists already")
    names, X, y, lf, base = load(a.data, "train")
    check_complete("train", y, lf, base)
    keep = y < K
    X, y, lf, base = X[keep], y[keep], lf[keep], base[keep]
    sets = {}
    for which in ("test2", "sham2"):
        _, Xt, yt, lt, bt = load(a.data, which)
        check_complete(which, yt, lt, bt)
        sets[which] = Xt, yt, np.exp(np.abs(lt)).round(2)
    alpha, loss = choose(X, y, lf, base)
    model = fit(alpha, X, y, lf)
    Xt, yt, size = sets["test2"]
    delta = np.array([not n.startswith("A:") for n in names])
    Xs = Xt.copy()
    Xs[:, delta] = Xt[np.random.default_rng(71010).permutation(len(yt))][:, delta]
    res = dict(provenance=provenance(), n_train=len(y), n_test=len(yt), alpha=alpha, cv_log_loss=loss,
               **score(predict(model, Xt), yt, size, predict(model, Xs), predict(model, sets["sham2"][0]), sets["sham2"][1]))
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
