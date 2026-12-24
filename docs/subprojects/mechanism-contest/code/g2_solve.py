"""Reference solver of gate G2 and its evaluation. No language model.

    python g2_solve.py DATA_DIR --out result.json            # train, then score the test and sham sets once
    python g2_solve.py DATA_DIR --cv-only                    # cross-validation on the training circuits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import jaxfne
import numpy as np
from circuits import MECHANISMS
from g2_run import TRAIN_BASES, make_plan
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = np.array(MECHANISMS)
MODELS = {
    **{f"logistic_C{c}": (lambda c=c: LogisticRegression(C=c, max_iter=3000)) for c in (.003, .01, .03, .1)},
    **{f"mlp_a{a}": (lambda a=a: MLPClassifier((64,), alpha=a, max_iter=400, early_stopping=False, random_state=0)) for a in (3., 10., 30.)},
}


def load(folder, which):
    z = [np.load(p) for p in sorted(Path(folder).glob(f"{which}_*.npz"))]
    names = z[0]["names"]
    assert all(np.array_equal(names, q["names"]) for q in z)
    y = np.concatenate([np.searchsorted(np.sort(CLASSES), q["mechanism"]) for q in z])
    y = np.argsort(CLASSES)[y]  # index into MECHANISMS
    return names, np.concatenate([q["X"] for q in z]), y, np.concatenate([q["log_factor"] for q in z]), np.concatenate([q["base"] for q in z])


def fit(name, X, y):
    return make_pipeline(StandardScaler(), MODELS[name]()).fit(X, y)


def choose(X, y, base):
    """Model with the lowest cross-validated log loss; circuits never appear in both parts of a split."""
    loss, acc = {}, {}
    for name in MODELS:
        p = np.zeros((len(y), len(CLASSES)))
        for a, b in GroupKFold(5).split(X, y, base):
            p[b] = fit(name, X[a], y[a]).predict_proba(X[b])
        loss[name], acc[name] = float(log_loss(y, p, labels=range(len(CLASSES)))), float((p.argmax(1) == y).mean())
    return min(loss, key=loss.get), loss, acc


def brier(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


def share(hit):
    k, n = int(np.sum(hit)), len(hit)
    ci = binomtest(k, n).proportion_ci(.95, "wilson")
    return dict(k=k, n=n, share=round(k / n, 4), lo=round(float(ci.low), 4), hi=round(float(ci.high), 4))


def merge_once(p, y):
    """Merges fixed before the test: a mechanism with a lower recall bound of at most 0.25 joins the other mechanism that takes most of its
    errors, if that is at least half of them. Mechanisms are visited in the order of MECHANISMS and a group has at most two."""
    groups = [[i] for i in range(len(CLASSES))]
    pred = p.argmax(1)
    for i in range(1, len(CLASSES)):
        wrong = pred[(y == i) & (pred != i)]
        if share(pred[y == i] == i)["lo"] > .25:
            continue
        n = np.bincount(wrong, minlength=len(CLASSES))
        j = 1 + int(n[1:].argmax())
        if 2 * n[j] < wrong.size or [i] not in groups or [j] not in groups:
            continue
        groups.remove([j])
        groups[groups.index([i])] = [i, j]
    return groups


def verdict(q, y, false_alarm, scrambled, sham):
    """Criteria C1 to C5 of G2_SPEC.md on the pairs of size 1.4."""
    c1 = lambda s: s["share"] >= .60  # noqa: E731
    checks = dict(C3=false_alarm["share"] <= .25, C4=scrambled["share"] < .20, C5=sham["share"] < .20)
    recalls = [share(q[y == i].argmax(1) == i) for i in range(1, len(MECHANISMS))]
    out = dict(C1=c1(share(q.argmax(1) == y)), C2=all(r["lo"] > .25 for r in recalls), **checks)
    groups = merge_once(q, y)
    gq = np.stack([q[:, g].sum(1) for g in groups], 1)
    gy = np.array([next(k for k, g in enumerate(groups) if i in g) for i in y])
    recall = {k: share(gq[gy == k].argmax(1) == k) for k, g in enumerate(groups) if g != [0]}
    kept = [k for k, r in recall.items() if r["lo"] > .25]
    out["groups"] = {"+".join(MECHANISMS[i] for i in groups[k]): dict(r, kept=k in kept) for k, r in recall.items()}
    if kept:
        s = np.isin(gy, kept)  # answers of the removed mechanisms stay possible and count as wrong
        out["kept_groups_accuracy"] = share(gq[s].argmax(1) == gy[s])
        out["kept_groups_best_constant"] = round(float(np.bincount(gy[s]).max() / s.sum()), 4)
    ok = all(checks.values())
    small = ok and len(kept) >= 5 and c1(out["kept_groups_accuracy"])
    out["verdict"] = "pass" if ok and out["C1"] and out["C2"] else "provisional: smaller list, needs the confirmation set" if small else "fail"
    return out


def check_complete(which, y, lf, base):
    """Refuse to score anything but the whole planned set."""
    if which == "train":
        want = [(b, i) for b in range(TRAIN_BASES) for i in range(len(MECHANISMS))]
        ok = sorted(zip(base.tolist(), y.tolist())) == want
    else:
        plan = make_plan(which)
        ok = len(plan) == len(y) and np.array_equal(base, np.arange(len(plan))) and [MECHANISMS[i] for i in y] == [m for m, _ in plan] \
            and np.allclose(lf, [f for _, f in plan])
    if not ok:
        raise SystemExit(f"{which} set is incomplete or not the planned one ({len(y)} pairs)")


def provenance():
    here = Path(__file__).parent
    root = Path(jaxfne.__file__).parents[1]
    return dict(code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(here.glob("*.py"))},
                jaxfne=subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cv-only", action="store_true")
    a = ap.parse_args()
    if not a.cv_only and (a.out is None or a.out.exists()):
        ap.error("scoring needs --out, a file that does not exist yet")
    names, X, y, lf, base = load(a.data, "train")
    check_complete("train", y, lf, base)
    rest = np.array([not any(s in n for s in ("Eon", "Eoff", "Ion", "Ioff")) for n in names])
    res = dict(provenance=provenance(), n_train=len(y), n_features=int(X.shape[1]))
    models = {}
    for label, cols in (("full", np.ones(len(names), bool)), ("rest_only", rest)):
        best, loss, acc = choose(X[:, cols], y, base)
        res[f"cv_{label}"] = dict(chosen=best, log_loss=loss, accuracy=acc)
        models[label] = (cols, best)
    if a.cv_only:
        print(json.dumps(res, indent=1))
        return
    _, Xt, yt, lf, base = load(a.data, "test")
    check_complete("test", yt, lf, base)
    _, Xn, yn, lfn, base = load(a.data, "sham")
    check_complete("sham", yn, lfn, base)
    fitted = {k: fit(best, X[:, cols], y) for k, (cols, best) in models.items()}
    p = {k: fitted[k].predict_proba(Xt[:, cols]) for k, (cols, _) in models.items()}
    delta = np.array([not n.startswith("A:") for n in names])
    Xs = Xt.copy()
    perm = np.random.default_rng(71009).permutation(len(yt))
    Xs[:, delta] = Xt[perm][:, delta]
    p["scrambled"] = fitted["full"].predict_proba(Xs)
    sham = fitted["full"].predict_proba(Xn).argmax(1)
    res["sham"] = dict(nominal=share(sham == yn), called_changed=share(sham != 0))
    size = np.exp(np.abs(lf)).round(2)
    res["n_test"] = len(yt)
    for k, q in p.items():
        hit, b = q.argmax(1) == yt, brier(q, yt)
        res[k] = dict(accuracy={str(s): share(hit[size == s]) for s in (1.2, 1.4)}, brier={str(s): round(float(b[size == s].mean()), 4) for s in (1.0, 1.2, 1.4)},
                      brier_all=round(float(b.mean()), 4))
    q = p["full"]
    big = size == 1.4
    res["recall_1.4"] = {MECHANISMS[i]: share(q[big & (yt == i)].argmax(1) == i) for i in range(1, len(MECHANISMS))}
    res["recall_1.2"] = {MECHANISMS[i]: share(q[(size == 1.2) & (yt == i)].argmax(1) == i) for i in range(1, len(MECHANISMS))}
    res["confusion_1.4"] = [[int(((yt == i) & (q.argmax(1) == j) & big).sum()) for j in range(len(MECHANISMS))] for i in range(1, len(MECHANISMS))]
    res["false_alarm"] = share(q[yt == 0].argmax(1) != 0)
    for k, sel in (("all", size > 0), ("1.2", size == 1.2), ("1.4", big)):
        freq = np.bincount(yt[sel], minlength=len(MECHANISMS)) / sel.sum()
        res[f"brier_floor_{k}"] = round(float(1 - (freq ** 2).sum()), 4)
    h1, h0 = p["full"].argmax(1) == yt, p["rest_only"].argmax(1) == yt
    n10, n01 = int((h1 & ~h0 & (yt > 0)).sum()), int((~h1 & h0 & (yt > 0)).sum())
    res["interventions_mcnemar"] = dict(only_full=n10, only_rest=n01, p=float(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0)
    res.update(verdict(q[big], yt[big], res["false_alarm"], share(p["scrambled"][big].argmax(1) == yt[big]), res["sham"]["nominal"]))
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
