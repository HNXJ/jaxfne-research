"""Solvers and criteria H1 to H4 of G3B_SPEC.md.

    python g3b_solve.py DATA_DIR G2_DATA_DIR --out RESULT.json     # trains, then scores the test set once

The result file must not exist: the test set is scored once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from g2_solve import brier, load, provenance, share
from g2b_solve import K, choose, fit, predict
from g3b_run import ANSWERS, make_plan, n_batches
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REST_RATES = ("rate_E", "rate_I")
STEP_RATES = ("Eon_", "Eoff_", "Ion_", "Ioff_")


def read(folder, which):
    files = sorted(Path(folder).glob(f"{which}_*.npz"))
    if len(files) != n_batches(which):
        raise SystemExit(f"{which}: {len(files)} of {n_batches(which)} batches")
    z = [np.load(p) for p in files]
    if any(not np.array_equal(z[0]["names"], q["names"]) for q in z):
        raise SystemExit("the batches have different statistics")
    d = {k: np.concatenate([q[k] for q in z]) for k in ("answer", "log_factor", "offset", "base", "dropped", "input_change", "X")}
    d["y"] = np.array([ANSWERS.index(a) for a in d["answer"]])
    if len(d["y"]) != sum(map(len, make_plan(which))):
        raise SystemExit(f"{which}: the number of pairs is wrong")
    return z[0]["names"], d


def columns(names, which):
    """Mask of the statistics of solver R (resting rates), V (all mean rates) or F (all)."""
    def mean_rate(n):
        kind, _, rest = str(n).partition(":")
        return kind in "AD" and (rest in REST_RATES or which == "V" and rest.startswith(STEP_RATES))
    keep = np.array([which == "F" or mean_rate(n) for n in names])
    want = {"R": 4, "V": 4 + 2 * 4 * 2 * 7, "F": len(names)}[which]  # A and D; four steps, two classes of cells, seven windows
    if keep.sum() != want:
        raise SystemExit(f"{which}: {keep.sum()} statistics, {want} expected")
    return keep


def held_out(X, y, lf, base):
    """Hits of the solver on circuits that it was not trained on, with the penalty chosen on the same folds."""
    alpha, _ = choose(X, y, lf, base)
    p = np.zeros((len(y), K))
    for a, b in GroupKFold(5).split(X, y, base):
        p[b] = predict(fit(alpha, X[a], y[a], lf[a]), X[b])
    return p.argmax(1) == y


def sizes(d):
    """Size class of every pair: none, the size itself (test), or below and above 1.25 (training, where sizes are continuous)."""
    s = np.exp(np.abs(d["log_factor"])).round(6)
    if len(set(s[s > 1])) <= 2:
        return np.where(s > 1, s.astype(str), "none")
    return np.where(s == 1, "none", np.where(s < 1.25, "1.1-1.25", "1.25-1.45"))


def drops(d):
    per = {m: share(d["dropped"][d["answer"] == m]) for m in ANSWERS}
    table, size = [], sizes(d)
    for m in ANSWERS:
        for s in sorted(set(size[d["answer"] == m])):
            on = (d["answer"] == m) & (size == s)
            u = d["offset"][on & ~d["dropped"]]
            table.append(dict(answer=m, size=str(s), pairs=int(on.sum()), dropped=int(d["dropped"][on].sum()),
                              mean_d_E_I=u.mean(0).round(3).tolist(), sd_d_E_I=u.std(0).round(3).tolist()))
    return dict(all=share(d["dropped"]), by_answer=per, by_answer_and_size=table, largest_offset_shift=round(float(max(
        np.abs(d["offset"][(d["answer"] == m) & ~d["dropped"]].mean(0)).max() for m in ANSWERS)), 4))


def verdict(out):
    limit = [out["drops"][s] for s in ("train", "test")]
    out["H1"] = all(s["all"]["share"] <= .05 and all(v["share"] <= .10 for v in s["by_answer"].values()) for s in limit)
    out["H2_control"] = out["R_unadjusted"]["share"] > .40
    out["H2"] = out["R_train_held_out"]["hi"] < .19 and out["H2_control"]
    out["H3"] = out["test"]["F"]["1.4"]["lo"] > .40
    out["H4"] = out["test"]["F"]["false_alarm"]["hi"] < .25
    out["verdict"] = "no conclusion" if not out["H1"] else "pass" if all(out[f"H{i}"] for i in (2, 3, 4)) else "fail"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("g2_data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("the test set has been scored already")
    names, tr = read(a.data, "train")
    names_t, te = read(a.data, "test")
    names_g, Xg, yg, lg, bg = load(a.g2_data, "train")
    if not (np.array_equal(names, names_t) and np.array_equal(names, names_g)):
        raise SystemExit("the data sets have different statistics")
    out = dict(drops=dict(train=drops(tr), test=drops(te)))
    r = columns(names, "R")
    whole = ~np.isin(tr["base"], tr["base"][tr["dropped"]])  # circuits with all seven pairs
    out["R_train_held_out"] = share(held_out(tr["X"][whole][:, r], tr["y"][whole], tr["log_factor"][whole], tr["base"][whole]))
    g = yg < K
    out["R_unadjusted"] = share(held_out(Xg[g][:, r], yg[g], lg[g], bg[g]))
    ok, okt = ~tr["dropped"], ~te["dropped"]
    y, size = te["y"][okt], np.round(np.exp(np.abs(te["log_factor"][okt])), 2)
    out["test"] = {}
    for solver in ("R", "V", "F", "X"):
        c = columns(names, "R" if solver == "X" else solver)
        X, Xt = (d["X"][:, c] if solver != "X" else np.c_[d["X"][:, c], d["input_change"]] for d in (tr, te))
        alpha, _ = choose(X[ok], tr["y"][ok], tr["log_factor"][ok], tr["base"][ok])
        q = predict(fit(alpha, X[ok], tr["y"][ok], tr["log_factor"][ok]), Xt[okt])
        hit = q.argmax(1) == y
        got = dict(alpha=alpha, n_statistics=X.shape[1], false_alarm=share(~hit[y == 0]))
        for s in (1.2, 1.4):
            on = size == s
            got[str(s)] = share(hit[on])
            got[f"recall_{s}"] = {m: share(hit[on & (y == i)]) for i, m in enumerate(ANSWERS) if i}
            got[f"brier_{s}"] = round(float(brier(q[on], y[on]).mean()), 4)
        out["test"][solver] = got
    out["test"]["F_minus_V"] = {s: round(out["test"]["F"][s]["share"] - out["test"]["V"][s]["share"], 4) for s in ("1.2", "1.4")}
    at = [list(names).index(f"{k}:sync5_E") for k in "AD"]  # log variance over mean of the E count in 5 ms; 1 if cells are independent
    out["synchrony_E_quantiles"] = {k: np.exp(np.quantile(v, [.5, .95, 1])).round(2).tolist() for k, v in dict(
        A=te["X"][okt][:, at[0]], B=te["X"][okt][:, at].sum(1)).items()}
    model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))).fit(tr["X"][ok], tr["input_change"][ok])
    u = te["input_change"][okt]
    out["inputs_from_F_r2"] = (1 - ((model.predict(te["X"][okt]) - u) ** 2).sum(0) / ((u - u.mean(0)) ** 2).sum(0)).round(3).tolist()
    out["versions"] = provenance()
    text = json.dumps(verdict(out), indent=1) + "\n"
    a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
