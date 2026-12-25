"""How much of the answer do the mean rates give away? The solver of the second G2 run, trained on fewer statistics.

    python g3_rates_only.py G2_DATA_DIR PACKAGES_DIR KEY_FILE --out result.json

Made after the pilot, to explain it; it changes no result. Same training pairs, network and choice of penalty as g2b_solve.py. It is
scored on the test pairs of that run, which had been opened before, and on the twelve tasks of the pilot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from features import pair_features
from g2_run import MECHANISMS_2, REST
from g2_solve import load, share
from g2b_solve import K, choose, fit, predict

RATES = ("rate_E", "rate_I")


def columns(names, which):
    """Mask of the statistics in a set. `D:` is a change from A to B, `A:` a value of state A."""
    names = [str(n) for n in names]
    keep = {"two": [n in {f"D:{r}" for r in RATES} for n in names],
            "four": [n in {f"{p}:{r}" for p in ("A", "D") for r in RATES} for n in names],
            "all": [True] * len(names)}[which]
    want = {"two": 2, "four": 4, "all": len(names)}[which]
    if sum(keep) != want:
        raise SystemExit(f"{which}: {sum(keep)} statistics found, {want} expected")
    return np.array(keep)


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "packages", "key"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names, X, y, lf, base = load(a.data, "train")
    _, Xt, yt, lt, _ = load(a.data, "test2")
    X, y, lf, base = (v[y < K] for v in (X, y, lf, base))
    key = json.loads(a.key.read_text())["tasks"]
    Xp = np.stack([pair_features(*(np.load(a.packages / t / f"state_{s}.npy") for s in "AB"), REST)[1] for t in key])
    yp = np.array([MECHANISMS_2.index(k["answer"]) for k in key.values()])
    size = np.round(np.exp(np.abs(lt)), 2)
    out = {}
    for which in ("two", "four", "all"):
        c = columns(names, which)
        alpha, _ = choose(X[:, c], y, lf, base)
        model = fit(alpha, X[:, c], y, lf)
        hit = predict(model, Xt[:, c]).argmax(1) == yt
        pilot = predict(model, Xp[:, c]).argmax(1) == yp
        out[which] = dict(n_statistics=int(c.sum()), alpha=alpha, test={str(s): share(hit[size == s]) for s in (1.0, 1.2, 1.4)},
                          pilot=dict(right=int(pilot.sum()), n=len(yp), missed=[t for t, h in zip(key, pilot) if not h]))
        print(which, json.dumps(out[which]), flush=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
