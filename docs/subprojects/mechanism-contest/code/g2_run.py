"""Simulate the pairs of gate G2 and save their statistics. Restartable: one file per batch, finished batches are skipped.

    PYTHONPATH=<jaxfne clone> python g2_run.py {dev,train,test,sham,test2,sham2} OUT_DIR --batches N [--first 0]

dev, train: groups of nine runs of one base circuit: state A, a second run without a change, and one run per mechanism with a random size.
test: independent pairs, one base circuit each, with the fixed sizes and numbers of G2_SPEC.md.
sham: laid out like the test and labelled with mechanisms, but nothing is changed.
test2, sham2: the second run (G2B_SPEC.md), without the delay among the mechanisms.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from circuits import MECHANISMS, OBS_E, PARAMS, run_batch
from features import pair_features

BASE = dict(w_ee=1.7, w_ei=3.3, w_ie=8.0, w_ii=13.0, b_pA=25.0, tau_i_ms=9.0, delay_ms=1.5, ext_hz=1450.0)
JITTER = 0.15  # every parameter of every circuit, uniform, unknown to the solver
STEP_PA = 75.0
WARM, REST, TRIALS = 4, 40, 12  # chunks of 250 ms, chunks, trials of four chunks
PROTOCOL = [(0.0, 0.0)] * (WARM + REST) + [(STEP_PA, 0.0), (0.0, 0.0), (0.0, STEP_PA), (0.0, 0.0)] * TRIALS
ROOT = {"dev": 71001, "train": 71002, "test": 71003, "sham": 71004, "test2": 71005, "sham2": 71006}
TRAIN_LOG = (np.log(1.1), np.log(1.6))  # sizes in training
TEST_SIZES = (1.2, 1.4)
TEST_PER_CELL, TEST_NONE = 40, 80
TRAIN_BASES = 160
MECHANISMS_2 = tuple(m for m in MECHANISMS if m != "delay_ms")
TEST2_NONE = 120
GROUPS_PER_BATCH, PAIRS_PER_BATCH = 5, 22


def draw_base(rng):
    p = {k: v * rng.uniform(1 - JITTER, 1 + JITTER) for k, v in BASE.items()}
    return dict(p, wiring_seed=int(rng.integers(2 ** 62)))


def changed(p, mechanism, log_factor):
    return dict(p) if mechanism == "none" else {**p, mechanism: p[mechanism] * float(np.exp(log_factor))}


def make_plan(which):
    """(mechanism, log factor) of every test or sham pair, half up and half down, in a fixed random order."""
    real = which in ("test", "test2")
    plan = [("none", 0.0)] * {"test": TEST_NONE, "test2": TEST2_NONE}.get(which, 0)
    for m in (MECHANISMS_2 if which.endswith("2") else MECHANISMS)[1:]:
        for s in TEST_SIZES if real else TEST_SIZES[-1:]:
            plan += [(m, sign * np.log(s)) for sign in (1, -1) for _ in range(TEST_PER_CELL // 2)]
    return [plan[i] for i in np.random.default_rng([ROOT[which], 0, 9]).permutation(len(plan))]


def make_batch(which, b):
    """Runs of one batch and the pairs (index of A, index of B, mechanism, log factor, id of the base circuit)."""
    rng = np.random.default_rng([ROOT[which], b])
    runs, pairs = [], []
    if which not in ("dev", "train"):
        for j, (m, lf) in list(enumerate(make_plan(which)))[b * PAIRS_PER_BATCH:(b + 1) * PAIRS_PER_BATCH]:
            p = draw_base(rng)
            pairs.append((len(runs), len(runs) + 1, m, lf, j))
            runs += [p, changed(p, m, lf if which.startswith("test") else 0.0)]
        return runs, pairs
    for g in range(GROUPS_PER_BATCH):
        p, a = draw_base(rng), len(runs)
        runs.append(p)
        for m in MECHANISMS:
            lf = 0.0 if m == "none" else rng.choice([-1, 1]) * rng.uniform(*TRAIN_LOG)
            pairs.append((a, len(runs), m, lf, b * GROUPS_PER_BATCH + g))
            runs.append(changed(p, m, lf))
    return runs, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=ROOT)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--batches", type=int, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for b in range(a.first, a.first + a.batches):
        path = a.out / f"{a.which}_{b:04d}.npz"
        if path.exists():
            continue
        runs, pairs = make_batch(a.which, b)
        if not pairs:
            break
        t = time.time()
        x = run_batch(runs, PROTOCOL, noise_seed=ROOT[a.which] * 10000 + b)[:, WARM:]
        rows = []
        for i, j, *_ in pairs:
            names, v = pair_features(x[i], x[j], REST)
            rows.append(v)
        rate = 1e3 * x[:, :REST].mean((1, 2))
        e, i = rate[:, :OBS_E].mean(1), rate[:, OBS_E:].mean(1)
        c5 = x[:, :REST, :, :OBS_E].sum(-1).reshape(len(runs), -1, 5).sum(-1)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, X=np.array(rows), names=np.array(names), mechanism=np.array([p[2] for p in pairs]),
                                log_factor=np.array([p[3] for p in pairs]), base=np.array([p[4] for p in pairs]),
                                params=np.array([[r[k] for k in PARAMS] for r in runs]), pair_runs=np.array([p[:2] for p in pairs]),
                                rate_E=e, rate_I=i, sync=c5.var(1) / np.maximum(c5.mean(1), 1e-9))
        tmp.rename(path)
        print(json.dumps(dict(file=path.name, seconds=round(time.time() - t, 1), E=round(float(np.median(e)), 2), I=round(float(np.median(i)), 2))),
              flush=True)


if __name__ == "__main__":
    main()
