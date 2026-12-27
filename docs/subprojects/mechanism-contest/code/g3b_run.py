"""Simulate the pairs of G3B_SPEC.md, and test2 of G3C_SPEC.md: one file per batch, finished batches are skipped.

    PYTHONPATH=<jaxfne clone> python g3b_run.py {stage1,train,test,test2} OUT_DIR
    python g3b_run.py report {stage1,train,test,test2} OUT_DIR

A step of the simulation takes nearly the same time for 8 and for 52 circuits, so batches are large. The rates of every run of the
adjustment are kept in OUT_DIR/rates, so that a run that was stopped goes on from its last finished simulation. stage1 has no
recordings, only the adjustment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from circuits import PARAMS, run_batch
from features import pair_features
from g2_run import MECHANISMS_2 as ANSWERS
from g2_run import PROTOCOL, REST, TEST_SIZES, WARM, changed, draw_base
from g3b_match import CONFIRM_S, STEPS, adjust, dropped, inputs, log_rates, mean_jacobian

ROOT = {"stage1": 71015, "train": 71013, "test": 71014, "test2": 71017}
OFFSET = np.array([0.20, 0.15])  # half widths of the shifts of the resting rates
STAGE1_BASES, STAGE1_SIZE, TRAIN_BASES = 8, 1.45, 160
TRAIN_LOG = (np.log(1.1), np.log(1.45))
TEST_PER_CELL, TEST_NONE = 40, 120
PER_BATCH = {"stage1": 8, "train": 30, "test": 200, "test2": 200}  # base circuits; at most 400 circuits run at once (2 GB on the GPU)


def make_plan(which):
    """Per base circuit, the list of (answer, log factor)."""
    if which == "stage1":
        s = np.log(STAGE1_SIZE)
        return [[("none", 0.0)] + [(m, k * s) for m in ANSWERS[1:] for k in (1, -1)]] * STAGE1_BASES
    rng = np.random.default_rng([ROOT[which], 0, 9])
    if which == "train":
        return [[(m, 0.0 if m == "none" else rng.choice([-1, 1]) * rng.uniform(*TRAIN_LOG)) for m in ANSWERS] for _ in range(TRAIN_BASES)]
    plan = [("none", 0.0)] * TEST_NONE
    for m in ANSWERS[1:]:
        for s in TEST_SIZES:
            plan += [(m, k * np.log(s)) for k in (1, -1) for _ in range(TEST_PER_CELL // 2)]
    return [[plan[i]] for i in rng.permutation(len(plan))]


def n_batches(which):
    return -(-len(make_plan(which)) // PER_BATCH[which])


def make_batch(which, b):
    """States A, and per pair: index of A, answer, log factor, shift of the two log rates, id of the base circuit."""
    rng = np.random.default_rng([ROOT[which], b, 1])
    states, pairs = [], []
    first = b * PER_BATCH[which]
    for g, answers in list(enumerate(make_plan(which)))[first:first + PER_BATCH[which]]:
        p = draw_base(rng)
        states.append(dict(p, ext_i_hz=p["ext_hz"]))
        pairs += [(len(states) - 1, m, float(lf), rng.uniform(-1, 1, 2) * OFFSET, g) for m, lf in answers]
    return states, pairs


def kept(folder):
    """log_rates that keeps its results. The circuits are stored too: a file made for other circuits is an error, not a result."""
    folder.mkdir(parents=True, exist_ok=True)

    def rates(circuits, seconds, noise_seed):
        path, u = folder / f"{noise_seed}.npz", np.array([[p[k] for k in sorted(p)] for p in circuits], float)
        if path.exists():
            with np.load(path) as z:
                if z["seconds"] != seconds or not np.array_equal(z["circuits"], u):
                    raise SystemExit(f"{path} was made for other circuits")
                return z["rates"]
        got, tmp = log_rates(circuits, seconds, noise_seed), path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, rates=got, circuits=u, seconds=seconds)
        tmp.rename(path)
        return got
    return rates


def run(which, b, folder):
    rates = kept(folder)
    states, pairs = make_batch(which, b)
    noise = iter(range((ROOT[which] * 1000 + b) * 20, (ROOT[which] * 1000 + b + 1) * 20))  # below 2^32
    a = np.array([p[0] for p in pairs])
    rate_a = rates(states, CONFIRM_S, next(noise))
    target = rate_a[a] + np.array([p[3] for p in pairs])
    start = [changed(states[i], m, lf) for i, m, lf, *_ in pairs]
    state_b, trace = adjust(start, target, mean_jacobian(), [next(noise) for _ in range(STEPS + 1)], rates)
    state_a = [states[i] for i in a]
    out = dict(answer=np.array([p[1] for p in pairs]), log_factor=np.array([p[2] for p in pairs]), offset=np.array([p[3] for p in pairs]),
               base=np.array([p[4] for p in pairs]), rate_A=rate_a[a], error=trace - target,
               dropped=dropped(state_a, state_b, (trace - target)[-1]), input_change=inputs(state_b) - inputs(state_a),
               params_A=np.array([[p[k] for k in PARAMS] for p in state_a]))
    if which != "stage1":
        x = run_batch(states + state_b, PROTOCOL, noise_seed=next(noise))[:, WARM:]
        rows = [pair_features(x[i], x[len(states) + j], REST) for j, i in enumerate(a)]
        out.update(names=np.array(rows[0][0]), X=np.array([v for _, v in rows]))
    return out


def report(which, folder):
    z = [np.load(p) for p in sorted(folder.glob(f"{which}_*.npz"))]
    d = {k: np.concatenate([q[k] for q in z]) for k in ("answer", "log_factor", "offset", "dropped", "input_change")}
    error = np.concatenate([q["error"] for q in z], 1)
    print(f"{len(z)} of {n_batches(which)} batches, {len(d['answer'])} pairs, {int(d['dropped'].sum())} dropped")
    print("median |error| before each step and at the end:", np.median(np.abs(error), 1).round(3).tolist())
    print("largest |error| at the end:", np.abs(error[-1]).max(0).round(3).tolist())
    rows = []
    for m in ANSWERS:
        for k in ((0,) if m == "none" else (1, -1)):
            s = (d["answer"] == m) & (np.sign(d["log_factor"]) == k)
            u = d["input_change"][s]
            rows.append(dict(answer=m, direction=k, pairs=int(s.sum()), dropped=int(d["dropped"][s].sum()),
                             input_E=u[:, 0].round(2).tolist() if which == "stage1" else [round(float(v), 2) for v in (u[:, 0].min(), u[:, 0].max())],
                             input_I=u[:, 1].round(2).tolist() if which == "stage1" else [round(float(v), 2) for v in (u[:, 1].min(), u[:, 1].max())]))
            print(json.dumps(rows[-1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=[*ROOT, "report"])
    ap.add_argument("rest", nargs="+")
    a = ap.parse_args()
    if a.which == "report":
        report(a.rest[0], Path(a.rest[1]))
        return
    out = Path(a.rest[0])
    out.mkdir(parents=True, exist_ok=True)
    for b in range(n_batches(a.which)):
        path = out / f"{a.which}_{b:04d}.npz"
        if path.exists():
            continue
        t = time.time()
        got = run(a.which, b, out / "rates")
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **got)
        tmp.rename(path)
        print(json.dumps(dict(file=path.name, seconds=round(time.time() - t, 1), pairs=len(got["answer"]), dropped=int(got["dropped"].sum()))), flush=True)


if __name__ == "__main__":
    main()
