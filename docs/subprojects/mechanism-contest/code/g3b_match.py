"""Background input that hides a change in the resting rates (G3B_SPEC.md), and stage 1: is the adjustment feasible?

    PYTHONPATH=<jaxfne clone> python g3b_match.py OUT_FILE --circuits 10 --seed 1

Rates are natural logarithms of the mean rate of the recorded cells, in the order (E, I); so are the inputs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from circuits import OBS_E, run_batch
from g2_run import MECHANISMS_2 as ANSWERS
from g2_run import changed, draw_base

ROOT = 71010  # seeds of stage 1; used for nothing else
STEP_SECONDS = (8, 8, 8, 8, 20, 20, 20)  # length of the run before each step
STEPS, MAX_STEP, DAMPING = len(STEP_SECONDS), 0.35, 0.5  # full steps overshoot where excitation is strong
CONFIRM_S, WARM_S = 40, 2
BATCH = 40
OFFSET = np.array([0.20, 0.15])  # half widths of the shifts of the resting rates
TOLERANCE = np.log(1.05)
LOW, HIGH = np.log(0.4), np.log(2.5)
SIZE = 1.5


def log_rates(circuits, seconds, noise_seed):
    """[circuit, (E, I)] from a run at rest. Batches get different noise."""
    out = []
    for i in range(0, len(circuits), BATCH):
        x = run_batch(circuits[i:i + BATCH], [(0.0, 0.0)] * int((seconds + WARM_S) * 4), noise_seed=noise_seed * 100 + i // BATCH)
        r = 1e3 * x[:, WARM_S * 4:].mean((1, 2))
        out.append(np.stack([r[:, :OBS_E].mean(1), r[:, OBS_E:].mean(1)], 1))
    return np.log(np.maximum(np.concatenate(out), 0.01))


def inputs(circuits):
    return np.log([[p["ext_hz"], p["ext_i_hz"]] for p in circuits])


def with_inputs(circuits, u):
    return [dict(p, ext_hz=float(np.exp(e)), ext_i_hz=float(np.exp(i))) for p, (e, i) in zip(circuits, u)]


def jacobians(circuits, noise_seed, h=0.1):
    """d log rate / d log input of every circuit, [circuit, rate, input], by central differences."""
    u, moved = inputs(circuits), []
    for k in range(2):
        for s in (h, -h):
            moved += with_inputs(circuits, u + s * np.eye(2)[k])
    r = log_rates(moved, CONFIRM_S, noise_seed).reshape(2, 2, len(circuits), 2)
    return ((r[:, 0] - r[:, 1]) / (2 * h)).transpose(1, 2, 0)


def adjust(circuits, target, jacobian, noise_seeds):
    """Move the two inputs of every circuit toward the target log rates: always STEPS steps, then one run that confirms.

    Returns the circuits and the log rates before every step and at the end. Every run has its own seed."""
    seeds = list(noise_seeds)
    if len(seeds) != STEPS + 1 or len(set(seeds)) != len(seeds):
        raise ValueError(f"{STEPS + 1} different seeds are needed")
    inverse, trace, now = np.linalg.inv(jacobian), [], list(circuits)
    for seed, seconds in zip(seeds, STEP_SECONDS):
        trace.append(log_rates(now, seconds, seed))
        step = DAMPING * (target - trace[-1]) @ inverse.T
        step *= np.minimum(1, MAX_STEP / np.maximum(np.abs(step).max(1, keepdims=True), 1e-12))
        now = with_inputs(now, inputs(now) + step)
    trace.append(log_rates(now, CONFIRM_S, seeds[-1]))
    return now, np.array(trace)


def dropped(a, b, error):
    """Pairs that miss a target or whose inputs in state B left the range around those of state A."""
    u = inputs(b) - inputs(a)
    return (np.abs(error) > TOLERANCE).any(1) | (u < LOW).any(1) | (u > HIGH).any(1)


def feasibility_plan(rng, n):
    """States A, one per circuit, and the pairs: every circuit unchanged and with every change up and down."""
    bases = []
    for _ in range(n):
        p = draw_base(rng)
        bases.append(dict(p, ext_i_hz=p["ext_hz"]))
    plan = [dict(base=g, answer=m, log_factor=float(s * np.log(SIZE)),
                 offset=(rng.uniform(-1, 1, 2) * OFFSET).tolist()) for g in range(n) for m in ANSWERS for s in ((0,) if m == "none" else (1, -1))]
    return bases, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--circuits", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1, help="another value gives new circuits for a repeated stage 1")
    a = ap.parse_args()
    t = time.time()
    bases, plan = feasibility_plan(np.random.default_rng([ROOT, a.seed]), a.circuits)
    noise = ROOT * 100 + a.seed * 20  # up to 20 runs per seed, each with up to 100 batches
    ja = jacobians(bases, noise)
    mean_j = ja.mean(0)
    print("mean Jacobian", mean_j.round(2).tolist(), "sd", ja.std(0, ddof=1).round(2).tolist(), f"{time.time() - t:.0f} s", flush=True)
    rate_a = log_rates(bases, CONFIRM_S, noise + 1)
    state_a = [bases[p["base"]] for p in plan]
    start = [changed(q, p["answer"], p["log_factor"]) for q, p in zip(state_a, plan)]
    target = rate_a[[p["base"] for p in plan]] + np.array([p["offset"] for p in plan])
    state_b, trace = adjust(start, target, mean_j, range(noise + 2, noise + 3 + STEPS))
    error = trace - target
    gone = dropped(state_a, state_b, error[-1])
    for k, e in enumerate(error):
        print(f"step {k}: median |error| {np.median(np.abs(e), 0).round(3).tolist()} largest {np.abs(e).max(0).round(3).tolist()}")
    u = inputs(state_b) - inputs(state_a)
    for m in ANSWERS:
        s = np.array([p["answer"] == m for p in plan])
        print(f"{m}: dropped {gone[s].sum()} of {s.sum()}; log input change E {u[s, 0].min():+.2f} to {u[s, 0].max():+.2f}, I {u[s, 1].min():+.2f} to {u[s, 1].max():+.2f}")
    print(f"dropped {gone.sum()} of {len(plan)}; {time.time() - t:.0f} s")
    for p, e, d, x, r in zip(plan, error.transpose(1, 0, 2), gone, u, trace[-1]):
        p.update(error=e.round(4).tolist(), dropped=bool(d), log_input_change=x.round(4).tolist(), rates_hz=np.exp(r).round(2).tolist())
    a.out.write_text(json.dumps(dict(seed=a.seed, step_seconds=STEP_SECONDS, damping=DAMPING, size=SIZE, jacobians=ja.round(3).tolist(),
                                     rates_A_hz=np.exp(rate_a).round(2).tolist(), pairs=plan), indent=1) + "\n")


if __name__ == "__main__":
    main()
