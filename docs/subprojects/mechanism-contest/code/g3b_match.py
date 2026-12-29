"""Background input that hides a change in the resting rates (G3B_SPEC.md).

Rates are natural logarithms of the mean rate of the recorded cells, in the order (E, I); so are the inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from circuits import OBS_E, run_batch

STEP_SECONDS = (8, 8, 8, 8, 20, 20, 20)  # length of the run before each step
STEPS, MAX_STEP, DAMPING = len(STEP_SECONDS), 0.35, 0.6
SPREAD = 0.6  # prior standard deviation of a circuit's Jacobian, as a share of the largest entry of its row
CONFIRM_S, WARM_S = 40, 2
TOLERANCE = np.log(1.05)
LOW, HIGH = np.log(0.25), np.log(4.0)


def mean_jacobian():
    """d log rate / d log input, [rate, input], mean over the ten unchanged circuits of the first stage 1."""
    first = Path(__file__).parent.parent / "results" / "g3b_stage1_seed1.json"
    return np.mean(json.loads(first.read_text())["jacobians"], 0)


def log_rates(circuits, seconds, noise_seed):
    """[circuit, (E, I)] from a run at rest."""
    x = run_batch(circuits, [(0.0, 0.0)] * int((seconds + WARM_S) * 4), noise_seed=noise_seed)
    r = 1e3 * x[:, WARM_S * 4:].mean((1, 2))
    return np.log(np.maximum(np.stack([r[:, :OBS_E].mean(1), r[:, OBS_E:].mean(1)], 1), 0.01))


def inputs(circuits):
    return np.log([[p["ext_hz"], p["ext_i_hz"]] for p in circuits])


def with_inputs(circuits, u):
    return [dict(p, ext_hz=float(np.exp(e)), ext_i_hz=float(np.exp(i))) for p, (e, i) in zip(circuits, u)]


def next_step(u, r, seconds, target, jacobian):
    """The step of one circuit from all its runs so far: inputs ``u`` and log rates ``r``, both [run, 2].

    Each rate is fitted as a linear function of the inputs around the present ones. The prior slope is the given Jacobian; runs count
    by their length, and less the further their rates were from the target, because steep circuits are not linear."""
    x = np.concatenate([np.ones((len(u), 1)), u - u[-1]], 1)
    far = ((r - target) ** 2).sum(1)
    w = np.asarray(seconds) / 10 / (0.02 ** 2 + (0.3 * far) ** 2)  # 0.02: noise of a log rate over 10 s
    level, slope = np.empty(2), np.empty((2, 2))
    for q in range(2):
        prior = np.diag([1e-6] + [(SPREAD * np.abs(jacobian[q]).max()) ** -2] * 2)
        fit = np.linalg.solve(x.T @ (w[:, None] * x) + prior, x.T @ (w * r[:, q]) + prior @ np.r_[0, jacobian[q]])
        level[q], slope[q] = fit[0], fit[1:]
    # the small ridge keeps directions that the rates hardly feel from moving far
    step = DAMPING * np.linalg.solve(slope.T @ slope + 0.1 ** 2 * np.eye(2), slope.T @ (target - level))
    return step * min(1, MAX_STEP / max(np.abs(step).max(), 1e-12))


def adjust(circuits, target, jacobian, noise_seeds, rates=None):
    """Move the two inputs of every circuit toward the target log rates: always STEPS steps, then one run that confirms.

    Returns the circuits and the log rates before every step and at the end. Every run has its own seed.
    ``rates`` stands in for log_rates, for example one that keeps its results on disk."""
    rates = rates or log_rates
    seeds = list(noise_seeds)
    if len(seeds) != STEPS + 1 or len(set(seeds)) != len(seeds):
        raise ValueError(f"{STEPS + 1} different seeds are needed")
    now, tried, trace = list(circuits), [], []
    for k, seconds in enumerate(STEP_SECONDS):
        tried.append(inputs(now))
        trace.append(rates(now, seconds, seeds[k]))
        u, r = np.array(tried), np.array(trace)
        step = [next_step(u[:, c], r[:, c], STEP_SECONDS[:k + 1], target[c], jacobian) for c in range(len(now))]
        now = with_inputs(now, u[-1] + np.array(step))
    trace.append(rates(now, CONFIRM_S, seeds[-1]))
    return now, np.array(trace)


def dropped(a, b, error):
    """Pairs that do not meet both targets (an error that is not a number counts as a miss), or whose inputs in state B left the
    range around those of state A."""
    u = inputs(b) - inputs(a)
    met = (np.abs(error) <= TOLERANCE).all(1) & (u >= LOW).all(1) & (u <= HIGH).all(1)
    return ~met
