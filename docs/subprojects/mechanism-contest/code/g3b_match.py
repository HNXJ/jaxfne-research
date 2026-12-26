"""Background input that hides a change in the resting rates (G3B_SPEC.md).

Rates are natural logarithms of the mean rate of the recorded cells, in the order (E, I); so are the inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from circuits import OBS_E, run_batch

STEP_SECONDS = (8, 8, 8, 8, 20, 20, 20)  # length of the run before each step
STEPS, MAX_STEP, DAMPING = len(STEP_SECONDS), 0.35, 0.5  # full steps overshoot where excitation is strong
CONFIRM_S, WARM_S = 40, 2
TOLERANCE = np.log(1.05)
LOW, HIGH = np.log(0.4), np.log(2.5)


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


def adjust(circuits, target, jacobian, noise_seeds, rates=None):
    """Move the two inputs of every circuit toward the target log rates: always STEPS steps, then one run that confirms.

    Returns the circuits and the log rates before every step and at the end. Every run has its own seed.
    ``rates`` stands in for log_rates, for example one that keeps its results on disk."""
    rates = rates or log_rates
    seeds = list(noise_seeds)
    if len(seeds) != STEPS + 1 or len(set(seeds)) != len(seeds):
        raise ValueError(f"{STEPS + 1} different seeds are needed")
    inverse, trace, now = np.linalg.inv(jacobian), [], list(circuits)
    for seed, seconds in zip(seeds, STEP_SECONDS):
        trace.append(rates(now, seconds, seed))
        step = DAMPING * (target - trace[-1]) @ inverse.T
        step *= np.minimum(1, MAX_STEP / np.maximum(np.abs(step).max(1, keepdims=True), 1e-12))
        now = with_inputs(now, inputs(now) + step)
    trace.append(rates(now, CONFIRM_S, seeds[-1]))
    return now, np.array(trace)


def dropped(a, b, error):
    """Pairs that do not meet both targets (an error that is not a number counts as a miss), or whose inputs in state B left the
    range around those of state A."""
    u = inputs(b) - inputs(a)
    met = (np.abs(error) <= TOLERANCE).all(1) & (u >= LOW).all(1) & (u <= HIGH).all(1)
    return ~met
