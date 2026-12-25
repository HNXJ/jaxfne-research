#!/usr/bin/env python3
"""Rate-level check behind OM-SPK-1: does feeling the push act as a cue in the push-only arm? (OPEN-86)

A linear readout of the slow memory, driven by the noise-free felt force after a latency, is fitted on the
training blocks; the slot-4 impulse of omitted test trials is reported relative to feedback alone. No spikes.
Writes results/omission_theory/omission_felt_force_rate_check_2026-12-25.json (about 15 s).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jomission.omission import spiking_v1 as m  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

OUT = ROOT / "results/omission_theory/omission_felt_force_rate_check_2026-12-25.json"
SEED = 8018  # schedule only


def slow_states(p: op.OmissionProtocol, c: m.SpikingConfig, x: np.ndarray) -> np.ndarray:
    dt = p.dt_ms / 1000.0
    dec, dctx = np.exp(m._bank_lambda(p, c) * dt), math.exp(-dt / c.tau_ctx_s)
    z, k, out = np.zeros(4, complex), 0.0, np.empty((len(x), 8))
    for i, (a, b) in enumerate(x):
        z, k = dec * z + dt * (a + b), dctx * k + dt * b
        out[i] = [*z.real, z.imag[0], z.imag[1], z.imag[3], k]
    return out


def main() -> None:
    p = op.OmissionProtocol(dt_ms=2.0)
    trials, _, phase = m.session(p, SEED)
    trials = [t for t, ph in zip(trials, phase) if ph != "control"]
    n_train = phase.count("train")
    iti = np.zeros((round(p.iti_ms / p.dt_ms), 2))
    F = np.concatenate([np.vstack([op.trial_force(p, s), iti]) for s, _ in trials])
    x = np.concatenate([m.evidence(p, s, k)[:, :2] for s, k in trials])
    T = len(F) // len(trials)
    feedback = op.omission_impulse(p, op.simulate_plant(p, op.trial_force(p, "AAAO"))["u"])
    rows = []
    for latency in (50.0, 100.0):
        for scale in (1.0, 1031.0 / 600.0):
            c = m.SpikingConfig(taus_s=(0.80 * scale, 1.60 * scale, 2.50 * scale))
            lag = round(latency / p.dt_ms)
            s = slow_states(p, c, np.vstack([np.zeros((lag, 2)), x])[: len(x)])
            gate = np.tanh(2.0 * s[:, 7:])
            X = np.hstack([s[:, :7], s[:, :7] * gate, gate, np.ones((len(s), 1))])
            A = X[: n_train * T]
            W = np.linalg.solve(A.T @ A + 1e-6 * len(A) * np.eye(A.shape[1]), A.T @ F[: n_train * T])
            E: dict[str, list[np.ndarray]] = {k: [] for k in p.contexts}
            for i, (seq, ctx) in enumerate(trials[n_train:], start=n_train):
                if seq[3] == "O":
                    seg = slice(i * T, i * T + p.times_ms().size)
                    E[ctx].append(op.omission_impulse(p, op.simulate_plant(p, F[seg], X[seg] @ W)["u"]) - feedback)
            M = np.array([np.mean(E[k], axis=0) for k in p.contexts])
            rows.append({"latency_ms": latency, "tau_scale": round(scale, 4), "M_minus_feedback": M.round(4).tolist(),
                         "d_A": round(float(M[0, 0] - M[1, 0]), 4), "d_B": round(float(M[1, 1] - M[0, 1]), 4)})
            print(rows[-1])
    out = {"schema": "omission_felt_force_rate_check_v1", "scope": "rate level, linear readout, one schedule; not a spiking result",
           "empirical_omission_data_accessed": False, "schedule_seed": SEED, "rows": rows}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
