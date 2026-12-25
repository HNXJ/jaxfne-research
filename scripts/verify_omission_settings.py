#!/usr/bin/env python3
"""Smoke case for the omission settings of OPEN-86 (rate level, zero NWB access, a few seconds).

Compares what each source of information can produce on an omitted trial under HN's settings.
Recomputes the sealed results/omission_theory/omission_settings_smoke_2026-12-25.json and fails on any difference.
Its "ruled" and "proposed" lists are as of the morning of 2026-12-25, before HN's second set of rulings.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.paradigm import omission_protocol as op  # noqa: E402

OUT_JSON = ROOT / "results/omission_theory/omission_settings_smoke_2026-12-25.json"
TRAIN_SEED, TEST_SEED = 8018, 8019
SCALED_TAUS = tuple(t * 1031.0 / 600.0 for t in (0.80, 1.60, 2.50))


def run() -> dict[str, Any]:
    p = op.OmissionProtocol()
    train = op.generate_blocks(p, 8, seed=TRAIN_SEED)
    test = op.generate_blocks(p, 4, seed=TEST_SEED)
    controls = [op.generate_control_block(p, seed=s) for s in op.OMISSION_DEV_SEEDS_8]
    # Feedback alone still reacts to slots 1-3; every value below is relative to it.
    feedback = op.omission_impulse(p, op.simulate_plant(p, op.trial_force(p, "AAAO"))["u"])

    def evaluate(proto: op.OmissionProtocol, **kw: Any) -> dict[str, Any]:
        ro = op.SharedReadout(proto, **kw).fit(train)
        M = op.compensation_matrix(ro, test) - feedback
        return {"M_minus_feedback": M.tolist(), "context_separation": float(np.linalg.norm(M[0] - M[1]))}

    def control_E_A(**kw: Any) -> list[float]:
        """Mean E_A of the random control, one value per control block (six omissions each)."""
        ro = op.SharedReadout(p, **kw).fit(train)
        return [
            float((op.mean_omission_impulse(ro, [t for t in op.labelled_trials(p, [c]) if t[0][3] == "O"]) - feedback)[0])
            for c in controls
        ]

    ideal = {}
    for name, frac in (("certain", 1.0), ("omitted_15pct", 1.0 - p.omitted_fraction)):
        pred = op.trial_force(p, "AAAO") + frac * (op.trial_force(p, "AAAA") - op.trial_force(p, "AAAO"))
        intact = op.simulate_plant(p, op.trial_force(p, "AAAA"), pred)
        omitted = op.simulate_plant(p, op.trial_force(p, "AAAO"), pred)
        ideal[name] = {
            "E_A_omit": float(op.omission_impulse(p, omitted["u"])[0]),
            "max_abs_x_intact": float(np.abs(intact["x"]).max()),
        }

    saturation = {}
    for a0 in (2.5, 3.0):
        q = replace(p, impulse=a0)
        f = op.trial_force(q, "AAAA")
        saturation[str(a0)] = {
            "peak_command_component": float(np.abs(f).max()),
            "max_abs_x_with_exact_prediction": float(np.abs(op.simulate_plant(q, f, f)["x"]).max()),
        }

    force_only = replace(p, omission_removes="force_only")
    return {
        "schema": "omission_settings_smoke_v1",
        "scope": "rate-level smoke case; linear readout; not a result about a spiking network",
        "empirical_omission_data_accessed": False,
        "omission_firewall_preserved": True,
        "settings": asdict(p),
        "seeds": {"train": TRAIN_SEED, "test": TEST_SEED},
        "feedback_only_impulse": feedback.tolist(),
        "ideal_prediction": ideal,
        "saturation": saturation,
        "readouts": {
            "memory_no_cue": evaluate(p, use_cue=False),
            "memory_no_cue_scaled_taus": evaluate(p, use_cue=False, taus_s=SCALED_TAUS),
            "memory_and_cue": evaluate(p, use_cue=True),
            "memory_gated_by_cue": evaluate(p, use_cue=True, cue_gates_memory=True),
            "no_context_state": evaluate(p, use_cue=False, use_context=False),
            "cue_no_context_state": evaluate(p, use_cue=True, use_context=False),
            "cue_no_context_state_cue_kept_on_omission": evaluate(force_only, use_cue=True, use_context=False),
        },
        "random_control_E_A_per_block": {
            "memory_no_cue": control_E_A(use_cue=False),
            "memory_and_cue": control_E_A(use_cue=True),
        },
    }


def same(a: Any, b: Any) -> bool:
    """Equal up to floating-point rounding."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return bool(np.isclose(a, b, rtol=1e-9, atol=1e-9)) if isinstance(a, float) else bool(a == b)


def main() -> None:
    out = run()
    sealed = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(out))
    changed = [k for k in now if not same(now[k], sealed[k])]
    if changed or set(sealed) - set(now) != {"ruled", "proposed"}:
        raise SystemExit(f"differs from the sealed receipt: {changed}")
    for name, r in out["readouts"].items():
        print(f"{name:44s} M={np.round(r['M_minus_feedback'], 3).tolist()} "
              f"sep={r['context_separation']:.3f}")
    print("control E_A per block", {k: np.round(x, 3).tolist() for k, x in out["random_control_E_A_per_block"].items()})
    print("ideal", out["ideal_prediction"], "saturation", out["saturation"])


if __name__ == "__main__":
    main()
