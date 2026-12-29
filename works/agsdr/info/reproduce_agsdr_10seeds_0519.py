#!/usr/bin/env python3
"""Portable 10-seed reproducibility and +/-1% repeat-run check for AGSDR on JaxFNE >= 0.5.19.

Runs pure-CPU ill-conditioned noisy and adversarial-bias quadratic benchmarks across
10 independent seeds (default: 1001..1010) comparing Adam baseline vs AGSDR-B, plus a
repeat-run check on seed 1001 verifying per-seed reproducibility within +/-1% relative
tolerance.

Usage:
    python works/agsdr/info/reproduce_agsdr_10seeds_0519.py \
        --out-json works/agsdr/data/agsdr_0519_10seed_reproducibility.json
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import pathlib
import resource
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_ver(v: str) -> tuple[int, ...]:
    out = []
    for tok in v.split("+")[0].split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit_map = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    t_crit = t_crit_map.get(n - 1, 1.96)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "ci95_low": mean - t_crit * sem,
        "ci95_high": mean + t_crit * sem,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(x) for x in arr],
    }


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def _run_one_seed(seed: int, regime: str, mode: str, n_steps: int = 250, dim: int = 20) -> dict[str, float]:
    from jomission.agsdr_theory import AdaptiveRuleStats, NestedOptimizer, compute_candidate_alpha

    h_diag = np.geomspace(0.2, 4.0, dim)
    rng = np.random.default_rng(seed)
    w = np.ones(dim, dtype=np.float64) * 2.0
    opt = NestedOptimizer("adam", (dim,), lr=0.08)
    stats = AdaptiveRuleStats(ema_decay=0.88)
    alphas = np.zeros(n_steps, dtype=np.float64)

    for t in range(n_steps):
        g_true = h_diag * w
        if regime == "ill_cond_noisy":
            sigma_s = math.sqrt(0.60 / dim)
            sigma_r = math.sqrt(0.30 / dim)
            bias = 0.15 * np.ones(dim) * np.linalg.norm(g_true) / math.sqrt(dim)
        elif regime == "adversarial_bias":
            sigma_s = math.sqrt(0.20 / dim)
            sigma_r = math.sqrt(0.05 / dim)
            bias = -2.2 * g_true - 0.8 * np.ones(dim)
        else:
            raise ValueError(f"Unknown regime: {regime}")
        s_t = g_true + rng.normal(0.0, sigma_s, size=dim)
        r_t = g_true + bias + rng.normal(0.0, sigma_r, size=dim)
        st = stats.update(s_t, r_t)
        alpha_t = compute_candidate_alpha(mode, st, static_alpha=0.5)
        alphas[t] = alpha_t
        w = opt.step(w, s_t, r_t, alpha_t)

    return {
        "final_loss": float(0.5 * np.sum(h_diag * (w ** 2))),
        "mean_alpha": float(np.mean(alphas)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AGSDR 10-seed reproducibility on JaxFNE >= 0.5.19.")
    parser.add_argument("--seeds", type=str, default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
    parser.add_argument("--repeat-tol", type=float, default=0.01, help="Relative tolerance for repeat-run check (default 1%%).")
    parser.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "works" / "agsdr" / "data" / "agsdr_0519_10seed_reproducibility.json")
    args = parser.parse_args()

    jaxfne_ver = importlib.metadata.version("jaxfne")
    if _parse_ver(jaxfne_ver) < (0, 5, 19):
        raise SystemExit(f"ERROR: requires jaxfne >= 0.5.19, got {jaxfne_ver}")

    from jomission.agsdr_theory import alpha_mse_opt, combined_mse

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()

    a_opt = float(alpha_mse_opt(0.60, 0.50, 0.25, 0.0))
    mse_sup = float(combined_mse(1.0, 0.60, 0.50, 0.25, 0.0))
    mse_opt = float(combined_mse(a_opt, 0.60, 0.50, 0.25, 0.0))
    mse_red = float((mse_sup - mse_opt) / mse_sup)

    per_seed = []
    for s in seeds:
        ill_adam = _run_one_seed(s, "ill_cond_noisy", "supervised")
        ill_b = _run_one_seed(s, "ill_cond_noisy", "AGSDR-B")
        adv_adam = _run_one_seed(s, "adversarial_bias", "supervised")
        adv_b = _run_one_seed(s, "adversarial_bias", "AGSDR-B")
        per_seed.append({
            "seed": s,
            "ill_cond_noisy": {"adam_loss": ill_adam["final_loss"], "agsdr_b_loss": ill_b["final_loss"], "agsdr_b_alpha": ill_b["mean_alpha"]},
            "adversarial_bias": {"adam_loss": adv_adam["final_loss"], "agsdr_b_loss": adv_b["final_loss"], "agsdr_b_alpha": adv_b["mean_alpha"]},
        })

    # Repeat check on seeds[0]
    s0 = seeds[0]
    r1 = per_seed[0]
    r2_ill_b = _run_one_seed(s0, "ill_cond_noisy", "AGSDR-B")
    r2_adv_b = _run_one_seed(s0, "adversarial_bias", "AGSDR-B")
    diffs = {
        "ill_cond_noisy.agsdr_b_loss": _rel_diff(r1["ill_cond_noisy"]["agsdr_b_loss"], r2_ill_b["final_loss"]),
        "ill_cond_noisy.agsdr_b_alpha": _rel_diff(r1["ill_cond_noisy"]["agsdr_b_alpha"], r2_ill_b["mean_alpha"]),
        "adversarial_bias.agsdr_b_loss": _rel_diff(r1["adversarial_bias"]["agsdr_b_loss"], r2_adv_b["final_loss"]),
        "adversarial_bias.agsdr_b_alpha": _rel_diff(r1["adversarial_bias"]["agsdr_b_alpha"], r2_adv_b["mean_alpha"]),
    }
    max_rd = float(max(diffs.values()))
    passed = max_rd <= args.repeat_tol

    payload = {
        "schema": "agsdr.reproducibility_10seed.v1",
        "jaxfne_version": jaxfne_ver,
        "backend": "cpu",
        "analytical_check": {"alpha_mse_opt": a_opt, "mse_reduction_frac": mse_red},
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            "ill_cond_noisy_adam_loss": _stats([r["ill_cond_noisy"]["adam_loss"] for r in per_seed]),
            "ill_cond_noisy_agsdr_b_loss": _stats([r["ill_cond_noisy"]["agsdr_b_loss"] for r in per_seed]),
            "ill_cond_noisy_agsdr_b_alpha": _stats([r["ill_cond_noisy"]["agsdr_b_alpha"] for r in per_seed]),
            "adversarial_bias_adam_loss": _stats([r["adversarial_bias"]["adam_loss"] for r in per_seed]),
            "adversarial_bias_agsdr_b_loss": _stats([r["adversarial_bias"]["agsdr_b_loss"] for r in per_seed]),
            "adversarial_bias_agsdr_b_alpha": _stats([r["adversarial_bias"]["agsdr_b_alpha"] for r in per_seed]),
        },
        "repeat_check": {
            "enabled": True,
            "seed": s0,
            "tolerance_rel": float(args.repeat_tol),
            "rel_diffs": diffs,
            "max_rel_diff": max_rd,
            "passed": bool(passed),
        },
        "note": "Historical 0/5 Beat-All ANN negative result remains preserved verbatim.",
        "total_wall_s": round(time.time() - t0, 3),
        "peak_rss_mib": round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json} max_rel_diff={max_rd:.6f} passed={passed} wall_s={payload['total_wall_s']}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
