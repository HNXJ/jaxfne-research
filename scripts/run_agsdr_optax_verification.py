"""Verify Optax-compliant AGSDR (`jomission.agsdr_optax`) against optax baselines & agsdr_theory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.agsdr_optax import VALID_AGSDR_MODES, agsdr_optax_transform
from jomission.agsdr_theory import AdaptiveRuleStats, compute_candidate_alpha

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_optax_verification_v1.json"


def _check_alpha1_identity() -> dict[str, float]:
    params_0 = {"w": jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32), "b": jnp.array([0.1, -0.3], dtype=jnp.float32)}
    inners = {
        "sgd": optax.sgd(0.05, momentum=0.9),
        "adam": optax.adam(1e-2),
        "adamw": optax.adamw(1e-2, weight_decay=1e-3),
        "chain_clip_adamw": optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-2, weight_decay=1e-3)),
    }
    rng = np.random.default_rng(7001)
    max_diffs: dict[str, float] = {}
    for name, tx in inners.items():
        agsdr_tx = agsdr_optax_transform(tx, mode="supervised")
        p_ref, s_ref = params_0, tx.init(params_0)
        p_ag, s_ag = params_0, agsdr_tx.init(params_0)
        for _ in range(10):
            g = {"w": jnp.asarray(rng.normal(size=3), dtype=jnp.float32), "b": jnp.asarray(rng.normal(size=2), dtype=jnp.float32)}
            r = {"w": jnp.asarray(rng.normal(size=3), dtype=jnp.float32), "b": jnp.asarray(rng.normal(size=2), dtype=jnp.float32)}
            u_ref, s_ref = tx.update(g, s_ref, p_ref)
            u_ag, s_ag = agsdr_tx.update(g, s_ag, p_ag, aux_updates=r)
            p_ref = optax.apply_updates(p_ref, u_ref)
            p_ag = optax.apply_updates(p_ag, u_ag)
        diff = max(
            float(jnp.max(jnp.abs(p_ref["w"] - p_ag["w"]))),
            float(jnp.max(jnp.abs(p_ref["b"] - p_ag["b"]))),
        )
        max_diffs[name] = diff
    return max_diffs


def _check_theory_parity() -> dict[str, float]:
    rng = np.random.default_rng(7002)
    s_seq = rng.normal(loc=0.5, scale=0.4, size=(20, 8)).astype(np.float32)
    r_seq = rng.normal(loc=-0.3, scale=0.8, size=(20, 8)).astype(np.float32)
    max_alpha_errs: dict[str, float] = {}
    for mode in ("AGSDR-V", "AGSDR-MV", "AGSDR-C", "AGSDR-B", "AGSDR-H"):
        tracker = AdaptiveRuleStats(ema_decay=0.9, alpha_ema_decay=0.85)
        tx = agsdr_optax_transform(optax.sgd(0.1), mode=mode, ema_decay=0.9, alpha_ema_decay=0.85)
        p = jnp.zeros(8, dtype=jnp.float32)
        st = tx.init(p)
        worst = 0.0
        for t in range(20):
            s_t, r_t = s_seq[t], r_seq[t]
            ref_stats = tracker.update(s_t, r_t)
            if mode == "AGSDR-H":
                a_raw = compute_candidate_alpha("AGSDR-B", ref_stats)
                a_ref = tracker.smooth_alpha(a_raw)
            else:
                a_ref = compute_candidate_alpha(mode, ref_stats)
            _, st = tx.update(jnp.asarray(s_t), st, p, aux_updates=jnp.asarray(r_t))
            worst = max(worst, abs(float(st.cached_alpha) - a_ref))
        max_alpha_errs[mode] = worst
    return max_alpha_errs


def _run_scan_benchmark() -> dict[str, float]:
    """Run JIT-compiled lax.scan noisy-quadratic benchmark across optax baselines & AGSDR-H."""
    w_star = jnp.array([1.5, -1.0, 0.8, -0.4], dtype=jnp.float32)
    key = jax.random.PRNGKey(7003)

    def _run(mode: str, aux_bias: float) -> float:
        tx = agsdr_optax_transform(optax.adamw(0.05, weight_decay=1e-4), mode=mode)
        w0 = jnp.zeros(4, dtype=jnp.float32)
        st0 = tx.init(w0)

        def _step(carry, k):
            w, st = carry
            k1, k2 = jax.random.split(k)
            g_s = (w - w_star) + 0.8 * jax.random.normal(k1, (4,))
            g_r = (w - (w_star + aux_bias)) + 0.25 * jax.random.normal(k2, (4,))
            u, st_n = tx.update(g_s, st, w, aux_updates=g_r)
            return (optax.apply_updates(w, u), st_n), None

        (w_f, _), _ = jax.lax.scan(_step, (w0, st0), jax.random.split(key, 120))
        return float(jnp.mean((w_f - w_star) ** 2))

    return {
        "supervised_mse": _run("supervised", 0.0),
        "unsupervised_biased_mse": _run("unsupervised", 0.9),
        "agsdr_h_biased_mse": _run("AGSDR-H", 0.9),
        "agsdr_h_clean_mse": _run("AGSDR-H", 0.0),
    }


def main() -> None:
    alpha1 = _check_alpha1_identity()
    parity = _check_theory_parity()
    bench = _run_scan_benchmark()
    res = {
        "schema_version": "agsdr_optax_verification_v1",
        "optax_version": optax.__version__,
        "modes_supported": sorted(VALID_AGSDR_MODES),
        "alpha1_max_abs_diff": alpha1,
        "theory_parity_max_alpha_err": parity,
        "lax_scan_benchmark": bench,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("[AGSDR-OPTAX]", json.dumps(res))


if __name__ == "__main__":
    main()
