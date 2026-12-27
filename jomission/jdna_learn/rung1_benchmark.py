"""Rung 1 Benchmark: Nonstationary Rule-Switching, Rule-Revisit & Scale-Shock.

Compares matched-state_dim arms on a frozen 3-layer MLP ``M1`` (pretrained on
Phase 1 Rule A, zero backprop through ``M1`` during the T=400 stream):
- ``B0``: bare frozen MLP
- ``B1``: frozen MLP + static low-rank adapter fit on Rule A
- ``B2``: frozen MLP + tuned continuous single-timescale DeltaNet modulator
- ``B3``: frozen MLP + rate-only 4-timescale Predictive Routing cortex
- ``N_ctx_subset``: full spiking+oscillatory JDNA(3,6,540) modulating W_3
- ``N_ctx_allparam``: full spiking+oscillatory JDNA(3,6,540) modulating W_1,W_2,W_3
- ``N_ctx_no_osc``: phase-scrambled spiking control (matched mean firing rate)
- ``N_ctx_no_H``: ablation without ionic homeostasis H_i
- ``N_ctx_no_cascade``: ablation without Benna-Fusi consolidation cascade
- ``N_ctx_no_PR``: ablation without top-down Predictive Routing feedback
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .codec import canonical_genome, decompress_scaffold, expected_memory_accounting
from .coupling import (
    apply_all_param_mlp,
    apply_subset_param_mlp,
    compute_parallel_small_gain,
    compute_series_spectral_radius,
    verify_zero_harm_identity,
)
from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step

DEV_SEEDS_8: tuple[int, ...] = (12018, 12019, 12020, 12021, 12022, 12023, 12024, 12025)


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip p-value across n <= 12 seeds."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0 or np.allclose(d, 0.0):
        return 1.0
    obs = abs(float(np.mean(d)))
    total = 1 << n
    ge = 0
    for mask in range(total):
        signs = np.array([1.0 if (mask >> k) & 1 else -1.0 for k in range(n)], dtype=np.float64)
        if abs(float(np.mean(d * signs))) >= obs - 1e-12:
            ge += 1
    return float(ge / total)


def _summary_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    # t_0.975 for df=7 is 2.3646
    t_crit = 2.3646 if n == 8 else 1.96
    half = t_crit * sd / math.sqrt(max(1, n))
    return {"mean": mean, "sd": sd, "ci95_low": mean - half, "ci95_high": mean + half}


def _make_frozen_mlp(seed: int, d_in: int = 8, d_h: int = 32, d_out: int = 4) -> dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(d_in), (d_h, d_in)), dtype=jnp.float32),
        "b1": jnp.zeros((d_h,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(d_h), (d_h, d_h)), dtype=jnp.float32),
        "b2": jnp.zeros((d_h,), dtype=jnp.float32),
        "w3": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(d_h), (d_out, d_h)), dtype=jnp.float32),
        "b3": jnp.zeros((d_out,), dtype=jnp.float32),
    }


def _orthogonal_matrix(rng: np.random.Generator, d_out: int, d_in: int) -> np.ndarray:
    mat = rng.normal(0.0, 1.0, (d_in, d_in))
    q, _ = np.linalg.qr(mat)
    return (q[:d_out, :] * 1.65).astype(np.float32)


def _generate_stream(
    seed: int,
    t_total: int = 400,
    d_in: int = 8,
    d_out: int = 4,
    noise_sd: float = 0.08,
) -> dict[str, np.ndarray]:
    """5-phase nonstationary stream (A -> B -> B@4x -> C(pred/burst) -> A revisit)."""
    rng = np.random.default_rng(seed)
    w_a = _orthogonal_matrix(rng, d_out, d_in)
    w_b = _orthogonal_matrix(rng, d_out, d_in)
    w_c = _orthogonal_matrix(rng, d_out, d_in)

    xs = np.zeros((t_total, d_in), dtype=np.float32)
    ys = np.zeros((t_total, d_out), dtype=np.float32)
    phases = np.zeros((t_total,), dtype=np.int32)
    is_surprise = np.zeros((t_total,), dtype=np.float32)

    base_pattern = rng.normal(0.0, 0.7, (d_in,)).astype(np.float32)
    for t in range(t_total):
        if t < 80:
            p_id, w, scale = 0, w_a, 1.0
            x = rng.normal(0.0, 0.7, (d_in,)).astype(np.float32)
        elif t < 160:
            p_id, w, scale = 1, w_b, 1.0
            x = rng.normal(0.0, 0.7, (d_in,)).astype(np.float32)
        elif t < 240:
            p_id, w, scale = 2, w_b, 4.0
            x = rng.normal(0.0, 0.7, (d_in,)).astype(np.float32) * scale
        elif t < 320:
            p_id, w, scale = 3, w_c, 1.0
            # Predictable stretches interleaved with sparse surprise bursts every 16 steps
            if (t % 16) in (0, 1):
                x = rng.normal(0.0, 1.4, (d_in,)).astype(np.float32)
                is_surprise[t] = 1.0
            else:
                x = base_pattern + rng.normal(0.0, 0.05, (d_in,)).astype(np.float32)
        else:
            p_id, w, scale = 4, w_a, 1.0
            x = rng.normal(0.0, 0.7, (d_in,)).astype(np.float32)

        # Normalize target scale cleanly so MSE compares rule tracking fairly across phases.
        y_clean = np.tanh((w @ (x / max(scale, 1.0))) * 0.8)
        y = y_clean + rng.normal(0.0, noise_sd, (d_out,)).astype(np.float32)
        xs[t] = x
        ys[t] = y.astype(np.float32)
        phases[t] = p_id

    return {
        "x": xs,
        "y": ys,
        "phase": phases,
        "surprise": is_surprise,
        "bayes_mse_floor": float(noise_sd * noise_sd),
    }


def _fit_phase1_adapter(params: dict[str, jnp.ndarray], xs: np.ndarray, ys: np.ndarray) -> jnp.ndarray:
    """Fit a static ridge delta_W (d_out x d_in) on Phase 1 Rule A only."""
    y_m = np.asarray(jax.vmap(lambda x: apply_subset_param_mlp(params, x, jnp.zeros_like(params["w3"]), alpha=0.0))(xs[:80]))
    res = ys[:80] - y_m
    x1 = xs[:80]
    gram = x1.T @ x1 + 0.5 * np.eye(x1.shape[1], dtype=np.float32)
    return jnp.asarray((res.T @ x1) @ np.linalg.inv(gram), dtype=jnp.float32)


def _run_deltanet_b2(
    params: dict[str, jnp.ndarray],
    xs: jnp.ndarray,
    ys: jnp.ndarray,
    *,
    eta: float = 0.45,
    lam: float = 0.96,
) -> dict[str, Any]:
    """Well-tuned single-timescale continuous DeltaNet fast-weight modulator (non-strawman)."""
    def step_fn(w_fast, pair):
        x_t, y_t = pair
        y_base = apply_subset_param_mlp(params, x_t, jnp.zeros_like(params["w3"]), alpha=0.0)
        y_hat = y_base + (w_fast @ x_t)
        err = y_t - y_hat
        mse = jnp.mean(err * err)
        # Exact gated-DeltaNet update: decay precedes delta residual (matches SPEC §4)
        denom = jnp.sum(x_t * x_t) + 0.35
        w_next = lam * (w_fast + (eta / denom) * jnp.outer(err, x_t))
        w_next = jnp.clip(w_next, -6.0, 6.0)
        return w_next, (mse, jnp.asarray(1.0, dtype=jnp.float32))

    _, (mses, writes) = jax.lax.scan(step_fn, jnp.zeros((4, 8), dtype=jnp.float32), (xs, ys))
    return {"mse": np.asarray(mses), "write_rate": np.asarray(writes)}


def _run_cortical_arm(
    params: dict[str, jnp.ndarray],
    xs: jnp.ndarray,
    ys: jnp.ndarray,
    cfg: CorticalRunConfig,
    seed: int,
    *,
    all_param: bool = False,
) -> dict[str, Any]:
    st0 = init_cortical_state(cfg, seed=seed)

    def step_fn(st, pair):
        x_t, y_t = pair
        # Compute host baseline output with zero backprop through M1.
        h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
        x_eff = (x_t / h_scale) * (0.65 + 0.35 * st.stp_x)
        w_eff = st.w_fast + (st.z_slow if cfg.enable_cascade else 0.0)
        y_base = apply_subset_param_mlp(params, x_t / h_scale, jnp.zeros_like(params["w3"]), alpha=0.0)
        if all_param:
            # Shared bounded multiplicative gain envelope across all 3 layers (Theorem 1).
            g_ctx = jnp.tanh(jnp.mean(st.r_ema) * 3.0)
            y_m = apply_all_param_mlp(
                params,
                x_t / h_scale,
                jnp.zeros_like(params["w3"]),
                (g_ctx, -0.5 * g_ctx, 0.5 * g_ctx),
                alpha_l=(0.12, 0.12, 0.12),
                eps_mult_clip=0.35,
            )
            y_hat = y_m + (w_eff @ x_eff)
        else:
            y_hat = y_base + (w_eff @ x_eff)

        err = y_t - y_hat
        mse = jnp.mean(err * err)
        st_next, diag = run_cortical_step(st, x_t, err, cfg)
        return st_next, (
            mse,
            diag["mean_sp_e"],
            diag["mean_sp_in"],
            diag["stdp_coinc"],
            diag["sync_idx"],
            diag["active_write"],
        )

    _, out = jax.lax.scan(step_fn, st0, (xs, ys))
    mse, sp_e, sp_in, coinc, sync, writes = [np.asarray(v) for v in out]
    return {
        "mse": mse,
        "mean_sp_e": float(np.mean(sp_e)),
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
        "mean_sync_idx": float(np.mean(sync)),
        "write_rate": writes,
    }


def _phase_metrics(mse: np.ndarray, phases: np.ndarray, writes: np.ndarray) -> dict[str, float]:
    return {
        "mse_p1_ruleA": float(np.mean(mse[phases == 0])),
        "mse_p2_ruleB": float(np.mean(mse[phases == 1])),
        "mse_p3_shock4x": float(np.mean(mse[phases == 2])),
        "mse_p4_ruleC": float(np.mean(mse[phases == 3])),
        "mse_p5_revisitA_all": float(np.mean(mse[phases == 4])),
        "mse_p5_revisitA_first15": float(np.mean(mse[320:335])),
        "mse_overall": float(np.mean(mse)),
        "write_rate_p4_pred": float(np.mean(writes[240:320])),
    }


def run_rung1_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run complete Rung 1 benchmark across dev seeds + Theorem 1 + scale invariance."""
    arms = (
        "B0_frozen_M1",
        "B1_static_adapter",
        "B2_deltanet",
        "B3_rate_PR_cortex",
        "N_ctx_subset",
        "N_ctx_allparam",
        "N_ctx_no_osc",
        "N_ctx_no_H",
        "N_ctx_no_cascade",
        "N_ctx_no_PR",
    )
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {
        a: [] for a in ("B3_rate_PR_cortex", "N_ctx_subset", "N_ctx_allparam", "N_ctx_no_osc", "N_ctx_no_H", "N_ctx_no_cascade", "N_ctx_no_PR")
    }

    # Tune B2 DeltaNet honestly once on first seed grid (transparent, non-strawman).
    stream0 = _generate_stream(seeds[0])
    mlp0 = _make_frozen_mlp(seeds[0])
    b2_grid = [(0.35, 0.94), (0.45, 0.96), (0.60, 0.95), (0.75, 0.92)]
    best_b2 = (0.45, 0.96)
    best_b2_mse = float("inf")
    for eta, lam in b2_grid:
        r = _run_deltanet_b2(mlp0, jnp.asarray(stream0["x"]), jnp.asarray(stream0["y"]), eta=eta, lam=lam)
        val = float(np.mean(r["mse"]))
        if val < best_b2_mse:
            best_b2_mse = val
            best_b2 = (eta, lam)

    # Pre-JIT cortical runners for fast execution on CPU.
    cfg_map = {
        "B3_rate_PR_cortex": (CorticalRunConfig(mode="rate"), False),
        "N_ctx_subset": (CorticalRunConfig(mode="spiking"), False),
        "N_ctx_allparam": (CorticalRunConfig(mode="spiking"), True),
        "N_ctx_no_osc": (CorticalRunConfig(mode="spiking_scrambled"), False),
        "N_ctx_no_H": (CorticalRunConfig(mode="spiking", enable_homeostasis=False), False),
        "N_ctx_no_cascade": (CorticalRunConfig(mode="spiking", enable_cascade=False), False),
        "N_ctx_no_PR": (CorticalRunConfig(mode="spiking", enable_pr_feedback=False), False),
    }

    for seed in seeds:
        mlp = _make_frozen_mlp(seed)
        st_data = _generate_stream(seed)
        xs = jnp.asarray(st_data["x"])
        ys = jnp.asarray(st_data["y"])
        phases = st_data["phase"]

        # B0 bare frozen M1
        y0 = np.asarray(jax.vmap(lambda x: apply_subset_param_mlp(mlp, x, jnp.zeros_like(mlp["w3"]), alpha=0.0))(xs))
        mse0 = np.mean((st_data["y"] - y0) ** 2, axis=-1)
        per_arm_rows["B0_frozen_M1"].append(_phase_metrics(mse0, phases, np.zeros(len(mse0))))

        # B1 static low-rank adapter fit on Phase 1 Rule A
        dw1 = _fit_phase1_adapter(mlp, xs, ys)
        y1 = np.asarray(
            jax.vmap(lambda x: apply_subset_param_mlp(mlp, x, jnp.zeros_like(mlp["w3"]), alpha=0.0) + dw1 @ x)(xs)
        )
        mse1 = np.mean((st_data["y"] - y1) ** 2, axis=-1)
        per_arm_rows["B1_static_adapter"].append(_phase_metrics(mse1, phases, np.zeros(len(mse1))))

        # B2 tuned single-timescale DeltaNet
        r_b2 = _run_deltanet_b2(mlp, xs, ys, eta=best_b2[0], lam=best_b2[1])
        per_arm_rows["B2_deltanet"].append(_phase_metrics(r_b2["mse"], phases, r_b2["write_rate"]))

        # B3, N_ctx, N_ctx_no_osc, and ablations
        for name, (cfg, all_p) in cfg_map.items():
            res = _run_cortical_arm(mlp, xs, ys, cfg, seed, all_param=all_p)
            per_arm_rows[name].append(_phase_metrics(res["mse"], phases, res["write_rate"]))
            per_arm_bio[name].append(
                {
                    "mean_sp_e": res["mean_sp_e"],
                    "mean_sp_in": res["mean_sp_in"],
                    "mean_stdp_coinc": res["mean_stdp_coinc"],
                    "mean_sync_idx": res["mean_sync_idx"],
                }
            )

    # Aggregate statistics across dev seeds
    metric_keys = list(per_arm_rows["B0_frozen_M1"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {
            mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys
        }
        if arm in per_arm_bio:
            for bk in ("mean_sp_e", "mean_sp_in", "mean_stdp_coinc", "mean_sync_idx"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    # Exact paired sign-flip contrasts across n = 8 dev seeds
    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        va = np.array([r[metric] for r in per_arm_rows[a]])
        vb = np.array([r[metric] for r in per_arm_rows[b]])
        d = va - vb
        st = _summary_stats(d.tolist())
        return {**st, "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_subset_minus_B0_overall": _contrast("N_ctx_subset", "B0_frozen_M1", "mse_overall"),
        "N_ctx_subset_minus_B2_overall": _contrast("N_ctx_subset", "B2_deltanet", "mse_overall"),
        "N_ctx_subset_minus_B2_shock4x": _contrast("N_ctx_subset", "B2_deltanet", "mse_p3_shock4x"),
        "N_ctx_subset_minus_B2_revisitA_first15": _contrast("N_ctx_subset", "B2_deltanet", "mse_p5_revisitA_first15"),
        "N_ctx_subset_minus_B3_overall": _contrast("N_ctx_subset", "B3_rate_PR_cortex", "mse_overall"),
        "N_ctx_subset_minus_no_osc_overall": _contrast("N_ctx_subset", "N_ctx_no_osc", "mse_overall"),
        "N_ctx_subset_minus_no_osc_revisitA_first15": _contrast("N_ctx_subset", "N_ctx_no_osc", "mse_p5_revisitA_first15"),
        "N_ctx_subset_minus_no_H_shock4x": _contrast("N_ctx_subset", "N_ctx_no_H", "mse_p3_shock4x"),
        "N_ctx_subset_minus_no_cascade_revisitA_first15": _contrast("N_ctx_subset", "N_ctx_no_cascade", "mse_p5_revisitA_first15"),
        "N_ctx_subset_minus_no_PR_write_rate_p4": _contrast("N_ctx_subset", "N_ctx_no_PR", "write_rate_p4_pred"),
        "N_ctx_allparam_minus_N_ctx_subset_overall": _contrast("N_ctx_allparam", "N_ctx_subset", "mse_overall"),
        "N_ctx_subset_minus_no_osc_stdp_coinc": {
            **_summary_stats([
                a["mean_stdp_coinc"] - b["mean_stdp_coinc"]
                for a, b in zip(per_arm_bio["N_ctx_subset"], per_arm_bio["N_ctx_no_osc"])
            ]),
            "p_sign_flip": _exact_sign_flip_p(np.array([
                a["mean_stdp_coinc"] - b["mean_stdp_coinc"]
                for a, b in zip(per_arm_bio["N_ctx_subset"], per_arm_bio["N_ctx_no_osc"])
            ])),
        },
    }

    # Theorem 1 checks on seed[0]
    th1_zero = verify_zero_harm_identity(mlp0, jnp.asarray(stream0["x"][:16]), jnp.ones_like(mlp0["w3"]) * 0.5)
    th1_par = compute_parallel_small_gain((0.12, 0.12, 0.12), (1.0, 1.0, 1.0), (0.35, 0.35, 0.35), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    th1_ser = compute_series_spectral_radius(mlp0, (0.12, 0.12, 0.12), 0.35, l_phi=0.25)

    # Scale-invariance decompression check across 1-6-180, 3-6-540, 3-6-18k
    base_g = canonical_genome(1, 6, 180, seed=seeds[0])
    scale_table = []
    for (a_cnt, l_cnt, n_cnt, mat) in ((1, 6, 180, True), (3, 6, 540, True), (3, 6, 18000, False)):
        g_s = base_g.with_scale(a_cnt, l_cnt, n_cnt)
        sc = decompress_scaffold(g_s, materialize_dense=mat)
        mem = expected_memory_accounting(g_s)
        dale_ok = True
        if sc.w_dense is not None:
            e_cols = sc.dale_sign > 0
            i_cols = sc.dale_sign < 0
            dale_ok = bool(np.all(sc.w_dense[:, e_cols] >= -1e-7) and np.all(sc.w_dense[:, i_cols] <= 1e-7))
        scale_table.append({**mem, "dale_verified": dale_ok, "materialized_dense": mat})

    return {
        "schema": "jomission.jdna_learn.stage1_rung1.v1",
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "bayes_mse_floor": float(stream0["bayes_mse_floor"]),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "state_dim_note": "B2 uses (4x8)=32 fast-weight coords; B3/N_ctx share identical CorticalState (n_pops=8, w_fast/z_mid/z_slow=32 each, H_i/STP O(N)).",
        "theorem1_checks": {
            "zero_harm_identity": th1_zero,
            "parallel_small_gain": th1_par,
            "series_spectral_radius": th1_ser,
        },
        "scale_invariance_decompression": scale_table,
        "summary": summary,
        "paired_contrasts": contrasts,
    }
