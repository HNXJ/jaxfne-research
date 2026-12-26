"""Stage 1B — Rung 1 v2 Benchmark (additive; preserves v1 receipt untouched).

Upgrades over Stage 1A v1:
1. Step-size-matched ``lr_fast`` so ``N_ctx`` effective step matches tuned ``B2`` DeltaNet.
2. Fast divisive/ionic homeostasis ``H_i`` (``fast_homeo_alpha = 0.55``) tracking 4x shocks.
3. Stability-gated consolidation + purely local alignment-gated reinstatement
   (``<dw_t, z_slow>``, zero condition labels, zero oracle, zero backprop).
4. Noise-floor-calibrated Predictive Routing silence gate (``pr_silence_thresh = 0.18``).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .coupling import apply_all_param_mlp, apply_subset_param_mlp
from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from .rung1_benchmark import (
    DEV_SEEDS_8,
    _exact_sign_flip_p,
    _fit_phase1_adapter,
    _generate_stream,
    _make_frozen_mlp,
    _run_deltanet_b2,
    _summary_stats,
)


def _run_cortical_arm_v2(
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
        h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
        x_eff = (x_t / h_scale) * (0.65 + 0.35 * st.stp_x)
        eff_slow = (
            st.g_slow * st.z_slow
            if (cfg.enable_cascade and cfg.enable_reinstatement)
            else (st.z_slow if cfg.enable_cascade else 0.0)
        )
        w_eff = st.w_fast + eff_slow
        y_base = apply_subset_param_mlp(params, x_t / h_scale, jnp.zeros_like(params["w3"]), alpha=0.0)
        if all_param:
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
            diag["plastic_gate"],
        )

    _, out = jax.lax.scan(step_fn, st0, (xs, ys))
    mse, sp_e, sp_in, coinc, sync, writes, pgate = [np.asarray(v) for v in out]
    return {
        "mse": mse,
        "mean_sp_e": float(np.mean(sp_e)),
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
        "mean_sync_idx": float(np.mean(sync)),
        "mean_plastic_gate": float(np.mean(pgate)),
        "write_rate": writes,
    }


def _phase_metrics_v2(
    mse: np.ndarray,
    phases: np.ndarray,
    writes: np.ndarray,
    is_surprise: np.ndarray,
) -> dict[str, float]:
    p4_mask = phases == 3
    p4_pred = p4_mask & (is_surprise < 0.5)
    p4_burst = p4_mask & (is_surprise >= 0.5)
    return {
        "mse_p1_ruleA": float(np.mean(mse[phases == 0])),
        "mse_p2_ruleB": float(np.mean(mse[phases == 1])),
        "mse_p3_shock4x": float(np.mean(mse[phases == 2])),
        "mse_p3_shock4x_first15": float(np.mean(mse[160:175])),
        "mse_p4_ruleC": float(np.mean(mse[p4_mask])),
        "mse_p5_revisitA_all": float(np.mean(mse[phases == 4])),
        "mse_p5_revisitA_first15": float(np.mean(mse[320:335])),
        "mse_overall": float(np.mean(mse)),
        "write_rate_p4_pred_only": float(np.mean(writes[p4_pred])),
        "write_rate_p4_burst_only": float(np.mean(writes[p4_burst])),
    }


def run_rung1_v2_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run Stage 1B Rung 1 v2 suite across dev seeds with step-size-matched arms."""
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
        a: []
        for a in (
            "B3_rate_PR_cortex",
            "N_ctx_subset",
            "N_ctx_allparam",
            "N_ctx_no_osc",
            "N_ctx_no_H",
            "N_ctx_no_cascade",
            "N_ctx_no_PR",
        )
    }

    # Transparent non-strawman grid-tuning of B2 DeltaNet on seed[0].
    stream0 = _generate_stream(seeds[0])
    mlp0 = _make_frozen_mlp(seeds[0])
    best_b2 = (0.60, 0.95)
    best_b2_mse = float("inf")
    for eta, lam in ((0.35, 0.94), (0.45, 0.96), (0.60, 0.95), (0.75, 0.92), (0.90, 0.94)):
        r = _run_deltanet_b2(mlp0, jnp.asarray(stream0["x"]), jnp.asarray(stream0["y"]), eta=eta, lam=lam)
        val = float(np.mean(r["mse"]))
        if val < best_b2_mse:
            best_b2_mse = val
            best_b2 = (eta, lam)

    # Step-size-matched Stage 1B cortical config (n_substeps=20 exact period).
    base_kw = dict(
        n_substeps=20,
        lr_fast=0.95,
        lr_consol=0.06,
        fast_homeo_alpha=0.55,
        pr_silence_thresh=0.18,
        pr_silence_slope=14.0,
        enable_reinstatement=True,
        lambda_fast=0.94,
    )
    cfg_map = {
        "B3_rate_PR_cortex": (CorticalRunConfig(mode="rate", **base_kw), False),
        "N_ctx_subset": (CorticalRunConfig(mode="spiking", **base_kw), False),
        "N_ctx_allparam": (CorticalRunConfig(mode="spiking", **base_kw), True),
        "N_ctx_no_osc": (CorticalRunConfig(mode="spiking_scrambled", **base_kw), False),
        "N_ctx_no_H": (CorticalRunConfig(mode="spiking", enable_homeostasis=False, **base_kw), False),
        "N_ctx_no_cascade": (CorticalRunConfig(mode="spiking", enable_cascade=False, **base_kw), False),
        "N_ctx_no_PR": (CorticalRunConfig(mode="spiking", enable_pr_feedback=False, **base_kw), False),
    }

    for seed in seeds:
        mlp = _make_frozen_mlp(seed)
        st_data = _generate_stream(seed)
        xs = jnp.asarray(st_data["x"])
        ys = jnp.asarray(st_data["y"])
        phases = st_data["phase"]
        surp = st_data["surprise"]

        y0 = np.asarray(jax.vmap(lambda x: apply_subset_param_mlp(mlp, x, jnp.zeros_like(mlp["w3"]), alpha=0.0))(xs))
        mse0 = np.mean((st_data["y"] - y0) ** 2, axis=-1)
        per_arm_rows["B0_frozen_M1"].append(_phase_metrics_v2(mse0, phases, np.zeros(len(mse0)), surp))

        dw1 = _fit_phase1_adapter(mlp, xs, ys)
        y1 = np.asarray(
            jax.vmap(lambda x: apply_subset_param_mlp(mlp, x, jnp.zeros_like(mlp["w3"]), alpha=0.0) + dw1 @ x)(xs)
        )
        mse1 = np.mean((st_data["y"] - y1) ** 2, axis=-1)
        per_arm_rows["B1_static_adapter"].append(_phase_metrics_v2(mse1, phases, np.zeros(len(mse1)), surp))

        r_b2 = _run_deltanet_b2(mlp, xs, ys, eta=best_b2[0], lam=best_b2[1])
        per_arm_rows["B2_deltanet"].append(_phase_metrics_v2(r_b2["mse"], phases, r_b2["write_rate"], surp))

        for name, (cfg, all_p) in cfg_map.items():
            res = _run_cortical_arm_v2(mlp, xs, ys, cfg, seed, all_param=all_p)
            per_arm_rows[name].append(_phase_metrics_v2(res["mse"], phases, res["write_rate"], surp))
            per_arm_bio[name].append(
                {
                    "mean_sp_e": res["mean_sp_e"],
                    "mean_sp_in": res["mean_sp_in"],
                    "mean_stdp_coinc": res["mean_stdp_coinc"],
                    "mean_sync_idx": res["mean_sync_idx"],
                    "mean_plastic_gate": res["mean_plastic_gate"],
                }
            )

    metric_keys = list(per_arm_rows["B0_frozen_M1"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys}
        if arm in per_arm_bio:
            for bk in ("mean_sp_e", "mean_sp_in", "mean_stdp_coinc", "mean_sync_idx", "mean_plastic_gate"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        d = np.array([r[metric] for r in per_arm_rows[a]]) - np.array([r[metric] for r in per_arm_rows[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_subset_minus_B0_overall": _contrast("N_ctx_subset", "B0_frozen_M1", "mse_overall"),
        "N_ctx_subset_minus_B2_overall": _contrast("N_ctx_subset", "B2_deltanet", "mse_overall"),
        "N_ctx_subset_minus_B2_shock4x": _contrast("N_ctx_subset", "B2_deltanet", "mse_p3_shock4x"),
        "N_ctx_subset_minus_B2_revisitA_first15": _contrast("N_ctx_subset", "B2_deltanet", "mse_p5_revisitA_first15"),
        "N_ctx_subset_minus_B3_overall": _contrast("N_ctx_subset", "B3_rate_PR_cortex", "mse_overall"),
        "N_ctx_subset_minus_no_osc_overall": _contrast("N_ctx_subset", "N_ctx_no_osc", "mse_overall"),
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
        "N_ctx_subset_minus_no_H_shock4x_first15": _contrast("N_ctx_subset", "N_ctx_no_H", "mse_p3_shock4x_first15"),
        "N_ctx_subset_minus_no_cascade_revisitA_first15": _contrast("N_ctx_subset", "N_ctx_no_cascade", "mse_p5_revisitA_first15"),
        "N_ctx_subset_minus_no_PR_write_rate_p4_pred": _contrast("N_ctx_subset", "N_ctx_no_PR", "write_rate_p4_pred_only"),
    }

    return {
        "schema": "jomission.jdna_learn.stage1b_rung1_v2.v1",
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "bayes_mse_floor": float(stream0["bayes_mse_floor"]),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "stage1b_upgrades": {
            "lr_fast": base_kw["lr_fast"],
            "lr_consol": base_kw["lr_consol"],
            "fast_homeo_alpha": base_kw["fast_homeo_alpha"],
            "pr_silence_thresh": base_kw["pr_silence_thresh"],
            "enable_reinstatement": True,
            "n_substeps": 20,
        },
        "summary": summary,
        "paired_contrasts": contrasts,
    }
