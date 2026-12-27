"""Stage 2B — Endogenous CTC Phase-Locking on Rung 2 Frozen 4-Layer Transformer.

Replaces open-loop ``cos(2*pi*t/20)`` input phase with strictly causal endogenous
Communication-Through-Coherence (CTC) phase locking (input spikes prefer the
local low-``g_gaba`` / rising-``v_e`` excitability trough) and upgrades
``N_ctx_ctc_alllayer`` to dynamic cortical-state gain feedback across all 4 layers
of frozen ``F`` under Theorem 1 (``rho(Gamma) < 1``).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from .rung1_benchmark import DEV_SEEDS_8, _exact_sign_flip_p, _summary_stats
from .rung2_transformer import (
    VOCAB_SIZE,
    _block_metrics_r2,
    _generate_beyond_window_stream,
    _precompute_frozen_taps,
    _run_cortical_r2,
    _run_deltanet_b2_r2,
    compute_transformer_series_spectral_radius,
    pretrain_transformer,
    transformer_forward_taps,
    verify_transformer_zero_harm,
)


def _run_dynamic_alllayer_ctc(
    params: dict[str, Any],
    windows: jnp.ndarray,
    res_scales: jnp.ndarray,
    targets: jnp.ndarray,
    cfg: CorticalRunConfig,
    seed: int,
    *,
    alpha_l: tuple[float, float, float, float] = (0.08, 0.08, 0.08, 0.08),
) -> dict[str, Any]:
    """Strictly causal dynamic all-4-layer cortical feedback inside the token loop."""
    st0 = init_cortical_state(cfg, seed=seed)

    def step_fn(st, item):
        win, rsc, tgt = item
        # Dynamic gains computed purely from causal state s_t (zero lookahead!)
        g_r = jnp.tanh((jnp.mean(st.r_ema) - 0.08) * 6.0)
        g_h = jnp.tanh((st.h_norm - 1.0) * 1.5)
        g_s = jnp.tanh((st.g_slow - 0.5) * 2.0)
        layer_gains = (g_r, -g_h, g_s, -0.5 * g_r)

        lg0, h1, _ = transformer_forward_taps(
            params,
            win,
            layer_gains=layer_gains,
            alpha_l=alpha_l,
            eps_mult_clip=0.35,
            res_scale=rsc,
        )
        feat = jnp.tanh(h1[:VOCAB_SIZE])
        h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
        x_eff = (feat / h_scale) * (0.65 + 0.35 * st.stp_x)
        eff_slow = (
            st.g_slow * st.z_slow
            if (cfg.enable_cascade and cfg.enable_reinstatement)
            else (st.z_slow if cfg.enable_cascade else 0.0)
        )
        logits = lg0 + ((st.w_fast + eff_slow) @ x_eff)
        probs = jax.nn.softmax(logits)
        logp = jax.nn.log_softmax(logits)
        ce = -logp[tgt]
        acc = (jnp.argmax(logits) == tgt).astype(jnp.float32)

        # Observe true token ONLY AFTER scoring
        err = jax.nn.one_hot(tgt, VOCAB_SIZE) - probs
        st_next, diag = run_cortical_step(st, feat, err, cfg)
        return st_next, (ce, acc, diag["active_write"], diag["mean_sp_in"], diag["stdp_coinc"])

    _, out = jax.lax.scan(step_fn, st0, (windows, res_scales, targets))
    ce, acc, wr, sp_in, coinc = [np.asarray(v) for v in out]
    return {
        "ce": ce,
        "acc": acc,
        "wr": wr,
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
    }


def run_rung2_ctc_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run Stage 2B endogenous CTC comparison on frozen 4-layer Transformer F."""
    arms = (
        "B0_frozen_F",
        "B2_deltanet",
        "B3_rate_PR",
        "N_ctx_openloop",
        "N_ctx_ctc",
        "N_ctx_ctc_alllayer",
        "N_ctx_ctc_no_osc",
    )
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {
        a: [] for a in ("B3_rate_PR", "N_ctx_openloop", "N_ctx_ctc", "N_ctx_ctc_alllayer", "N_ctx_ctc_no_osc")
    }

    f0 = pretrain_transformer(seeds[0], n_steps=45)
    s0 = _generate_beyond_window_stream(seeds[0])
    lg0_s0, h1_s0, _ = _precompute_frozen_taps(f0, jnp.asarray(s0["windows"]), jnp.asarray(s0["res_scales"]))

    best_b2 = (3.0, 0.94)
    best_b2_ce = float("inf")
    for eta, lam in ((0.8, 0.95), (1.4, 0.96), (2.2, 0.95), (3.0, 0.94), (4.0, 0.92)):
        r = _run_deltanet_b2_r2(lg0_s0, h1_s0, jnp.asarray(s0["targets"]), eta=eta, lam=lam)
        val = float(np.mean(r["ce"]))
        if val < best_b2_ce:
            best_b2_ce = val
            best_b2 = (eta, lam)

    base_kw = dict(
        n_substeps=20,
        n_pops=VOCAB_SIZE,
        n_in=VOCAB_SIZE,
        n_out=VOCAB_SIZE,
        lr_fast=2.8,
        lr_consol=0.07,
        fast_homeo_alpha=0.55,
        pr_silence_thresh=0.22,
        pr_silence_slope=12.0,
        enable_reinstatement=True,
        lambda_fast=0.95,
    )
    cfg_map = {
        "B3_rate_PR": CorticalRunConfig(mode="rate", **base_kw),
        "N_ctx_openloop": CorticalRunConfig(mode="spiking", **base_kw),
        "N_ctx_ctc": CorticalRunConfig(mode="spiking_ctc", **base_kw),
        "N_ctx_ctc_no_osc": CorticalRunConfig(mode="spiking_ctc_scrambled", **base_kw),
    }
    cfg_dyn = CorticalRunConfig(mode="spiking_ctc", **base_kw)

    for seed in seeds:
        st_data = _generate_beyond_window_stream(seed)
        wins = jnp.asarray(st_data["windows"])
        rsc = jnp.asarray(st_data["res_scales"])
        tgts = jnp.asarray(st_data["targets"])
        blocks = st_data["blocks"]
        odd = st_data["is_oddball"]

        base_lg, tap_h1, _ = _precompute_frozen_taps(f0, wins, rsc)

        logp0 = np.asarray(jax.nn.log_softmax(base_lg, axis=-1))
        ce0 = -logp0[np.arange(len(tgts)), st_data["targets"]]
        acc0 = (np.argmax(np.asarray(base_lg), axis=-1) == st_data["targets"]).astype(np.float32)
        per_arm_rows["B0_frozen_F"].append(_block_metrics_r2(ce0, acc0, np.zeros(len(ce0)), blocks, odd))

        r_b2 = _run_deltanet_b2_r2(base_lg, tap_h1, tgts, eta=best_b2[0], lam=best_b2[1])
        per_arm_rows["B2_deltanet"].append(_block_metrics_r2(r_b2["ce"], r_b2["acc"], r_b2["wr"], blocks, odd))

        for name, cfg in cfg_map.items():
            res = _run_cortical_r2(base_lg, tap_h1, tgts, cfg, seed)
            per_arm_rows[name].append(_block_metrics_r2(res["ce"], res["acc"], res["wr"], blocks, odd))
            per_arm_bio[name].append({"mean_sp_in": res["mean_sp_in"], "mean_stdp_coinc": res["mean_stdp_coinc"]})

        res_dyn = _run_dynamic_alllayer_ctc(f0, wins, rsc, tgts, cfg_dyn, seed)
        per_arm_rows["N_ctx_ctc_alllayer"].append(_block_metrics_r2(res_dyn["ce"], res_dyn["acc"], res_dyn["wr"], blocks, odd))
        per_arm_bio["N_ctx_ctc_alllayer"].append(
            {"mean_sp_in": res_dyn["mean_sp_in"], "mean_stdp_coinc": res_dyn["mean_stdp_coinc"]}
        )

    metric_keys = list(per_arm_rows["B0_frozen_F"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys}
        if arm in per_arm_bio:
            for bk in ("mean_sp_in", "mean_stdp_coinc"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        d = np.array([r[metric] for r in per_arm_rows[a]]) - np.array([r[metric] for r in per_arm_rows[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    def _bio_contrast(a: str, b: str, key: str) -> dict[str, float]:
        d = np.array([x[key] for x in per_arm_bio[a]]) - np.array([x[key] for x in per_arm_bio[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_ctc_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "mean_stdp_coinc"),
        "N_ctx_ctc_minus_no_osc_acc": _contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "acc_overall"),
        "N_ctx_ctc_minus_openloop_stdp_coinc": _bio_contrast("N_ctx_ctc", "N_ctx_openloop", "mean_stdp_coinc"),
        "N_ctx_ctc_minus_openloop_acc": _contrast("N_ctx_ctc", "N_ctx_openloop", "acc_overall"),
        "N_ctx_ctc_minus_B0_acc": _contrast("N_ctx_ctc", "B0_frozen_F", "acc_overall"),
        "N_ctx_ctc_minus_B2_acc": _contrast("N_ctx_ctc", "B2_deltanet", "acc_overall"),
        "N_ctx_ctc_alllayer_minus_ctc_acc": _contrast("N_ctx_ctc_alllayer", "N_ctx_ctc", "acc_overall"),
        "N_ctx_ctc_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "mean_sp_in"),
    }

    return {
        "schema": "jomission.jdna_learn.stage2b_rung2_ctc.v1",
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "theorem1_checks": {
            "zero_harm_identity": verify_transformer_zero_harm(f0, jnp.asarray(s0["windows"][0])),
            "series_spectral_radius": compute_transformer_series_spectral_radius(f0),
        },
        "summary": summary,
        "paired_contrasts": contrasts,
    }
