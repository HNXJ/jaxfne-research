"""Stage 2C — Delayed Scalar-Population Axonal CTC on Rung 2 Frozen 4-Layer Transformer.

Diagnoses and repairs Stage 2B's zero-delay per-channel CTC negative result by
comparing scalar population excitability ``e_pop(t) = mean(v_e - 1.2 * g_gaba)``
fed through a causal axonal delay ring buffer (``d in {0, 2, 4} ms``) against:
- ``N_ctx_ctc_d0`` / ``d2`` / ``d4`` (delayed scalar-population CTC)
- ``N_ctx_ctc_delayed_no_osc`` (uniform-timing rate-matched control)
- ``N_ctx_ctc_ch0`` (Stage 2B zero-delay per-channel comparator)
- ``B0_frozen_F``, ``B2_deltanet``, ``B3_rate_PR``
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_cascade import CorticalRunConfig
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
    verify_transformer_zero_harm,
)


def run_rung2_delayed_ctc_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run Stage 2C delayed scalar-population axonal CTC sweep on frozen 4-layer F."""
    arms = (
        "B0_frozen_F",
        "B2_deltanet",
        "B3_rate_PR",
        "N_ctx_ctc_ch0",
        "N_ctx_ctc_d0",
        "N_ctx_ctc_d2",
        "N_ctx_ctc_d4",
        "N_ctx_ctc_delayed_no_osc",
    )
    bio_arms = (
        "B3_rate_PR",
        "N_ctx_ctc_ch0",
        "N_ctx_ctc_d0",
        "N_ctx_ctc_d2",
        "N_ctx_ctc_d4",
        "N_ctx_ctc_delayed_no_osc",
    )
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {a: [] for a in bio_arms}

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
        "N_ctx_ctc_ch0": CorticalRunConfig(mode="spiking_ctc", **base_kw),
        "N_ctx_ctc_d0": CorticalRunConfig(mode="spiking_ctc_delayed", ctc_delay_steps=0, **base_kw),
        "N_ctx_ctc_d2": CorticalRunConfig(mode="spiking_ctc_delayed", ctc_delay_steps=2, **base_kw),
        "N_ctx_ctc_d4": CorticalRunConfig(mode="spiking_ctc_delayed", ctc_delay_steps=4, **base_kw),
        "N_ctx_ctc_delayed_no_osc": CorticalRunConfig(
            mode="spiking_ctc_delayed_scrambled", ctc_delay_steps=2, **base_kw
        ),
    }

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
        "d0_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc_d0", "N_ctx_ctc_delayed_no_osc", "mean_stdp_coinc"),
        "d0_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc_d0", "N_ctx_ctc_delayed_no_osc", "mean_sp_in"),
        "d0_minus_no_osc_acc": _contrast("N_ctx_ctc_d0", "N_ctx_ctc_delayed_no_osc", "acc_overall"),
        "d2_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc_d2", "N_ctx_ctc_delayed_no_osc", "mean_stdp_coinc"),
        "d2_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc_d2", "N_ctx_ctc_delayed_no_osc", "mean_sp_in"),
        "d2_minus_no_osc_acc": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_delayed_no_osc", "acc_overall"),
        "d2_minus_no_osc_ce": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_delayed_no_osc", "ce_overall"),
        "d4_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc_d4", "N_ctx_ctc_delayed_no_osc", "mean_stdp_coinc"),
        "d4_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc_d4", "N_ctx_ctc_delayed_no_osc", "mean_sp_in"),
        "d4_minus_no_osc_acc": _contrast("N_ctx_ctc_d4", "N_ctx_ctc_delayed_no_osc", "acc_overall"),
        "d2_minus_ch0_stdp_coinc": _bio_contrast("N_ctx_ctc_d2", "N_ctx_ctc_ch0", "mean_stdp_coinc"),
        "d2_minus_ch0_acc": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_ch0", "acc_overall"),
        "d2_minus_B0_acc": _contrast("N_ctx_ctc_d2", "B0_frozen_F", "acc_overall"),
        "d2_minus_B2_acc": _contrast("N_ctx_ctc_d2", "B2_deltanet", "acc_overall"),
    }

    return {
        "schema": "jomission.jdna_learn.stage2c_delayed_ctc.v1",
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
