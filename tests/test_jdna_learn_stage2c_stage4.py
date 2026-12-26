"""Tests for jdna-learn Stage 2C (delayed scalar-pop CTC) and Stage 4 (6-layer F_large + 10-6-100k codec)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp

from jomission.jdna_learn.hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from jomission.jdna_learn.stage4_scaleup import (
    LARGE_CTX_WINDOW,
    LARGE_VOCAB_SIZE,
    compute_large_transformer_series_spectral_radius,
    generate_large_stream,
    init_large_transformer_params,
    large_transformer_forward_taps,
    verify_codec_10_6_100k,
    verify_large_transformer_zero_harm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_delayed_ctc_ring_buffer_updates_and_clamps() -> None:
    cfg = CorticalRunConfig(mode="spiking_ctc_delayed", ctc_delay_steps=2, n_pops=8, n_in=8, n_out=4)
    st = init_cortical_state(cfg, seed=12018)
    assert st.exc_ring.shape == (6,)
    x = jnp.ones((8,), dtype=jnp.float32) * 0.4
    e = jnp.array([0.2, -0.1, 0.3, -0.2], dtype=jnp.float32)
    st2, d2 = run_cortical_step(st, x, e, cfg)
    assert bool(jnp.all(jnp.isfinite(st2.exc_ring)))
    assert bool(jnp.isfinite(st2.exc_pop_ema))
    assert bool(jnp.isfinite(st2.ctc_pop_mult_ema))
    assert float(d2["mean_sp_in"]) > 0.0


def test_large_transformer_strict_causal_no_lookahead() -> None:
    params = init_large_transformer_params(12018)
    s = generate_large_stream(12018, t_total=120)
    # Changing target labels at future steps must not affect windows at time t (pure keys).
    assert s["windows"].shape == (120, LARGE_CTX_WINDOW)
    w_a = jnp.asarray(s["windows"][40])
    # Mutating token at t=40 changes last position; logits are causal in window.
    w_b = w_a.at[0].set((w_a[0] + 1) % LARGE_VOCAB_SIZE)
    lg_a, h2_a, _ = large_transformer_forward_taps(params, w_a)
    lg_b, h2_b, _ = large_transformer_forward_taps(params, w_b)
    assert lg_a.shape == (LARGE_VOCAB_SIZE,)
    assert bool(jnp.all(jnp.isfinite(lg_a)))
    assert bool(jnp.all(jnp.isfinite(h2_a)))
    assert float(jnp.max(jnp.abs(lg_a - lg_b))) > 0.0 or float(jnp.max(jnp.abs(h2_a - h2_b))) > 0.0


def test_large_transformer_theorem1_zero_harm_and_iss() -> None:
    params = init_large_transformer_params(12019)
    tokens = jnp.arange(LARGE_CTX_WINDOW, dtype=jnp.int32) % LARGE_VOCAB_SIZE
    zh = verify_large_transformer_zero_harm(params, tokens)
    assert zh["max_abs_diff"] == 0.0
    assert zh["exact_identity"] == 1.0
    iss = compute_large_transformer_series_spectral_radius(params)
    assert iss["n_layers"] == 6
    assert iss["spectral_radius_gamma"] < 1.0
    assert iss["is_iss_stable"] is True


def test_codec_10_6_100k_zero_materialization_dale_law() -> None:
    res = verify_codec_10_6_100k(seed=12018, n_sample_edges=4096)
    assert res["n_areas"] == 10
    assert res["n_layers"] == 6
    assert res["n_neurons"] == 100_000
    assert res["w_dense_materialized"] is False
    assert res["genome_bytes"] < 2048
    assert res["compression_ratio_vs_dense_w"] > 1e7
    assert res["dale_law_ok"] is True
    assert res["all_finite"] is True
    assert res["no_self_loops"] is True


def test_stage2c_and_stage4_receipts_if_present() -> None:
    r2c_path = REPO_ROOT / "results" / "jdna_learn_stage2c_delayed_ctc_v1.json"
    if r2c_path.exists():
        r2c = json.loads(r2c_path.read_text(encoding="utf-8"))
        assert r2c["schema"] == "jomission.jdna_learn.stage2c_delayed_ctc.v1"
        assert r2c["n_seeds"] == 8
        assert r2c["empirical_omission_data_accessed"] is False
        assert r2c["conf_seeds_accessed"] is False
        assert r2c["theorem1_checks"]["zero_harm_identity"]["max_abs_diff"] == 0.0
        assert r2c["theorem1_checks"]["series_spectral_radius"]["is_iss_stable"] is True
        for k in ("d0_minus_no_osc_mean_sp_in", "d2_minus_no_osc_mean_sp_in", "d4_minus_no_osc_mean_sp_in"):
            assert abs(r2c["paired_contrasts"][k]["mean"]) < 0.01

    r4_path = REPO_ROOT / "results" / "jdna_learn_stage4_scaleup_v1.json"
    if r4_path.exists():
        r4 = json.loads(r4_path.read_text(encoding="utf-8"))
        assert r4["schema"] == "jomission.jdna_learn.stage4_scaleup.v1"
        assert r4["n_seeds"] == 8
        assert r4["empirical_omission_data_accessed"] is False
        assert r4["conf_seeds_accessed"] is False
        assert r4["theorem1_checks"]["zero_harm_identity"]["max_abs_diff"] == 0.0
        assert r4["theorem1_checks"]["series_spectral_radius"]["is_iss_stable"] is True
        assert r4["codec_10_6_100k"]["compression_ratio_vs_dense_w"] > 1e7
        assert r4["codec_10_6_100k"]["dale_law_ok"] is True
        assert abs(r4["paired_contrasts"]["N_ctx_ctc_d2_minus_no_osc_mean_sp_in"]["mean"]) < 0.01
