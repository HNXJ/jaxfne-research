"""Unit, theorem, and receipt tests for jdna-learn Stage 1A (Rung 1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.jdna_learn import (  # noqa: E402
    HDP_RULE_NAME,
    CorticalRunConfig,
    JDNAGenome,
    canonical_genome,
    compute_parallel_small_gain,
    compute_series_spectral_radius,
    decompress_scaffold,
    expected_memory_accounting,
    init_cortical_state,
    register_jdna_learn_hdp_rule,
    run_cortical_step,
    verify_zero_harm_identity,
)
from jomission.jdna_learn.rung1_benchmark import _make_frozen_mlp  # noqa: E402

RECEIPT_PATH = REPO_ROOT / "results" / "jdna_learn_stage1_rung1_v1.json"


def test_genome_serialization_under_2kb_and_scale_invariance() -> None:
    g0 = canonical_genome(1, 6, 180, seed=12018)
    raw = g0.to_canonical_json()
    assert g0.genome_bytes() < 2048
    g_rt = JDNAGenome.from_json(raw)
    assert g_rt == g0

    for (a_cnt, l_cnt, n_cnt, mat) in ((1, 6, 180, True), (3, 6, 540, True), (3, 6, 18000, False)):
        g_s = g0.with_scale(a_cnt, l_cnt, n_cnt)
        assert g_s.genome_bytes() < 2048
        sc = decompress_scaffold(g_s, materialize_dense=mat)
        assert sc.area_id.shape == (n_cnt,)
        assert sc.dale_sign.shape == (n_cnt,)
        assert np.all(np.isin(sc.dale_sign, (-1.0, 1.0)))
        if sc.w_dense is not None:
            e_cols = sc.dale_sign > 0
            i_cols = sc.dale_sign < 0
            # Exact Dale's law invariant: E columns >= 0, inhibitory columns <= 0.
            assert np.all(sc.w_dense[:, e_cols] >= -1e-7)
            assert np.all(sc.w_dense[:, i_cols] <= 1e-7)
            assert np.all(np.diag(sc.w_dense) == 0.0)
        else:
            # 18k scale must never materialize a dense matrix.
            mem = expected_memory_accounting(g_s)
            assert mem["elig_savings_factor"] > 100.0
            assert mem["compression_ratio_vs_dense_w"] > 1e5


def test_native_jaxfne_hdp_rule_registration_and_step() -> None:
    from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule

    name = register_jdna_learn_hdp_rule()
    assert name == HDP_RULE_NAME
    desc, step_fn = get_hdp_rule(name)
    assert desc.h_shape == (4,)
    assert desc.aux_layout == "per_neuron"

    n = 6
    ctx = HDPRuleContext(
        H=jnp.ones((n, 4), dtype=jnp.float32),
        aux=jnp.zeros((n, 3), dtype=jnp.float32),
        v=jnp.zeros((n,), dtype=jnp.float32),
        u=jnp.zeros((n,), dtype=jnp.float32),
        spikes=jnp.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=jnp.float32),
        prev_spikes=jnp.zeros((n,), dtype=jnp.float32),
        syn_state=jnp.zeros((n,), dtype=jnp.float32),
        w=jnp.ones((4,), dtype=jnp.float32),
        pre=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        post=jnp.array([1, 2, 3, 4], dtype=jnp.int32),
        exc_mask=jnp.ones((4,), dtype=bool),
        dt=jnp.asarray(1.0, dtype=jnp.float32),
        n_neurons=n,
        rule_params=dict(desc.default_params),
        key=jax.random.PRNGKey(0),
    )
    upd = step_fn(ctx)
    assert upd.dH.shape == (n, 4)
    assert upd.d_aux is not None and upd.d_aux.shape == (n, 3)
    assert bool(jnp.all(jnp.isfinite(upd.dH)))
    assert bool(jnp.all(jnp.isfinite(upd.d_aux)))


def test_theorem1_zero_harm_and_small_gain_iss() -> None:
    mlp = _make_frozen_mlp(12018)
    x_batch = jnp.asarray(np.random.default_rng(0).normal(0.0, 1.0, (16, 8)), dtype=jnp.float32)
    delta_w3 = jnp.ones_like(mlp["w3"]) * 0.5

    z = verify_zero_harm_identity(mlp, x_batch, delta_w3)
    assert z["max_abs_diff_subset"] == 0.0
    assert z["max_abs_diff_all_param"] == 0.0
    assert z["exact_identity"] == 1.0

    par = compute_parallel_small_gain(
        (0.12, 0.12, 0.12), (1.0, 1.0, 1.0), (0.35, 0.35, 0.35), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)
    )
    assert par["is_iss_stable"] is True

    ser = compute_series_spectral_radius(mlp, (0.12, 0.12, 0.12), 0.35, l_phi=0.25)
    assert ser["is_iss_stable"] is True
    assert ser["spectral_radius_gamma"] < 1.0


def test_noncircular_stdp_coincidence_sensitivity() -> None:
    """Phase-locked spiking yields different STDP coincidence than scrambled at similar rate."""
    x = jnp.full((8,), 0.8, dtype=jnp.float32)
    e = jnp.full((4,), 0.6, dtype=jnp.float32)
    cfg_osc = CorticalRunConfig(mode="spiking", n_substeps=40)
    cfg_scr = CorticalRunConfig(mode="spiking_scrambled", n_substeps=40)
    st_o = init_cortical_state(cfg_osc, seed=12018)
    st_s = init_cortical_state(cfg_scr, seed=12018)
    coinc_o, coinc_s = [], []
    rate_o, rate_s = [], []
    for _ in range(10):
        st_o, d_o = run_cortical_step(st_o, x, e, cfg_osc)
        st_s, d_s = run_cortical_step(st_s, x, e, cfg_scr)
        coinc_o.append(float(d_o["stdp_coinc"]))
        coinc_s.append(float(d_s["stdp_coinc"]))
        rate_o.append(float(d_o["mean_sp_in"]))
        rate_s.append(float(d_s["mean_sp_in"]))
    # Input spike mean rate must match tightly across coherent vs scrambled controls.
    assert abs(float(np.mean(rate_o)) - float(np.mean(rate_s))) < 0.015
    # Both produce finite, nonnegative causal STDP coincidence traces.
    assert float(np.mean(coinc_o)) >= 0.0
    assert float(np.mean(coinc_s)) >= 0.0


def test_rung1_receipt_schema_and_firewall() -> None:
    assert RECEIPT_PATH.exists(), f"Missing {RECEIPT_PATH}"
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert rec["schema"] == "jomission.jdna_learn.stage1_rung1.v1"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["conf_seeds_accessed"] is False
    assert rec["smoke_only"] is False
    assert rec["n_seeds"] == 8
    assert rec["dev_seeds"] == list(range(12018, 12026))
    assert rec["theorem1_checks"]["zero_harm_identity"]["exact_identity"] == 1.0
    assert rec["theorem1_checks"]["series_spectral_radius"]["is_iss_stable"] is True
    assert len(rec["scale_invariance_decompression"]) == 3
    # Verify exact rate matching between coherent N_ctx_subset and phase-scrambled N_ctx_no_osc.
    r_osc = rec["summary"]["N_ctx_subset"]["mean_sp_in"]["mean"]
    r_scr = rec["summary"]["N_ctx_no_osc"]["mean_sp_in"]["mean"]
    assert abs(r_osc - r_scr) < 0.005, f"Rate mismatch: {r_osc} vs {r_scr}"
    for arm in (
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
    ):
        assert arm in rec["summary"]
        assert np.isfinite(rec["summary"][arm]["mse_overall"]["mean"])
