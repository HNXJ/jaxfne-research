"""Unit, causality, theorem, and receipt tests for jdna-learn Stage 1B & Rung 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.jdna_learn import (  # noqa: E402
    compute_transformer_series_spectral_radius,
    init_transformer_params,
    transformer_forward_taps,
    verify_transformer_zero_harm,
)

R1_V1 = REPO_ROOT / "results" / "jdna_learn_stage1_rung1_v1.json"
R1_V2 = REPO_ROOT / "results" / "jdna_learn_stage1b_rung1_v2.json"
R2_TR = REPO_ROOT / "results" / "jdna_learn_stage2_rung2_transformer_v1.json"


def test_transformer_strict_causal_no_lookahead() -> None:
    """Mutating future tokens beyond index t must not change logits/taps at index t."""
    params = init_transformer_params(12018)
    seq_a = jnp.array([1, 4, 7, 2, 9, 11, 3, 5, 0, 12, 8, 6, 10, 14, 15, 2], dtype=jnp.int32)
    # Prefix up to position 9 (length 10) must be identical even if suffix changes completely.
    seq_b = seq_a.at[10:].set(jnp.array([15, 14, 13, 12, 11, 10], dtype=jnp.int32))
    lg_a, h1_a, _ = transformer_forward_taps(params, seq_a[:10])
    lg_b, h1_b, _ = transformer_forward_taps(params, seq_b[:10])
    assert float(jnp.max(jnp.abs(lg_a - lg_b))) == 0.0
    assert float(jnp.max(jnp.abs(h1_a - h1_b))) == 0.0


def test_transformer_theorem1_zero_harm_and_iss() -> None:
    params = init_transformer_params(12018)
    toks = jnp.arange(16, dtype=jnp.int32)
    z = verify_transformer_zero_harm(params, toks)
    assert z["max_abs_diff"] == 0.0
    assert z["exact_identity"] == 1.0

    ser = compute_transformer_series_spectral_radius(params)
    assert ser["is_iss_stable"] is True
    assert ser["spectral_radius_gamma"] < 1.0


def test_stage1b_rung1_v2_receipt_and_rate_match() -> None:
    assert R1_V1.exists()
    assert R1_V2.exists()
    rec = json.loads(R1_V2.read_text(encoding="utf-8"))
    assert rec["schema"] == "jomission.jdna_learn.stage1b_rung1_v2.v1"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["conf_seeds_accessed"] is False
    assert rec["smoke_only"] is False
    assert rec["n_seeds"] == 8
    r_osc = rec["summary"]["N_ctx_subset"]["mean_sp_in"]["mean"]
    r_scr = rec["summary"]["N_ctx_no_osc"]["mean_sp_in"]["mean"]
    assert abs(r_osc - r_scr) < 0.005, f"Stage 1B rate mismatch: {r_osc} vs {r_scr}"
    assert np.isfinite(rec["summary"]["N_ctx_subset"]["mse_overall"]["mean"])


def test_stage2_rung2_transformer_receipt_and_rate_match() -> None:
    assert R2_TR.exists()
    rec = json.loads(R2_TR.read_text(encoding="utf-8"))
    assert rec["schema"] == "jomission.jdna_learn.stage2_rung2_transformer.v1"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["conf_seeds_accessed"] is False
    assert rec["smoke_only"] is False
    assert rec["n_seeds"] == 8
    assert rec["theorem1_checks"]["zero_harm_identity"]["exact_identity"] == 1.0
    assert rec["theorem1_checks"]["series_spectral_radius"]["is_iss_stable"] is True
    r_osc = rec["summary"]["N_ctx_twotap"]["mean_sp_in"]["mean"]
    r_scr = rec["summary"]["N_ctx_no_osc"]["mean_sp_in"]["mean"]
    assert abs(r_osc - r_scr) < 0.005, f"Rung 2 rate mismatch: {r_osc} vs {r_scr}"
    assert np.isfinite(rec["summary"]["N_ctx_twotap"]["acc_overall"]["mean"])
