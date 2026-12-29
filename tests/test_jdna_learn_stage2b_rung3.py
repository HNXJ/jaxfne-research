"""Unit, rate-match, theorem, and receipt tests for Stage 2B CTC & Rung 3 Game."""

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
    CorticalRunConfig,
    compute_series_spectral_radius,
    init_cortical_state,
    pretrain_policy_p0,
    run_cortical_step,
    verify_policy_zero_harm,
)

R2_CTC = REPO_ROOT / "results" / "jdna_learn_stage2b_rung2_ctc_v1.json"
R3_GAME = REPO_ROOT / "results" / "jdna_learn_stage3_rung3_game_v1.json"


def test_endogenous_ctc_rate_match_and_finite_stdp() -> None:
    x = jnp.full((8,), 0.8, dtype=jnp.float32)
    e = jnp.full((4,), 0.6, dtype=jnp.float32)
    cfg_c = CorticalRunConfig(mode="spiking_ctc", n_substeps=20)
    cfg_s = CorticalRunConfig(mode="spiking_ctc_scrambled", n_substeps=20)
    st_c = init_cortical_state(cfg_c, seed=12018)
    st_s = init_cortical_state(cfg_s, seed=12018)
    r_c, r_s, c_c, c_s = [], [], [], []
    for _ in range(16):
        st_c, d_c = run_cortical_step(st_c, x, e, cfg_c)
        st_s, d_s = run_cortical_step(st_s, x, e, cfg_s)
        r_c.append(float(d_c["mean_sp_in"]))
        r_s.append(float(d_s["mean_sp_in"]))
        c_c.append(float(d_c["stdp_coinc"]))
        c_s.append(float(d_s["stdp_coinc"]))
    assert np.isfinite(r_c).all() and np.isfinite(r_s).all()
    assert abs(float(np.mean(r_c)) - float(np.mean(r_s))) < 0.025
    assert float(np.mean(c_c)) >= 0.0 and float(np.mean(c_s)) >= 0.0


def test_rung3_policy_theorem1_zero_harm_and_iss() -> None:
    p0 = pretrain_policy_p0(12018, n_steps=40)
    obs = jnp.ones((8,), dtype=jnp.float32) * 0.25
    z = verify_policy_zero_harm(p0, obs)
    assert z["max_abs_diff"] == 0.0
    assert z["exact_identity"] == 1.0
    ser = compute_series_spectral_radius(p0, (0.12, 0.12, 0.12), 0.35, l_phi=0.25)
    assert ser["is_iss_stable"] is True
    assert ser["spectral_radius_gamma"] < 1.0


def test_stage2b_ctc_receipt_and_rate_match() -> None:
    assert R2_CTC.exists()
    rec = json.loads(R2_CTC.read_text(encoding="utf-8"))
    assert rec["schema"] == "jomission.jdna_learn.stage2b_rung2_ctc.v1"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["conf_seeds_accessed"] is False
    assert rec["smoke_only"] is False
    assert rec["n_seeds"] == 8
    r_c = rec["summary"]["N_ctx_ctc"]["mean_sp_in"]["mean"]
    r_s = rec["summary"]["N_ctx_ctc_no_osc"]["mean_sp_in"]["mean"]
    assert abs(r_c - r_s) < 0.015, f"CTC rate mismatch: {r_c} vs {r_s}"


def test_stage3_rung3_game_receipt_and_firewall() -> None:
    assert R3_GAME.exists()
    rec = json.loads(R3_GAME.read_text(encoding="utf-8"))
    assert rec["schema"] == "jomission.jdna_learn.stage3_rung3_game.v1"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["conf_seeds_accessed"] is False
    assert rec["smoke_only"] is False
    assert rec["n_seeds"] == 8
    assert rec["summary"]["B0_frozen_P0"]["survival_p1_nominal"]["mean"] >= 0.95
    assert rec["theorem1_checks"]["zero_harm_identity"]["exact_identity"] == 1.0
    assert rec["theorem1_checks"]["series_spectral_radius"]["is_iss_stable"] is True
    r_c = rec["summary"]["N_ctx_ctc"]["mean_sp_in"]["mean"]
    r_s = rec["summary"]["N_ctx_ctc_no_osc"]["mean_sp_in"]["mean"]
    assert abs(r_c - r_s) < 0.015, f"Rung 3 CTC rate mismatch: {r_c} vs {r_s}"
