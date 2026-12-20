"""Unit & parity tests for SCZ-M2b dual-component AMPA+NMDA simulator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jaxfne import emitters_adex as ea

from jomission.laminar.adex_nmda import (
    Q_EFF_TARGET_NS_MS,
    TAU_AMPA_MS,
    TAU_NMDA_MS,
    V_REF_MV,
    calibrate_dual_ampa_nmda_weights,
    jahr_stevens_block,
    simulate_adex_with_nmda,
)
from scripts.run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1


def test_jahr_stevens_block_and_charge_matching() -> None:
    b_m60 = float(jahr_stevens_block(-60.0, mg_mM=1.0))
    b_m50 = float(jahr_stevens_block(-50.0, mg_mM=1.0))
    assert abs(b_m60 - (1.0 / (1.0 + (1.0 / 3.57) * np.exp(3.72)))) < 1e-12
    assert abs(b_m50 - (1.0 / (1.0 + (1.0 / 3.57) * np.exp(3.10)))) < 1e-12
    assert b_m50 > b_m60

    for f_nmda in (0.50, 0.25):
        cal = calibrate_dual_ampa_nmda_weights(f_nmda_eff=f_nmda)
        assert abs(cal["Q_eff_check_nS_ms"] - Q_EFF_TARGET_NS_MS) < 1e-12
        assert abs(cal["g_A_nS"] * TAU_AMPA_MS - (1.0 - f_nmda) * Q_EFF_TARGET_NS_MS) < 1e-12
        assert abs(cal["g_N_nS"] * TAU_NMDA_MS * b_m60 - f_nmda * Q_EFF_TARGET_NS_MS) < 1e-12


def test_nmda_voltage_nonlinearity_falsifier() -> None:
    # Linear AMPA ratio I(-50)/I(-60) = (-50)/(-60) = 0.8333
    # Voltage-dependent NMDA ratio includes B(-50)/B(-60) ~ 1.731 -> net ratio ~ 1.443 > 1.0
    v1, v2 = -60.0, -50.0
    i_ampa_ratio = (0.0 - v2) / (0.0 - v1)
    i_nmda_ratio = (float(jahr_stevens_block(v2)) * (0.0 - v2)) / (float(jahr_stevens_block(v1)) * (0.0 - v1))
    assert i_ampa_ratio < 1.0
    assert i_nmda_ratio > 1.35


def test_zero_nmda_exact_parity_against_cached_p1() -> None:
    N = 12
    params = ea.AdExParams(
        C_pF=jnp.full((N,), 200.0, jnp.float32),
        gL_nS=jnp.full((N,), 10.0, jnp.float32),
        EL_mV=jnp.full((N,), -65.0, jnp.float32),
        VT_mV=jnp.full((N,), -50.0, jnp.float32),
        Delta_mV=jnp.full((N,), 2.0, jnp.float32),
        Vreset_mV=jnp.full((N,), -65.0, jnp.float32),
        Vpeak_mV=jnp.full((N,), jnp.nan, jnp.float32),
        a_nS=jnp.full((N,), 4.0, jnp.float32),
        tauw_ms=jnp.full((N,), 500.0, jnp.float32),
        b_pA=jnp.full((N,), 50.0, jnp.float32),
        Tref_ms=jnp.full((N,), 5.0, jnp.float32),
        labels=tuple(["E"] * N),
    )
    edge_pre = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    edge_post = np.array([1, 2, 3, 4, 5, 0], dtype=np.int32)
    edge_w = np.array([3.0, 3.0, 10.0, 3.0, 2.0, 3.0], dtype=np.float32)
    edge_rec = np.array([0, 0, 1, 0, 2, 0], dtype=np.int32)
    edge_dly = np.array([5, 5, 5, 5, 5, 5], dtype=np.int32)
    rev8 = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)
    tau8 = (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 6.0)
    rev9 = rev8 + (0.0,)
    tau9 = tau8 + (TAU_NMDA_MS,)

    n_steps = 250  # 50 ms at 0.2 ms
    n_ms = 50
    stim = np.full((n_ms, N), 80.0, dtype=np.float32)
    ext_targets = np.arange(N, dtype=np.int32)
    ext_lambda = np.full((N,), 0.25, dtype=np.float32)
    sample_e = np.arange(6, dtype=np.int32)
    R_eph = np.zeros((3, N, 3), dtype=np.float32)
    C_eph = np.zeros((N, 3), dtype=np.float32)
    e_op = np.zeros((3, 3), dtype=np.float32)
    e_masks = np.ones((3, N), dtype=np.float32)
    key = jax.random.PRNGKey(42)

    out_ref = _simulate_cached_p1(
        params, n_steps=n_steps, dt_ms=0.2, edge_pre=edge_pre, edge_post=edge_post,
        edge_weight_nS=edge_w, edge_receptor=edge_rec, edge_delay_steps=edge_dly,
        receptor_reversal_mV=rev8, receptor_tau_ms=tau8,
        I_ext_pA=np.zeros(N, dtype=np.float32), ext_targets=ext_targets,
        ext_lambda=ext_lambda, ext_weight_nS=2.0, ext_delay_steps=10,
        key=key, sample_e_idx=sample_e, R_eph=R_eph, C_eph=C_eph, e_op=e_op,
        alpha_eph=0.0, q_replay=None, record_q=False, e_layer_masks=e_masks,
        I_stim_1ms_pA=stim,
    )
    out_nmda = simulate_adex_with_nmda(
        params, n_steps=n_steps, dt_ms=0.2, edge_pre=edge_pre, edge_post=edge_post,
        edge_weight_nS=edge_w, edge_receptor=edge_rec, edge_delay_steps=edge_dly,
        receptor_reversal_mV=rev9, receptor_tau_ms=tau9,
        I_ext_pA=np.zeros(N, dtype=np.float32), ext_targets=ext_targets,
        ext_lambda=ext_lambda, ext_weight_nS=2.0, ext_delay_steps=10,
        key=key, sample_e_idx=sample_e, R_eph=R_eph, C_eph=C_eph, e_op=e_op,
        alpha_eph=0.0, e_layer_masks=e_masks, I_stim_1ms_pA=stim,
    )

    assert np.array_equal(np.asarray(out_ref["spikes"]), np.asarray(out_nmda["spikes"]))
    assert float(np.max(np.abs(np.asarray(out_ref["I_5comp_1ms"]) - np.asarray(out_nmda["I_5comp_1ms"])))) == 0.0


def test_scz_m2b_executed_receipt_integrity() -> None:
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "results" / "lansa_scz" / "scz_m2b_dual_ampa_nmda_v1.json"
    assert p.exists(), f"Missing SCZ-M2b receipt: {p}"
    rec = json.loads(p.read_text(encoding="utf-8"))
    assert rec["protocol_id"] == "SCZ-M2b-Dual-AMPA-NMDA"
    assert rec["n_seeds"] == 5
    assert rec["seeds"] == [1001, 1002, 1003, 1004, 1005]
    assert rec["kirchhoff_err"] < 1e-14
    assert rec["verdict"] == "NULL_OR_INCONCLUSIVE"
    assert rec["contrasts_StimDC"]["C0_N0b_minus_N0a"]["S_epv_gamma_coh"]["excludes_zero"] is True
    assert rec["contrasts_StimDC"]["C5_N1_minus_N4"]["r_gm40"]["excludes_zero"] is True
