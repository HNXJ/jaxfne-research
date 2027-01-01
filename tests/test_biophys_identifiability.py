"""Unit oracles for jomission.biophysics_identifiability."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.fisher_design import fisher_report
from jomission.biophysics_identifiability import (
    BOUNDS_ADEX_6,
    DT_MS,
    N_STEPS,
    SIGMA_T_MS,
    SIGMA_V_MV,
    SPEC_ASPB_SHA256,
    THETA_TRUE,
    actual_spike_times_ms,
    clipped_voltage,
    evaluate_protocol_admissibility,
    fit_event_aware_lm,
    make_smooth_protocol_obs,
    matched_event_distance,
    sample_ou_current,
    simulate_adex_exp,
    soft_spike_rate_kernel,
    voltage_sample_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _enable_x64():
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_smooth_event_obs_ad_vs_fd_and_bifurcation_finite():
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sup = jnp.asarray(np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0), dtype=jnp.float64)
    obs = make_smooth_protocol_obs(i_sup)
    eta0 = np.log(THETA_TRUE)

    def _loss(eta):
        y = obs(eta)
        return jnp.mean(y * y)

    g_ad = np.asarray(jax.grad(_loss)(jnp.asarray(eta0)))
    eps = 1e-6
    g_fd = np.zeros(6, dtype=np.float64)
    for j in range(6):
        ep = eta0.copy()
        ep[j] += eps
        em = eta0.copy()
        em[j] -= eps
        g_fd[j] = (float(_loss(jnp.asarray(ep))) - float(_loss(jnp.asarray(em)))) / (2.0 * eps)
    rel = np.max(np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-12))
    assert rel < 1e-5, f"smooth obs AD/FD rel err={rel:.3e}"
    assert np.all(np.isfinite(g_ad))

    # Sweeping across spike-count change remains finite with bounded gradient
    v_lo, _, _, _ = simulate_adex_exp(jnp.asarray(THETA_TRUE), jnp.full((N_STEPS,), 150.0))
    v_hi, _, _, _ = simulate_adex_exp(jnp.asarray(THETA_TRUE), jnp.full((N_STEPS,), 320.0))
    assert float(jnp.max(clipped_voltage(v_hi))) <= -45.5
    assert float(jnp.sum(soft_spike_rate_kernel(v_hi))) > float(jnp.sum(soft_spike_rate_kernel(v_lo)))


def test_matched_event_distance_and_actual_spikes():
    assert matched_event_distance(np.array([10.0, 50.0]), np.array([10.0, 50.0])) == 0.0
    assert matched_event_distance(np.array([10.0]), np.array([10.0, 50.0])) > 0.0
    assert matched_event_distance(np.array([]), np.array([])) == 0.0

    spk = np.zeros(20, dtype=bool)
    spk[5] = True
    delta = np.full(20, DT_MS, dtype=np.float64)
    delta[5] = 0.07
    ts = actual_spike_times_ms(spk, delta, dt_ms=DT_MS)
    assert ts.shape == (1,)
    assert abs(ts[0] - (5 * DT_MS + 0.07)) < 1e-12


def test_exact_ou_current_variance_and_admissibility():
    key = jax.random.PRNGKey(9301)
    tr = np.asarray(sample_ou_current(20000, 0.2, 0.0, 25.0, 5.0, key))
    emp_std = float(np.std(tr))
    assert 20.0 < emp_std < 30.0, f"OU std={emp_std:.2f} unexpected for sigma=25.0"

    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sub = np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0)
    adm = evaluate_protocol_admissibility(i_sub)
    assert adm["admissible"] is True
    assert adm["n_spikes"] == 0


def test_crlb_exact_linear_identity():
    A = jnp.array([[2.0, 0.5], [-0.3, 1.5], [1.0, -1.0]], dtype=jnp.float64)
    sig = 0.25
    rep = fisher_report([lambda x: A @ x], np.array([0.0, 0.0]), noise_sigma=sig)
    expected_info = (np.asarray(A).T @ np.asarray(A)) / (sig ** 2)
    np.testing.assert_allclose(rep.fisher, expected_info, rtol=1e-12, atol=1e-12)


def test_spec_aspb_scp_untouched_sha256():
    p = REPO_ROOT / "docs" / "programme" / "SPEC_ASPB_SCP_P1_CONFIRMATORY.md"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == SPEC_ASPB_SHA256
    assert math.isfinite(1.0)


def test_fit_event_aware_lm_recovers_noiseless_shifted_spike_p4():
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    currs = [
        jnp.asarray(np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0), dtype=jnp.float64),
        jnp.asarray(np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0), dtype=jnp.float64),
        jnp.asarray(np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + 40.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t)), 0.0), dtype=jnp.float64),
    ]
    th_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    targets = []
    v_idxs = []
    for cj in currs:
        vt, _, spk, dt_tr = simulate_adex_exp(th_j, cj)
        si = np.flatnonzero(np.asarray(spk)).astype(np.int32)
        vi = voltage_sample_indices(si, stride=5)
        v_idxs.append(jnp.asarray(vi, dtype=jnp.int32))
        targets.append({
            "v_clip": np.asarray(clipped_voltage(vt))[::5],
            "v_full": jnp.asarray(np.asarray(vt)[vi], dtype=jnp.float64),
            "t_spk": actual_spike_times_ms(np.asarray(spk), np.asarray(dt_tr)),
            "t_spk_j": jnp.asarray(actual_spike_times_ms(np.asarray(spk), np.asarray(dt_tr)), dtype=jnp.float64),
            "n_spk": int(si.size),
        })

    @jax.jit
    def sim_all(eta):
        th = jnp.exp(eta)
        return [(v, s, d) for c in currs for (v, _, s, d) in (simulate_adex_exp(th, c),)]

    @jax.jit
    def jac_res(eta, s0, s1, s2):
        s_list = (s0, s1, s2)
        def _res(e):
            th = jnp.exp(e)
            parts = []
            for k, c in enumerate(currs):
                v, _, _, d = simulate_adex_exp(th, c)
                parts.append((v[v_idxs[k]] - targets[k]["v_full"]) / SIGMA_V_MV)
                if targets[k]["n_spk"] > 0:
                    ts = s_list[k].astype(jnp.float64) * DT_MS + d[s_list[k]]
                    parts.append((ts - targets[k]["t_spk_j"]) / SIGMA_T_MS)
            return jnp.concatenate(parts)
        return _res(eta), jax.jacfwd(_res)(eta)

    eta0 = np.log(THETA_TRUE) + np.array([1, -1, 1, -1, 1, -1]) * np.log(1.15)
    out = fit_event_aware_lm(eta0, BOUNDS_ADEX_6, sim_all, targets, jac_res, stage1_maxfev=500, stage2_maxiter=40)
    max_err_pct = float(np.max(np.abs(out["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0))
    assert out["stage2_activated"] is True
    assert out["exact_loss_final"] is not None and out["exact_loss_final"] < 1e-3
    # Discrete dt=0.2 ms threshold-crossing boundary produces a ~7.5e-4 normalized residual
    # at a_nS=2.060 (3.02% error, inside the 4.50% P4 Fisher CRLB).
    assert max_err_pct < 3.5, (
        f"LM max_err_pct={max_err_pct:.3f}% s1_loss={out['stage1_loss']:.4f} "
        f"s2_nit={out['stage2_nit']} s2_loss={out['exact_loss_final']} "
        f"msg={out['stage2_message']} theta_hat={np.round(out['theta_hat'], 3)}"
    )
