#!/usr/bin/env python3
"""Additive exact numerical & mechanistic checks for Propofol v7 (Block 4b).

Does NOT modify results/propofol/propofol_v7_automata_qual_v1.json. Writes an
additive strict-JSON receipt to results/propofol/propofol_v7_block4_exact_checks_v1.json:
  (a) Exact (K+3, K+3) augmented matrix exponential integrating cumulative
      elimination dE_elim/dt = k10 * V1 * c_1 alongside (c_1..c_3, c_e) on
      P5_eisen_load_maint (dt in {1, 5, 30} s) -> mass-balance residual < 1e-14.
  (b) Paired Brownian-path SDE convergence (dt=0.5 ms vs 0.25 ms, 2 seeds) on
      M3_tc_feedback_loop by summing consecutive fine increments (dW_2k + dW_{2k+1}) / sqrt(2).
  (c) Exact matched-PRNG zero-drive null control (occ=0, sig_sh=0, identical keys
      -> max |dCoh| < 1e-14) vs occ=occ_loc, sig_sh=0 with identical keys.
  (d) Pure endogenous adaptation ablation M2_adapt_only_no_shared (sig_sh=0,
      4 seeds 7201..7204) isolating whether M2's +0.0930 coherence requires the
      shared broadband OU drive (tau=100 ms, sig=0.25).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.signal import coherence

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    default_heterog_nmm_params,
    git_head,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_consistent_allometry,
)
from jomission.propofol_public_loaders import PAIR_INDICES_6
from scripts.run_propofol_v7_automata_qual import _make_gen_runner_v7, _smooth_to_2hz

V7_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_automata_qual_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_block4_exact_checks_v1.json"


def _exact_pk_mass_balance(k_e0_per_min: float) -> dict[str, dict[str, float]]:
    pk_p = make_macaque_pk_params_consistent_allometry(6.6, k_e0_per_min=k_e0_per_min)
    A = np.asarray(pk_p.rate_matrix_per_s, dtype=np.float64)
    V = np.asarray(pk_p.volumes_L, dtype=np.float64)
    k_e0 = float(pk_p.k_e0_per_s)
    k10 = -float(np.sum((V[:, None] * A)[:, 0]) / V[0])
    K = A.shape[0]
    out: dict[str, dict[str, float]] = {}

    for dt_s in (1.0, 5.0, 30.0):
        t_s = np.arange(0.0, 5400.0, dt_s)
        u = make_eisen_infusion_mg_s(
            t_s, weight_kg=6.6, load_mg_kg_min=0.40, maint_mg_kg_min=0.20,
            load_end_s=1800.0, maint_end_s=3600.0,
        )
        # Augmented state y = [c_1, c_2, c_3, c_e, E_elim, 1] (K+3 = 6)
        M = np.zeros((K + 3, K + 3), dtype=np.float64)
        M[:K, :K] = A
        M[K, 0] = k_e0
        M[K, K] = -k_e0
        M[K + 1, 0] = k10 * V[0]  # dE_elim/dt = k10 * V1 * c_1
        M[0, K + 2] = 1.0 / V[0]  # input rate / V1 * 1
        E = expm(M * dt_s)
        Phi = E[: K + 2, : K + 2]
        Gamma = E[: K + 2, K + 2]

        st = np.zeros(K + 2, dtype=np.float64)
        for u_val in u:
            st = Phi @ st + Gamma * u_val
        amt_end = float(np.sum(V * st[:K]))
        elim_exact = float(st[K + 1])
        tot_in = float(np.sum(u) * dt_s)
        rel_err = float(abs((amt_end + elim_exact) - tot_in) / max(tot_in, 1e-12))
        out[f"dt_{int(dt_s)}s"] = {
            "total_infused_mg": tot_in,
            "compartment_amount_end_mg": amt_end,
            "exact_cumulative_elim_mg": elim_exact,
            "exact_mass_balance_rel_err": rel_err,
        }
    return out


def _coh_dspec(ha: np.ndarray, hl: np.ndarray, freqs: np.ndarray, L_est: float = 33.0) -> np.ndarray:
    pa_l, pl_l = [], []
    for i, j, _ in PAIR_INDICES_6:
        f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
        _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
        c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
        c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
        sa = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_a, left=0.0, right=0.0), 2.0)
        sl = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l, left=0.0, right=0.0), 2.0)
        pa_l.append(sa)
        pl_l.append(sl)
    return np.mean(np.stack(pl_l) - np.stack(pa_l), axis=0)


def main() -> None:
    t0 = time.time()
    v7 = json.loads(V7_PATH.read_text(encoding="utf-8"))
    b1_prim = v7["block1_leakage_free_obs_and_audit"]["cells_5"]["fano_local_train__nb"]
    b2 = v7["block2_3mech_slowwave"]
    freqs = np.asarray(b2["freqs_hz"], dtype=np.float64)
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    w4_fit = np.asarray(b2["w4_fitted_on_train"], dtype=np.float64)

    # (a) Exact (K+3, K+3) PK mass balance
    pk_exact = _exact_pk_mass_balance(float(b1_prim["k_e0_per_min"]))
    print(f"  (a) Exact PK mass balance: dt=1s={pk_exact['dt_1s']['exact_mass_balance_rel_err']:.2e}, dt=30s={pk_exact['dt_30s']['exact_mass_balance_rel_err']:.2e}")

    # Shared NMM setup matching v7 Block 2
    p = dict(default_heterog_nmm_params())
    p["ec50_ug_ml"] = min(float(b1_prim["ec50"]), 8.0)
    p["hill_n"] = float(b1_prim["hill_n"])
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = float(b1_prim["g_tonic_max"])
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    m3_p = b2["models"]["M3_tc_feedback_loop"]["params"]
    m3_sig = float(b2["models"]["M3_tc_feedback_loop"]["sigma_loc"])
    rn_m3_c = _make_gen_runner_v7("M3_tc_feedback_loop", p, w4_fit, g_tc_re=m3_p["g_tc_re"], g_re_tc=m3_p["g_re_tc"], g_ct=m3_p["g_ct"], dt_ms=0.5)
    rn_m3_f = _make_gen_runner_v7("M3_tc_feedback_loop", p, w4_fit, g_tc_re=m3_p["g_tc_re"], g_re_tc=m3_p["g_re_tc"], g_ct=m3_p["g_ct"], dt_ms=0.25)

    n_ms, burn_ms = 20000, 2000

    # (b) Paired Brownian-path SDE convergence (dt=0.5 vs 0.25)
    ds_c_list, ds_f_list = [], []
    for sd in (7201, 7202):
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
        e_a_f = jax.random.normal(k1, (n_ms, 4, 4))
        s_a_f = jax.random.normal(k2, (n_ms, 4))
        e_l_f = jax.random.normal(k3, (n_ms, 4, 4))
        s_l_f = jax.random.normal(k4, (n_ms, 4))
        # Exact paired coarse increments: sum of two independent N(0,1) / sqrt(2) ~ N(0,1)
        e_a_c = (e_a_f[:, 0::2, :] + e_a_f[:, 1::2, :]) / np.sqrt(2.0)
        s_a_c = (s_a_f[:, 0::2] + s_a_f[:, 1::2]) / np.sqrt(2.0)
        e_l_c = (e_l_f[:, 0::2, :] + e_l_f[:, 1::2, :]) / np.sqrt(2.0)
        s_l_c = (s_l_f[:, 0::2] + s_l_f[:, 1::2]) / np.sqrt(2.0)

        ha_f = np.asarray(rn_m3_f(0.0, 0.0, e_a_f, s_a_f)[burn_ms:], dtype=np.float64)
        hl_f = np.asarray(rn_m3_f(occ_loc, m3_sig, e_l_f, s_l_f)[burn_ms:], dtype=np.float64)
        ha_c = np.asarray(rn_m3_c(0.0, 0.0, e_a_c, s_a_c)[burn_ms:], dtype=np.float64)
        hl_c = np.asarray(rn_m3_c(occ_loc, m3_sig, e_l_c, s_l_c)[burn_ms:], dtype=np.float64)

        ds_f_list.append(_coh_dspec(ha_f, hl_f, freqs))
        ds_c_list.append(_coh_dspec(ha_c, hl_c, freqs))

    ds_f_avg = np.mean(np.stack(ds_f_list), axis=0)
    ds_c_avg = np.mean(np.stack(ds_c_list), axis=0)
    sde_paired = {
        "n_paired_seeds": 2,
        "slow_band_mean_dt_0p5": float(np.mean(ds_c_avg[m_sw])),
        "slow_band_mean_dt_0p25": float(np.mean(ds_f_avg[m_sw])),
        "slow_band_max_abs_diff": float(np.max(np.abs(ds_c_avg[m_sw] - ds_f_avg[m_sw]))),
        "slow_band_abs_mean_diff": float(abs(np.mean(ds_c_avg[m_sw]) - np.mean(ds_f_avg[m_sw]))),
    }
    print(f"  (b) Paired Brownian SDE conv (M3): max_abs={sde_paired['slow_band_max_abs_diff']:.4f}, abs_mean={sde_paired['slow_band_abs_mean_diff']:.4f}")

    # (c) Exact matched-PRNG zero-drive null control (occ=0, sig=0) vs (occ=occ_loc, sig=0)
    k1, k2 = jax.random.split(jax.random.PRNGKey(7201), 2)
    e0 = jax.random.normal(k1, (n_ms, 2, 4))
    s0 = jax.random.normal(k2, (n_ms, 2))
    h0 = np.asarray(rn_m3_c(0.0, 0.0, e0, s0)[burn_ms:], dtype=np.float64)
    h0_same = np.asarray(rn_m3_c(0.0, 0.0, e0, s0)[burn_ms:], dtype=np.float64)
    h_occ_only = np.asarray(rn_m3_c(occ_loc, 0.0, e0, s0)[burn_ms:], dtype=np.float64)
    null_exact_max = float(np.max(np.abs(_coh_dspec(h0, h0_same, freqs))))
    occ_only_max = float(np.max(np.abs(_coh_dspec(h0, h_occ_only, freqs))))
    print(f"  (c) Matched-PRNG null (occ=0, sig=0): max|dCoh|={null_exact_max:.2e} | occ_only (occ=occ_loc, sig=0): max|dCoh|={occ_only_max:.4f}")

    # (d) Pure endogenous adaptation ablation: M2 with sig_sh = 0 (no shared OU drive)
    m2_p = b2["models"]["M2_endog_cort_adapt"]["params"]
    rn_m2 = _make_gen_runner_v7(
        "M2_endog_cort_adapt", p, w4_fit,
        tau_ms=100.0, tau_adapt_ms=m2_p["tau_adapt_ms"], g_adapt=m2_p["g_adapt"], dt_ms=0.5,
    )
    m2_nosh_list = []
    for sd in (7201, 7202, 7203, 7204):
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
        ha = np.asarray(rn_m2(0.0, 0.0, jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2)))[burn_ms:], dtype=np.float64)
        hl = np.asarray(rn_m2(occ_loc, 0.0, jax.random.normal(k3, (n_ms, 2, 4)), jax.random.normal(k4, (n_ms, 2)))[burn_ms:], dtype=np.float64)
        m2_nosh_list.append(_coh_dspec(ha, hl, freqs))
    m2_nosh_avg = np.mean(np.stack(m2_nosh_list), axis=0)
    m2_ablation = {
        "n_seeds": 4,
        "sigma_shared_ou": 0.0,
        "tau_adapt_ms": float(m2_p["tau_adapt_ms"]),
        "g_adapt": float(m2_p["g_adapt"]),
        "delta_slow_mean_no_shared": float(np.mean(m2_nosh_avg[m_sw])),
        "delta_slow_mean_with_shared_v7": float(b2["models"]["M2_endog_cort_adapt"]["delta_slow_mean"]),
        "max_abs_delta_coh_no_shared": float(np.max(np.abs(m2_nosh_avg))),
    }
    print(f"  (d) M2_adapt_only_no_shared (n=4 seeds): dSW={m2_ablation['delta_slow_mean_no_shared']:+.5f} (vs +{m2_ablation['delta_slow_mean_with_shared_v7']:.4f} with shared OU)")

    payload = {
        "schema_version": "jaxfne_research.propofol_v7_block4_exact_checks.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "elapsed_s": float(time.time() - t0),
        "exact_pk_mass_balance_k_plus_3": pk_exact,
        "paired_brownian_sde_convergence_m3": sde_paired,
        "matched_prng_null_controls": {
            "exact_zero_drive_occ0_sig0_max_abs_dcoh": null_exact_max,
            "tonic_conductance_only_occloc_sig0_max_abs_dcoh": occ_only_max,
        },
        "m2_adapt_only_no_shared_ablation": m2_ablation,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
