#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE Stage 1: Component Qualification & Liang PE Dissection.

1A: PK/PD interface audit (exact mass conservation on repaired matrix vs legacy prototype
    bug, rk4 vs exp integrator invariance, Hill PD exact derivative & saturation checks).
1B: Soplata (2017) TC-RE reconciliation audit (alpha peak emergence & exact delta between
    reconciled L1_clean equations and legacy prototype k3_p / v_t_re bugs).
1C: Liang (2015) permutation-entropy dissection across 5 controls (NO tuning away):
    (1) Literal adiabatic 1st-order SDE (raw 100 Hz, m=6, tau=1) -> reproduces flat ~0.93.
    (2) Bandpass observation filter (0.5-30 Hz, 0.5-45 Hz) on adiabatic SDE.
    (3) Embedding (m, tau) & sampling/dt (fs in {50, 100, 200}, dt in {0.1, 0.02} ms).
    (4) Non-adiabatic 2nd-order alpha-function synaptic PSP SDE (same Table A params).
    (5) Noise-amplitude sweep (alpha_noise in {0.002, 0.01, 0.05}).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, filtfilt

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    bispectral_sfs,
    git_head,
    init_soplata_state,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    make_soplata_tc_runner,
    permutation_entropy,
    simulate_liang_adiabatic_epoch,
    simulate_liang_second_order_epoch,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage1_component_qual_v1.json"


def _spectral_peak_hz(sig: np.ndarray, fs_hz: float = 1000.0, fmin: float = 4.0, fmax: float = 30.0) -> tuple[float, float]:
    x = np.asarray(sig, dtype=np.float64) - np.mean(sig)
    spec = np.fft.rfft(x * np.hanning(x.size))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
    psd = (np.abs(spec) ** 2) / max(x.size, 1)
    m = (freqs >= fmin) & (freqs <= fmax)
    idx = np.argmax(psd[m])
    peak_f = float(freqs[m][idx])
    alpha_m = (freqs >= 8.0) & (freqs <= 14.0)
    alpha_frac = float(np.sum(psd[alpha_m]) / max(float(np.sum(psd[m])), 1e-18))
    return peak_f, alpha_frac


def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    hi_c = min(hi, 0.45 * fs)
    b, a = butter(3, [lo / (0.5 * fs), hi_c / (0.5 * fs)], btype="band")
    return filtfilt(b, a, np.asarray(x, dtype=np.float64))


def _mass_balance_err(u_mg_s: np.ndarray, st: np.ndarray, dt_s: float, pk_params) -> dict[str, float]:
    vols = np.asarray(pk_params.volumes_L, dtype=np.float64)
    cl1 = float(-pk_params.rate_matrix_per_s[0, 0] - pk_params.rate_matrix_per_s[1, 0] * vols[1] / vols[0] - pk_params.rate_matrix_per_s[2, 0] * vols[2] / vols[0]) * vols[0]
    # True Cl1 = k10 * V1 (using exact elimination rate from column sum of mass matrix V A V^-1)
    A = np.asarray(pk_params.rate_matrix_per_s, dtype=np.float64)
    col_sum_mass = (vols @ A)  # should equal [-Cl1, 0, 0] for mass-conserving matrix!
    mass_t = st[:, :3] @ vols
    # Cumulative drug infused minus excreted (using k10 from first row + transfers in mass basis)
    k10_true = (0.443 / 60.0) * ((70.0 / 6.6) ** 0.25)
    cl1_true = k10_true * vols[0]
    net_in = np.cumsum(u_mg_s - cl1_true * st[:, 0]) * dt_s
    abs_err = np.abs(mass_t - net_in)
    rel_err = float(np.max(abs_err) / max(float(np.max(np.abs(mass_t))), 1e-12))
    return {
        "max_mass_mg": float(np.max(mass_t)),
        "max_mass_balance_abs_err_mg": float(np.max(abs_err)),
        "max_mass_balance_rel_err": rel_err,
        "mass_matrix_col_sums_L_per_s": [float(x) for x in col_sum_mass.tolist()],
        "non_conservation_norm_L_per_s": float(np.linalg.norm(col_sum_mass[1:])),
    }


def main() -> None:
    t0 = time.time()

    # --- 1A: PK/PD Interface Audit ---
    dt_s = 1.0
    t_s = np.arange(0.0, 5400.0, dt_s)
    u_nhp1 = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    pk_exact = make_macaque_pk_params_exact(weight_kg=6.6, legacy_buggy_matrix=False)
    pk_legacy = make_macaque_pk_params_exact(weight_kg=6.6, legacy_buggy_matrix=True)
    tr_exp = simulate_pk_trajectory(u_nhp1, dt_s, pk_exact, integrator="exp")
    tr_rk4 = simulate_pk_trajectory(u_nhp1, dt_s, pk_exact, integrator="rk4")
    tr_leg = simulate_pk_trajectory(u_nhp1, dt_s, pk_legacy, integrator="exp")
    mb_exact = _mass_balance_err(u_nhp1, tr_exp["states"], dt_s, pk_exact)
    mb_leg = _mass_balance_err(u_nhp1, tr_leg["states"], dt_s, pk_legacy)
    rk4_vs_exp_max = float(np.max(np.abs(tr_exp["c_eff"] - tr_rk4["c_eff"])))
    hill_grad_1 = float(jax.grad(lambda c: hill_occupancy(c, 2.2, 2.2, 1.0))(jnp.array(2.2, dtype=jnp.float64)))
    hill_grad_analytic = float(2.2 / (4.0 * 2.2))  # n / (4 * EC50) at c = EC50
    part_1a = {
        "exact_mass_conserving": {
            "peak_ce_ug_ml": float(np.max(tr_exp["c_eff"])),
            "ce_at_30min": float(tr_exp["c_eff"][1800]),
            "ce_at_60min": float(tr_exp["c_eff"][3600]),
            "ce_at_90min": float(tr_exp["c_eff"][-1]),
            **mb_exact,
        },
        "legacy_prototype_bug": {
            "peak_ce_ug_ml": float(np.max(tr_leg["c_eff"])),
            "ce_at_30min": float(tr_leg["c_eff"][1800]),
            "ce_at_60min": float(tr_leg["c_eff"][3600]),
            "ce_at_90min": float(tr_leg["c_eff"][-1]),
            **mb_leg,
        },
        "rk4_vs_exp_max_abs_diff_ug_ml": rk4_vs_exp_max,
        "hill_grad_at_ec50_jax": hill_grad_1,
        "hill_grad_at_ec50_analytic": hill_grad_analytic,
        "hill_grad_abs_err": abs(hill_grad_1 - hill_grad_analytic),
    }

    # --- 1B: Soplata (2017) TC-RE Reconciliation Audit ---
    runner_canon = make_soplata_tc_runner(n_tc=16, n_re=16, dt_ms=0.01, legacy_proto_bugs=False)
    runner_proto = make_soplata_tc_runner(n_tc=16, n_re=16, dt_ms=0.01, legacy_proto_bugs=True)
    st0 = init_soplata_state(n_tc=16, n_re=16, seed=9101)
    n_ms = 2500
    part_1b = {}
    for label, spm_val in (("awake_spm1", 1.0), ("propofol_spm2", 2.0), ("deep_spm4", 4.0)):
        spm_a = jnp.full((n_ms,), spm_val, dtype=jnp.float64)
        gh_a = jnp.full((n_ms,), 0.0032, dtype=jnp.float64)
        itc_a = jnp.full((n_ms,), 0.30, dtype=jnp.float64)
        ire_a = jnp.full((n_ms,), 0.25, dtype=jnp.float64)
        vc, src, _ = runner_canon(st0, spm_a, gh_a, itc_a, ire_a)
        vp, srp, _ = runner_proto(st0, spm_a, gh_a, itc_a, ire_a)
        vc_np, src_np = np.asarray(vc)[500:], np.asarray(src)[500:]
        vp_np, srp_np = np.asarray(vp)[500:], np.asarray(srp)[500:]
        f_c, af_c = _spectral_peak_hz(vc_np, fs_hz=1000.0)
        f_p, af_p = _spectral_peak_hz(vp_np, fs_hz=1000.0)
        part_1b[label] = {
            "canonical_l1_clean": {"mean_rate_hz": float(np.mean(src_np)), "peak_hz": f_c, "alpha_frac": af_c, "v_std_mV": float(np.std(vc_np))},
            "legacy_proto_bugs": {"mean_rate_hz": float(np.mean(srp_np)), "peak_hz": f_p, "alpha_frac": af_p, "v_std_mV": float(np.std(vp_np))},
            "rate_diff_hz": float(np.mean(src_np) - np.mean(srp_np)),
            "peak_diff_hz": float(f_c - f_p),
        }

    # --- 1C: Liang (2015) Permutation-Entropy 5-Control Dissection ---
    states_lam = (("awake", 1.0), ("loc", 1.49), ("recovery", 1.15))
    n_samples = 2000  # 20 s at 100 Hz
    keys = [jax.random.PRNGKey(9110 + i) for i in range(3)]

    def _run_adiab_set(lam_v: float, alpha_v: float, dt_ms: float, fs_hz: float, sd_idx: int) -> np.ndarray:
        inner = max(1, int(round((1000.0 / fs_hz) / dt_ms)))
        ns = int(round(20.0 * fs_hz))
        return np.asarray(simulate_liang_adiabatic_epoch(jnp.array(lam_v), jnp.array(alpha_v), dt_ms, inner, ns, keys[sd_idx]))

    def _run_2nd_set(lam_v: float, alpha_v: float, dt_ms: float, fs_hz: float, sd_idx: int) -> np.ndarray:
        inner = max(1, int(round((1000.0 / fs_hz) / dt_ms)))
        ns = int(round(20.0 * fs_hz))
        return np.asarray(simulate_liang_second_order_epoch(jnp.array(lam_v), jnp.array(alpha_v), dt_ms, inner, ns, keys[sd_idx]))

    part_1c: dict[str, object] = {}
    # Control 1 & 2: Literal adiabatic raw + bandpass
    c1, c2_30, c2_45 = {}, {}, {}
    c1_sfs = {}
    for i, (sname, lv) in enumerate(states_lam):
        x = _run_adiab_set(lv, 0.01, 0.1, 100.0, i)
        c1[sname] = permutation_entropy(x, m=6, tau=1)
        c1_sfs[sname] = {"literal_eq9": bispectral_sfs(x, fs=100.0, literal_eq9=True), "standard_rampil": bispectral_sfs(x, fs=100.0, literal_eq9=False)}
        c2_30[sname] = permutation_entropy(_bandpass(x, 100.0, 0.5, 30.0), m=6, tau=1)
        c2_45[sname] = permutation_entropy(_bandpass(x, 100.0, 0.5, 45.0), m=6, tau=1)
    part_1c["C1_literal_adiabatic_raw_m6_tau1"] = {"pe": c1, "sfs": c1_sfs, "drop_awake_minus_loc": float(c1["awake"] - c1["loc"])}
    part_1c["C2_adiabatic_bandpass_0p5_30"] = {"pe": c2_30, "drop_awake_minus_loc": float(c2_30["awake"] - c2_30["loc"])}
    part_1c["C2_adiabatic_bandpass_0p5_45"] = {"pe": c2_45, "drop_awake_minus_loc": float(c2_45["awake"] - c2_45["loc"])}

    # Control 3: Embedding (m, tau) & sampling/dt
    c3 = {}
    for m_v, tau_v in ((3, 1), (4, 1), (6, 2), (6, 4)):
        vals = {}
        for i, (sname, lv) in enumerate(states_lam):
            x = _run_adiab_set(lv, 0.01, 0.1, 100.0, i)
            vals[sname] = permutation_entropy(x, m=m_v, tau=tau_v)
        c3[f"m{m_v}_tau{tau_v}"] = {"pe": vals, "drop_awake_minus_loc": float(vals["awake"] - vals["loc"])}
    for fs_v, dt_v in ((50.0, 0.1), (200.0, 0.1), (100.0, 0.02)):
        vals = {}
        for i, (sname, lv) in enumerate(states_lam):
            x = _run_adiab_set(lv, 0.01, dt_v, fs_v, i)
            vals[sname] = permutation_entropy(x, m=6, tau=1)
        c3[f"fs{int(fs_v)}_dt{dt_v}"] = {"pe": vals, "drop_awake_minus_loc": float(vals["awake"] - vals["loc"])}
    part_1c["C3_embedding_and_sampling_controls"] = c3

    # Control 4: Non-adiabatic 2nd-order alpha-function synaptic PSP SDE
    c4_raw, c4_bp, c4_sfs, c4_finite = {}, {}, {}, {}
    for i, (sname, lv) in enumerate(states_lam):
        x2 = _run_2nd_set(lv, 0.01, 0.05, 100.0, i)
        c4_finite[sname] = bool(np.all(np.isfinite(x2)))
        c4_raw[sname] = permutation_entropy(x2, m=6, tau=1)
        c4_bp[sname] = permutation_entropy(_bandpass(x2, 100.0, 0.5, 30.0), m=6, tau=1)
        c4_sfs[sname] = {"literal_eq9": bispectral_sfs(x2, fs=100.0, literal_eq9=True), "standard_rampil": bispectral_sfs(x2, fs=100.0, literal_eq9=False)}
    part_1c["C4_nonadiabatic_2nd_order_psp"] = {
        "all_finite": all(c4_finite.values()),
        "pe_raw": c4_raw,
        "pe_bp_0p5_30": c4_bp,
        "sfs": c4_sfs,
        "drop_raw_awake_minus_loc": float(c4_raw["awake"] - c4_raw["loc"]),
        "drop_bp_awake_minus_loc": float(c4_bp["awake"] - c4_bp["loc"]),
    }

    # Control 5: Noise-amplitude sweep on both adiabatic and 2nd-order
    c5 = {}
    for a_v in (0.002, 0.01, 0.05):
        va, v2 = {}, {}
        for i, (sname, lv) in enumerate(states_lam):
            va[sname] = permutation_entropy(_run_adiab_set(lv, a_v, 0.1, 100.0, i), m=6, tau=1)
            v2[sname] = permutation_entropy(_run_2nd_set(lv, a_v, 0.05, 100.0, i), m=6, tau=1)
        c5[f"alpha_{a_v}"] = {
            "adiabatic_pe": va,
            "adiabatic_drop": float(va["awake"] - va["loc"]),
            "second_order_pe": v2,
            "second_order_drop": float(v2["awake"] - v2["loc"]),
        }
    part_1c["C5_noise_amplitude_controls"] = c5

    payload = {
        "schema_version": "jaxfne_research.propofol_stage1_component_qual.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "elapsed_s": float(time.time() - t0),
        "part_1a_pkpd_audit": part_1a,
        "part_1b_soplata_tc_audit": part_1b,
        "part_1c_liang_pe_dissection": part_1c,
        "published_liang_pe_target": {"awake": 0.93, "loc": 0.80, "recovery": 0.89},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
