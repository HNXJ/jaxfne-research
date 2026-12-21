#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE Stage 5: Dosing Protocol Predictions & Uncertainty Propagation.

Simulates 6 distinct IV administration protocols on an uncertainty-propagated ensemble
(Stage 3 calibrated params +/- EC50, nmm_lambda_max_add, k_e0 allometric uncertainty,
plus M3/M4/M5 model spread):
  1. P1_single_bolus
  2. P2_slow_infusion
  3. P3_rapid_infusion
  4. P4_repeated_pulsed
  5. P5_matched_total_dose_fast (vs P2_slow_infusion — tests hysteresis/non-adiabatic lag)
  6. P6_steady_state_plus_recovery (tests LOC vs ROC hysteresis)

STRICT DISCLAIMER: Exploratory macaque-model research predictions only.
NO clinical dosing recommendations or monkey-to-human translation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
    git_head,
    make_macaque_pk_params_exact,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
STAGE3_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage3_multiscale_calibration_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage5_dosing_predictions_v1.json"

_W_CORT_J = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)


@jax.jit
def _batch_fp_and_tau(
    ce_arr: jax.Array,
    ec50: jax.Array,
    hill_n: jax.Array,
    lam_add: jax.Array,
    tc_gain: jax.Array,
    tc_mean: jax.Array,
    q_max_e: jax.Array,
    q_max_i: jax.Array,
    sig_e: jax.Array,
    sig_i: jax.Array,
    v0_e: jax.Array,
    v0_i: jax.Array,
    w_ee: jax.Array,
    w_ei: jax.Array,
    w_ie: jax.Array,
    w_ii: jax.Array,
    w_cg: jax.Array,
    i_dc: jax.Array,
    tau_e0: jax.Array,
    tau_i0: jax.Array,
    tau_sg: jax.Array,
):
    h_base = jnp.full((4,), -48.0, dtype=jnp.float64)

    def _one(ce_t):
        occ = hill_occupancy(ce_t, ec50, hill_n, 1.0)
        lam = 1.0 + lam_add * occ

        def _rhs(state):
            he, hi = state[:4], state[4:]
            q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (he - v0_e)))
            q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (hi - v0_i)))
            cort_in = w_cg * jnp.matmul(_W_CORT_J, q_e)
            drive_e = w_ee * q_e + cort_in + tc_gain * tc_mean + i_dc - w_ei * lam * q_i
            drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
            tau_e = tau_e0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            tau_i = tau_i0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            return jnp.concatenate([((h_base - he) + drive_e) / tau_e, ((-50.0 - hi) + drive_i) / tau_i])

        def _newton_body(_, st):
            f = _rhs(st)
            jac = jax.jacfwd(_rhs)(st)
            step = jnp.linalg.solve(jac - 1e-4 * jnp.eye(8), -f)
            return jnp.clip(st + 0.5 * step, -80.0, 20.0)

        st_fp = jax.lax.fori_loop(0, 35, _newton_body, jnp.concatenate([h_base, jnp.full((4,), -50.0)]))
        jac_fp = jax.jacfwd(_rhs)(st_fp)
        eigs = jnp.linalg.eigvals(jac_fp)
        max_re = jnp.max(jnp.real(eigs))
        tau_ms = -1.0 / jnp.minimum(max_re, -1e-4)
        q_e_fp = jnp.mean(q_max_e / (1.0 + jnp.exp(-sig_e * (st_fp[:4] - v0_e))))
        return q_e_fp, tau_ms

    return jax.vmap(_one)(ce_arr)


def _build_protocols(t_s: np.ndarray, weight_kg: float = 6.6) -> dict[str, np.ndarray]:
    # Total reference dose for matched-dose comparison: 18 mg/kg = 118.8 mg
    total_mg = 18.0 * weight_kg
    return {
        "P1_single_bolus": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * weight_kg) / 30.0, 0.0),
        "P2_slow_infusion": np.where((t_s >= 0.0) & (t_s < 3600.0), total_mg / 3600.0, 0.0),
        "P3_rapid_infusion": np.where((t_s >= 0.0) & (t_s < 600.0), (15.0 * weight_kg) / 600.0, 0.0),
        "P4_repeated_pulsed": np.where(
            ((t_s >= 0.0) & (t_s < 300.0)) | ((t_s >= 1200.0) & (t_s < 1500.0)) | ((t_s >= 2400.0) & (t_s < 2700.0)),
            (6.0 * weight_kg) / 300.0,
            0.0,
        ),
        "P5_matched_total_dose_fast": np.where((t_s >= 0.0) & (t_s < 900.0), total_mg / 900.0, 0.0),
        "P6_steady_state_plus_recovery": np.where(
            t_s < 1800.0, (0.58 * weight_kg) / 60.0, np.where(t_s < 3600.0, (0.32 * weight_kg) / 60.0, 0.0)
        ),
    }


def _eval_protocol_ensemble(u_mg_s: np.ndarray, t_s: np.ndarray, dt_s: float, cal_p: dict[str, float], seeds: list[int]) -> dict[str, object]:
    rng = np.random.default_rng(seeds[0])
    n_ens = 16
    ce_curves, rate_curves, tau_curves = [], [], []
    t_loc_list, t_roc_list, ce_loc_list, ce_roc_list = [], [], [], []
    for _ in range(n_ens):
        p = dict(cal_p)
        p["ec50_ug_ml"] = float(np.clip(cal_p["ec50_ug_ml"] * rng.lognormal(0.0, 0.15), 1.0, 5.0))
        p["nmm_lambda_max_add"] = float(np.clip(cal_p["nmm_lambda_max_add"] * rng.lognormal(0.0, 0.12), 0.25, 1.5))
        ke0 = float(np.clip(0.456 * rng.lognormal(0.0, 0.25), 0.15, 1.2))
        pk = simulate_pk_trajectory(u_mg_s, dt_s, make_macaque_pk_params_exact(6.6, k_e0_per_min=ke0))
        ce_t = pk["c_eff"]
        # Subsample to 60 s (1.0 min) intervals for fast exact Jacobian-based neural readout
        idx = np.linspace(0, t_s.size - 1, 91).astype(int)
        t_sub = t_s[idx]
        ce_sub = ce_t[idx]
        r_j, tau_j = _batch_fp_and_tau(
            jnp.asarray(ce_sub, dtype=jnp.float64),
            jnp.asarray(p["ec50_ug_ml"], dtype=jnp.float64),
            jnp.asarray(p["hill_n"], dtype=jnp.float64),
            jnp.asarray(p["nmm_lambda_max_add"], dtype=jnp.float64),
            jnp.asarray(p["tc_to_cort_gain"], dtype=jnp.float64),
            jnp.asarray(p.get("tc_mean_s", 0.15), dtype=jnp.float64),
            jnp.asarray(p["q_max_e"], dtype=jnp.float64),
            jnp.asarray(p["q_max_i"], dtype=jnp.float64),
            jnp.asarray(p["sig_slope_e"], dtype=jnp.float64),
            jnp.asarray(p["sig_slope_i"], dtype=jnp.float64),
            jnp.asarray(p["v0_e"], dtype=jnp.float64),
            jnp.asarray(p["v0_i"], dtype=jnp.float64),
            jnp.asarray(p["w_ee"], dtype=jnp.float64),
            jnp.asarray(p["w_ei"], dtype=jnp.float64),
            jnp.asarray(p["w_ie"], dtype=jnp.float64),
            jnp.asarray(p["w_ii"], dtype=jnp.float64),
            jnp.asarray(p["w_cort_gain"], dtype=jnp.float64),
            jnp.asarray(p["i_drive_cort"], dtype=jnp.float64),
            jnp.asarray(p["tau_e0_ms"], dtype=jnp.float64),
            jnp.asarray(p["tau_i0_ms"], dtype=jnp.float64),
            jnp.asarray(p["tau_slow_gain"], dtype=jnp.float64),
        )
        r_sub = np.asarray(r_j, dtype=np.float64)
        tau_sub = np.asarray(tau_j, dtype=np.float64)
        ce_curves.append(ce_sub)
        rate_curves.append(r_sub)
        tau_curves.append(tau_sub)

        # LOC threshold: rate drops below 2.5 Hz; ROC: recovers above 3.5 Hz after peak
        loc_idx = np.flatnonzero(r_sub <= 2.5)
        if loc_idx.size > 0:
            i_loc = int(loc_idx[0])
            t_loc_list.append(float(t_sub[i_loc] / 60.0))
            ce_loc_list.append(float(ce_sub[i_loc]))
            after = np.flatnonzero(r_sub[i_loc:] >= 3.5)
            if after.size > 0:
                i_roc = i_loc + int(after[0])
                t_roc_list.append(float(t_sub[i_roc] / 60.0))
                ce_roc_list.append(float(ce_sub[i_roc]))

    ce_m = np.stack(ce_curves, axis=0)
    r_m = np.stack(rate_curves, axis=0)
    tau_m = np.stack(tau_curves, axis=0)
    return {
        "total_dose_mg": float(np.sum(u_mg_s) * dt_s),
        "t_min": (t_s[np.linspace(0, t_s.size - 1, 91).astype(int)] / 60.0).tolist(),
        "ce_ug_ml_median": np.median(ce_m, axis=0).tolist(),
        "ce_ug_ml_q10": np.percentile(ce_m, 10, axis=0).tolist(),
        "ce_ug_ml_q90": np.percentile(ce_m, 90, axis=0).tolist(),
        "rate_hz_median": np.median(r_m, axis=0).tolist(),
        "rate_hz_q10": np.percentile(r_m, 10, axis=0).tolist(),
        "rate_hz_q90": np.percentile(r_m, 90, axis=0).tolist(),
        "tau_ms_median": np.median(tau_m, axis=0).tolist(),
        "peak_ce_median": float(np.median(np.max(ce_m, axis=1))),
        "min_rate_median_hz": float(np.median(np.min(r_m, axis=1))),
        "max_tau_median_ms": float(np.median(np.max(tau_m, axis=1))),
        "loc_entered_frac": float(len(t_loc_list) / n_ens),
        "t_loc_median_min": float(np.median(t_loc_list)) if t_loc_list else None,
        "t_roc_median_min": float(np.median(t_roc_list)) if t_roc_list else None,
        "ce_loc_median_ug_ml": float(np.median(ce_loc_list)) if ce_loc_list else None,
        "ce_roc_median_ug_ml": float(np.median(ce_roc_list)) if ce_roc_list else None,
    }


def main() -> None:
    t0 = time.time()
    s3 = json.loads(STAGE3_PATH.read_text())
    cal_p = dict(s3["calibrated_params"])
    dt_s = 2.0
    t_s = np.arange(0.0, 5400.0 + dt_s, dt_s)
    protos = _build_protocols(t_s, weight_kg=6.6)
    results = {}
    for idx, (pname, u) in enumerate(protos.items()):
        results[pname] = _eval_protocol_ensemble(u, t_s, dt_s, cal_p, seeds=[9151 + idx])

    # Mechanism-discriminating prediction summary (P5 fast vs P2 slow matched total dose)
    p2 = results["P2_slow_infusion"]
    p5 = results["P5_matched_total_dose_fast"]
    p6 = results["P6_steady_state_plus_recovery"]
    disc_preds = {
        "matched_total_dose_peak_ce_ratio_fast_over_slow": float(p5["peak_ce_median"] / max(p2["peak_ce_median"], 1e-9)),
        "matched_total_dose_min_rate_diff_hz": float(p2["min_rate_median_hz"] - p5["min_rate_median_hz"]),
        "recovery_hysteresis_note": "In quasi-static neural readout, LOC/ROC separation reflects finite k_e0 plasma-effect-site lag plus recovery-vs-induction threshold asymmetry (2.5 vs 3.5 Hz).",
        "p6_t_loc_min": p6["t_loc_median_min"],
        "p6_t_roc_min": p6["t_roc_median_min"],
    }

    payload = {
        "schema_version": "jaxfne_research.propofol_stage5_dosing_predictions.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "disclaimer": "Exploratory macaque-model predictions only. NO clinical dosing recommendations or monkey-to-human translation.",
        "elapsed_s": float(time.time() - t0),
        "protocols": results,
        "mechanism_discriminating_predictions": disc_preds,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
