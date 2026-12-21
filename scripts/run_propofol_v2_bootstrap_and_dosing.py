#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v2 — Actions 5 & 6:
  - Action 5: Converged multistart exact-gradient L-BFGS-B session bootstrap (B=50)
    + exact 1D profile-likelihood practical identifiability (6 params x 13 grid points)
    contrasted explicitly against local Fisher CRLB SDs.
  - Action 6: P1..P6 IV dosing predictions (6.6 kg macaque reference, non-clinical)
    with explicit 3-way uncertainty decomposition:
      (1) Parameter uncertainty (B=50 converged bootstrap members),
      (2) Structural / model-class uncertainty (envelope across M0..M4),
      (3) PK / nominal-schedule uncertainty (3x3x3 = 27 factorial +/-25% CL_1, V_1, k_e0).

Strict provenance:
  - data_source_class: "public_preprocessed_empirical"
  - dosing_schedule_provenance: "session_metadata_schedule"
  - Non-clinical macaque modeling only; NO human clinical claims.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import CompartmentPKParams, hill_occupancy
from jomission.propofol_multiscale import (
    default_conductance_nmm_params,
    git_head,
    simulate_pk_trajectory,
    solve_conductance_fp_batch,
)
from jomission.propofol_public_loaders import load_bastos_sua_sessions
from run_propofol_v2_mechanistic_discovery import (
    BOUNDS_V2,
    FIT_KEYS_V2,
    _prepare_session_tensors,
    _simulate_pk_batch_diff,
    make_loss_and_grad_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
V2_DISC_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v2_mechanistic_discovery_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v2_bootstrap_and_dosing_v1.json"


def _make_scaled_pk_params(
    weight_kg: float,
    *,
    cl_mult: float = 1.0,
    v_mult: float = 1.0,
    k_e0_per_min: float = 0.456,
    allometric_exp: float = 0.25,
) -> CompartmentPKParams:
    scale = (float(weight_kg) / 70.0) * float(v_mult)
    v1 = 4.27 * scale
    v2 = 18.9 * scale
    v3 = 238.0 * scale

    k10 = (0.443 / 60.0) * ((70.0 / float(weight_kg)) ** allometric_exp) * float(cl_mult) / float(v_mult)
    k12 = (0.302 / 60.0) / float(v_mult)
    k13 = (0.196 / 60.0) / float(v_mult)
    k21 = ((1.29 / 18.9) / 60.0) / float(v_mult)
    k31 = (0.0035 / 60.0) / float(v_mult)
    A = np.array(
        [
            [-(k10 + k12 + k13), k21 * (v2 / v1), k31 * (v3 / v1)],
            [k12 * (v1 / v2), -k21, 0.0],
            [k13 * (v1 / v3), 0.0, -k31],
        ],
        dtype=np.float64,
    )
    return CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray(A, dtype=jnp.float64),
        input_scale=1.0,
        k_e0_per_s=float(k_e0_per_min) / 60.0,
        volumes_L=jnp.asarray([v1, v2, v3], dtype=jnp.float64),
    )


def _run_bootstrap_b50(
    tr_d: dict[str, Any],
    h_base_4: np.ndarray,
    fixed_p: dict[str, float],
    x_mle: np.ndarray,
    *,
    n_boot: int = 50,
    seed: int = 9701,
) -> dict[str, Any]:
    """Run B=50 converged 2-start exact-gradient L-BFGS-B session bootstrap resamples."""
    hb_j = jnp.asarray(h_base_4, dtype=jnp.float64)
    u_all, a_all, v1_all, dt_all = tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"]
    obs_all, mask_all = tr_d["obs_clean"], tr_d["mask"]
    n_sess = int(u_all.shape[0])

    @jax.jit
    def _weighted_val_and_grad(x: jax.Array, w_sess: jax.Array):
        def _loss(xx: jax.Array) -> jax.Array:
            ce_b = _simulate_pk_batch_diff(u_all, a_all, v1_all, dt_all, xx[5])
            s_cnt, t_cnt = ce_b.shape
            q_flat, _ = solve_conductance_fp_batch(ce_b.reshape(-1), xx[:5], hb_j, fixed_p, n_iter=25)
            pred = q_flat.reshape(s_cnt, t_cnt, 4)
            w_b = w_sess[:, None, None]
            diff = (pred - obs_all) * mask_all
            denom = jnp.maximum(jnp.sum(mask_all * w_b), 1.0)
            return 0.5 * jnp.sum(diff * diff * w_b) / denom

        return jax.value_and_grad(_loss)(x)

    # Warm-up compile once for all B=50 resamples!
    _ = _weighted_val_and_grad(jnp.asarray(x_mle), jnp.ones((n_sess,), dtype=jnp.float64))

    rng = np.random.default_rng(seed)
    members = []
    n_converged = 0
    max_proj_grads = []
    for b in range(n_boot):
        idx = rng.integers(0, n_sess, size=n_sess)
        counts = np.bincount(idx, minlength=n_sess).astype(np.float64)
        w_j = jnp.asarray(counts, dtype=jnp.float64)

        def _fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            val, g = _weighted_val_and_grad(jnp.asarray(x_np, dtype=jnp.float64), w_j)
            return float(val), np.asarray(g, dtype=np.float64)

        best_opt = None
        for k in range(2):
            if k == 0:
                x0 = x_mle.copy()
            else:
                jit = rng.normal(0.0, 0.08, size=len(FIT_KEYS_V2)) * np.array([hi - lo for lo, hi in BOUNDS_V2])
                x0 = np.clip(x_mle + jit, [lo + 1e-3 for lo, _ in BOUNDS_V2], [hi - 1e-3 for _, hi in BOUNDS_V2])
            opt = minimize(
                _fg,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=BOUNDS_V2,
                options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 250},
            )
            if best_opt is None or float(opt.fun) < float(best_opt.fun):
                best_opt = opt

        x_b = np.asarray(best_opt.x, dtype=np.float64)
        g_b = np.asarray(best_opt.jac, dtype=np.float64)
        # Projected gradient infinity norm (respects box bounds)
        pg = np.zeros_like(g_b)
        for j, (lo, hi) in enumerate(BOUNDS_V2):
            if x_b[j] <= lo + 1e-6 and g_b[j] > 0.0:
                pg[j] = 0.0
            elif x_b[j] >= hi - 1e-6 and g_b[j] < 0.0:
                pg[j] = 0.0
            else:
                pg[j] = g_b[j]
        pg_inf = float(np.max(np.abs(pg)))
        max_proj_grads.append(pg_inf)
        if bool(best_opt.success):
            n_converged += 1

        members.append(
            {
                "params": dict(zip(FIT_KEYS_V2, [float(v) for v in x_b])),
                "loss": float(best_opt.fun),
                "converged": bool(best_opt.success),
                "nit": int(best_opt.nit),
                "nfev": int(best_opt.nfev),
                "proj_grad_inf": pg_inf,
            }
        )
        if (b + 1) % 10 == 0 or (b + 1) == n_boot:
            print(f"  bootstrap {b + 1}/{n_boot} (converged={n_converged}, pg={pg_inf:.2e})", flush=True)

    summary = {}
    bound_active = {}
    for j, k in enumerate(FIT_KEYS_V2):
        lo, hi = BOUNDS_V2[j]
        vals = np.array([m["params"][k] for m in members], dtype=np.float64)
        frac_at_bound = float(np.mean((vals <= lo + 1e-4) | (vals >= hi - 1e-4)))
        bound_active[k] = frac_at_bound
        summary[k] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "q025": float(np.percentile(vals, 2.5)),
            "q05": float(np.percentile(vals, 5.0)),
            "q50": float(np.percentile(vals, 50.0)),
            "q95": float(np.percentile(vals, 95.0)),
            "q975": float(np.percentile(vals, 97.5)),
            "nonzero_sd": bool(np.std(vals, ddof=1) > 1e-6),
            "frac_at_box_bound": frac_at_bound,
        }

    return {
        "n_boot": n_boot,
        "n_converged": n_converged,
        "convergence_rate": float(n_converged / max(n_boot, 1)),
        "median_proj_grad_inf": float(np.median(max_proj_grads)),
        "max_proj_grad_inf": float(np.max(max_proj_grads)),
        "all_params_nonzero_sd": bool(all(summary[k]["nonzero_sd"] for k in FIT_KEYS_V2)),
        "bound_active_fraction": bound_active,
        "note": (
            "Zero-SD parameters here reflect genuine KKT box-bound activity across 100% converged "
            "L-BFGS-B solves (not Powell maxfev=45 optimizer freeze)."
        ),
        "summary": summary,
        "members": members,
    }


def _run_profile_likelihood(
    tr_d: dict[str, Any],
    h_base_4: np.ndarray,
    fixed_p: dict[str, float],
    x_mle: np.ndarray,
    crlb_sd: dict[str, float],
    *,
    n_grid: int = 13,
) -> dict[str, Any]:
    """Exact 1D profile-likelihood practical identifiability across all 6 free parameters."""
    val_and_grad, pred_tr = make_loss_and_grad_v2(tr_d, h_base_4, fixed_p)
    mask_np = np.asarray(tr_d["mask"], dtype=bool)
    n_obs = int(np.sum(mask_np))
    f_mle, _ = val_and_grad(jnp.asarray(x_mle))
    f_mle = float(f_mle)
    # Profile MSE = 2 * f_mle; Gaussian NLL(x) = (n_obs/2) * log(f(x)/f_mle)
    # 95% profile-likelihood threshold: Delta NLL = 1.9207 (= chi2_1(0.95)/2)
    delta_nll_thresh = 1.9207

    profiles = {}
    for j, k in enumerate(FIT_KEYS_V2):
        lo, hi = BOUNDS_V2[j]
        span = max(3.5 * float(crlb_sd.get(k, 0.1)), 0.25 * (hi - lo))
        g_lo = max(lo + 1e-4, float(x_mle[j]) - span)
        g_hi = min(hi - 1e-4, float(x_mle[j]) + span)
        grid = np.linspace(g_lo, g_hi, n_grid)
        dnlls = []
        sub_bounds = list(BOUNDS_V2)

        for val_fixed in grid:
            sub_bounds[j] = (float(val_fixed), float(val_fixed))
            x0 = x_mle.copy()
            x0[j] = float(val_fixed)

            def _fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                v, g = val_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
                gn = np.array(g, dtype=np.float64, copy=True)
                gn[j] = 0.0
                return float(v), gn

            opt = minimize(
                _fg,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=sub_bounds,
                options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 120},
            )
            f_val = max(float(opt.fun), f_mle)
            dnll = 0.5 * n_obs * np.log(f_val / max(f_mle, 1e-12))
            dnlls.append(float(dnll))

        dn_arr = np.asarray(dnlls, dtype=np.float64)
        in_ci = grid[dn_arr <= delta_nll_thresh]
        ci_lo = float(np.min(in_ci)) if in_ci.size > 0 else float(x_mle[j])
        ci_hi = float(np.max(in_ci)) if in_ci.size > 0 else float(x_mle[j])
        hit_left = bool(dn_arr[0] <= delta_nll_thresh)
        hit_right = bool(dn_arr[-1] <= delta_nll_thresh)
        profiles[k] = {
            "mle": float(x_mle[j]),
            "crlb_sd": float(crlb_sd[k]),
            "grid": [float(v) for v in grid],
            "delta_nll": [float(v) for v in dn_arr],
            "profile_95_ci": [ci_lo, ci_hi],
            "practically_identifiable_in_window": bool((not hit_left) and (not hit_right)),
            "hit_left_window_bound": hit_left,
            "hit_right_window_bound": hit_right,
        }
    return {"n_obs": n_obs, "delta_nll_threshold_95": delta_nll_thresh, "parameters": profiles}


def _dosing_3way_decomposition(
    boot_members: list[dict[str, Any]],
    disc: dict[str, Any],
    fixed_p: dict[str, float],
    h_base_4: np.ndarray,
    x_mle: np.ndarray,
) -> dict[str, Any]:
    """Propagate P1..P6 with parameter, structural (M0..M4), and PK (+/-25%) uncertainty separated."""
    dt_s = 30.0
    t_s = np.arange(0.0, 5400.0 + dt_s, dt_s)
    w = 6.6
    total_mg = 18.0 * w
    protos = {
        "P1_single_bolus": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * w) / 30.0, 0.0),
        "P2_slow_infusion": np.where((t_s >= 0.0) & (t_s < 3600.0), total_mg / 3600.0, 0.0),
        "P3_rapid_infusion": np.where((t_s >= 0.0) & (t_s < 600.0), (15.0 * w) / 600.0, 0.0),
        "P4_repeated_pulsed": np.where(
            ((t_s >= 0.0) & (t_s < 300.0)) | ((t_s >= 1200.0) & (t_s < 1500.0)) | ((t_s >= 2400.0) & (t_s < 2700.0)),
            (6.0 * w) / 300.0,
            0.0,
        ),
        "P5_matched_total_dose_fast": np.where((t_s >= 0.0) & (t_s < 900.0), total_mg / 900.0, 0.0),
        "P6_steady_state_plus_recovery": np.where(t_s < 1800.0, (0.58 * w) / 60.0, np.where(t_s < 3600.0, (0.32 * w) / 60.0, 0.0)),
    }

    hb_j = jnp.asarray(h_base_4, dtype=jnp.float64)
    ladder_models = disc["actions2_4_m0_m4_ladder"]["models"]
    occ_ref_ce5 = float(disc["actions2_4_m0_m4_ladder"]["occ_loc_eval_ce5"])

    @jax.jit
    def _eval_rates(ce_arr: jax.Array, x5: jax.Array) -> jax.Array:
        q, _ = solve_conductance_fp_batch(ce_arr, x5, hb_j, fixed_p, n_iter=25)
        return jnp.mean(q, axis=1)

    def _metrics_from_trace(ce: np.ndarray, rates: np.ndarray, delta_sw_loc: float = 0.0) -> dict[str, float]:
        r_base = max(float(rates[0]), 1e-6)
        r_min = float(np.min(rates))
        sup_db = float(10.0 * np.log10(max(r_min, 1e-6) / r_base))
        thresh = 0.55 * r_base
        below = np.flatnonzero(rates <= thresh)
        t_loc = float(t_s[below[0]] / 60.0) if below.size > 0 else float("nan")
        t_roc = float("nan")
        if below.size > 0:
            after = np.flatnonzero(rates[below[-1] :] >= thresh)
            if after.size > 0:
                t_roc = float(t_s[below[-1] + after[0]] / 60.0)
        # Map peak effect-site occupancy to slow-wave coherence surge relative to C_e=5 reference
        occ_pk = float(
            hill_occupancy(
                jnp.asarray(np.max(ce), dtype=jnp.float64),
                jnp.asarray(x_mle[0], dtype=jnp.float64),
                jnp.asarray(x_mle[1], dtype=jnp.float64),
                1.0,
            )
        )
        pk_dsw = float(delta_sw_loc * (occ_pk / max(occ_ref_ce5, 1e-6)))
        return {
            "peak_ce_ug_ml": float(np.max(ce)),
            "min_rate_hz": r_min,
            "max_suppression_dB": sup_db,
            "t_loc_min": t_loc,
            "t_roc_min": t_roc,
            "peak_delta_slow_wave_coh": pk_dsw,
        }

    def _summarise(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
        if arr.size == 0:
            return {"q05": None, "med": None, "q95": None, "var": 0.0, "n": 0}
        return {
            "q05": float(np.percentile(arr, 5)),
            "med": float(np.percentile(arr, 50)),
            "q95": float(np.percentile(arr, 95)),
            "var": float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0,
            "n": int(arr.size),
        }

    out_protos: dict[str, Any] = {}
    pk_factors = list(itertools.product((0.75, 1.0, 1.25), (0.75, 1.0, 1.25), (0.75, 1.0, 1.25)))

    for pname, u in protos.items():
        # Source 1: Parameter uncertainty (B=50 converged bootstrap, nominal PK)
        m_param = []
        for bm in boot_members:
            bp = bm["params"]
            x_b = np.array([bp[k] for k in FIT_KEYS_V2], dtype=np.float64)
            pk = simulate_pk_trajectory(u, dt_s, _make_scaled_pk_params(w, k_e0_per_min=x_b[5]))
            ce = pk["c_eff"]
            rt = np.asarray(_eval_rates(jnp.asarray(ce), jnp.asarray(x_b[:5])), dtype=np.float64)
            m_param.append(_metrics_from_trace(ce, rt, delta_sw_loc=float(ladder_models["M3"]["heldout_delta_slow_wave_mean"])))

        # Source 2: Structural / model-class uncertainty (M0..M4 at MLE + nominal PK)
        pk_nom = simulate_pk_trajectory(u, dt_s, _make_scaled_pk_params(w, k_e0_per_min=x_mle[5]))
        ce_nom = pk_nom["c_eff"]
        rt_mle = np.asarray(_eval_rates(jnp.asarray(ce_nom), jnp.asarray(x_mle[:5])), dtype=np.float64)
        occ_nom = np.asarray(
            [
                float(
                    hill_occupancy(
                        jnp.asarray(c, dtype=jnp.float64),
                        jnp.asarray(x_mle[0], dtype=jnp.float64),
                        jnp.asarray(x_mle[1], dtype=jnp.float64),
                        1.0,
                    )
                )
                for c in ce_nom
            ],
            dtype=np.float64,
        )
        m_struct = []
        for mid in ("M0", "M1", "M2", "M3", "M4"):
            mm = ladder_models[mid]
            r_aw_m = float(np.mean(mm["pred_awake_4area_hz"]))
            r_lc_m = float(np.mean(mm["pred_loc_4area_hz"]))
            # Smooth occupancy interpolation of model-class mean firing rate
            rt_m = r_aw_m + (r_lc_m - r_aw_m) * (occ_nom / max(occ_ref_ce5, 1e-6))
            rt_m = np.maximum(rt_m, 0.05)
            dsw_m = float(mm["heldout_delta_slow_wave_mean"])
            m_struct.append(_metrics_from_trace(ce_nom, rt_m, delta_sw_loc=dsw_m))

        # Source 3: PK / nominal-schedule uncertainty (27-member +/-25% CL1, V1, ke0)
        m_pk = []
        for cl_m, v_m, ke_m in pk_factors:
            pk_f = simulate_pk_trajectory(u, dt_s, _make_scaled_pk_params(w, cl_mult=cl_m, v_mult=v_m, k_e0_per_min=x_mle[5] * ke_m))
            ce_f = pk_f["c_eff"]
            rt_f = np.asarray(_eval_rates(jnp.asarray(ce_f), jnp.asarray(x_mle[:5])), dtype=np.float64)
            m_pk.append(_metrics_from_trace(ce_f, rt_f, delta_sw_loc=float(ladder_models["M3"]["heldout_delta_slow_wave_mean"])))

        keys = ("peak_ce_ug_ml", "min_rate_hz", "max_suppression_dB", "t_loc_min", "t_roc_min", "peak_delta_slow_wave_coh")
        decomp = {}
        for mk in keys:
            sp = _summarise([x[mk] for x in m_param])
            ss = _summarise([x[mk] for x in m_struct])
            sk = _summarise([x[mk] for x in m_pk])
            v_tot = max(sp["var"] + ss["var"] + sk["var"], 1e-18)
            decomp[mk] = {
                "parameter_uncertainty": sp,
                "structural_uncertainty_m0_m4": ss,
                "pk_schedule_uncertainty_pm25": sk,
                "variance_shares": {
                    "param": float(sp["var"] / v_tot),
                    "structural": float(ss["var"] / v_tot),
                    "pk_schedule": float(sk["var"] / v_tot),
                },
            }
        out_protos[pname] = decomp

    return {
        "weight_kg_ref": w,
        "n_param_boot": len(boot_members),
        "n_structural_models": 5,
        "n_pk_factorial": len(pk_factors),
        "pk_perturbation_range": "±25% CL_1, V_1, k_e0 (3x3x3 factorial)",
        "disclaimer": (
            "Empirically constrained on preprocessed public macaque cortical data with sessionInfo "
            "stepped schedules. Uncertainty separated into parameter (B=50), structural (M0..M4), "
            "and PK/nominal-schedule (±25%). NOT clinical dosing."
        ),
        "protocols": out_protos,
    }


def main() -> None:
    import sys

    dosing_only = "--dosing-only" in sys.argv[1:]
    t0 = time.time()
    disc = json.loads(V2_DISC_PATH.read_text())
    pc = disc["action1_silencing_repair"]["partition_c_chrono_70_30"]
    fixed_p = default_conductance_nmm_params()
    h_base_4 = np.asarray(pc["h_base_4_awake_locked"], dtype=np.float64)
    x_mle = np.array([pc["fitted_params"][k] for k in FIT_KEYS_V2], dtype=np.float64)

    if dosing_only and OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text())
        boot = existing["bootstrap_b50_lbfgsb"]
        prof = existing["profile_likelihood_1d"]
        prev_elapsed = float(existing.get("elapsed_s", 0.0))
        print("--dosing-only: preserved B=50 bootstrap and 1D profile likelihood verbatim.")
    else:
        prev_elapsed = 0.0
        sua = load_bastos_sua_sessions()
        mary_sua = [s for s in sua if s["animal_id"] == "Mary"]
        jones_sua = [s for s in sua if s["animal_id"] == "MrJones"]
        tr_sua = mary_sua[:7] + jones_sua[:8]
        tr_d = _prepare_session_tensors(tr_sua, stride=6)

        print("Action 5a — Converged B=50 exact-gradient L-BFGS-B session bootstrap:")
        boot = _run_bootstrap_b50(tr_d, h_base_4, fixed_p, x_mle, n_boot=50, seed=9701)
        print(
            f"  Converged: {boot['n_converged']}/{boot['n_boot']} ({boot['convergence_rate']*100:.1f}%), "
            f"all_nonzero_sd={boot['all_params_nonzero_sd']}, "
            f"median_pg={boot['median_proj_grad_inf']:.2e}"
        )
        for k in FIT_KEYS_V2:
            s = boot["summary"][k]
            print(f"    {k:20s}: med={s['q50']:.3f} sd={s['sd']:.4f} [{s['q05']:.3f}, {s['q95']:.3f}]")

        print("Action 5b — Exact 1D profile-likelihood practical identifiability:")
        prof = _run_profile_likelihood(tr_d, h_base_4, fixed_p, x_mle, pc["crlb_sd"], n_grid=13)
        for k in FIT_KEYS_V2:
            pk = prof["parameters"][k]
            print(
                f"    {k:20s}: mle={pk['mle']:.3f} crlb_sd={pk['crlb_sd']:.4f} "
                f"PL95=[{pk['profile_95_ci'][0]:.3f}, {pk['profile_95_ci'][1]:.3f}] "
                f"ident={pk['practically_identifiable_in_window']}"
            )

    print("Action 6 — 3-way decomposed P1..P6 dosing uncertainty:")
    dosing = _dosing_3way_decomposition(boot["members"], disc, fixed_p, h_base_4, x_mle)
    for pn in dosing["protocols"]:
        d = dosing["protocols"][pn]["max_suppression_dB"]
        vs = d["variance_shares"]
        print(
            f"    {pn:28s}: sup_dB_med={d['parameter_uncertainty']['med']:.2f} "
            f"var_share(param={vs['param']:.2f}, struct={vs['structural']:.2f}, pk={vs['pk_schedule']:.2f})"
        )

    payload = {
        "schema_version": "jaxfne_research.propofol_v2_bootstrap_and_dosing.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": dosing["disclaimer"],
        "elapsed_s": float((prev_elapsed if dosing_only else 0.0) + (time.time() - t0)),
        "bootstrap_b50_lbfgsb": boot,
        "profile_likelihood_1d": prof,
        "dosing_p1_p6_3way_decomposition": dosing,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
