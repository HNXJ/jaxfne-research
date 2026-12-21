#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE Stage 3: Staged Calibration, Identifiability & NHP2 Held-Out.

Calibrates the 4-region macaque multiscale model on NHP1 literature targets ONLY
(awake rate 7.0 Hz, LOC rate 1.0 Hz, DeLASE VAR(1) tau ratio 2.0x, slow-wave rise > 0)
in staged order:
  3a. Baseline awake cortical excitability (i_drive_cort, v0_e)
  3b. PK/PD effect-site trajectory on NHP1 (Eisen 0-30-60 min schedule)
  3c. Coupled multiobservable inference (nmm_lambda_max_add, tau_slow_gain, ec50_ug_ml,
      tc_to_cort_gain) with multistart recovery (6 starts), local Fisher spectrum,
      and 1D profile-loss curves.
  3d. Strict held-out evaluation on NHP2 (13.0 kg M, 0.285/0.075 mg/kg/min, ZERO refit).
  3e. Ablation comparison: M5_bidirectional vs M2_nmm_only, M4_unidirectional,
      M4_matched_dc, and static_coupling.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import jaxfne
from jomission.propofol_multiscale import (
    EISEN_PROTOCOLS,
    compute_var1_tau_and_bands,
    default_macaque_params,
    git_head,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    simulate_4region_nmm_with_tc,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage3_multiscale_calibration_v1.json"

FIT_KEYS = ("ec50_ug_ml", "nmm_lambda_max_add", "tau_slow_gain", "tc_to_cort_gain", "i_drive_cort")
FIT_BOUNDS = [
    (1.2, 4.0),   # ec50_ug_ml
    (0.3, 1.4),   # nmm_lambda_max_add
    (0.5, 3.0),   # tau_slow_gain
    (0.2, 3.5),   # tc_to_cort_gain
    (0.0, 2.5),   # i_drive_cort
]


def _eval_protocol_summary(
    ce_awake: float,
    ce_loc: float,
    params: dict[str, float],
    *,
    tc_mode: str = "dynamic_surrogate",
    seed: int = 9101,
    n_steps: int = 4000,
) -> dict[str, float]:
    aw = simulate_4region_nmm_with_tc(np.full((n_steps,), ce_awake), params, dt_ms=0.5, tc_mode=tc_mode, seed=seed)
    lc = simulate_4region_nmm_with_tc(np.full((n_steps,), ce_loc), params, dt_ms=0.5, tc_mode=tc_mode, seed=seed + 100)
    b_aw = compute_var1_tau_and_bands(aw["he"], dt_ms=0.5, burn_ms=400.0)
    b_lc = compute_var1_tau_and_bands(lc["he"], dt_ms=0.5, burn_ms=400.0)
    r_aw = float(np.mean(aw["q_e"][800:]))
    r_lc = float(np.mean(lc["q_e"][800:]))
    tau_ratio = float(b_lc["var1_tau_dom_ms"] / max(b_aw["var1_tau_dom_ms"], 1e-6))
    log_sw_ratio = float(np.log10(max(b_lc["p_slow_wave"], 1e-12) / max(b_aw["p_slow_wave"], 1e-12)))
    return {
        "awake_rate_hz": r_aw,
        "loc_rate_hz": r_lc,
        "awake_tau_ms": float(b_aw["var1_tau_dom_ms"]),
        "loc_tau_ms": float(b_lc["var1_tau_dom_ms"]),
        "tau_ratio": tau_ratio,
        "log10_sw_ratio": log_sw_ratio,
        "awake_alpha": float(b_aw["p_alpha"]),
        "loc_alpha": float(b_lc["p_alpha"]),
    }


def _nhp1_loss(x: np.ndarray, base_p: dict[str, float], ce_loc_nhp1: float, seed: int = 9101) -> tuple[float, dict[str, float]]:
    p = dict(base_p)
    for k, v in zip(FIT_KEYS, x):
        p[k] = float(v)
    s = _eval_protocol_summary(0.0, ce_loc_nhp1, p, tc_mode="dynamic_surrogate", seed=seed, n_steps=3000)
    # Literature targets (NHP1): awake=7.0 Hz (sd=0.7), LOC=1.0 Hz (sd=0.35), tau_ratio=2.0 (sd=0.25), log10_sw > 0.15
    l_aw = ((s["awake_rate_hz"] - 7.0) / 0.7) ** 2
    l_lc = ((s["loc_rate_hz"] - 1.0) / 0.35) ** 2
    l_tr = ((s["tau_ratio"] - 2.0) / 0.25) ** 2
    l_sw = max(0.0, 0.15 - s["log10_sw_ratio"]) ** 2 * 4.0
    loss = float(0.5 * (l_aw + l_lc + l_tr + l_sw))
    return loss, s


def main() -> None:
    t0 = time.time()
    # --- 3b: PK trajectories for NHP1 and NHP2 ---
    dt_s = 1.0
    t_s = np.arange(0.0, 5400.0, dt_s)
    nhp1 = EISEN_PROTOCOLS["NHP1"]
    nhp2 = EISEN_PROTOCOLS["NHP2"]
    pk1 = simulate_pk_trajectory(make_eisen_infusion_mg_s(t_s, weight_kg=nhp1["weight_kg"], load_mg_kg_min=nhp1["load_mg_kg_min"], maint_mg_kg_min=nhp1["maint_mg_kg_min"]), dt_s, make_macaque_pk_params_exact(nhp1["weight_kg"]))
    pk2 = simulate_pk_trajectory(make_eisen_infusion_mg_s(t_s, weight_kg=nhp2["weight_kg"], load_mg_kg_min=nhp2["load_mg_kg_min"], maint_mg_kg_min=nhp2["maint_mg_kg_min"]), dt_s, make_macaque_pk_params_exact(nhp2["weight_kg"]))
    ce_loc_nhp1 = float(np.mean(pk1["c_eff"][1800:3600]))
    ce_loc_nhp2 = float(np.mean(pk2["c_eff"][1800:3600]))

    base_p = default_macaque_params()
    # --- 3c: Multistart calibration on NHP1 (6 starts) ---
    rng = np.random.default_rng(9101)
    lo = np.array([b[0] for b in FIT_BOUNDS])
    hi = np.array([b[1] for b in FIT_BOUNDS])
    starts = [np.array([base_p[k] for k in FIT_KEYS], dtype=np.float64)]
    for _ in range(5):
        starts.append(rng.uniform(lo, hi))

    multistart = []
    best_loss = float("inf")
    best_x = starts[0].copy()
    for si, x0 in enumerate(starts):
        res = minimize(
            lambda x: _nhp1_loss(x, base_p, ce_loc_nhp1, seed=9101)[0],
            x0,
            method="Powell",
            bounds=FIT_BOUNDS,
            options={"maxfev": 160, "ftol": 1e-4, "xtol": 1e-3},
        )
        lf, sm = _nhp1_loss(res.x, base_p, ce_loc_nhp1, seed=9101)
        multistart.append({"start_idx": si, "loss": lf, "x_hat": [float(v) for v in res.x], "summary": sm})
        if lf < best_loss:
            best_loss = lf
            best_x = np.asarray(res.x, dtype=np.float64).copy()

    cal_p = dict(base_p)
    for k, v in zip(FIT_KEYS, best_x):
        cal_p[k] = float(v)

    # Local sensitivity / Fisher spectrum via central finite differences around best_x
    obs_keys = ("awake_rate_hz", "loc_rate_hz", "tau_ratio", "log10_sw_ratio")
    obs_sds = np.array([0.7, 0.35, 0.25, 0.20], dtype=np.float64)
    j_mat = np.zeros((len(obs_keys), len(FIT_KEYS)), dtype=np.float64)
    for j in range(len(FIT_KEYS)):
        eps = 0.03 * max(abs(best_x[j]), 0.1)
        xp, xm = best_x.copy(), best_x.copy()
        xp[j] = min(hi[j], xp[j] + eps)
        xm[j] = max(lo[j], xm[j] - eps)
        step = max(xp[j] - xm[j], 1e-9)
        _, sp = _nhp1_loss(xp, base_p, ce_loc_nhp1, seed=9101)
        _, sm = _nhp1_loss(xm, base_p, ce_loc_nhp1, seed=9101)
        for i, ok in enumerate(obs_keys):
            j_mat[i, j] = (sp[ok] - sm[ok]) / (step * obs_sds[i])
    svals = np.linalg.svd(j_mat, compute_uv=False)
    fisher = j_mat.T @ j_mat
    cond = float((svals[0] / max(svals[-1], 1e-12)) ** 2)

    # 1D profile-loss slices across each calibrated parameter
    profiles = {}
    for j, k in enumerate(FIT_KEYS):
        grid = np.linspace(lo[j], hi[j], 9)
        losses = []
        for g in grid:
            xg = best_x.copy()
            xg[j] = g
            lg, _ = _nhp1_loss(xg, base_p, ce_loc_nhp1, seed=9101)
            losses.append(lg)
        profiles[k] = {"grid": grid.tolist(), "loss": losses}

    # --- 3d: Multi-seed NHP1 fit & STRICT HELD-OUT NHP2 evaluation (NO refit) ---
    dev_seeds = list(range(9101, 9109))
    nhp1_evals = [_eval_protocol_summary(0.0, ce_loc_nhp1, cal_p, tc_mode="dynamic_surrogate", seed=sd) for sd in dev_seeds]
    nhp2_evals = [_eval_protocol_summary(0.0, ce_loc_nhp2, cal_p, tc_mode="dynamic_surrogate", seed=sd) for sd in dev_seeds]

    def _agg(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        out = {}
        for k in rows[0].keys():
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        return out

    # Dose-instability R^2 along maintenance trajectory (quasi-static 8-point grid)
    ce_grid_1 = np.linspace(0.0, float(np.max(pk1["c_eff"])), 8)
    taus_1 = [_eval_protocol_summary(0.0, float(c), cal_p, seed=9101, n_steps=2500)["loc_tau_ms"] for c in ce_grid_1]
    r2_nhp1 = float(np.corrcoef(ce_grid_1, taus_1)[0, 1] ** 2)
    ce_grid_2 = np.linspace(0.0, float(np.max(pk2["c_eff"])), 8)
    taus_2 = [_eval_protocol_summary(0.0, float(c), cal_p, seed=9101, n_steps=2500)["loc_tau_ms"] for c in ce_grid_2]
    r2_nhp2 = float(np.corrcoef(ce_grid_2, taus_2)[0, 1] ** 2)

    # --- 3e: Ablation comparison on NHP1 & NHP2 ---
    ablation_cfgs = {
        "M5_bidirectional": (cal_p, "dynamic_surrogate"),
        "M4_unidirectional": ({**cal_p, "cort_to_tc_gain": 0.0}, "dynamic_surrogate"),
        "M4_matched_dc": ({**cal_p, "cort_to_tc_gain": 0.0}, "matched_dc"),
        "M2_nmm_only": ({**cal_p, "tc_to_cort_gain": 0.0, "cort_to_tc_gain": 0.0}, "none"),
        "M_static_coupling": ({**cal_p, "spm_max_add": 0.0, "cort_to_tc_gain": 0.0}, "dynamic_surrogate"),
    }
    ablations = {}
    for aname, (ap, tcm) in ablation_cfgs.items():
        s1 = _agg([_eval_protocol_summary(0.0, ce_loc_nhp1, ap, tc_mode=tcm, seed=sd) for sd in dev_seeds[:4]])
        s2 = _agg([_eval_protocol_summary(0.0, ce_loc_nhp2, ap, tc_mode=tcm, seed=sd) for sd in dev_seeds[:4]])
        ablations[aname] = {"nhp1": s1, "nhp2_heldout": s2}

    payload = {
        "schema_version": "jaxfne_research.propofol_stage3_multiscale_calibration.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "dev_seeds": dev_seeds,
        "elapsed_s": float(time.time() - t0),
        "pk_summary": {
            "nhp1_peak_ce_ug_ml": float(np.max(pk1["c_eff"])),
            "nhp1_mean_maint_ce_ug_ml": ce_loc_nhp1,
            "nhp2_peak_ce_ug_ml": float(np.max(pk2["c_eff"])),
            "nhp2_mean_maint_ce_ug_ml": ce_loc_nhp2,
        },
        "calibrated_params": cal_p,
        "fit_keys": list(FIT_KEYS),
        "best_loss": float(best_loss),
        "multistart_results": multistart,
        "local_identifiability": {
            "singular_values": svals.tolist(),
            "condition": cond,
            "rank_4obs_5params": int(np.sum(svals > 1e-6)),
            "note": "Underdetermined (4 scalar targets vs 5 params); profile losses & held-out checks are mandatory.",
        },
        "profile_losses": profiles,
        "nhp1_calibrated_summary": _agg(nhp1_evals),
        "nhp2_heldout_summary": _agg(nhp2_evals),
        "dose_instability_r2": {"nhp1": r2_nhp1, "nhp2_heldout": r2_nhp2, "target_nhp1": 0.873, "target_nhp2": 0.853},
        "ablation_comparison": ablations,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
