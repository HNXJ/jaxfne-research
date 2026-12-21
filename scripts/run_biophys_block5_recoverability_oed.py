#!/usr/bin/env python3
"""SCI-BIOPHYS-IDENT-OED-2 Block 5: Recoverability-Aware Experimental Design.

5A: Training characterization across 16 stratified 3-trial batteries from S1..S8
    on THETA_TRUE (dev seeds 9721..9726). Computes inexpensive predictors:
    logdet(F), lambda_min(F), tr(F^-1), cond(F), energy, event_transition_density,
    and subthreshold-to-suprathreshold Fisher complementarity fraction.
5B: Spearman correlations against actual global recovery error & p90 failure risk;
    fits the simplest 2-3 term cost-aware criterion via in-sample grid selection and FREEZES weights.
5C: Strict out-of-sample evaluation on 2 unseen parameter regimes
    (Regime_Test_FS, Regime_Test_RS_StrongAdapt) x 6 unseen admissible candidate
    protocols (U1..U6, C(6,3)=20 candidate 3-trial designs, dev seeds 9761..9768)
    comparing the frozen criterion against D-, E-, A-, T-optimal and D_per_energy.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import spearmanr

jax.config.update("jax_enable_x64", True)

import jaxfne
from jomission.biophysics_identifiability import (
    BOUNDS_ADEX_6,
    DT_MS,
    SIGMA_T_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    T_MS,
    actual_spike_times_ms,
    compute_event_transition_density,
    evaluate_protocol_admissibility,
    git_head,
    make_trial_battery_kernels,
    run_equal_budget_lm,
    simulate_adex_exp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block5_recoverability_oed_v1.json"


def _np_clip_v(v: np.ndarray, v_cap: float = -46.0, beta: float = 0.5) -> np.ndarray:
    z = beta * (v_cap - v)
    return v_cap - np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0)))) / beta


def _train_protocols() -> dict[str, np.ndarray]:
    n = int(round(T_MS / DT_MS))
    t = np.arange(n, dtype=np.float64) * DT_MS
    return {
        "S1_sub": np.where((t >= 20.0) & (t < 160.0), 120.0, 0.0),
        "S2_hyper": np.where((t >= 20.0) & (t < 90.0), -120.0, np.where((t >= 90.0) & (t < 170.0), 160.0, 0.0)),
        "S3_supra": np.where((t >= 20.0) & (t < 170.0), 260.0, 0.0),
        "S4_ramp": np.where((t >= 10.0) & (t < 180.0), 240.0 * (t - 10.0) / 170.0, 0.0),
        "S5_dp": np.where(((t >= 20.0) & (t < 55.0)) | ((t >= 95.0) & (t < 130.0)), 320.0, 0.0),
        "S6_sine": 140.0 + 110.0 * np.sin(2.0 * np.pi * 12.0 * t * 1e-3),
        "S7_chirp": 150.0 + 130.0 * np.sin(2.0 * np.pi * (5.0 * t + 17.5 * (t ** 2) / T_MS) * 1e-3),
        "S8_broad": 130.0 + 60.0 * np.sin(2.0 * np.pi * 7.0 * t * 1e-3) + 55.0 * np.sin(2.0 * np.pi * 19.0 * t * 1e-3) + 45.0 * np.cos(2.0 * np.pi * 31.0 * t * 1e-3),
    }


def _unseen_protocols() -> dict[str, np.ndarray]:
    n = int(round(T_MS / DT_MS))
    t = np.arange(n, dtype=np.float64) * DT_MS
    u1_dual = np.where((t >= 15.0) & (t < 65.0), -100.0, np.where((t >= 75.0) & (t < 145.0), 210.0, 0.0))
    u2_chirp_down = 145.0 + 100.0 * np.sin(2.0 * np.pi * (35.0 * t - 12.0 * (t ** 2) / T_MS) * 1e-3)
    u3_double_ramp = np.where(t < 100.0, 220.0 * (t / 100.0), 220.0 * (2.0 - t / 100.0))
    u4_sub_burst_sub = np.where((t >= 15.0) & (t < 65.0), 95.0, np.where((t >= 65.0) & (t < 115.0), 290.0, np.where((t >= 115.0) & (t < 175.0), 75.0, 0.0)))
    u5_biphasic = np.where((t >= 20.0) & (t < 45.0), 280.0, np.where((t >= 45.0) & (t < 70.0), -110.0, np.where((t >= 100.0) & (t < 125.0), 260.0, np.where((t >= 125.0) & (t < 150.0), -90.0, 0.0))))
    u6_sum_sines = 120.0 + 70.0 * np.sin(2.0 * np.pi * 4.5 * t * 1e-3) + 50.0 * np.cos(2.0 * np.pi * 13.5 * t * 1e-3) + 35.0 * np.sin(2.0 * np.pi * 27.0 * t * 1e-3)
    return {
        "U1_dual_step": u1_dual,
        "U2_chirp_down": u2_chirp_down,
        "U3_double_ramp": u3_double_ramp,
        "U4_sub_burst_sub": u4_sub_burst_sub,
        "U5_biphasic": u5_biphasic,
        "U6_sum_sines": u6_sum_sines,
    }


def _battery_features(
    i_batch: np.ndarray,
    theta_true: np.ndarray,
    sim_b,
    jac_clip,
    *,
    seed_etd: int = 9720,
) -> dict[str, object]:
    eta0 = np.log(theta_true)
    i_j = jnp.asarray(i_batch, dtype=jnp.float64)
    v_b, s_b, d_b = sim_b(jnp.asarray(eta0), i_j)
    v_np, s_np, d_np = np.asarray(v_b), np.asarray(s_b), np.asarray(d_b)
    n_t, n_s = i_batch.shape
    max_k = 32
    v_tgt = np.zeros((n_t, n_s // 5), dtype=np.float64)
    t_tgt = np.zeros((n_t, max_k), dtype=np.float64)
    t_msk = np.zeros((n_t, max_k), dtype=np.float64)
    s_pad = np.zeros((n_t, max_k), dtype=np.int32)
    n_spk_list = []
    for ti in range(n_t):
        v_tgt[ti] = _np_clip_v(v_np[ti])[::5]
        si = np.flatnonzero(s_np[ti]).astype(np.int32)
        nk = int(si.size)
        n_spk_list.append(nk)
        k_use = min(nk, max_k)
        if k_use > 0:
            s_pad[ti, :k_use] = si[:k_use]
            t_tgt[ti, :k_use] = si[:k_use] * DT_MS + d_np[ti][si[:k_use]]
            t_msk[ti, :k_use] = 1.0
    _, j_mat = jac_clip(jnp.asarray(eta0), i_j, jnp.asarray(v_tgt), jnp.asarray(t_tgt), jnp.asarray(t_msk), jnp.asarray(s_pad))
    j_np = np.asarray(j_mat, dtype=np.float64)
    f_mat = j_np.T @ j_np
    svals = np.linalg.svd(j_np, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(float(svals[0]), 1.0)))
    if rank == 6:
        logdet = float(2.0 * np.sum(np.log(np.maximum(svals, 1e-300))))
        lam_min = float(svals[-1] ** 2)
        tr_inv = float(np.trace(np.linalg.inv(f_mat)))
        cond = float((svals[0] / max(svals[-1], 1e-300)) ** 2)
    else:
        logdet = -1e6
        lam_min = 0.0
        tr_inv = 1e9
        cond = 1e12

    energy = float(np.sum(i_batch ** 2) * DT_MS)
    # Event transition density via hoisted sim_b
    def _cnt_fn(eta_j):
        _, sb, _ = sim_b(eta_j, i_j)
        return np.sum(np.asarray(sb), axis=1).astype(np.int32)

    etd = compute_event_transition_density(eta0, [], sim_count_fn=_cnt_fn, rel_step=0.05, n_dirs=10, seed=seed_etd)
    # Subthreshold vs suprathreshold trial complementarity
    n_sub = sum(1 for c in n_spk_list if c == 0)
    n_sup = sum(1 for c in n_spk_list if c > 0)
    has_both = float(1.0 if (n_sub > 0 and n_sup > 0) else 0.0)
    # T-opt separation proxy vs EIF (3-param projection residual on adaptation subspace)
    f_eif = f_mat[np.ix_([0, 1, 5], [0, 1, 5])]
    f_adapt = f_mat[np.ix_([2, 3, 4], [2, 3, 4])]
    f_cross = f_mat[np.ix_([2, 3, 4], [0, 1, 5])]
    schur = f_adapt - f_cross @ np.linalg.pinv(f_eif) @ f_cross.T
    t_sep = float(max(0.0, np.trace(schur)))

    return {
        "n_spikes": n_spk_list,
        "rank": rank,
        "logdet_F": logdet,
        "lam_min_F": lam_min,
        "tr_inv_F": tr_inv,
        "cond_F": cond,
        "energy_pA2_ms": energy,
        "log_energy": float(np.log(max(energy, 1.0))),
        "d_per_energy": float(logdet / max(np.log(max(energy, 1.0)), 1.0)),
        "t_sep_schur": t_sep,
        "event_jump_fraction": float(etd["jump_fraction"]),
        "mean_abs_count_delta": float(etd["mean_abs_count_delta"]),
        "has_sub_and_supra": has_both,
    }


def _eval_recovery(
    i_batch: np.ndarray,
    theta_true: np.ndarray,
    sim_b,
    jac_clip,
    seeds: list[int],
    *,
    max_evals: int = 500,
) -> dict[str, object]:
    eta0 = np.log(theta_true)
    i_j = jnp.asarray(i_batch, dtype=jnp.float64)
    v_c, s_c, d_c = sim_b(jnp.asarray(eta0), i_j)
    v_np, s_np, d_np = np.asarray(v_c), np.asarray(s_c), np.asarray(d_c)
    errs, worsts = [], []
    rec10 = 0
    for sd in seeds:
        rng = np.random.default_rng(sd)
        targets = []
        for ti in range(i_batch.shape[0]):
            vc = _np_clip_v(v_np[ti])[::5] + rng.normal(0.0, SIGMA_V_MV, size=v_np[ti][::5].shape)
            ts = actual_spike_times_ms(s_np[ti], d_np[ti], dt_ms=DT_MS)
            if ts.size > 0:
                ts = np.clip(ts + rng.normal(0.0, SIGMA_T_MS, size=ts.shape), 0.0, T_MS)
            targets.append({"v_clip": vc, "t_spk": ts, "n_spk": int(ts.size)})
        init_rng = np.random.default_rng(sd + 10000)
        eta_init = eta0 + init_rng.uniform(-0.30, 0.30, size=6)
        res = run_equal_budget_lm(
            "A2_clipped_lm",
            eta_init,
            BOUNDS_ADEX_6,
            i_j,
            targets,
            sim_b,
            jac_clip,
            dt_ms=DT_MS,
            v_stride=5,
            max_fwd_equiv_evals=max_evals,
            use_clipped_target=True,
            seed=sd,
        )
        rel = np.abs(res["theta_hat"] - theta_true) / theta_true * 100.0
        errs.append(float(np.mean(rel)))
        worsts.append(float(np.max(rel)))
        if float(np.max(rel)) <= 10.0:
            rec10 += 1
    return {
        "n_seeds": len(seeds),
        "mean_rel_err_pct": float(np.mean(errs)),
        "median_rel_err_pct": float(np.median(errs)),
        "p90_rel_err_pct": float(np.percentile(errs, 90)),
        "mean_worst_err_pct": float(np.mean(worsts)),
        "recovered_max10pct_count": int(rec10),
    }


def main() -> None:
    t0 = time.time()
    p_train = _train_protocols()
    p_names = sorted(p_train.keys())
    all_56 = list(itertools.combinations(p_names, 3))
    # 16 stratified training batteries spanning subthreshold-heavy, mixed, and supra-heavy
    rng_b = np.random.default_rng(9721)
    chosen_idx = np.linspace(0, len(all_56) - 1, 16).astype(int)
    train_batteries = [all_56[i] for i in chosen_idx]
    # Ensure both OED-1 anchors are included
    if ("S1_sub", "S2_hyper", "S4_ramp") not in train_batteries:
        train_batteries[0] = ("S1_sub", "S2_hyper", "S4_ramp")
    if ("S3_supra", "S5_dp", "S7_chirp") not in train_batteries:
        train_batteries[-1] = ("S3_supra", "S5_dp", "S7_chirp")

    sample_b = np.stack([p_train[k] for k in train_batteries[0]], axis=0)
    sim_b, jac_clip = make_trial_battery_kernels(sample_b, dt_ms=DT_MS, v_stride=5, use_clipped=True)

    # --- 5A: Training characterization ---
    train_seeds = list(range(9721, 9727))  # 6 seeds per battery
    train_rows = []
    for bi, btup in enumerate(train_batteries):
        ib = np.stack([p_train[k] for k in btup], axis=0)
        feat = _battery_features(ib, THETA_TRUE, sim_b, jac_clip, seed_etd=9720 + bi)
        rec = _eval_recovery(ib, THETA_TRUE, sim_b, jac_clip, train_seeds, max_evals=500)
        train_rows.append({"protocols": list(btup), "features": feat, "recovery": rec})

    # --- 5B: Spearman correlations & simplest in-sample grid criterion ---
    pred_keys = ["logdet_F", "lam_min_F", "tr_inv_F", "cond_F", "log_energy", "d_per_energy", "event_jump_fraction", "mean_abs_count_delta", "has_sub_and_supra", "t_sep_schur"]
    y_err = np.array([r["recovery"]["mean_rel_err_pct"] for r in train_rows], dtype=np.float64)
    y_p90 = np.array([r["recovery"]["p90_rel_err_pct"] for r in train_rows], dtype=np.float64)
    corrs = {}
    for pk in pred_keys:
        x = np.array([r["features"][pk] for r in train_rows], dtype=np.float64)
        rho_e, p_e = spearmanr(x, y_err)
        rho_p, p_p = spearmanr(x, y_p90)
        corrs[pk] = {
            "spearman_vs_mean_err": float(rho_e) if np.isfinite(rho_e) else 0.0,
            "p_vs_mean_err": float(p_e) if np.isfinite(p_e) else 1.0,
            "spearman_vs_p90_err": float(rho_p) if np.isfinite(rho_p) else 0.0,
            "p_vs_p90_err": float(p_p) if np.isfinite(p_p) else 1.0,
        }

    # Simplest 3-term recoverability-aware score: logdet(F) - w_e * log(E) - w_c * event_jump_fraction
    # Fit non-negative weights (w_e, w_c) via in-sample grid selection maximizing Spearman(-score, mean_err)
    logdet_arr = np.array([r["features"]["logdet_F"] for r in train_rows], dtype=np.float64)
    loge_arr = np.array([r["features"]["log_energy"] for r in train_rows], dtype=np.float64)
    jump_arr = np.array([r["features"]["event_jump_fraction"] for r in train_rows], dtype=np.float64)
    # Standardize penalties relative to logdet scale for interpretable dimensionless weights
    ld_sd = max(float(np.std(logdet_arr)), 1e-6)
    le_sd = max(float(np.std(loge_arr)), 1e-6)
    jp_sd = max(float(np.std(jump_arr)), 1e-6)

    best_cv = -1e9
    best_w = (0.5, 0.5)
    grid = [0.0, 0.5, 1.0, 2.0, 4.0]
    for we in grid:
        for wc in grid:
            s_all = (logdet_arr / ld_sd) - we * (loge_arr / le_sd) - wc * (jump_arr / jp_sd)
            # In-sample rank agreement between -score and error across all 16 training batteries
            rho_cv, _ = spearmanr(-s_all, y_err)
            if np.isfinite(rho_cv) and rho_cv > best_cv:
                best_cv = float(rho_cv)
                best_w = (float(we), float(wc))
    frozen_criterion = {
        "formula": "z(logdet_F) - w_e * z(log_energy) - w_c * z(event_jump_fraction)",
        "train_stats": {"logdet_sd": ld_sd, "log_energy_sd": le_sd, "jump_sd": jp_sd},
        "w_e_frozen": best_w[0],
        "w_c_frozen": best_w[1],
        "train_spearman_vs_mean_err": best_cv,
    }

    # --- 5C: Strict out-of-sample evaluation on 2 unseen cell regimes x 6 unseen protocols ---
    unseen_regimes = {
        "Regime_Test_FS": np.array([14.0, 120.0, 0.8, 18.0, 75.0, 1.6], dtype=np.float64),
        "Regime_Test_RS_StrongAdapt": np.array([8.0, 260.0, 3.8, 110.0, 220.0, 2.5], dtype=np.float64),
    }
    p_unseen = _unseen_protocols()
    u_names = sorted(p_unseen.keys())
    u_combos = list(itertools.combinations(u_names, 3))  # 20 candidate designs
    test_seeds = list(range(9761, 9769))  # 8 seeds per selected design

    part_5c = {}
    for rname, th_r in unseen_regimes.items():
        cand_rows = []
        for ci, ctup in enumerate(u_combos):
            ib = np.stack([p_unseen[k] for k in ctup], axis=0)
            feat = _battery_features(ib, th_r, sim_b, jac_clip, seed_etd=9750 + ci)
            cand_rows.append({"protocols": list(ctup), "features": feat})
        # Compute frozen score using unseen candidate set std normalization for apples-to-apples ranking
        s_ld = max(float(np.std([c["features"]["logdet_F"] for c in cand_rows if c["features"]["rank"] == 6] or [1.0])), 1e-6)
        s_le = max(float(np.std([c["features"]["log_energy"] for c in cand_rows])), 1e-6)
        s_jp = max(float(np.std([c["features"]["event_jump_fraction"] for c in cand_rows])), 1e-6)
        for c in cand_rows:
            f = c["features"]
            c["frozen_recov_score"] = float(
                (f["logdet_F"] / s_ld) - best_w[0] * (f["log_energy"] / s_le) - best_w[1] * (f["event_jump_fraction"] / s_jp)
            ) if f["rank"] == 6 else -1e9

        full_rank = [c for c in cand_rows if c["features"]["rank"] == 6]
        pool = full_rank if full_rank else cand_rows
        selectors = {
            "D_optimal": max(pool, key=lambda c: c["features"]["logdet_F"]),
            "E_optimal": max(pool, key=lambda c: c["features"]["lam_min_F"]),
            "A_optimal": min(pool, key=lambda c: c["features"]["tr_inv_F"]),
            "T_optimal": max(pool, key=lambda c: c["features"]["t_sep_schur"]),
            "D_per_energy": max(pool, key=lambda c: c["features"]["d_per_energy"]),
            "Frozen_Recov_Aware": max(pool, key=lambda c: c["frozen_recov_score"]),
        }
        eval_cache: dict[tuple[str, ...], dict[str, object]] = {}
        regime_res = {}
        for sname, sel in selectors.items():
            key = tuple(sel["protocols"])
            if key not in eval_cache:
                ib = np.stack([p_unseen[k] for k in key], axis=0)
                eval_cache[key] = _eval_recovery(ib, th_r, sim_b, jac_clip, test_seeds, max_evals=600)
            regime_res[sname] = {
                "selected_protocols": list(key),
                "features": sel["features"],
                "recovery": eval_cache[key],
            }
        part_5c[rname] = {
            "n_candidates": len(cand_rows),
            "n_full_rank": len(full_rank),
            "theta_true": th_r.tolist(),
            "selections": regime_res,
        }

    payload = {
        "schema_version": "jaxfne_research.biophys_block5_recoverability_oed.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "train_seeds": train_seeds,
        "test_seeds": test_seeds,
        "elapsed_s": float(time.time() - t0),
        "part_5a_training_batteries": train_rows,
        "part_5b_predictor_correlations": corrs,
        "part_5b_frozen_criterion": frozen_criterion,
        "part_5c_out_of_sample": part_5c,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
