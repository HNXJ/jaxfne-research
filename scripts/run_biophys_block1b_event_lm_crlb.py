"""Block 1b — Dynamic-index event-aware damped LM recovery & 20-seed CRLB calibration.

Complements Block 1 v1 (which documented Wolfe line-search failure in L-BFGS-B).
Uses line-search-free Stage 1 Powell on clipped_voltage + matched_event_distance
followed by Stage 2 dynamic-index forward-mode jax.jacfwd Levenberg-Marquardt.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jaxfne  # noqa: E402
from jaxfne.analysis.fisher_design import fisher_report  # noqa: E402
from jomission.biophysics_identifiability import (  # noqa: E402
    BOUNDS_ADEX_6,
    BOUNDS_EIF_3,
    DT_MS,
    N_STEPS,
    PARAM_NAMES,
    SIGMA_T_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    actual_spike_times_ms,
    clipped_voltage,
    fisher_summary,
    fit_event_aware_lm,
    git_head,
    matched_event_distance,
    simulate_adex_exp,
    voltage_sample_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "biophysics" / "biophys_block1b_event_lm_crlb_v1.json"


def _protocols() -> dict[str, np.ndarray]:
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sub = np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0)
    i_sup = np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0)
    chirp = 40.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t))
    i_ramp = np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + chirp, 0.0)
    i_h1 = np.where((t >= 15.0) & (t < 185.0), 270.0 + 60.0 * np.sin(2.0 * np.pi * t / 55.0), 0.0)
    i_h2 = np.where(((t >= 15.0) & (t < 75.0)) | ((t >= 125.0) & (t < 185.0)), 330.0, 0.0)
    return {"sub": i_sub, "sup": i_sup, "ramp": i_ramp, "H1_sine_step": i_h1, "H2_pulse_train": i_h2}


def _random_perturbation(seed: int, frac: float, dim: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=dim)
    return np.log(THETA_TRUE) + signs * np.log(1.0 + frac)


def main() -> None:
    t0 = time.perf_counter()
    protos = _protocols()
    pnames = ("sub", "sup", "ramp")
    currs = [jnp.asarray(protos[nm], dtype=jnp.float64) for nm in pnames]
    theta_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    eta_true = np.log(THETA_TRUE)

    # Probe ground truth
    v_idxs = []
    clean_targets = []
    for cj in currs:
        vt, _, spk, d_tr = simulate_adex_exp(theta_j, cj)
        si = np.flatnonzero(np.asarray(spk)).astype(np.int32)
        vi = voltage_sample_indices(si, stride=5)
        v_idxs.append(jnp.asarray(vi, dtype=jnp.int32))
        ts = actual_spike_times_ms(np.asarray(spk), np.asarray(d_tr))
        clean_targets.append({
            "v_clip": np.asarray(clipped_voltage(vt))[::5],
            "v_full_np": np.asarray(vt)[vi],
            "t_spk": ts,
            "spk_idx": si,
            "n_spk": int(si.size),
        })

    # Holdout refs
    hold_ref = {}
    for hnm in ("H1_sine_step", "H2_pulse_train"):
        cj = jnp.asarray(protos[hnm], dtype=jnp.float64)
        vh, _, sh, dh = simulate_adex_exp(theta_j, cj)
        si = np.flatnonzero(np.asarray(sh)).astype(np.int32)
        hold_ref[hnm] = {
            "i_jnp": cj,
            "v": np.asarray(vh),
            "v_idx": voltage_sample_indices(si, stride=5),
            "t_spk": actual_spike_times_ms(np.asarray(sh), np.asarray(dh)),
        }

    # Hoisted JIT functions (compiled ONCE each!)
    @jax.jit
    def sim_all_adex(eta):
        th = jnp.exp(eta)
        return [(v, s, d) for c in currs for (v, _, s, d) in (simulate_adex_exp(th, c),)]

    @jax.jit
    def sim_all_eif(e3):
        th = jnp.exp(e3)
        return [(v, s, d) for c in currs for (v, _, s, d) in (simulate_adex_exp(th, c, eif_ablate=True),)]

    @jax.jit
    def jac_res_adex(eta, s0, s1, s2, yv0, yv1, yv2, yt1, yt2):
        s_l = (s0, s1, s2); yv_l = (yv0, yv1, yv2); yt_l = (None, yt1, yt2)
        def _res(e):
            th = jnp.exp(e)
            parts = []
            for k, c in enumerate(currs):
                v, _, _, d = simulate_adex_exp(th, c)
                parts.append((v[v_idxs[k]] - yv_l[k]) / SIGMA_V_MV)
                if clean_targets[k]["n_spk"] > 0:
                    ts = s_l[k].astype(jnp.float64) * DT_MS + d[s_l[k]]
                    parts.append((ts - yt_l[k]) / SIGMA_T_MS)
            return jnp.concatenate(parts)
        return _res(eta), jax.jacfwd(_res)(eta)

    @jax.jit
    def jac_res_eif(e3, s0, s1, s2, yv0, yv1, yv2, yt1, yt2):
        s_l = (s0, s1, s2); yv_l = (yv0, yv1, yv2); yt_l = (None, yt1, yt2)
        def _res(e):
            th = jnp.exp(e)
            parts = []
            for k, c in enumerate(currs):
                v, _, _, d = simulate_adex_exp(th, c, eif_ablate=True)
                parts.append((v[v_idxs[k]] - yv_l[k]) / SIGMA_V_MV)
                if clean_targets[k]["n_spk"] > 0:
                    ts = s_l[k].astype(jnp.float64) * DT_MS + d[s_l[k]]
                    parts.append((ts - yt_l[k]) / SIGMA_T_MS)
            return jnp.concatenate(parts)
        return _res(e3), jax.jacfwd(_res)(e3)

    # Exact Fisher CRLB at true params
    obs_list, sig_list = [], []
    for k, cj in enumerate(currs):
        vi_j = v_idxs[k]
        obs_list.append(lambda e, _c=cj, _v=vi_j: simulate_adex_exp(jnp.exp(e), _c)[0][_v])
        sig_list.append(np.full(int(vi_j.shape[0]), SIGMA_V_MV))
        if clean_targets[k]["n_spk"] > 0:
            si_j = jnp.asarray(clean_targets[k]["spk_idx"], dtype=jnp.int32)
            obs_list.append(lambda e, _c=cj, _s=si_j: _s.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), _c)[3][_s])
            sig_list.append(np.full(clean_targets[k]["n_spk"], SIGMA_T_MS))
    rep_p4 = fisher_report(obs_list, eta_true, noise_sigma=np.concatenate(sig_list))
    p4_fsum = fisher_summary(rep_p4)

    # 1. Multi-start comparison (6 dev seeds 9301..9306, +/-10/25/40%)
    clean_yv = [jnp.asarray(ct["v_full_np"], dtype=jnp.float64) for ct in clean_targets]
    clean_yt = [jnp.asarray(ct["t_spk"], dtype=jnp.float64) for ct in clean_targets]
    ms_configs = [(9301, 0.10), (9302, 0.10), (9303, 0.25), (9304, 0.25), (9305, 0.40), (9306, 0.40)]
    ms_rows = []
    for seed, frac in ms_configs:
        eta0 = _random_perturbation(seed, frac)
        ts = time.perf_counter()
        r = fit_event_aware_lm(
            eta0, BOUNDS_ADEX_6, sim_all_adex, clean_targets,
            lambda e, s0, s1, s2: jac_res_adex(e, s0, s1, s2, clean_yv[0], clean_yv[1], clean_yv[2], clean_yt[1], clean_yt[2]),
            stage1_maxfev=600, stage2_maxiter=40,
        )
        rel = np.abs(r["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0
        ms_rows.append({
            "seed": seed, "perturbation_frac": frac,
            "max_rel_err_pct": float(np.max(rel)),
            "median_rel_err_pct": float(np.median(rel)),
            "stage1_in_spike_basin": r["stage1_in_spike_basin"],
            "stage2_activated": r["stage2_activated"],
            "stage2_converged": r["stage2_converged"],
            "stage2_nit": r["stage2_nit"],
            "stage2_message": r["stage2_message"],
            "exact_loss_final": r["exact_loss_final"],
            "nfev_total": r["nfev_total"],
            "wall_s": round(time.perf_counter() - ts, 3),
        })

    # 2. Matched AdEx vs EIF (5 dev seeds 9311..9315)
    def _eval_holdouts(theta_vec, *, eif_ablate=False):
        out_h = {}
        for hnm, hr in hold_ref.items():
            vp, _, sp, dp = simulate_adex_exp(jnp.asarray(theta_vec), hr["i_jnp"], eif_ablate=eif_ablate)
            vi = hr["v_idx"]
            tp = actual_spike_times_ms(np.asarray(sp), np.asarray(dp))
            out_h[hnm] = {
                "v_rmse_mV": float(np.sqrt(np.mean((np.asarray(vp)[vi] - hr["v"][vi]) ** 2))),
                "matched_dist_ms": matched_event_distance(tp, hr["t_spk"]),
                "n_spk_pred": int(tp.size), "n_spk_true": int(hr["t_spk"].size),
            }
        return out_h

    eif_rows = []
    for seed in range(9311, 9316):
        rng = np.random.default_rng(seed)
        tgts_n = []
        yv_n, yt_n = [], []
        for k, ct in enumerate(clean_targets):
            vn = ct["v_full_np"] + rng.normal(0.0, SIGMA_V_MV, ct["v_full_np"].shape)
            tn = ct["t_spk"] + rng.normal(0.0, SIGMA_T_MS, ct["t_spk"].shape) if ct["n_spk"] > 0 else ct["t_spk"]
            vcn = ct["v_clip"] + rng.normal(0.0, SIGMA_V_MV, ct["v_clip"].shape)
            tgts_n.append({"v_clip": vcn, "t_spk": tn, "n_spk": ct["n_spk"]})
            yv_n.append(jnp.asarray(vn, dtype=jnp.float64))
            yt_n.append(jnp.asarray(tn, dtype=jnp.float64))
        eta0_6 = _random_perturbation(seed, 0.20, dim=6)
        eta0_3 = np.array([eta0_6[0], eta0_6[1], eta0_6[5]], dtype=np.float64)
        ra = fit_event_aware_lm(
            eta0_6, BOUNDS_ADEX_6, sim_all_adex, tgts_n,
            lambda e, s0, s1, s2, _yv=yv_n, _yt=yt_n: jac_res_adex(e, s0, s1, s2, _yv[0], _yv[1], _yv[2], _yt[1], _yt[2]),
        )
        re = fit_event_aware_lm(
            eta0_3, BOUNDS_EIF_3, sim_all_eif, tgts_n,
            lambda e, s0, s1, s2, _yv=yv_n, _yt=yt_n: jac_res_eif(e, s0, s1, s2, _yv[0], _yv[1], _yv[2], _yt[1], _yt[2]),
        )
        eif_rows.append({
            "seed": seed,
            "adex": {
                "stage1_loss": ra["stage1_loss"], "stage2_converged": ra["stage2_converged"],
                "max_rel_err_pct": float(np.max(np.abs(ra["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
                "holdouts": _eval_holdouts(ra["theta_hat"], eif_ablate=False),
            },
            "eif": {
                "stage1_loss": re["stage1_loss"], "stage2_converged": re["stage2_converged"],
                "holdouts": _eval_holdouts(re["theta_hat"], eif_ablate=True),
            },
        })

    # 3. 20-seed Monte Carlo CRLB calibration (dev seeds 9401..9420, +/-15%)
    mc_eta_hats = []
    mc_rows = []
    s2_act = 0; s2_conv = 0
    for seed in range(9401, 9421):
        rng = np.random.default_rng(seed)
        tgts_n, yv_n, yt_n = [], [], []
        for k, ct in enumerate(clean_targets):
            vn = ct["v_full_np"] + rng.normal(0.0, SIGMA_V_MV, ct["v_full_np"].shape)
            tn = ct["t_spk"] + rng.normal(0.0, SIGMA_T_MS, ct["t_spk"].shape) if ct["n_spk"] > 0 else ct["t_spk"]
            vcn = ct["v_clip"] + rng.normal(0.0, SIGMA_V_MV, ct["v_clip"].shape)
            tgts_n.append({"v_clip": vcn, "t_spk": tn, "n_spk": ct["n_spk"]})
            yv_n.append(jnp.asarray(vn, dtype=jnp.float64))
            yt_n.append(jnp.asarray(tn, dtype=jnp.float64))
        eta0 = _random_perturbation(seed, 0.15, dim=6)
        r = fit_event_aware_lm(
            eta0, BOUNDS_ADEX_6, sim_all_adex, tgts_n,
            lambda e, s0, s1, s2, _yv=yv_n, _yt=yt_n: jac_res_adex(e, s0, s1, s2, _yv[0], _yv[1], _yv[2], _yt[1], _yt[2]),
            stage1_maxfev=600, stage2_maxiter=40,
        )
        mc_eta_hats.append(r["eta_hat"])
        s2_act += int(r["stage2_activated"])
        s2_conv += int(r["stage2_converged"])
        mc_rows.append({
            "seed": seed,
            "max_rel_err_pct": float(np.max(np.abs(r["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
            "stage2_activated": r["stage2_activated"],
            "stage2_converged": r["stage2_converged"],
            "stage2_nit": r["stage2_nit"],
            "stage2_message": r["stage2_message"],
            "exact_loss_final": r["exact_loss_final"],
        })

    mc_mat = np.asarray(mc_eta_hats)
    crlb_pct = np.asarray(p4_fsum["crlb_rel_pct"], dtype=np.float64)
    emp_bias = np.mean(mc_mat - eta_true[None, :], axis=0) * 100.0
    emp_sd = np.std(mc_mat, axis=0, ddof=1) * 100.0
    emp_rmse = np.sqrt(np.mean((mc_mat - eta_true[None, :]) ** 2, axis=0)) * 100.0

    # Also compute conditional stats on converged seeds only
    conv_mask = np.array([mr["stage2_converged"] for mr in mc_rows], dtype=bool)
    conv_stats = None
    if int(np.sum(conv_mask)) >= 3:
        cm = mc_mat[conv_mask]
        conv_stats = {
            pname: {
                "crlb_pct": float(crlb_pct[j]),
                "emp_sd_pct": float(np.std(cm[:, j], ddof=1) * 100.0),
                "emp_bias_pct": float(np.mean(cm[:, j] - eta_true[j]) * 100.0),
                "sd_over_crlb": float((np.std(cm[:, j], ddof=1) * 100.0) / max(crlb_pct[j], 1e-12)),
            }
            for j, pname in enumerate(PARAM_NAMES)
        }

    out = {
        "schema": "jaxfne_research.biophys_block1b_event_lm_crlb.v1",
        "wall_s": round(time.perf_counter() - t0, 3),
        "provenance": {
            "jaxfne_file": str(jaxfne.__file__),
            "jaxfne_git_head": git_head(Path(jaxfne.__file__).resolve().parents[1]),
            "research_git_head": git_head(REPO_ROOT),
            "python": sys.executable,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "fisher_p4": p4_fsum,
        "multistart_lm": ms_rows,
        "adex_vs_eif_lm": {
            "rows": eif_rows,
            "summary": {
                "adex_mean_h1_v_rmse_mV": float(np.mean([r["adex"]["holdouts"]["H1_sine_step"]["v_rmse_mV"] for r in eif_rows])),
                "eif_mean_h1_v_rmse_mV": float(np.mean([r["eif"]["holdouts"]["H1_sine_step"]["v_rmse_mV"] for r in eif_rows])),
                "adex_mean_h2_v_rmse_mV": float(np.mean([r["adex"]["holdouts"]["H2_pulse_train"]["v_rmse_mV"] for r in eif_rows])),
                "eif_mean_h2_v_rmse_mV": float(np.mean([r["eif"]["holdouts"]["H2_pulse_train"]["v_rmse_mV"] for r in eif_rows])),
                "adex_mean_h2_matched_dist_ms": float(np.mean([r["adex"]["holdouts"]["H2_pulse_train"]["matched_dist_ms"] for r in eif_rows])),
                "eif_mean_h2_matched_dist_ms": float(np.mean([r["eif"]["holdouts"]["H2_pulse_train"]["matched_dist_ms"] for r in eif_rows])),
            },
        },
        "crlb_calibration_20seed": {
            "seeds": list(range(9401, 9421)),
            "stage2_activated_count": int(s2_act),
            "stage2_converged_count": int(s2_conv),
            "per_param_all20": {
                pname: {
                    "crlb_pct": float(crlb_pct[j]),
                    "emp_sd_pct": float(emp_sd[j]),
                    "emp_bias_pct": float(emp_bias[j]),
                    "emp_rmse_pct": float(emp_rmse[j]),
                    "sd_over_crlb": float(emp_sd[j] / max(crlb_pct[j], 1e-12)),
                }
                for j, pname in enumerate(PARAM_NAMES)
            },
            "per_param_converged_only": conv_stats,
            "rows": mc_rows,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} in {out['wall_s']:.2f}s")
    print("Multi-start LM:")
    for r in ms_rows:
        print(f"  seed={r['seed']} frac={r['perturbation_frac']:.2f} max_err={r['max_rel_err_pct']:6.2f}% s2={r['stage2_activated']}/{r['stage2_converged']} nit={r['stage2_nit']} {r['stage2_message']}")
    print(f"CRLB 20-seed: s2_act={s2_act}/20, s2_conv={s2_conv}/20")
    for pname, d in out["crlb_calibration_20seed"]["per_param_all20"].items():
        print(f"  ALL {pname:9s} CRLB={d['crlb_pct']:5.2f}%  emp_SD={d['emp_sd_pct']:5.2f}%  bias={d['emp_bias_pct']:+5.2f}%  ratio={d['sd_over_crlb']:.2f}")
    if conv_stats:
        for pname, d in conv_stats.items():
            print(f"  CNV {pname:9s} CRLB={d['crlb_pct']:5.2f}%  emp_SD={d['emp_sd_pct']:5.2f}%  bias={d['emp_bias_pct']:+5.2f}%  ratio={d['sd_over_crlb']:.2f}")


if __name__ == "__main__":
    main()
