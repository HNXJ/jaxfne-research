"""Block 2 — Optimal experimental design (OED) for AdEx identifiability & discrimination.

1. Admissible 8-protocol stimulation library (|I|<=400 pA, V_min>=-90 mV, rate<=80 Hz).
2. Exact exhaustive enumeration over all C(8,3)=56 three-trial (600 ms) designs:
   D-optimality, E-optimality, A-optimality, condition number, and D-info per energy.
3. Model-discrimination T-optimality (AdEx vs adaptation-ablated EIF) on the top diverse
   candidates plus conventional baselines.
4. Matched-budget 10-seed recovery & EIF falsification validation (dev seeds 9501..9510).
"""

from __future__ import annotations

import itertools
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
    evaluate_protocol_admissibility,
    fit_event_aware_lm,
    git_head,
    make_smooth_protocol_obs,
    matched_event_distance,
    sample_ou_current,
    simulate_adex_exp,
    voltage_sample_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "biophysics" / "biophys_block2_oed_v1.json"


def _build_library() -> dict[str, np.ndarray]:
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    s1_sub = np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0)
    s2_hyp = np.where((t >= 20.0) & (t < 140.0), -100.0, 0.0)
    s3_sup = np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0)
    s4_ramp = np.where(t >= 15.0, np.clip(380.0 * (t - 15.0) / 185.0, 0.0, 380.0), 0.0)
    s5_dp = np.where(((t >= 15.0) & (t < 75.0)) | ((t >= 125.0) & (t < 185.0)), 340.0, 0.0)
    s6_sin = np.where((t >= 15.0) & (t < 185.0), 260.0 + 80.0 * np.sin(2.0 * np.pi * 0.012 * t), 0.0)
    s7_chirp = np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + 45.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t)), 0.0)
    s7_chirp = np.clip(s7_chirp, -150.0, 400.0)
    s8_ou_raw = np.asarray(sample_ou_current(N_STEPS, DT_MS, 220.0, 85.0, 10.0, jax.random.PRNGKey(9500)))
    s8_ou = np.clip(s8_ou_raw, -150.0, 400.0)
    return {
        "S1_sub_step": s1_sub,
        "S2_hyper_step": s2_hyp,
        "S3_supra_step": s3_sup,
        "S4_ramp": s4_ramp,
        "S5_double_pulse": s5_dp,
        "S6_sinusoid": s6_sin,
        "S7_chirp": s7_chirp,
        "S8_ou_broadband": s8_ou,
    }


def _random_perturbation(seed: int, frac: float, dim: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=dim)
    return np.log(THETA_TRUE) + signs * np.log(1.0 + frac)


def main() -> None:
    t0 = time.perf_counter()
    lib = _build_library()
    proto_names = list(lib.keys())
    theta_true_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    eta_true = np.log(THETA_TRUE)

    # Held-out validation protocols (outside library selection)
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    holdouts_curr = {
        "H1_sine_step": np.where((t >= 15.0) & (t < 185.0), 270.0 + 60.0 * np.sin(2.0 * np.pi * t / 55.0), 0.0),
        "H2_pulse_train": np.where(((t >= 15.0) & (t < 75.0)) | ((t >= 125.0) & (t < 185.0)), 330.0, 0.0),
    }

    # 1. Per-primitive admissibility, energy, and exact Fisher matrix I_s
    primitives: dict[str, dict[str, Any]] = {}
    info_mats: dict[str, np.ndarray] = {}
    obs_exact_map: dict[str, tuple[Any, Any]] = {}
    obs_exact_eif_map: dict[str, tuple[Any, Any]] = {}
    smooth_map: dict[str, Any] = {}
    smooth_eif_map: dict[str, Any] = {}
    clean_map: dict[str, dict[str, np.ndarray]] = {}
    spk_idx_map: dict[str, np.ndarray] = {}

    for nm in proto_names:
        curr = lib[nm]
        adm = evaluate_protocol_admissibility(curr)
        assert adm["admissible"], f"Protocol {nm} failed admissibility: {adm}"
        cj = jnp.asarray(curr, dtype=jnp.float64)
        v_tr, _, spk_tr, d_tr = simulate_adex_exp(theta_true_j, cj)
        spk_np = np.asarray(spk_tr)
        s_idx = np.flatnonzero(spk_np).astype(np.int32)
        v_idx = voltage_sample_indices(s_idx, stride=5)
        spk_idx_map[nm] = s_idx

        def _make_pair(c_arr, vi, si, *, eif=False):
            vi_j = jnp.asarray(vi); si_j = jnp.asarray(si)
            def _ov(eta):
                return simulate_adex_exp(jnp.exp(eta), c_arr, eif_ablate=eif)[0][vi_j]
            if si.size > 0:
                def _ot(eta):
                    return si_j.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(eta), c_arr, eif_ablate=eif)[3][si_j]
            else:
                _ot = None
            return _ov, _ot

        ov, ot = _make_pair(cj, v_idx, s_idx, eif=False)
        ov_eif, ot_eif = _make_pair(cj, v_idx, s_idx, eif=True)
        obs_exact_map[nm] = (ov, ot)
        obs_exact_eif_map[nm] = (ov_eif, ot_eif)
        smooth_map[nm] = make_smooth_protocol_obs(cj, eif_ablate=False)
        smooth_eif_map[nm] = make_smooth_protocol_obs(cj, eif_ablate=True)

        obs_list = [ov] + ([ot] if ot is not None else [])
        sig_list = [np.full(v_idx.size, SIGMA_V_MV)] + ([np.full(s_idx.size, SIGMA_T_MS)] if ot is not None else [])
        rep = fisher_report(obs_list, eta_true, noise_sigma=np.concatenate(sig_list))
        info_mats[nm] = rep.fisher
        primitives[nm] = {
            **adm,
            "m_obs": int(rep.jacobian.shape[0]),
            "rank": int(rep.rank),
            "singular_values": rep.singular_values.tolist(),
        }
        clean_map[nm] = {
            "v": np.asarray(ov(jnp.asarray(eta_true))),
            "v_clip": np.asarray(clipped_voltage(v_tr))[::5],
            "v_idx": v_idx,
            "t": np.asarray(ot(jnp.asarray(eta_true))) if ot is not None else np.zeros((0,), dtype=np.float64),
            "sm": np.asarray(smooth_map[nm](jnp.asarray(eta_true))),
        }

    # 2. Exact exhaustive enumeration over all C(8,3) = 56 three-trial designs
    designs = []
    for combo in itertools.combinations(proto_names, 3):
        info_tot = sum(info_mats[nm] for nm in combo)
        info_sym = 0.5 * (info_tot + info_tot.T)
        eigs = np.linalg.eigvalsh(info_sym)
        lam_min = float(np.max([eigs[0], 0.0]))
        lam_max = float(np.max([eigs[-1], 0.0]))
        energy = float(sum(primitives[nm]["energy_pA2_ms"] for nm in combo))
        full_rank = bool(lam_min > 1e-10 * max(lam_max, 1e-15))
        if full_rank:
            log_det = float(np.sum(np.log(eigs)))
            d_opt = float(log_det / 6.0)
            a_opt = float(np.sum(1.0 / eigs))
            cond = float(np.sqrt(lam_max / lam_min))
            d_per_e = float(log_det / max(energy, 1e-12))
        else:
            log_det = None; d_opt = None; a_opt = None; cond = None; d_per_e = None
        designs.append({
            "protocols": list(combo),
            "full_rank": full_rank,
            "d_opt_logdet_over_p": d_opt,
            "e_opt_lam_min": lam_min,
            "a_opt_trace_inv": a_opt,
            "condition": cond,
            "energy_pA2_ms": energy,
            "d_info_per_energy": d_per_e,
        })

    valid_d = [d for d in designs if d["full_rank"]]
    best_d = max(valid_d, key=lambda d: d["d_opt_logdet_over_p"])
    best_e = max(valid_d, key=lambda d: d["e_opt_lam_min"])
    best_a = min(valid_d, key=lambda d: d["a_opt_trace_inv"])
    best_cost = max(valid_d, key=lambda d: d["d_info_per_energy"])
    conv_steps = next(d for d in designs if set(d["protocols"]) == {"S1_sub_step", "S2_hyper_step", "S3_supra_step"})
    p4_base = next(d for d in designs if set(d["protocols"]) == {"S1_sub_step", "S3_supra_step", "S7_chirp"})

    # 3. T-optimality (model discrimination AdEx vs EIF) on unique named batteries
    eval_batteries: dict[str, list[str]] = {
        "Conventional_steps": conv_steps["protocols"],
        "P4_baseline": p4_base["protocols"],
        "D_optimal": best_d["protocols"],
        "E_optimal": best_e["protocols"],
        "A_optimal": best_a["protocols"],
        "D_per_energy_optimal": best_cost["protocols"],
    }
    unique_combos: dict[tuple[str, ...], dict[str, Any]] = {}
    battery_helpers: dict[tuple[str, ...], dict[str, Any]] = {}
    for bname, plist in eval_batteries.items():
        key = tuple(sorted(plist))
        if key in unique_combos:
            continue
        currs_p = [jnp.asarray(lib[nm], dtype=jnp.float64) for nm in plist]
        vis_p = [jnp.asarray(clean_map[nm]["v_idx"], dtype=jnp.int32) for nm in plist]
        n_spks_p = [int(spk_idx_map[nm].size) for nm in plist]

        @jax.jit
        def _sim_adex_p(eta, _cp=currs_p):
            th = jnp.exp(eta)
            return [(v, s, d) for c in _cp for (v, _, s, d) in (simulate_adex_exp(th, c),)]

        @jax.jit
        def _sim_eif_p(e3, _cp=currs_p):
            th = jnp.exp(e3)
            return [(v, s, d) for c in _cp for (v, _, s, d) in (simulate_adex_exp(th, c, eif_ablate=True),)]

        def _make_jr(eif_flag: bool, _cp=currs_p, _vp=vis_p, _np=n_spks_p):
            @jax.jit
            def _jr(e, s0, s1, s2, yv0, yv1, yv2, yt0, yt1, yt2):
                s_l = (s0, s1, s2); yv_l = (yv0, yv1, yv2); yt_l = (yt0, yt1, yt2)
                def _res(x):
                    th = jnp.exp(x)
                    parts = []
                    for k, c in enumerate(_cp):
                        v, _, _, d = simulate_adex_exp(th, c, eif_ablate=eif_flag)
                        parts.append((v[_vp[k]] - yv_l[k]) / SIGMA_V_MV)
                        if _np[k] > 0:
                            ts = s_l[k].astype(jnp.float64) * DT_MS + d[s_l[k]]
                            parts.append((ts - yt_l[k]) / SIGMA_T_MS)
                    return jnp.concatenate(parts)
                return _res(e), jax.jacfwd(_res)(e)
            return _jr

        jr_adex = _make_jr(False)
        jr_eif = _make_jr(True)
        battery_helpers[key] = {"sim_adex": _sim_adex_p, "jr_adex": jr_adex, "n_spks": n_spks_p}

        tgts_clean = [
            {"v_clip": clean_map[nm]["v_clip"], "t_spk": clean_map[nm]["t"], "n_spk": int(spk_idx_map[nm].size)}
            for nm in plist
        ]
        yv_c = [jnp.asarray(clean_map[nm]["v"], dtype=jnp.float64) for nm in plist]
        yt_c = [jnp.asarray(clean_map[nm]["t"], dtype=jnp.float64) for nm in plist]
        r_eif = fit_event_aware_lm(
            np.array([eta_true[0], eta_true[1], eta_true[5]]), BOUNDS_EIF_3, _sim_eif_p, tgts_clean,
            lambda e, s0, s1, s2, _jr=jr_eif, _yv=yv_c, _yt=yt_c: _jr(e, s0, s1, s2, _yv[0], _yv[1], _yv[2], _yt[0], _yt[1], _yt[2]),
            stage1_maxfev=500, stage2_maxiter=25,
        )
        # Whitened T-optimality separation (clipped V + matched spike distance, well-defined even on spike mismatch)
        outs_eif = _sim_eif_p(jnp.asarray(r_eif["eta_hat"], dtype=jnp.float64))
        sep_tot = 0.0
        for (vp, sp, dp), nm in zip(outs_eif, plist):
            vc_p = np.asarray(clipped_voltage(vp))[::5]
            sep_tot += float(np.sum(((vc_p - clean_map[nm]["v_clip"]) / SIGMA_V_MV) ** 2))
            if spk_idx_map[nm].size > 0:
                tp = actual_spike_times_ms(np.asarray(sp), np.asarray(dp))
                td = matched_event_distance(tp, clean_map[nm]["t"])
                sep_tot += float((td / SIGMA_T_MS) ** 2 * spk_idx_map[nm].size)
        unique_combos[key] = {
            "protocols": list(plist),
            "t_opt_whitened_sep": float(sep_tot),
            "eif_stage1_loss": r_eif["stage1_loss"],
            "eif_stage2_activated": r_eif["stage2_activated"],
            "eif_stage2_converged": r_eif["stage2_converged"],
        }

    best_t_entry = max(unique_combos.values(), key=lambda d: d["t_opt_whitened_sep"])
    eval_batteries["T_optimal_among_evaluated"] = best_t_entry["protocols"]

    # 4. Matched-budget 10-seed validation (dev seeds 9501..9510, +/-20% perturbation)
    hold_ref = {}
    for hnm, hcurr in holdouts_curr.items():
        cj = jnp.asarray(hcurr, dtype=jnp.float64)
        v_h, _, spk_h, d_h = simulate_adex_exp(theta_true_j, cj)
        s_idx = np.flatnonzero(np.asarray(spk_h)).astype(np.int32)
        hold_ref[hnm] = {
            "i_jnp": cj,
            "v": np.asarray(v_h),
            "v_idx": voltage_sample_indices(s_idx, stride=5),
            "t_spk": actual_spike_times_ms(np.asarray(spk_h), np.asarray(d_h)),
        }

    validation_results: dict[str, Any] = {}
    val_unique: dict[tuple[str, ...], str] = {}
    for bname, plist in eval_batteries.items():
        key = tuple(sorted(plist))
        if key in val_unique:
            validation_results[bname] = {"alias_of": val_unique[key], "protocols": list(plist)}
            continue
        val_unique[key] = bname
        bh = battery_helpers[key]
        sim_adex_p = bh["sim_adex"]
        jr_adex = bh["jr_adex"]

        seed_rows = []
        for seed in range(9501, 9511):
            rng = np.random.default_rng(seed)
            tgts_n, yv_list, yt_list = [], [], []
            for nm in plist:
                vn = clean_map[nm]["v"] + rng.normal(0.0, SIGMA_V_MV, clean_map[nm]["v"].shape)
                tn = clean_map[nm]["t"] + rng.normal(0.0, SIGMA_T_MS, clean_map[nm]["t"].shape) if spk_idx_map[nm].size > 0 else clean_map[nm]["t"]
                vcn = clean_map[nm]["v_clip"] + rng.normal(0.0, SIGMA_V_MV, clean_map[nm]["v_clip"].shape)
                tgts_n.append({"v_clip": vcn, "t_spk": tn, "n_spk": int(spk_idx_map[nm].size)})
                yv_list.append(jnp.asarray(vn, dtype=jnp.float64))
                yt_list.append(jnp.asarray(tn, dtype=jnp.float64))
            eta0 = _random_perturbation(seed, 0.20, dim=6)
            r = fit_event_aware_lm(
                eta0, BOUNDS_ADEX_6, sim_adex_p, tgts_n,
                lambda e, s0, s1, s2, _jr=jr_adex, _yv=yv_list, _yt=yt_list: _jr(e, s0, s1, s2, _yv[0], _yv[1], _yv[2], _yt[0], _yt[1], _yt[2]),
                stage1_maxfev=500, stage2_maxiter=35,
            )
            rel_err = np.abs(r["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0
            # Holdout evaluation
            h_errs = {}
            for hnm, hr in hold_ref.items():
                vp, _, sp, dp = simulate_adex_exp(jnp.asarray(r["theta_hat"]), hr["i_jnp"])
                vi = hr["v_idx"]
                tp = actual_spike_times_ms(np.asarray(sp), np.asarray(dp))
                h_errs[hnm] = {
                    "v_rmse_mV": float(np.sqrt(np.mean((np.asarray(vp)[vi] - hr["v"][vi]) ** 2))),
                    "matched_dist_ms": matched_event_distance(tp, hr["t_spk"]),
                }
            seed_rows.append({
                "seed": seed,
                "max_rel_err_pct": float(np.max(rel_err)),
                "mean_rel_err_pct": float(np.mean(rel_err)),
                "rel_err_pct": dict(zip(PARAM_NAMES, rel_err.tolist())),
                "stage2_activated": r["stage2_activated"],
                "stage2_converged": r["stage2_converged"],
                "holdouts": h_errs,
            })
        validation_results[bname] = {
            "protocols": list(plist),
            "t_opt_whitened_sep": unique_combos[key]["t_opt_whitened_sep"],
            "mean_param_err_pct": float(np.mean([sr["mean_rel_err_pct"] for sr in seed_rows])),
            "median_max_param_err_pct": float(np.median([sr["max_rel_err_pct"] for sr in seed_rows])),
            "stage2_activated_count": int(sum(sr["stage2_activated"] for sr in seed_rows)),
            "mean_h1_v_rmse_mV": float(np.mean([sr["holdouts"]["H1_sine_step"]["v_rmse_mV"] for sr in seed_rows])),
            "mean_h2_matched_dist_ms": float(np.mean([sr["holdouts"]["H2_pulse_train"]["matched_dist_ms"] for sr in seed_rows])),
            "seeds": seed_rows,
        }

    out = {
        "schema": "jaxfne_research.biophys_block2_oed.v1",
        "wall_s": round(time.perf_counter() - t0, 3),
        "provenance": {
            "jaxfne_file": str(jaxfne.__file__),
            "jaxfne_git_head": git_head(Path(jaxfne.__file__).resolve().parents[1]),
            "research_git_head": git_head(REPO_ROOT),
            "python": sys.executable,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "primitives": primitives,
        "exhaustive_56_designs": designs,
        "named_optima": {
            "Conventional_steps": conv_steps,
            "P4_baseline": p4_base,
            "D_optimal": best_d,
            "E_optimal": best_e,
            "A_optimal": best_a,
            "D_per_energy_optimal": best_cost,
        },
        "t_optimality_evaluated": list(unique_combos.values()),
        "validation_10seed": validation_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} in {out['wall_s']:.2f}s  ({len(valid_d)}/56 full-rank designs)")
    for k in ("Conventional_steps", "P4_baseline", "D_optimal", "E_optimal", "A_optimal", "D_per_energy_optimal"):
        d = out["named_optima"][k]
        print(f"  {k:22s} {d['protocols']} D={d['d_opt_logdet_over_p']:.3f} E={d['e_opt_lam_min']:.1f} cond={d['condition']:.1f} D/E_en={d['d_info_per_energy']:.2e}")
    for k, v in validation_results.items():
        if "alias_of" in v:
            print(f"  VAL {k:24s} -> alias of {v['alias_of']}")
        else:
            print(f"  VAL {k:24s} mean_err={v['mean_param_err_pct']:5.2f}%  med_max={v['median_max_param_err_pct']:5.2f}%  s2={v['stage2_activated_count']}/10  T_sep={v['t_opt_whitened_sep']:.1f}  H2_dist={v['mean_h2_matched_dist_ms']:.2f}")


if __name__ == "__main__":
    main()
