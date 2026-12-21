#!/usr/bin/env python3
"""SCI-BIOPHYS-IDENT-OED-2 Block 4: Discriminate the source of recovery difficulty.

4A: Timestep refinement (dt=0.2 vs 0.05 ms) x 3 objectives (Obj_raw_v_t, Obj_clipped_v_t,
    Obj_phase_aligned) along b_pA, gL_nS, Delta_mV, and weakest Fisher eigenvector.
    Distinguishes physical hybrid-event bifurcations from numerical reset cliffs.
4B: Equal-budget (max_fwd_equiv_evals=700) 5-algorithm x 2-battery recovery comparison
    (dev seeds 9701..9708, matched log-uniform +/-35% initialization).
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
from jomission.biophysics_identifiability import (
    BOUNDS_ADEX_6,
    PARAM_NAMES,
    SIGMA_T_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    T_MS,
    actual_spike_times_ms,
    clipped_voltage,
    git_head,
    make_trial_battery_kernels,
    matched_event_distance,
    phase_aligned_voltage,
    run_equal_budget_lm,
    simulate_adex_exp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block4_recovery_dissection_v1.json"


def _build_protocols(dt_ms: float) -> dict[str, np.ndarray]:
    n = int(round(T_MS / dt_ms))
    t = np.arange(n, dtype=np.float64) * dt_ms
    # Same waveforms as OED-1 S1..S8 (selected batteries)
    s1_sub = np.where((t >= 20.0) & (t < 160.0), 120.0, 0.0)
    s2_hyper = np.where((t >= 20.0) & (t < 90.0), -120.0, np.where((t >= 90.0) & (t < 170.0), 160.0, 0.0))
    s3_supra = np.where((t >= 20.0) & (t < 170.0), 260.0, 0.0)
    s4_ramp = np.where((t >= 10.0) & (t < 180.0), 240.0 * (t - 10.0) / 170.0, 0.0)
    s5_dp = np.where(((t >= 20.0) & (t < 55.0)) | ((t >= 95.0) & (t < 130.0)), 320.0, 0.0)
    f_t = 5.0 + 35.0 * (t / T_MS)
    s7_chirp = 150.0 + 130.0 * np.sin(2.0 * np.pi * (5.0 * t + 17.5 * (t ** 2) / T_MS) * 1e-3)
    return {
        "S1_sub": s1_sub,
        "S2_hyper": s2_hyper,
        "S3_supra": s3_supra,
        "S4_ramp": s4_ramp,
        "S5_dp": s5_dp,
        "S7_chirp": s7_chirp,
    }


def _np_clip_v(v: np.ndarray, v_cap: float = -46.0, beta: float = 0.5) -> np.ndarray:
    z = beta * (v_cap - v)
    return v_cap - np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0)))) / beta


def _eval_slice_metrics(
    i_batch: np.ndarray,
    dt_ms: float,
    v_stride: int,
    direction: np.ndarray,
    deltas: np.ndarray,
) -> dict[str, object]:
    eta0 = np.log(THETA_TRUE)
    th0 = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    i_jnp = jnp.asarray(i_batch, dtype=jnp.float64)

    @jax.jit
    def _sim_b(theta, ib):
        return jax.vmap(lambda ie: simulate_adex_exp(theta, ie, dt_ms=dt_ms))(ib)

    v0, _, s0, d0 = _sim_b(th0, i_jnp)
    v0_np, s0_np, d0_np = np.asarray(v0), np.asarray(s0), np.asarray(d0)
    vc0 = [_np_clip_v(v0_np[k])[::v_stride] for k in range(i_batch.shape[0])]
    vr0 = [v0_np[k][::v_stride] for k in range(i_batch.shape[0])]
    vp0 = [phase_aligned_voltage(v0_np[k], s0_np[k], d0_np[k], dt_ms=dt_ms) for k in range(i_batch.shape[0])]
    t0 = [actual_spike_times_ms(s0_np[k], d0_np[k], dt_ms=dt_ms) for k in range(i_batch.shape[0])]
    c0 = [int(x.size) for x in t0]

    loss_raw, loss_clip, loss_phase, tot_cnt = [], [], [], []
    bif_locs = []
    prev_c = None
    for idx_d, d in enumerate(deltas):
        th = jnp.exp(jnp.asarray(eta0 + d * direction, dtype=jnp.float64))
        vv, _, ss, dd = _sim_b(th, i_jnp)
        vv_np, ss_np, dd_np = np.asarray(vv), np.asarray(ss), np.asarray(dd)
        lr = lc = lp = 0.0
        cs = 0
        for k in range(i_batch.shape[0]):
            tk = actual_spike_times_ms(ss_np[k], dd_np[k], dt_ms=dt_ms)
            cs += int(tk.size)
            td = matched_event_distance(tk, t0[k])
            lr += float(np.mean(((vv_np[k][::v_stride] - vr0[k]) / SIGMA_V_MV) ** 2)) + float((td / SIGMA_T_MS) ** 2)
            lc += float(np.mean(((_np_clip_v(vv_np[k])[::v_stride] - vc0[k]) / SIGMA_V_MV) ** 2)) + float((td / SIGMA_T_MS) ** 2)
            pk = phase_aligned_voltage(vv_np[k], ss_np[k], dd_np[k], dt_ms=dt_ms)
            lp += float(np.mean(((pk - vp0[k]) / SIGMA_V_MV) ** 2)) + float((td / SIGMA_T_MS) ** 2)
        loss_raw.append(0.5 * lr / i_batch.shape[0])
        loss_clip.append(0.5 * lc / i_batch.shape[0])
        loss_phase.append(0.5 * lp / i_batch.shape[0])
        tot_cnt.append(cs)
        if prev_c is not None and cs != prev_c:
            bif_locs.append(float(0.5 * (deltas[idx_d - 1] + d)))
        prev_c = cs

    def _jump_stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        diffs = np.abs(np.diff(a))
        return {
            "max_jump": float(np.max(diffs)),
            "median_step": float(np.median(diffs)),
            "jump_to_median_ratio": float(np.max(diffs) / max(float(np.median(diffs)), 1e-12)),
            "max_loss": float(np.max(a)),
        }

    return {
        "base_total_spikes": int(sum(c0)),
        "bifurcation_deltas": bif_locs,
        "n_bifurcations": int(len(bif_locs)),
        "Obj_raw_v_t": _jump_stats(loss_raw),
        "Obj_clipped_v_t": _jump_stats(loss_clip),
        "Obj_phase_aligned": _jump_stats(loss_phase),
    }


def main() -> None:
    t_start = time.time()
    protos_02 = _build_protocols(0.2)
    protos_005 = _build_protocols(0.05)
    batteries = {
        "D_per_energy": ["S1_sub", "S2_hyper", "S4_ramp"],
        "D_optimal": ["S3_supra", "S5_dp", "S7_chirp"],
    }

    # --- 4A: Timestep refinement & 3-objective slice dissection ---
    # Compute weakest Fisher eigenvector on D_per_energy at dt=0.2 (raw)
    i_dpe_02 = np.stack([protos_02[k] for k in batteries["D_per_energy"]], axis=0)
    _, jac_dpe_raw = make_trial_battery_kernels(i_dpe_02, dt_ms=0.2, v_stride=5, use_clipped=False)
    eta0 = np.log(THETA_TRUE)
    th0 = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    s_pad_0 = np.zeros((3, 32), dtype=np.int32)
    t_tgt_0 = np.zeros((3, 32), dtype=np.float64)
    t_msk_0 = np.zeros((3, 32), dtype=np.float64)
    v_tgt_0 = np.zeros((3, i_dpe_02.shape[1] // 5), dtype=np.float64)
    for ti in range(3):
        vt, _, st, dt_a = simulate_adex_exp(th0, jnp.asarray(i_dpe_02[ti]), dt_ms=0.2)
        v_tgt_0[ti] = np.asarray(vt)[::5]
        si = np.flatnonzero(np.asarray(st)).astype(np.int32)
        nk = min(int(si.size), 32)
        if nk > 0:
            s_pad_0[ti, :nk] = si[:nk]
            t_tgt_0[ti, :nk] = si[:nk] * 0.2 + np.asarray(dt_a)[si[:nk]]
            t_msk_0[ti, :nk] = 1.0
    _, j_mat = jac_dpe_raw(
        jnp.asarray(eta0),
        jnp.asarray(i_dpe_02),
        jnp.asarray(v_tgt_0),
        jnp.asarray(t_tgt_0),
        jnp.asarray(t_msk_0),
        jnp.asarray(s_pad_0),
    )
    _, _, vt_svd = np.linalg.svd(np.asarray(j_mat), full_matrices=False)
    v_min = vt_svd[-1]

    deltas = np.linspace(-0.20, 0.20, 41)
    directions = {
        "b_pA": np.array([0, 0, 0, 1, 0, 0], dtype=np.float64),
        "gL_nS": np.array([1, 0, 0, 0, 0, 0], dtype=np.float64),
        "Delta_mV": np.array([0, 0, 0, 0, 0, 1], dtype=np.float64),
        "v_min_fisher": v_min,
    }
    part_4a = {}
    for bname, pnames in batteries.items():
        b_02 = np.stack([protos_02[k] for k in pnames], axis=0)
        b_005 = np.stack([protos_005[k] for k in pnames], axis=0)
        part_4a[bname] = {}
        for dname, dvec in directions.items():
            s02 = _eval_slice_metrics(b_02, 0.2, 5, dvec, deltas)
            s005 = _eval_slice_metrics(b_005, 0.05, 20, dvec, deltas)
            # Compare bifurcation locations across 4x timestep refinement
            b1, b2 = s02["bifurcation_deltas"], s005["bifurcation_deltas"]
            if len(b1) == len(b2) and len(b1) > 0:
                max_shift = float(np.max(np.abs(np.asarray(b1) - np.asarray(b2))))
                bif_class = "physical_hybrid_event_boundary" if max_shift <= 0.015 else "numerical_reset_shift"
            elif len(b1) == 0 and len(b2) == 0:
                max_shift = 0.0
                bif_class = "no_bifurcation_in_window"
            else:
                max_shift = None
                bif_class = "mixed_or_timestep_sensitive"
            part_4a[bname][dname] = {
                "dt_0.2ms": s02,
                "dt_0.05ms": s005,
                "max_bifurcation_shift_log": max_shift,
                "classification": bif_class,
            }

    # --- 4B: Equal-budget 5-algorithm x 2-battery recovery (dev seeds 9701..9708) ---
    seeds = list(range(9701, 9709))
    algos = [
        "A1_raw_lm",
        "A2_clipped_lm",
        "A3_subthresh_seq_clipped_lm",
        "A4_powell_clipped_lm",
        "A5_multistart_clipped_lm",
    ]
    sample_b = np.stack([protos_02[k] for k in batteries["D_per_energy"]], axis=0)
    sim_b, jac_raw = make_trial_battery_kernels(sample_b, dt_ms=0.2, v_stride=5, use_clipped=False)
    _, jac_clip = make_trial_battery_kernels(sample_b, dt_ms=0.2, v_stride=5, use_clipped=True)

    # Held-out evaluation protocol (S4_ramp for D_optimal, S7_chirp for D_per_energy)
    holdout_map = {"D_per_energy": "S7_chirp", "D_optimal": "S4_ramp"}

    part_4b = {}
    for bname, pnames in batteries.items():
        i_batch = np.stack([protos_02[k] for k in pnames], axis=0)
        i_batch_j = jnp.asarray(i_batch, dtype=jnp.float64)
        i_ho_j = jnp.asarray(protos_02[holdout_map[bname]], dtype=jnp.float64)
        v_clean_b, s_clean_b, d_clean_b = sim_b(jnp.asarray(eta0), i_batch_j)
        v_clean_np = np.asarray(v_clean_b)
        s_clean_np = np.asarray(s_clean_b)
        d_clean_np = np.asarray(d_clean_b)
        v_ho_true, _, _, _ = simulate_adex_exp(th0, i_ho_j, dt_ms=0.2)
        v_ho_true_np = _np_clip_v(np.asarray(v_ho_true))[::5]

        part_4b[bname] = {}
        for algo in algos:
            use_clip = algo != "A1_raw_lm"
            jac_fn = jac_clip if use_clip else jac_raw
            errs_mean, errs_max, ho_rmses, evals_list, wall_list = [], [], [], [], []
            conv_cnt = 0
            rec_5 = 0
            rec_10 = 0
            thetas = []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                targets = []
                for ti in range(3):
                    vr = v_clean_np[ti][::5] + rng.normal(0.0, SIGMA_V_MV, size=v_clean_np[ti][::5].shape)
                    vc = _np_clip_v(v_clean_np[ti])[::5] + rng.normal(0.0, SIGMA_V_MV, size=v_clean_np[ti][::5].shape)
                    ts = actual_spike_times_ms(s_clean_np[ti], d_clean_np[ti], dt_ms=0.2)
                    if ts.size > 0:
                        ts = np.clip(ts + rng.normal(0.0, SIGMA_T_MS, size=ts.shape), 0.0, T_MS)
                    targets.append({"v_raw": vr, "v_clip": vc, "t_spk": ts, "n_spk": int(ts.size)})
                # Matched log-uniform +/-35% initialization across algorithms
                init_rng = np.random.default_rng(sd + 10000)
                eta_init = eta0 + init_rng.uniform(-0.35, 0.35, size=6)
                t0_w = time.time()
                res = run_equal_budget_lm(
                    algo,
                    eta_init,
                    BOUNDS_ADEX_6,
                    i_batch_j,
                    targets,
                    sim_b,
                    jac_fn,
                    dt_ms=0.2,
                    v_stride=5,
                    max_fwd_equiv_evals=700,
                    use_clipped_target=use_clip,
                    seed=sd + 20000,
                )
                wall_list.append(time.time() - t0_w)
                th_hat = res["theta_hat"]
                thetas.append(th_hat)
                rel = np.abs(th_hat - THETA_TRUE) / THETA_TRUE * 100.0
                errs_mean.append(float(np.mean(rel)))
                errs_max.append(float(np.max(rel)))
                if res["converged"]:
                    conv_cnt += 1
                if float(np.max(rel)) <= 5.0:
                    rec_5 += 1
                if float(np.max(rel)) <= 10.0:
                    rec_10 += 1
                evals_list.append(int(res["fwd_equiv_evals"]))
                vh, _, _, _ = simulate_adex_exp(jnp.asarray(th_hat), i_ho_j, dt_ms=0.2)
                ho_rmses.append(float(np.sqrt(np.mean((_np_clip_v(np.asarray(vh))[::5] - v_ho_true_np) ** 2))))

            th_mat = np.stack(thetas, axis=0)
            emp_rel_sd_pct = (np.std(th_mat, axis=0, ddof=1) / THETA_TRUE * 100.0).tolist()
            part_4b[bname][algo] = {
                "n_seeds": len(seeds),
                "max_fwd_equiv_evals": 700,
                "mean_fwd_equiv_evals": float(np.mean(evals_list)),
                "mean_wall_s": float(np.mean(wall_list)),
                "converged_count": int(conv_cnt),
                "recovered_max5pct_count": int(rec_5),
                "recovered_max10pct_count": int(rec_10),
                "mean_rel_err_pct": float(np.mean(errs_mean)),
                "median_rel_err_pct": float(np.median(errs_mean)),
                "p90_rel_err_pct": float(np.percentile(errs_mean, 90)),
                "mean_worst_param_err_pct": float(np.mean(errs_max)),
                "mean_holdout_rmse_mV": float(np.mean(ho_rmses)),
                "emp_rel_sd_pct": dict(zip(PARAM_NAMES, emp_rel_sd_pct)),
            }

    payload = {
        "schema_version": "jaxfne_research.biophys_block4_recovery_dissection.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "dev_seeds": seeds,
        "elapsed_s": float(time.time() - t_start),
        "part_4a_timestep_and_objective_dissection": part_4a,
        "part_4b_equal_budget_recovery": part_4b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
