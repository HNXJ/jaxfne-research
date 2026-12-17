"""Fixation-GLO GO uncertainty decomposition (dt=0.5/0.25 ms) and temporal RF overlap / jitter sweep."""
from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.fixation_boat.glo_dt_invariant_qualification import (
    AREAS,
    DEV_SEEDS_4,
    _summarize_seed_deltas,
    phi_step_avg,
    simulate_3area_invariant,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt, guard_seed
from jomission.paradigm.glo_protocols import assert_omission_free, generate_glo_block_sequences

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


def _extract_trial_go_and_finite_var(
    sm: dict[str, Any],
    sc: dict[str, Any],
    *,
    n_hab: int,
    n_main: int,
    n_ctrl: int,
) -> dict[str, Any]:
    """Compute per-seed GO and within-seed finite-trial variance from per-trial p4-p3 arrays."""
    S = len(sm["sequences"])
    out: dict[str, Any] = {}
    for ar in AREAS:
        al = ar.lower()
        per_seed_full, per_seed_first40, per_seed_finite_var = [], [], []
        n_mgo_list, n_cgo_list = [], []
        for si in range(S):
            msq = sm["sequences"][si][n_hab : n_hab + n_main]
            csq = sc["sequences"][si][n_hab : n_hab + n_ctrl]
            mgo = np.array([q == "AAAA" for q in msq])
            cxx = np.array([q == "AAAA" for q in csq])

            # Per-trial scalar mean over E neurons and 10ms bins: shape [n_trials]
            d_m = np.mean(sm[f"p4_{al}_e"][si, n_hab : n_hab + n_main] - sm[f"p3_{al}_e"][si, n_hab : n_hab + n_main], axis=(1, 2))
            d_c = np.mean(sc[f"p4_{al}_e"][si, n_hab : n_hab + n_ctrl] - sc[f"p3_{al}_e"][si, n_hab : n_hab + n_ctrl], axis=(1, 2))

            m_vals = d_m[mgo]
            c_vals = d_c[cxx]
            go_val = float(np.mean(m_vals) - np.mean(c_vals))
            per_seed_full.append(go_val)
            n_mgo_list.append(int(m_vals.size))
            n_cgo_list.append(int(c_vals.size))

            # Within-seed finite-trial variance of (mean(m_vals) - mean(c_vals))
            v_m = float(np.var(m_vals, ddof=1) / max(m_vals.size, 1)) if m_vals.size > 1 else 0.0
            v_c = float(np.var(c_vals, ddof=1) / max(c_vals.size, 1)) if c_vals.size > 1 else 0.0
            per_seed_finite_var.append(v_m + v_c)

            # First-40 slice to compare n_main=40 vs n_main=100 on identical seeds/noise
            m40 = mgo[:40]
            c40 = cxx[:40]
            per_seed_first40.append(float(np.mean(d_m[:40][m40]) - np.mean(d_c[:40][c40])))

        out[ar] = {
            "E_GO_hz": _summarize_seed_deltas(per_seed_full),
            "E_GO_first40_hz": _summarize_seed_deltas(per_seed_first40),
            "mean_within_seed_finite_trial_var": float(np.mean(per_seed_finite_var)),
            "mean_within_seed_finite_trial_sem": float(math.sqrt(np.mean(per_seed_finite_var))),
            "mean_n_AAAA_main": float(np.mean(n_mgo_list)),
            "mean_n_AAAA_ctrl": float(np.mean(n_cgo_list)),
        }
    mean_rates = {
        f"{ar}_{ct}": float(np.mean(sm[f"p4_{ar.lower()}_{ct.lower()}"][:, n_hab:]))
        for ar in AREAS for ct in ("E", "PV", "SST")
    }
    return {"areas": out, "mean_rates_hz": mean_rates}


def eval_go_uncertainty_decomposition(
    seeds: list[int] | None = None,
    *,
    n_hab: int = 40,
    n_main: int = 100,
    n_ctrl: int = 80,
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
) -> dict[str, Any]:
    """Quantify finite-trial, stochastic-realization, seed, and dt=0.5->0.25ms discretization variance."""
    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_8) if seeds is None else list(seeds)
    for s in seeds:
        guard_seed(s)

    main_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100)
        + generate_glo_block_sequences("main", n_main, seed=s + 200)
        for s in seeds
    ]
    ctrl_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 300) for s in seeds]

    runs: dict[str, Any] = {}
    for dt_ms in (0.5, 0.25):
        for r_idx, n_off in enumerate((0, 100000)):
            tag = f"dt_{dt_ms:.2f}ms_r{r_idx}"
            t_run = time.perf_counter()
            sm = simulate_3area_invariant(
                main_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
                pfc_readout_mode="spiking_v4_m_invariant", gate_mode="slot_is_stim",
                r_base_hz=r_base_hz, r_scale_hz=r_scale_hz, plastic=True, noise_seed_offset=n_off,
            )
            sc = simulate_3area_invariant(
                ctrl_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
                pfc_readout_mode="spiking_v4_m_invariant", gate_mode="slot_is_stim",
                r_base_hz=r_base_hz, r_scale_hz=r_scale_hz, plastic=True, noise_seed_offset=50000 + n_off,
            )
            res = _extract_trial_go_and_finite_var(sm, sc, n_hab=n_hab, n_main=n_main, n_ctrl=n_ctrl)
            res["runtime_s"] = float(time.perf_counter() - t_run)
            runs[tag] = res
            print(
                f"  [uncert {tag}] S={len(seeds)} n_main={n_main} "
                f"PFC/V4/V1={res['areas']['PFC']['E_GO_hz']['mean']:+.2f}/"
                f"{res['areas']['V4']['E_GO_hz']['mean']:+.2f}/"
                f"{res['areas']['V1']['E_GO_hz']['mean']:+.2f} Hz "
                f"(first40 PFC={res['areas']['PFC']['E_GO_first40_hz']['mean']:+.2f}) "
                f"in {res['runtime_s']:.1f}s",
                flush=True,
            )

    # Variance decomposition across matched seeds & realizations
    decomp: dict[str, Any] = {}
    for ar in ("PFC", "V4", "V1"):
        g05_r0 = np.asarray(runs["dt_0.50ms_r0"]["areas"][ar]["E_GO_hz"]["per_seed"], dtype=np.float64)
        g05_r1 = np.asarray(runs["dt_0.50ms_r1"]["areas"][ar]["E_GO_hz"]["per_seed"], dtype=np.float64)
        g025_r0 = np.asarray(runs["dt_0.25ms_r0"]["areas"][ar]["E_GO_hz"]["per_seed"], dtype=np.float64)
        g025_r1 = np.asarray(runs["dt_0.25ms_r1"]["areas"][ar]["E_GO_hz"]["per_seed"], dtype=np.float64)

        g05_avg = 0.5 * (g05_r0 + g05_r1)
        g025_avg = 0.5 * (g025_r0 + g025_r1)
        dt_diff = g025_avg - g05_avg

        var_real_05 = float(0.5 * np.mean((g05_r0 - g05_r1) ** 2))
        var_real_025 = float(0.5 * np.mean((g025_r0 - g025_r1) ** 2))
        var_seed_05 = float(np.var(g05_avg, ddof=1))
        var_seed_025 = float(np.var(g025_avg, ddof=1))
        fin_var_05 = float(0.5 * (runs["dt_0.50ms_r0"]["areas"][ar]["mean_within_seed_finite_trial_var"] + runs["dt_0.50ms_r1"]["areas"][ar]["mean_within_seed_finite_trial_var"]))
        fin_var_025 = float(0.5 * (runs["dt_0.25ms_r0"]["areas"][ar]["mean_within_seed_finite_trial_var"] + runs["dt_0.25ms_r1"]["areas"][ar]["mean_within_seed_finite_trial_var"]))

        mu_diff = float(np.mean(dt_diff))
        sem_diff = float(np.std(dt_diff, ddof=1) / math.sqrt(len(seeds)))
        t_diff = mu_diff / max(sem_diff, 1e-12)

        decomp[ar] = {
            "dt_0.50ms_pooled_mean_hz": float(np.mean(g05_avg)),
            "dt_0.50ms_pooled_sem_across_seeds_hz": float(np.std(g05_avg, ddof=1) / math.sqrt(len(seeds))),
            "dt_0.25ms_pooled_mean_hz": float(np.mean(g025_avg)),
            "dt_0.25ms_pooled_sem_across_seeds_hz": float(np.std(g025_avg, ddof=1) / math.sqrt(len(seeds))),
            "paired_discretization_delta_025_minus_05_hz": mu_diff,
            "paired_discretization_sem_hz": sem_diff,
            "paired_discretization_t_stat": float(t_diff),
            "within_seed_finite_trial_sd_05_hz": float(math.sqrt(fin_var_05)),
            "within_seed_finite_trial_sd_025_hz": float(math.sqrt(fin_var_025)),
            "stochastic_realization_sd_05_hz": float(math.sqrt(var_real_05)),
            "stochastic_realization_sd_025_hz": float(math.sqrt(var_real_025)),
            "circuit_seed_sd_05_hz": float(math.sqrt(var_seed_05)),
            "circuit_seed_sd_025_hz": float(math.sqrt(var_seed_025)),
            "per_seed_avg_05_hz": [float(x) for x in g05_avg],
            "per_seed_avg_025_hz": [float(x) for x in g025_avg],
        }

    return {
        "seeds": seeds,
        "n_hab": n_hab,
        "n_main": n_main,
        "n_ctrl": n_ctrl,
        "runtime_s": float(time.perf_counter() - t0),
        "runs": runs,
        "variance_decomposition": decomp,
    }


def eval_temporal_rf_overlap_and_jitter(
    seeds: list[int] | None = None,
    *,
    sigma_list: tuple[float, ...] = (0.015, 0.025, 0.040, 0.080),
    jitter_ms_list: tuple[float, ...] = (0.0, 40.0, 80.0),
    dt_ms: float = 1.0,
    n_hab: int = 40,
    n_main: int = 60,
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
) -> dict[str, Any]:
    """Causal sweep of temporal basis width (sigma_h) and stimulus timing jitter under M1 vs M2."""
    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_4) if seeds is None else list(seeds)
    for s in seeds:
        guard_seed(s)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    max_jitter_steps = int(round(max(jitter_ms_list) / dt_ms))
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    t_max = max(t_p, t_d) + max_jitter_steps
    loc_steps = int(round(2.0 / dt_ms))
    ff_steps = int(round(16.0 / dt_ms))
    fb_steps = int(round(40.0 / dt_ms))

    dt_ms_j = jnp.float32(dt_ms)
    dt_s = jnp.float32(dt_ms * 1e-3)
    tau_m = jnp.float32(20.0)
    tau_ampa_f, tau_pv_f, tau_sst_f, tau_nmda_f = 5.0, 5.0, 12.0, 100.0
    dec_ampa = jnp.float32(math.exp(-dt_ms / tau_ampa_f))
    dec_pv = jnp.float32(math.exp(-dt_ms / tau_pv_f))
    dec_sst = jnp.float32(math.exp(-dt_ms / tau_sst_f))
    dec_nmda = jnp.float32(math.exp(-dt_ms / tau_nmda_f))
    phi_ampa = jnp.float32(phi_step_avg(dt_ms, tau_ampa_f))
    phi_pv = jnp.float32(phi_step_avg(dt_ms, tau_pv_f))
    phi_sst = jnp.float32(phi_step_avg(dt_ms, tau_sst_f))
    phi_nmda = jnp.float32(phi_step_avg(dt_ms, tau_nmda_f))

    inv_1m_ampa = 1.0 / (1.0 - math.exp(-1.0 / tau_ampa_f))
    inv_1m_nmda = 1.0 / (1.0 - math.exp(-1.0 / tau_nmda_f))
    u_v1_m_gain = jnp.float32(0.060 * inv_1m_ampa)
    u_v4_m_gain = jnp.float32(0.022 * inv_1m_ampa)
    u_err_gain = jnp.float32(1.0 * inv_1m_ampa)
    u_nmda_gain = jnp.float32(0.15 * inv_1m_nmda)

    p_bg_sub = jnp.float32((dt_ms * 0.06) / 3.0)
    ref_steps = int(round(2.0 / dt_ms))
    tau_read_ms = 40.0
    dec_read = jnp.float32(math.exp(-dt_ms / tau_read_ms))
    one_m_dec_read = jnp.float32(1.0 - math.exp(-dt_ms / tau_read_ms))
    inst_hz_scale = jnp.float32(1000.0 / (dt_ms * float(half_l)))
    r_base = jnp.float32(r_base_hz)
    r_scale = jnp.float32(r_scale_hz)

    tau_slow_np = np.tile(np.linspace(2.2, 2.8, n_trace // 2), 2)
    tau_slow = jnp.asarray(tau_slow_np, dtype=jnp.float32)
    dec_slow = jnp.exp(-dt_s / tau_slow)
    theta_h = jnp.asarray(np.tile(np.linspace(0.20, 0.88, n_trace // 2), 2)[None, :], dtype=jnp.float32)
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z = jnp.asarray(np.exp(-2.000 / tau_slow_np)[None, :], dtype=jnp.float32)

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((n_e, n_e)) < 0.14) * rng.uniform(0.014, 0.028, size=(n_e, n_e))
            wee[:n_l, n_l : 2 * n_l] *= 1.5
            wee[n_l : 2 * n_l, 2 * n_l :] *= 1.4
            w_ee_all[ai].append(wee.astype(np.float32))
            w_epv_all[ai].append(((rng.random((n_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_e, n_pv))).astype(np.float32))
            w_esst_all[ai].append(((rng.random((n_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_e, n_sst))).astype(np.float32))
            w_pve_all[ai].append(((rng.random((n_pv, n_e)) < 0.30) * rng.uniform(0.10, 0.20, size=(n_pv, n_e))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((n_sst, n_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_e))).astype(np.float32))
        w_ff14.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_ff4p.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * n_l)).astype(np.float32))
        mm = (rng.random(2 * n_l) < 0.30).astype(np.float32)
        w_err_pfc.append((mm[None, :] * rng.uniform(0.09, 0.15, size=(2, 2 * n_l))).astype(np.float32))
        w_fbp4.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        w_fb41.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        wt = np.zeros((2, n_trace), dtype=np.float32)
        wt[0, :12] = rng.uniform(0.85, 1.15, size=12)
        wt[1, 12:] = rng.uniform(0.85, 1.15, size=12)
        w_tr.append(wt)

    conn_3 = tuple(jnp.stack([jnp.asarray(np.stack(arr[ai])) for ai in range(3)], axis=0) for arr in (w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all))
    conn_x = tuple(jnp.asarray(np.stack(x)) for x in (w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr))

    def _init_area():
        return (
            jnp.full((S, n_tot), -68.0, dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.int32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, loc_steps, n_tot), dtype=jnp.float32),
        )

    init_state = (
        *_init_area(), *_init_area(), *_init_area(),
        jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, n_trace), dtype=jnp.float32),
        jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32), jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
    )

    # Pad LGN drives by repeating final steady-state drive sample for jittered extensions > 500 ms
    def _pad_edge(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] >= t_max:
            return arr[:t_max]
        return np.pad(arr, ((0, t_max - arr.shape[0]), (0, 0)), mode="edge")

    drv_lut = jnp.stack([jnp.asarray(_pad_edge(drives["A"])), jnp.asarray(_pad_edge(drives["B"]))], axis=0)
    drv_d = jnp.asarray(_pad_edge(drives["D"]))

    @jax.jit
    def _run_rf_block(state_in, W_pred_init, seq_arr, slot_len_arr, sigma_h_j, drv_l, drv_d_arr, conn3, connx, key_base):
        W_ee_all, W_epv_all, W_esst_all, W_pve_all, W_sste_all = conn3
        W_ff_v1_v4, W_ff_v4_pfc, W_v1_pfc_nmda, W_err_pfc, W_fb_pfc_v4, W_fb_v4_v1, W_v1_trace = connx

        def _area_step(v, ref, ga, gpv, gsst, gn, loc_buf, u_m_cont, u_sd_cont, u_nmda_cont, imp_m_sp, imp_sd_sp, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg):
            bg = jnp.sum((jax.random.uniform(k_bg, shape=(3, S, n_tot)) < p_bg_sub).astype(jnp.float32), axis=0)
            sp_loc = loc_buf[:, 0, :]
            sp_loc_e, sp_loc_pv, sp_loc_sst = sp_loc[:, :n_e], sp_loc[:, n_e : n_e + n_pv], sp_loc[:, n_e + n_pv :]
            ga_start = ga + 0.22 * bg
            ga_start = ga_start.at[:, :n_l].add(imp_m_sp).at[:, n_l:n_e].add(imp_sd_sp)
            ga_start = ga_start.at[:, :n_e].add(jnp.einsum("si,sij->sj", sp_loc_e, W_ee))
            ga_start = ga_start.at[:, n_e : n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_loc_e, W_epv))
            ga_start = ga_start.at[:, n_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_loc_e, W_esst))
            gpv_start = gpv + jnp.einsum("si,sij->sj", sp_loc_pv, W_pve)
            gsst_start = gsst + jnp.einsum("si,sij->sj", sp_loc_sst, W_sste)
            u_ampa = jnp.zeros_like(ga_start).at[:, :n_l].set(u_m_cont).at[:, n_l:n_e].set(u_sd_cont)
            u_nmda = jnp.zeros_like(gn).at[:, n_l:n_e].set(u_nmda_cont)
            ga_bar = ga_start * phi_ampa + u_ampa * (1.0 - phi_ampa)
            gn_bar = gn * phi_nmda + u_nmda * (1.0 - phi_nmda)
            gpv_bar = gpv_start * phi_pv
            gsst_bar = gsst_start * phi_sst
            act = ref == 0
            g_inh = jnp.zeros_like(v).at[:, :n_e].set(gpv_bar + gsst_bar)
            g_tot = 1.0 + ga_bar + gn_bar + g_inh
            v_inf = (-70.0 + 10.0 + g_inh * (-80.0)) / g_tot
            v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms_j / tau_m)
            v = jnp.where(act, v_next, -65.0)
            sp = act & (v >= -50.0)
            v = jnp.where(sp, -65.0, v)
            ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))
            sp_all = sp.astype(jnp.float32)
            loc_buf_next = jnp.concatenate([loc_buf[:, 1:, :], sp_all[:, None, :]], axis=1)
            return v, ref, ga_start * dec_ampa + u_ampa * (1.0 - dec_ampa), gpv_start * dec_pv, gsst_start * dec_sst, gn * dec_nmda + u_nmda * (1.0 - dec_nmda), loc_buf_next, sp_all[:, :n_e], sp_all[:, n_e : n_e + n_pv], sp_all[:, n_e + n_pv :]

        def _run_slot(st_in, u_ab_slot, pred_ab, is_stim_f, s_len_s, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf) = carry
                u_ab, t_idx = xs
                active = (t_idx < s_len_s)[:, None]  # [S, 1]
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                a_std = (1.0 / 0.65) + 1.225 * u_ab
                x_inf = (1.0 / 0.65) / a_std
                x_std = jnp.clip(x_inf + (x_std - x_inf) * jnp.exp(-a_std * dt_s), 0.20, 1.0)
                eff_ab = u_ab * x_std
                u_v1_m = jnp.concatenate([jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                z_zero_sd, z_zero_m = jnp.zeros((S, 2 * n_l), dtype=jnp.float32), jnp.zeros((S, n_l), dtype=jnp.float32)
                v1, r1, ga1, gpv1, gsst1, gn1, lb1, sp1_e, sp1_pv, sp1_sst = _area_step(v1, r1, ga1, gpv1, gsst1, gn1, lb1, u_v1_m, z_zero_sd, z_zero_sd, z_zero_m, fb_v4_v1, W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1)
                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                u_v4_m = jnp.concatenate([jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, lb4, sp4_e, sp4_pv, sp4_sst = _area_step(v4, r4, ga4, gpv4, gsst4, gn4, lb4, u_v4_m, z_zero_sd, z_zero_sd, ff_14, fb_pfc_v4, W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4)
                v4_s_delayed, v4_m_delayed = ff4p_buf[:, 0, :], ff4p_m_buf[:, 0, :]
                v4_m_inst_hz = jnp.stack([v4_m_delayed[:, :half_l].sum(axis=1), v4_m_delayed[:, half_l:].sum(axis=1)], axis=1) * inst_hz_scale
                r_v4_hz = dec_read * r_v4_hz + one_m_dec_read * v4_m_inst_hz
                r_v4_norm = jnp.clip(jnp.maximum(0.0, r_v4_hz - r_base) / r_scale, 0.0, 2.0)
                pfc_signal = r_v4_norm
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", pfc_signal, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, pfc_signal - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                u_err_pfc = u_err_gain * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                u_nmda_pfc = u_nmda_gain * jnp.einsum("si,sij->sj", pfc_signal, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, lbp, spp_e, spp_pv, spp_sst = _area_step(vp, rp, gap, gpvp, gsstp, gnp, lbp, z_zero_m, u_err_pfc, u_nmda_pfc, ff_4p, z_zero_sd, W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_m_buf = jnp.concatenate([ff4p_m_buf[:, 1:, :], sp4_e[:, None, :n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                new_carry = (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf)

                def _sel(nw, old):
                    mask = active if nw.ndim == 2 else active[:, None]
                    return jnp.where(mask, nw, old)

                out_carry = jax.tree_util.tree_map(_sel, new_carry, carry)
                return out_carry, (
                    jnp.where(active, sp1_e.mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, sp4_e.mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, spp_e.mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, pfc_signal, jnp.float32(0.0)),
                )

            return jax.lax.scan(_step, st_in, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d_arr[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None]

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, s_lens_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len_s, stim_pos, slot_k = s_xs
                u_stim = drv_l[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[22]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / sigma_h_j) ** 2) * (z_sl > 0.15)
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp1_m, sp4_m, spp_m, pfc_sig_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len_s, slot_k)
                mask = (t_arange < s_len_s[None, :]).astype(jnp.float32)  # [t_max, S]
                dur = jnp.maximum(s_len_s.astype(jnp.float32), 1.0)
                r_slot = jnp.sum(pfc_sig_hist * mask[:, :, None], axis=0) / dur[:, None]
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(is_stim_f > 0.5, jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                v1_hz = jnp.sum(sp1_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                v4_hz = jnp.sum(sp4_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                pfc_hz = jnp.sum(spp_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                return (st_out, W_p_new), (v1_hz, v4_hz, pfc_hz, pred_ab)

            (st, W_p), slot_outs = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, s_lens_s.T, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[21]) * iti_decay_std
            z_new = st[22] * iti_decay_z
            st = (
                *st[:21], x_new, z_new,
                jnp.zeros_like(st[23]), jnp.zeros_like(st[24]),
                jnp.zeros_like(st[25]), jnp.zeros_like(st[26]),
                jnp.zeros_like(st[27]), jnp.zeros_like(st[28]),
            )
            return (st, W_p), slot_outs

        _, outs = jax.lax.scan(_trial_step, (state_in, W_pred_init), (seq_arr, slot_len_arr, jnp.arange(seq_arr.shape[0])))
        return tuple(jnp.moveaxis(a, 2, 0) for a in outs)  # [S, n_trials, 9, ...]

    m1_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"), lo_prob=0.80)
        for s in seeds
    ]
    m2_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"), lo_prob=0.80)
        for s in seeds
    ]
    for seqs in m1_st + m2_st:
        assert_omission_free(seqs)

    n_trials = n_hab + n_main

    def _encode_seqs(st_list: list[list[tuple[str, str, str, str]]]) -> np.ndarray:
        arr = np.zeros((n_trials, S, 4), dtype=np.int32)
        for si in range(S):
            for ti in range(n_trials):
                for pi in range(4):
                    arr[ti, si, pi] = 0 if st_list[si][ti][pi] == "A" else 1
        return arr

    seq_m1 = jnp.asarray(_encode_seqs(m1_st))
    seq_m2 = jnp.asarray(_encode_seqs(m2_st))

    def _build_slot_lens(jit_ms: float, seed_off: int) -> jnp.ndarray:
        base = np.tile(np.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=np.int32), (n_trials, S, 1))
        if jit_ms <= 0.0:
            return jnp.asarray(base)
        j_steps = int(round(jit_ms / dt_ms))
        rng = np.random.default_rng(77000 + seed_off)
        delta = rng.integers(-j_steps, j_steps + 1, size=(n_trials, S, 9), dtype=np.int32)
        delta[:, :, 0] = 0
        delta[:, :, 8] = 0
        return jnp.asarray(np.clip(base + delta, 100, t_max))

    grid: dict[str, Any] = {}
    for sigma_h in sigma_list:
        sigma_k = f"sigma_{sigma_h:.3f}"
        grid[sigma_k] = {}
        for jit_ms in jitter_ms_list:
            jit_k = f"jitter_{int(round(jit_ms))}ms"
            lens_m1 = _build_slot_lens(jit_ms, 100)
            lens_m2 = _build_slot_lens(jit_ms, 200)
            o1 = _run_rf_block(
                init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m1, lens_m1,
                jnp.float32(sigma_h), drv_lut, drv_d, conn_3, conn_x, jax.random.PRNGKey(94000 + 10000),
            )
            o2 = _run_rf_block(
                init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m2, lens_m2,
                jnp.float32(sigma_h), drv_lut, drv_d, conn_3, conn_x, jax.random.PRNGKey(94000 + 20000),
            )
            v1_1, v4_1, pfc_1, pred_1 = [np.asarray(x, dtype=np.float32) for x in o1]
            v1_2, v4_2, pfc_2, pred_2 = [np.asarray(x, dtype=np.float32) for x in o2]

            p3_interf_pred_a, p3_aaaa_pfc, p4_aaaa_pfc, go_aaaa_pfc = [], [], [], []
            p4_aaab_pfc, go_aaab_pfc = [], []
            p4_aaaa_v4, go_aaaa_v4, p4_aaab_v4, go_aaab_v4 = [], [], [], []
            p4_aaaa_v1, go_aaaa_v1, p4_aaab_v1, go_aaab_v1 = [], [], [], []
            mean_v1, mean_v4, mean_pfc = [], [], []
            for si in range(S):
                q1 = ["".join(sq) for sq in m1_st[si][n_hab:]]
                q2 = ["".join(sq) for sq in m2_st[si][n_hab:]]
                m1_a = np.array([q == "AAAA" for q in q1])
                m2_a = np.array([q == "AAAA" for q in q2])
                m1_b = np.array([q == "AAAB" for q in q1])
                m2_b = np.array([q == "AAAB" for q in q2])

                p3_interf_pred_a.append(float(np.mean(pred_1[si, n_hab:, 5, 0][m1_a]) - np.mean(pred_2[si, n_hab:, 5, 0][m2_a])))
                p3_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 5][m2_a])))
                p4_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a])))
                go_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7][m1_a] - pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a] - pfc_2[si, n_hab:, 5][m2_a])))
                p4_aaab_pfc.append(float(np.mean(pfc_2[si, n_hab:, 7][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b])))
                go_aaab_pfc.append(float(np.mean(pfc_2[si, n_hab:, 7][m2_b] - pfc_2[si, n_hab:, 5][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b] - pfc_1[si, n_hab:, 5][m1_b])))

                p4_aaaa_v4.append(float(np.mean(v4_1[si, n_hab:, 7][m1_a]) - np.mean(v4_2[si, n_hab:, 7][m2_a])))
                go_aaaa_v4.append(float(np.mean(v4_1[si, n_hab:, 7][m1_a] - v4_1[si, n_hab:, 5][m1_a]) - np.mean(v4_2[si, n_hab:, 7][m2_a] - v4_2[si, n_hab:, 5][m2_a])))
                p4_aaab_v4.append(float(np.mean(v4_2[si, n_hab:, 7][m2_b]) - np.mean(v4_1[si, n_hab:, 7][m1_b])))
                go_aaab_v4.append(float(np.mean(v4_2[si, n_hab:, 7][m2_b] - v4_2[si, n_hab:, 5][m2_b]) - np.mean(v4_1[si, n_hab:, 7][m1_b] - v4_1[si, n_hab:, 5][m1_b])))

                p4_aaaa_v1.append(float(np.mean(v1_1[si, n_hab:, 7][m1_a]) - np.mean(v1_2[si, n_hab:, 7][m2_a])))
                go_aaaa_v1.append(float(np.mean(v1_1[si, n_hab:, 7][m1_a] - v1_1[si, n_hab:, 5][m1_a]) - np.mean(v1_2[si, n_hab:, 7][m2_a] - v1_2[si, n_hab:, 5][m2_a])))
                p4_aaab_v1.append(float(np.mean(v1_2[si, n_hab:, 7][m2_b]) - np.mean(v1_1[si, n_hab:, 7][m1_b])))
                go_aaab_v1.append(float(np.mean(v1_2[si, n_hab:, 7][m2_b] - v1_2[si, n_hab:, 5][m2_b]) - np.mean(v1_1[si, n_hab:, 7][m1_b] - v1_1[si, n_hab:, 5][m1_b])))

                mean_v1.append(float(np.mean(v1_1[si, n_hab:, 7])))
                mean_v4.append(float(np.mean(v4_1[si, n_hab:, 7])))
                mean_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7])))

            cell = {
                "sigma_h": float(sigma_h),
                "jitter_ms": float(jit_ms),
                "p3_pred_chA_interference_M1_minus_M2": _summarize_seed_deltas(p3_interf_pred_a),
                "p3_PFC_E_AAAA_M1_minus_M2_hz": _summarize_seed_deltas(p3_aaaa_pfc),
                "PFC": {
                    "AAAA_p4_only_hz": _summarize_seed_deltas(p4_aaaa_pfc),
                    "AAAA_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaaa_pfc),
                    "AAAB_p4_only_hz": _summarize_seed_deltas(p4_aaab_pfc),
                    "AAAB_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaab_pfc),
                },
                "V4": {
                    "AAAA_p4_only_hz": _summarize_seed_deltas(p4_aaaa_v4),
                    "AAAA_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaaa_v4),
                    "AAAB_p4_only_hz": _summarize_seed_deltas(p4_aaab_v4),
                    "AAAB_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaab_v4),
                },
                "V1": {
                    "AAAA_p4_only_hz": _summarize_seed_deltas(p4_aaaa_v1),
                    "AAAA_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaaa_v1),
                    "AAAB_p4_only_hz": _summarize_seed_deltas(p4_aaab_v1),
                    "AAAB_p4_minus_p3_GO_hz": _summarize_seed_deltas(go_aaab_v1),
                },
                "physiological_p4_rates_hz": {
                    "V1_E": float(np.mean(mean_v1)),
                    "V4_E": float(np.mean(mean_v4)),
                    "PFC_E": float(np.mean(mean_pfc)),
                },
            }
            grid[sigma_k][jit_k] = cell
            print(
                f"  [RF {sigma_k} {jit_k}] p3_interf={cell['p3_pred_chA_interference_M1_minus_M2']['mean']:+.3f} "
                f"p3_PFC={cell['p3_PFC_E_AAAA_M1_minus_M2_hz']['mean']:+.2f} | "
                f"AAAA(p4/GO)={cell['PFC']['AAAA_p4_only_hz']['mean']:+.2f}/{cell['PFC']['AAAA_p4_minus_p3_GO_hz']['mean']:+.2f} | "
                f"AAAB(p4/GO)={cell['PFC']['AAAB_p4_only_hz']['mean']:+.2f}/{cell['PFC']['AAAB_p4_minus_p3_GO_hz']['mean']:+.2f}",
                flush=True,
            )

    # Trade-off summary across sigma_h
    tradeoff_summary: dict[str, Any] = {}
    max_jit_k = f"jitter_{int(round(max(jitter_ms_list)))}ms"
    for sigma_h in sigma_list:
        sigma_k = f"sigma_{sigma_h:.3f}"
        c0 = grid[sigma_k]["jitter_0ms"]
        c_max = grid[sigma_k][max_jit_k]
        aaab_0 = c0["PFC"]["AAAB_p4_only_hz"]["mean"]
        aaab_max = c_max["PFC"]["AAAB_p4_only_hz"]["mean"]
        aaaa_0 = c0["PFC"]["AAAA_p4_only_hz"]["mean"]
        aaaa_max = c_max["PFC"]["AAAA_p4_only_hz"]["mean"]
        tradeoff_summary[sigma_k] = {
            "p3_pred_chA_interference_at_0ms": c0["p3_pred_chA_interference_M1_minus_M2"]["mean"],
            "p3_PFC_elevation_at_0ms_hz": c0["p3_PFC_E_AAAA_M1_minus_M2_hz"]["mean"],
            "AAAA_p4_minus_p3_GO_at_0ms_hz": c0["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"],
            "AAAB_p4_minus_p3_GO_at_0ms_hz": c0["PFC"]["AAAB_p4_minus_p3_GO_hz"]["mean"],
            "AAAB_temporal_generalization_ratio_max_over_0ms": float(aaab_max / aaab_0) if abs(aaab_0) > 1e-6 else None,
            "AAAA_temporal_generalization_ratio_max_over_0ms": float(aaaa_max / aaaa_0) if abs(aaaa_0) > 1e-6 else None,
        }

    return {
        "seeds": seeds,
        "dt_ms": float(dt_ms),
        "n_hab": n_hab,
        "n_main": n_main,
        "sigma_list": list(sigma_list),
        "jitter_ms_list": list(jitter_ms_list),
        "runtime_s": float(time.perf_counter() - t0),
        "grid": grid,
        "tradeoff_summary": tradeoff_summary,
    }
