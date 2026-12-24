"""Calibrated, exact-exponential 288-neuron V1->V4->PFC laminar LIF+STD hierarchy.

Shared across Fixation-GLO Horizon II Blocks C (stabilization & invariance) and D
(1st-order & 2nd-order non-Markovian contextual computation + online replay).

Hard invariants:
  - seed != 2026 (held-out seed lock)
  - zero stimulus omissions (OGLO firewall)
  - zero_u_ab_oracle_in_pfc = True (PFC reads strictly delayed V4_S spikes)
  - exact-ODE stimulus-gated bounded trace dynamics (z_slow, z_fast in [0, 1],
    strictly invariant across dt_ms in {2.0, 1.0, 0.5})
  - per-seed independent jitter RNG (slot_len_p shape (T, S))
  - genuine online synaptic replay mode (replays recorded W_p(t) online during
    simulation without plasticity)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from jomission.paradigm.conditions import STIMULUS_OMITTED

N_L = 24
N_PV = 12
N_SST = 12
N_TRACE = 24
N_FAST = 2
N_E = 3 * N_L  # 72 per area
N_TOT = N_E + N_PV + N_SST  # 96 per area; 3 areas = 288 neurons total
HALF_L = N_L // 2

_TAU_SLOW_HALF = np.linspace(2.2, 3.2, N_TRACE // 2, dtype=np.float64)
TAU_SLOW_NP = np.tile(_TAU_SLOW_HALF, 2)  # (24,)
THETA_H_HALF = np.linspace(0.22, 0.86, N_TRACE // 2, dtype=np.float64)
THETA_H_NP = np.tile(THETA_H_HALF, 2)  # (24,)
TAU_FAST_S = 0.55
ALPHA_SLOW = 1.15  # s^-1 (calibrated so 1/2/3 repeats span [0.25, 0.78])
ALPHA_FAST = 2.60  # s^-1 (tracks recent p3 strongly while decaying over ~0.55 s)
THETA_SIGMA = 0.055


def guard_seed(seed: int) -> None:
    s = int(seed)
    if s == 2026:
        raise RuntimeError("Seed 2026 strictly locked")
    if s == 1377:
        raise RuntimeError(
            "Seed 1377 strictly locked (Fixation S1-S8 held-out seed; "
            "docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)"
        )


def assert_omission_free(streams_per_seed: list[list[tuple[str, str, str, str]]]) -> None:
    for seqs in streams_per_seed:
        for seq in seqs:
            if STIMULUS_OMITTED in seq:
                raise RuntimeError("Omission firewall violated: STIMULUS_OMITTED detected")


def exact_trace_step_np(z: np.ndarray, drive: np.ndarray, dt_s: float, tau_s: np.ndarray | float, alpha: float, is_stim: bool) -> np.ndarray:
    """Exact ODE solution to dz/dt = -z/tau + alpha*drive*(1-z)*is_stim over dt_s.

    Strictly bounded in [0, 1] and invariant to timestep subdivision.
    """
    tau = np.asarray(tau_s, dtype=np.float64)
    if not is_stim:
        return np.clip(z * np.exp(-float(dt_s) / tau), 0.0, 1.0)
    drv = np.maximum(0.0, np.asarray(drive, dtype=np.float64))
    rate_tot = (1.0 / tau) + float(alpha) * drv
    z_inf = (float(alpha) * drv) / rate_tot
    return np.clip(z_inf + (z - z_inf) * np.exp(-rate_tot * float(dt_s)), 0.0, 1.0)


def basis_dim(basis_mode: str) -> int:
    if basis_mode == "additive":
        return N_TRACE  # 24
    if basis_mode == "conjunctive":
        # 24 slow RBF + 2 fast (A, B) + 4 conjunctive (p1_early_A/B x p3_recent_A/B) + 2 slow_summary
        return N_TRACE + 2 + 4 + 2  # 32
    raise ValueError(f"Unknown basis_mode: {basis_mode!r}")


def build_calibrated_weights(seeds: list[int], *, coupled: bool = True, fb_scale: float = 1.0) -> dict[str, Any]:
    """Build calibrated physiological connectivity for the 288-neuron V1->V4->PFC hierarchy."""
    import jax.numpy as jnp

    for s in seeds:
        guard_seed(s)

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []

    # Feature-selective channel mask: within A/B = 1.0, cross A/B = 0.10
    ch_mask = np.full((N_L, N_L), 0.10, dtype=np.float32)
    ch_mask[:HALF_L, :HALF_L] = 1.0
    ch_mask[HALF_L:, HALF_L:] = 1.0
    # Feature-selective local excitatory minicolumns (preserves A/B tuning across M->S->D)
    ee_ch_mask = np.tile(np.where(ch_mask > 0.5, 1.35, 0.15).astype(np.float32), (3, 3))

    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((N_E, N_E)) < 0.16) * rng.uniform(0.018, 0.036, size=(N_E, N_E)) * ee_ch_mask
            wee[:N_L, N_L : 2 * N_L] *= 2.8
            wee[N_L : 2 * N_L, 2 * N_L :] *= 1.5
            w_ee_all[ai].append(wee.astype(np.float32))
            w_epv_all[ai].append(((rng.random((N_E, N_PV)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_E, N_PV))).astype(np.float32))
            w_esst_all[ai].append(((rng.random((N_E, N_SST)) < 0.20) * rng.uniform(0.04, 0.08, size=(N_E, N_SST))).astype(np.float32))
            w_pve_all[ai].append(((rng.random((N_PV, N_E)) < 0.30) * rng.uniform(0.09, 0.16, size=(N_PV, N_E))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((N_SST, N_E)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_SST, N_E))).astype(np.float32))

        if coupled:
            w_ff14.append(((rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.11, 0.17, size=(N_L, N_L)) * ch_mask).astype(np.float32))
            w_ff4p.append(((rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.09, 0.14, size=(N_L, N_L)) * ch_mask).astype(np.float32))
            w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * N_L)).astype(np.float32))
            mm = (rng.random(2 * N_L) < 0.30).astype(np.float32)
            w_err_pfc.append((mm[None, :] * rng.uniform(0.040, 0.070, size=(2, 2 * N_L))).astype(np.float32))
            w_fbp4.append((fb_scale * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))).astype(np.float32))
            w_fb41.append((fb_scale * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))).astype(np.float32))
        else:
            w_ff14.append(np.zeros((N_L, N_L), dtype=np.float32))
            w_ff4p.append(np.zeros((N_L, N_L), dtype=np.float32))
            w_nmda_pfc.append(np.zeros((2, 2 * N_L), dtype=np.float32))
            w_err_pfc.append(np.zeros((2, 2 * N_L), dtype=np.float32))
            w_fbp4.append(np.zeros((N_L, 2 * N_L), dtype=np.float32))
            w_fb41.append(np.zeros((N_L, 2 * N_L), dtype=np.float32))

        wt = np.zeros((2, N_TRACE), dtype=np.float32)
        wt[0, : N_TRACE // 2] = 1.0
        wt[1, N_TRACE // 2 :] = 1.0
        w_tr.append(wt)

    return {
        "W_ee_all": jnp.stack([jnp.asarray(np.stack(w_ee_all[ai])) for ai in range(3)], axis=0),
        "W_epv_all": jnp.stack([jnp.asarray(np.stack(w_epv_all[ai])) for ai in range(3)], axis=0),
        "W_esst_all": jnp.stack([jnp.asarray(np.stack(w_esst_all[ai])) for ai in range(3)], axis=0),
        "W_pve_all": jnp.stack([jnp.asarray(np.stack(w_pve_all[ai])) for ai in range(3)], axis=0),
        "W_sste_all": jnp.stack([jnp.asarray(np.stack(w_sste_all[ai])) for ai in range(3)], axis=0),
        "W_ff_v1_v4": jnp.asarray(np.stack(w_ff14)),
        "W_ff_v4_pfc": jnp.asarray(np.stack(w_ff4p)),
        "W_v1_pfc_nmda": jnp.asarray(np.stack(w_nmda_pfc)),
        "W_err_pfc": jnp.asarray(np.stack(w_err_pfc)),
        "W_fb_pfc_v4": jnp.asarray(np.stack(w_fbp4)),
        "W_fb_v4_v1": jnp.asarray(np.stack(w_fb41)),
        "W_v1_trace": jnp.asarray(np.stack(w_tr)),
    }


def build_full288_runner(
    S: int,
    t_p_max: int,
    t_d: int,
    *,
    dt_ms_val: float = 2.0,
    tau_iti_s: float = 0.25,
    basis_mode: str = "additive",
    v4_spont_base: float = 0.12,
    lr_scale: float = 1.0,
    err_pfc_gain: float = 0.15,
    nmda_v4_gain: float = 0.08,
    pfc_inh_scale: float = 1.15,
    record_w_traj: bool = False,
):
    """Compile the exact-exponential 288-neuron V1->V4->PFC hierarchy block runner.

    Supports:
      - arbitrary dt_ms in {2.0, 1.0, 0.5}
      - basis_mode in {"additive", "conjunctive"}
      - per-seed independent jitter lengths slot_len_p[T, S]
      - plastic_mask[T] (0=static, 1=plastic)
      - external online replay W_p_replay[T, S, 2, D] (if use_replay_w=True)
      - optional excitatory impulse perturbation (perturb_trial, perturb_steps, perturb_amp)
    """
    import jax
    import jax.numpy as jnp

    D = basis_dim(basis_mode)
    t_max = max(t_p_max, t_d)
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    ref_steps = max(1, int(round(2.0 / dt_ms_val)))
    rate_scale = jnp.float32(1000.0 / dt_ms_val)
    t_skip = int(round(60.0 / dt_ms_val))

    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(v4_spont_base)

    tau_slow = jnp.asarray(TAU_SLOW_NP, dtype=jnp.float32)[None, :]  # (1, 24)
    inv_tau_slow = jnp.float32(1.0) / tau_slow
    dec_slow_decay = jnp.exp(-dt_s * inv_tau_slow)
    alpha_slow_j = jnp.float32(ALPHA_SLOW)

    inv_tau_fast = jnp.float32(1.0 / TAU_FAST_S)
    dec_fast_decay = jnp.exp(-dt_s * inv_tau_fast)
    alpha_fast_j = jnp.float32(ALPHA_FAST)

    theta_h = jnp.asarray(THETA_H_NP, dtype=jnp.float32)[None, :]
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z_slow = jnp.exp(-jnp.float32(2.000) * inv_tau_slow)
    iti_decay_z_fast = jnp.float32(math.exp(-2.000 / TAU_FAST_S))
    lr_j = jnp.float32(0.30 * float(lr_scale))
    wd_j = jnp.float32(0.01 * float(lr_scale))
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(nmda_v4_gain)
    pfc_inh_j = jnp.float32(pfc_inh_scale)

    def _compute_h_pre(z_sl, z_fa):
        h_rbf = jnp.exp(-0.5 * ((z_sl - theta_h) / jnp.float32(THETA_SIGMA)) ** 2) * (z_sl > jnp.float32(0.12))
        if basis_mode == "additive":
            return h_rbf
        # Slow summary (persistent trace distinguishing p1=A vs p1=B before p4)
        s_a = jnp.clip(jnp.mean(z_sl[:, : N_TRACE // 2], axis=1, keepdims=True) * jnp.float32(1.8), 0.0, 1.0)
        s_b = jnp.clip(jnp.mean(z_sl[:, N_TRACE // 2 :], axis=1, keepdims=True) * jnp.float32(1.8), 0.0, 1.0)
        # Difference-amplified slow/fast identity features for dendritic NMDA coincidence detection
        s_sum = s_a + s_b + jnp.float32(1e-6)
        f_sum = z_fa[:, 0:1] + z_fa[:, 1:2] + jnp.float32(1e-6)
        p_s_a = s_a / s_sum
        p_s_b = s_b / s_sum
        p_f_a = z_fa[:, 0:1] / f_sum
        p_f_b = z_fa[:, 1:2] / f_sum
        # 4 conjunctive NMDA coincidence channels: (slow_A, slow_B) x (fast_A, fast_B)
        c_aa = p_s_a * p_f_a
        c_ab = p_s_a * p_f_b
        c_ba = p_s_b * p_f_a
        c_bb = p_s_b * p_f_b
        # Gate conjunctive terms by presence of both traces
        gate = jnp.clip((s_a + s_b) * jnp.float32(1.5), 0.0, 1.0) * jnp.clip((z_fa[:, 0:1] + z_fa[:, 1:2]) * jnp.float32(1.5), 0.0, 1.0)
        conj = jnp.concatenate([c_aa, c_ab, c_ba, c_bb], axis=1) * gate
        return jnp.concatenate([h_rbf, z_fa, conj, p_s_a * gate, p_s_b * gate], axis=1)

    @jax.jit
    def _run_288(
        init_state,
        W_pred_init,
        seq_idx,
        drv_lut,
        drv_d,
        plastic_mask,
        weights_dict,
        key_base,
        slot_len_p,
        use_replay_w,
        W_p_replay,
        perturb_trial,
        perturb_steps,
        perturb_amp,
    ):
        W_ee_all = weights_dict["W_ee_all"]
        W_epv_all = weights_dict["W_epv_all"]
        W_esst_all = weights_dict["W_esst_all"]
        W_pve_all = weights_dict["W_pve_all"]
        W_sste_all = weights_dict["W_sste_all"]
        W_ff_v1_v4 = weights_dict["W_ff_v1_v4"]
        W_ff_v4_pfc = weights_dict["W_ff_v4_pfc"]
        W_v1_pfc_nmda = weights_dict["W_v1_pfc_nmda"]
        W_err_pfc = weights_dict["W_err_pfc"]
        W_fb_pfc_v4 = weights_dict["W_fb_pfc_v4"]
        W_fb_v4_v1 = weights_dict["W_fb_v4_v1"]
        W_v1_trace = weights_dict["W_v1_trace"]

        def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale, extra_exc):
            bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
            ga = ga * dec_ampa + jnp.float32(0.24) * bg
            ga = ga.at[:, :N_L].add(ext_m)
            ga = ga.at[:, N_L:N_E].add(ext_sd)
            ga = ga.at[:, :N_E].add(extra_exc)
            gn = gn * dec_nmda
            gn = gn.at[:, N_L:N_E].add(nmda_sd)
            gpv = gpv * dec_pv
            gsst = gsst * dec_sst

            act = ref == 0
            # Exact-exponential membrane update (dt-invariant conductance integration)
            g_nmda_full = jnp.zeros_like(v).at[:, :N_E].set(gn)
            g_inh = jnp.zeros_like(v).at[:, :N_E].set(gpv + gsst)
            g_tot = jnp.float32(1.0) + ga + g_nmda_full + g_inh
            v_inf = (jnp.float32(-70.0 + 11.0) + g_inh * jnp.float32(-80.0)) / g_tot
            v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)

            v = jnp.where(act, v_next, jnp.float32(-65.0))
            sp = act & (v >= jnp.float32(-50.0))
            v = jnp.where(sp, jnp.float32(-65.0), v)
            ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))

            sp_e = sp[:, :N_E].astype(jnp.float32)
            sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
            sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
            ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
            ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
            gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
            gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
            return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len_vec, key_slot, do_perturb):
            # s_len_vec has shape (S,) for per-seed independent jitter lengths!
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, z_fast, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                active = (t_idx < s_len_vec)  # (S,)
                act_col = active[:, None]
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                p_on = do_perturb & (t_idx < perturb_steps)
                ex_exc = jnp.where(p_on, perturb_amp, jnp.float32(0.0))

                x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65)) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1, jnp.float32(1.0), jnp.float32(0.0),
                )

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                ext_v4_m = ff_14 + jnp.concatenate([
                    jnp.broadcast_to(jnp.float32(0.045) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.045) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ext_v4_m, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4, jnp.float32(1.0), ex_exc,
                )

                # Strictly delayed spiking V4_S readout (zero_u_ab_oracle_in_pfc = True)
                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([
                    v4_s_delayed[:, :HALF_L].sum(axis=1),
                    v4_s_delayed[:, HALF_L:].sum(axis=1),
                ], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                # Spontaneous baseline subtraction + divisive normalization
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_norm = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))

                # Exact-ODE stimulus-gated bounded trace updates (z_slow, z_fast in [0, 1])
                drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, W_v1_trace)
                rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                z_sl_dec = z_slow * dec_slow_decay
                z_slow = jnp.clip(jnp.where(is_stim_f > 0.5, z_sl_stim, z_sl_dec), 0.0, 1.0)

                rate_fa = inv_tau_fast + alpha_fast_j * r_v4_norm
                z_fa_inf = (alpha_fast_j * r_v4_norm) / rate_fa
                z_fa_stim = z_fa_inf + (z_fast - z_fa_inf) * jnp.exp(-rate_fa * dt_s)
                z_fa_dec = z_fast * dec_fast_decay
                z_fast = jnp.clip(jnp.where(is_stim_f > 0.5, z_fa_stim, z_fa_dec), 0.0, 1.0)

                err_ab = is_stim_f * jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff_4p, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp, pfc_inh_j, ex_exc,
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, z_fast, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                out_carry = jax.tree_util.tree_map(
                    lambda nw, old: jnp.where(act_col if nw.ndim == 2 else act_col[:, None], nw, old),
                    new_carry,
                    carry,
                )
                sp_e_rates = jnp.stack([
                    jnp.mean(jnp.where(act_col, sp1_e, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp4_e, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, spp_e, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp1_pv, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp4_pv, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, spp_pv, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp1_sst, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp4_sst, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, spp_sst, 0.0), axis=1),
                ], axis=1) * rate_scale
                return out_carry, (sp_e_rates, jnp.where(act_col, r_v4_norm, jnp.float32(0.0)))

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange_2d = jnp.arange(t_max, dtype=jnp.int32)[:, None]  # (t_max, 1)

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti, pl_f, p_len_vec, w_rep_tr = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)
            t_d_vec = jnp.full((S,), t_d, dtype=jnp.int32)
            # slot_len: (9, S)
            slot_len = jnp.stack([t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec], axis=0)
            is_pt_trial = ti == perturb_trial
            slot_idx_arr = jnp.arange(9, dtype=jnp.int32)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len_vec, stim_pos, slot_k, slot_i = s_xs
                W_p_eff = jnp.where(use_replay_w > 0.5, w_rep_tr, W_p)
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl, z_fa = st[19], st[20]
                h_pre = _compute_h_pre(z_sl, z_fa)
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p_eff, h_pre), 0.0, 1.5)
                pred_diff = pred_ab[:, 1] - pred_ab[:, 0]
                do_pt = is_pt_trial & (slot_i == 6)  # delay slot right before p4
                st_out, (sp_r, r_v4_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len_vec, slot_k, do_pt)

                # Skip first 60 ms to eliminate delay-slot spillover into r_slot
                valid_m = (t_arange_2d >= t_skip) & (t_arange_2d < s_len_vec[None, :])
                denom = jnp.maximum(jnp.sum(valid_m.astype(jnp.float32), axis=0, keepdims=True).T, jnp.float32(1.0))
                r_slot = jnp.sum(r_v4_hist * valid_m[:, :, None].astype(jnp.float32), axis=0) / denom
                dw = lr_j * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - wd_j * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where((pl_f > 0.5) & (is_stim_f > 0.5) & (use_replay_w < 0.5), jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                act_m = (t_arange_2d < s_len_vec[None, :]).astype(jnp.float32)
                r_denom = jnp.maximum(jnp.sum(act_m, axis=0, keepdims=True).T, jnp.float32(1.0))
                r_mean = jnp.sum(sp_r * act_m[:, :, None], axis=0) / r_denom
                return (st_out, W_p_new), (pred_diff, r_mean, r_slot, jnp.mean(st_out[19], axis=1))

            (st, W_p), (preds_9, rates_9, rslot_9, zmean_9) = jax.lax.scan(
                _slot_step, (st_init, W_p_init), (slot_is_stim, slot_len, slot_stim_pos, ks, slot_idx_arr)
            )
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            z_sl_new = st[19] * iti_decay_z_slow
            z_fa_new = st[20] * iti_decay_z_fast
            st = (*st[:18], x_new, z_sl_new, z_fa_new, *st[21:])
            w_rec = W_p_init if record_w_traj else jnp.zeros((1,), jnp.float32)
            # slot index 7 is p4 (strictly pre-p4 causal prediction!)
            return (st, W_p), (preds_9[7], rates_9[7], rates_9[6], rslot_9[7], zmean_9, w_rec)

        _, (p4_preds, p4_rates, d3_rates, p4_rslot, zmean_9, w_traj) = jax.lax.scan(
            _trial_step,
            (init_state, W_pred_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32), plastic_mask, slot_len_p, W_p_replay),
        )
        return p4_preds, p4_rates, d3_rates, p4_rslot, zmean_9, w_traj

    return _run_288


def make_init_state(S: int, dt_ms_val: float = 2.0):
    import jax.numpy as jnp

    ff_steps = max(1, int(round(16.0 / dt_ms_val)))
    fb_steps = max(1, int(round(40.0 / dt_ms_val)))

    def _area():
        return (
            jnp.full((S, N_TOT), -68.0, jnp.float32),
            jnp.zeros((S, N_TOT), jnp.int32),
            jnp.zeros((S, N_TOT), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
        )

    return (
        *_area(), *_area(), *_area(),
        jnp.ones((S, 2), jnp.float32),
        jnp.zeros((S, N_TRACE), jnp.float32),
        jnp.zeros((S, N_FAST), jnp.float32),
        jnp.zeros((S, ff_steps, N_L), jnp.float32),
        jnp.zeros((S, ff_steps, N_L), jnp.float32),
        jnp.zeros((S, fb_steps, N_L), jnp.float32),
        jnp.zeros((S, fb_steps, N_L), jnp.float32),
        jnp.zeros((S, 2), jnp.float32),
    )


def eval_reduced_additive_ref(stream: list[tuple[str, str, str, str]], seed_val: int, *, mode: str = "plastic") -> np.ndarray:
    """Matched reduced per-slot W_p @ h_pre readout using the exact same ODE trace math."""
    guard_seed(seed_val)
    rg = np.random.default_rng(seed_val + 88000)
    W_p = np.zeros((2, N_TRACE), dtype=np.float64)
    pred_diff = np.zeros(len(stream), dtype=np.float64)
    z_sl = np.zeros(N_TRACE, dtype=np.float64)
    for ti, seq in enumerate(stream):
        z_sl = exact_trace_step_np(z_sl, 0.0, 2.0, TAU_SLOW_NP, ALPHA_SLOW, is_stim=False)
        plastic_now = (mode == "plastic") or (mode == "frozen_ep1" and ti < 80)
        for pos in range(4):
            z_sl = exact_trace_step_np(z_sl, 0.0, 0.500, TAU_SLOW_NP, ALPHA_SLOW, is_stim=False)
            h_pre = np.exp(-0.5 * ((z_sl - THETA_H_NP) / THETA_SIGMA) ** 2) * (z_sl > 0.12)
            pred_ab = np.clip(W_p @ h_pre, 0.0, 1.5)
            if pos == 3:
                pred_diff[ti] = float(pred_ab[1] - pred_ab[0])
            r_slot = np.array([1.0 if seq[pos] == "A" else 0.0, 1.0 if seq[pos] == "B" else 0.0], dtype=np.float64)
            r_slot = np.clip(r_slot + rg.normal(0.0, 0.10, size=2), 0.0, 1.5)
            if plastic_now:
                dw = 0.30 * np.outer(r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[None, :])
                W_p = np.clip(W_p + dw, 0.0, 2.5)
            drv = np.concatenate([np.full(N_TRACE // 2, r_slot[0]), np.full(N_TRACE // 2, r_slot[1])])
            z_sl = exact_trace_step_np(z_sl, drv, 0.531, TAU_SLOW_NP, ALPHA_SLOW, is_stim=True)
    return pred_diff
