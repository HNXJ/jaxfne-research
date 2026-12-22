"""Fixation-OGLO 5-Area Augmented Blind Developmental Screen (V1 -> V4 -> TEO -> FEF -> PFC).

Spec: docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE0_V1.md
Scales the frozen 3-area ``S3_C_RelEnv_DivNormH_Quad`` architecture to 5 areas
(5 x 96 = 480 LIF neurons) on strictly disjoint ``OGLO5_DEV_SEEDS_8 = [4018..4025]``.

Zero-shortcut invariants:
  - ``use_is_stim_flag = False``
  - Continuous exponential ITI decay across all dynamical states (incl. ``amp_env``,
    ``r_teo_ab``, ``prev_ev``)
  - ``v4_direct_bypass = 0.0``, ``zero_u_ab_oracle_in_pfc = True``, ``k_v = 0.0``
  - ``empirical_omission_data_accessed = False``
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from jomission.fixation_boat.glo_cascade import (
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    C3_THETA_NP,
)
from jomission.fixation_boat.glo_full288 import HALF_L, N_E, N_L, N_PV, N_SST, N_TOT, N_TRACE
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference
from jomission.fixation_oglo.oglo_mechanisms import (
    M2_COS_TH,
    M2_DRIVE_GAIN,
    M2_NEG_GAIN,
    PRED_SUM_TH,
    SLOT_D1,
    SLOT_D2,
    SLOT_D3,
    SLOT_FX,
    SLOT_NAMES,
    SLOT_P1,
    SLOT_P2,
    SLOT_P3,
    SLOT_P4,
)
from jomission.fixation_oglo.oglo_paradigm import (
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    OMIT_CODE_INTACT,
    OMIT_CODE_P2,
    OMIT_CODE_P3,
    OMIT_CODE_P4,
    _FORBIDDEN_GLO_SEEDS,
    generate_oglo_12cond_block,
)
from jomission.fixation_oglo.oglo_stage1 import PREV_EV_TAU_S, QUAD_GAIN
from jomission.fixation_oglo.oglo_stage3 import (
    DIVNORM_EPS,
    ENV_FLOOR_TH,
    ENV_REL_TH,
    ENV_TAU_S,
)
from jomission.fixation_oglo.oglo_stage4 import MATCHED_DUTY_NOPHASE

AREAS_5: tuple[str, ...] = ("V1", "V4", "TEO", "FEF", "PFC")
OGLO5_DEV_SEEDS_8: list[int] = [4018, 4019, 4020, 4021, 4022, 4023, 4024, 4025]
OGLO5_CONF_SEEDS_8: list[int] = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]

INH_SCALES_5: tuple[float, ...] = (1.0, 1.0, 1.0, 1.15, 1.30)
FF_SCALES_5: tuple[float, ...] = (3.2, 2.8, 2.8, 2.8)  # V1->V4, V4->TEO, TEO->FEF, FEF->PFC
FB_SCALES_5: tuple[float, ...] = (1.20, 1.00, 0.80, 0.10)  # PFC->FEF, FEF->TEO, TEO->V4, V4->V1
ERR_PFC_GAIN_5: float = 0.70
ERR_FEF_GAIN_5: float = 0.45
NMDA_FEF_FACTOR_5: float = 0.50

OGLO5_STAGE0_ARMS: dict[str, dict[str, Any]] = {
    "A5_M0_SensoryGated": {
        "freq_hz": 1.00,
        "phase_gate_mode": "sensory_only",
    },
    "A5_M1_S3C_1p00Hz": {
        "freq_hz": 1.00,
        "phase_gate_mode": "cos",
    },
    "A5_M2_S3C_Detune_1p25Hz": {
        "freq_hz": 1.25,
        "phase_gate_mode": "cos",
    },
    "A5_M3_S3C_AmpMatched_NoPhase": {
        "freq_hz": 1.00,
        "phase_gate_mode": "amp_only_duty",
    },
}

OGLO5_STAGE0_ARM_NAMES: tuple[str, ...] = tuple(OGLO5_STAGE0_ARMS.keys())


def area5_group_indices(area: str, group: str) -> np.ndarray:
    """Flat neuron indices inside the 480-neuron (5 x 96) state vector."""
    ai = AREAS_5.index(area)
    base = ai * N_TOT
    if group == "E":
        return np.arange(base, base + N_E, dtype=np.int32)
    if group == "PV":
        return np.arange(base + N_E, base + N_E + N_PV, dtype=np.int32)
    if group == "SST":
        return np.arange(base + N_E + N_PV, base + N_TOT, dtype=np.int32)
    raise ValueError(f"Unknown neuron group {group!r}")


def lamina5_indices(area: str, lamina: str) -> np.ndarray:
    """Flat laminar excitatory indices (M, S, D, or XG=S+D) inside 480-neuron vector."""
    ai = AREAS_5.index(area)
    base = ai * N_TOT
    if lamina == "M":
        return np.arange(base, base + N_L, dtype=np.int32)
    if lamina == "S":
        return np.arange(base + N_L, base + 2 * N_L, dtype=np.int32)
    if lamina == "D":
        return np.arange(base + 2 * N_L, base + 3 * N_L, dtype=np.int32)
    if lamina == "XG":
        return np.arange(base + N_L, base + 3 * N_L, dtype=np.int32)
    raise ValueError(f"Unknown lamina {lamina!r}")


def validate_oglo5_dev_seeds(seeds: list[int]) -> None:
    """Fail-closed guard allowing only OGLO5_DEV_SEEDS_8."""
    if not seeds:
        raise ValueError("Seed list must be non-empty.")
    forbidden = set(_FORBIDDEN_GLO_SEEDS) | set(OGLO_DEV_SEEDS_8) | set(OGLO_CONF_SEEDS_8)
    overlap_prev = sorted(set(seeds) & forbidden)
    if overlap_prev:
        raise ValueError(f"Forbidden Fixation-GLO / 3-area OGLO seeds detected: {overlap_prev}")
    overlap_conf = sorted(set(seeds) & set(OGLO5_CONF_SEEDS_8))
    if overlap_conf:
        raise ValueError(
            f"Reserved OGLO5_CONF_SEEDS_8 detected in dev run: {overlap_conf}. "
            "5-area confirmation seeds require separate explicit owner authorization."
        )
    non_dev = sorted(set(seeds) - set(OGLO5_DEV_SEEDS_8))
    if non_dev:
        raise ValueError(f"Unexpected non-dev seeds for 5-area Stage 0: {non_dev}")


def build_5area_weights(
    seeds: list[int],
    *,
    ms_lo: float = 0.24,
    ms_hi: float = 0.36,
    ms_p: float = 0.50,
    ss_gain: float = 2.8,
    p_err: float = 0.125,
    sparse_fb_frac: float = 0.30,
    laminar_ei: bool = True,
    ff_fef_pfc_scale: float | None = None,
) -> dict[str, Any]:
    """Build local and interareal weights for 5 areas (480 LIF neurons), mirroring FROZEN_W."""
    import jax.numpy as jnp

    validate_oglo5_dev_seeds(seeds)
    n_areas = len(AREAS_5)

    w_ee_all = [[] for _ in range(n_areas)]
    w_epv_all = [[] for _ in range(n_areas)]
    w_esst_all = [[] for _ in range(n_areas)]
    w_pve_all = [[] for _ in range(n_areas)]
    w_sste_all = [[] for _ in range(n_areas)]

    w_ff = [[] for _ in range(n_areas - 1)]  # V1->V4, V4->TEO, TEO->FEF, FEF->PFC
    w_fb = [[] for _ in range(n_areas - 1)]  # V4->V1, TEO->V4, FEF->TEO, PFC->FEF
    w_nmda_pfc, w_nmda_fef = [], []
    w_err_pfc, w_err_fef = [], []
    w_tr = []

    ch_mask = np.full((N_L, N_L), 0.10, dtype=np.float32)
    ch_mask[:HALF_L, :HALF_L] = 1.0
    ch_mask[HALF_L:, HALF_L:] = 1.0
    ee_ch_mask = np.tile(np.where(ch_mask > 0.5, 1.35, 0.15).astype(np.float32), (3, 3))

    for s in seeds:
        rng = np.random.default_rng(s + 51000)
        for ai in range(n_areas):
            wee = (rng.random((N_E, N_E)) < 0.16) * rng.uniform(0.018, 0.036, size=(N_E, N_E)) * ee_ch_mask
            ms_block = (rng.random((N_L, N_L)) < float(ms_p)) * rng.uniform(float(ms_lo), float(ms_hi), size=(N_L, N_L)) * ch_mask
            wee[:N_L, N_L : 2 * N_L] = ms_block
            wee[N_L : 2 * N_L, N_L : 2 * N_L] *= float(ss_gain)
            wee[N_L : 2 * N_L, 2 * N_L :] *= 1.5
            w_ee_all[ai].append(wee.astype(np.float32))

            w_epv = (rng.random((N_E, N_PV)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_E, N_PV))
            w_esst = (rng.random((N_E, N_SST)) < 0.20) * rng.uniform(0.04, 0.08, size=(N_E, N_SST))
            if laminar_ei:
                w_epv[: 2 * N_L, :] *= 1.15
                w_epv[2 * N_L :, :] *= 0.25
                w_esst[: 2 * N_L, :] *= 1.15
                w_esst[2 * N_L :, :] *= 0.25
            w_epv_all[ai].append(w_epv.astype(np.float32))
            w_esst_all[ai].append(w_esst.astype(np.float32))
            w_pve_all[ai].append(((rng.random((N_PV, N_E)) < 0.30) * rng.uniform(0.09, 0.16, size=(N_PV, N_E))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((N_SST, N_E)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_SST, N_E))).astype(np.float32))

        ff_scales_eff = (
            FF_SCALES_5[:3] + (float(ff_fef_pfc_scale),)
            if ff_fef_pfc_scale is not None
            else FF_SCALES_5
        )
        for fi, scale in enumerate(ff_scales_eff):
            lo, hi = (0.11, 0.17) if fi == 0 else (0.09, 0.14)
            w_ff[fi].append((float(scale) * (rng.random((N_L, N_L)) < 0.45) * rng.uniform(lo, hi, size=(N_L, N_L)) * ch_mask).astype(np.float32))

        # Feedback order stored low->high target: index 0=V4->V1, 1=TEO->V4, 2=FEF->TEO, 3=PFC->FEF
        fb_low_to_high = tuple(reversed(FB_SCALES_5))
        for bi, scale in enumerate(fb_low_to_high):
            fb_raw = float(scale) * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))
            if bi > 0 and sparse_fb_frac < 1.0:
                tgt_m = (rng.random(2 * N_L) < float(sparse_fb_frac)).astype(np.float32)
                if np.sum(tgt_m) < 2:
                    tgt_m[rng.choice(2 * N_L, size=2, replace=False)] = 1.0
                fb_raw = fb_raw * tgt_m[None, :]
            w_fb[bi].append(fb_raw.astype(np.float32))

        w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * N_L)).astype(np.float32))
        w_nmda_fef.append(rng.uniform(0.005, 0.010, size=(2, 2 * N_L)).astype(np.float32))

        mm_p = (rng.random(2 * N_L) < float(p_err)).astype(np.float32)
        if np.sum(mm_p) < 2:
            mm_p[rng.choice(2 * N_L, size=max(2, int(round(2 * N_L * p_err))), replace=False)] = 1.0
        w_err_pfc.append((mm_p[None, :] * rng.uniform(0.045, 0.075, size=(2, 2 * N_L))).astype(np.float32))

        mm_f = (rng.random(2 * N_L) < float(p_err)).astype(np.float32)
        if np.sum(mm_f) < 2:
            mm_f[rng.choice(2 * N_L, size=max(2, int(round(2 * N_L * p_err))), replace=False)] = 1.0
        w_err_fef.append((mm_f[None, :] * rng.uniform(0.045, 0.075, size=(2, 2 * N_L))).astype(np.float32))

        wt = np.zeros((2, N_TRACE), dtype=np.float32)
        wt[0, : N_TRACE // 2] = 1.0
        wt[1, N_TRACE // 2 :] = 1.0
        w_tr.append(wt)

    return {
        "W_ee_all": jnp.stack([jnp.asarray(np.stack(w_ee_all[ai])) for ai in range(n_areas)], axis=0),
        "W_epv_all": jnp.stack([jnp.asarray(np.stack(w_epv_all[ai])) for ai in range(n_areas)], axis=0),
        "W_esst_all": jnp.stack([jnp.asarray(np.stack(w_esst_all[ai])) for ai in range(n_areas)], axis=0),
        "W_pve_all": jnp.stack([jnp.asarray(np.stack(w_pve_all[ai])) for ai in range(n_areas)], axis=0),
        "W_sste_all": jnp.stack([jnp.asarray(np.stack(w_sste_all[ai])) for ai in range(n_areas)], axis=0),
        "W_ff": jnp.stack([jnp.asarray(np.stack(w_ff[fi])) for fi in range(n_areas - 1)], axis=0),
        "W_fb": jnp.stack([jnp.asarray(np.stack(w_fb[bi])) for bi in range(n_areas - 1)], axis=0),
        "W_teo_pfc_nmda": jnp.asarray(np.stack(w_nmda_pfc)),
        "W_teo_fef_nmda": jnp.asarray(np.stack(w_nmda_fef)),
        "W_err_pfc": jnp.asarray(np.stack(w_err_pfc)),
        "W_err_fef": jnp.asarray(np.stack(w_err_fef)),
        "W_teo_trace": jnp.asarray(np.stack(w_tr)),
    }


def run_oglo_5area_arm(
    arm: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    n_hab: int = 120,
    n_main: int = 120,
    n_ctrl_warmup: int = 120,
    n_ctrl: int = 120,
    slot_dur_s: float = 0.50,
    iti_s: float = 2.0,
    inh_scale_pfc: float | None = None,
    phase_gate_mode_override: str | None = None,
    freq_hz_override: float | None = None,
    arm_label_override: str | None = None,
) -> dict[str, Any]:
    """Run one 5-area (480-neuron) arm across the canonical 12-condition OGLO paradigm."""
    if arm not in OGLO5_STAGE0_ARMS:
        raise ValueError(f"Unknown 5-area arm {arm!r}; expected one of {OGLO5_STAGE0_ARM_NAMES}")
    validate_oglo5_dev_seeds(seeds)
    cfg = dict(OGLO5_STAGE0_ARMS[arm])
    if phase_gate_mode_override is not None:
        cfg["phase_gate_mode"] = phase_gate_mode_override
    if freq_hz_override is not None:
        cfg["freq_hz"] = float(freq_hz_override)
    display_arm = arm_label_override if arm_label_override is not None else arm

    import jax
    import jax.numpy as jnp

    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    n_areas = len(AREAS_5)
    dt_ms_val = 2.0
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    delay_steps = max(1, int(round(10.0 / dt_ms_val)))  # 10 ms buffer = 5 steps @ 2 ms
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    dt_s_f = float(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    t_skip = min(30, max(5, t_p // 8))
    dec_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    teo_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_pfc_g = jnp.float32(ERR_PFC_GAIN_5)
    err_fef_g = jnp.float32(ERR_FEF_GAIN_5)
    nmda_pfc_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    nmda_fef_g = jnp.float32(FROZEN_R["nmda_v4_gain"] * NMDA_FEF_FACTOR_5)
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    tau_std_s = 0.65
    inv_tau_std = jnp.float32(1.0 / tau_std_s)
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / tau_std_s))
    sym_iti_dec = jnp.float32(math.exp(-float(iti_s) / PREV_EV_TAU_S))
    dec_env_dt = jnp.float32(math.exp(-dt_s_f / ENV_TAU_S))
    dec_env_iti = jnp.float32(math.exp(-float(iti_s) / ENV_TAU_S))
    env_rel_th = jnp.float32(ENV_REL_TH)
    divnorm_eps = jnp.float32(DIVNORM_EPS)
    inh_scales_tuple = (
        INH_SCALES_5[:4] + (float(inh_scale_pfc),)
        if inh_scale_pfc is not None
        else INH_SCALES_5
    )
    inh_scales = jnp.asarray(inh_scales_tuple, dtype=jnp.float32)

    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1, c3_a2 = jnp.float32(1.0) / c3_t1, jnp.float32(1.0) / c3_t2
    c3_alpha, c3_beta = jnp.float32(C3_ALPHA), jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma, c3_gate = jnp.float32(C3_SIGMA), jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt, c3_e2_dt = jnp.exp(-c3_a1 * dt_s), jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_j = jnp.float32(iti_s)
    c3_e1_iti, c3_e2_iti = jnp.exp(-c3_a1 * iti_j), jnp.exp(-c3_a2 * iti_j)
    c3_coef_iti = c3_beta * iti_j * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_j)

    omega = 2.0 * math.pi * float(cfg["freq_hz"])
    tau_osc = 0.85
    lam_dt = np.exp(complex(-1.0 / tau_osc, omega) * dt_s_f)
    osc_c_dt = jnp.float32(np.real(lam_dt))
    osc_s_dt = jnp.float32(np.imag(lam_dt))
    lam_iti = np.exp(complex(-1.0 / tau_osc, omega) * float(iti_s))
    osc_c_iti = jnp.float32(np.real(lam_iti))
    osc_s_iti = jnp.float32(np.imag(lam_iti))

    phase_mode = str(cfg["phase_gate_mode"])
    duty_nophase = jnp.float32(MATCHED_DUTY_NOPHASE)
    pred_sum_th = jnp.float32(PRED_SUM_TH)
    drive_gain = jnp.float32(M2_DRIVE_GAIN)
    amp_th = jnp.float32(ENV_FLOOR_TH)
    cos_th = jnp.float32(M2_COS_TH)
    neg_gain = jnp.float32(M2_NEG_GAIN)
    quad_gain = jnp.float32(QUAD_GAIN)

    drv_lut = jnp.array(
        [
            np.broadcast_to(np.array([1.0, 0.0], np.float32), (t_p, 2)),
            np.broadcast_to(np.array([0.0, 1.0], np.float32), (t_p, 2)),
            np.zeros((t_p, 2), dtype=np.float32),
        ],
        dtype=jnp.float32,
    )
    drv_d_b = jnp.zeros((t_p, S, 2), dtype=jnp.float32)

    def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale, ms_scale_ab=None):
        bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
        ga = ga * dec_ampa + bg_j * bg
        ga = ga.at[:, :N_L].add(ext_m)
        ga = ga.at[:, N_L:N_E].add(ext_sd)
        gn = gn * dec_nmda
        gn = gn.at[:, N_L:N_E].add(nmda_sd)
        gpv = gpv * dec_pv
        gsst = gsst * dec_sst
        act = ref == 0
        g_nmda_full = jnp.zeros_like(v).at[:, :N_E].set(gn)
        g_inh = jnp.zeros_like(v).at[:, :N_E].set(gpv + gsst)
        g_tot = jnp.float32(1.0) + ga + g_nmda_full + g_inh
        v_inf = (jnp.float32(-70.0) + ton_j + g_inh * jnp.float32(-80.0)) / g_tot
        v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)
        v = jnp.where(act, v_next, jnp.float32(-65.0))
        sp = act & (v >= jnp.float32(-50.0))
        v = jnp.where(sp, jnp.float32(-65.0), v)
        ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))
        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            sp_e_ms = jnp.concatenate([sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1], sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2]], axis=1)
            ga = ga.at[:, :N_L].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, :N_L]))
            ga = ga.at[:, N_L : 2 * N_L].add(
                jnp.einsum("si,sij->sj", sp_e_ms, W_ee[:, :N_L, N_L : 2 * N_L])
                + jnp.einsum("si,sij->sj", sp_e[:, N_L:], W_ee[:, N_L:, N_L : 2 * N_L])
            )
            ga = ga.at[:, 2 * N_L : N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, 2 * N_L :]))
        else:
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp.astype(jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, osc_init, seq_idx, key_base):
        def _run_slot(state, osc_st, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (vs, refs, gas, gpvs, gssts, gns, x_std, x_ms, z1, z2, ff_bufs, fb_bufs, r_teo_ab, ox, oy, prev_ev, amp_env) = carry
                u_ab, t_idx = xs
                ks = jax.random.split(jax.random.fold_in(key_slot, t_idx), n_areas)

                x_std_n = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std_n
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)

                # Delayed TEO superficial readout drives cascade, oscillator, and mismatch computation.
                teo_sd = ff_bufs[2, :, 0, :]
                teo_ab_inst = jnp.stack([teo_sd[:, :HALF_L].sum(axis=1), teo_sd[:, HALF_L:].sum(axis=1)], axis=1) * rate_gain
                r_teo_ab_n = dec_read * r_teo_ab + (jnp.float32(1.0) - dec_read) * teo_ab_inst
                teo_ev = jnp.maximum(jnp.float32(0.0), r_teo_ab_n - teo_base)
                ev_sum = teo_ev[:, 0:1] + teo_ev[:, 1:2]
                rteo_n = teo_ev / (jnp.float32(0.35) + jnp.float32(0.65) * ev_sum)
                gate_pos = (ev_sum > gate_th).astype(jnp.float32)

                drv_sl = jnp.einsum("si,sij->sj", rteo_n * gate_pos, w_dict["W_teo_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)

                d_on = gate_pos[:, 0] * jnp.maximum(jnp.float32(0.0), ev_sum[:, 0] - prev_ev)
                ox_n = osc_c_dt * ox - osc_s_dt * oy + drive_gain * d_on
                oy_n = osc_s_dt * ox + osc_c_dt * oy
                prev_ev_n = ev_sum[:, 0]

                amp = jnp.sqrt(ox_n * ox_n + oy_n * oy_n)
                amp_env_n = dec_env_dt * amp_env + (jnp.float32(1.0) - dec_env_dt) * amp
                eff_amp_th = jnp.maximum(amp_th, env_rel_th * amp_env_n)
                env_ok = (amp > eff_amp_th).astype(jnp.float32)[:, None]
                pred_sum = pred_ab[:, 0:1] + pred_ab[:, 1:2]
                pred_active = (pred_sum > pred_sum_th).astype(jnp.float32)
                if phase_mode == "sensory_only":
                    gate_neg = gate_pos
                elif phase_mode == "cos":
                    cos_p = ox_n / jnp.maximum(amp, jnp.float32(1e-6))
                    phase_ok = (cos_p > cos_th).astype(jnp.float32)[:, None]
                    gate_neg = pred_active * env_ok * phase_ok
                else:
                    gate_neg = pred_active * env_ok * duty_nophase

                err_pos = gate_pos * jnp.maximum(jnp.float32(0.0), rteo_n - pred_ab)
                err_neg_raw = jnp.maximum(jnp.float32(0.0), pred_ab - rteo_n)
                err_neg = gate_neg * neg_gain * quad_gain * (err_neg_raw * err_neg_raw)
                err_ab = err_pos + err_neg

                err_pfc = err_pfc_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_pfc"])
                err_fef = err_fef_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_fef"])
                nmda_pfc = nmda_pfc_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_pfc_nmda"])
                nmda_fef = nmda_fef_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_fef_nmda"])
                z_nmda = jnp.zeros((S, 2 * N_L), jnp.float32)

                sp_e_list = []
                sp_all_list = []
                v_list, r_list, ga_list, gpv_list, gsst_list, gn_list = [], [], [], [], [], []
                for ai in range(n_areas):
                    if ai == 0:
                        ext_m = ext_v1_m
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[0, :, 0, :], w_dict["W_fb"][0])
                        nmda_sd = z_nmda
                        ms_arg = x_ms
                    elif ai < 3:  # V4 (1), TEO (2)
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[ai - 1, :, 0, :], w_dict["W_ff"][ai - 1])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[ai, :, 0, :], w_dict["W_fb"][ai])
                        nmda_sd = z_nmda
                        ms_arg = None
                    elif ai == 3:  # FEF
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[2, :, 0, :], w_dict["W_ff"][2])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[3, :, 0, :], w_dict["W_fb"][3]) + err_fef
                        nmda_sd = nmda_fef
                        ms_arg = None
                    else:  # PFC (4)
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[3, :, 0, :], w_dict["W_ff"][3])
                        ext_sd = err_pfc
                        nmda_sd = nmda_pfc
                        ms_arg = None

                    v_i, r_i, ga_i, gpv_i, gsst_i, gn_i, sp_e_i, sp_all_i = _area_step(
                        vs[ai], refs[ai], gas[ai], gpvs[ai], gssts[ai], gns[ai],
                        ext_m, ext_sd, nmda_sd,
                        w_dict["W_ee_all"][ai], w_dict["W_epv_all"][ai], w_dict["W_esst_all"][ai],
                        w_dict["W_pve_all"][ai], w_dict["W_sste_all"][ai],
                        ks[ai], inh_scales[ai], ms_scale_ab=ms_arg,
                    )
                    v_list.append(v_i)
                    r_list.append(r_i)
                    ga_list.append(ga_i)
                    gpv_list.append(gpv_i)
                    gsst_list.append(gsst_i)
                    gn_list.append(gn_i)
                    sp_e_list.append(sp_e_i)
                    sp_all_list.append(sp_all_i)

                m_rate_ab = jnp.stack([jnp.mean(sp_e_list[0][:, :HALF_L], axis=1), jnp.mean(sp_e_list[0][:, HALF_L:N_L], axis=1)], axis=1)
                x_ms_n = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)

                new_ff = jnp.stack([sp_e_list[ai][:, N_L : 2 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                new_fb = jnp.stack([sp_e_list[ai + 1][:, 2 * N_L : 3 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                ff_bufs_n = jnp.concatenate([ff_bufs[:, :, 1:, :], new_ff], axis=2)
                fb_bufs_n = jnp.concatenate([fb_bufs[:, :, 1:, :], new_fb], axis=2)

                next_carry = (
                    jnp.stack(v_list, axis=0),
                    jnp.stack(r_list, axis=0),
                    jnp.stack(ga_list, axis=0),
                    jnp.stack(gpv_list, axis=0),
                    jnp.stack(gsst_list, axis=0),
                    jnp.stack(gn_list, axis=0),
                    x_std_n, x_ms_n, z1_n, z2_n, ff_bufs_n, fb_bufs_n, r_teo_ab_n,
                    ox_n, oy_n, prev_ev_n, amp_env_n,
                )
                obs = (
                    jnp.concatenate(sp_all_list, axis=1),
                    rteo_n,
                    gate_pos[:, 0],
                    gate_neg[:, 0],
                    jnp.sum(err_neg, axis=1),
                    amp,
                    amp_env_n,
                )
                return next_carry, obs

            carry_in = (*state, *osc_st)
            carry_out, obs_out = jax.lax.scan(_step, carry_in, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))
            return carry_out[:13], carry_out[13:], obs_out

        def _do_one_slot(st, W_p, osc, u_sl, sk):
            z2_pre = st[9]
            h_raw = jnp.exp(-0.5 * ((z2_pre - c3_theta) / c3_sigma) ** 2) * (z2_pre > c3_gate)
            h_use = h_raw / (jnp.linalg.norm(h_raw, axis=1, keepdims=True) + divnorm_eps)
            pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_use), 0.0, 1.5)
            st_o, osc_o, (sp_t, rteo_h, gp_h, gn_h, en_h, amp_h, env_h) = _run_slot(st, osc, u_sl, pred, sk)
            r_sl = jnp.mean(rteo_h[t_skip:], axis=0)
            do_u = jnp.mean(gp_h[t_skip:]) > 0.25
            dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h_use) - jnp.float32(0.01) * (W_p * h_use[:, None, :])
            W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
            r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
            return st_o, W_n, osc_o, (r_mean, jnp.mean(gn_h, axis=0), jnp.mean(en_h, axis=0), jnp.mean(amp_h, axis=0), jnp.mean(env_h, axis=0))

        def _trial(tcarry, xs):
            st, W_p, osc = tcarry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)
            outs = []
            slot_specs = (
                (False, 0), (True, 0), (False, 0),
                (True, 1), (False, 0), (True, 2),
                (False, 0), (True, 3), (False, 0),
            )
            for sl_i, (is_stim, spos) in enumerate(slot_specs):
                u_sl = drv_lut[seq_s[:, spos]].transpose(1, 0, 2) if is_stim else drv_d_b
                st, W_p, osc, o_sl = _do_one_slot(st, W_p, osc, u_sl, ks[sl_i])
                outs.append(o_sl)

            # Continuous exponential ITI decay across all dynamical variables.
            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[6]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[7]) * iti_decay_std
            z1_n = st[8] * c3_e1_iti
            z2_n = jnp.clip(st[9] * c3_e2_iti + c3_coef_iti * st[8], 0.0, 1.0)
            r_teo_n = st[12] * sym_iti_dec
            st = (*st[:6], x_n, xm_n, z1_n, z2_n, st[10], st[11], r_teo_n)
            ox_i, oy_i, prev_ev_i, env_i = osc
            ox_n = osc_c_iti * ox_i - osc_s_iti * oy_i
            oy_n = osc_s_iti * ox_i + osc_c_iti * oy_i
            prev_ev_n = prev_ev_i * sym_iti_dec
            env_n = env_i * dec_env_iti
            stacked = tuple(jnp.stack([outs[i][k] for i in range(9)], axis=0) for k in range(len(outs[0])))
            return (st, W_p, (ox_n, oy_n, prev_ev_n, env_n)), stacked

        (st_e, W_e, osc_e), obs_all = jax.lax.scan(
            _trial,
            (init_state, W_p_init, osc_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)),
        )
        return st_e, W_e, osc_e, obs_all

    hab_tok, _ = generate_oglo_12cond_block(seeds, "habituation", n_hab, 81000)
    main_tok, main_om = generate_oglo_12cond_block(seeds, "main", n_main, 82000)
    cw_tok, _ = generate_oglo_12cond_block(seeds, "ctrl_warmup", n_ctrl_warmup, 83100)
    ctrl_tok, ctrl_om = generate_oglo_12cond_block(seeds, "ctrl", n_ctrl, 83200)

    z_area = jnp.zeros((n_areas, S, N_TOT), dtype=jnp.float32)
    z_g = jnp.zeros((n_areas, S, N_E), dtype=jnp.float32)
    z_gn = jnp.zeros((n_areas, S, N_E), dtype=jnp.float32)
    st0 = (
        jnp.full((n_areas, S, N_TOT), -65.0, dtype=jnp.float32),
        jnp.zeros((n_areas, S, N_TOT), dtype=jnp.int32),
        z_area, z_g, z_g, z_gn,
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32),
    )
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    z_s = jnp.zeros((S,), dtype=jnp.float32)
    osc0 = (z_s, z_s, z_s, z_s)

    st1, W1, osc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(hab_tok), jax.random.PRNGKey(601))
    _, _, _, m_obs = _run_blk(st1, W1, osc1, jnp.asarray(main_tok), jax.random.PRNGKey(602))
    stc1, Wc1, oscc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(cw_tok), jax.random.PRNGKey(701))
    _, _, _, c_obs = _run_blk(stc1, Wc1, oscc1, jnp.asarray(ctrl_tok), jax.random.PRNGKey(702))

    def _tr(arr, is_4d: bool = False):
        return np.asarray(arr).transpose(2, 0, 1, 3) if is_4d else np.asarray(arr).transpose(2, 0, 1)

    m_rm_n, c_rm_n = _tr(m_obs[0], True), _tr(c_obs[0], True)
    m_gn_n = _tr(m_obs[1])
    m_en_n = _tr(m_obs[2])
    m_ampm_n = _tr(m_obs[3])
    m_envm_n = _tr(m_obs[4])

    m_om = main_om.transpose(1, 0)
    c_om = ctrl_om.transpose(1, 0)
    w_err_pfc_np = np.asarray(w_dict["W_err_pfc"])
    tgt_masks = [np.sum(np.abs(w_err_pfc_np[si]), axis=0) > 1e-6 for si in range(S)]
    pfc_sd_start = 4 * N_TOT + N_L
    pfc_e_idx = area5_group_indices("PFC", "E")

    def _seed_stat(vals: list[float]) -> dict[str, Any]:
        return seed_inference(vals, null_value=0.0, metric_kind="contrast")

    p_slots = [SLOT_P1, SLOT_P2, SLOT_P3, SLOT_P4]
    mean_rates_active_p1p4: dict[str, Any] = {}
    mean_rates_intact_p4: dict[str, dict[str, float]] = {}
    mean_rates_by_pos_intact_hz: dict[str, dict[str, float]] = {}
    for a in AREAS_5:
        idx_e = area5_group_indices(a, "E")
        mean_rates_active_p1p4[a] = _seed_stat([
            float(np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, p_slots][:, :, idx_e]))
            for si in range(S)
        ])
        mean_rates_by_pos_intact_hz[a] = {
            p_nm: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, sl_i][:, idx_e])
                for si in range(S)
            ]))
            for p_nm, sl_i in zip(("p1", "p2", "p3", "p4"), p_slots)
        }
        mean_rates_intact_p4[a] = {
            g: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, area5_group_indices(a, g)])
                for si in range(S)
            ]))
            for g in ("E", "PV", "SST")
        }

    slot_9_gate_neg, slot_9_err_neg, slot_9_pfc_e_hz, slot_9_amp, slot_9_env = {}, {}, {}, {}, {}
    for sl_i, sl_nm in enumerate(SLOT_NAMES):
        slot_9_gate_neg[sl_nm] = float(np.mean([np.mean(m_gn_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_err_neg[sl_nm] = float(np.mean([np.mean(m_en_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_pfc_e_hz[sl_nm] = float(np.mean([np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i][:, pfc_e_idx]) for si in range(S)]))
        slot_9_amp[sl_nm] = float(np.mean([np.mean(m_ampm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_env[sl_nm] = float(np.mean([np.mean(m_envm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))

    fx_gate, fx_err, fa_delay_gate, fa_delay_err, omit_gate_all, omit_err_all = [], [], [], [], [], []
    for si in range(S):
        m_int = m_om[si] == OMIT_CODE_INTACT
        fx_gate.append(float(np.mean(m_gn_n[si, m_int, SLOT_FX])))
        fx_err.append(float(np.mean(m_en_n[si, m_int, SLOT_FX])))
        fa_delay_gate.append(float(np.mean(m_gn_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        fa_delay_err.append(float(np.mean(m_en_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        g_list, e_list = [], []
        for oc, sl in ((OMIT_CODE_P2, SLOT_P2), (OMIT_CODE_P3, SLOT_P3), (OMIT_CODE_P4, SLOT_P4)):
            mk = m_om[si] == oc
            g_list.append(float(np.mean(m_gn_n[si, mk, sl])))
            e_list.append(float(np.mean(m_en_n[si, mk, sl])))
        omit_gate_all.append(float(np.mean(g_list)))
        omit_err_all.append(float(np.mean(e_list)))
    gate_selectivity = [omit_gate_all[si] - fa_delay_gate[si] for si in range(S)]

    o_temp_vs_fx, o_temp_vs_delay, o_ident_pooled = {}, {}, {}
    o_ident_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    o_temp_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    laminar_xg_minus_m_temp, laminar_xg_minus_m_ident, intact_lo = {}, {}, {}

    for a in AREAS_5:
        idx_e = area5_group_indices(a, "E")
        idx_m = lamina5_indices(a, "M")
        idx_xg = lamina5_indices(a, "XG")
        v_tfx, v_tdel, v_id, v_lam_t, v_lam_i, v_lo = [], [], [], [], [], []
        pos_id: dict[str, list[float]] = {"p2": [], "p3": [], "p4": []}
        pos_tfx: dict[str, list[float]] = {"p2": [], "p3": [], "p4": []}
        for si in range(S):
            fx_e = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_e]))
            fx_m = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_m]))
            fx_xg = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_xg]))
            tfx_s, tdel_s, id_s, lamt_s, lami_s = [], [], [], [], []
            for p_name, oc, sl, dsl in (
                ("p2", OMIT_CODE_P2, SLOT_P2, SLOT_D1),
                ("p3", OMIT_CODE_P3, SLOT_P3, SLOT_D2),
                ("p4", OMIT_CODE_P4, SLOT_P4, SLOT_D3),
            ):
                mm, cm = m_om[si] == oc, c_om[si] == oc
                m_x_e = float(np.mean(m_rm_n[si, mm, sl][:, idx_e]))
                c_x_e = float(np.mean(c_rm_n[si, cm, sl][:, idx_e]))
                m_d_e = float(np.mean(m_rm_n[si, mm, dsl][:, idx_e]))
                tfx_s.append(m_x_e - fx_e)
                tdel_s.append(m_x_e - m_d_e)
                id_s.append(m_x_e - c_x_e)
                pos_tfx[p_name].append(m_x_e - fx_e)
                pos_id[p_name].append(m_x_e - c_x_e)
                m_x_m = float(np.mean(m_rm_n[si, mm, sl][:, idx_m]))
                m_x_xg = float(np.mean(m_rm_n[si, mm, sl][:, idx_xg]))
                c_x_m = float(np.mean(c_rm_n[si, cm, sl][:, idx_m]))
                c_x_xg = float(np.mean(c_rm_n[si, cm, sl][:, idx_xg]))
                lamt_s.append((m_x_xg - fx_xg) - (m_x_m - fx_m))
                lami_s.append((m_x_xg - c_x_xg) - (m_x_m - c_x_m))
            v_tfx.append(float(np.mean(tfx_s)))
            v_tdel.append(float(np.mean(tdel_s)))
            v_id.append(float(np.mean(id_s)))
            v_lam_t.append(float(np.mean(lamt_s)))
            v_lam_i.append(float(np.mean(lami_s)))
            m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
            md = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, idx_e]) - np.mean(m_rm_n[si, m_int, SLOT_P3][:, idx_e]))
            cd = float(np.mean(c_rm_n[si, c_int, SLOT_P4][:, idx_e]) - np.mean(c_rm_n[si, c_int, SLOT_P3][:, idx_e]))
            v_lo.append(md - cd)
        o_temp_vs_fx[a] = _seed_stat(v_tfx)
        o_temp_vs_delay[a] = _seed_stat(v_tdel)
        o_ident_pooled[a] = _seed_stat(v_id)
        laminar_xg_minus_m_temp[a] = _seed_stat(v_lam_t)
        laminar_xg_minus_m_ident[a] = _seed_stat(v_lam_i)
        intact_lo[a] = _seed_stat(v_lo)
        for p_name in ("p2", "p3", "p4"):
            o_temp_by_pos[p_name][a] = _seed_stat(pos_tfx[p_name])
            o_ident_by_pos[p_name][a] = _seed_stat(pos_id[p_name])

    tgt_dp4_intact = []
    for si in range(S):
        t_idx = pfc_sd_start + np.where(tgt_masks[si])[0]
        m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
        val = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, t_idx]) - np.mean(c_rm_n[si, c_int, SLOT_P4][:, t_idx])) if t_idx.size > 0 else 0.0
        tgt_dp4_intact.append(val)
    tgt_inf = _seed_stat(tgt_dp4_intact)

    e_rates = [mean_rates_intact_p4[a]["E"] for a in AREAS_5]
    finite_ok = all(np.isfinite(r) for r in e_rates) and np.isfinite(o_ident_pooled["PFC"]["mean"])
    admissibility = {
        "finite_all_seeds": bool(finite_ok),
        "rates_E_in_2_20_hz": all(2.0 <= r <= 20.0 for r in e_rates),
        "PFC_tgt_dP4_intact_lt_30_hz": bool(tgt_inf["mean"] < 30.0),
    }
    admissibility["all_pass"] = bool(all(admissibility.values()))

    wall = float(time.perf_counter() - t0)
    fx_g_inf = _seed_stat(fx_gate)
    fa_g_inf = _seed_stat(fa_delay_gate)
    om_g_inf = _seed_stat(omit_gate_all)
    sel_inf = _seed_stat(gate_selectivity)
    r_str = "/".join(f"{mean_rates_active_p1p4[a]['mean']:.1f}" for a in AREAS_5)
    normalized_by_p1p4_E: dict[str, dict[str, dict[str, Any]]] = {}
    for a in ("FEF", "PFC"):
        base_ps = mean_rates_active_p1p4[a]["per_seed"]
        normalized_by_p1p4_E[a] = {
            "O_temp_vs_fx_norm": _seed_stat([
                o_temp_vs_fx[a]["per_seed"][si] / max(base_ps[si], 1e-6) for si in range(S)
            ]),
            "O_temp_vs_delay_norm": _seed_stat([
                o_temp_vs_delay[a]["per_seed"][si] / max(base_ps[si], 1e-6) for si in range(S)
            ]),
            "O_ident_pooled_norm": _seed_stat([
                o_ident_pooled[a]["per_seed"][si] / max(base_ps[si], 1e-6) for si in range(S)
            ]),
        }

    print(
        f"[{display_arm:28s}] {wall:.1f}s | E(p1-4)={r_str} | p4_PFC={mean_rates_intact_p4['PFC']['E']:.2f} | "
        f"gate(fx/D/O/sel)={fx_g_inf['mean']:.3f}/{fa_g_inf['mean']:.3f}/{om_g_inf['mean']:.3f}/{sel_inf['mean']:+.3f} | "
        f"PFC(O_fx/O_del/O_id)={o_temp_vs_fx['PFC']['mean']:+.2f}/{o_temp_vs_delay['PFC']['mean']:+.2f}/{o_ident_pooled['PFC']['mean']:+.2f} | "
        f"FEF(O_del/O_id)={o_temp_vs_delay['FEF']['mean']:+.2f}/{o_ident_pooled['FEF']['mean']:+.2f} | LO_V1={intact_lo['V1']['mean']:+.2f}",
        flush=True,
    )

    return {
        "arm": display_arm,
        "config": dict(cfg),
        "inh_scales_used": list(inh_scales_tuple),
        "slot_dur_s": float(slot_dur_s),
        "wall_clock_s": wall,
        "mean_rates_active_p1p4_hz": mean_rates_active_p1p4,
        "mean_rates_by_pos_intact_hz": mean_rates_by_pos_intact_hz,
        "mean_rates_intact_p4_hz": mean_rates_intact_p4,
        "normalized_by_p1p4_E": normalized_by_p1p4_E,
        "admissibility": admissibility,
        "PFC_tgt_dP4_intact_hz": tgt_inf,
        "slot_9_diagnostics_intact": {
            "gate_neg": slot_9_gate_neg,
            "err_neg": slot_9_err_neg,
            "pfc_e_hz": slot_9_pfc_e_hz,
            "amp": slot_9_amp,
            "amp_env": slot_9_env,
        },
        "blank_delay_diagnostics": {
            "fx_mean_gate_neg": fx_g_inf,
            "fx_mean_err_neg": _seed_stat(fx_err),
            "delay_mean_gate_neg": fa_g_inf,
            "omit_mean_gate_neg": om_g_inf,
            "gate_selectivity_omit_minus_delay": sel_inf,
            "delay_mean_err_neg": _seed_stat(fa_delay_err),
            "omit_mean_err_neg": _seed_stat(omit_err_all),
        },
        "O_temp_vs_fx_hz": o_temp_vs_fx,
        "O_temp_vs_delay_hz": o_temp_vs_delay,
        "O_ident_pooled_hz": o_ident_pooled,
        "O_temp_by_pos_vs_fx_hz": o_temp_by_pos,
        "O_ident_by_pos_hz": o_ident_by_pos,
        "laminar_XG_minus_M_temp_hz": laminar_xg_minus_m_temp,
        "laminar_XG_minus_M_ident_hz": laminar_xg_minus_m_ident,
        "intact_LO_hz": intact_lo,
    }


def compute_5area_contrasts(arms_out: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pre-registered paired seed-level contrasts across the 4 5-area Stage 0 arms."""
    def _pc(a: str, b: str, getter, label: str) -> dict[str, Any]:
        return paired_contrast(getter(arms_out[a]), getter(arms_out[b]), label=label)

    g_sel = lambda d: d["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["per_seed"]
    g_ot_del_pfc = lambda d: d["O_temp_vs_delay_hz"]["PFC"]["per_seed"]
    g_ot_del_fef = lambda d: d["O_temp_vs_delay_hz"]["FEF"]["per_seed"]
    g_oid_pfc = lambda d: d["O_ident_pooled_hz"]["PFC"]["per_seed"]
    g_oid_fef = lambda d: d["O_ident_pooled_hz"]["FEF"]["per_seed"]

    return {
        "m1_minus_m0_selectivity": _pc("A5_M1_S3C_1p00Hz", "A5_M0_SensoryGated", g_sel, "A5M1_minus_A5M0_selectivity"),
        "m1_minus_m0_O_temp_delay_PFC": _pc("A5_M1_S3C_1p00Hz", "A5_M0_SensoryGated", g_ot_del_pfc, "A5M1_minus_A5M0_O_temp_delay_PFC"),
        "m1_minus_m0_O_temp_delay_FEF": _pc("A5_M1_S3C_1p00Hz", "A5_M0_SensoryGated", g_ot_del_fef, "A5M1_minus_A5M0_O_temp_delay_FEF"),
        "m1_minus_m0_O_ident_pooled_PFC": _pc("A5_M1_S3C_1p00Hz", "A5_M0_SensoryGated", g_oid_pfc, "A5M1_minus_A5M0_O_ident_pooled_PFC"),
        "m1_minus_m0_O_ident_pooled_FEF": _pc("A5_M1_S3C_1p00Hz", "A5_M0_SensoryGated", g_oid_fef, "A5M1_minus_A5M0_O_ident_pooled_FEF"),
        "m1_minus_m2_selectivity": _pc("A5_M1_S3C_1p00Hz", "A5_M2_S3C_Detune_1p25Hz", g_sel, "A5M1_minus_A5M2_selectivity"),
        "m1_minus_m2_O_temp_delay_PFC": _pc("A5_M1_S3C_1p00Hz", "A5_M2_S3C_Detune_1p25Hz", g_ot_del_pfc, "A5M1_minus_A5M2_O_temp_delay_PFC"),
        "m1_minus_m3_selectivity": _pc("A5_M1_S3C_1p00Hz", "A5_M3_S3C_AmpMatched_NoPhase", g_sel, "A5M1_minus_A5M3_selectivity"),
        "m1_minus_m3_O_temp_delay_PFC": _pc("A5_M1_S3C_1p00Hz", "A5_M3_S3C_AmpMatched_NoPhase", g_ot_del_pfc, "A5M1_minus_A5M3_O_temp_delay_PFC"),
        "m1_minus_m3_O_temp_delay_FEF": _pc("A5_M1_S3C_1p00Hz", "A5_M3_S3C_AmpMatched_NoPhase", g_ot_del_fef, "A5M1_minus_A5M3_O_temp_delay_FEF"),
    }
