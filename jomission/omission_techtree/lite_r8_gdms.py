"""Tier 1 Lite Rung 8 — Graded Delayed Match-to-Sample (GDMS) with EGM-GWM.

Extends the qualified Lite R7 v3 (dwell-Schmitt EGM-WM) mechanism from binary cardinal
symbols to continuous unit-energy stimulus mixtures on the 4-channel cortical sheet:
  1. Preserves V1(M) afferent (``tau_r_ctx_s = 0.08 s``, ``r_ctx_base_hz = 8.0 Hz``,
     ``y_norm_hz = 8.0 Hz``, ``bg_margin = 0.20``) and ``TrialState.ACTIVE``-only gating.
  2. Replaces 2nd-max WTA subtraction (which collapses 50/50 and 45-deg blends) with
     3rd-max background subtraction (``third_max = partition(y_abs, -3)[-3]``),
     preserving all 1- and 2-channel mixtures while suppressing common-mode bursts.
  3. Dwell-gated Schmitt trigger on scalar energy ``y_l2 = ||y_vec||_2``
     (``y_hi = 0.40``, ``y_lo = 0.10``, ``dwell_steps = 2``, ``ref_steps = 10``)
     capturing the unit-normalized dwell-averaged direction vector ``v_evt``.
  4. Pre-write antisymmetric cosine/sine match-nonmatch comparator:
       cos_sim    = clip(dot(m_hat, y_hat), 0, 1)
       sin_sim    = sqrt(max(0, 1 - cos_sim^2))
       a_pair     = min(1, ||m_wm||_2) * min(1, ||y_vec||_2)
       d_match    = clip(a_pair * cos_sim, 0, 1)
       d_nonmatch = clip(a_pair * sin_sim, 0, 1)
  5. Equal-energy L2-normalized graded stimulus vectors (``||w||_2 = 1.0``).

Does NOT modify ``adexeph_tfne.py`` or ``lite_r1..r7*``.
Forbids omissions (``g_om_pA = 0.0``, ``'X'``/``'_'`` raise ``RuntimeError``) and
protects reserved R8 qualification seeds ``[14521..14540]`` in dev helpers.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    _start_pos_from_seed,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r6_fourglo import (
    LiteR6Params,
    TOK_IDX,
    _pair_contrast,
    _plot_v0_schematic,
    _plot_v1_spont,
)

GDMS_DEV_SEEDS_8: list[int] = list(range(14501, 14509))
GDMS_PILOT_SEEDS_4: list[int] = [14135, 14136, 14137, 14138]
RESERVED_R8_QUAL_RANGE: tuple[int, int] = (14521, 14540)
LITE_R8_QUAL_SEEDS_20: list[int] = list(range(14521, 14541))
LITE_R8_DT005_SEEDS_6: list[int] = list(range(14521, 14527))


def validate_r8_dev_seeds(seeds: list[int]) -> list[int]:
    """Fail-closed seed guard protecting locked confirmatory and reserved R8 qualification seeds."""
    checked = validate_techtree_seeds(seeds, "lite")
    rlo, rhi = RESERVED_R8_QUAL_RANGE
    for sv in checked:
        if rlo <= sv <= rhi:
            raise RuntimeError(f"Seed {sv} overlaps reserved R8 qualification range [{rlo}..{rhi}]")
    return checked


@dataclass(frozen=True)
class GDMSParams:
    # Frozen V1(M) + dwell-gated Schmitt trigger parameters (from Lite R7 v3)
    tau_r_ctx_s: float = 0.08
    r_ctx_base_hz: float = 8.0
    y_norm_hz: float = 8.0
    bg_margin: float = 0.20
    y_hi: float = 0.40
    y_lo: float = 0.10
    dwell_steps: int = 2
    ref_steps: int = 10
    onset_lag_steps: int = 12
    # Vector working-memory parameters
    tau_wm_s: float = 6.0
    m_lock: float = 0.70
    # Spiking & closed-loop coupling (unchanged from R7)
    g_wm_pA: float = 45.0
    g_choice_pA: float = 160.0
    u_dep: float = 1.20
    stim_pA: float = 220.0
    stim_dur_steps: int = 5
    sample_start_step: int = 150
    tail_steps: int = 35
    choice_window_steps: int = 20
    evoked_window_steps: int = 8
    g_om_pA: float = 0.0


@dataclass
class GDMSState:
    r_ctx_f: np.ndarray
    ref_ctr: int
    armed: bool
    dwell_ctr: int
    dwell_vec_sum: np.ndarray
    onset_buf: list[np.ndarray]
    m_wm: np.ndarray
    d_match: float
    d_nonmatch: float

    @classmethod
    def zeros(cls, params: GDMSParams = GDMSParams()) -> "GDMSState":
        return cls(
            r_ctx_f=np.zeros(4, dtype=np.float64),
            ref_ctr=0,
            armed=True,
            dwell_ctr=0,
            dwell_vec_sum=np.zeros(4, dtype=np.float64),
            onset_buf=[np.zeros(4, dtype=np.float64) for _ in range(params.onset_lag_steps)],
            m_wm=np.zeros(4, dtype=np.float64),
            d_match=0.0,
            d_nonmatch=0.0,
        )


def _normalize_mix(mix: dict[str, float]) -> dict[str, float]:
    """Validate token keys (forbidding omissions) and return L2-normalized unit-energy weights."""
    if not mix:
        raise ValueError("Stimulus mixture must be non-empty")
    vec = np.zeros(4, dtype=np.float64)
    for tok, w in mix.items():
        if tok not in TOK_IDX:
            raise RuntimeError(f"Omission/invalid token forbidden in Lite R8 GDMS: {tok!r}")
        if float(w) < 0.0:
            raise ValueError(f"Negative mixture weight forbidden: {tok}={w}")
        vec[TOK_IDX[tok]] += float(w)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError("Stimulus mixture norm must be positive")
    out: dict[str, float] = {}
    for tok, idx in TOK_IDX.items():
        if vec[idx] > 0.0:
            out[tok] = float(vec[idx] / norm)
    return out


def mix_to_vec(mix: dict[str, float]) -> np.ndarray:
    normed = _normalize_mix(mix)
    vec = np.zeros(4, dtype=np.float64)
    for tok, w in normed.items():
        vec[TOK_IDX[tok]] = w
    return vec


def cosine_retention(m_vec: np.ndarray, ref_mix: dict[str, float]) -> float:
    ref = mix_to_vec(ref_mix)
    nm = float(np.linalg.norm(m_vec))
    if nm < 1e-6:
        return 0.0
    return float(np.clip(np.dot(m_vec, ref) / nm, -1.0, 1.0))


def gdms_step(
    state: GDMSState,
    r_inst: np.ndarray,
    *,
    dt_ctrl_s: float = 0.02,
    params: GDMSParams = GDMSParams(),
    wm_enabled: bool = True,
    comp_enabled: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """Advance EGM-GWM strictly causally by one ``dt_ctrl_s`` chunk (zero oracle).

    Returns ``(m_wm, d_match, d_nonmatch, evt_fired)`` and mutates ``state`` in place.
    """
    eps = 1e-6
    a_r = math.exp(-dt_ctrl_s / params.tau_r_ctx_s)
    a_wm = math.exp(-dt_ctrl_s / params.tau_wm_s)

    state.r_ctx_f = a_r * state.r_ctx_f + (1.0 - a_r) * np.asarray(r_inst, dtype=np.float64)
    y_abs = np.clip(np.maximum(0.0, state.r_ctx_f - params.r_ctx_base_hz) / params.y_norm_hz, 0.0, 1.0)
    # 3rd-max subtraction preserves all 1- and 2-channel mixtures while killing common-mode bursts
    third_max = float(np.partition(y_abs, -3)[-3])
    y_vec = np.clip(np.maximum(0.0, y_abs - third_max - params.bg_margin), 0.0, 1.0)
    y_l2 = float(np.linalg.norm(y_vec))
    m_l2 = float(np.linalg.norm(state.m_wm))

    if comp_enabled and m_l2 > eps and y_l2 > eps:
        m_hat = state.m_wm / m_l2
        y_hat = y_vec / y_l2
        cos_sim = float(np.clip(np.dot(m_hat, y_hat), 0.0, 1.0))
        sin_sim = math.sqrt(max(0.0, 1.0 - cos_sim * cos_sim))
        a_pair = min(1.0, m_l2) * min(1.0, y_l2)
        d_match = float(np.clip(a_pair * cos_sim, 0.0, 1.0))
        d_nonmatch = float(np.clip(a_pair * sin_sim, 0.0, 1.0))
    else:
        d_match = 0.0
        d_nonmatch = 0.0
    state.d_match = d_match
    state.d_nonmatch = d_nonmatch

    # Dwell-gated Schmitt trigger on scalar energy y_l2, snapshotting dwell-averaged unit vector
    v_evt = np.zeros(4, dtype=np.float64)
    evt_fired = 0.0
    req_dwell = max(1, int(params.dwell_steps))
    if state.ref_ctr > 0:
        state.ref_ctr -= 1
        state.dwell_ctr = 0
        state.dwell_vec_sum[:] = 0.0
    elif state.armed:
        if y_l2 >= params.y_hi:
            state.dwell_ctr += 1
            state.dwell_vec_sum += y_vec
            if state.dwell_ctr >= req_dwell:
                sn = float(np.linalg.norm(state.dwell_vec_sum))
                if sn > eps:
                    v_evt = state.dwell_vec_sum / sn
                    state.armed = False
                    state.ref_ctr = int(params.ref_steps)
                    evt_fired = 1.0
                state.dwell_ctr = 0
                state.dwell_vec_sum[:] = 0.0
        else:
            state.dwell_ctr = 0
            state.dwell_vec_sum[:] = 0.0
    elif y_l2 <= params.y_lo:
        state.armed = True

    v_del = state.onset_buf.pop(0)
    state.onset_buf.append(v_evt)

    if wm_enabled:
        g_gate = float(np.clip(1.0 - m_l2 / params.m_lock, 0.0, 1.0))
        state.m_wm = np.clip(a_wm * state.m_wm + g_gate * v_del, 0.0, 1.0)
    else:
        state.m_wm[:] = 0.0

    return state.m_wm.copy(), d_match, d_nonmatch, evt_fired


def build_gdms_schedule(
    sample_mix: dict[str, float],
    test_mix: dict[str, float],
    *,
    delay_steps: int = 50,
    distractor_mix: dict[str, float] | None = None,
    distractor_offset_steps: int = 30,
    params: GDMSParams = GDMSParams(),
) -> tuple[dict[int, dict[str, float]], dict[str, int]]:
    """Build omission-free L2-normalized graded stimulus schedule."""
    s_norm = _normalize_mix(sample_mix)
    t_norm = _normalize_mix(test_mix)
    d_norm = _normalize_mix(distractor_mix) if distractor_mix is not None else None

    dur = int(params.stim_dur_steps)
    s_on = int(params.sample_start_step)
    s_off = s_on + dur
    t_on = s_off + int(delay_steps)
    t_off = t_on + dur
    n_active = t_off + int(params.tail_steps)

    sched: dict[int, dict[str, float]] = {}
    for k in range(dur):
        sched[s_on + k] = s_norm
        sched[t_on + k] = t_norm

    d_on = -1
    if d_norm is not None:
        d_on = s_off + int(distractor_offset_steps)
        if d_on + dur >= t_on:
            raise ValueError(f"Distractor overlaps test stimulus: d_off={d_on + dur} >= t_on={t_on}")
        for k in range(dur):
            sched[d_on + k] = d_norm

    return sched, {
        "sample_on": s_on,
        "sample_off": s_off,
        "distractor_on": d_on,
        "test_on": t_on,
        "test_off": t_off,
        "n_active": n_active,
    }


def _mix_cd(lam: float) -> dict[str, float]:
    out: dict[str, float] = {}
    if 1.0 - lam > 0.0:
        out["C"] = 1.0 - lam
    if lam > 0.0:
        out["D"] = lam
    return out


def _mix_dc(lam: float) -> dict[str, float]:
    out: dict[str, float] = {}
    if 1.0 - lam > 0.0:
        out["D"] = 1.0 - lam
    if lam > 0.0:
        out["C"] = lam
    return out


# (name, sample_mix, test_mix, delay_steps, distractor_mix, distractor_offset_steps, alpha, stim_on, wm_on, comp_on)
GDMS_QUAL_CONDITIONS: list[tuple[str, dict[str, float], dict[str, float], int, dict[str, float] | None, int, float, bool, bool, bool]] = [
    ("NoStim", {"C": 1.0}, {"C": 1.0}, 50, None, 30, 0.02, False, True, True),
    # Orthogonal y-axis graded psychometric curve (D = 1.00 s, lam in {0.00, 0.25, 0.50, 0.75, 1.00})
    ("C_CD000", {"C": 1.0}, _mix_cd(0.00), 50, None, 30, 0.02, True, True, True),
    ("C_CD025", {"C": 1.0}, _mix_cd(0.25), 50, None, 30, 0.02, True, True, True),
    ("C_CD050", {"C": 1.0}, _mix_cd(0.50), 50, None, 30, 0.02, True, True, True),
    ("C_CD075", {"C": 1.0}, _mix_cd(0.75), 50, None, 30, 0.02, True, True, True),
    ("C_CD100", {"C": 1.0}, _mix_cd(1.00), 50, None, 30, 0.02, True, True, True),
    ("D_DC000", {"D": 1.0}, _mix_dc(0.00), 50, None, 30, 0.02, True, True, True),
    ("D_DC025", {"D": 1.0}, _mix_dc(0.25), 50, None, 30, 0.02, True, True, True),
    ("D_DC050", {"D": 1.0}, _mix_dc(0.50), 50, None, 30, 0.02, True, True, True),
    ("D_DC075", {"D": 1.0}, _mix_dc(0.75), 50, None, 30, 0.02, True, True, True),
    ("D_DC100", {"D": 1.0}, _mix_dc(1.00), 50, None, 30, 0.02, True, True, True),
    # Diagonal 45-degree blends
    ("AC_AC", {"A": 0.5, "C": 0.5}, {"A": 0.5, "C": 0.5}, 50, None, 30, 0.02, True, True, True),
    ("AC_BD", {"A": 0.5, "C": 0.5}, {"B": 0.5, "D": 0.5}, 50, None, 30, 0.02, True, True, True),
    ("AC_C", {"A": 0.5, "C": 0.5}, {"C": 1.0}, 50, None, 30, 0.02, True, True, True),
    # Variable delays (orthogonal y-axis)
    ("CC_D060", {"C": 1.0}, {"C": 1.0}, 30, None, 30, 0.02, True, True, True),
    ("CD_D060", {"C": 1.0}, {"D": 1.0}, 30, None, 30, 0.02, True, True, True),
    ("CC_D180", {"C": 1.0}, {"C": 1.0}, 90, None, 30, 0.02, True, True, True),
    ("CD_D180", {"C": 1.0}, {"D": 1.0}, 90, None, 30, 0.02, True, True, True),
    # Mid-delay distractor immunity (D = 1.40 s, distractor A at +0.60 s)
    ("CAC_dist", {"C": 1.0}, {"C": 1.0}, 70, {"A": 1.0}, 30, 0.02, True, True, True),
    ("CAD_dist", {"C": 1.0}, {"D": 1.0}, 70, {"A": 1.0}, 30, 0.02, True, True, True),
    # Orthogonal y-axis ablations & ephaptic check
    ("NoWM_CC", {"C": 1.0}, {"C": 1.0}, 50, None, 30, 0.02, True, False, True),
    ("NoWM_DD", {"D": 1.0}, {"D": 1.0}, 50, None, 30, 0.02, True, False, True),
    ("NoWM_CD", {"C": 1.0}, {"D": 1.0}, 50, None, 30, 0.02, True, False, True),
    ("NoWM_DC", {"D": 1.0}, {"C": 1.0}, 50, None, 30, 0.02, True, False, True),
    ("NoComp_CC", {"C": 1.0}, {"C": 1.0}, 50, None, 30, 0.02, True, True, False),
    ("NoComp_DD", {"D": 1.0}, {"D": 1.0}, 50, None, 30, 0.02, True, True, False),
    ("NoComp_CD", {"C": 1.0}, {"D": 1.0}, 50, None, 30, 0.02, True, True, False),
    ("NoComp_DC", {"D": 1.0}, {"C": 1.0}, 50, None, 30, 0.02, True, True, False),
    ("Alpha0_CC", {"C": 1.0}, {"C": 1.0}, 50, None, 30, 0.0, True, True, True),
    ("Alpha0_CD", {"C": 1.0}, {"D": 1.0}, 50, None, 30, 0.0, True, True, True),
]
GDMS_QUAL_COND_NAMES: list[str] = [c[0] for c in GDMS_QUAL_CONDITIONS]
GDMS_QUAL_DT005_COND_NAMES: tuple[str, ...] = ("NoStim", "C_CD000", "C_CD050", "C_CD100", "CAC_dist", "CAD_dist")


def run_adexeph_gdms_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    sample_mix: dict[str, float] | None = None,
    test_mix: dict[str, float] | None = None,
    delay_steps: int = 50,
    distractor_mix: dict[str, float] | None = None,
    distractor_offset_steps: int = 30,
    alpha: float = 0.02,
    stim_on: bool = True,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    gdms_params: GDMSParams = GDMSParams(),
    base_params: LiteR6Params = LiteR6Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset closed-loop AdexEph GDMS trial using EGM-GWM."""
    import jax.numpy as jnp

    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Lite R8 GDMS forbids omission current (g_om_pA={gdms_params.g_om_pA})")

    s_mix = {"C": 1.0} if sample_mix is None else sample_mix
    t_mix = {"C": 1.0} if test_mix is None else test_mix
    sched, meta = build_gdms_schedule(
        s_mix,
        t_mix,
        delay_steps=delay_steps,
        distractor_mix=distractor_mix,
        distractor_offset_steps=distractor_offset_steps,
        params=gdms_params,
    )
    if not stim_on:
        sched = {}

    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    n_active = meta["n_active"]
    active_dur_s = float(n_active) * dt_ctrl
    max_ctrl_steps = int(round((active_dur_s + 7.0) / dt_ctrl))

    cfg = FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
    )
    env = FixationBoatEnv(cfg)
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
    )
    state = init_fn(int(seed))

    v1_m_masks = [net.pool_mask("V1", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_m_masks = [net.pool_mask("PFC", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_s_masks = [net.pool_mask("PFC", "S", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    exc_mask = net.is_exc
    ee_edge_mask = exc_mask[net.edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    gdms = GDMSState.zeros(gdms_params)

    m_wm_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_trace = np.full(n_active, np.nan, dtype=np.float64)
    dn_trace = np.full(n_active, np.nan, dtype=np.float64)
    pfc_s_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    pos_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    spike_chunks_20ms: list[np.ndarray] = []
    active_r: list[float] = []
    completed = False
    all_finite = True

    for _ in range(max_ctrl_steps):
        cur_state = env.state
        cur_active = int(env.active_counter) if cur_state == TrialState.ACTIVE else -1
        obs_ch = np.array([obs[0], obs[2], obs[1], obs[3]], dtype=np.float64)
        ex = float(obs_ch[0] - obs_ch[1])
        ey = float(obs_ch[2] - obs_ch[3])
        prev_ex = float(prev_obs[0] - prev_obs[1])
        prev_ey = float(prev_obs[2] - prev_obs[3])
        if cur_state == TrialState.ITI or prev_state == TrialState.ITI:
            dex = dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
        prev_obs = obs_ch.copy()
        prev_state = cur_state

        if cur_state == TrialState.ITI:
            gdms = GDMSState.zeros(gdms_params)

        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            drives = (
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )
            for ch in range(N_CHANNELS):
                i_ext[v1_m_masks[ch]] += drives[ch]

        if cur_state == TrialState.ACTIVE and cur_active in sched and gdms_params.stim_pA != 0.0:
            for tok, w in sched[cur_active].items():
                mask = v1_m_masks[TOK_IDX[tok]]
                i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(gdms_params.stim_pA * w)

        if wm_enabled and gdms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if gdms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(gdms_params.g_wm_pA * gdms.m_wm[ch])
        if comp_enabled and gdms_params.g_choice_pA != 0.0:
            if gdms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(gdms_params.g_choice_pA * gdms.d_match)
            if gdms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(gdms_params.g_choice_pA * gdms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[net.edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(gdms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min,
            1.0,
        )

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_wm_now, dm_now, dn_now, _ = gdms_step(
                gdms, r_v1m, dt_ctrl_s=dt_ctrl, params=gdms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if not (np.all(np.isfinite(gdms.m_wm)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_wm_trace[cur_active] = m_wm_now
            dm_trace[cur_active] = dm_now
            dn_trace[cur_active] = dn_now
            pfc_s_trace[cur_active, 0] = float(np.sum(sp_counts[pfc_s_masks[0]])) / (3.0 * dt_ctrl)
            pfc_s_trace[cur_active, 1] = float(np.sum(sp_counts[pfc_s_masks[1]])) / (3.0 * dt_ctrl)
            pos_trace[cur_active, 0] = ex
            pos_trace[cur_active, 1] = ey
            if record_trace:
                spike_chunks_20ms.append(sp_counts.astype(np.float32))

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = (
            np.zeros(2, dtype=np.float64)
            if cur_state == TrialState.ITI
            else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        )
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    s_on = meta["sample_on"]
    t_on = meta["test_on"]
    ev_len = gdms_params.evoked_window_steps
    ch_len = gdms_params.choice_window_steps
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)
    s_vec = mix_to_vec(s_mix)
    other_idx = [i for i in range(4) if s_vec[i] == 0.0]

    if completed:
        m_pre = m_wm_trace[t_on - 1]
        delay_m_l2 = float(np.linalg.norm(m_pre))
        delay_cos_ret = cosine_retention(m_pre, s_mix)
        delay_m_other_max = float(np.max(m_pre[other_idx])) if other_idx else 0.0
        sample_d_max = float(max(
            np.nanmax(dm_trace[s_on : s_on + ev_len]),
            np.nanmax(dn_trace[s_on : s_on + ev_len]),
        ))
        test_d_match = float(np.nanmax(dm_trace[t_on : t_on + ev_len]))
        test_d_nonmatch = float(np.nanmax(dn_trace[t_on : t_on + ev_len]))
        test_pfc_s_choice = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 1]) - np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 0]))
        delta_px = float(np.nanmean(pos_trace[t_on + 2 : t_on + ch_len, 0]) - pos_trace[t_on - 1, 0])
        max_m_l2_all = float(np.nanmax(np.linalg.norm(m_wm_trace, axis=1)))
        max_d_all = float(max(np.nanmax(dm_trace), np.nanmax(dn_trace)))
    else:
        delay_m_l2 = delay_cos_ret = delay_m_other_max = float("nan")
        sample_d_max = test_d_match = test_d_nonmatch = float("nan")
        test_pfc_s_choice = delta_px = max_m_l2_all = max_d_all = float("nan")

    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "delay_m_l2": delay_m_l2,
        "delay_cos_ret": delay_cos_ret,
        "delay_m_other_max": delay_m_other_max,
        "sample_d_max": sample_d_max,
        "test_d_match": test_d_match,
        "test_d_nonmatch": test_d_nonmatch,
        "test_d_diff": test_d_nonmatch - test_d_match,
        "test_pfc_s_choice": test_pfc_s_choice,
        "delta_px": delta_px,
        "max_m_l2_all": max_m_l2_all,
        "max_d_all": max_d_all,
    }
    if record_trace:
        res["trace"] = {
            "spike_chunks_20ms": np.asarray(spike_chunks_20ms, dtype=np.float32),
            "m_wm_trace": m_wm_trace,
            "dm_trace": dm_trace,
            "dn_trace": dn_trace,
            "pos_trace": pos_trace,
            "meta": meta,
        }
    return res


def _spearman_rank(x: list[float], y: list[float]) -> float:
    xr = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    yr = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    xr -= np.mean(xr)
    yr -= np.mean(yr)
    den = float(np.linalg.norm(xr) * np.linalg.norm(yr))
    return float(np.dot(xr, yr) / den) if den > 1e-12 else 0.0


def _r8_qual_worker(
    args: tuple[int, dict[str, Any], bool],
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    seed, p_dict, run_dt005 = args
    net = build_adexeph_network("lite")
    p = GDMSParams(**p_dict)
    base_p = LiteR6Params()
    r01: dict[str, dict[str, Any]] = {}
    r005: dict[str, dict[str, Any]] = {}
    for cname, s_mix, t_mix, d_steps, dist_mix, dist_off, alpha, stim_on, wm_on, comp_on in GDMS_QUAL_CONDITIONS:
        r01[cname] = run_adexeph_gdms_trial(
            net,
            seed=seed,
            sample_mix=s_mix,
            test_mix=t_mix,
            delay_steps=d_steps,
            distractor_mix=dist_mix,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            gdms_params=p,
            base_params=base_p,
        )
        if run_dt005 and cname in GDMS_QUAL_DT005_COND_NAMES:
            r005[cname] = run_adexeph_gdms_trial(
                net,
                seed=seed,
                sample_mix=s_mix,
                test_mix=t_mix,
                delay_steps=d_steps,
                distractor_mix=dist_mix,
                distractor_offset_steps=dist_off,
                alpha=alpha,
                stim_on=stim_on,
                wm_enabled=wm_on,
                comp_enabled=comp_on,
                gdms_params=p,
                base_params=base_p,
                dt_ms_override=0.05,
            )
    return seed, r01, r005


def _plot_v2_closed_loop_r8(
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    out_path: Path,
    seed: int,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr1 = demo_100["trace"]
    sp = tr1["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr1["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.8), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.9, c=OI_BLUE, alpha=0.6)
    axes[0].axhline(45, color="0.5", ls="--", lw=0.7)
    axes[0].axhline(90, color="0.5", ls="--", lw=0.7)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (mix)")
    axes[0].set_ylabel("Neuron (0-134)")
    axes[0].set_title(f"Lite R8 (EGM-GWM) V2: Graded C vs (1-lam)C+lamD (seed {int(seed)})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_s, tr1["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C]")
    axes[1].plot(t_s, demo_000["trace"]["dm_trace"] - demo_000["trace"]["dn_trace"], color=OI_GREEN, lw=0.9, label="d_M-d_NM (lam=0)")
    axes[1].plot(t_s, tr1["dn_trace"] - tr1["dm_trace"], color=OI_VERMILION, lw=0.9, label="d_NM-d_M (lam=1)")
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="upper left", fontsize=8)

    axes[2].plot(t_s, demo_000["trace"]["pos_trace"][:, 0], color=OI_GREEN, lw=1.1, label="p_x (lam=0.00 Match)")
    axes[2].plot(t_s, demo_050["trace"]["pos_trace"][:, 0], color=OI_SKY, lw=1.1, label="p_x (lam=0.50 Blend)")
    axes[2].plot(t_s, tr1["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (lam=1.00 Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_v3_atlas_r8(receipt: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lams = receipt["psychometric_lams"]
    d_diff = receipt["psychometric_d_diff"]
    dpx = receipt["psychometric_dpx"]
    s = receipt["summaries"]
    c = receipt["contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))

    ax0 = axes[0]
    ax0.plot(lams, d_diff, marker="o", color=OI_BLUE, lw=1.5, label=f"d_NM-d_M (rho={receipt['spearman_d_diff']:.2f})")
    ax0.axhline(0.0, color="0.5", ls="--", lw=0.7)
    ax0.set_xlabel("Mixture weight lam")
    ax0.set_ylabel("d_NM - d_M", color=OI_BLUE)
    ax0.set_title("Graded Psychometric Curve")
    ax0_r = ax0.twinx()
    ax0_r.plot(lams, dpx, marker="s", color=OI_ORANGE, lw=1.4, ls="--", label=f"delta_px (rho={receipt['spearman_dpx']:.2f})")
    ax0_r.set_ylabel("delta_px", color=OI_ORANGE)
    ax0.legend(loc="upper left", fontsize=7.5)
    ax0_r.legend(loc="lower right", fontsize=7.5)

    lbl2 = ["AC_AC", "AC_C", "AC_BD"]
    vals2 = [s[k]["test_d_diff_mean"] for k in lbl2]
    axes[1].bar(lbl2, vals2, color=[OI_GREEN, OI_SKY, OI_VERMILION])
    axes[1].axhline(0.0, color="0.3", lw=0.8)
    axes[1].set_ylabel("d_NM - d_M")
    axes[1].set_title(f"45-deg Blends (cos={s['AC_AC']['delay_cos_ret_mean']:.2f})")

    lbl3 = ["Full", "NoWM", "NoComp", "Alpha0"]
    vals3 = [
        c["delta_px_nm_minus_m_y_d100"]["mean"],
        c["delta_px_nm_minus_m_y_nowm"]["mean"],
        c["delta_px_nm_minus_m_y_nocomp"]["mean"],
        c["delta_px_nm_minus_m_y_alpha0"]["mean"],
    ]
    axes[2].bar(lbl3, vals3, color=[OI_BLUE, "0.65", "0.65", OI_SKY])
    axes[2].axhline(0.0, color="0.3", lw=0.8)
    axes[2].set_ylabel("delta_px (NM - M)")
    axes[2].set_title("Orthogonal y-Axis Choice")

    fig.suptitle(f"Lite R8 (EGM-GWM) GDMS Qualification Atlas (passed={receipt['passed']})", fontsize=10.5, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_lite_r8_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    receipt_path: Path | None = None,
    gdms_params: GDMSParams = GDMSParams(),
    base_params: LiteR6Params = LiteR6Params(),
    max_workers: int = 4,
    owner_authorized_r8: bool = False,
) -> dict[str, Any]:
    """Single-shot frozen Lite R8 GDMS qualification on [14521..14540] against SPEC_LITE_R8_GDMS.md."""
    if not owner_authorized_r8:
        raise RuntimeError("Lite R8 qualification requires explicit owner_authorized_r8=True")
    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Lite R8 forbids omission current (g_om_pA={gdms_params.g_om_pA})")

    t0 = time.perf_counter()
    use_seeds = list(LITE_R8_QUAL_SEEDS_20 if seeds is None else seeds)
    validate_techtree_seeds(use_seeds, "lite")

    net = build_adexeph_network("lite")
    p_dict = asdict(gdms_params)

    ra = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=gdms_params, base_params=base_params)
    rb = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=gdms_params, base_params=base_params)
    repeat_diff = max(
        abs(ra["delay_cos_ret"] - rb["delay_cos_ret"]),
        abs(ra["test_d_diff"] - rb["test_d_diff"]),
        abs(ra["delta_px"] - rb["delta_px"]),
    )

    dt005_seeds = set(use_seeds[:6])
    tasks = [(s, p_dict, s in dt005_seeds) for s in use_seeds]
    ctx = multiprocessing.get_context("spawn")
    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        for s, r01, r005 in ex.map(_r8_qual_worker, tasks):
            by_seed_01[s] = r01
            if r005:
                by_seed_005[s] = r005

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cond][key]) for s in use_seeds]

    def mcol(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in conds])) for s in use_seeds]

    lams = [0.00, 0.25, 0.50, 0.75, 1.00]
    tags = ["000", "025", "050", "075", "100"]
    psych_d_diff = [float(np.mean(mcol([f"C_CD{t}", f"D_DC{t}"], "test_d_diff"))) for t in tags]
    psych_dpx = [float(np.mean(mcol([f"C_CD{t}", f"D_DC{t}"], "delta_px"))) for t in tags]
    rho_d_diff = _spearman_rank(lams, psych_d_diff)
    rho_dpx = _spearman_rank(lams, psych_dpx)

    match_y = ["C_CD000", "D_DC000"]
    nm_y = ["C_CD100", "D_DC100"]
    nowm_m = ["NoWM_CC", "NoWM_DD"]
    nowm_n = ["NoWM_CD", "NoWM_DC"]
    nocomp_m = ["NoComp_CC", "NoComp_DD"]
    nocomp_n = ["NoComp_CD", "NoComp_DC"]
    all_dist = ["CAC_dist", "CAD_dist"]

    dpx_y_full = [a - b for a, b in zip(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px"))]

    contrasts = {
        "cos_ret_y_d100": _pair_contrast(mcol(match_y + nm_y, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_dist": _pair_contrast(mcol(all_dist, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_y_nocomp": _pair_contrast(mcol(nocomp_m + nocomp_n, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "comp_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_d_diff"), mcol(match_y, "test_d_diff")),
        "comp_ac_bd_minus_ac_ac": _pair_contrast(col("AC_BD", "test_d_diff"), col("AC_AC", "test_d_diff")),
        "pfc_s_choice_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_pfc_s_choice"), mcol(match_y, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(col("Alpha0_CD", "delta_px"), col("Alpha0_CC", "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(1 for s in use_seeds for cm, cn in zip(m_list, n_list) if by_seed_01[s][cn]["delta_px"] > by_seed_01[s][cm]["delta_px"])
        return float(hits) / max(1, len(use_seeds) * len(m_list))

    accuracy = {
        "y_ortho_acc": pair_acc(match_y, nm_y),
        "y_d060_acc": pair_acc(["CC_D060"], ["CD_D060"]),
        "y_d180_acc": pair_acc(["CC_D180"], ["CD_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(nowm_m, nowm_n),
        "y_nocomp_acc": pair_acc(nocomp_m, nocomp_n),
        "y_alpha0_acc": pair_acc(["Alpha0_CC"], ["Alpha0_CD"]),
    }

    n_01_total = len(use_seeds) * len(GDMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in GDMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)

    nostim_max_m_l2 = float(max(col("NoStim", "max_m_l2_all")))
    nostim_max_d = float(max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(max(max(col(c, "sample_d_max")) for c in match_y + nm_y))
    dist_max_m_other = float(max(max(col(c, "delay_m_other_max")) for c in all_dist))
    nowm_max_d = float(max(max(col(c, "max_d_all")) for c in nowm_m + nowm_n))
    nocomp_max_d = float(max(max(col(c, "max_d_all")) for c in nocomp_m + nocomp_n))

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(GDMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    dt005_nostim_m = float(max(by_seed_005[s]["NoStim"]["max_m_l2_all"] for s in s005_list))
    dt005_cos_d100 = float(np.mean([
        float(np.mean([by_seed_005[s][c]["delay_cos_ret"] for c in ("C_CD000", "C_CD050", "C_CD100")]))
        for s in s005_list
    ]))

    summaries = {
        c: {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": float(max(by_seed_01[s][c]["max_r_50"] for s in use_seeds)),
            "max_cell_rate_hz": float(max(by_seed_01[s][c]["max_cell_rate_hz"] for s in use_seeds)),
            "delay_m_l2_mean": float(np.mean(col(c, "delay_m_l2"))),
            "delay_cos_ret_mean": float(np.mean(col(c, "delay_cos_ret"))),
            "delay_m_other_max": float(max(col(c, "delay_m_other_max"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_d_diff_mean": float(np.mean(col(c, "test_d_diff"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }
        for c in GDMS_QUAL_COND_NAMES
    }

    gates = {
        "R8-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and gdms_params.g_om_pA == 0.0
        ),
        "R8-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_l2 < 0.05
            and nostim_max_d < 0.05
            and d100_max_sample_d < 0.05
        ),
        "R8-G3_vector_retention_distractor_immunity": bool(
            contrasts["cos_ret_y_d100"]["mean"] >= 0.90
            and contrasts["cos_ret_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["cos_ret_dist"]["mean"] >= 0.90
            and contrasts["cos_ret_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_other < 0.05
            and summaries["AC_AC"]["delay_cos_ret_mean"] >= 0.90
        ),
        "R8-G4_graded_psychometric_and_diagonal": bool(
            rho_d_diff >= 0.90
            and contrasts["comp_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["comp_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_ac_bd_minus_ac_ac"]["mean"] > 0.0
            and contrasts["comp_ac_bd_minus_ac_ac"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
        ),
        "R8-G5_unconfounded_behavior_and_ablations": bool(
            rho_dpx >= 0.80
            and contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["cos_ret_y_nocomp"]["mean"] >= 0.90
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "R8-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_cos_d100 >= 0.90
        ),
    }

    vis_paths: dict[str, str] = {}
    receipt: dict[str, Any] = {
        "tag": "QUAL_LITE_R8_GDMS",
        "author": "HN",
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(gdms_params.g_om_pA),
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "params": p_dict,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_done": n_01_done,
        "n_total": n_01_total,
        "total_aborts": total_aborts_01,
        "all_finite": all_finite_01,
        "max_r_50": max_r50_01,
        "max_cell_rate_hz": max_rate_01,
        "repeat_diff": repeat_diff,
        "nostim_max_m_l2": nostim_max_m_l2,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_other": dist_max_m_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "psychometric_lams": lams,
        "psychometric_d_diff": psych_d_diff,
        "psychometric_dpx": psych_dpx,
        "spearman_d_diff": rho_d_diff,
        "spearman_dpx": rho_dpx,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_l2": dt005_nostim_m,
            "d100_cos_ret": dt005_cos_d100,
        },
        "accuracy": accuracy,
        "contrasts": contrasts,
        "summaries": summaries,
        "gates": gates,
        "passed": bool(all(gates.values())),
        "visualization": vis_paths,
    }

    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        v0 = fig_dir / "lite_r8_v0_schematic.png"
        v1 = fig_dir / "lite_r8_v1_spont_raster.png"
        v2 = fig_dir / "lite_r8_v2_closed_loop.png"
        v3 = fig_dir / "lite_r8_v3_atlas.png"
        _plot_v0_schematic(net, v0)
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        _plot_v1_spont(spont, v1)
        d000 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.00), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        d050 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.50), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        d100 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(1.00), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        _plot_v2_closed_loop_r8(d000, d050, d100, v2, use_seeds[0])
        _plot_v3_atlas_r8(receipt, v3)
        vis_paths["v0_schematic"] = _rel_fig_path(v0)
        vis_paths["v1_spont_raster"] = _rel_fig_path(v1)
        vis_paths["v2_closed_loop"] = _rel_fig_path(v2)
        vis_paths["v3_atlas"] = _rel_fig_path(v3)
        receipt["visualization"] = vis_paths

    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
