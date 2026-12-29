"""Tier 1 Lite Rung 7 — Delayed Match-to-Sample (DMS) with EGM-WM.

Extends the qualified Lite R6 v4 (EGM) substrate with the smallest strictly causal,
zero-oracle working-memory and comparator mechanism:
  1. Reuses V1(M) afferent + unitary refractory onset detector (``evt_thr = 0.32``,
     ``ref_steps = 10``, ``onset_lag_steps = 12`` = 240 ms) from ``lite_r6_egm.py``.
  2. Self-gating working-memory buffer (``m_wm in [0, 1]^4``):
       m_norm = sum(m_wm)
       g_gate = clip(1.0 - m_norm / m_lock, 0.0, 1.0)
       m_wm   = clip(exp(-dt/tau_wm_s) * m_wm + g_gate * u_del, 0.0, 1.0)
     With ``tau_wm_s = 6.0 s`` and ``m_lock = 0.70``, a latched sample blocks mid-delay
     distractors across ``D in [0.60, 1.80] s`` without any schedule/slot/identity oracle.
  3. Multiplicative match/nonmatch comparator:
       d_match    = clip(dot(m_wm, y_tgt), 0.0, 1.0)
       d_nonmatch = clip(dot(max(0.0, m_norm - m_wm), y_tgt), 0.0, 1.0)
  4. Spiking & closed-loop behavioral coupling:
       i_ext[PFC(M)[ch]] += g_wm_pA * m_wm[ch]          (delay maintenance)
       i_ext[PFC(S)[0]]  += g_choice_pA * d_match       (+x -> delta_px < 0 Match)
       i_ext[PFC(S)[1]]  += g_choice_pA * d_nonmatch    (-x -> delta_px > 0 Nonmatch)

Does NOT modify ``adexeph_tfne.py``, ``lite_r1..r6``, ``lite_r6_fourglo.py``,
``lite_r6_fundaid.py``, or ``lite_r6_egm.py``.
Forbids omissions (``g_om_pA = 0.0``, ``'X'``/``'_'`` raise ``RuntimeError``) and
protects reserved R7 qualification seeds ``[14441..14460]`` in dev helpers.

Author: HN
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import _start_pos_from_seed
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params, TOK_IDX

DMS_DEV_SEEDS_8: list[int] = list(range(14421, 14429))
DMS_PILOT_SEEDS_4: list[int] = [14135, 14136, 14137, 14138]
RESERVED_R7_QUAL_RANGE: tuple[int, int] = (14441, 14460)
LITE_R7_QUAL_SEEDS_20: list[int] = list(range(14441, 14461))
LITE_R7_DT005_SEEDS_6: list[int] = list(range(14441, 14447))


def validate_r7_dev_seeds(seeds: list[int]) -> list[int]:
    """Fail-closed seed guard protecting locked confirmatory and reserved R7 qualification seeds."""
    checked = validate_techtree_seeds(seeds, "lite")
    rlo, rhi = RESERVED_R7_QUAL_RANGE
    for sv in checked:
        if rlo <= sv <= rhi:
            raise RuntimeError(f"Seed {sv} overlaps reserved R7 qualification range [{rlo}..{rhi}]")
    return checked


@dataclass(frozen=True)
class DMSParams:
    # Frozen V1(M) + unitary refractory onset detector parameters from Lite R6 v4 (EGM)
    tau_r_ctx_s: float = 0.08
    r_ctx_base_hz: float = 8.0
    y_norm_hz: float = 8.0
    wta_margin: float = 0.20
    env_decay: float = 0.85
    evt_thr: float = 0.32
    ref_steps: int = 10          # 200 ms refractory window
    onset_lag_steps: int = 12    # 240 ms lag (prevents Sample self-comparison)
    # Minimal EGM-WM parameters
    tau_wm_s: float = 6.0
    m_lock: float = 0.70
    # Spiking & closed-loop coupling
    g_wm_pA: float = 45.0
    g_choice_pA: float = 160.0
    # Frozen safety/firewall
    u_dep: float = 1.20
    stim_pA: float = 220.0
    stim_dur_steps: int = 5      # 100 ms pulse
    sample_start_step: int = 150 # 3.00 s ACTIVE pre-sample hold
    tail_steps: int = 35         # 700 ms post-test closed-loop readout tail
    choice_window_steps: int = 20 # 400 ms post-test readout window for delta_px & PFC(S)
    evoked_window_steps: int = 8  # 160 ms post-test evoked window for comparator
    g_om_pA: float = 0.0


@dataclass
class DMSState:
    r_ctx_f: np.ndarray
    y_env: np.ndarray
    ref_ctr: np.ndarray
    onset_buf: list[np.ndarray]
    m_wm: np.ndarray
    d_match: float
    d_nonmatch: float

    @classmethod
    def zeros(cls, params: DMSParams = DMSParams()) -> "DMSState":
        return cls(
            r_ctx_f=np.zeros(4, dtype=np.float64),
            y_env=np.zeros(4, dtype=np.float64),
            ref_ctr=np.zeros(4, dtype=np.int32),
            onset_buf=[np.zeros(4, dtype=np.float64) for _ in range(params.onset_lag_steps)],
            m_wm=np.zeros(4, dtype=np.float64),
            d_match=0.0,
            d_nonmatch=0.0,
        )


def dms_step(
    state: DMSState,
    r_inst: np.ndarray,
    *,
    dt_ctrl_s: float = 0.02,
    params: DMSParams = DMSParams(),
    wm_enabled: bool = True,
    comp_enabled: bool = True,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Advance EGM-WM strictly causally by one ``dt_ctrl_s`` chunk (zero oracle).

    Returns ``(m_wm, d_match, d_nonmatch, u_evt)`` and mutates ``state`` in place.
    """
    a_rctx = math.exp(-dt_ctrl_s / params.tau_r_ctx_s)
    a_wm = math.exp(-dt_ctrl_s / params.tau_wm_s)

    state.r_ctx_f = a_rctx * state.r_ctx_f + (1.0 - a_rctx) * np.asarray(r_inst, dtype=np.float64)
    r_f = state.r_ctx_f
    y_abs = np.clip(np.maximum(0.0, r_f - params.r_ctx_base_hz) / params.y_norm_hz, 0.0, 1.0)
    second_max = float(np.partition(y_abs, -2)[-2])
    y_tgt = np.clip(np.maximum(0.0, y_abs - second_max - params.wta_margin), 0.0, 1.0)

    # Pre-write comparator readout (compares current Test y_tgt against held Sample m_wm)
    m_norm = float(np.sum(state.m_wm))
    if comp_enabled:
        d_match = float(np.clip(np.dot(state.m_wm, y_tgt), 0.0, 1.0))
        d_nonmatch = float(np.clip(np.dot(np.maximum(0.0, m_norm - state.m_wm), y_tgt), 0.0, 1.0))
    else:
        d_match = 0.0
        d_nonmatch = 0.0
    state.d_match = d_match
    state.d_nonmatch = d_nonmatch

    # Unitary refractory endogenous onset detector (identical to Lite R6 v4 EGM)
    dy = y_tgt - state.y_env
    u_evt = np.zeros(4, dtype=np.float64)
    for m in range(4):
        if state.ref_ctr[m] > 0:
            state.ref_ctr[m] -= 1
        elif dy[m] >= params.evt_thr:
            u_evt[m] = 1.0
            state.ref_ctr[m] = params.ref_steps
    u_del = state.onset_buf.pop(0)
    state.onset_buf.append(u_evt)
    state.y_env = np.maximum(params.env_decay * state.y_env, y_tgt)

    # Self-gating working-memory buffer (locks out distractors when m_norm >= m_lock)
    if wm_enabled:
        g_gate = float(np.clip(1.0 - m_norm / params.m_lock, 0.0, 1.0))
        state.m_wm = np.clip(a_wm * state.m_wm + g_gate * u_del, 0.0, 1.0)
    else:
        state.m_wm[:] = 0.0

    return state.m_wm.copy(), d_match, d_nonmatch, u_evt


def build_dms_schedule(
    sample_tok: str,
    test_tok: str,
    *,
    delay_steps: int = 50,
    distractor_tok: str | None = None,
    distractor_offset_steps: int = 30,
    params: DMSParams = DMSParams(),
) -> tuple[dict[int, str], dict[str, int]]:
    """Build omission-free DMS schedule with optional mid-delay distractor."""
    for tok in (sample_tok, test_tok):
        if tok not in TOK_IDX:
            raise RuntimeError(f"Omission/invalid token forbidden in Lite R7 DMS: {tok!r}")
    if distractor_tok is not None and distractor_tok not in TOK_IDX:
        raise RuntimeError(f"Omission/invalid distractor token forbidden in Lite R7 DMS: {distractor_tok!r}")

    dur = int(params.stim_dur_steps)
    s_on = int(params.sample_start_step)
    s_off = s_on + dur
    t_on = s_off + int(delay_steps)
    t_off = t_on + dur
    n_active = t_off + int(params.tail_steps)

    sched: dict[int, str] = {}
    for k in range(dur):
        sched[s_on + k] = sample_tok
        sched[t_on + k] = test_tok

    d_on = -1
    if distractor_tok is not None:
        d_on = s_off + int(distractor_offset_steps)
        if d_on + dur >= t_on:
            raise ValueError(f"Distractor overlaps test stimulus: d_off={d_on + dur} >= t_on={t_on}")
        for k in range(dur):
            sched[d_on + k] = distractor_tok

    meta = {
        "sample_on": s_on,
        "sample_off": s_off,
        "distractor_on": d_on,
        "test_on": t_on,
        "test_off": t_off,
        "n_active": n_active,
    }
    return sched, meta


# (name, sample_tok, test_tok, delay_steps, distractor_tok, distractor_offset_steps, alpha, stim_on, wm_on, comp_on)
DMS_CONDITIONS: list[tuple[str, str, str, int, str | None, int, float, bool, bool, bool]] = [
    ("NoStim", "A", "A", 50, None, 30, 0.02, False, True, True),
    # Nominal delay D = 1.00 s (50 steps), counterbalanced across all 4 channels (x- and y-axes)
    ("AA_D100", "A", "A", 50, None, 30, 0.02, True, True, True),
    ("BB_D100", "B", "B", 50, None, 30, 0.02, True, True, True),
    ("CC_D100", "C", "C", 50, None, 30, 0.02, True, True, True),
    ("DD_D100", "D", "D", 50, None, 30, 0.02, True, True, True),
    ("AB_D100", "A", "B", 50, None, 30, 0.02, True, True, True),
    ("BA_D100", "B", "A", 50, None, 30, 0.02, True, True, True),
    ("CD_D100", "C", "D", 50, None, 30, 0.02, True, True, True),
    ("DC_D100", "D", "C", 50, None, 30, 0.02, True, True, True),
    # Variable delay generalization (D = 0.60 s and D = 1.80 s)
    ("AA_D060", "A", "A", 30, None, 30, 0.02, True, True, True),
    ("AB_D060", "A", "B", 30, None, 30, 0.02, True, True, True),
    ("AA_D180", "A", "A", 90, None, 30, 0.02, True, True, True),
    ("AB_D180", "A", "B", 90, None, 30, 0.02, True, True, True),
    # Mid-delay distractor immunity (D = 1.40 s, distractor K at +0.60 s)
    ("ACA_dist", "A", "A", 70, "C", 30, 0.02, True, True, True),
    ("ACB_dist", "A", "B", 70, "C", 30, 0.02, True, True, True),
    ("CAC_dist", "C", "C", 70, "A", 30, 0.02, True, True, True),
    ("CAD_dist", "C", "D", 70, "A", 30, 0.02, True, True, True),
    # Targeted mechanistic ablations & ephaptic check
    ("NoWM_AA", "A", "A", 50, None, 30, 0.02, True, False, True),
    ("NoWM_AB", "A", "B", 50, None, 30, 0.02, True, False, True),
    ("NoComp_AA", "A", "A", 50, None, 30, 0.02, True, True, False),
    ("NoComp_AB", "A", "B", 50, None, 30, 0.02, True, True, False),
    ("Alpha0_AA", "A", "A", 50, None, 30, 0.0, True, True, True),
    ("Alpha0_AB", "A", "B", 50, None, 30, 0.0, True, True, True),
]
DMS_COND_NAMES: list[str] = [c[0] for c in DMS_CONDITIONS]
DMS_DT005_COND_NAMES: tuple[str, ...] = ("NoStim", "AA_D100", "AB_D100", "ACA_dist", "ACB_dist")

# Unconfounded qualification battery for reserved seeds [14441..14460]:
# Uses orthogonal y-axis {C, D} pairs for all variable-delay and ablation contrasts
# so delta_px is strictly free of direct x-axis Test sensory-motor push.
DMS_QUAL_CONDITIONS: list[tuple[str, str, str, int, str | None, int, float, bool, bool, bool]] = [
    ("NoStim", "A", "A", 50, None, 30, 0.02, False, True, True),
    # Nominal delay D = 1.00 s (50 steps), counterbalanced across all 4 channels
    ("AA_D100", "A", "A", 50, None, 30, 0.02, True, True, True),
    ("BB_D100", "B", "B", 50, None, 30, 0.02, True, True, True),
    ("CC_D100", "C", "C", 50, None, 30, 0.02, True, True, True),
    ("DD_D100", "D", "D", 50, None, 30, 0.02, True, True, True),
    ("AB_D100", "A", "B", 50, None, 30, 0.02, True, True, True),
    ("BA_D100", "B", "A", 50, None, 30, 0.02, True, True, True),
    ("CD_D100", "C", "D", 50, None, 30, 0.02, True, True, True),
    ("DC_D100", "D", "C", 50, None, 30, 0.02, True, True, True),
    # Variable delays on orthogonal y-axis (D = 0.60 s and D = 1.80 s)
    ("CC_D060", "C", "C", 30, None, 30, 0.02, True, True, True),
    ("DD_D060", "D", "D", 30, None, 30, 0.02, True, True, True),
    ("CD_D060", "C", "D", 30, None, 30, 0.02, True, True, True),
    ("DC_D060", "D", "C", 30, None, 30, 0.02, True, True, True),
    ("CC_D180", "C", "C", 90, None, 30, 0.02, True, True, True),
    ("DD_D180", "D", "D", 90, None, 30, 0.02, True, True, True),
    ("CD_D180", "C", "D", 90, None, 30, 0.02, True, True, True),
    ("DC_D180", "D", "C", 90, None, 30, 0.02, True, True, True),
    # Mid-delay distractor immunity (D = 1.40 s, distractor K at +0.60 s)
    ("ACA_dist", "A", "A", 70, "C", 30, 0.02, True, True, True),
    ("ACB_dist", "A", "B", 70, "C", 30, 0.02, True, True, True),
    ("CAC_dist", "C", "C", 70, "A", 30, 0.02, True, True, True),
    ("CAD_dist", "C", "D", 70, "A", 30, 0.02, True, True, True),
    # Targeted mechanistic ablations & ephaptic check on orthogonal y-axis
    ("NoWM_CC", "C", "C", 50, None, 30, 0.02, True, False, True),
    ("NoWM_DD", "D", "D", 50, None, 30, 0.02, True, False, True),
    ("NoWM_CD", "C", "D", 50, None, 30, 0.02, True, False, True),
    ("NoWM_DC", "D", "C", 50, None, 30, 0.02, True, False, True),
    ("NoComp_CC", "C", "C", 50, None, 30, 0.02, True, True, False),
    ("NoComp_DD", "D", "D", 50, None, 30, 0.02, True, True, False),
    ("NoComp_CD", "C", "D", 50, None, 30, 0.02, True, True, False),
    ("NoComp_DC", "D", "C", 50, None, 30, 0.02, True, True, False),
    ("Alpha0_CC", "C", "C", 50, None, 30, 0.0, True, True, True),
    ("Alpha0_DD", "D", "D", 50, None, 30, 0.0, True, True, True),
    ("Alpha0_CD", "C", "D", 50, None, 30, 0.0, True, True, True),
    ("Alpha0_DC", "D", "C", 50, None, 30, 0.0, True, True, True),
]
DMS_QUAL_COND_NAMES: list[str] = [c[0] for c in DMS_QUAL_CONDITIONS]
DMS_QUAL_DT005_COND_NAMES: tuple[str, ...] = ("NoStim", "CC_D100", "CD_D100", "CAC_dist", "CAD_dist")


def run_adexeph_dms_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    sample_tok: str = "A",
    test_tok: str = "A",
    delay_steps: int = 50,
    distractor_tok: str | None = None,
    distractor_offset_steps: int = 30,
    alpha: float = 0.02,
    stim_on: bool = True,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    dms_params: DMSParams = DMSParams(),
    base_params: LiteR6Params = LiteR6Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset closed-loop AdexEph DMS trial using EGM-WM."""
    import jax.numpy as jnp

    if dms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Lite R7 DMS forbids omission current (g_om_pA={dms_params.g_om_pA})")

    sched, meta = build_dms_schedule(
        sample_tok,
        test_tok,
        delay_steps=delay_steps,
        distractor_tok=distractor_tok,
        distractor_offset_steps=distractor_offset_steps,
        params=dms_params,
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
    edge_pre = net.edge_pre
    ee_edge_mask = exc_mask[edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    dms = DMSState.zeros(dms_params)

    m_wm_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_trace = np.full(n_active, np.nan, dtype=np.float64)
    dn_trace = np.full(n_active, np.nan, dtype=np.float64)
    u_evt_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    pfc_m_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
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
            dex = 0.0
            dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
        prev_obs = obs_ch.copy()
        prev_state = cur_state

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

        if cur_state == TrialState.ACTIVE and cur_active in sched and dms_params.stim_pA != 0.0:
            mask = v1_m_masks[TOK_IDX[sched[cur_active]]]
            i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(dms_params.stim_pA)

        # Lawful EGM-WM delay maintenance and match/nonmatch choice drive (zero oracle)
        if wm_enabled and dms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if dms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(dms_params.g_wm_pA * dms.m_wm[ch])
        if comp_enabled and dms_params.g_choice_pA != 0.0:
            if dms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(dms_params.g_choice_pA * dms.d_match)
            if dms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(dms_params.g_choice_pA * dms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        r_inst = sp_counts / dt_ctrl
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * r_inst
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(dms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min,
            1.0,
        )

        # V1(M) afferent into strictly causal EGM-WM (engaged only during ACTIVE fixation, never ITI/ACQUIRE)
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_wm_now, dm_now, dn_now, u_evt_now = dms_step(
                dms, r_v1m, dt_ctrl_s=dt_ctrl, params=dms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if not (np.all(np.isfinite(dms.m_wm)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_wm_trace[cur_active] = m_wm_now
            dm_trace[cur_active] = dm_now
            dn_trace[cur_active] = dn_now
            u_evt_trace[cur_active] = u_evt_now
            for ch in range(4):
                pfc_m_trace[cur_active, ch] = float(np.sum(sp_counts[pfc_m_masks[ch]])) / (3.0 * dt_ctrl)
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

    s_ch = TOK_IDX[sample_tok]
    other_chs = [c for c in range(4) if c != s_ch]
    s_on = meta["sample_on"]
    t_on = meta["test_on"]
    ev_len = dms_params.evoked_window_steps
    ch_len = dms_params.choice_window_steps
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)

    if completed:
        m_pre_test = m_wm_trace[t_on - 1]
        delay_m_wm_s = float(m_pre_test[s_ch])
        delay_m_wm_other_max = float(np.max(m_pre_test[other_chs]))
        delay_m_wm_sel = delay_m_wm_s - float(np.mean(m_pre_test[other_chs]))
        d_start = meta["sample_off"] + 15
        d_end = max(d_start + 1, t_on)
        delay_pfc_m_s = float(np.nanmean(pfc_m_trace[d_start:d_end, s_ch]))
        delay_pfc_m_other = float(np.nanmean(pfc_m_trace[d_start:d_end, other_chs]))
        delay_pfc_m_sel = delay_pfc_m_s - delay_pfc_m_other
        sample_d_max = float(max(
            np.nanmax(dm_trace[s_on : s_on + ev_len]),
            np.nanmax(dn_trace[s_on : s_on + ev_len]),
        ))
        test_d_match = float(np.nanmax(dm_trace[t_on : t_on + ev_len]))
        test_d_nonmatch = float(np.nanmax(dn_trace[t_on : t_on + ev_len]))
        test_pfc_s_m = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 0]))
        test_pfc_s_nm = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 1]))
        test_pfc_s_choice = test_pfc_s_nm - test_pfc_s_m  # >0 for Nonmatch, <0 for Match
        pre_test_px = float(pos_trace[t_on - 1, 0])
        test_px = float(np.nanmean(pos_trace[t_on + 2 : t_on + ch_len, 0]))
        delta_px = test_px - pre_test_px  # >0 for Nonmatch, <0 for Match
        nostim_u_tot = float(np.nansum(u_evt_trace)) if not stim_on else float(np.nansum(u_evt_trace[:s_on]))
        max_m_wm_all = float(np.nanmax(m_wm_trace))
        max_d_all = float(max(np.nanmax(dm_trace), np.nanmax(dn_trace)))
    else:
        delay_m_wm_s = delay_m_wm_other_max = delay_m_wm_sel = float("nan")
        delay_pfc_m_s = delay_pfc_m_other = delay_pfc_m_sel = float("nan")
        sample_d_max = test_d_match = test_d_nonmatch = float("nan")
        test_pfc_s_m = test_pfc_s_nm = test_pfc_s_choice = float("nan")
        pre_test_px = test_px = delta_px = float("nan")
        nostim_u_tot = max_m_wm_all = max_d_all = float("nan")

    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "delay_m_wm_s": delay_m_wm_s,
        "delay_m_wm_other_max": delay_m_wm_other_max,
        "delay_m_wm_sel": delay_m_wm_sel,
        "delay_pfc_m_s": delay_pfc_m_s,
        "delay_pfc_m_other": delay_pfc_m_other,
        "delay_pfc_m_sel": delay_pfc_m_sel,
        "sample_d_max": sample_d_max,
        "test_d_match": test_d_match,
        "test_d_nonmatch": test_d_nonmatch,
        "test_pfc_s_m": test_pfc_s_m,
        "test_pfc_s_nm": test_pfc_s_nm,
        "test_pfc_s_choice": test_pfc_s_choice,
        "pre_test_px": pre_test_px,
        "test_px": test_px,
        "delta_px": delta_px,
        "pre_sample_u_tot": nostim_u_tot,
        "max_m_wm_all": max_m_wm_all,
        "max_d_all": max_d_all,
    }
    if record_trace:
        res["trace"] = {
            "spike_chunks_20ms": np.asarray(spike_chunks_20ms, dtype=np.float32),
            "m_wm_trace": m_wm_trace,
            "dm_trace": dm_trace,
            "dn_trace": dn_trace,
            "pos_trace": pos_trace,
            "active_r": np.asarray(active_r, dtype=np.float64),
            "meta": meta,
        }
    return res
