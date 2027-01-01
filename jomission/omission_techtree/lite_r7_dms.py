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

DMS_DEV_SEEDS_8: list[int] = list(range(14421, 14429))
DMS_PILOT_SEEDS_4: list[int] = [14135, 14136, 14137, 14138]
RESERVED_R7_QUAL_RANGE: tuple[int, int] = (14441, 14460)
RESERVED_R7_V2_QUAL_RANGE: tuple[int, int] = (14461, 14480)
RESERVED_R7_V3_QUAL_RANGE: tuple[int, int] = (14481, 14500)
LITE_R7_QUAL_SEEDS_20: list[int] = list(range(14441, 14461))
LITE_R7_DT005_SEEDS_6: list[int] = list(range(14441, 14447))
LITE_R7_V2_QUAL_SEEDS_20: list[int] = list(range(14461, 14481))
LITE_R7_V2_DT005_SEEDS_6: list[int] = list(range(14461, 14467))
LITE_R7_V3_QUAL_SEEDS_20: list[int] = list(range(14481, 14501))
LITE_R7_V3_DT005_SEEDS_6: list[int] = list(range(14481, 14487))


def validate_r7_dev_seeds(seeds: list[int]) -> list[int]:
    """Fail-closed seed guard protecting locked confirmatory and reserved R7 qualification seeds."""
    checked = validate_techtree_seeds(seeds, "lite")
    for rlo, rhi in (RESERVED_R7_QUAL_RANGE, RESERVED_R7_V2_QUAL_RANGE, RESERVED_R7_V3_QUAL_RANGE):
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
    # Additive R7 v2/v3 onset detector mode ("diff" preserves R7 v1 bit-for-bit; dwell_steps=1 preserves R7 v2)
    onset_mode: str = "diff"
    y_hi: float = 0.40
    y_lo: float = 0.10
    dwell_steps: int = 1
    g_om_pA: float = 0.0


DMS_V2_PARAMS: DMSParams = DMSParams(onset_mode="schmitt", y_hi=0.40, y_lo=0.10)
DMS_V3_PARAMS: DMSParams = DMSParams(onset_mode="schmitt", y_hi=0.40, y_lo=0.10, dwell_steps=2)


@dataclass
class DMSState:
    r_ctx_f: np.ndarray
    y_env: np.ndarray
    ref_ctr: np.ndarray
    onset_buf: list[np.ndarray]
    m_wm: np.ndarray
    d_match: float
    d_nonmatch: float
    armed: np.ndarray | None = None
    dwell_ctr: np.ndarray | None = None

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
            armed=np.ones(4, dtype=bool),
            dwell_ctr=np.zeros(4, dtype=np.int32),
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

    # Unitary refractory endogenous onset detector
    dy = y_tgt - state.y_env
    u_evt = np.zeros(4, dtype=np.float64)
    if params.onset_mode == "diff":
        for m in range(4):
            if state.ref_ctr[m] > 0:
                state.ref_ctr[m] -= 1
            elif dy[m] >= params.evt_thr:
                u_evt[m] = 1.0
                state.ref_ctr[m] = params.ref_steps
    elif params.onset_mode == "schmitt":
        if state.armed is None:
            state.armed = np.ones(4, dtype=bool)
        if state.dwell_ctr is None:
            state.dwell_ctr = np.zeros(4, dtype=np.int32)
        req_dwell = max(1, int(params.dwell_steps))
        for m in range(4):
            if state.ref_ctr[m] > 0:
                state.ref_ctr[m] -= 1
                state.dwell_ctr[m] = 0
            elif state.armed[m]:
                if y_tgt[m] >= params.y_hi:
                    state.dwell_ctr[m] += 1
                    if state.dwell_ctr[m] >= req_dwell:
                        u_evt[m] = 1.0
                        state.armed[m] = False
                        state.ref_ctr[m] = params.ref_steps
                        state.dwell_ctr[m] = 0
                else:
                    state.dwell_ctr[m] = 0
            elif y_tgt[m] <= params.y_lo:
                state.armed[m] = True
    else:
        raise ValueError(f"Unknown onset_mode: {params.onset_mode!r}")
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

        if cur_state == TrialState.ITI and dms_params.onset_mode != "diff":
            dms = DMSState.zeros(dms_params)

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


def _r7_qual_worker(
    args: tuple[int, dict[str, Any], bool],
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    seed, p_dict, run_dt005 = args
    net = build_adexeph_network("lite")
    p = DMSParams(**p_dict)
    base_p = LiteR6Params()
    r01: dict[str, dict[str, Any]] = {}
    r005: dict[str, dict[str, Any]] = {}
    for cname, s_tok, t_tok, delay_steps, dist_tok, dist_off, alpha, stim_on, wm_on, comp_on in DMS_QUAL_CONDITIONS:
        r01[cname] = run_adexeph_dms_trial(
            net,
            seed=seed,
            sample_tok=s_tok,
            test_tok=t_tok,
            delay_steps=delay_steps,
            distractor_tok=dist_tok,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            dms_params=p,
            base_params=base_p,
        )
        if run_dt005 and cname in DMS_QUAL_DT005_COND_NAMES:
            r005[cname] = run_adexeph_dms_trial(
                net,
                seed=seed,
                sample_tok=s_tok,
                test_tok=t_tok,
                delay_steps=delay_steps,
                distractor_tok=dist_tok,
                distractor_offset_steps=dist_off,
                alpha=alpha,
                stim_on=stim_on,
                wm_enabled=wm_on,
                comp_enabled=comp_on,
                dms_params=p,
                base_params=base_p,
                dt_ms_override=0.05,
            )
    return seed, r01, r005


def _plot_v2_closed_loop_r7(
    demo_m: dict[str, Any],
    demo_nm: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    label_prefix: str = "Lite R7 (EGM-WM)",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr_nm = demo_nm["trace"]
    tr_m = demo_m["trace"]
    sp = tr_nm["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr_nm["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.8), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.9, c=OI_BLUE, alpha=0.6)
    axes[0].axhline(45, color="0.5", ls="--", lw=0.7)
    axes[0].axhline(90, color="0.5", ls="--", lw=0.7)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (D)")
    axes[0].set_ylabel("Neuron (0-134)")
    axes[0].set_title(f"{label_prefix} V2: Closed-Loop CD_D100 vs CC_D100 (seed {int(seed)})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_s, tr_nm["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C] (CD)")
    axes[1].plot(t_s, tr_nm["dm_trace"], color=OI_GREEN, lw=1.0, label="d_match (CD)")
    axes[1].plot(t_s, tr_nm["dn_trace"], color=OI_VERMILION, lw=1.0, label="d_nonmatch (CD)")
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t_s, tr_m["pos_trace"][:, 0], color=OI_BLUE, lw=1.1, label="p_x (CC Match)")
    axes[2].plot(t_s, tr_nm["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (CD Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_v3_atlas_r7(
    receipt: dict[str, Any],
    out_path: Path,
    *,
    label_prefix: str = "Lite R7 (EGM-WM)",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = receipt["contrasts"]
    s = receipt["summaries"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9))

    # Panel 1: Delay retention across D = 0.60, 1.00, 1.80 s & mid-delay distractor
    lbl1 = ["D=0.6s", "D=1.0s", "D=1.8s", "Dist\n(1.4s)", "NoStim"]
    vals1 = [
        float(np.mean([s[k]["delay_m_wm_s_mean"] for k in ("CC_D060", "DD_D060", "CD_D060", "DC_D060")])),
        float(np.mean([s[k]["delay_m_wm_s_mean"] for k in ("CC_D100", "DD_D100", "CD_D100", "DC_D100")])),
        float(np.mean([s[k]["delay_m_wm_s_mean"] for k in ("CC_D180", "DD_D180", "CD_D180", "DC_D180")])),
        float(np.mean([s[k]["delay_m_wm_s_mean"] for k in ("CAC_dist", "CAD_dist")])),
        s["NoStim"]["delay_m_wm_s_mean"],
    ]
    axes[0].bar(lbl1, vals1, color=[OI_SKY, OI_BLUE, OI_BLUE, OI_ORANGE, "0.65"])
    axes[0].axhline(0.70, color=OI_VERMILION, ls="--", lw=0.8, label="m_lock=0.70")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("m_wm[S] pre-Test")
    axes[0].set_title("Delay Retention (n=20)")
    axes[0].legend(fontsize=8)

    # Panel 2: Comparator readout on D = 1.00 s
    lbl2 = ["Match\n(d_M - d_NM)", "Nonmatch\n(d_NM - d_M)"]
    vals2 = [c["comp_match_d100"]["mean"], c["comp_nonmatch_d100"]["mean"]]
    axes[1].bar(lbl2, vals2, color=[OI_GREEN, OI_VERMILION])
    axes[1].axhline(0.40, color="0.4", ls="--", lw=0.8, label="Gate 0.40")
    axes[1].set_ylim(0.0, 0.90)
    axes[1].set_ylabel("Delta Comparator")
    axes[1].set_title("Match/Nonmatch Comparator")
    axes[1].legend(fontsize=8)

    # Panel 3: Orthogonal y-axis behavioral delta_px(NM - M) across ablations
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

    fig.suptitle(f"{label_prefix} DMS Qualification Atlas (passed={receipt['passed']})", fontsize=10.5, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_lite_r7_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    receipt_path: Path | None = None,
    dms_params: DMSParams = DMSParams(),
    base_params: LiteR6Params = LiteR6Params(),
    max_workers: int = 8,
    owner_authorized_r7: bool = False,
    tag: str = "QUAL_LITE_R7_DMS",
    fig_prefix: str = "lite_r7",
    label_prefix: str = "Lite R7 (EGM-WM)",
) -> dict[str, Any]:
    """Execute single-shot frozen Lite R7 DMS 20-seed qualification against SPEC_LITE_R7_DMS.md."""
    if not owner_authorized_r7:
        raise RuntimeError("Lite R7 qualification requires explicit owner_authorized_r7=True")
    if dms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Lite R7 forbids omission current (g_om_pA={dms_params.g_om_pA})")

    t0 = time.perf_counter()
    use_seeds = list(LITE_R7_QUAL_SEEDS_20 if seeds is None else seeds)
    validate_techtree_seeds(use_seeds, "lite")

    net = build_adexeph_network("lite")
    p_dict = asdict(dms_params)

    # Exact repeat-run determinism check on first seed (CC_D100)
    rep_a = run_adexeph_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    rep_b = run_adexeph_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    repeat_diff = max(
        abs(rep_a["delay_m_wm_sel"] - rep_b["delay_m_wm_sel"]),
        abs(rep_a["test_d_match"] - rep_b["test_d_match"]),
        abs(rep_a["delta_px"] - rep_b["delta_px"]),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = set(use_seeds[:6])
    tasks = [(s, p_dict, s in dt005_seeds) for s in use_seeds]
    ctx = multiprocessing.get_context("spawn")
    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        for s, r01, r005 in ex.map(_r7_qual_worker, tasks):
            by_seed_01[s] = r01
            if r005:
                by_seed_005[s] = r005

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cond][key]) for s in use_seeds]

    def mean_col(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in conds])) for s in use_seeds]

    match_d100 = ["AA_D100", "BB_D100", "CC_D100", "DD_D100"]
    nm_d100 = ["AB_D100", "BA_D100", "CD_D100", "DC_D100"]
    all_d100 = match_d100 + nm_d100
    match_y_d100 = ["CC_D100", "DD_D100"]
    nm_y_d100 = ["CD_D100", "DC_D100"]
    all_dist = ["ACA_dist", "ACB_dist", "CAC_dist", "CAD_dist"]
    match_y_nowm = ["NoWM_CC", "NoWM_DD"]
    nm_y_nowm = ["NoWM_CD", "NoWM_DC"]
    all_y_nowm = match_y_nowm + nm_y_nowm
    match_y_nocomp = ["NoComp_CC", "NoComp_DD"]
    nm_y_nocomp = ["NoComp_CD", "NoComp_DC"]
    all_y_nocomp = match_y_nocomp + nm_y_nocomp
    match_y_alpha0 = ["Alpha0_CC", "Alpha0_DD"]
    nm_y_alpha0 = ["Alpha0_CD", "Alpha0_DC"]

    n_01_total = len(use_seeds) * len(DMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in DMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)

    nostim_max_m_wm = float(max(col("NoStim", "max_m_wm_all")))
    nostim_max_d = float(max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(max(max(col(c, "sample_d_max")) for c in all_d100))
    dist_max_m_wm_other = float(max(max(col(c, "delay_m_wm_other_max")) for c in all_dist))
    nowm_max_d = float(max(max(col(c, "max_d_all")) for c in all_y_nowm))
    nocomp_max_d = float(max(max(col(c, "max_d_all")) for c in all_y_nocomp))

    dpx_y_full = [a - b for a, b in zip(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px"))]

    contrasts = {
        "delay_m_wm_sel_d100": _pair_contrast(mean_col(all_d100, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_pfc_m_sel_d100": _pair_contrast(mean_col(all_d100, "delay_pfc_m_s"), mean_col(all_d100, "delay_pfc_m_other")),
        "delay_m_wm_sel_dist": _pair_contrast(mean_col(all_dist, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_m_wm_sel_y_nocomp": _pair_contrast(mean_col(all_y_nocomp, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "comp_match_d100": _pair_contrast(mean_col(match_d100, "test_d_match"), mean_col(match_d100, "test_d_nonmatch")),
        "comp_nonmatch_d100": _pair_contrast(mean_col(nm_d100, "test_d_nonmatch"), mean_col(nm_d100, "test_d_match")),
        "pfc_s_choice_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "test_pfc_s_choice"), mean_col(match_d100, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "delta_px"), mean_col(match_d100, "delta_px")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(mean_col(nm_y_alpha0, "delta_px"), mean_col(match_y_alpha0, "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_d060": _pair_contrast(mean_col(["CD_D060", "DC_D060"], "delta_px"), mean_col(["CC_D060", "DD_D060"], "delta_px")),
        "delta_px_nm_minus_m_y_d180": _pair_contrast(mean_col(["CD_D180", "DC_D180"], "delta_px"), mean_col(["CC_D180", "DD_D180"], "delta_px")),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = 0
        tot = 0
        for s in use_seeds:
            for c_m, c_n in zip(m_list, n_list):
                if by_seed_01[s][c_n]["delta_px"] > by_seed_01[s][c_m]["delta_px"]:
                    hits += 1
                tot += 1
        return float(hits) / max(1, tot)

    accuracy = {
        "y_ortho_acc": pair_acc(match_y_d100, nm_y_d100),
        "d100_all_pairs": pair_acc(match_d100, nm_d100),
        "y_d060_acc": pair_acc(["CC_D060", "DD_D060"], ["CD_D060", "DC_D060"]),
        "y_d180_acc": pair_acc(["CC_D180", "DD_D180"], ["CD_D180", "DC_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(match_y_nowm, nm_y_nowm),
        "y_nocomp_acc": pair_acc(match_y_nocomp, nm_y_nocomp),
        "y_alpha0_acc": pair_acc(match_y_alpha0, nm_y_alpha0),
    }

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(DMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    dt005_nostim_m = float(max(by_seed_005[s]["NoStim"]["max_m_wm_all"] for s in s005_list))
    dt005_d100_sel = float(np.mean([
        0.5 * (by_seed_005[s]["CC_D100"]["delay_m_wm_sel"] + by_seed_005[s]["CD_D100"]["delay_m_wm_sel"])
        for s in s005_list
    ]))

    summaries: dict[str, Any] = {}
    for c in DMS_QUAL_COND_NAMES:
        summaries[c] = {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": float(max(by_seed_01[s][c]["max_r_50"] for s in use_seeds)),
            "max_cell_rate_hz": float(max(by_seed_01[s][c]["max_cell_rate_hz"] for s in use_seeds)),
            "delay_m_wm_s_mean": float(np.mean(col(c, "delay_m_wm_s"))),
            "delay_m_wm_other_max": float(max(col(c, "delay_m_wm_other_max"))),
            "delay_pfc_m_sel_mean": float(np.mean(col(c, "delay_pfc_m_sel"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_pfc_s_choice_mean": float(np.mean(col(c, "test_pfc_s_choice"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }

    # Exact R7-G1..R7-G6 gates from frozen SPEC_LITE_R7_DMS.md
    gates = {
        "R7-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and dms_params.g_om_pA == 0.0
        ),
        "R7-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_wm < 0.05
            and nostim_max_d < 0.05
            and d100_max_sample_d < 0.05
        ),
        "R7-G3_delay_retention_distractor_immunity": bool(
            contrasts["delay_m_wm_sel_d100"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["delay_m_wm_sel_dist"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_wm_other < 0.05
        ),
        "R7-G4_neural_match_nonmatch_comparison": bool(
            contrasts["comp_match_d100"]["mean"] > 0.40
            and contrasts["comp_match_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_nonmatch_d100"]["mean"] > 0.40
            and contrasts["comp_nonmatch_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["p_sf_two_sided"] < 0.05
        ),
        "R7-G5_unconfounded_behavior_and_ablations": bool(
            contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["delay_m_wm_sel_y_nocomp"]["mean"] > 0.70
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "R7-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_d100_sel > 0.70
        ),
    }

    vis_paths: dict[str, str] = {}
    receipt: dict[str, Any] = {
        "tag": tag,
        "author": "HN",
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(dms_params.g_om_pA),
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
        "nostim_max_m_wm": nostim_max_m_wm,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_wm_other": dist_max_m_wm_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_wm": dt005_nostim_m,
            "d100_delay_m_wm_sel": dt005_d100_sel,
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
        v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
        v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
        v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
        v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
        _plot_v0_schematic(net, v0)
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        _plot_v1_spont(spont, v1)
        demo_m = run_adexeph_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        demo_nm = run_adexeph_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="D", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        _plot_v2_closed_loop_r7(demo_m, demo_nm, v2, use_seeds[0], label_prefix=label_prefix)
        _plot_v3_atlas_r7(receipt, v3, label_prefix=label_prefix)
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


def run_lite_r7_v2_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    receipt_path: Path | None = None,
    max_workers: int = 8,
    owner_authorized_r7_v2: bool = False,
) -> dict[str, Any]:
    """Single-shot frozen Lite R7 v2 (Schmitt trigger) qualification on [14461..14480]."""
    if not owner_authorized_r7_v2:
        raise RuntimeError("Lite R7 v2 qualification requires explicit owner_authorized_r7_v2=True")
    return run_lite_r7_qualification(
        seeds=list(LITE_R7_V2_QUAL_SEEDS_20 if seeds is None else seeds),
        fig_dir=fig_dir,
        receipt_path=receipt_path,
        dms_params=DMS_V2_PARAMS,
        max_workers=max_workers,
        owner_authorized_r7=True,
        tag="QUAL_LITE_R7_DMS_V2",
        fig_prefix="lite_r7_v2",
        label_prefix="Lite R7 v2 (EGM-WM Schmitt)",
    )


def run_lite_r7_v3_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    receipt_path: Path | None = None,
    max_workers: int = 8,
    owner_authorized_r7_v3: bool = False,
) -> dict[str, Any]:
    """Single-shot frozen Lite R7 v3 (dwell-gated Schmitt trigger) qualification on [14481..14500]."""
    if not owner_authorized_r7_v3:
        raise RuntimeError("Lite R7 v3 qualification requires explicit owner_authorized_r7_v3=True")
    return run_lite_r7_qualification(
        seeds=list(LITE_R7_V3_QUAL_SEEDS_20 if seeds is None else seeds),
        fig_dir=fig_dir,
        receipt_path=receipt_path,
        dms_params=DMS_V3_PARAMS,
        max_workers=max_workers,
        owner_authorized_r7=True,
        tag="QUAL_LITE_R7_DMS_V3",
        fig_prefix="lite_r7_v3",
        label_prefix="Lite R7 v3 (EGM-WM Dwell-Schmitt)",
    )
