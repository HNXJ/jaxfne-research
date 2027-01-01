"""Post-32/32 Unified theta*_Extra GDSS Consolidation (Tier 4 Extra, N=450, R1-R8).

Qualifies ONE single frozen parameter vector across all 8 rungs (R1-R8) on the 10-area
cortical hierarchy (V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450, jaxfne==0.5.20):

    kp_sens_pA = 320.0, motor_gain = 0.24, kd_sens_pA = 70.0,
    acq_margin_s = 14.0 (max_total_s = 30.6 s), g_wm_pA = 45.0

(exact zero-shot carryover already used verbatim in sealed Extra R6 v2, R7 v1, and R8 v1).

Additive module preserving all sealed Extra R1-R8 modules and receipts untouched.
Addresses three post-32/32 scientific boundary items:
1. Full cross-task retention (R1-R5 re-qualified on fresh disjoint dev seeds [17551..17630];
   R6 v2 / R7 v1 / R8 v1 verified via exact parameter identity and SHA-256 receipt checks).
2. Fixed-threshold (thr=0.0) single-trial balanced accuracy promoted to hard gate U-G7
   under no_iti_reset=True (zero TrialState.ITI oracle hook) on fresh seeds [17631..17650].
3. Continuous 2-trial back-to-back active-fixation working-memory boundary (U-G8):
   compares Arm A (raw_no_iti, write-lock proactive interference) vs Arm B (obs_event_clear,
   zero TrialState.ITI oracle, dwell-gated comparison arming + hysteretic quiescence clearing),
   plus exact non-interference parity checks on D=180 and CAC_dist/CAD_dist single trials.

Also records the pre-registered non-gating R5 expected-silence boundary readout
(pfc_aaaa_omit_minus_aaa__std) verbatim from the U-R5 receipt.

Author: HN
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r1_fixation import run_extra_r1_qualification
from jomission.omission_techtree.extra_r2_flash import run_extra_r2_qualification
from jomission.omission_techtree.extra_r3_lthab import (
    EXTRA_R3_AREA_LAG_STEPS,
    run_extra_r3_qualification,
)
from jomission.omission_techtree.extra_r4_glo import (
    EXTRA_R4_E_LAG_STEPS,
    ExtraR4Params,
    run_extra_r4_qualification,
)
from jomission.omission_techtree.extra_r5_oglo import (
    EXTRA_R5_V2_PARAMS,
    run_extra_r5_qualification,
)
from jomission.omission_techtree.extra_r6_egm import EXTRA_R6_BASE_PARAMS
from jomission.omission_techtree.extra_r7_dms import EXTRA_R7_BASE_PARAMS, EXTRA_R7_PARAMS
from jomission.omission_techtree.extra_r8_gdms import (
    EXTRA_R8_BASE_PARAMS,
    EXTRA_R8_PARAMS,
    run_extra_gdms_trial,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _start_pos_from_seed,
)
from jomission.omission_techtree.lite_r2_flash import LiteR2Params
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r5_oglo import LiteR5Params
from jomission.omission_techtree.lite_r6_fourglo import TOK_IDX, LiteR6Params, _pair_contrast
from jomission.omission_techtree.lite_r7_dms import DMSParams, DMSState, build_dms_schedule, dms_step
from jomission.omission_techtree.lite_r8_gdms import (
    GDMSParams,
    GDMSState,
    _mix_cd,
    _spearman_rank,
    build_gdms_schedule,
    cosine_retention,
    gdms_step,
)

# ---------------------------------------------------------------------------
# Frozen unified parameter vector theta*_Extra
# ---------------------------------------------------------------------------
EXTRA_UNIFIED_R1_PARAMS: LiteR1Params = LiteR1Params(
    kp_sens_pA=320.0,
    motor_gain=0.24,
    kd_sens_pA=70.0,
)
EXTRA_UNIFIED_R2_PARAMS: LiteR2Params = LiteR2Params(
    r1=EXTRA_UNIFIED_R1_PARAMS,
    flash_duration_steps=3,
)
EXTRA_UNIFIED_R3_PARAMS: LiteR3Params = LiteR3Params(
    r1=EXTRA_UNIFIED_R1_PARAMS,
    flash_pA=250.0,
)
EXTRA_UNIFIED_R4_PARAMS: ExtraR4Params = ExtraR4Params(
    r3=LiteR3Params(r1=EXTRA_UNIFIED_R1_PARAMS),
    acq_margin_s=14.0,
)
EXTRA_UNIFIED_R5_PARAMS: LiteR5Params = LiteR5Params(
    **{**asdict(EXTRA_R5_V2_PARAMS), "r4": EXTRA_UNIFIED_R4_PARAMS}
)
EXTRA_UNIFIED_R6_BASE_PARAMS: LiteR6Params = LiteR6Params(r4=EXTRA_UNIFIED_R4_PARAMS)

# ---------------------------------------------------------------------------
# Sealed carryover receipt provenance (SHA-256 verified at aggregate time)
# ---------------------------------------------------------------------------
SEALED_R6_V2_RECEIPT = "works/fixation-oglo/data/techtree_extra_r6_fourglo_v2.json"
SEALED_R7_V1_RECEIPT = "works/fixation-oglo/data/techtree_extra_r7_dms_v1.json"
SEALED_R8_V1_RECEIPT = "works/fixation-oglo/data/techtree_extra_r8_gdms_v1.json"
SEALED_RECEIPT_SHA256: dict[str, str] = {
    SEALED_R6_V2_RECEIPT: "5a4302eab2d1d600b084c11bbe1f1c5e246a8f2c1eae7568340afd166e3f6bd6",
    SEALED_R7_V1_RECEIPT: "70b6c761a0f34adfa32126b8d4d1ce06f106560bd372287eccd2d860838fd214",
    SEALED_R8_V1_RECEIPT: "6f9413b5102829d9c0b96efeb99810ae749cfb75de6e2e95c99d3db7a6156cc1",
}

# ---------------------------------------------------------------------------
# Fresh disjoint development seed blocks ([17551..17650], n_total=100)
# ---------------------------------------------------------------------------
UNIFIED_R1_SEEDS_10: list[int] = list(range(17551, 17561))
UNIFIED_R2_SEEDS_10: list[int] = list(range(17561, 17571))
UNIFIED_R3_SEEDS_20: list[int] = list(range(17571, 17591))
UNIFIED_R4_SEEDS_20: list[int] = list(range(17591, 17611))
UNIFIED_R5_SEEDS_20: list[int] = list(range(17611, 17631))
UNIFIED_CONT_SEEDS_20: list[int] = list(range(17631, 17651))

# Observable post-comparison silence clearing parameters (zero magic constants:
# comp_clear_thr == params.y_hi, comp_dwell_steps == params.dwell_steps,
# hysteretic quiescence y_l2 < params.y_hi, quiet_clear_steps == 50 [1000 ms]).
QUIET_CLEAR_STEPS_DEFAULT: int = 50
TWO_TRIAL_GAP_STEPS_DEFAULT: int = 70  # 1400 ms active-fixation quiet gap

ALL_STAGES: tuple[str, ...] = ("r1", "r2", "r3", "r4", "r5", "continuity", "aggregate")
DEFAULT_OUT_JSON = Path("works/fixation-oglo/data/techtree_extra_unified_v1.json")
DEFAULT_FIG_DIR = Path("docs/subprojects/omission-techtree/figures")


@dataclass
class ObsClearState:
    """Strictly causal endogenous post-comparison silence-clearing state."""

    decision_armed: bool = False
    comp_dwell_ctr: int = 0
    quiet_ctr: int = 0
    clear_events: int = 0


def y_l2_from_r_ctx_f(r_ctx_f: np.ndarray, params: GDMSParams) -> float:
    """Compute causal L2 sensory envelope norm from filtered V1(M) context state."""
    y_abs = np.clip(
        np.maximum(0.0, np.asarray(r_ctx_f, dtype=np.float64) - params.r_ctx_base_hz)
        / params.y_norm_hz,
        0.0,
        1.0,
    )
    third_max = float(np.partition(y_abs, -3)[-3])
    y_vec = np.clip(np.maximum(0.0, y_abs - third_max - params.bg_margin), 0.0, 1.0)
    return float(np.linalg.norm(y_vec))


def obs_event_clear_step(
    gdms: GDMSState,
    dm_now: float,
    dn_now: float,
    y_l2: float,
    params: GDMSParams,
    clear_state: ObsClearState,
    *,
    comp_clear_thr: float | None = None,
    comp_dwell_steps: int | None = None,
    quiet_clear_steps: int = QUIET_CLEAR_STEPS_DEFAULT,
) -> bool:
    """Advance endogenous post-comparison silence-clear FSM (zero TrialState.ITI oracle).

    Uses symmetric Schmitt-trigger parameters from ``params`` by default:
    - ``comp_clear_thr = params.y_hi`` (0.35)
    - ``comp_dwell_steps = params.dwell_steps`` (2 consecutive steps = 40 ms)
    - hysteretic quiescence: ``y_l2 < params.y_hi`` for ``quiet_clear_steps`` (50 = 1000 ms)

    Returns ``True`` iff ``gdms.m_wm`` was cleared on this step.
    """
    thr = float(params.y_hi if comp_clear_thr is None else comp_clear_thr)
    req_dwell = max(1, int(params.dwell_steps if comp_dwell_steps is None else comp_dwell_steps))
    req_quiet = max(1, int(quiet_clear_steps))

    if max(float(dm_now), float(dn_now)) >= thr:
        clear_state.comp_dwell_ctr += 1
        clear_state.quiet_ctr = 0
        if clear_state.comp_dwell_ctr >= req_dwell:
            clear_state.decision_armed = True
        return False

    clear_state.comp_dwell_ctr = 0
    if not clear_state.decision_armed:
        return False

    if float(y_l2) < float(params.y_hi):
        clear_state.quiet_ctr += 1
    else:
        clear_state.quiet_ctr = 0

    if clear_state.quiet_ctr >= req_quiet:
        gdms.m_wm[:] = 0.0
        clear_state.decision_armed = False
        clear_state.comp_dwell_ctr = 0
        clear_state.quiet_ctr = 0
        clear_state.clear_events += 1
        return True
    return False


def assert_unified_param_identity() -> None:
    """Fail closed if unified base params diverge from sealed Extra R6 v2 / R7 v1 / R8 v1."""
    if EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R6_BASE_PARAMS:
        raise AssertionError("EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R6_BASE_PARAMS")
    if EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R7_BASE_PARAMS:
        raise AssertionError("EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R7_BASE_PARAMS")
    if EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R8_BASE_PARAMS:
        raise AssertionError("EXTRA_UNIFIED_R6_BASE_PARAMS != EXTRA_R8_BASE_PARAMS")


def validate_unified_seed_blocks() -> dict[str, list[int]]:
    """Validate all 6 fresh seed blocks are in Extra namespace, disjoint, and unlocked."""
    blocks = {
        "r1": UNIFIED_R1_SEEDS_10,
        "r2": UNIFIED_R2_SEEDS_10,
        "r3": UNIFIED_R3_SEEDS_20,
        "r4": UNIFIED_R4_SEEDS_20,
        "r5": UNIFIED_R5_SEEDS_20,
        "continuity": UNIFIED_CONT_SEEDS_20,
    }
    seen: set[int] = set()
    for name, seeds in blocks.items():
        validate_techtree_seeds(seeds, tier="extra")
        overlap = seen.intersection(seeds)
        if overlap:
            raise ValueError(f"Unified seed block {name!r} overlaps earlier blocks: {sorted(overlap)}")
        if any(s <= 17550 for s in seeds):
            raise ValueError(f"Unified seed block {name!r} reuses reserved/prior Extra seeds <= 17550")
        seen.update(seeds)
    return blocks


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_bacc(match_vals: list[float], nm_vals: list[float], thr: float = 0.0) -> dict[str, Any]:
    m_arr = np.asarray(match_vals, dtype=np.float64)
    n_arr = np.asarray(nm_vals, dtype=np.float64)
    if m_arr.size == 0 or n_arr.size == 0 or not (np.all(np.isfinite(m_arr)) and np.all(np.isfinite(n_arr))):
        return {
            "threshold": float(thr),
            "n_match": int(m_arr.size),
            "n_nonmatch": int(n_arr.size),
            "tnr": float("nan"),
            "tpr": float("nan"),
            "balanced_acc": float("nan"),
        }
    tnr = float(np.mean(m_arr <= thr))
    tpr = float(np.mean(n_arr > thr))
    return {
        "threshold": float(thr),
        "n_match": int(m_arr.size),
        "n_nonmatch": int(n_arr.size),
        "tnr": tnr,
        "tpr": tpr,
        "balanced_acc": 0.5 * (tnr + tpr),
    }


def _safe_mean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return float("nan")
    return float(np.mean(arr))


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return True


def _nan_max(values: list[float]) -> float:
    """NaN-propagating maximum over a non-empty list (returns NaN on empty or any NaN)."""
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return float("nan")
    return float(np.max(arr))


def extract_rung_summaries(
    r1: dict[str, Any],
    r2: dict[str, Any],
    r3: dict[str, Any],
    r4: dict[str, Any],
    r5: dict[str, Any],
    r6_d: dict[str, Any],
    r7_d: dict[str, Any],
    r8_d: dict[str, Any],
) -> dict[str, Any]:
    """Extract normalized R1-R8 summaries from real Extra receipt schemas."""
    r1_arm = r1["arms"]["adexeph_alpha002"]
    r2_areas = r2["high_flash_metrics"]["areas"]
    r3_areas = r3["hab_full_metrics"]["areas"]
    r3_hdrops = [float(v["h_drop_hz"]["mean"]) for v in r3_areas.values()]
    r3_recs = [float(v["rec_hz"]["mean"]) for v in r3_areas.values()]
    r4_c = r4["arms"]["full"]["contrasts"]
    v1_lo = float(r4_c["V1"]["LO_mean"]["mean"])
    pfc_lo = float(r4_c["PFC"]["LO_mean"]["mean"])
    v1_go = float(r4_c["V1"]["GO_mean"]["mean"])
    pfc_go = float(r4_c["PFC"]["GO_mean"]["mean"])
    r4_hxo = (pfc_go - v1_go) - (pfc_lo - v1_lo)
    r5_c = r5["contrasts"]
    r5_aaa = r5_c["pfc_aaaa_omit_minus_aaa__std"]
    r6_c = r6_d["contrasts"]
    return {
        "R1": {
            "passed": bool(r1["passed"]),
            "gates": r1["gates"],
            "summary": {
                "mean_active_error": float(r1_arm["active_err"]["mean"]),
                "final_radius": float(r1_arm["final_radius"]["mean"]),
                "n_completed": int(r1_arm["n_completed"]),
                "n_seeds": int(len(r1["seeds"])),
            },
        },
        "R2": {
            "passed": bool(r2["passed"]),
            "gates": r2["gates"],
            "summary": {
                "t20_by_area_ms": {a: float(v["t20_ms"]["mean"]) for a, v in r2_areas.items()},
                "n_completed": int(r2["arms"]["high_flash"]["n_completed"]),
                "n_seeds": int(len(r2["seeds"])),
            },
        },
        "R3": {
            "passed": bool(r3["passed"]),
            "gates": r3["gates"],
            "summary": {
                "total_aborts": int(r3["pref1_leakage_g1"]["total_aborts"]),
                "hdrop_min": float(min(r3_hdrops)),
                "hdrop_max": float(max(r3_hdrops)),
                "rec_min": float(min(r3_recs)),
                "rec_max": float(max(r3_recs)),
                "n_seeds": int(len(r3["seeds"])),
            },
        },
        "R4": {
            "passed": bool(r4["passed"]),
            "gates": r4["gates"],
            "summary": {
                "total_aborts": int(r4["total_aborts"]),
                "v1_lo": v1_lo,
                "pfc_lo": pfc_lo,
                "v1_go": v1_go,
                "pfc_go": pfc_go,
                "hxo": r4_hxo,
                "n_seeds": int(len(r4["seeds"])),
            },
        },
        "R5": {
            "passed": bool(r5["passed"]),
            "gates": r5["gates"],
            "summary": {
                "total_aborts": int(r5["total_aborts"]),
                "nostim_ptemp": float(r5["conditions"]["NoStim"]["p_temp_om_mean"]["mean"]),
                "ao_ns": float(r5_c["pfc_aaaa_omit_minus_nostim"]["diff"]["mean"]),
                "bo_ns": float(r5_c["pfc_aaab_omit_minus_nostim"]["diff"]["mean"]),
                "id_flip": float(r5_c["id_flip_aaaa_minus_aaab"]["diff"]["mean"]),
                "ao_minus_aaa_std": float(r5_aaa["diff"]["mean"]),
                "ao_minus_aaa_std_psf": float(r5_aaa["p_sf"]),
                "n_seeds": int(len(r5["seeds"])),
            },
            "non_gating_expected_silence_boundary": {
                "pfc_aaaa_omit_minus_aaa__std": r5_aaa,
                "p_temp_aaaa_omit": r5["conditions"]["AAAA_omit"]["p_temp_om_mean"],
                "p_temp_aaa__std": r5["conditions"]["AAA__std"]["p_temp_om_mean"],
            },
        },
        "R6_sealed_v2": {
            "receipt": SEALED_R6_V2_RECEIPT,
            "summary": {
                "expch_lo": float(r6_c["expch_lo_v1_ch"]["mean"]),
                "expch_sstd_abl": float(r6_c["expch_lo_sstd_ablation"]["mean"]),
                "rep_go": float(r6_c["rep_go_pfc"]["mean"]),
                "nov_go": float(r6_c["nov_go_pfc"]["mean"]),
            },
        },
        "R7_sealed_v1": {
            "receipt": SEALED_R7_V1_RECEIPT,
            "single_trial_y_d100_bacc": float(r7_d["single_trial_fixed_threshold"]["y_d100_delta_px"]["balanced_acc"]),
            "single_trial_nowm_bacc": float(r7_d["single_trial_fixed_threshold"]["y_nowm_delta_px"]["balanced_acc"]),
            "single_trial_nocomp_bacc": float(r7_d["single_trial_fixed_threshold"]["y_nocomp_delta_px"]["balanced_acc"]),
        },
        "R8_sealed_v1": {
            "receipt": SEALED_R8_V1_RECEIPT,
            "single_trial_y_d100_bacc": float(r8_d["single_trial_fixed_threshold"]["y_d100_delta_px"]["balanced_acc"]),
            "single_trial_nowm_bacc": float(r8_d["single_trial_fixed_threshold"]["y_nowm_delta_px"]["balanced_acc"]),
            "single_trial_nocomp_bacc": float(r8_d["single_trial_fixed_threshold"]["y_nocomp_delta_px"]["balanced_acc"]),
        },
    }


def _run_dms_no_iti_trial(
    net: AdexEphNetwork,
    seed: int,
    sample_tok: str,
    test_tok: str,
    *,
    delay_steps: int = 50,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    base_params: LiteR6Params = EXTRA_UNIFIED_R6_BASE_PARAMS,
    dms_params: DMSParams = EXTRA_R7_PARAMS,
) -> dict[str, Any]:
    """Run single-trial 10-area DMS with zero TrialState.ITI working-memory reset."""
    import jax.numpy as jnp

    sched, meta = build_dms_schedule(
        sample_tok, test_tok, delay_steps=delay_steps, distractor_tok=None, distractor_offset_steps=30, params=dms_params
    )
    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    n_active = meta["n_active"]
    active_dur_s = float(n_active) * dt_ctrl
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)
    max_ctrl_steps = int(round((active_dur_s + acq_margin_s) / dt_ctrl))

    env = FixationBoatEnv(FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
    ))
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=0.02, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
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
    dms = DMSState.zeros(dms_params)
    s_idx = TOK_IDX[sample_tok]

    m_tr = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_tr = np.full(n_active, np.nan, dtype=np.float64)
    dn_tr = np.full(n_active, np.nan, dtype=np.float64)
    pos_tr = np.full((n_active, 2), np.nan, dtype=np.float64)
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

        # Zero TrialState.ITI reset on DMSState!
        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            for ch, drv in enumerate((
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )):
                i_ext[v1_m_masks[ch]] += drv
        if cur_state == TrialState.ACTIVE and cur_active in sched:
            mask = v1_m_masks[TOK_IDX[sched[cur_active]]]
            i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(dms_params.stim_pA)
        if wm_enabled and dms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if dms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(dms_params.g_wm_pA * dms.m_wm[ch])
        if comp_enabled and dms_params.g_choice_pA != 0.0:
            if dms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(dms_params.g_choice_pA * dms.d_match)
            if dms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(dms_params.g_choice_pA * dms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[net.edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(dms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min, 1.0,
        )
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_now, dm_now, dn_now, _ = dms_step(
                dms, r_v1m, dt_ctrl_s=dt_ctrl, params=dms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if not (np.all(np.isfinite(m_now)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_tr[cur_active] = m_now
            dm_tr[cur_active] = dm_now
            dn_tr[cur_active] = dn_now
            pos_tr[cur_active, 0] = ex
            pos_tr[cur_active, 1] = ey
        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = np.zeros(2, dtype=np.float64) if cur_state == TrialState.ITI else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    ton = meta["test_on"]
    ev_len = dms_params.evoked_window_steps
    ch_len = dms_params.choice_window_steps
    other_idx = [i for i in range(4) if i != s_idx]
    if completed:
        m_pre = m_tr[ton - 1]
        wm_sel = float(m_pre[s_idx] - np.max(m_pre[other_idx]))
        d_diff = float(np.nanmax(dn_tr[ton : ton + ev_len]) - np.nanmax(dm_tr[ton : ton + ev_len]))
        delta_px = float(np.nanmean(pos_tr[ton + 2 : ton + ch_len, 0]) - pos_tr[ton - 1, 0])
    else:
        wm_sel = d_diff = delta_px = float("nan")
    return {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "delay_m_wm_sel": wm_sel,
        "test_d_diff": d_diff,
        "delta_px": delta_px,
    }


def _run_gdms_no_iti_trial(
    net: AdexEphNetwork,
    seed: int,
    sample_mix: dict[str, float],
    test_mix: dict[str, float],
    *,
    delay_steps: int = 50,
    distractor_mix: dict[str, float] | None = None,
    distractor_offset_steps: int = 30,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    obs_clear: bool = False,
    base_params: LiteR6Params = EXTRA_UNIFIED_R6_BASE_PARAMS,
    gdms_params: GDMSParams = EXTRA_R8_PARAMS,
    quiet_clear_steps: int = QUIET_CLEAR_STEPS_DEFAULT,
) -> dict[str, Any]:
    """Run single-trial 10-area GDMS with zero TrialState.ITI working-memory reset."""
    import jax.numpy as jnp

    sched, meta = build_gdms_schedule(
        sample_mix, test_mix, delay_steps=delay_steps, distractor_mix=distractor_mix,
        distractor_offset_steps=distractor_offset_steps, params=gdms_params,
    )
    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    n_active = meta["n_active"]
    active_dur_s = float(n_active) * dt_ctrl
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)
    max_ctrl_steps = int(round((active_dur_s + acq_margin_s) / dt_ctrl))

    env = FixationBoatEnv(FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
    ))
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=0.02, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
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
    clear_state = ObsClearState()
    clear_steps: list[int] = []

    m_tr = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_tr = np.full(n_active, np.nan, dtype=np.float64)
    dn_tr = np.full(n_active, np.nan, dtype=np.float64)
    pos_tr = np.full((n_active, 2), np.nan, dtype=np.float64)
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

        # Zero TrialState.ITI reset on GDMSState!
        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            for ch, drv in enumerate((
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )):
                i_ext[v1_m_masks[ch]] += drv
        if cur_state == TrialState.ACTIVE and cur_active in sched:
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
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(gdms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min, 1.0,
        )
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_now, dm_now, dn_now, _ = gdms_step(
                gdms, r_v1m, dt_ctrl_s=dt_ctrl, params=gdms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if obs_clear:
                y_l2 = y_l2_from_r_ctx_f(gdms.r_ctx_f, gdms_params)
                if obs_event_clear_step(gdms, dm_now, dn_now, y_l2, gdms_params, clear_state, quiet_clear_steps=quiet_clear_steps):
                    clear_steps.append(cur_active)
                    m_now = gdms.m_wm.copy()
            if not (np.all(np.isfinite(m_now)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_tr[cur_active] = m_now
            dm_tr[cur_active] = dm_now
            dn_tr[cur_active] = dn_now
            pos_tr[cur_active, 0] = ex
            pos_tr[cur_active, 1] = ey
        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = np.zeros(2, dtype=np.float64) if cur_state == TrialState.ITI else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    ton = meta["test_on"]
    ev_len = gdms_params.evoked_window_steps
    ch_len = gdms_params.choice_window_steps
    if completed:
        cos_r = cosine_retention(m_tr[ton - 1], sample_mix)
        d_diff = float(np.nanmax(dn_tr[ton : ton + ev_len]) - np.nanmax(dm_tr[ton : ton + ev_len]))
        delta_px = float(np.nanmean(pos_tr[ton + 2 : ton + ch_len, 0]) - pos_tr[ton - 1, 0])
    else:
        cos_r = d_diff = delta_px = float("nan")
    return {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "clear_events": int(clear_state.clear_events),
        "clear_steps": clear_steps,
        "delay_cos_ret": cos_r,
        "test_d_diff": d_diff,
        "delta_px": delta_px,
    }


def _run_2trial_gdms(
    net: AdexEphNetwork,
    seed: int,
    t2_test_mix: dict[str, float],
    *,
    obs_clear: bool,
    base_params: LiteR6Params = EXTRA_UNIFIED_R6_BASE_PARAMS,
    gdms_params: GDMSParams = EXTRA_R8_PARAMS,
    gap_steps: int = TWO_TRIAL_GAP_STEPS_DEFAULT,
    quiet_clear_steps: int = QUIET_CLEAR_STEPS_DEFAULT,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run continuous 2-trial back-to-back active-fixation GDMS (T1: C->D, gap, T2: A->A/B)."""
    import jax.numpy as jnp

    dur = int(gdms_params.stim_dur_steps)
    s1_on = int(gdms_params.sample_start_step)
    s1_off = s1_on + dur
    t1_on = s1_off + 50
    t1_off = t1_on + dur
    t1_end = t1_off + int(gdms_params.tail_steps)
    s2_on = t1_end + int(gap_steps)
    s2_off = s2_on + dur
    t2_on = s2_off + 50
    t2_off = t2_on + dur
    n_active = t2_off + int(gdms_params.tail_steps)

    sched: dict[int, dict[str, float]] = {}
    for k in range(dur):
        sched[s1_on + k] = {"C": 1.0}
        sched[t1_on + k] = {"D": 1.0}
        sched[s2_on + k] = {"A": 1.0}
        sched[t2_on + k] = t2_test_mix

    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    active_dur_s = float(n_active) * dt_ctrl
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)
    max_ctrl_steps = int(round((active_dur_s + acq_margin_s) / dt_ctrl))

    env = FixationBoatEnv(FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
    ))
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=0.02, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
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
    clear_state = ObsClearState()
    clear_steps: list[int] = []

    m_tr = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_tr = np.full(n_active, np.nan, dtype=np.float64)
    dn_tr = np.full(n_active, np.nan, dtype=np.float64)
    pos_tr = np.full((n_active, 2), np.nan, dtype=np.float64)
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

        # Zero TrialState.ITI reset and zero membrane reset between Trial 1 and Trial 2!
        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            for ch, drv in enumerate((
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )):
                i_ext[v1_m_masks[ch]] += drv
        if cur_state == TrialState.ACTIVE and cur_active in sched:
            for tok, w in sched[cur_active].items():
                mask = v1_m_masks[TOK_IDX[tok]]
                i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(gdms_params.stim_pA * w)
        if gdms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if gdms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(gdms_params.g_wm_pA * gdms.m_wm[ch])
        if gdms_params.g_choice_pA != 0.0:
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
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(gdms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min, 1.0,
        )
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_now, dm_now, dn_now, _ = gdms_step(gdms, r_v1m, dt_ctrl_s=dt_ctrl, params=gdms_params)
            if obs_clear:
                y_l2 = y_l2_from_r_ctx_f(gdms.r_ctx_f, gdms_params)
                if obs_event_clear_step(gdms, dm_now, dn_now, y_l2, gdms_params, clear_state, quiet_clear_steps=quiet_clear_steps):
                    clear_steps.append(cur_active)
                    m_now = gdms.m_wm.copy()
            if not (np.all(np.isfinite(m_now)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_tr[cur_active] = m_now
            dm_tr[cur_active] = dm_now
            dn_tr[cur_active] = dn_now
            pos_tr[cur_active, 0] = ex
            pos_tr[cur_active, 1] = ey
        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = np.zeros(2, dtype=np.float64) if cur_state == TrialState.ITI else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    ev_len = gdms_params.evoked_window_steps
    ch_len = gdms_params.choice_window_steps
    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "clear_events": int(clear_state.clear_events),
        "clear_steps": clear_steps,
        "t1_end": t1_end,
        "s2_on": s2_on,
        "t2_on": t2_on,
        "n_active": n_active,
        "t1_cos_C": cosine_retention(m_tr[t1_on - 1], {"C": 1.0}) if completed else float("nan"),
        "t1_d_diff": float(np.nanmax(dn_tr[t1_on : t1_on + ev_len]) - np.nanmax(dm_tr[t1_on : t1_on + ev_len])) if completed else float("nan"),
        "t2_cos_A": cosine_retention(m_tr[t2_on - 1], {"A": 1.0}) if completed else float("nan"),
        "t2_cos_C": cosine_retention(m_tr[t2_on - 1], {"C": 1.0}) if completed else float("nan"),
        "t2_d_diff": float(np.nanmax(dn_tr[t2_on : t2_on + ev_len]) - np.nanmax(dm_tr[t2_on : t2_on + ev_len])) if completed else float("nan"),
        "t2_delta_px": float(np.nanmean(pos_tr[t2_on + 2 : t2_on + ch_len, 0]) - pos_tr[t2_on - 1, 0]) if completed else float("nan"),
    }
    if record_trace:
        res["trace"] = {
            "m_wm": m_tr.tolist(),
            "dm": dm_tr.tolist(),
            "dn": dn_tr.tolist(),
            "meta": {"s1_on": s1_on, "t1_on": t1_on, "t1_end": t1_end, "s2_on": s2_on, "t2_on": t2_on, "n_active": n_active},
        }
    return res


def _cont_worker(seed: int) -> dict[str, Any]:
    """Spawn worker executing all U-G7 (no_iti_reset) & U-G8 (2-trial continuity) checks for one seed."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    enable_xla_cache()

    net = build_adexeph_network("extra")
    bp = EXTRA_UNIFIED_R6_BASE_PARAMS
    dp = EXTRA_R7_PARAMS
    gp = EXTRA_R8_PARAMS

    row: dict[str, Any] = {"seed": int(seed), "dms": {}, "gdms": {}, "two_trial": {}, "non_interf": {}}

    # U-G7: Single-trial no_iti_reset DMS
    for nm, st, tt, wm_on, cp_on in [
        ("CC", "C", "C", True, True),
        ("CD", "C", "D", True, True),
        ("NoWM_CC", "C", "C", False, True),
        ("NoWM_CD", "C", "D", False, True),
    ]:
        row["dms"][nm] = _run_dms_no_iti_trial(net, seed, st, tt, wm_enabled=wm_on, comp_enabled=cp_on, base_params=bp, dms_params=dp)

    # U-G7: Single-trial no_iti_reset GDMS
    for nm, sm, tm, wm_on, cp_on in [
        ("C000", {"C": 1.0}, _mix_cd(0.00), True, True),
        ("C025", {"C": 1.0}, _mix_cd(0.25), True, True),
        ("C050", {"C": 1.0}, _mix_cd(0.50), True, True),
        ("C075", {"C": 1.0}, _mix_cd(0.75), True, True),
        ("C100", {"C": 1.0}, _mix_cd(1.00), True, True),
        ("AC_AC", {"A": 0.5, "C": 0.5}, {"A": 0.5, "C": 0.5}, True, True),
        ("AC_BD", {"A": 0.5, "C": 0.5}, {"B": 0.5, "D": 0.5}, True, True),
        ("NoWM_CC", {"C": 1.0}, _mix_cd(0.00), False, True),
        ("NoWM_CD", {"C": 1.0}, _mix_cd(1.00), False, True),
        ("NoComp_CC", {"C": 1.0}, _mix_cd(0.00), True, False),
        ("NoComp_CD", {"C": 1.0}, _mix_cd(1.00), True, False),
    ]:
        row["gdms"][nm] = _run_gdms_no_iti_trial(net, seed, sm, tm, wm_enabled=wm_on, comp_enabled=cp_on, obs_clear=False, base_params=bp, gdms_params=gp)

    # U-G8: 2-trial back-to-back active-fixation Arm A (raw_no_iti) vs Arm B (obs_event_clear)
    rec_tr = int(seed) == UNIFIED_CONT_SEEDS_20[0]
    row["two_trial"]["armA_AA"] = _run_2trial_gdms(net, seed, {"A": 1.0}, obs_clear=False, base_params=bp, gdms_params=gp, record_trace=rec_tr)
    row["two_trial"]["armA_AB"] = _run_2trial_gdms(net, seed, {"B": 1.0}, obs_clear=False, base_params=bp, gdms_params=gp)
    row["two_trial"]["armB_AA"] = _run_2trial_gdms(net, seed, {"A": 1.0}, obs_clear=True, base_params=bp, gdms_params=gp, record_trace=rec_tr)
    row["two_trial"]["armB_AB"] = _run_2trial_gdms(net, seed, {"B": 1.0}, obs_clear=True, base_params=bp, gdms_params=gp)

    # U-G8: Single-trial non-interference & bitwise parity on D=180 and CAC_dist / CAD_dist
    for nm, sm, tm, dl, dm in [
        ("D180_CC", {"C": 1.0}, {"C": 1.0}, 180, None),
        ("D180_CD", {"C": 1.0}, {"D": 1.0}, 180, None),
        ("CAC_dist", {"C": 1.0}, {"C": 1.0}, 70, {"A": 1.0}),
        ("CAD_dist", {"C": 1.0}, {"D": 1.0}, 70, {"A": 1.0}),
    ]:
        ref = run_extra_gdms_trial(net, seed=seed, sample_mix=sm, test_mix=tm, delay_steps=dl, distractor_mix=dm, gdms_params=gp, base_params=bp)
        chk = _run_gdms_no_iti_trial(net, seed, sm, tm, delay_steps=dl, distractor_mix=dm, obs_clear=True, base_params=bp, gdms_params=gp)
        chk["parity_d_diff"] = float(abs(chk["test_d_diff"] - ref["test_d_diff"]))
        chk["parity_delta_px"] = float(abs(chk["delta_px"] - ref["delta_px"]))
        chk["parity_cos_ret"] = float(abs(chk["delay_cos_ret"] - ref["delay_cos_ret"]))
        row["non_interf"][nm] = chk

    return row


def evaluate_continuity_receipt(rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """Compute U-G7 and U-G8 metrics and hard-gate booleans from per-seed continuity rows."""
    by_seed = {int(r["seed"]): r for r in rows}
    ordered = [by_seed[int(s)] for s in seeds if int(s) in by_seed]
    n_expected = len(seeds)

    all_aborts = 0
    all_done = len(ordered) == n_expected
    all_fin = _finite_tree(ordered)
    max_r50 = float("-inf")
    for r in ordered:
        for grp in ("dms", "gdms", "two_trial", "non_interf"):
            for v in r[grp].values():
                all_aborts += int(v["aborts"])
                if not bool(v["completed"]) or not bool(v.get("all_finite", True)):
                    all_done = False
                if grp != "non_interf":
                    rv = float(v.get("max_r_50", float("nan")))
                    if math.isfinite(rv):
                        max_r50 = max(max_r50, rv)

    # U-G7: single-trial fixed-threshold (thr=0.0) under no_iti_reset=True
    dms_bacc = _safe_bacc([r["dms"]["CC"]["delta_px"] for r in ordered], [r["dms"]["CD"]["delta_px"] for r in ordered])
    dms_nowm_bacc = _safe_bacc([r["dms"]["NoWM_CC"]["delta_px"] for r in ordered], [r["dms"]["NoWM_CD"]["delta_px"] for r in ordered])
    gdms_bacc = _safe_bacc([r["gdms"]["C000"]["delta_px"] for r in ordered], [r["gdms"]["C100"]["delta_px"] for r in ordered])
    gdms_nowm_bacc = _safe_bacc([r["gdms"]["NoWM_CC"]["delta_px"] for r in ordered], [r["gdms"]["NoWM_CD"]["delta_px"] for r in ordered])
    gdms_nocomp_bacc = _safe_bacc([r["gdms"]["NoComp_CC"]["delta_px"] for r in ordered], [r["gdms"]["NoComp_CD"]["delta_px"] for r in ordered])

    lams = [0.0, 0.25, 0.50, 0.75, 1.0]
    ckeys = ("C000", "C025", "C050", "C075", "C100")
    d_curve = [_safe_mean([r["gdms"][k]["test_d_diff"] for r in ordered]) for k in ckeys]
    dpx_curve = [_safe_mean([r["gdms"][k]["delta_px"] for r in ordered]) for k in ckeys]
    rho_d = float(_spearman_rank(lams, d_curve)) if all(math.isfinite(v) for v in d_curve) else float("nan")
    rho_dpx = float(_spearman_rank(lams, dpx_curve)) if all(math.isfinite(v) for v in dpx_curve) else float("nan")

    ug7_ok = bool(
        all_done and all_fin and all_aborts == 0
        and dms_bacc["balanced_acc"] >= 0.70
        and gdms_bacc["balanced_acc"] >= 0.70
        and dms_nowm_bacc["balanced_acc"] <= 0.60
        and gdms_nowm_bacc["balanced_acc"] <= 0.60
        and gdms_nocomp_bacc["balanced_acc"] <= 0.60
        and rho_d >= 0.90
        and rho_dpx >= 0.90
    )

    # U-G8: 2-trial Arm A vs Arm B + single-trial non-interference parity
    armA_clr = sum(int(r["two_trial"]["armA_AA"]["clear_events"] + r["two_trial"]["armA_AB"]["clear_events"]) for r in ordered)
    armB_aa_clr1 = sum(1 for r in ordered if int(r["two_trial"]["armB_AA"]["clear_events"]) == 1)
    armB_ab_clr1 = sum(1 for r in ordered if int(r["two_trial"]["armB_AB"]["clear_events"]) == 1)
    non_interf_clr = {
        nm: sum(1 for r in ordered if int(r["non_interf"][nm]["clear_events"]) > 0)
        for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
    }
    non_interf_max_parity = {
        nm: _nan_max([
            _nan_max([
                float(r["non_interf"][nm]["parity_d_diff"]),
                float(r["non_interf"][nm]["parity_delta_px"]),
                float(r["non_interf"][nm]["parity_cos_ret"]),
            ])
            for r in ordered
        ])
        for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
    }

    armA_cosA = [r["two_trial"]["armA_AA"]["t2_cos_A"] for r in ordered]
    armA_cosC = [r["two_trial"]["armA_AA"]["t2_cos_C"] for r in ordered]
    armB_cosA = [r["two_trial"]["armB_AA"]["t2_cos_A"] for r in ordered]
    armB_cosC = [r["two_trial"]["armB_AA"]["t2_cos_C"] for r in ordered]

    armA_d_aa = [r["two_trial"]["armA_AA"]["t2_d_diff"] for r in ordered]
    armA_d_ab = [r["two_trial"]["armA_AB"]["t2_d_diff"] for r in ordered]
    armB_d_aa = [r["two_trial"]["armB_AA"]["t2_d_diff"] for r in ordered]
    armB_d_ab = [r["two_trial"]["armB_AB"]["t2_d_diff"] for r in ordered]

    armA_dpx_aa = [r["two_trial"]["armA_AA"]["t2_delta_px"] for r in ordered]
    armA_dpx_ab = [r["two_trial"]["armA_AB"]["t2_delta_px"] for r in ordered]
    armB_dpx_aa = [r["two_trial"]["armB_AA"]["t2_delta_px"] for r in ordered]
    armB_dpx_ab = [r["two_trial"]["armB_AB"]["t2_delta_px"] for r in ordered]

    armB_t2_bacc = _safe_bacc(armB_dpx_aa, armB_dpx_ab)
    armA_t2_bacc = _safe_bacc(armA_dpx_aa, armA_dpx_ab)

    c_armB_d = _pair_contrast(armB_d_ab, armB_d_aa)
    c_armA_d = _pair_contrast(armA_d_ab, armA_d_aa)
    c_armB_dpx = _pair_contrast(armB_dpx_ab, armB_dpx_aa)
    c_rescue_cosA = _pair_contrast(armB_cosA, armA_cosA)
    c_rescue_d = _pair_contrast(
        [b - a for a, b in zip(armB_d_aa, armB_d_ab)],
        [b - a for a, b in zip(armA_d_aa, armA_d_ab)],
    )

    armB_aa_timing_ok = sum(
        1 for r in ordered
        if len(r["two_trial"]["armB_AA"]["clear_steps"]) == 1
        and r["two_trial"]["armB_AA"]["t1_end"] - 28 <= r["two_trial"]["armB_AA"]["clear_steps"][0] < r["two_trial"]["armB_AA"]["s2_on"]
    ) if ordered and all("t1_end" in r["two_trial"]["armB_AA"] for r in ordered) else 0
    armB_ab_timing_ok = sum(
        1 for r in ordered
        if len(r["two_trial"]["armB_AB"]["clear_steps"]) == 1
        and r["two_trial"]["armB_AB"]["t1_end"] - 28 <= r["two_trial"]["armB_AB"]["clear_steps"][0] < r["two_trial"]["armB_AB"]["s2_on"]
    ) if ordered and all("t1_end" in r["two_trial"]["armB_AB"] for r in ordered) else 0

    ug8_ok = bool(
        all_done and all_fin and all_aborts == 0
        and armA_clr == 0
        and armB_aa_clr1 >= 19
        and armB_ab_clr1 >= 19
        and all(v == 0 for v in non_interf_clr.values())
        and all(math.isfinite(v) and v == 0.0 for v in non_interf_max_parity.values())
        and _safe_mean(armB_cosA) >= 0.90
        and c_armB_d["mean"] > 0.0 and c_armB_d["p_sf_two_sided"] < 0.001
        and c_armB_dpx["mean"] > 0.0 and c_armB_dpx["p_sf_two_sided"] < 0.01
        and armB_t2_bacc["balanced_acc"] >= 0.70
        and c_rescue_cosA["mean"] > 0.0 and c_rescue_cosA["p_sf_two_sided"] < 0.001
        and c_rescue_d["mean"] > 0.0 and c_rescue_d["p_sf_two_sided"] < 0.001
    )

    return {
        "n_seeds": len(ordered),
        "all_done": all_done,
        "all_finite": all_fin,
        "total_aborts": int(all_aborts),
        "max_r_50": float(max_r50) if math.isfinite(max_r50) else float("nan"),
        "u_g7_single_trial_no_iti": {
            "passed": ug7_ok,
            "dms_y_d100_delta_px": dms_bacc,
            "dms_y_nowm_delta_px": dms_nowm_bacc,
            "gdms_y_d100_delta_px": gdms_bacc,
            "gdms_y_nowm_delta_px": gdms_nowm_bacc,
            "gdms_y_nocomp_delta_px": gdms_nocomp_bacc,
            "gdms_psych_d_diff": d_curve,
            "gdms_psych_delta_px": dpx_curve,
            "gdms_spearman_rho_d": rho_d,
            "gdms_spearman_rho_dpx": rho_dpx,
            "dms_wm_sel_mean": _safe_mean([0.5 * (r["dms"]["CC"]["delay_m_wm_sel"] + r["dms"]["CD"]["delay_m_wm_sel"]) for r in ordered]),
            "gdms_cos_y_mean": _safe_mean([0.5 * (r["gdms"]["C000"]["delay_cos_ret"] + r["gdms"]["C100"]["delay_cos_ret"]) for r in ordered]),
            "gdms_cos_ac_mean": _safe_mean([r["gdms"]["AC_AC"]["delay_cos_ret"] for r in ordered]),
            "gdms_diag_d_diff_mean": _safe_mean([r["gdms"]["AC_BD"]["test_d_diff"] - r["gdms"]["AC_AC"]["test_d_diff"] for r in ordered]),
        },
        "u_g8_multitrial_continuity": {
            "passed": ug8_ok,
            "gap_steps": TWO_TRIAL_GAP_STEPS_DEFAULT,
            "quiet_clear_steps": QUIET_CLEAR_STEPS_DEFAULT,
            "comp_clear_thr": float(EXTRA_R8_PARAMS.y_hi),
            "comp_dwell_steps": int(EXTRA_R8_PARAMS.dwell_steps),
            "armA_total_clear_events": int(armA_clr),
            "armB_aa_exact_one_clear_n": int(armB_aa_clr1),
            "armB_ab_exact_one_clear_n": int(armB_ab_clr1),
            "armB_aa_gap_timing_n": int(armB_aa_timing_ok),
            "armB_ab_gap_timing_n": int(armB_ab_timing_ok),
            "non_interference_false_clear_counts": non_interf_clr,
            "non_interference_max_parity_abs_diff": non_interf_max_parity,
            "armA_t2_cos_A_mean": _safe_mean(armA_cosA),
            "armA_t2_cos_C_mean": _safe_mean(armA_cosC),
            "armB_t2_cos_A_mean": _safe_mean(armB_cosA),
            "armB_t2_cos_C_mean": _safe_mean(armB_cosC),
            "armA_t2_d_diff_ab_minus_aa": c_armA_d,
            "armB_t2_d_diff_ab_minus_aa": c_armB_d,
            "armB_t2_delta_px_ab_minus_aa": c_armB_dpx,
            "armA_t2_single_trial_bacc": armA_t2_bacc,
            "armB_t2_single_trial_bacc": armB_t2_bacc,
            "rescue_cos_A_armB_minus_armA": c_rescue_cosA,
            "rescue_d_sep_armB_minus_armA": c_rescue_d,
        },
    }


def _plot_unified_atlas(receipt: dict[str, Any], out_path: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.2))
    fig.suptitle(
        f"Extra Unified theta* Atlas (10 Areas, N=450, kp=320, mg=0.24, kd=70, g_wm=45) — "
        f"All Gates: {sum(receipt['gates'].values())}/{len(receipt['gates'])}",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    # Panel A: R1 Fixation error
    ax = axes[0, 0]
    r1_m = receipt["rungs"]["R1"]["summary"]
    ax.bar(["Mean err", "Final r"], [r1_m["mean_active_error"], r1_m["final_radius"]], color=[OI_BLUE, OI_SKY], width=0.55)
    ax.axhline(0.50, color=OI_VERMILION, ls="--", lw=1.0, label="gate 0.50")
    ax.set_ylabel("Radius (deg)")
    ax.set_title(f"R1 Fixation (n=10, {'PASS' if receipt['gates']['U-G1_r1_unified_theta'] else 'FAIL'})", fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False)

    # Panel B: R2 Flash latency
    ax = axes[0, 1]
    r2_t20 = receipt["rungs"]["R2"]["summary"]["t20_by_area_ms"]
    areas = list(r2_t20.keys())
    ax.plot(range(len(areas)), [r2_t20[a] for a in areas], marker="o", color=OI_BLUE, lw=1.8)
    ax.set_xticks(range(len(areas)))
    ax.set_xticklabels(areas, rotation=45, fontsize=7.0)
    ax.set_ylabel("t20 latency (ms)")
    ax.set_title(f"R2 Flash (n=10, {'PASS' if receipt['gates']['U-G2_r2_unified_theta'] else 'FAIL'})", fontweight="bold")

    # Panel C: R3 Habituation min/max across 10 areas
    ax = axes[0, 2]
    r3_s = receipt["rungs"]["R3"]["summary"]
    ax.bar(["h_drop min", "h_drop max", "rec min", "rec max"], [r3_s["hdrop_min"], r3_s["hdrop_max"], r3_s["rec_min"], r3_s["rec_max"]], color=[OI_BLUE, OI_SKY, OI_GREEN, OI_ORANGE], width=0.6)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_ylabel("Delta rate (Hz)")
    ax.set_title(f"R3 Habituation (n=20, {'PASS' if receipt['gates']['U-G3_r3_unified_theta'] else 'FAIL'})", fontweight="bold")

    # Panel D: R4 GLO
    ax = axes[0, 3]
    r4_s = receipt["rungs"]["R4"]["summary"]
    ax.bar(["V1 LO", "PFC GO", "H x O"], [r4_s["v1_lo"], r4_s["pfc_go"], r4_s["hxo"]], color=[OI_BLUE, OI_VERMILION, OI_ORANGE], width=0.55)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("Delta rate (Hz)")
    ax.set_title(f"R4 GLO (n=20, {'PASS' if receipt['gates']['U-G4_r4_unified_theta'] else 'FAIL'})", fontweight="bold")

    # Panel E: R5 OGLO + AAA__std boundary
    ax = axes[1, 0]
    r5_s = receipt["rungs"]["R5"]["summary"]
    ax.bar(["AO-NS", "BO-NS", "AO-AAA_*", "id_flip/5"], [r5_s["ao_ns"], r5_s["bo_ns"], r5_s["ao_minus_aaa_std"], r5_s["id_flip"] / 5.0], color=[OI_BLUE, OI_SKY, OI_ORANGE, OI_GREEN], width=0.6)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_ylabel("Delta rate (Hz; id_flip / 5)")
    ax.set_title(f"R5 OGLO & AAA_* (n=20, {'PASS' if receipt['gates']['U-G5_r5_unified_theta'] else 'FAIL'})", fontweight="bold")

    # Panel F: R6 FourGLO sealed carryover
    ax = axes[1, 1]
    r6_s = receipt["rungs"]["R6_sealed_v2"]["summary"]
    ax.bar(["LO", "sSTD abl", "Rep GO", "Nov GO"], [r6_s["expch_lo"], r6_s["expch_sstd_abl"], r6_s["rep_go"], r6_s["nov_go"]], color=[OI_BLUE, OI_SKY, OI_VERMILION, OI_ORANGE], width=0.6)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_ylabel("Delta rate (Hz)")
    ax.set_title(f"R6v2 Carryover (n=60, {'PASS' if receipt['gates']['U-G6_r6_r7_r8_exact_carryover_sha256'] else 'FAIL'})", fontweight="bold")

    # Panel G: U-G7 single-trial fixed-threshold bacc (thr=0.0)
    ax = axes[1, 2]
    g7 = receipt["continuity"]["u_g7_single_trial_no_iti"]
    b_labels = ["DMS\nnoITI", "GDMS\nnoITI", "DMS\nNoWM", "GDMS\nNoWM", "GDMS\nNoCmp"]
    b_vals = [
        g7["dms_y_d100_delta_px"]["balanced_acc"],
        g7["gdms_y_d100_delta_px"]["balanced_acc"],
        g7["dms_y_nowm_delta_px"]["balanced_acc"],
        g7["gdms_y_nowm_delta_px"]["balanced_acc"],
        g7["gdms_y_nocomp_delta_px"]["balanced_acc"],
    ]
    ax.bar(range(5), b_vals, color=[OI_BLUE, OI_SKY, "#999999", "#999999", "#999999"], width=0.62)
    ax.axhline(0.70, color=OI_GREEN, ls="--", lw=1.0, label="gate >=0.70")
    ax.axhline(0.60, color=OI_VERMILION, ls=":", lw=1.0, label="null <=0.60")
    ax.set_xticks(range(5))
    ax.set_xticklabels(b_labels, fontsize=6.8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Balanced accuracy (thr=0.0)")
    ax.set_title(f"U-G7 Single-Trial (n=20, {'PASS' if g7['passed'] else 'FAIL'})", fontweight="bold")
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center")

    # Panel H: Gate scorecard text box (shortened labels to avoid horizontal clipping)
    ax = axes[1, 3]
    ax.axis("off")
    short_names = {
        "U-G1_r1_unified_theta": "U-G1 R1 unified",
        "U-G2_r2_unified_theta": "U-G2 R2 unified",
        "U-G3_r3_unified_theta": "U-G3 R3 unified",
        "U-G4_r4_unified_theta": "U-G4 R4 unified",
        "U-G5_r5_unified_theta": "U-G5 R5 unified",
        "U-G6_r6_r7_r8_exact_carryover_sha256": "U-G6 R6-R8 SHA256",
        "U-G7_single_trial_bacc": "U-G7 st_bacc noITI",
        "U-G8_multitrial_continuity": "U-G8 2-trial cont.",
    }
    lines = ["U-G1..U-G8 Gate Scorecard:"]
    for k, v in receipt["gates"].items():
        lines.append(f" [{'PASS' if v else 'FAIL'}] {short_names.get(k, k)}")
    lines.append("")
    lines.append(f"R5 AO-AAA_* : {r5_s['ao_minus_aaa_std']:+.3f} Hz")
    lines.append(f"R5 p_sf     : {r5_s['ao_minus_aaa_std_psf']:.4g}")
    lines.append(f"Cont aborts : {receipt['continuity']['total_aborts']}")
    ax.text(0.02, 0.94, "\n".join(lines), va="top", ha="left", fontsize=7.3, family="monospace",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#cccccc"))
    ax.set_title("Consolidation Status", fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return _rel_fig_path(out_path)


def _plot_unified_continuity(receipt: dict[str, Any], demo_traces: dict[str, Any] | None, out_path: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    g8 = receipt["continuity"]["u_g8_multitrial_continuity"]
    fig.suptitle(
        f"U-G8 Continuous 2-Trial Back-to-Back GDMS (n={receipt['continuity']['n_seeds']}, gap=1400 ms, "
        f"zero TrialState.ITI reset) — {'PASS' if g8['passed'] else 'FAIL'}",
        fontsize=10.8, fontweight="bold", y=0.98,
    )

    # Panel A: Example m_wm traces for Arm A vs Arm B (seed 17631, AA)
    ax = axes[0]
    if demo_traces and "armA_AA" in demo_traces and "armB_AA" in demo_traces:
        ta = demo_traces["armA_AA"]
        tb = demo_traces["armB_AA"]
        t_s = np.arange(len(ta["m_wm"])) * 0.02
        ma = np.asarray(ta["m_wm"], dtype=np.float64)
        mb = np.asarray(tb["m_wm"], dtype=np.float64)
        ax.plot(t_s, ma[:, 2], color=OI_VERMILION, ls="--", lw=1.3, label="Arm A: m_C (locked)")
        ax.plot(t_s, ma[:, 0], color=OI_ORANGE, ls="--", lw=1.2, label="Arm A: m_A")
        ax.plot(t_s, mb[:, 2], color=OI_BLUE, lw=1.5, label="Arm B: m_C (cleared)")
        ax.plot(t_s, mb[:, 0], color=OI_GREEN, lw=1.5, label="Arm B: m_A (encoded)")
        meta = tb["meta"]
        ax.axvspan(meta["t1_end"] * 0.02, meta["s2_on"] * 0.02, color="#e8e8e8", alpha=0.8, label="1400 ms gap")
    ax.set_xlabel("Active time (s)")
    ax.set_ylabel("WM buffer m_wm")
    ax.set_ylim(-0.05, 1.25)
    ax.set_title(f"A. Back-to-Back WM Trace (seed {UNIFIED_CONT_SEEDS_20[0]})", fontweight="bold")
    ax.legend(fontsize=6.4, frameon=True, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    # Panel B: Trial-2 cosine retention
    ax = axes[1]
    labels = ["Arm A\ncos(A)", "Arm A\ncos(C)", "Arm B\ncos(A)", "Arm B\ncos(C)"]
    vals = [g8["armA_t2_cos_A_mean"], g8["armA_t2_cos_C_mean"], g8["armB_t2_cos_A_mean"], g8["armB_t2_cos_C_mean"]]
    ax.bar(range(4), vals, color=[OI_ORANGE, OI_VERMILION, OI_GREEN, OI_BLUE], width=0.58)
    ax.axhline(0.90, color=OI_GREEN, ls="--", lw=1.0, label="gate >=0.90")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean cosine similarity")
    ax.set_title("B. Trial-2 Proactive Interference vs Clear", fontweight="bold")
    ax.legend(fontsize=7.2, frameon=False)

    # Panel C: Trial-2 discrimination & bacc
    ax = axes[2]
    c_vals = [
        g8["armA_t2_d_diff_ab_minus_aa"]["mean"],
        g8["armB_t2_d_diff_ab_minus_aa"]["mean"],
        g8["armA_t2_single_trial_bacc"]["balanced_acc"],
        g8["armB_t2_single_trial_bacc"]["balanced_acc"],
    ]
    ax.bar(
        ["Arm A\nAB-AA d", "Arm B\nAB-AA d", "Arm A\nT2 bacc", "Arm B\nT2 bacc"],
        c_vals,
        color=[OI_VERMILION, OI_BLUE, OI_ORANGE, OI_GREEN],
        width=0.58,
    )
    ax.axhline(0.0, color="k", lw=0.7)
    ax.axhline(0.70, color=OI_GREEN, ls="--", lw=1.0, label="bacc >=0.70")
    finite_c = [v for v in c_vals if math.isfinite(v)]
    y_lo = min(-0.05, (min(finite_c) - 0.12) if finite_c else -0.05)
    y_hi = max(1.15, (max(finite_c) + 0.22) if finite_c else 1.15)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel("Comparator d_diff / Balanced acc.")
    ax.set_title("C. Trial-2 Separation & Choice Accuracy", fontweight="bold")
    ax.legend(fontsize=7.2, frameon=False)

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return _rel_fig_path(out_path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_extra_unified_qualification(
    *,
    stage_dir: Path,
    out_json: Path = DEFAULT_OUT_JSON,
    fig_dir: Path = DEFAULT_FIG_DIR,
    owner_authorized_extra_unified: bool = False,
    max_workers: int = 8,
    stages: tuple[str, ...] = ALL_STAGES,
    parent_commit: str = "30fd400a",
) -> dict[str, Any]:
    """Execute frozen EXTRA_UNIFIED_V1 qualification across all 8 rungs (stage-checkpointed)."""
    if not owner_authorized_extra_unified:
        raise PermissionError("Extra unified qualification requires owner_authorized_extra_unified=True")

    assert_unified_param_identity()
    seed_blocks = validate_unified_seed_blocks()
    cache_info = enable_xla_cache()
    t_all = time.perf_counter()

    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    sfig_dir = stage_dir / "figs"
    sfig_dir.mkdir(parents=True, exist_ok=True)

    if "r1" in stages:
        r1_out = stage_dir / "u_r1.json"
        if not r1_out.exists():
            print("[EXTRA_UNIFIED_V1] Stage r1 start", flush=True)
            run_extra_r1_qualification(
                seeds=seed_blocks["r1"],
                params=EXTRA_UNIFIED_R1_PARAMS,
                fig_dir=sfig_dir,
                out_json=r1_out,
                owner_authorized_extra_r1=True,
                parent_commit=parent_commit,
                fig_prefix="extra_unified_r1",
                schema="techtree_extra_unified_r1_v1",
                label_prefix="Extra Unified R1",
            )
            print("[EXTRA_UNIFIED_V1] Stage r1 done", flush=True)

    if "r2" in stages:
        r2_out = stage_dir / "u_r2.json"
        if not r2_out.exists():
            print("[EXTRA_UNIFIED_V1] Stage r2 start", flush=True)
            run_extra_r2_qualification(
                seeds=seed_blocks["r2"],
                params=EXTRA_UNIFIED_R2_PARAMS,
                fig_dir=sfig_dir,
                out_json=r2_out,
                owner_authorized_extra_r2=True,
                parent_commit=parent_commit,
                fig_prefix="extra_unified_r2",
                schema="techtree_extra_unified_r2_v1",
                label_prefix="Extra Unified R2",
            )
            print("[EXTRA_UNIFIED_V1] Stage r2 done", flush=True)

    if "r3" in stages:
        r3_out = stage_dir / "u_r3.json"
        if not r3_out.exists():
            print("[EXTRA_UNIFIED_V1] Stage r3 start", flush=True)
            run_extra_r3_qualification(
                seeds=seed_blocks["r3"],
                params=EXTRA_UNIFIED_R3_PARAMS,
                fig_dir=sfig_dir,
                out_json=r3_out,
                owner_authorized_extra_r3=True,
                max_workers=int(max_workers),
                parent_commit=parent_commit,
                fig_prefix="extra_unified_r3",
                schema_version="unified_v1",
            )
            print("[EXTRA_UNIFIED_V1] Stage r3 done", flush=True)

    if "r4" in stages:
        r4_out = stage_dir / "u_r4.json"
        if not r4_out.exists():
            print("[EXTRA_UNIFIED_V1] Stage r4 start", flush=True)
            run_extra_r4_qualification(
                seeds=seed_blocks["r4"],
                params=EXTRA_UNIFIED_R4_PARAMS,
                fig_dir=sfig_dir,
                out_json=r4_out,
                owner_authorized_extra_r4=True,
                max_workers=int(max_workers),
                fig_prefix="extra_unified_r4",
                parent_commit=parent_commit,
                e_lag_steps=EXTRA_R4_E_LAG_STEPS,
                ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
                schema_version="unified_v1",
            )
            print("[EXTRA_UNIFIED_V1] Stage r4 done", flush=True)

    if "r5" in stages:
        r5_out = stage_dir / "u_r5.json"
        if not r5_out.exists():
            print("[EXTRA_UNIFIED_V1] Stage r5 start", flush=True)
            run_extra_r5_qualification(
                seeds=seed_blocks["r5"],
                params=EXTRA_UNIFIED_R5_PARAMS,
                fig_dir=sfig_dir,
                out_json=r5_out,
                owner_authorized_extra_r5=True,
                max_workers=int(max_workers),
                fig_prefix="extra_unified_r5",
                parent_commit=parent_commit,
                schema_name="techtree_extra_unified_r5_v1",
            )
            print("[EXTRA_UNIFIED_V1] Stage r5 done", flush=True)

    if "continuity" in stages:
        cont_jsonl = stage_dir / "u_continuity.rows.jsonl"
        rows: list[dict[str, Any]] = []
        done_seeds: set[int] = set()
        if cont_jsonl.exists():
            for line in cont_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                sv = int(obj["seed"])
                if sv not in done_seeds:
                    done_seeds.add(sv)
                    rows.append(obj)
        pending = [s for s in seed_blocks["continuity"] if s not in done_seeds]
        print(f"[EXTRA_UNIFIED_V1] Stage continuity: {len(rows)}/{len(seed_blocks['continuity'])} cached, running {len(pending)}", flush=True)
        if pending:
            ctx = multiprocessing.get_context("spawn")
            with cont_jsonl.open("a", encoding="utf-8") as fout:
                with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
                    fut_map = {ex.submit(_cont_worker, s): s for s in pending}
                    for fut in concurrent.futures.as_completed(fut_map):
                        r = fut.result()
                        rows.append(r)
                        fout.write(json.dumps(r) + "\n")
                        fout.flush()
                        print(f"[EXTRA_UNIFIED_V1] continuity DONE [{len(rows)}/{len(seed_blocks['continuity'])}] seed={r['seed']}", flush=True)

    if "aggregate" not in stages:
        return {"status": "partial_stages_complete", "stages": list(stages)}

    # Load stage outputs + sealed R6 v2 / R7 v1 / R8 v1 receipts
    r1 = _load_json(stage_dir / "u_r1.json")
    r2 = _load_json(stage_dir / "u_r2.json")
    r3 = _load_json(stage_dir / "u_r3.json")
    r4 = _load_json(stage_dir / "u_r4.json")
    r5 = _load_json(stage_dir / "u_r5.json")
    cont_raw = [json.loads(ln) for ln in (stage_dir / "u_continuity.rows.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cont_by_seed: dict[int, dict[str, Any]] = {}
    for cr in cont_raw:
        cont_by_seed.setdefault(int(cr["seed"]), cr)
    cont_rows = [cont_by_seed[s] for s in sorted(cont_by_seed)]
    cont_eval = evaluate_continuity_receipt(cont_rows, seed_blocks["continuity"])

    demo_traces = None
    for cr in cont_rows:
        if int(cr["seed"]) == UNIFIED_CONT_SEEDS_20[0] and "trace" in cr["two_trial"]["armA_AA"]:
            demo_traces = {
                "armA_AA": cr["two_trial"]["armA_AA"]["trace"],
                "armB_AA": cr["two_trial"]["armB_AA"]["trace"],
            }
            break

    sealed_checks: dict[str, Any] = {}
    for rel_p, expected_sha in SEALED_RECEIPT_SHA256.items():
        p = Path(rel_p)
        actual_sha = _sha256_file(p)
        data = _load_json(p)
        params_match = (
            float(data["r1_kp_sens_pA"]) == 320.0
            and float(data["r1_motor_gain"]) == 0.24
            and float(data["r1_kd_sens_pA"]) == 70.0
            and float(data["r4_acq_margin_s"]) == 14.0
            and bool(data["passed"]) is True
        )
        sealed_checks[rel_p] = {
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "sha256_match": actual_sha == expected_sha,
            "theta_match_and_passed": params_match,
            "data": data,
        }

    r6_d = sealed_checks[SEALED_R6_V2_RECEIPT]["data"]
    r7_d = sealed_checks[SEALED_R7_V1_RECEIPT]["data"]
    r8_d = sealed_checks[SEALED_R8_V1_RECEIPT]["data"]

    sealed_r7_bacc = float(r7_d["single_trial_fixed_threshold"]["y_d100_delta_px"]["balanced_acc"])
    sealed_r7_nowm = float(r7_d["single_trial_fixed_threshold"]["y_nowm_delta_px"]["balanced_acc"])
    sealed_r7_nocmp = float(r7_d["single_trial_fixed_threshold"]["y_nocomp_delta_px"]["balanced_acc"])
    sealed_r8_bacc = float(r8_d["single_trial_fixed_threshold"]["y_d100_delta_px"]["balanced_acc"])
    sealed_r8_nowm = float(r8_d["single_trial_fixed_threshold"]["y_nowm_delta_px"]["balanced_acc"])
    sealed_r8_nocmp = float(r8_d["single_trial_fixed_threshold"]["y_nocomp_delta_px"]["balanced_acc"])

    ug6_ok = all(v["sha256_match"] and v["theta_match_and_passed"] for v in sealed_checks.values())
    ug7_sealed_ok = (
        sealed_r7_bacc >= 0.70 and sealed_r8_bacc >= 0.70
        and sealed_r7_nowm <= 0.60 and sealed_r7_nocmp <= 0.60
        and sealed_r8_nowm <= 0.60 and sealed_r8_nocmp <= 0.60
    )
    ug7_ok = bool(cont_eval["u_g7_single_trial_no_iti"]["passed"] and ug7_sealed_ok)
    ug8_ok = bool(cont_eval["u_g8_multitrial_continuity"]["passed"])

    gates = {
        "U-G1_r1_unified_theta": bool(r1.get("passed") is True),
        "U-G2_r2_unified_theta": bool(r2.get("passed") is True),
        "U-G3_r3_unified_theta": bool(r3.get("passed") is True),
        "U-G4_r4_unified_theta": bool(r4.get("passed") is True),
        "U-G5_r5_unified_theta": bool(r5.get("passed") is True),
        "U-G6_r6_r7_r8_exact_carryover_sha256": bool(ug6_ok),
        "U-G7_single_trial_bacc": bool(ug7_ok),
        "U-G8_multitrial_continuity": bool(ug8_ok),
    }

    # Extract normalized rung summaries verified against real Extra receipt schemas
    rungs = extract_rung_summaries(r1, r2, r3, r4, r5, r6_d, r7_d, r8_d)
    rungs["R6_sealed_v2"]["sha256_match"] = sealed_checks[SEALED_R6_V2_RECEIPT]["sha256_match"]
    rungs["R6_sealed_v2"]["theta_match_and_passed"] = sealed_checks[SEALED_R6_V2_RECEIPT]["theta_match_and_passed"]
    rungs["R7_sealed_v1"]["sha256_match"] = sealed_checks[SEALED_R7_V1_RECEIPT]["sha256_match"]
    rungs["R7_sealed_v1"]["theta_match_and_passed"] = sealed_checks[SEALED_R7_V1_RECEIPT]["theta_match_and_passed"]
    rungs["R8_sealed_v1"]["sha256_match"] = sealed_checks[SEALED_R8_V1_RECEIPT]["sha256_match"]
    rungs["R8_sealed_v1"]["theta_match_and_passed"] = sealed_checks[SEALED_R8_V1_RECEIPT]["theta_match_and_passed"]

    import jax
    import jaxfne

    receipt: dict[str, Any] = {
        "schema_version": "techtree_extra_unified_v1",
        "tier": "extra",
        "author": "HN",
        "parent_commit": parent_commit,
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": "cpu",
        "xla_cache_enabled": bool(cache_info.get("enabled", False)),
        "empirical_omission_data_accessed": False,
        "theta_star": {
            "kp_sens_pA": 320.0,
            "motor_gain": 0.24,
            "kd_sens_pA": 70.0,
            "acq_margin_s": 14.0,
            "max_total_s": 30.6,
            "g_wm_pA": 45.0,
            "g_choice_pA": 160.0,
            "r3_flash_pA": 250.0,
            "r4_e_lag_steps": int(EXTRA_R4_E_LAG_STEPS),
            "r5_kappa_osc": float(EXTRA_UNIFIED_R5_PARAMS.kappa_osc),
            "r5_om_lag": int(EXTRA_UNIFIED_R5_PARAMS.om_lag_steps),
            "r5_om_win_offset_steps": int(EXTRA_UNIFIED_R5_PARAMS.om_win_offset_steps),
            "r5_w_conc_thr": float(EXTRA_UNIFIED_R5_PARAMS.w_conc_thr),
            "obs_clear_comp_thr": float(EXTRA_R8_PARAMS.y_hi),
            "obs_clear_comp_dwell_steps": int(EXTRA_R8_PARAMS.dwell_steps),
            "obs_clear_quiet_steps": QUIET_CLEAR_STEPS_DEFAULT,
        },
        "seed_blocks": seed_blocks,
        "elapsed_s": float(time.perf_counter() - t_all),
        "rungs": rungs,
        "continuity": cont_eval,
        "sealed_receipt_checks": {k: {kk: vv for kk, vv in v.items() if kk != "data"} for k, v in sealed_checks.items()},
        "gates": gates,
        "passed": all(gates.values()),
    }

    fig_dir = Path(fig_dir)
    atlas_rel = _plot_unified_atlas(receipt, fig_dir / "extra_unified_v1_atlas.png")
    cont_rel = _plot_unified_continuity(receipt, demo_traces, fig_dir / "extra_unified_v1_continuity.png")
    receipt["visualization"] = {
        "atlas": atlas_rel,
        "continuity": cont_rel,
    }
    receipt["all_finite"] = _finite_tree(receipt)

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not receipt["all_finite"]) + "\n", encoding="utf-8")
    print(f"[EXTRA_UNIFIED_V1] DONE passed={receipt['passed']} gates={sum(gates.values())}/{len(gates)} saved={out_json}", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Run frozen EXTRA_UNIFIED_V1 qualification.")
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stages", type=str, default=",".join(ALL_STAGES))
    ap.add_argument("--owner-authorized-extra-unified", action="store_true")
    args = ap.parse_args()
    st = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    receipt = run_extra_unified_qualification(
        stage_dir=args.stage_dir,
        out_json=args.out_json,
        fig_dir=args.fig_dir,
        owner_authorized_extra_unified=bool(args.owner_authorized_extra_unified),
        max_workers=int(args.workers),
        stages=st,
    )
    return 0 if receipt.get("passed", False) or receipt.get("status") == "partial_stages_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
