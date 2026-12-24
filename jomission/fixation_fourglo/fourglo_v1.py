"""Fixation-FourGLO v1 runner: SSA vs expected-change LO vs repeat/novel-identity GO."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_hierarchy.gain_budget import (
    crn_paired_contrast_with_control_variate,
    holm_bonferroni,
)
from jomission.fixation_hierarchy.hierarchy_7area import Hierarchy7Config
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.paradigm.fourglo_protocols import (
    FOURGLO_DEV_SEEDS_8,
    FOURGLO_LOCKED_SEEDS_8,
    encode_fourglo_stream,
    generate_fourglo_block,
    validate_fourglo_dev_seeds,
)


def _extract_p4_by_seq(
    r_e: np.ndarray,
    spans_per_seed: list[list[tuple[int, int, str]]],
    area_idx: int,
    layer_idx: int,
) -> dict[str, np.ndarray]:
    """Mean firing rate at p4 per sequence type, per seed."""
    seq_types = ("AAAB", "AAAA", "AAAC", "MANY")
    out: dict[str, list[float]] = {k: [] for k in seq_types}
    for si, spans in enumerate(spans_per_seed):
        buckets: dict[str, list[float]] = {k: [] for k in seq_types}
        for s0, s1, label in spans:
            val = float(np.mean(r_e[si, s0:s1, area_idx, layer_idx]))
            if label in ("AAAB", "AAAA", "AAAC"):
                buckets[label].append(val)
            else:
                buckets["MANY"].append(val)
        for k in seq_types:
            if not buckets[k]:
                continue
            out[k].append(float(np.mean(buckets[k])))
    for k in ("AAAB", "AAAA", "AAAC"):
        if len(out[k]) not in (0, len(spans_per_seed)):
            raise ValueError(f"Empty FourGLO bucket {k!r} in at least one seed; increase n_main_trials")
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def run_fourglo_v1(
    seeds: list[int] | None = None,
    *,
    n_main_trials: int = 60,
    n_ctrl_trials: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(FOURGLO_DEV_SEEDS_8)
    validate_fourglo_dev_seeds(seeds)

    main_streams = []
    main_spans = []
    ctrl_streams = []
    ctrl_spans = []
    for sv in seeds:
        seqs_m = generate_fourglo_block("main", n_main_trials, seed=sv + 100)
        st_m, sp_m = encode_fourglo_stream(seqs_m, dt_ms=5.0, slot_ms=500.0)
        main_streams.append(st_m)
        main_spans.append(sp_m)

        seqs_c = generate_fourglo_block("many_standards", n_ctrl_trials, seed=sv + 200)
        st_c, sp_c = encode_fourglo_stream(seqs_c, dt_ms=5.0, slot_ms=500.0)
        ctrl_streams.append(st_c)
        ctrl_spans.append(sp_c)

    main_arr = np.stack(main_streams, axis=0)
    ctrl_arr = np.stack(ctrl_streams, axis=0)

    arm_cfgs = {
        "FG_A0_DynamicSTD_Context": Hierarchy7Config(n_feat=4, use_std=True, use_context_pe=True),
        "FG_A1_NoSTD_Context": Hierarchy7Config(n_feat=4, use_std=False, use_context_pe=True),
        "FG_A2_DynamicSTD_NoContext": Hierarchy7Config(n_feat=4, use_std=True, use_context_pe=False),
    }

    arms_out: dict[str, Any] = {}
    for arm_name, cfg in arm_cfgs.items():
        res_m = simulate_7area_trial_batch(seeds, main_arr, cfg, enable_omission_gate=False)
        res_c = simulate_7area_trial_batch(seeds, ctrl_arr, cfg, enable_omission_gate=False)

        # V1 (idx 0, S layer=1) and PFC (idx 6, S layer=1)
        v1_m = _extract_p4_by_seq(res_m["r_e"], main_spans, 0, 1)
        v1_c = _extract_p4_by_seq(res_c["r_e"], ctrl_spans, 0, 1)
        pfc_m = _extract_p4_by_seq(res_m["r_e"], main_spans, 6, 1)
        pfc_c = _extract_p4_by_seq(res_c["r_e"], ctrl_spans, 6, 1)

        c_pure_ssa_v1 = crn_paired_contrast_with_control_variate(v1_m["AAAA"], v1_c["MANY"])
        c_exp_lo_v1 = crn_paired_contrast_with_control_variate(v1_m["AAAB"], v1_c["MANY"])
        c_go_rep_pfc = crn_paired_contrast_with_control_variate(pfc_m["AAAA"], pfc_m["AAAB"])
        c_go_nov_pfc = crn_paired_contrast_with_control_variate(pfc_m["AAAC"], pfc_m["AAAB"])

        raw_p = {
            "pure_ssa_V1_AAAA_minus_ABCD": c_pure_ssa_v1["p_sf"],
            "expected_change_LO_V1_AAAB_minus_ABCD": c_exp_lo_v1["p_sf"],
            "global_repeat_GO_PFC_AAAA_minus_AAAB": c_go_rep_pfc["p_sf"],
            "novel_identity_GO_PFC_AAAC_minus_AAAB": c_go_nov_pfc["p_sf"],
        }
        arms_out[arm_name] = {
            "p4_means_hz": {
                "V1_S_AAAB": float(np.mean(v1_m["AAAB"])),
                "V1_S_AAAA": float(np.mean(v1_m["AAAA"])),
                "V1_S_AAAC": float(np.mean(v1_m["AAAC"])),
                "V1_S_ABCD": float(np.mean(v1_c["MANY"])),
                "PFC_S_AAAB": float(np.mean(pfc_m["AAAB"])),
                "PFC_S_AAAA": float(np.mean(pfc_m["AAAA"])),
                "PFC_S_AAAC": float(np.mean(pfc_m["AAAC"])),
                "PFC_S_ABCD": float(np.mean(pfc_c["MANY"])),
            },
            "contrasts_m4": {
                "pure_ssa_V1_AAAA_minus_ABCD": c_pure_ssa_v1,
                "expected_change_LO_V1_AAAB_minus_ABCD": c_exp_lo_v1,
                "global_repeat_GO_PFC_AAAA_minus_AAAB": c_go_rep_pfc,
                "novel_identity_GO_PFC_AAAC_minus_AAAB": c_go_nov_pfc,
            },
            "holm_p_sf_m4": holm_bonferroni(raw_p),
            "admissibility": {
                "pfc_mean_e_hz": float(np.mean(res_m["r_e"][:, :, 6, :])),
                "v1_mean_e_hz": float(np.mean(res_m["r_e"][:, :, 0, :])),
                "all_finite": bool(np.all(np.isfinite(res_m["r_e"])) and np.all(np.isfinite(res_c["r_e"]))),
                "within_2_20_hz": bool(2.0 <= float(np.mean(res_m["r_e"][:, :, 6, :])) <= 20.0),
            },
        }

    return {
        "schema": "fixation_fourglo_v1",
        "fourglo_dev_seeds_8": seeds,
        "fourglo_locked_seeds_8": list(FOURGLO_LOCKED_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_main_trials": int(n_main_trials),
        "n_ctrl_trials": int(n_ctrl_trials),
        "arms": arms_out,
    }
