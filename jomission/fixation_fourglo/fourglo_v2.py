"""Fixation-FourGLO v2: causal transition predictor separating SSA, GO_rep, and GO_nov."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_fourglo.fourglo_v1 import _extract_p4_by_seq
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


def run_fourglo_v2(
    seeds: list[int] | None = None,
    *,
    n_main_trials: int = 60,
    n_ctrl_trials: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(FOURGLO_DEV_SEEDS_8)
    validate_fourglo_dev_seeds(seeds)

    main_streams, main_spans = [], []
    ctrl_streams, ctrl_spans = [], []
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
        "FG2_A0_UnigramRef": Hierarchy7Config(
            n_feat=4, use_std=True, use_context_pe=True, use_transition_predictor=False
        ),
        "FG2_A1_TransitionPred": Hierarchy7Config(
            n_feat=4, use_std=True, use_context_pe=True, use_transition_predictor=True
        ),
        "FG2_A2_NoSTD_TransitionPred": Hierarchy7Config(
            n_feat=4, use_std=False, use_context_pe=True, use_transition_predictor=True
        ),
        "FG2_A3_NoContext_STD": Hierarchy7Config(
            n_feat=4, use_std=True, use_context_pe=False, use_transition_predictor=False
        ),
        "FG2_A4_TransitionPred_Aug2x": Hierarchy7Config(
            n_feat=4, scale_n=2.0, use_std=True, use_context_pe=True, use_transition_predictor=True
        ),
    }

    arms_out: dict[str, Any] = {}
    arm_vecs: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, cfg in arm_cfgs.items():
        res_m = simulate_7area_trial_batch(seeds, main_arr, cfg, enable_omission_gate=False)
        res_c = simulate_7area_trial_batch(seeds, ctrl_arr, cfg, enable_omission_gate=False)
        v1_m = _extract_p4_by_seq(res_m["r_e"], main_spans, 0, 1)
        v1_c = _extract_p4_by_seq(res_c["r_e"], ctrl_spans, 0, 1)
        pfc_m = _extract_p4_by_seq(res_m["r_e"], main_spans, 6, 1)
        pfc_c = _extract_p4_by_seq(res_c["r_e"], ctrl_spans, 6, 1)

        ssa = v1_m["AAAA"] - v1_c["MANY"]
        lo = v1_m["AAAB"] - v1_c["MANY"]
        go_rep = pfc_m["AAAA"] - pfc_m["AAAB"]
        go_nov = pfc_m["AAAC"] - pfc_m["AAAB"]
        arm_vecs[arm_name] = {"ssa": ssa, "lo": lo, "go_rep": go_rep, "go_nov": go_nov}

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
            "effects_hz": {
                "pure_ssa_V1": float(np.mean(ssa)),
                "expected_change_LO_V1": float(np.mean(lo)),
                "global_repeat_GO_PFC": float(np.mean(go_rep)),
                "novel_identity_GO_PFC": float(np.mean(go_nov)),
            },
            "admissibility": {
                "pfc_mean_e_hz": float(np.mean(res_m["r_e"][:, :, 6, :])),
                "v1_mean_e_hz": float(np.mean(res_m["r_e"][:, :, 0, :])),
                "all_finite": bool(np.all(np.isfinite(res_m["r_e"])) and np.all(np.isfinite(res_c["r_e"]))),
                "within_2_20_hz": bool(2.0 <= float(np.mean(res_m["r_e"][:, :, 6, :])) <= 20.0),
            },
        }

    zeros = np.zeros((len(seeds),), dtype=np.float64)
    contrasts = {
        "a1_pure_ssa_v1_lt_0": crn_paired_contrast_with_control_variate(zeros, arm_vecs["FG2_A1_TransitionPred"]["ssa"]),
        "a1_go_rep_pfc_gt_0": crn_paired_contrast_with_control_variate(arm_vecs["FG2_A1_TransitionPred"]["go_rep"], zeros),
        "a1_go_nov_pfc_gt_0": crn_paired_contrast_with_control_variate(arm_vecs["FG2_A1_TransitionPred"]["go_nov"], zeros),
        "a1_minus_a0_go_rep_gain": crn_paired_contrast_with_control_variate(
            arm_vecs["FG2_A1_TransitionPred"]["go_rep"], arm_vecs["FG2_A0_UnigramRef"]["go_rep"]
        ),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    return {
        "schema": "fixation_fourglo_v2",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V2.md",
        "supersedes_sealed_v1": "results/fixation_fourglo/fixation_fourglo_v1.json",
        "fourglo_dev_seeds_8": seeds,
        "fourglo_locked_seeds_8": list(FOURGLO_LOCKED_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_main_trials": int(n_main_trials),
        "n_ctrl_trials": int(n_ctrl_trials),
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
        "all_m4_holm_lt_0p05": bool(all(p < 0.05 for p in holm_p.values())),
        "aug2x_go_rep_diff_hz": float(
            abs(
                arms_out["FG2_A4_TransitionPred_Aug2x"]["effects_hz"]["global_repeat_GO_PFC"]
                - arms_out["FG2_A1_TransitionPred"]["effects_hz"]["global_repeat_GO_PFC"]
            )
        ),
    }
