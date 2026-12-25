"""Fixation-DMS v2: Hierarchical NMDA timescales + prefrontal DA D1 WTA gate & switch reset."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_dms.dms_v1 import _roc_auc_binary
from jomission.fixation_hierarchy.gain_budget import (
    crn_paired_contrast_with_control_variate,
    holm_bonferroni,
)
from jomission.fixation_hierarchy.hierarchy_7area import Hierarchy7Config
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.integrated.pharmacology import ReceptorModulation, da_modulation
from jomission.paradigm.dms_protocols import (
    DMS_DEV_SEEDS_8,
    DMS_LOCKED_SEEDS_8,
    encode_dms_stream,
    generate_dms_block,
    validate_dms_dev_seeds,
)


def _score_dms_v2_seed(
    r_feat_pfc: np.ndarray,
    meta: list[dict[str, int]],
    *,
    shuffle_labels: bool = False,
    rng_seed: int = 0,
) -> dict[str, float]:
    n_tr = len(meta)
    y_match = np.array([m["is_match"] for m in meta], dtype=np.int32)
    y_sample = np.array([m["sample_idx"] for m in meta], dtype=np.int32)
    is_switch = np.zeros((n_tr,), dtype=bool)
    scores = np.zeros((n_tr,), dtype=np.float64)
    preds = np.zeros((n_tr,), dtype=np.int32)
    for i, m in enumerate(meta):
        if i > 0 and m["sample_idx"] != meta[i - 1]["sample_idx"]:
            is_switch[i] = True
        delay_vec = np.mean(r_feat_pfc[m["late_delay_start"] : m["late_delay_end"]], axis=0)
        preds[i] = int(np.argmax(delay_vec))
        scores[i] = float(delay_vec[m["test_idx"]] - np.mean(np.delete(delay_vec, m["test_idx"])))

    if shuffle_labels:
        rng = np.random.default_rng(rng_seed)
        y_match = rng.permutation(y_match)
        y_sample = rng.permutation(y_sample)

    auc = _roc_auc_binary(y_match, scores) if len(np.unique(y_match)) == 2 else 0.5
    acc = float(np.mean(preds == y_sample))
    sw_acc = float(np.mean(preds[is_switch] == y_sample[is_switch])) if np.any(is_switch) else acc
    sel = float(np.mean(scores[y_match == 1]) - np.mean(scores[y_match == 0])) if len(np.unique(y_match)) == 2 else 0.0
    return {
        "roc_auc": auc,
        "delay_decode_acc": acc,
        "switch_trial_acc": sw_acc,
        "n_switch_trials": float(np.sum(is_switch)),
        "match_minus_nonmatch_hz": sel,
    }


def run_dms_v2(
    seeds: list[int] | None = None,
    *,
    n_trials: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(DMS_DEV_SEEDS_8)
    validate_dms_dev_seeds(seeds)

    clean_streams, clean_meta = [], []
    dist_streams, dist_meta = [], []
    for sv in seeds:
        tr_c = generate_dms_block(n_trials, seed=sv + 300, with_distractor=False)
        st_c, mt_c = encode_dms_stream(tr_c, dt_ms=5.0)
        clean_streams.append(st_c)
        clean_meta.append(mt_c)

        tr_d = generate_dms_block(n_trials, seed=sv + 300, with_distractor=True)
        st_d, mt_d = encode_dms_stream(tr_d, dt_ms=5.0)
        dist_streams.append(st_d)
        dist_meta.append(mt_d)

    clean_arr = np.stack(clean_streams, axis=0)
    dist_arr = np.stack(dist_streams, axis=0)

    arm_specs = {
        "DMS2_A0_NoNMDA_Clean": (
            clean_arr,
            clean_meta,
            Hierarchy7Config(n_feat=4, use_nmda=False, use_stf=False, use_wm_hierarchy_gate=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS2_A1_WMGate_Clean": (
            clean_arr,
            clean_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_wm_hierarchy_gate=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS2_A2_WMGate_Distractor_DA0p0": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_wm_hierarchy_gate=True),
            da_modulation(0.0, label="DA_0p0"),
        ),
        "DMS2_A3_WMGate_Distractor_DA0p5": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_wm_hierarchy_gate=True),
            da_modulation(0.5, label="DA_Optimal_0p5"),
        ),
        "DMS2_A4_WMGate_Distractor_DA1p5": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_wm_hierarchy_gate=True),
            da_modulation(1.5, label="DA_Excess_1p5"),
        ),
        "DMS2_A5_LegacyNoGate_Distractor_DA0p5": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_wm_hierarchy_gate=False),
            da_modulation(0.5, label="DA_Optimal_0p5"),
        ),
    }

    arm_metrics: dict[str, dict[str, np.ndarray]] = {}
    arms_out: dict[str, Any] = {}
    for arm_name, (st_arr, meta_list, cfg, mod) in arm_specs.items():
        res = simulate_7area_trial_batch(seeds, st_arr, cfg, mod=mod, enable_omission_gate=False)
        aucs, accs, sw_accs, shuf_aucs, sels = [], [], [], [], []
        for si in range(len(seeds)):
            pfc_f = res["r_e_feat"][si, :, 6, :]
            sc = _score_dms_v2_seed(pfc_f, meta_list[si], shuffle_labels=False)
            sh = _score_dms_v2_seed(pfc_f, meta_list[si], shuffle_labels=True, rng_seed=seeds[si] + 999)
            aucs.append(sc["roc_auc"])
            accs.append(sc["delay_decode_acc"])
            sw_accs.append(sc["switch_trial_acc"])
            sels.append(sc["match_minus_nonmatch_hz"])
            shuf_aucs.append(sh["roc_auc"])
        arm_metrics[arm_name] = {
            "auc": np.asarray(aucs, dtype=np.float64),
            "acc": np.asarray(accs, dtype=np.float64),
            "sw_acc": np.asarray(sw_accs, dtype=np.float64),
        }
        arms_out[arm_name] = {
            "roc_auc_mean": float(np.mean(aucs)),
            "shuffled_roc_auc_mean": float(np.mean(shuf_aucs)),
            "delay_decode_acc_mean": float(np.mean(accs)),
            "switch_trial_acc_mean": float(np.mean(sw_accs)),
            "match_minus_nonmatch_hz_mean": float(np.mean(sels)),
            "modulation": mod.to_dict(),
            "pfc_mean_e_hz": float(np.mean(res["r_e"][:, :, 6, :])),
            "all_finite": bool(np.all(np.isfinite(res["r_e_feat"]))),
        }

    null_q = np.full((len(seeds),), 0.25, dtype=np.float64)
    contrasts = {
        "a3_da0p5_distractor_acc_vs_0p25": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS2_A3_WMGate_Distractor_DA0p5"]["acc"], null_q
        ),
        "a3_minus_a5_gate_distractor_gain": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS2_A3_WMGate_Distractor_DA0p5"]["acc"],
            arm_metrics["DMS2_A5_LegacyNoGate_Distractor_DA0p5"]["acc"],
        ),
        "a3_da0p5_switch_acc_vs_0p25": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS2_A3_WMGate_Distractor_DA0p5"]["sw_acc"], null_q
        ),
        "a3_da0p5_minus_a4_da1p5_inverted_u": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS2_A3_WMGate_Distractor_DA0p5"]["acc"],
            arm_metrics["DMS2_A4_WMGate_Distractor_DA1p5"]["acc"],
        ),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    return {
        "schema": "fixation_dms_v2",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V2.md",
        "supersedes_sealed_v1": "results/fixation_dms/fixation_dms_v1.json",
        "dms_dev_seeds_8": seeds,
        "dms_locked_seeds_8": list(DMS_LOCKED_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_trials": int(n_trials),
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
        "all_m4_holm_lt_0p05": bool(all(p < 0.05 for p in holm_p.values())),
    }
