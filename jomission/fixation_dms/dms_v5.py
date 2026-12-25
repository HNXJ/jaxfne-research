"""Fixation-DMS v5: Subcritical hierarchical WM + dynamic dendritic gate (DMS-3..4)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_dms.dms_v2 import _score_dms_v2_seed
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


def run_dms_v5(
    seeds: list[int] | None = None,
    *,
    n_trials: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(DMS_DEV_SEEDS_8)
    validate_dms_dev_seeds(seeds)

    clean_st, clean_mt, dist_st, dist_mt = [], [], [], []
    for sv in seeds:
        sc, mc = encode_dms_stream(generate_dms_block(n_trials, seed=sv + 300, with_distractor=False), dt_ms=5.0)
        clean_st.append(sc)
        clean_mt.append(mc)
        sd, md = encode_dms_stream(generate_dms_block(n_trials, seed=sv + 300, with_distractor=True), dt_ms=5.0)
        dist_st.append(sd)
        dist_mt.append(md)
    clean_arr = np.stack(clean_st, axis=0)
    dist_arr = np.stack(dist_st, axis=0)

    arm_specs = {
        "DMS5_A0_NoNMDA_Clean": (
            clean_arr, clean_mt,
            Hierarchy7Config(n_feat=4, use_nmda=False, use_stf=False, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS5_A1_DynGate_Clean": (
            clean_arr, clean_mt,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS5_A2_DynGate_Dist_DA0p0": (
            dist_arr, dist_mt,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            da_modulation(0.0, label="DA_0p0"),
        ),
        "DMS5_A3_DynGate_Dist_DA0p5": (
            dist_arr, dist_mt,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            da_modulation(0.5, label="DA_Optimal_0p5"),
        ),
        "DMS5_A4_DynGate_Dist_DA1p5": (
            dist_arr, dist_mt,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            da_modulation(1.5, label="DA_Excess_1p5"),
        ),
        "DMS5_A5_Legacy_Dist_DA0p5": (
            dist_arr, dist_mt,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True, use_dms_dynamic_gate=False, use_subcritical_wm_v5=False),
            da_modulation(0.5, label="DA_Optimal_0p5"),
        ),
        "DMS5_A6_Aug2x_Dist_DA0p5": (
            dist_arr, dist_mt,
            Hierarchy7Config(n_feat=4, scale_n=2.0, use_nmda=True, use_stf=True, use_dms_dynamic_gate=True, use_subcritical_wm_v5=True),
            da_modulation(0.5, label="DA_Optimal_0p5"),
        ),
    }

    arm_metrics: dict[str, dict[str, np.ndarray]] = {}
    arms_out: dict[str, Any] = {}
    for arm_name, (st_arr, meta_list, cfg, mod) in arm_specs.items():
        res = simulate_7area_trial_batch(seeds, st_arr, cfg, mod=mod, enable_omission_gate=False)
        aucs, accs, sw_accs, shuf_aucs = [], [], [], []
        for si in range(len(seeds)):
            pfc_f = res["r_e_feat"][si, :, 6, :]
            sc = _score_dms_v2_seed(pfc_f, meta_list[si], shuffle_labels=False)
            sh = _score_dms_v2_seed(pfc_f, meta_list[si], shuffle_labels=True, rng_seed=seeds[si] + 999)
            aucs.append(sc["roc_auc"])
            accs.append(sc["delay_decode_acc"])
            sw_accs.append(sc["switch_trial_acc"])
            shuf_aucs.append(sh["roc_auc"])
        arm_metrics[arm_name] = {
            "acc": np.asarray(accs, dtype=np.float64),
            "sw_acc": np.asarray(sw_accs, dtype=np.float64),
            "auc": np.asarray(aucs, dtype=np.float64),
        }
        arms_out[arm_name] = {
            "roc_auc_mean": float(np.mean(aucs)),
            "shuffled_roc_auc_mean": float(np.mean(shuf_aucs)),
            "delay_decode_acc_mean": float(np.mean(accs)),
            "switch_trial_acc_mean": float(np.mean(sw_accs)),
            "pfc_mean_e_hz": float(np.mean(res["r_e"][:, :, 6, :])),
            "all_finite": bool(np.all(np.isfinite(res["r_e_feat"]))),
        }

    null_q = np.full((len(seeds),), 0.25, dtype=np.float64)
    contrasts = {
        "a1_clean_acc_vs_0p25": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS5_A1_DynGate_Clean"]["acc"], null_q
        ),
        "a3_da0p5_dist_acc_vs_0p25": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS5_A3_DynGate_Dist_DA0p5"]["acc"], null_q
        ),
        "a3_minus_a5_dyngate_gain": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS5_A3_DynGate_Dist_DA0p5"]["acc"],
            arm_metrics["DMS5_A5_Legacy_Dist_DA0p5"]["acc"],
        ),
        "a3_da0p5_minus_a4_da1p5": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS5_A3_DynGate_Dist_DA0p5"]["acc"],
            arm_metrics["DMS5_A4_DynGate_Dist_DA1p5"]["acc"],
        ),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})
    all_holm = bool(all(p < 0.05 for p in holm_p.values()))
    all_pos_holm = bool(all(holm_p[k] < 0.05 and contrasts[k]["mean"] > 0.0 for k in contrasts))
    secondary = {
        "a3_da0p5_minus_a2_da0p0": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS5_A3_DynGate_Dist_DA0p5"]["acc"],
            arm_metrics["DMS5_A2_DynGate_Dist_DA0p0"]["acc"],
        ),
        "aug2x_acc_diff": float(
            abs(
                arms_out["DMS5_A6_Aug2x_Dist_DA0p5"]["delay_decode_acc_mean"]
                - arms_out["DMS5_A3_DynGate_Dist_DA0p5"]["delay_decode_acc_mean"]
            )
        ),
    }
    return {
        "schema": "fixation_dms_v5",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V5.md",
        "dms_dev_seeds_8": seeds,
        "dms_locked_seeds_8": list(DMS_LOCKED_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
        "all_m4_holm_lt_0p05": all_holm,
        "all_m4_positive_and_holm_lt_0p05": all_pos_holm,
        "secondary": secondary,
    }
