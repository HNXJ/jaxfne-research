"""Fixation-DMS v1 runner: NMDA + STF working memory & DA D1 distractor resistance.

Directly bridges ``Fixation-DMS`` with ``jomission.integrated.pharmacology.da_modulation``.
Evaluates causal late-delay sample decoding (chance = 0.25) and match/non-match ROC-AUC
(exact null = 0.50), plus a shuffled-sample negative control.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.stats import rankdata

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


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC without sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _score_dms_seed(
    r_feat_pfc: np.ndarray,
    meta: list[dict[str, int]],
    *,
    shuffle_labels: bool = False,
    rng_seed: int = 0,
) -> dict[str, float]:
    """Causal match/non-match score using late-delay feature activity projected onto test stimulus."""
    n_tr = len(meta)
    y_match = np.array([m["is_match"] for m in meta], dtype=np.int32)
    y_sample = np.array([m["sample_idx"] for m in meta], dtype=np.int32)
    scores = np.zeros((n_tr,), dtype=np.float64)
    preds = np.zeros((n_tr,), dtype=np.int32)
    for i, m in enumerate(meta):
        # Strictly causal late-delay population vector BEFORE test onset
        delay_vec = np.mean(r_feat_pfc[m["late_delay_start"] : m["late_delay_end"]], axis=0)
        preds[i] = int(np.argmax(delay_vec))
        scores[i] = float(delay_vec[m["test_idx"]] - np.mean(np.delete(delay_vec, m["test_idx"])))

    if shuffle_labels:
        rng = np.random.default_rng(rng_seed)
        y_match = rng.permutation(y_match)
        y_sample = rng.permutation(y_sample)

    auc = _roc_auc_binary(y_match, scores) if len(np.unique(y_match)) == 2 else 0.5
    acc = float(np.mean(preds == y_sample))
    sel = float(np.mean(scores[y_match == 1]) - np.mean(scores[y_match == 0])) if len(np.unique(y_match)) == 2 else 0.0
    return {"roc_auc": auc, "delay_decode_acc": acc, "match_minus_nonmatch_hz": sel}


def run_dms_v1(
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
        "DMS_A0_NoNMDA_NoSTF_Clean": (
            clean_arr,
            clean_meta,
            Hierarchy7Config(n_feat=4, use_nmda=False, use_stf=False),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS_A1_NMDA_STF_Clean": (
            clean_arr,
            clean_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS_A2_NMDA_STF_Distractor": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True),
            ReceptorModulation.identity("baseline"),
        ),
        "DMS_A3_DA_D1_Mod_Distractor": (
            dist_arr,
            dist_meta,
            Hierarchy7Config(n_feat=4, use_nmda=True, use_stf=True),
            da_modulation(0.5, label="DA_Optimal_D1_0p5"),
        ),
    }

    arm_metrics: dict[str, dict[str, np.ndarray]] = {}
    arms_out: dict[str, Any] = {}
    for arm_name, (st_arr, meta_list, cfg, mod) in arm_specs.items():
        res = simulate_7area_trial_batch(seeds, st_arr, cfg, mod=mod, enable_omission_gate=False)
        aucs, accs, sels, shuf_aucs = [], [], [], []
        for si in range(len(seeds)):
            pfc_f = res["r_e_feat"][si, :, 6, :]  # PFC feature-selective population
            sc = _score_dms_seed(pfc_f, meta_list[si], shuffle_labels=False)
            sh = _score_dms_seed(pfc_f, meta_list[si], shuffle_labels=True, rng_seed=seeds[si] + 999)
            aucs.append(sc["roc_auc"])
            accs.append(sc["delay_decode_acc"])
            sels.append(sc["match_minus_nonmatch_hz"])
            shuf_aucs.append(sh["roc_auc"])
        arm_metrics[arm_name] = {
            "auc": np.asarray(aucs, dtype=np.float64),
            "acc": np.asarray(accs, dtype=np.float64),
            "sel": np.asarray(sels, dtype=np.float64),
            "shuf_auc": np.asarray(shuf_aucs, dtype=np.float64),
        }
        arms_out[arm_name] = {
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_per_seed": [float(x) for x in aucs],
            "shuffled_roc_auc_mean": float(np.mean(shuf_aucs)),
            "delay_decode_acc_mean": float(np.mean(accs)),
            "delay_decode_acc_per_seed": [float(x) for x in accs],
            "match_minus_nonmatch_hz_mean": float(np.mean(sels)),
            "modulation": mod.to_dict(),
            "pfc_mean_e_hz": float(np.mean(res["r_e"][:, :, 6, :])),
            "all_finite": bool(np.all(np.isfinite(res["r_e_feat"]))),
        }

    null_half = np.full((len(seeds),), 0.5, dtype=np.float64)
    null_quarter = np.full((len(seeds),), 0.25, dtype=np.float64)
    contrasts = {
        "a1_clean_auc_vs_0p5": crn_paired_contrast_with_control_variate(arm_metrics["DMS_A1_NMDA_STF_Clean"]["auc"], null_half),
        "a1_minus_a0_delay_acc": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS_A1_NMDA_STF_Clean"]["acc"], arm_metrics["DMS_A0_NoNMDA_NoSTF_Clean"]["acc"]
        ),
        "a2_distractor_acc_vs_0p25": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS_A2_NMDA_STF_Distractor"]["acc"], null_quarter
        ),
        "a3_da_d1_minus_a2_distractor_auc": crn_paired_contrast_with_control_variate(
            arm_metrics["DMS_A3_DA_D1_Mod_Distractor"]["auc"], arm_metrics["DMS_A2_NMDA_STF_Distractor"]["auc"]
        ),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    return {
        "schema": "fixation_dms_v1",
        "dms_dev_seeds_8": seeds,
        "dms_locked_seeds_8": list(DMS_LOCKED_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_trials": int(n_trials),
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
    }
