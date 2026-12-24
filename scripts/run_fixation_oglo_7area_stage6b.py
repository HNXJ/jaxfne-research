"""Run Fixation-OGLO 7-area Stage 6b (OGLO-5 first-beat init x OGLO-6 causal omission kernel).

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_7AREA_STAGE6B_V1.md
Disjoint dev seeds: OGLO_7AREA_DEV_8 = [4050..4057] ONLY (OGLO5_CONF_SEEDS_8 locked).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_hierarchy.gain_budget import (
    crn_paired_contrast_with_control_variate,
    holm_bonferroni,
)
from jomission.fixation_hierarchy.hierarchy_7area import (
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
    validate_oglo7_dev_seeds,
)
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.fixation_oglo.oglo_5area import OGLO5_CONF_SEEDS_8
from jomission.fixation_oglo.oglo_paradigm import generate_oglo_12cond_block
from run_fixation_oglo_7area_stage6 import _encode_oglo_tokens

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6b_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    seeds = list(OGLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(seeds)

    # (arm_name, slot_ms, adapt, fixed_ioi_s, scale_n, first_beat_init, causal_omit_kernel)
    arm_defs = [
        ("A7_S6B_C0_Stage6Ref_SOA1500", 750.0, True, 1.00, 1.0, False, False),
        ("A7_S6B_F1_FirstBeatOnly_SOA1500", 750.0, True, 1.00, 1.0, True, False),
        ("A7_S6B_F2_CausalOnly_SOA1200", 600.0, True, 1.00, 1.0, False, True),
        ("A7_S6B_A1_Fixed1Hz_SOA1200", 600.0, False, 1.00, 1.0, False, True),
        ("A7_S6B_A2_Joint_SOA1000", 500.0, True, 1.00, 1.0, True, True),
        ("A7_S6B_A3_Joint_SOA1200", 600.0, True, 1.00, 1.0, True, True),
        ("A7_S6B_A4_Joint_SOA1500", 750.0, True, 1.00, 1.0, True, True),
        ("A7_S6B_A5_Joint_Aug2x_SOA1200", 600.0, True, 1.00, 2.0, True, True),
    ]

    arms_out = {}
    per_seed = {}
    for arm_name, slot_ms, adapt, fixed_ioi_s, scale_n, first_beat, causal_omit in arm_defs:
        true_soa_s = 2.0 * slot_ms * 1e-3
        tokens_all, _ = generate_oglo_12cond_block(seeds, "main", 30, 800)
        streams, omit_masks, delay_masks, p4_is = [], [], [], []
        for si in range(len(seeds)):
            st, om, dm, pi = _encode_oglo_tokens(tokens_all[:, si, :], dt_ms=5.0, slot_ms=slot_ms)
            streams.append(st)
            omit_masks.append(om)
            delay_masks.append(dm)
            p4_is.append(pi)
        stim_arr = np.stack(streams, axis=0)
        cfg = Hierarchy7Config(n_feat=2, scale_n=scale_n)
        res = simulate_7area_trial_batch(
            seeds,
            stim_arr,
            cfg,
            use_adaptive_ioi=adapt,
            enable_omission_gate=True,
            fixed_ioi_s=fixed_ioi_s,
            use_first_beat_init=first_beat,
            use_causal_omit_kernel=causal_omit,
        )
        sel_arr, pfc_odel_arr, fef_odel_arr, t_hat_end_arr, p4_pfc_e_arr = [], [], [], [], []
        for si in range(len(seeds)):
            g_o = float(np.mean(res["gate_t"][si, omit_masks[si]])) if np.any(omit_masks[si]) else 0.0
            g_d = float(np.mean(res["gate_t"][si, delay_masks[si]])) if np.any(delay_masks[si]) else 0.0
            sel_arr.append(g_o - g_d)
            d_pfc = float(np.mean(res["r_e"][si, delay_masks[si], 6, 1]))
            d_fef = float(np.mean(res["r_e"][si, delay_masks[si], 5, 1]))
            o_pfc = float(np.mean(res["r_e"][si, omit_masks[si], 6, 1])) if np.any(omit_masks[si]) else d_pfc
            o_fef = float(np.mean(res["r_e"][si, omit_masks[si], 5, 1])) if np.any(omit_masks[si]) else d_fef
            pfc_odel_arr.append(o_pfc - d_pfc)
            fef_odel_arr.append(o_fef - d_fef)
            t_hat_end_arr.append(float(np.mean(res["t_hat_t"][si, -200:])))
            if p4_is[si]:
                p4_pfc_e_arr.append(float(np.mean([np.mean(res["r_e"][si, a:b, 6, :]) for a, b in p4_is[si]])))
            else:
                p4_pfc_e_arr.append(float(np.mean(res["r_e"][si, :, 6, :])))

        t_hat_mean = float(np.mean(t_hat_end_arr))
        rel_bias = (t_hat_mean - true_soa_s) / true_soa_s
        p4_mean = float(np.mean(p4_pfc_e_arr))
        per_seed[arm_name] = {
            "sel": np.asarray(sel_arr),
            "pfc_odel": np.asarray(pfc_odel_arr),
            "fef_odel": np.asarray(fef_odel_arr),
            "t_hat": np.asarray(t_hat_end_arr),
            "abs_err_1p50": np.abs(np.asarray(t_hat_end_arr) - 1.50),
        }
        arms_out[arm_name] = {
            "true_soa_s": true_soa_s,
            "use_first_beat_init": bool(first_beat),
            "use_causal_omit_kernel": bool(causal_omit),
            "scale_n": float(scale_n),
            "t_hat_mean_s": t_hat_mean,
            "t_hat_rel_bias": float(rel_bias),
            "gate_selectivity_mean": float(np.mean(sel_arr)),
            "pfc_o_temp_delay_hz_mean": float(np.mean(pfc_odel_arr)),
            "fef_o_temp_delay_hz_mean": float(np.mean(fef_odel_arr)),
            "p4_pfc_e_hz_mean": p4_mean,
            "p4_pfc_e_hz_max": float(np.max(p4_pfc_e_arr)),
            "admissibility_lt_18_hz": bool(p4_mean < 18.0),
            "all_finite": bool(np.all(np.isfinite(res["r_e"]))),
        }

    contrasts = {
        "a3_minus_a1_selectivity": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6B_A3_Joint_SOA1200"]["sel"], per_seed["A7_S6B_A1_Fixed1Hz_SOA1200"]["sel"]
        ),
        "a3_minus_a1_pfc_o_temp_delay": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6B_A3_Joint_SOA1200"]["pfc_odel"], per_seed["A7_S6B_A1_Fixed1Hz_SOA1200"]["pfc_odel"]
        ),
        "a3_minus_a1_fef_o_temp_delay": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6B_A3_Joint_SOA1200"]["fef_odel"], per_seed["A7_S6B_A1_Fixed1Hz_SOA1200"]["fef_odel"]
        ),
        "a4_minus_c0_abs_bias_reduction": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6B_C0_Stage6Ref_SOA1500"]["abs_err_1p50"],
            per_seed["A7_S6B_A4_Joint_SOA1500"]["abs_err_1p50"],
        ),
    }
    holm = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    joint_keys = ("A7_S6B_A2_Joint_SOA1000", "A7_S6B_A3_Joint_SOA1200", "A7_S6B_A4_Joint_SOA1500")
    targets = {
        "all_joint_abs_rel_bias_lt_0p02": all(abs(arms_out[k]["t_hat_rel_bias"]) < 0.02 for k in joint_keys),
        "all_joint_selectivity_gt_0p10": all(arms_out[k]["gate_selectivity_mean"] > 0.10 for k in joint_keys),
        "all_joint_pfc_odel_gt_0": all(arms_out[k]["pfc_o_temp_delay_hz_mean"] > 0.0 for k in joint_keys),
        "all_joint_p4_pfc_e_lt_18_hz": all(arms_out[k]["admissibility_lt_18_hz"] for k in joint_keys),
        "aug2x_invariance": bool(
            abs(arms_out["A7_S6B_A5_Joint_Aug2x_SOA1200"]["gate_selectivity_mean"] - arms_out["A7_S6B_A3_Joint_SOA1200"]["gate_selectivity_mean"]) < 0.02
            and abs(arms_out["A7_S6B_A5_Joint_Aug2x_SOA1200"]["t_hat_mean_s"] - arms_out["A7_S6B_A3_Joint_SOA1200"]["t_hat_mean_s"]) < 0.02
        ),
        "all_m4_holm_lt_0p05": all(p < 0.05 for p in holm.values()),
    }

    out = {
        "schema": "fixation_oglo_7area_stage6b_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_7AREA_STAGE6B_V1.md",
        "oglo_7area_dev_seeds_8": seeds,
        "oglo5_conf_seeds_8_locked": list(OGLO5_CONF_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "seed_2026_executed": False,
        "seed_1377_executed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "targets": targets,
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"OGLO_7AREA_STAGE6B_DONE elapsed={out['elapsed_s']:.2f}s targets={targets}")
    for k, a in arms_out.items():
        print(
            f"  {k}: T_hat={a['t_hat_mean_s']:.3f}s (bias={a['t_hat_rel_bias']*100:+.2f}%) "
            f"sel={a['gate_selectivity_mean']:+.3f} PFC_Odel={a['pfc_o_temp_delay_hz_mean']:+.2f} "
            f"PFC_E={a['p4_pfc_e_hz_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
