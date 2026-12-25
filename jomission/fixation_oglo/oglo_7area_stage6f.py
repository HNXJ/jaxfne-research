"""Fixation-OGLO 7-area Stage 6f: subcritical hierarchical WM + upstream-aware omission (OGLO-10)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_hierarchy.gain_budget import (
    crn_paired_contrast_with_control_variate,
    holm_bonferroni,
)
from jomission.fixation_hierarchy.hierarchy_7area import (
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
    validate_oglo7_dev_seeds,
)
from jomission.fixation_oglo.oglo_7area_stage6c import _OGLO_LOCKED_5AREA, _eval_stage6c_arm


def run_oglo_7area_stage6f(seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(OGLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(seeds)

    base = dict(
        n_feat=2,
        use_std=True,
        use_nmda=True,
        use_stf=True,
        use_context_pe=True,
        use_transition_predictor=True,
        use_dual_pathway_pe=True,
        use_dms_dynamic_gate=True,
        use_stf_aware_omit_v4=True,
        use_subcritical_wm_v5=True,
    )
    arm_defs = {
        "A7_S6F_A2_SOA1000": (1000.0, Hierarchy7Config(dt_ms=5.0, **base)),
        "A7_S6F_A3_SOA1200": (1200.0, Hierarchy7Config(dt_ms=5.0, **base)),
        "A7_S6F_A4_SOA1500": (1500.0, Hierarchy7Config(dt_ms=5.0, **base)),
        "A7_S6F_A5_Aug2x_SOA1200": (1200.0, Hierarchy7Config(dt_ms=5.0, scale_n=2.0, **base)),
        "A7_S6F_A6_DT2p5_SOA1200": (1200.0, Hierarchy7Config(dt_ms=2.5, **base)),
    }

    arms_raw = {name: _eval_stage6c_arm(seeds, soa, cfg) for name, (soa, cfg) in arm_defs.items()}
    zeros = np.zeros((len(seeds),), dtype=np.float64)
    contrasts = {
        "a3_selectivity_vs_0": crn_paired_contrast_with_control_variate(
            arms_raw["A7_S6F_A3_SOA1200"]["_sel_vec"], zeros
        ),
        "a3_pfc_o_temp_delay_vs_0": crn_paired_contrast_with_control_variate(
            arms_raw["A7_S6F_A3_SOA1200"]["_odel_vec"], zeros
        ),
        "a3_pfc_o_ident_vs_0": crn_paired_contrast_with_control_variate(
            arms_raw["A7_S6F_A3_SOA1200"]["_oid_vec"], zeros
        ),
        "a4_soa1500_o_ident_vs_0": crn_paired_contrast_with_control_variate(
            arms_raw["A7_S6F_A4_SOA1500"]["_oid_vec"], zeros
        ),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})
    all_holm = bool(all(p < 0.05 for p in holm_p.values()))
    all_pos_holm = bool(all(holm_p[k] < 0.05 and contrasts[k]["mean"] > 0.0 for k in contrasts))
    arms_clean = {name: {k: v for k, v in d.items() if not k.startswith("_")} for name, d in arms_raw.items()}
    a3 = arms_clean["A7_S6F_A3_SOA1200"]
    a5 = arms_clean["A7_S6F_A5_Aug2x_SOA1200"]
    a6 = arms_clean["A7_S6F_A6_DT2p5_SOA1200"]
    return {
        "schema": "fixation_oglo_7area_stage6f_v1",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V5.md",
        "oglo_7area_dev_seeds_8": seeds,
        "oglo5_conf_seeds_8_locked": _OGLO_LOCKED_5AREA,
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arms_clean,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
        "all_m4_holm_lt_0p05": all_holm,
        "all_m4_positive_and_holm_lt_0p05": all_pos_holm,
        "aug2x_t_hat_diff_s": float(abs(a5["t_hat_mean_s"] - a3["t_hat_mean_s"])),
        "dt_conv_t_hat_diff_s": float(abs(a6["t_hat_mean_s"] - a3["t_hat_mean_s"])),
    }
