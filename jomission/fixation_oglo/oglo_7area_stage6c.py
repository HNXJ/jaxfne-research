"""Fixation-OGLO 7-area Stage 6c: temporal + identity omission, dt convergence, ScaleN=2."""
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
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.fixation_oglo.oglo_paradigm import (
    OMIT_CODE_P4,
    TOKEN_A,
    TOKEN_B,
    TOKEN_X,
    generate_oglo_12cond_block,
)

_OGLO_LOCKED_5AREA = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]


def _encode_oglo_tokens_6c(
    tokens: np.ndarray,
    omit_codes: np.ndarray,
    *,
    dt_ms: float = 5.0,
    slot_ms: float = 600.0,
    pred_idx: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Encode ``(n_tr, 4)`` tokens (slot_ms = SOA/2; p1 d1 p2 d2 p3 d3 p4 d4)."""
    n_slot = int(round(slot_ms / dt_ms))
    n_tr = tokens.shape[0]
    trial_len = 8 * n_slot
    stream = np.zeros((n_tr * trial_len, 2), dtype=np.float32)
    omit_mask = np.zeros((n_tr * trial_len,), dtype=bool)
    delay_mask = np.zeros((n_tr * trial_len,), dtype=bool)
    p4_intact_spans: list[tuple[int, int]] = []
    p4_omit_spans: list[tuple[int, int, int]] = []
    for ti in range(n_tr):
        base = ti * trial_len
        for pos in range(4):
            s0 = base + (2 * pos) * n_slot
            tok = int(tokens[ti, pos])
            if tok == TOKEN_A:
                stream[s0 : s0 + n_slot, 0] = 1.0
            elif tok == TOKEN_B:
                stream[s0 : s0 + n_slot, 1] = 1.0
            elif tok == TOKEN_X:
                omit_mask[s0 : s0 + n_slot] = True
            d0 = s0 + n_slot
            delay_mask[d0 : d0 + n_slot] = True
        p4_s0 = base + 6 * n_slot
        if int(omit_codes[ti]) == OMIT_CODE_P4:
            p4_omit_spans.append((p4_s0, p4_s0 + n_slot, int(pred_idx)))
        elif int(tokens[ti, 3]) != TOKEN_X:
            p4_intact_spans.append((p4_s0, p4_s0 + n_slot))
    return stream, omit_mask, delay_mask, p4_intact_spans, p4_omit_spans


def _eval_stage6c_arm(
    seeds: list[int],
    soa_ms: float,
    cfg: Hierarchy7Config,
    *,
    n_tr: int = 30,
) -> dict[str, Any]:
    dt_ms = float(cfg.dt_ms)
    slot_ms = 0.5 * soa_ms
    tok_m, oc_m = generate_oglo_12cond_block(seeds, "main", n_tr, 800)
    tok_r, oc_r = generate_oglo_12cond_block(seeds, "ctrl", n_tr, 900)

    main_st, omit_m, delay_m, p4_in_m, p4_om_m = [], [], [], [], []
    rand_st, p4_om_r = [], []
    for si in range(len(seeds)):
        pred_idx = 1 if (si % 2 == 0) else 0  # A-family AAAB->B (1), B-family BBBA->A (0)
        stm, om, dm, pim, pom = _encode_oglo_tokens_6c(
            tok_m[:, si, :], oc_m[:, si], dt_ms=dt_ms, slot_ms=slot_ms, pred_idx=pred_idx
        )
        main_st.append(stm)
        omit_m.append(om)
        delay_m.append(dm)
        p4_in_m.append(pim)
        p4_om_m.append(pom)

        str_, _, _, _, por = _encode_oglo_tokens_6c(
            tok_r[:, si, :], oc_r[:, si], dt_ms=dt_ms, slot_ms=slot_ms, pred_idx=pred_idx
        )
        rand_st.append(str_)
        p4_om_r.append(por)

    res_m = simulate_7area_trial_batch(
        seeds,
        np.stack(main_st, axis=0),
        cfg,
        use_adaptive_ioi=True,
        enable_omission_gate=True,
        fixed_ioi_s=1.00,
        use_first_beat_init=True,
        use_causal_omit_kernel=True,
    )
    res_r = simulate_7area_trial_batch(
        seeds,
        np.stack(rand_st, axis=0),
        cfg,
        use_adaptive_ioi=True,
        enable_omission_gate=True,
        fixed_ioi_s=1.00,
        use_first_beat_init=True,
        use_causal_omit_kernel=True,
    )

    n_tail = int(round(1000.0 / dt_ms))
    sel_vec, pfc_odel_vec, pfc_oid_vec, t_hat_vec, p4_e_vec = [], [], [], [], []
    for si in range(len(seeds)):
        g_o = float(np.mean(res_m["gate_t"][si, omit_m[si]])) if np.any(omit_m[si]) else 0.0
        g_d = float(np.mean(res_m["gate_t"][si, delay_m[si]])) if np.any(delay_m[si]) else 0.0
        sel_vec.append(g_o - g_d)

        d_pfc = float(np.mean(res_m["r_e"][si, delay_m[si], 6, 1]))
        o_pfc = float(np.mean(res_m["r_e"][si, omit_m[si], 6, 1])) if np.any(omit_m[si]) else d_pfc
        pfc_odel_vec.append(o_pfc - d_pfc)

        id_m = (
            float(
                np.mean([
                    np.mean(res_m["r_e_feat"][si, a:b, 6, pi]) - np.mean(res_m["r_e_feat"][si, a:b, 6, 1 - pi])
                    for a, b, pi in p4_om_m[si]
                ])
            )
            if p4_om_m[si]
            else 0.0
        )
        id_r = (
            float(
                np.mean([
                    np.mean(res_r["r_e_feat"][si, a:b, 6, pi]) - np.mean(res_r["r_e_feat"][si, a:b, 6, 1 - pi])
                    for a, b, pi in p4_om_r[si]
                ])
            )
            if p4_om_r[si]
            else 0.0
        )
        pfc_oid_vec.append(id_m - id_r)

        t_hat_vec.append(float(np.mean(res_m["t_hat_t"][si, -n_tail:])))
        p4_e_vec.append(
            float(np.mean([np.mean(res_m["r_e"][si, a:b, 6, :]) for a, b in p4_in_m[si]]))
            if p4_in_m[si]
            else float(np.mean(res_m["r_e"][si, :, 6, :]))
        )

    soa_s = soa_ms * 1e-3
    t_hat_mean = float(np.mean(t_hat_vec))
    return {
        "soa_s": float(soa_s),
        "dt_ms": float(dt_ms),
        "scale_n": float(cfg.scale_n),
        "t_hat_mean_s": t_hat_mean,
        "t_hat_rel_bias_pct": float(100.0 * (t_hat_mean - soa_s) / soa_s),
        "selectivity_mean": float(np.mean(sel_vec)),
        "pfc_o_temp_delay_hz_mean": float(np.mean(pfc_odel_vec)),
        "pfc_o_ident_hz_mean": float(np.mean(pfc_oid_vec)),
        "p4_intact_pfc_e_hz_mean": float(np.mean(p4_e_vec)),
        "all_finite": bool(np.all(np.isfinite(res_m["r_e"])) and np.all(np.isfinite(res_r["r_e"]))),
        "_sel_vec": np.asarray(sel_vec, dtype=np.float64),
        "_odel_vec": np.asarray(pfc_odel_vec, dtype=np.float64),
        "_oid_vec": np.asarray(pfc_oid_vec, dtype=np.float64),
    }


def run_oglo_7area_stage6c(seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(OGLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(seeds)

    arm_defs = {
        "A7_S6C_A2_SOA1000": (1000.0, Hierarchy7Config(n_feat=2, dt_ms=5.0, use_transition_predictor=True)),
        "A7_S6C_A3_SOA1200": (1200.0, Hierarchy7Config(n_feat=2, dt_ms=5.0, use_transition_predictor=True)),
        "A7_S6C_A4_SOA1500": (1500.0, Hierarchy7Config(n_feat=2, dt_ms=5.0, use_transition_predictor=True)),
        "A7_S6C_A5_Aug2x_SOA1200": (1200.0, Hierarchy7Config(n_feat=2, dt_ms=5.0, scale_n=2.0, use_transition_predictor=True)),
        "A7_S6C_A6_DT2p5_SOA1200": (1200.0, Hierarchy7Config(n_feat=2, dt_ms=2.5, use_transition_predictor=True)),
    }

    arms_raw = {name: _eval_stage6c_arm(seeds, soa, cfg) for name, (soa, cfg) in arm_defs.items()}
    zeros = np.zeros((len(seeds),), dtype=np.float64)
    contrasts = {
        "a3_selectivity_vs_0": crn_paired_contrast_with_control_variate(arms_raw["A7_S6C_A3_SOA1200"]["_sel_vec"], zeros),
        "a3_pfc_o_temp_delay_vs_0": crn_paired_contrast_with_control_variate(arms_raw["A7_S6C_A3_SOA1200"]["_odel_vec"], zeros),
        "a3_pfc_o_ident_vs_0": crn_paired_contrast_with_control_variate(arms_raw["A7_S6C_A3_SOA1200"]["_oid_vec"], zeros),
        "a4_soa1500_o_temp_delay_vs_0": crn_paired_contrast_with_control_variate(arms_raw["A7_S6C_A4_SOA1500"]["_odel_vec"], zeros),
    }
    holm_p = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    arms_clean = {
        name: {k: v for k, v in d.items() if not k.startswith("_")}
        for name, d in arms_raw.items()
    }
    a3 = arms_clean["A7_S6C_A3_SOA1200"]
    a5 = arms_clean["A7_S6C_A5_Aug2x_SOA1200"]
    a6 = arms_clean["A7_S6C_A6_DT2p5_SOA1200"]

    return {
        "schema": "fixation_oglo_7area_stage6c_v1",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V2.md",
        "oglo_7area_dev_seeds_8": seeds,
        "oglo5_conf_seeds_8_locked": _OGLO_LOCKED_5AREA,
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arms_clean,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm_p,
        "all_m4_holm_lt_0p05": bool(all(p < 0.05 for p in holm_p.values())),
        "aug2x_t_hat_diff_s": float(abs(a5["t_hat_mean_s"] - a3["t_hat_mean_s"])),
        "dt_conv_t_hat_diff_s": float(abs(a6["t_hat_mean_s"] - a3["t_hat_mean_s"])),
        "dt_conv_sel_diff": float(abs(a6["selectivity_mean"] - a3["selectivity_mean"])),
    }
