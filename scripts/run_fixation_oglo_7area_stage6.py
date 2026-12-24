"""Run Fixation-OGLO 7-area Stage 6 calibrated Schmitt-IOI on fresh OGLO_7AREA_DEV_8 seeds."""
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
from jomission.fixation_oglo.oglo_paradigm import (
    TOKEN_A,
    TOKEN_B,
    TOKEN_X,
    generate_oglo_12cond_block,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6_v1.json"


def _encode_oglo_tokens(
    tokens_seed: np.ndarray,
    *,
    dt_ms: float = 5.0,
    slot_ms: float = 600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Encode ``(n_tr, 4)`` integer OGLO tokens (0=A, 1=B, 2=X) into sensory stream."""
    n_tr = tokens_seed.shape[0]
    n_slot = int(round(slot_ms / dt_ms))
    t_len = 8 * n_slot
    arr = np.zeros((n_tr * t_len, 2), dtype=np.float32)
    omit_mask = np.zeros((n_tr * t_len,), dtype=bool)
    delay_mask = np.zeros((n_tr * t_len,), dtype=bool)
    p4_intact: list[tuple[int, int]] = []
    for ti in range(n_tr):
        b = ti * t_len
        for pos in range(4):
            tok = int(tokens_seed[ti, pos])
            s0 = b + (2 * pos) * n_slot
            d0 = s0 + n_slot
            delay_mask[d0 : d0 + n_slot] = True
            if tok == TOKEN_X:
                omit_mask[s0 : s0 + n_slot] = True
            elif tok == TOKEN_A:
                arr[s0 : s0 + n_slot, 0] = 1.0
            elif tok == TOKEN_B:
                arr[s0 : s0 + n_slot, 1] = 1.0
            else:
                raise ValueError(f"Unknown OGLO token code {tok}")
        p4_s0 = b + 6 * n_slot
        if int(tokens_seed[ti, 3]) != TOKEN_X:
            p4_intact.append((p4_s0, p4_s0 + n_slot))
    return arr, omit_mask, delay_mask, p4_intact


def main() -> None:
    t0 = time.perf_counter()
    seeds = list(OGLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(seeds)

    arm_defs = [
        ("A7_S6_A1_Fixed1Hz_SOA1200", 600.0, False, 1.00, 1.0),
        ("A7_S6_A2_CalSchmitt_SOA1000", 500.0, True, 1.00, 1.0),
        ("A7_S6_A3_CalSchmitt_SOA1200", 600.0, True, 1.00, 1.0),
        ("A7_S6_A4_CalSchmitt_SOA1500", 750.0, True, 1.00, 1.0),
        ("A7_S6_A5_Aug2x_SOA1200", 600.0, True, 1.00, 2.0),
    ]

    arms_out = {}
    per_seed = {}
    for arm_name, slot_ms, adapt, fixed_ioi_s, scale_n in arm_defs:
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
        }
        arms_out[arm_name] = {
            "true_soa_s": true_soa_s,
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
            per_seed["A7_S6_A3_CalSchmitt_SOA1200"]["sel"], per_seed["A7_S6_A1_Fixed1Hz_SOA1200"]["sel"]
        ),
        "a3_minus_a1_pfc_o_temp_delay": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6_A3_CalSchmitt_SOA1200"]["pfc_odel"], per_seed["A7_S6_A1_Fixed1Hz_SOA1200"]["pfc_odel"]
        ),
        "a3_minus_a1_fef_o_temp_delay": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6_A3_CalSchmitt_SOA1200"]["fef_odel"], per_seed["A7_S6_A1_Fixed1Hz_SOA1200"]["fef_odel"]
        ),
        "a5_aug2x_minus_a3_selectivity": crn_paired_contrast_with_control_variate(
            per_seed["A7_S6_A5_Aug2x_SOA1200"]["sel"], per_seed["A7_S6_A3_CalSchmitt_SOA1200"]["sel"]
        ),
    }
    holm = holm_bonferroni({k: v["p_sf"] for k, v in contrasts.items()})

    out = {
        "schema": "fixation_oglo_7area_stage6_v1",
        "oglo_7area_dev_seeds_8": seeds,
        "oglo5_conf_seeds_8_locked": list(OGLO5_CONF_SEEDS_8),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arms_out,
        "contrasts_m4": contrasts,
        "holm_p_sf_m4": holm,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"OGLO_7AREA_STAGE6_DONE elapsed={out['elapsed_s']:.2f}s")
    for k, a in arms_out.items():
        print(f"  {k}: T_hat={a['t_hat_mean_s']:.3f}s (bias={a['t_hat_rel_bias']*100:+.2f}%) sel={a['gate_selectivity_mean']:+.3f} PFC_E={a['p4_pfc_e_hz_mean']:.2f}")


if __name__ == "__main__":
    main()
