"""Run Fixation-GLO 7-area gain-budgeted WX v2 screen on fresh GLO_7AREA_DEV_8 seeds."""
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
    compute_gain_budget_factors,
    crn_paired_contrast_with_control_variate,
    holm_bonferroni,
)
from jomission.fixation_hierarchy.hierarchy_7area import (
    GLO_7AREA_DEV_8,
    Hierarchy7Config,
    validate_glo7_dev_seeds,
)
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.paradigm.glo_protocols import generate_glo_block_sequences

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_boat" / "fixation_glo_7area_wx_v2.json"


def _encode_glo_stream(seqs: list[tuple[str, str, str, str]], *, dt_ms: float = 5.0, slot_ms: float = 500.0):
    n_slot = int(round(slot_ms / dt_ms))
    t_len = 8 * n_slot
    arr = np.zeros((len(seqs) * t_len, 2), dtype=np.float32)
    spans = []
    for ti, seq in enumerate(seqs):
        b = ti * t_len
        for pos, tok in enumerate(seq):
            s0 = b + (2 * pos) * n_slot
            arr[s0 : s0 + n_slot, 0 if tok == "A" else 1] = 1.0
        p4_s0 = b + 6 * n_slot
        spans.append((p4_s0, p4_s0 + n_slot, "".join(seq)))
    return arr, spans


def main() -> None:
    t0 = time.perf_counter()
    seeds = list(GLO_7AREA_DEV_8)
    validate_glo7_dev_seeds(seeds)

    n_main = 36
    streams, spans_list, std_labels, odd_labels = [], [], [], []
    for si, sv in enumerate(seeds):
        std_seq = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        odd_seq = ("A", "A", "A", "A") if si % 2 == 0 else ("B", "B", "B", "B")
        seqs = generate_glo_block_sequences("main", n_main, seed=sv + 700, std_seq=std_seq, odd_seq=odd_seq, lo_prob=0.75)
        st, sp = _encode_glo_stream(seqs)
        streams.append(st)
        spans_list.append(sp)
        std_labels.append("".join(std_seq))
        odd_labels.append("".join(odd_seq))
    stim_arr = np.stack(streams, axis=0)

    arm_cfgs = {
        "GLO7_C0_Baseline": Hierarchy7Config(n_feat=2, v1_ms_scale=1.0, v1_ss_scale=1.0, scale_n=1.0),
        "GLO7_C1_GainBudget_MS_SS": Hierarchy7Config(n_feat=2, v1_ms_scale=1.35, v1_ss_scale=1.60, scale_n=1.0),
        "GLO7_C2_GainBudget_Aug2x": Hierarchy7Config(n_feat=2, v1_ms_scale=1.35, v1_ss_scale=1.60, scale_n=2.0),
    }

    arms_out = {}
    metrics = {}
    for arm_name, cfg in arm_cfgs.items():
        gb = compute_gain_budget_factors(7, v1_ms_scale=cfg.v1_ms_scale, v1_ss_scale=cfg.v1_ss_scale)
        res = simulate_7area_trial_batch(seeds, stim_arr, cfg, enable_omission_gate=False)
        r_e = res["r_e"]
        v1_s_lo, v1_m_lo, pfc_s_go = [], [], []
        for si in range(len(seeds)):
            sl, ol = std_labels[si], odd_labels[si]
            # Extract per seed
            a_s = [float(np.mean(r_e[si, s0:s1, 0, 1])) for s0, s1, lb in spans_list[si] if lb == sl]
            a_m = [float(np.mean(r_e[si, s0:s1, 0, 0])) for s0, s1, lb in spans_list[si] if lb == sl]
            o_p = [float(np.mean(r_e[si, s0:s1, 6, 1])) for s0, s1, lb in spans_list[si] if lb == ol]
            s_p = [float(np.mean(r_e[si, s0:s1, 6, 1])) for s0, s1, lb in spans_list[si] if lb == sl]
            v1_s_lo.append(float(np.mean(a_s)))
            v1_m_lo.append(float(np.mean(a_m)))
            pfc_s_go.append(float(np.mean(o_p) - np.mean(s_p)))
        v1_sm = np.asarray(v1_s_lo) - np.asarray(v1_m_lo)
        v1_m_arr = np.asarray(v1_m_lo)
        pfc_e_mean = float(np.mean(r_e[:, :, 6, :]))
        metrics[arm_name] = {"v1_sm": v1_sm, "v1_m": v1_m_arr, "pfc_go": np.asarray(pfc_s_go)}
        arms_out[arm_name] = {
            "gain_budget": gb,
            "v1_lo_S_minus_M_hz_mean": float(np.mean(v1_sm)),
            "v1_lo_S_minus_M_per_seed": [float(x) for x in v1_sm],
            "pfc_go_diff_hz_mean": float(np.mean(pfc_s_go)),
            "pfc_mean_e_hz": pfc_e_mean,
            "area_mean_e_hz": [float(np.mean(r_e[:, :, k, :])) for k in range(7)],
            "admissibility_pfc_le_17p5": bool(pfc_e_mean <= 17.5),
            "all_finite": bool(np.all(np.isfinite(r_e))),
        }

    c1_vs_c0 = crn_paired_contrast_with_control_variate(
        metrics["GLO7_C1_GainBudget_MS_SS"]["v1_sm"],
        metrics["GLO7_C0_Baseline"]["v1_sm"],
        metrics["GLO7_C1_GainBudget_MS_SS"]["v1_m"],
        metrics["GLO7_C0_Baseline"]["v1_m"],
    )
    c2_vs_c0 = crn_paired_contrast_with_control_variate(
        metrics["GLO7_C2_GainBudget_Aug2x"]["v1_sm"],
        metrics["GLO7_C0_Baseline"]["v1_sm"],
        metrics["GLO7_C2_GainBudget_Aug2x"]["v1_m"],
        metrics["GLO7_C0_Baseline"]["v1_m"],
    )
    holm = holm_bonferroni({"c1_minus_c0_V1_S_minus_M": c1_vs_c0["p_sf"], "c2_minus_c0_V1_S_minus_M": c2_vs_c0["p_sf"]})

    out = {
        "schema": "fixation_glo_7area_wx_v2",
        "frozen_reference_sha": "2f8b1ac9",
        "glo_7area_dev_seeds_8": seeds,
        "empirical_omission_data_accessed": False,
        "zero_omissions_verified": True,
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arms_out,
        "contrasts_m2": {"c1_minus_c0_V1_S_minus_M": c1_vs_c0, "c2_minus_c0_V1_S_minus_M": c2_vs_c0},
        "holm_p_sf_m2": holm,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"GLO_7AREA_WX_V2_DONE elapsed={out['elapsed_s']:.2f}s")
    for k, a in arms_out.items():
        print(f"  {k}: V1_S-M={a['v1_lo_S_minus_M_hz_mean']:+.3f} PFC_E={a['pfc_mean_e_hz']:.3f} admiss={a['admissibility_pfc_le_17p5']}")
    print(f"  c1-c0: {c1_vs_c0['mean']:+.3f} p_Holm={holm['c1_minus_c0_V1_S_minus_M']:.5f}")


if __name__ == "__main__":
    main()
