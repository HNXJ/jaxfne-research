"""Run Fixation Unified Single-Network Cross-Task Parity v5 (OCMA Automata Round 6).

Tests ONE frozen 7-area Hierarchy7Config with ALL Round 5+6 upgrades ON
(v1_ms=1.35, v1_ss=1.60, STD+NMDA+STF+ContextPE+TransitionPred+DualPathPE+DMSDynGate+
STFAwareOmitV4+SubcriticalWMV5+SubcriticalGateV6) across ALL FOUR Fixation paradigms:
  1. GLO 7-area       (GLO_7AREA_DEV_8 = [2060..2067], omission-free)
  2. FourGLO          (FOURGLO_DEV_SEEDS_8 = [5018..5025], omission-free)
  3. DMS              (DMS_DEV_SEEDS_8 = [6018..6025], clean + distractor DA=0.5)
  4. Blind OGLO 7area (OGLO_7AREA_DEV_8 = [4050..4057], SOA=1.20 s, blind omissions)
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

from jomission.fixation_dms.dms_v2 import _score_dms_v2_seed
from jomission.fixation_fourglo.fourglo_v1 import _extract_p4_by_seq
from jomission.fixation_hierarchy.hierarchy_7area import (
    GLO_7AREA_DEV_8,
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
    validate_glo7_dev_seeds,
    validate_oglo7_dev_seeds,
)
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch
from jomission.fixation_oglo.oglo_7area_stage6c import _eval_stage6c_arm
from jomission.harness.seals import check_unsealed_overwrite
from jomission.integrated.pharmacology import ReceptorModulation, da_modulation
from jomission.paradigm.dms_protocols import (
    DMS_DEV_SEEDS_8,
    encode_dms_stream,
    generate_dms_block,
    validate_dms_dev_seeds,
)
from jomission.paradigm.fourglo_protocols import (
    FOURGLO_DEV_SEEDS_8,
    encode_fourglo_stream,
    generate_fourglo_block,
    validate_fourglo_dev_seeds,
)
from jomission.paradigm.glo_protocols import generate_glo_block_sequences
from run_fixation_glo_7area_wx_v2 import _encode_glo_stream

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_boat" / "fixation_unified_parity_v5.json"


def _make_unified_v5_cfg(n_feat: int) -> Hierarchy7Config:
    return Hierarchy7Config(
        n_feat=n_feat,
        dt_ms=5.0,
        v1_ms_scale=1.35,
        v1_ss_scale=1.60,
        use_std=True,
        use_nmda=True,
        use_stf=True,
        use_context_pe=True,
        use_transition_predictor=True,
        use_wm_hierarchy_gate=False,
        use_dual_pathway_pe=True,
        use_dms_calibrated_gate=False,
        use_omit_persev_cancel=False,
        use_dms_dynamic_gate=True,
        use_stf_aware_omit_v4=True,
        use_subcritical_wm_v5=True,
        use_subcritical_gate_v6=True,
    )


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    t0 = time.perf_counter()

    # 1. GLO 7-area (omission-free)
    glo_seeds = list(GLO_7AREA_DEV_8)
    validate_glo7_dev_seeds(glo_seeds)
    g_streams, g_spans, g_std, g_odd = [], [], [], []
    for si, sv in enumerate(glo_seeds):
        std_seq = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        odd_seq = ("A", "A", "A", "A") if si % 2 == 0 else ("B", "B", "B", "B")
        seqs = generate_glo_block_sequences("main", 36, seed=sv + 700, std_seq=std_seq, odd_seq=odd_seq, lo_prob=0.75)
        st, sp = _encode_glo_stream(seqs)
        g_streams.append(st)
        g_spans.append(sp)
        g_std.append("".join(std_seq))
        g_odd.append("".join(odd_seq))
    res_glo = simulate_7area_trial_batch(glo_seeds, np.stack(g_streams, axis=0), _make_unified_v5_cfg(2), enable_omission_gate=False)
    v1_sm, pfc_go = [], []
    for si in range(len(glo_seeds)):
        sl, ol = g_std[si], g_odd[si]
        a_s = float(np.mean([np.mean(res_glo["r_e"][si, s0:s1, 0, 1]) for s0, s1, lb in g_spans[si] if lb == sl]))
        a_m = float(np.mean([np.mean(res_glo["r_e"][si, s0:s1, 0, 0]) for s0, s1, lb in g_spans[si] if lb == sl]))
        o_p = float(np.mean([np.mean(res_glo["r_e"][si, s0:s1, 6, 1]) for s0, s1, lb in g_spans[si] if lb == ol]))
        s_p = float(np.mean([np.mean(res_glo["r_e"][si, s0:s1, 6, 1]) for s0, s1, lb in g_spans[si] if lb == sl]))
        v1_sm.append(a_s - a_m)
        pfc_go.append(o_p - s_p)

    # 2. FourGLO (omission-free)
    fg_seeds = list(FOURGLO_DEV_SEEDS_8)
    validate_fourglo_dev_seeds(fg_seeds)
    fm_st, fm_sp, fc_st, fc_sp = [], [], [], []
    for sv in fg_seeds:
        st_m, sp_m = encode_fourglo_stream(generate_fourglo_block("main", 60, seed=sv + 100), dt_ms=5.0, slot_ms=500.0)
        fm_st.append(st_m)
        fm_sp.append(sp_m)
        st_c, sp_c = encode_fourglo_stream(generate_fourglo_block("many_standards", 24, seed=sv + 200), dt_ms=5.0, slot_ms=500.0)
        fc_st.append(st_c)
        fc_sp.append(sp_c)
    cfg4 = _make_unified_v5_cfg(4)
    res_fm = simulate_7area_trial_batch(fg_seeds, np.stack(fm_st, axis=0), cfg4, enable_omission_gate=False)
    res_fc = simulate_7area_trial_batch(fg_seeds, np.stack(fc_st, axis=0), cfg4, enable_omission_gate=False)
    v1_m = _extract_p4_by_seq(res_fm["r_e"], fm_sp, 0, 1)
    v1_c = _extract_p4_by_seq(res_fc["r_e"], fc_sp, 0, 1)
    pfc_m = _extract_p4_by_seq(res_fm["r_e"], fm_sp, 6, 1)

    # 3. DMS (clean + distractor DA=0.5)
    dm_seeds = list(DMS_DEV_SEEDS_8)
    validate_dms_dev_seeds(dm_seeds)
    dc_st, dc_mt, dd_st, dd_mt = [], [], [], []
    for sv in dm_seeds:
        sc, mc = encode_dms_stream(generate_dms_block(32, seed=sv + 300, with_distractor=False), dt_ms=5.0)
        dc_st.append(sc)
        dc_mt.append(mc)
        sd, md = encode_dms_stream(generate_dms_block(32, seed=sv + 300, with_distractor=True), dt_ms=5.0)
        dd_st.append(sd)
        dd_mt.append(md)
    res_dc = simulate_7area_trial_batch(dm_seeds, np.stack(dc_st, axis=0), cfg4, mod=ReceptorModulation.identity(), enable_omission_gate=False)
    res_dd = simulate_7area_trial_batch(dm_seeds, np.stack(dd_st, axis=0), cfg4, mod=da_modulation(0.5, label="DA_0p5"), enable_omission_gate=False)
    sc_c = [_score_dms_v2_seed(res_dc["r_e_feat"][si, :, 6, :], dc_mt[si]) for si in range(len(dm_seeds))]
    sc_d = [_score_dms_v2_seed(res_dd["r_e_feat"][si, :, 6, :], dd_mt[si]) for si in range(len(dm_seeds))]

    # 4. Blind OGLO 7-area (SOA=1.20 s)
    og_seeds = list(OGLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(og_seeds)
    og_raw = _eval_stage6c_arm(og_seeds, 1200.0, _make_unified_v5_cfg(2))
    og_out = {k: v for k, v in og_raw.items() if not k.startswith("_")}
    og_out["seeds"] = og_seeds

    out = {
        "schema": "fixation_unified_parity_v5",
        "spec": "docs/programme/SPEC_FIXATION_AUTOMATA_V6.md",
        "frozen_unified_params": {
            "dt_ms": 5.0,
            "v1_ms_scale": 1.35,
            "v1_ss_scale": 1.60,
            "use_std": True,
            "use_nmda": True,
            "use_stf": True,
            "use_context_pe": True,
            "use_transition_predictor": True,
            "use_wm_hierarchy_gate": False,
            "use_dual_pathway_pe": True,
            "use_dms_calibrated_gate": False,
            "use_omit_persev_cancel": False,
            "use_dms_dynamic_gate": True,
            "use_stf_aware_omit_v4": True,
            "use_subcritical_wm_v5": True,
            "use_subcritical_gate_v6": True,
        },
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "tasks": {
            "GLO_7area": {
                "seeds": glo_seeds,
                "v1_S_minus_M_hz_mean": float(np.mean(v1_sm)),
                "pfc_GO_hz_mean": float(np.mean(pfc_go)),
                "pfc_mean_e_hz": float(np.mean(res_glo["r_e"][:, :, 6, :])),
                "all_finite": bool(np.all(np.isfinite(res_glo["r_e"]))),
            },
            "FourGLO": {
                "seeds": fg_seeds,
                "pure_ssa_V1_hz_mean": float(np.mean(v1_m["AAAA"] - v1_c["MANY"])),
                "global_repeat_GO_PFC_hz_mean": float(np.mean(pfc_m["AAAA"] - pfc_m["AAAB"])),
                "novel_identity_GO_PFC_hz_mean": float(np.mean(pfc_m["AAAC"] - pfc_m["AAAB"])),
                "pfc_mean_e_hz": float(np.mean(res_fm["r_e"][:, :, 6, :])),
                "all_finite": bool(np.all(np.isfinite(res_fm["r_e"]))),
            },
            "DMS": {
                "seeds": dm_seeds,
                "clean_acc_mean": float(np.mean([s["delay_decode_acc"] for s in sc_c])),
                "clean_auc_mean": float(np.mean([s["roc_auc"] for s in sc_c])),
                "clean_sw_acc_mean": float(np.mean([s["switch_trial_acc"] for s in sc_c])),
                "distractor_da0p5_acc_mean": float(np.mean([s["delay_decode_acc"] for s in sc_d])),
                "distractor_da0p5_auc_mean": float(np.mean([s["roc_auc"] for s in sc_d])),
                "pfc_mean_e_hz": float(np.mean(res_dc["r_e"][:, :, 6, :])),
                "all_finite": bool(np.all(np.isfinite(res_dc["r_e_feat"]))),
            },
            "OGLO_7area_SOA1200": og_out,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"UNIFIED_PARITY_V5_DONE elapsed={out['elapsed_s']:.2f}s -> {OUT_PATH}")
    t = out["tasks"]
    print(f"  [GLO ] V1 S-M={t['GLO_7area']['v1_S_minus_M_hz_mean']:+.3f} PFC_GO={t['GLO_7area']['pfc_GO_hz_mean']:+.3f} PFC={t['GLO_7area']['pfc_mean_e_hz']:.2f}Hz")
    print(f"  [4GLO] SSA={t['FourGLO']['pure_ssa_V1_hz_mean']:+.3f} GO_rep={t['FourGLO']['global_repeat_GO_PFC_hz_mean']:+.3f} GO_nov={t['FourGLO']['novel_identity_GO_PFC_hz_mean']:+.3f}")
    print(f"  [DMS ] clean_acc={t['DMS']['clean_acc_mean']:.3f} clean_AUC={t['DMS']['clean_auc_mean']:.3f} dist_acc={t['DMS']['distractor_da0p5_acc_mean']:.3f} dist_AUC={t['DMS']['distractor_da0p5_auc_mean']:.3f}")
    print(f"  [OGLO] T_hat={t['OGLO_7area_SOA1200']['t_hat_mean_s']:.3f}s sel={t['OGLO_7area_SOA1200']['selectivity_mean']:+.3f} O_del={t['OGLO_7area_SOA1200']['pfc_o_temp_delay_hz_mean']:+.2f}Hz O_id={t['OGLO_7area_SOA1200']['pfc_o_ident_hz_mean']:+.2f}Hz")


if __name__ == "__main__":
    main()
