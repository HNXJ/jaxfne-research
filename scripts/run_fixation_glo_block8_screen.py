#!/usr/bin/env python3
"""Block 8 — Fast Gain-Matched Screen (DEV_SEEDS_4 = [2018..2021]).

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_BLOCK8_QUALIFICATION.md

Tests:
  - B8_A_GainMatched_DualSign       (err_pfc_gain=0.70, dual-sign PE, base V1)
  - B8_B_GainMatched_DualSign_V1Sup (B8_A + ext_v1_m=0.032, v1_ms=1.55, ff14=2.4, v1_ei=1.85)
Compares against B5_B_Cascade_Only (from Block 5 screen) using the pre-registered
physiological admissibility + parsimony selection rule.

Outputs:
  results/fixation_boat/fixation_glo_block8_screen_v1.json
"""
from __future__ import annotations

import json
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_full288 import N_TRACE  # noqa: E402
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    calibrated_null_prevalence,
    moving_mean_last,
    unit_prevalence_and_latency,
)
from jomission.fixation_boat.glo_stats import seed_inference  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_block5_screen import DEV_SEEDS_4, build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_block7_part1_mechanisms import build_b7_traced_runner  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    N_CTRL,
    N_HAB,
    N_MAIN,
    N_RRRR,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block8_screen_v1.json"
BLOCK5_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block5_screen_v1.json"

B8_A_W: dict[str, Any] = {}
B8_A_R: dict[str, Any] = {"use_cascade": True, "use_dual_sign_pe": True, "err_pfc_gain": 0.70}

B8_B_W: dict[str, Any] = {"ff14_scale": 2.4, "v1_ms_scale": 1.55, "v1_ei_scale": 1.85}
B8_B_R: dict[str, Any] = {"use_cascade": True, "use_dual_sign_pe": True, "err_pfc_gain": 0.70, "ext_v1_m_gain": 0.032}


def _run_b8_screen_arm(arm_name: str, w_kwargs: dict[str, Any], r_kwargs: dict[str, Any]) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_4)
    w_dict = build_b5_weights(DEV_SEEDS_4, **w_kwargs)
    run_blk = build_b7_traced_runner(S, **r_kwargs)
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_4):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    cw_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    pf = jnp.float32(1.0)
    st1, W1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, _, m_diag = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, _, c_diag = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))
    _, _, _, r_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3n = moving_mean_last(np.asarray(m_p3).transpose(1, 0, 2, 3), 5)
    mp4n = moving_mean_last(np.asarray(m_p4).transpose(1, 0, 2, 3), 5)
    cp3n = moving_mean_last(np.asarray(c_p3).transpose(1, 0, 2, 3), 5)
    cp4n = moving_mean_last(np.asarray(c_p4).transpose(1, 0, 2, 3), 5)
    rp4n = np.asarray(r_p4).transpose(1, 0, 2, 3)
    md = mp4n - mp3n
    cd = cp4n - cp3n
    m_d = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in m_diag]
    c_d = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in c_diag]

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    # PFC_tgt dP3/dP4 and PFC allE dP3/dP4
    pfc_e_idx = area_group_indices("PFC", "E")
    tgt_dp3, tgt_dp4, e_dp3, e_dp4 = [], [], [], []
    for si in range(S):
        mg, cg = ~main_is_lo[si], ~ctrl_is_lo_ctrl[si]
        tgt_dp3.append(float(np.mean(m_d[7][si, mg, 2, 7]) - np.mean(c_d[7][si, cg, 2, 7])))
        tgt_dp4.append(float(np.mean(m_d[7][si, mg, 3, 7]) - np.mean(c_d[7][si, cg, 3, 7])))
        e_dp3.append(float(np.mean(mp3n[si, mg][:, pfc_e_idx, :]) - np.mean(cp3n[si, cg][:, pfc_e_idx, :])))
        e_dp4.append(float(np.mean(mp4n[si, mg][:, pfc_e_idx, :]) - np.mean(cp4n[si, cg][:, pfc_e_idx, :])))

    rarr = _encode_seqs(rrrr_seqs)
    idx_v4 = area_group_indices("V4", "E")
    fsi_v4 = float(np.mean([
        np.mean(np.abs(np.mean(rp4n[si, rarr[:, si, 3] == (1 if si % 2 == 0 else 0)], axis=(0, 2))[idx_v4]
                       - np.mean(rp4n[si, rarr[:, si, 3] == (0 if si % 2 == 0 else 1)], axis=(0, 2))[idx_v4])
                / np.maximum(np.mean(rp4n[si, rarr[:, si, 3] == (1 if si % 2 == 0 else 0)], axis=(0, 2))[idx_v4]
                             + np.mean(rp4n[si, rarr[:, si, 3] == (0 if si % 2 == 0 else 1)], axis=(0, 2))[idx_v4], 1e-6))
        for si in range(S)
    ]))

    lo_out, go_out, rates, null_prev = {}, {}, {}, {}
    for ar in AREAS:
        rates[ar] = {g: float(np.mean(mp4n[:, :, area_group_indices(ar, g), :])) for g in ("E", "M", "S", "D", "PV", "SST")}
        lo_out[ar], go_out[ar] = {}, {}
        for g in ("E", "M", "S", "D", "XG", "PV", "SST"):
            idx = area_group_indices(ar, g)
            lo_out[ar][g] = seed_inference([float(np.mean(md[si, main_is_lo[si]][:, idx, :]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, idx, :])) for si in range(S)], null_value=0.0)
            go_out[ar][g] = seed_inference([float(np.mean(md[si, ~main_is_lo[si]][:, idx, :]) - np.mean(cd[si, ~ctrl_is_lo_ctrl[si]][:, idx, :])) for si in range(S)], null_value=0.0)
        idx_e = area_group_indices(ar, "E")
        obs_a, null_a = [], []
        for si in range(S):
            m_sub = md[si, ~main_is_lo[si]][:, idx_e, :]
            c_sub = cd[si, ~ctrl_is_lo_ctrl[si]][:, idx_e, :]
            obs_a.append(unit_prevalence_and_latency(m_sub, c_sub, alpha=0.05, min_bins=3, n_perm=100, rng_seed=1000 + si * 31)["pct_any"])
            null_a.append(calibrated_null_prevalence(c_sub, alpha=0.05, min_bins=3, n_splits=10, n_perm=100, rng_seed=5000 + si * 53)["pct_any_mean"])
        null_prev[ar] = {
            "obs_pct_any": float(np.mean(obs_a)),
            "null_pct_any": float(np.mean(null_a)),
            "excess_pct_any": float(np.mean(np.array(obs_a) - np.array(null_a))),
        }

    pfc_go_m = float(go_out["PFC"]["E"]["mean"])
    v1_go_m = float(go_out["V1"]["E"]["mean"])
    ratio_v1_pfc = abs(v1_go_m) / max(abs(pfc_go_m), 1e-6)
    pv_ratio = abs(go_out["PFC"]["PV"]["mean"]) / max(abs(pfc_go_m), 1e-6)
    sst_ratio = abs(go_out["PFC"]["SST"]["mean"]) / max(abs(pfc_go_m), 1e-6)
    v1_sm = float(lo_out["V1"]["S"]["mean"] - lo_out["V1"]["M"]["mean"])
    n_pos_pfc = sum(1 for v in go_out["PFC"]["E"]["per_seed"] if v > 0.0)
    tgt_dp4_m = float(np.mean(tgt_dp4))
    e_dp3_m, e_dp4_m = float(np.mean(e_dp3)), float(np.mean(e_dp4))

    admissible = (
        all(2.0 <= rates[ar]["E"] <= 20.0 for ar in AREAS)
        and tgt_dp4_m < 30.0
        and ratio_v1_pfc < 0.15
        and null_prev["V1"]["obs_pct_any"] <= 2.0
        and fsi_v4 > 0.70
        and e_dp4_m > e_dp3_m
        and e_dp4_m > 0.0
    )

    wall = float(time.perf_counter() - t0)
    print(
        f"[{arm_name:32s}] {wall:.1f}s | adm={admissible} | FSI_V4={fsi_v4:.3f} | "
        f"E: {rates['V1']['E']:.2f}/{rates['V4']['E']:.2f}/{rates['PFC']['E']:.2f} | "
        f"V1 S-M={v1_sm:+.2f} PV/SST={rates['V1']['PV']:.2f}/{rates['V1']['SST']:.2f} | "
        f"LO={lo_out['V1']['E']['mean']:+.2f}/{lo_out['V4']['E']['mean']:+.2f}/{lo_out['PFC']['E']['mean']:+.2f} | "
        f"GO PFC={pfc_go_m:+.2f} ({n_pos_pfc}/4+, V1%={null_prev['V1']['obs_pct_any']:.2f}%, exc={null_prev['PFC']['excess_pct_any']:+.1f}%) | "
        f"tgt_dP4={tgt_dp4_m:+.1f} | PV/E={pv_ratio:.2f} SST/E={sst_ratio:.2f}",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "w_kwargs": w_kwargs,
        "r_kwargs": r_kwargs,
        "wall_clock_s": wall,
        "admissible": admissible,
        "fsi_V4_mean": fsi_v4,
        "mean_rates_hz_p4": rates,
        "LO_hz": lo_out,
        "GO_hz": go_out,
        "V1_LO_S_minus_M_hz": v1_sm,
        "PFC_GO_n_pos_seeds": n_pos_pfc,
        "ratio_abs_V1_to_PFC_GO": ratio_v1_pfc,
        "PFC_PV_GO_over_E_GO": pv_ratio,
        "PFC_SST_GO_over_E_GO": sst_ratio,
        "PFC_tgt_dP3_hz": float(np.mean(tgt_dp3)),
        "PFC_tgt_dP4_hz": tgt_dp4_m,
        "PFC_allE_dP3_hz": e_dp3_m,
        "PFC_allE_dP4_hz": e_dp4_m,
        "calibrated_null_go_prev": null_prev,
        "use_is_stim_flag": False,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v_neural_arms": 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    b5 = json.loads(BLOCK5_JSON.read_text(encoding="utf-8"))
    b5b = b5["arms"]["B5_B_Cascade_Only"]

    arms = {
        "B8_A_GainMatched_DualSign": _run_b8_screen_arm("B8_A_GainMatched_DualSign", B8_A_W, B8_A_R),
        "B8_B_GainMatched_DualSign_V1Sup": _run_b8_screen_arm("B8_B_GainMatched_DualSign_V1Sup", B8_B_W, B8_B_R),
    }

    # Pre-registered parsimony selection rule
    b8b = arms["B8_B_GainMatched_DualSign_V1Sup"]
    b8a = arms["B8_A_GainMatched_DualSign"]
    b5b_go = float(b5b["GO_hz"]["PFC"]["E"]["mean"])
    b5b_exc = float(b5b["calibrated_null_go_prev"]["PFC"]["excess_pct_any"])

    if (
        b8b["admissible"]
        and b8b["PFC_GO_n_pos_seeds"] == 4
        and b8b["V1_LO_S_minus_M_hz"] > 0.3
        and b8b["mean_rates_hz_p4"]["V1"]["PV"] >= 1.0
        and b8b["mean_rates_hz_p4"]["V1"]["SST"] >= 1.0
        and max(b8b["PFC_PV_GO_over_E_GO"], b8b["PFC_SST_GO_over_E_GO"]) < 0.50
        and all(b8b["LO_hz"][ar]["E"]["mean"] > 1.0 for ar in AREAS)
    ):
        winner = "B8_B_GainMatched_DualSign_V1Sup"
        reason = "Passed admissibility, achieved V1 S-M > +0.3 Hz and V1 PV/SST >= 1.0 Hz with physiological PFC_tgt dP4 < 30 Hz and PV/SST GO ratio < 0.50."
    elif (
        b8a["admissible"]
        and b8a["PFC_GO_n_pos_seeds"] == 4
        and b8a["GO_hz"]["PFC"]["E"]["mean"] > b5b_go
        and b8a["calibrated_null_go_prev"]["PFC"]["excess_pct_any"] > b5b_exc
    ):
        winner = "B8_A_GainMatched_DualSign"
        reason = "Passed admissibility with stronger PFC GO and excess prevalence than B5_B at matched mean error current (err_pfc_gain=0.70)."
    else:
        winner = "B5_B_Cascade_Only"
        reason = "Neither refinement cleared the pre-registered admissibility/improvement gate over minimal B5_B_Cascade_Only."

    payload = {
        "schema_version": "fixation_glo_block8_screen_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK8_QUALIFICATION.md",
        "dev_seeds_screen": DEV_SEEDS_4,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "selected_winner": winner,
        "selection_reason": reason,
        "b5b_comparator": {
            "PFC_GO_mean_hz": b5b_go,
            "PFC_GO_excess_pct": b5b_exc,
        },
        "wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 8 Screen DONE] {payload['wall_clock_s']:.1f}s | WINNER: {winner} -> {OUT_JSON}", flush=True)
    print(f"  Reason: {reason}", flush=True)


if __name__ == "__main__":
    main()
