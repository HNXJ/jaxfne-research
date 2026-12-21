#!/usr/bin/env python3
"""Block 6 — Full-288 Biological Replication P1-P10 & Ablations (DEV_SEEDS_8).

Runs the single pre-registered minimal Block 5 winner (`B5_B_Cascade_Only`:
2-stage continuous-time cascade C3, positive-only err_pos, FROZEN_W/R, zero
V1 weight modifications) across DEV_SEEDS_8 = [2018..2025] with full hardened
PMC11741236 evaluation battery (P1-P10, calibrated split-half null GO
prevalence, LO-GO latency interaction, Granger causality, E/PV/SST recruitment).

Arms (6):
  1. M_Block6_Intact            (B5_B_Cascade_Only: frozen winner)
  2. Ablate_PFC_to_V4_FB        (fb_pfc_v4_scale = 0.0)
  3. Ablate_V4_to_V1_FB         (fb_v4_v1_scale = 0.0)
  4. Static_W_pred              (plastic_on = False)
  5. No_STD_ConductanceMatched  (x_std, x_ms frozen at active-channel stimulus-on means from M_Block6_Intact)
  6. SingleStage_Trace_Control  (use_cascade = False, exact Block 3 1-stage z_slow)

Hard boundaries:
  - DEV_SEEDS_8 ONLY (seed 2026 permanently retired)
  - zero_omissions_verified = True (OGLO firewall locked)
  - use_is_stim_flag = False, zero trial resets, v4_direct_bypass = 0.0,
    zero_u_ab_oracle_in_pfc = True, k_v = 0.0, paired-plasticity control.

Outputs:
  results/fixation_boat/fixation_glo_block6_replication_v1.json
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
from jomission.fixation_boat.glo_replication_eval import evaluate_glo_replication_battery  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_block5_screen import build_b5_runner, build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    FROZEN_R,
    FROZEN_W,
    N_CTRL,
    N_HAB,
    N_MAIN,
    N_PLO,
    N_RRRR,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block6_replication_v1.json"
BLOCK3_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_orig_mechanistic_full288_v1.json"


def _run_block6_arm(
    arm_name: str,
    *,
    w_kwargs: dict[str, Any] | None = None,
    r_kwargs: dict[str, Any] | None = None,
    plastic_on: bool = True,
) -> tuple[dict[str, Any], float, float]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    w_cfg = w_kwargs or {}
    r_cfg = {"use_cascade": True, "use_dual_sign_pe": False, "return_pre4": True, **(r_kwargs or {})}
    w_dict = build_b5_weights(DEV_SEEDS_8, **w_cfg)
    run_blk = build_b5_runner(S, **r_cfg)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    ctrl_warm_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    pf = jnp.float32(1.0 if plastic_on else 0.0)
    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)

    # Paired-plasticity protocol
    st1, W1, hab_p3, hab_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, h3_m, h4_m, xs4_m, xm4_m, m_pre4 = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(ctrl_warm_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, *_ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))
    _, _, _, r_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3_np = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4_np = np.asarray(m_p4).transpose(1, 0, 2, 3)
    mpre_np = np.asarray(m_pre4).transpose(1, 0, 2, 3)
    cp3_np = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4_np = np.asarray(c_p4).transpose(1, 0, 2, 3)

    # Active-channel mean stimulus-on x_std and x_ms (for No_STD_ConductanceMatched)
    xs4_np = np.asarray(xs4_m).transpose(1, 0, 2)  # (S, N_MAIN, 2)
    xm4_np = np.asarray(xm4_m).transpose(1, 0, 2)
    xs_act = float(np.mean([np.mean(xs4_np[si, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))
    xm_act = float(np.mean([np.mean(xm4_np[si, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))

    # h_pre cosine similarity between P3 and P4
    h3n = np.asarray(h3_m).transpose(1, 0, 2)
    h4n = np.asarray(h4_m).transpose(1, 0, 2)
    cos34_vals = []
    for si in range(S):
        for ti in range(N_MAIN):
            a, b = h3n[si, ti], h4n[si, ti]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                cos34_vals.append(float(np.dot(a, b) / (na * nb)))
    cos34_mean = float(np.mean(cos34_vals)) if cos34_vals else 0.0

    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)
    rrrr_arr = _encode_seqs(rrrr_seqs)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == (1 - lo_tok)], axis=(0, 2))

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    plo_means_hz: dict[str, dict[str, list[float]]] = {a: {"100": [], "80": [], "12.5": []} for a in ("V1", "V4", "PFC")}
    c_arr_lo_mean = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        lo_idx = slice(ai * 96, ai * 96 + 72)
        c_arr_lo_mean[a] = np.array([
            float(np.mean(cp4_np[si, ctrl_is_lo_ctrl[si], lo_idx, :] - cp3_np[si, ctrl_is_lo_ctrl[si], lo_idx, :]))
            for si in range(S)
        ])

    for p_lbl, p_val, key_i in (("100", 1.00, 501), ("80", 0.80, 502), ("12.5", 0.125, 503)):
        if p_lbl == "80":
            for ai, a in enumerate(("V1", "V4", "PFC")):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                plo_means_hz[a][p_lbl] = [
                    float(np.mean(mp4_np[si, main_is_lo[si], lo_idx, :] - mp3_np[si, main_is_lo[si], lo_idx, :])) - c_arr_lo_mean[a][si]
                    for si in range(S)
                ]
            continue
        p_seqs = _gen("main", N_PLO, 55000 + key_i, lo_prob=p_val)
        _, _, pp3, pp4, *_ = run_blk(st1, W1, jnp.asarray(_encode_seqs(p_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(key_i))
        pp3_np = np.asarray(pp3).transpose(1, 0, 2, 3)
        pp4_np = np.asarray(pp4).transpose(1, 0, 2, 3)
        for si in range(S):
            std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
            is_lo = np.array([s == std_s for s in p_seqs[si]], dtype=bool)
            for ai, a in enumerate(("V1", "V4", "PFC")):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                v = float(np.mean(pp4_np[si, is_lo, lo_idx, :] - pp3_np[si, is_lo, lo_idx, :])) - c_arr_lo_mean[a][si] if np.any(is_lo) else 0.0
                plo_means_hz[a][p_lbl].append(v)

    hp3_np = np.asarray(hab_p3).transpose(1, 0, 2, 3)
    hp4_np = np.asarray(hab_p4).transpose(1, 0, 2, 3)
    hab_adapt = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        idx = slice(ai * 96, ai * 96 + 72)
        f20 = np.mean(hp4_np[:, :20, idx, :] - hp3_np[:, :20, idx, :], axis=(1, 2, 3))
        l20 = np.mean(hp4_np[:, -20:, idx, :] - hp3_np[:, -20:, idx, :], axis=(1, 2, 3))
        hab_adapt[a] = {"first20_hz": float(np.mean(f20)), "last20_hz": float(np.mean(l20)), "delta_hz": float(np.mean(l20 - f20))}

    eval_out = evaluate_glo_replication_battery(
        main_p3=mp3_np,
        main_p4=mp4_np,
        main_pre4=mpre_np,
        main_is_lo=main_is_lo,
        ctrl_p3=cp3_np,
        ctrl_p4=cp4_np,
        ctrl_is_lo_ctrl=ctrl_is_lo_ctrl,
        plo_means_hz=plo_means_hz,
        fsi_r_lo=fsi_lo,
        fsi_r_go=fsi_go,
        hab_p4_minus_p3_first_vs_last=hab_adapt,
        n_perm=500,
        rng_seed=12345,
    )

    rates_hz = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        off = ai * 96
        rates_hz[a] = {
            "E": float(np.mean(mp4_np[:, :, off : off + 72, :])),
            "PV": float(np.mean(mp4_np[:, :, off + 72 : off + 84, :])),
            "SST": float(np.mean(mp4_np[:, :, off + 84 : off + 96, :])),
        }

    wall = float(time.perf_counter() - t0)
    ev = eval_out
    print(
        f"[{arm_name:26s}] {wall:.1f}s | cos34={cos34_mean:.3f} | "
        f"LO V1/V4/PFC={ev['areas']['V1']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['V4']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['E']['LO']['raw_hz']['mean']:+.2f} | "
        f"GO V1/V4/PFC={ev['areas']['V1']['E']['GO']['raw_hz']['mean']:+.2f}/{ev['areas']['V4']['E']['GO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['E']['GO']['raw_hz']['mean']:+.2f} "
        f"(p={ev['areas']['PFC']['E']['GO']['raw_hz']['exact_sign_flip_p_two_sided']:.4f}) | "
        f"exc%={ev['calibrated_null_go_prev']['PFC']['excess_over_null_pct_any']['mean']:+.1f}% | "
        f"FSI V4={ev['feature_selectivity']['V4']['mean_abs_fsi']['mean']:.3f}",
        flush=True,
    )
    print("  Grades:", " ".join(f"{k}={v['grade']}" for k, v in ev["proposition_grades"].items()), flush=True)
    return (
        {
            "arm_name": arm_name,
            "w_cfg": {**FROZEN_W, **w_cfg},
            "r_cfg": {**FROZEN_R, **r_cfg},
            "plastic_on": plastic_on,
            "paired_plasticity_control": True,
            "v4_direct_bypass": 0.0,
            "use_is_stim_flag": False,
            "zero_u_ab_oracle_in_pfc": True,
            "k_v_neural_arms": 0.0,
            "wall_clock_s": wall,
            "cos_h_P3_P4": cos34_mean,
            "mean_rates_hz_p4": rates_hz,
            "active_x_std_mean": xs_act,
            "active_x_ms_mean": xm_act,
            "evaluation": eval_out,
        },
        xs_act,
        xm_act,
    )


def main() -> None:
    t0 = time.perf_counter()
    arms_out: dict[str, Any] = {}

    intact, xs_act, xm_act = _run_block6_arm("M_Block6_Intact")
    arms_out["M_Block6_Intact"] = intact
    print(f"[Block 6] Measured active-channel stimulus-on means from Intact: x_std={xs_act:.4f}, x_ms={xm_act:.4f}", flush=True)

    specs = [
        ("Ablate_PFC_to_V4_FB", {"fb_pfc_v4_scale": 0.0}, {}, True),
        ("Ablate_V4_to_V1_FB", {"fb_v4_v1_scale": 0.0}, {}, True),
        ("Static_W_pred", {}, {}, False),
        ("No_STD_ConductanceMatched", {}, {"fixed_x_std": xs_act, "fixed_x_ms": xm_act}, True),
        ("SingleStage_Trace_Control", {}, {"use_cascade": False}, True),
    ]
    for nm, wk, rk, pl in specs:
        res, _, _ = _run_block6_arm(nm, w_kwargs=wk, r_kwargs=rk, plastic_on=pl)
        arms_out[nm] = res

    # Reuse exact verified autonomous fixation co-verification reference from Block 3
    b3 = json.loads(BLOCK3_JSON.read_text(encoding="utf-8"))
    af = b3["autonomous_fixation_coverification"]

    payload = {
        "schema_version": "fixation_glo_block6_replication_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK5_REPAIR.md",
        "selected_winner_from_block5": "B5_B_Cascade_Only",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "pre4_note": "gc baseline uses exact last 10 bins (100 ms) of blank gap d3 (-100..0 ms pre-P4)",
        "wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms_out,
        "autonomous_fixation_coverification": af,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 6 DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
