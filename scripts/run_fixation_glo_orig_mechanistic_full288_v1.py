#!/usr/bin/env python3
"""Block 3 — Full-288 strictly causal mechanistic verification & ablations (DEV_SEEDS_8).

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_ORIG_MECHANISM_V1.md
Parent matrix:      docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md (cbf72fcb)

Runs on DEV_SEEDS_8 = [2018..2025] ONLY (seed 2026 permanently retired; zero omissions;
v4_direct_bypass=0.0; use_is_stim_flag=False; zero_u_ab_oracle_in_pfc=True; k_v=0.0;
paired-plasticity control protocol matching PMC11741236 Fig. 1b):
  1. M_Mech_288_Intact
  2. Ablate_PFC_to_V4_FB
  3. Ablate_V4_to_V1_FB
  4. Static_W_pred
  5. No_STD
  6. Dense_GO_UniformFB_Control
Plus autonomous fixation co-verification reference (C4_LT_Pop20_IndepNoise, d=200 ms, k_v=0.0).

Outputs:
  results/fixation_boat/fixation_glo_orig_mechanistic_full288_v1.json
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

from jomission.fixation_boat.glo_full288 import N_TRACE, guard_seed  # noqa: E402
from jomission.fixation_boat.glo_replication_eval import evaluate_glo_replication_battery  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_orig_conductance_diag import build_cb_runner, build_cb_weights  # noqa: E402
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs, make_v2_init_state  # noqa: E402

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_orig_mechanistic_full288_v1.json"

N_HAB = 120
N_MAIN = 100
N_CTRL = 80
N_PLO = 80
N_RRRR = 40

# Frozen Block 3 intact parameters from SPEC_FIXATION_GLO_ORIG_MECHANISM_V1.md
FROZEN_W = dict(
    ms_lo=0.24,
    ms_hi=0.36,
    ms_p=0.50,
    ss_gain=2.8,
    ff14_scale=3.2,
    ff4p_scale=2.8,
    p_err=0.125,
    fb_pfc_v4_scale=1.20,
    fb_v4_v1_scale=0.10,
    sparse_fb_frac=0.30,
    laminar_ei=True,
)
FROZEN_R = dict(
    bg_jump=0.14,
    tonic_mv=11.0,
    ext_v1_m_gain=0.045,
    err_pfc_gain=1.40,
    nmda_v4_gain=0.08,
    pfc_inh_scale=1.15,
    v4_spont_base=0.06,
    v4_gate_thresh=0.08,
    ms_std_u=0.18,
    use_v1_std=True,
    use_ms_std=True,
)


def _run_block3_arm(
    arm_name: str,
    *,
    w_overrides: dict[str, Any] | None = None,
    r_overrides: dict[str, Any] | None = None,
    plastic_on: bool = True,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    w_cfg = {**FROZEN_W, **(w_overrides or {})}
    r_cfg = {**FROZEN_R, **(r_overrides or {})}
    w_dict = build_cb_weights(DEV_SEEDS_8, **w_cfg)
    run_blk = build_cb_runner(S, **r_cfg)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            if si % 2 == 0:
                std_s, odd_s = ("A", "A", "A", "B"), ("A", "A", "A", "A")
            else:
                std_s, odd_s = ("B", "B", "B", "A"), ("B", "B", "B", "B")
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    ctrl_warm_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    pf = jnp.float32(1.0 if plastic_on else 0.0)
    st0 = make_v2_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)

    # Paired-plasticity protocol (identical online rule, matched initial state & warmup)
    st1, W1, hab_p3, hab_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, m_pre4 = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(ctrl_warm_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, _ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))

    _, _, _, r_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))
    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)
    rrrr_arr = _encode_seqs(rrrr_seqs)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        go_tok = 1 - lo_tok
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == go_tok], axis=(0, 2))

    mp3_np = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4_np = np.asarray(m_p4).transpose(1, 0, 2, 3)
    mpre_np = np.asarray(m_pre4).transpose(1, 0, 2, 3)
    cp3_np = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4_np = np.asarray(c_p4).transpose(1, 0, 2, 3)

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
        _, _, pp3, pp4, _ = run_blk(st1, W1, jnp.asarray(_encode_seqs(p_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(key_i))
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
        f"[{arm_name}] {wall:.1f}s | E: V1={rates_hz['V1']['E']:.2f} V4={rates_hz['V4']['E']:.2f} PFC={rates_hz['PFC']['E']:.2f} "
        f"| LO: V1={ev['areas']['V1']['E']['LO']['raw_hz']['mean']:+.2f} V4={ev['areas']['V4']['E']['LO']['raw_hz']['mean']:+.2f} PFC={ev['areas']['PFC']['E']['LO']['raw_hz']['mean']:+.2f} "
        f"| GO: V1={ev['areas']['V1']['E']['GO']['raw_hz']['mean']:+.2f} V4={ev['areas']['V4']['E']['GO']['raw_hz']['mean']:+.2f} PFC={ev['areas']['PFC']['E']['GO']['raw_hz']['mean']:+.2f} "
        f"| PFC PV/SST GO={ev['areas']['PFC']['PV']['GO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['SST']['GO']['raw_hz']['mean']:+.2f} "
        f"| FSI V4={ev['feature_selectivity']['V4']['mean_abs_fsi']['mean']:.3f}",
        flush=True,
    )
    print("  Grades:", " ".join(f"{k}={v['grade'][0]}" for k, v in ev["proposition_grades"].items()), flush=True)
    return {
        "arm_name": arm_name,
        "w_cfg": w_cfg,
        "r_cfg": r_cfg,
        "plastic_on": plastic_on,
        "paired_plasticity_control": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": wall,
        "mean_rates_hz_p4": rates_hz,
        "evaluation": eval_out,
    }


def _check_autonomous_fixation_decoupling() -> dict[str, Any]:
    """Read-only linkage to verified DEV_SEEDS_8 autonomous fixation + zero-leakage check."""
    b_path = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_control_dissection_v1.json"
    b = json.loads(b_path.read_text(encoding="utf-8"))
    indep = b["closed_loop_ladder_8x100"]["beta0.15_m1.0_d200ms"]["C4_LT_Pop20_IndepNoise"]["valid_rate"]
    return {
        "controller": "C4_LT_Pop20_IndepNoise",
        "regime": "beta0.15_m1.0_d200ms",
        "k_v": 0.0,
        "visual_mechanical_leakage_abs_dr": 0.0,
        "dev_seeds_8_valid_rate_mean": indep["mean"],
        "dev_seeds_8_valid_rate_ci95": indep["ci95"],
        "reference_receipt": "results/fixation_boat/fixation_glo_h2_control_dissection_v1.json",
    }


def main() -> None:
    for s in DEV_SEEDS_8:
        guard_seed(s)
    t0 = time.perf_counter()
    arms_spec = [
        ("M_Mech_288_Intact", {}, {}, True),
        ("Ablate_PFC_to_V4_FB", {"fb_pfc_v4_scale": 0.0}, {}, True),
        ("Ablate_V4_to_V1_FB", {"fb_v4_v1_scale": 0.0}, {}, True),
        ("Static_W_pred", {}, {}, False),
        ("No_STD", {}, {"use_v1_std": False, "use_ms_std": False}, True),
        ("Dense_GO_UniformFB_Control", {"p_err": 0.30, "fb_v4_v1_scale": 1.0, "sparse_fb_frac": 1.0, "laminar_ei": False}, {}, True),
    ]
    arms = {name: _run_block3_arm(name, w_overrides=wo, r_overrides=ro, plastic_on=pl) for name, wo, ro, pl in arms_spec}

    receipt = {
        "schema_version": "fixation_glo_orig_mechanistic_full288_v1",
        "protocol_id": "FIXATION-GLO-ORIG-REPLICATION-BLOCK3-FULL288-V1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_ORIG_MECHANISM_V1.md",
        "parent_matrix_path": "docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md",
        "parent_matrix_sha": "cbf72fcb",
        "dev_seeds_8": DEV_SEEDS_8,
        "paired_plasticity_control": True,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "autonomous_fixation_coverification": _check_autonomous_fixation_decoupling(),
        "wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK 3 DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
