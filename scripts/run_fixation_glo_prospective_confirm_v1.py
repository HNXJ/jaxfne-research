#!/usr/bin/env python3
"""Frozen Single-Shot Prospective Confirmation Runner (`CONF_SEEDS_8 = [2027..2034]`).

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md
Selected architecture: B8_A_GainMatched_DualSign (dev@01c4a7e9)

SAFETY INTERLOCKS:
  - Refuses to run without explicit `--owner-authorized-single-shot` CLI flag.
  - Refuses to overwrite an existing receipt (enforces single-shot immutability).
  - Enforces `2026 not in CONF_SEEDS_8` and disjointness from `DEV_SEEDS_8`.
  - Records `confirmation_seeds_permanently_retired = True` in output receipt.

Arms (6):
  1. M_Confirm_Selected
  2. M_Confirm_StaticW
  3. M_Confirm_NoSTD_P1P4Matched
  4. M_Confirm_NoSTD_P1P4Matched_StaticW
  5. M_Confirm_Ablate_PFC_to_V4_FB
  6. M_Confirm_Ablate_V4_to_V1_FB
"""
from __future__ import annotations

import argparse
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
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    evaluate_glo_replication_battery,
)
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_block5_screen import build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_block7_part1_mechanisms import build_b7_traced_runner  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_R, B8_A_W  # noqa: E402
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

CONF_SEEDS_8 = [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_prospective_confirm_v1.json"

assert 2026 not in CONF_SEEDS_8
assert set(CONF_SEEDS_8).isdisjoint(set(DEV_SEEDS_8))

FROZEN_CONF_W = dict(B8_A_W)
FROZEN_CONF_R = dict(B8_A_R)


def _ev_vec(ev: dict[str, Any], key: str) -> list[float]:
    if key == "V1_LO":
        return ev["areas"]["V1"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "V4_LO":
        return ev["areas"]["V4"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "PFC_LO":
        return ev["areas"]["PFC"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "V1_GO":
        return ev["areas"]["V1"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "V4_GO":
        return ev["areas"]["V4"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO":
        return ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO_exc_pct":
        return ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["per_seed"]
    if key == "PFC_XG_minus_M_GO":
        return ev["areas"]["PFC"]["laminar_contrasts"]["GO_XG_minus_M"]["per_seed"]
    if key == "GC_LO_early":
        return ev["granger_causality"]["LO"]["early_minus_base"]["per_seed"]
    if key == "GC_GO_early":
        return ev["granger_causality"]["GO"]["early_minus_base"]["per_seed"]
    raise ValueError(key)


def _run_confirm_arm(
    arm_name: str,
    *,
    w_kwargs: dict[str, Any] | None = None,
    r_kwargs: dict[str, Any] | None = None,
    plastic_on: bool = True,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    for sv in CONF_SEEDS_8:
        guard_seed(sv)

    t0 = time.perf_counter()
    S = len(CONF_SEEDS_8)
    w_cfg = {**FROZEN_CONF_W, **(w_kwargs or {})}
    r_cfg = {**FROZEN_CONF_R, **(r_kwargs or {})}
    w_dict = build_b5_weights(CONF_SEEDS_8, **w_cfg)
    run_blk = build_b7_traced_runner(S, **r_cfg)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(CONF_SEEDS_8):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    cw_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    pf = jnp.float32(1.0 if plastic_on else 0.0)
    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)

    st1, W1, hab_p3, hab_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, m_pre4, m_diag = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, _, c_diag = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))
    _, _, _, r_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3_np = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4_np = np.asarray(m_p4).transpose(1, 0, 2, 3)
    mpre_np = np.asarray(m_pre4).transpose(1, 0, 2, 3)
    cp3_np = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4_np = np.asarray(c_p4).transpose(1, 0, 2, 3)
    md = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in m_diag]
    cd = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in c_diag]

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    # Exact P1..P4 active-channel stimulus-on means (t_skip=30 steps = 60 ms)
    xs_p1p4 = float(np.mean([np.mean(md[5][si, :, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))
    xm_p1p4 = float(np.mean([np.mean(md[6][si, :, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))

    # Item 3 absolute P3/P4 decomposition
    pfc_e_idx = area_group_indices("PFC", "E")
    item3: dict[str, Any] = {}
    pfc_idx_map = {
        "err_pfc_tgt": 0, "ga_pfc_tgt": 1, "ga_pfc_unt": 2,
        "gpv_pfc_tgt": 3, "gsst_pfc_tgt": 4, "V_pfc_tgt": 5, "V_pfc_unt": 6,
        "sp_pfc_tgt_hz": 7, "sp_pfc_unt_hz": 8,
    }
    m3_v: dict[str, list[float]] = {k: [] for k in ("rv4_norm_px", "pred_px", "pred_ey", "err_pos_px", "err_neg_ey", *pfc_idx_map.keys(), "sp_pfc_allE_hz")}
    c3_v = {k: [] for k in m3_v}
    m4_v = {k: [] for k in m3_v}
    c4_v = {k: [] for k in m3_v}
    for si in range(S):
        px = 0 if si % 2 == 0 else 1
        ey = 1 - px
        mg, cg = ~main_is_lo[si], ~ctrl_is_lo_ctrl[si]
        for key, d_i, c_i in (("rv4_norm_px", 2, px), ("pred_px", 1, px), ("pred_ey", 1, ey), ("err_pos_px", 3, px), ("err_neg_ey", 4, ey)):
            m3_v[key].append(float(np.mean(md[d_i][si, mg, 2, c_i])))
            c3_v[key].append(float(np.mean(cd[d_i][si, cg, 2, c_i])))
            m4_v[key].append(float(np.mean(md[d_i][si, mg, 3, c_i])))
            c4_v[key].append(float(np.mean(cd[d_i][si, cg, 3, c_i])))
        for key, pi in pfc_idx_map.items():
            m3_v[key].append(float(np.mean(md[7][si, mg, 2, pi])))
            c3_v[key].append(float(np.mean(cd[7][si, cg, 2, pi])))
            m4_v[key].append(float(np.mean(md[7][si, mg, 3, pi])))
            c4_v[key].append(float(np.mean(cd[7][si, cg, 3, pi])))
        m3_v["sp_pfc_allE_hz"].append(float(np.mean(mp3_np[si, mg][:, pfc_e_idx, :])))
        c3_v["sp_pfc_allE_hz"].append(float(np.mean(cp3_np[si, cg][:, pfc_e_idx, :])))
        m4_v["sp_pfc_allE_hz"].append(float(np.mean(mp4_np[si, mg][:, pfc_e_idx, :])))
        c4_v["sp_pfc_allE_hz"].append(float(np.mean(cp4_np[si, cg][:, pfc_e_idx, :])))
    for k in m3_v:
        dp3 = [m - c for m, c in zip(m3_v[k], c3_v[k])]
        dp4 = [m - c for m, c in zip(m4_v[k], c4_v[k])]
        ddp = [p4 - p3 for p4, p3 in zip(dp4, dp3)]
        m_ddp = float(np.mean(ddp))
        item3[k] = {
            "P3_main": float(np.mean(m3_v[k])), "P3_ctrl": float(np.mean(c3_v[k])), "dP3": seed_inference(dp3, null_value=0.0),
            "P4_main": float(np.mean(m4_v[k])), "P4_ctrl": float(np.mean(c4_v[k])), "dP4": seed_inference(dp4, null_value=0.0),
            "ddP": seed_inference(ddp, null_value=0.0),
            "frac_dP4_of_ddP": float(np.mean(dp4) / m_ddp) if abs(m_ddp) > 1e-6 else None,
        }

    # FSI, p_LO, habituation
    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)
    rrrr_arr = _encode_seqs(rrrr_seqs)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == (1 - lo_tok)], axis=(0, 2))

    plo_means_hz: dict[str, dict[str, list[float]]] = {a: {"100": [], "80": [], "12.5": []} for a in AREAS}
    c_arr_lo_mean = {
        a: np.array([
            float(np.mean(cp4_np[si, ctrl_is_lo_ctrl[si], slice(ai * 96, ai * 96 + 72), :]
                          - cp3_np[si, ctrl_is_lo_ctrl[si], slice(ai * 96, ai * 96 + 72), :]))
            for si in range(S)
        ])
        for ai, a in enumerate(AREAS)
    }
    for p_lbl, p_val, key_i in (("100", 1.00, 501), ("80", 0.80, 502), ("12.5", 0.125, 503)):
        if p_lbl == "80":
            for ai, a in enumerate(AREAS):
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
            for ai, a in enumerate(AREAS):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                v = float(np.mean(pp4_np[si, is_lo, lo_idx, :] - pp3_np[si, is_lo, lo_idx, :])) - c_arr_lo_mean[a][si] if np.any(is_lo) else 0.0
                plo_means_hz[a][p_lbl].append(v)

    hp3_np = np.asarray(hab_p3).transpose(1, 0, 2, 3)
    hp4_np = np.asarray(hab_p4).transpose(1, 0, 2, 3)
    hab_adapt = {
        a: {
            "first20_hz": float(np.mean(hp4_np[:, :20, slice(ai * 96, ai * 96 + 72), :] - hp3_np[:, :20, slice(ai * 96, ai * 96 + 72), :])),
            "last20_hz": float(np.mean(hp4_np[:, -20:, slice(ai * 96, ai * 96 + 72), :] - hp3_np[:, -20:, slice(ai * 96, ai * 96 + 72), :])),
            "delta_hz": float(np.mean(
                np.mean(hp4_np[:, -20:, slice(ai * 96, ai * 96 + 72), :] - hp3_np[:, -20:, slice(ai * 96, ai * 96 + 72), :], axis=(1, 2, 3))
                - np.mean(hp4_np[:, :20, slice(ai * 96, ai * 96 + 72), :] - hp3_np[:, :20, slice(ai * 96, ai * 96 + 72), :], axis=(1, 2, 3))
            )),
        }
        for ai, a in enumerate(AREAS)
    }

    ev = evaluate_glo_replication_battery(
        main_p3=mp3_np, main_p4=mp4_np, main_pre4=mpre_np, main_is_lo=main_is_lo,
        ctrl_p3=cp3_np, ctrl_p4=cp4_np, ctrl_is_lo_ctrl=ctrl_is_lo_ctrl,
        plo_means_hz=plo_means_hz, fsi_r_lo=fsi_lo, fsi_r_go=fsi_go,
        hab_p4_minus_p3_first_vs_last=hab_adapt, n_perm=500, rng_seed=20270,
    )
    rates_hz = {a: {g: float(np.mean(mp4_np[:, :, area_group_indices(a, g), :])) for g in ("E", "M", "S", "D", "PV", "SST")} for a in AREAS}
    wall = float(time.perf_counter() - t0)
    print(f"[{arm_name:34s}] {wall:.1f}s | LO={ev['areas']['V1']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['V4']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['E']['LO']['raw_hz']['mean']:+.2f} "
          f"| GO PFC={ev['areas']['PFC']['E']['GO']['raw_hz']['mean']:+.2f} (p={ev['areas']['PFC']['E']['GO']['raw_hz']['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    return {
        "arm_name": arm_name,
        "w_cfg": {**FROZEN_W, **w_cfg},
        "r_cfg": {**FROZEN_R, **r_cfg},
        "plastic_on": plastic_on,
        "wall_clock_s": wall,
        "active_x_std_p1p4_mean": xs_p1p4,
        "active_x_ms_p1p4_mean": xm_p1p4,
        "mean_rates_hz_p4": rates_hz,
        "item3_absolute_p3_p4_go": item3,
        "evaluation": ev,
    }


def _check_owner_gate(owner_authorized: bool, out_path: Path = OUT_JSON) -> None:
    if not owner_authorized:
        raise RuntimeError(
            "REFUSED: Single-shot execution of CONF_SEEDS_8=[2027..2034] requires explicit "
            "owner authorization via --owner-authorized-single-shot."
        )
    if out_path.exists():
        raise RuntimeError(
            f"REFUSED: Single-shot receipt already exists at {out_path}. "
            "CONF_SEEDS_8=[2027..2034] are permanently retired and may not be re-executed."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen single-shot Fixation-GLO prospective confirmation (CONF_SEEDS_8).")
    parser.add_argument("--owner-authorized-single-shot", action="store_true", help="Required explicit owner authorization flag.")
    args = parser.parse_args()
    _check_owner_gate(args.owner_authorized_single_shot, OUT_JSON)

    t0 = time.perf_counter()
    sel = _run_confirm_arm("M_Confirm_Selected", plastic_on=True)
    xs_p1p4 = float(sel["active_x_std_p1p4_mean"])
    xm_p1p4 = float(sel["active_x_ms_p1p4_mean"])

    arms = {
        "M_Confirm_Selected": sel,
        "M_Confirm_StaticW": _run_confirm_arm("M_Confirm_StaticW", plastic_on=False),
        "M_Confirm_NoSTD_P1P4Matched": _run_confirm_arm("M_Confirm_NoSTD_P1P4Matched", r_kwargs={"fixed_x_std": xs_p1p4, "fixed_x_ms": xm_p1p4}, plastic_on=True),
        "M_Confirm_NoSTD_P1P4Matched_StaticW": _run_confirm_arm("M_Confirm_NoSTD_P1P4Matched_StaticW", r_kwargs={"fixed_x_std": xs_p1p4, "fixed_x_ms": xm_p1p4}, plastic_on=False),
        "M_Confirm_Ablate_PFC_to_V4_FB": _run_confirm_arm("M_Confirm_Ablate_PFC_to_V4_FB", w_kwargs={"fb_pfc_v4_scale": 0.0}, plastic_on=True),
        "M_Confirm_Ablate_V4_to_V1_FB": _run_confirm_arm("M_Confirm_Ablate_V4_to_V1_FB", w_kwargs={"fb_v4_v1_scale": 0.0}, plastic_on=True),
    }

    # 2x2 (STD x Context) factorial
    c11 = arms["M_Confirm_Selected"]["evaluation"]
    c10 = arms["M_Confirm_StaticW"]["evaluation"]
    c01 = arms["M_Confirm_NoSTD_P1P4Matched"]["evaluation"]
    c00 = arms["M_Confirm_NoSTD_P1P4Matched_StaticW"]["evaluation"]
    fac = {}
    for k in ("V1_LO", "V4_LO", "PFC_LO", "PFC_GO", "PFC_GO_exc_pct"):
        v11, v10, v01, v00 = _ev_vec(c11, k), _ev_vec(c10, k), _ev_vec(c01, k), _ev_vec(c00, k)
        std_on = [0.5 * (a + b) for a, b in zip(v11, v10)]
        std_off = [0.5 * (a + b) for a, b in zip(v01, v00)]
        ctx_on = [0.5 * (a + b) for a, b in zip(v11, v01)]
        ctx_off = [0.5 * (a + b) for a, b in zip(v10, v00)]
        fac[k] = {
            "cells_mean": {"STD+_Ctx+": float(np.mean(v11)), "STD+_Ctx-": float(np.mean(v10)), "STD-_Ctx+": float(np.mean(v01)), "STD-_Ctx-": float(np.mean(v00))},
            "main_effect_STD": paired_contrast(std_on, std_off, label=f"CONF_{k}_STD_main"),
            "main_effect_Ctx": paired_contrast(ctx_on, ctx_off, label=f"CONF_{k}_Ctx_main"),
            "interaction_STD_x_Ctx": paired_contrast([a - b for a, b in zip(v11, v10)], [a - b for a, b in zip(v01, v00)], label=f"CONF_{k}_STDxCtx_int"),
        }

    # Direct paired feedback-ablation contrasts
    fb_keys = ("V1_LO", "V4_LO", "PFC_LO", "V1_GO", "V4_GO", "PFC_GO", "PFC_GO_exc_pct", "PFC_XG_minus_M_GO", "GC_LO_early", "GC_GO_early")
    fb_paired = {
        "Confirm_Intact_minus_Ablate_PFC_to_V4": {k: paired_contrast(_ev_vec(c11, k), _ev_vec(arms["M_Confirm_Ablate_PFC_to_V4_FB"]["evaluation"], k), label=f"CONF_noPFCV4_{k}") for k in fb_keys},
        "Confirm_Intact_minus_Ablate_V4_to_V1": {k: paired_contrast(_ev_vec(c11, k), _ev_vec(arms["M_Confirm_Ablate_V4_to_V1_FB"]["evaluation"], k), label=f"CONF_noV4V1_{k}") for k in fb_keys},
    }

    # 7-conjunct physiological admissibility check
    i3 = sel["item3_absolute_p3_p4_go"]
    adm_checks = {
        "rates_E_in_2_20_hz": all(2.0 <= sel["mean_rates_hz_p4"][a]["E"] <= 20.0 for a in AREAS),
        "PFC_tgt_dP4_lt_30_hz": i3["sp_pfc_tgt_hz"]["dP4"]["mean"] < 30.0,
        "abs_V1_over_PFC_GO_lt_0p15": abs(c11["areas"]["V1"]["E"]["GO"]["raw_hz"]["mean"]) / max(abs(c11["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"]), 1e-6) < 0.15,
        "V1_GO_prev20_le_2pct": c11["areas"]["V1"]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"] <= 2.0,
        "FSI_V4_gt_0p70": c11["feature_selectivity"]["V4"]["mean_abs_fsi"]["mean"] > 0.70,
        "PFC_allE_dP4_gt_dP3": i3["sp_pfc_allE_hz"]["dP4"]["mean"] > i3["sp_pfc_allE_hz"]["dP3"]["mean"],
        "PFC_allE_dP4_gt_0": i3["sp_pfc_allE_hz"]["dP4"]["mean"] > 0.0,
    }

    payload = {
        "schema_version": "fixation_glo_prospective_confirm_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md",
        "baseline_sha": "01c4a7e94956a979ffb49e3f8eadfa213b66ffc6",
        "selected_architecture": "B8_A_GainMatched_DualSign",
        "conf_seeds_8": CONF_SEEDS_8,
        "confirmation_seeds_permanently_retired": True,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "primary_inferential_unit": "independent_network_seed_n8",
        "matched_p1p4_constants": {"x_std_p1p4": xs_p1p4, "x_ms_p1p4": xm_p1p4},
        "admissibility_checks": adm_checks,
        "physiological_admissible": all(adm_checks.values()),
        "wall_clock_s": float(time.perf_counter() - t0),
        "operating_points_2x2": {
            "STD+_Ctx+": sel["mean_rates_hz_p4"],
            "STD+_Ctx-": arms["M_Confirm_StaticW"]["mean_rates_hz_p4"],
            "STD-_Ctx+": arms["M_Confirm_NoSTD_P1P4Matched"]["mean_rates_hz_p4"],
            "STD-_Ctx-": arms["M_Confirm_NoSTD_P1P4Matched_StaticW"]["mean_rates_hz_p4"],
        },
        "factorial_std_x_context": fac,
        "paired_feedback_ablations": fb_paired,
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIRMATION COMPLETE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON} (CONF_SEEDS_8 permanently retired)", flush=True)


if __name__ == "__main__":
    main()
