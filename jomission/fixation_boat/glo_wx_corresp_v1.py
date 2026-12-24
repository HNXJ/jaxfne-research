"""Post-freeze bounded extension FIXATION-GLO-WX-CORRESP-V1 (P3: V1 S - M).

Spec: docs/programme/SPEC_FIXATION_GLO_WX_CORRESP_V1.md
Disjoint seeds: WX_EXT_DEV_8 = [2050..2057] ONLY (all retired 2018..2042,
                3018..3034, 4018..4034 seeds mechanically refused).
Leaves frozen Fixation-GLO (2f8b1ac9) and its 25-artifact manifest untouched.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.fixation_boat.glo_full288 import N_L
from jomission.fixation_boat.glo_replication_eval import AREAS, area_group_indices, moving_mean_last
from jomission.fixation_boat.glo_stats import seed_inference
from jomission.paradigm.glo_protocols import generate_glo_block_sequences

WX_EXT_DEV_8: list[int] = [2050, 2051, 2052, 2053, 2054, 2055, 2056, 2057]
_FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),  # Fixation S1-S8 held-out seed (locked)
    (2018, 2042),  # GLO dev, seed 2026, CONF_SEEDS_8, PRED_CONF_SEEDS_8
    (3018, 3034),  # 3-area OGLO dev & retired confirm
    (4018, 4034),  # 5-area OGLO dev & locked confirm
)


def validate_wx_ext_dev_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_SEED_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"Seed {sv} forbidden in FIXATION-GLO-WX-CORRESP-V1 (overlaps retired/locked range [{lo}..{hi}])")


def build_wx_weights(
    seeds: list[int],
    *,
    v1_ms_scale: float = 1.0,
    v1_ss_scale: float = 1.0,
    ff14_mult: float = 1.0,
) -> dict[str, Any]:
    """Build B8_A weights with isolated V1 M->S or S->S scaling and optional V1->V4 match."""
    import jax.numpy as jnp

    from run_fixation_glo_block5_screen import build_b5_weights
    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_W

    validate_wx_ext_dev_seeds(seeds)
    w = build_b5_weights(
        seeds,
        ff14_scale=float(FROZEN_W["ff14_scale"]) * float(ff14_mult),
        v1_ms_scale=float(v1_ms_scale),
    )
    if v1_ss_scale != 1.0:
        w_ee0 = np.asarray(w["W_ee_all"][0]).copy()
        w_ee0[:, N_L : 2 * N_L, N_L : 2 * N_L] *= float(v1_ss_scale)
        w["W_ee_all"] = w["W_ee_all"].at[0].set(jnp.asarray(w_ee0))
    return w


def run_wx_corresp_arm(
    arm_name: str,
    seeds: list[int],
    *,
    v1_ms_scale: float = 1.0,
    v1_ss_scale: float = 1.0,
    ff14_mult: float = 1.0,
) -> dict[str, Any]:
    """Run one isolated WX-Corresp v1 arm on fresh WX_EXT_DEV_8 seeds."""
    import jax
    import jax.numpy as jnp

    from run_fixation_glo_block5_screen import make_b5_init_state
    from run_fixation_glo_block7_part1_mechanisms import build_b7_traced_runner
    from run_fixation_glo_orig_mechanistic_full288_v1 import N_CTRL, N_HAB, N_MAIN
    from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs
    from jomission.fixation_boat.glo_full288 import N_TRACE

    validate_wx_ext_dev_seeds(seeds)
    t0 = time.perf_counter()
    S = len(seeds)
    w_dict = build_wx_weights(
        seeds, v1_ms_scale=v1_ms_scale, v1_ss_scale=v1_ss_scale, ff14_mult=ff14_mult
    )
    run_blk = build_b7_traced_runner(S, use_cascade=True, use_dual_sign_pe=True, err_pfc_gain=0.70)

    drv_lut = jnp.array(
        [
            np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
            np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2)),
        ],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(seeds):
            std_s, odd_s = (
                (("A", "A", "A", "B"), ("A", "A", "A", "A"))
                if si % 2 == 0
                else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            )
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    cw_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    pf = jnp.float32(1.0)
    st1, W1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, *_ = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, *_ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))

    # shapes: (n_tr, S, N_TOT, n_bins) -> transpose (S, n_tr, N_TOT, n_bins)
    mp3n = moving_mean_last(np.asarray(m_p3).transpose(1, 0, 2, 3), 5)
    mp4n = moving_mean_last(np.asarray(m_p4).transpose(1, 0, 2, 3), 5)
    cp3n = moving_mean_last(np.asarray(c_p3).transpose(1, 0, 2, 3), 5)
    cp4n = moving_mean_last(np.asarray(c_p4).transpose(1, 0, 2, 3), 5)
    md = mp4n - mp3n
    cd = cp4n - cp3n

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    def _stat(vals: list[float]) -> dict[str, Any]:
        return seed_inference(vals, null_value=0.0, metric_kind="contrast")

    lo_by_area: dict[str, Any] = {}
    go_by_area: dict[str, Any] = {}
    mean_e_p4: dict[str, float] = {}
    for a in AREAS:
        idx_e = area_group_indices(a, "E")
        lo_v = [float(np.mean(md[si, main_is_lo[si]][:, idx_e]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, idx_e])) for si in range(S)]
        go_v = [float(np.mean(md[si, ~main_is_lo[si]][:, idx_e]) - np.mean(cd[si, ~ctrl_is_lo_ctrl[si]][:, idx_e])) for si in range(S)]
        lo_by_area[a] = _stat(lo_v)
        go_by_area[a] = _stat(go_v)
        mean_e_p4[a] = float(np.mean([np.mean(mp4n[si, main_is_lo[si]][:, idx_e]) for si in range(S)]))

    v1_m_idx = area_group_indices("V1", "M")
    v1_s_idx = area_group_indices("V1", "S")
    v1_d_idx = area_group_indices("V1", "D")
    v1_lo_m = [float(np.mean(md[si, main_is_lo[si]][:, v1_m_idx]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, v1_m_idx])) for si in range(S)]
    v1_lo_s = [float(np.mean(md[si, main_is_lo[si]][:, v1_s_idx]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, v1_s_idx])) for si in range(S)]
    v1_lo_d = [float(np.mean(md[si, main_is_lo[si]][:, v1_d_idx]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, v1_d_idx])) for si in range(S)]
    v1_s_minus_m = [v1_lo_s[si] - v1_lo_m[si] for si in range(S)]

    # PFC target dP4
    w_err_pfc_np = np.asarray(w_dict["W_err_pfc"])
    pfc_sd_start = 2 * 96 + 24
    tgt_dp4 = []
    for si in range(S):
        t_mask = np.sum(np.abs(w_err_pfc_np[si]), axis=0) > 1e-6
        t_idx = pfc_sd_start + np.where(t_mask)[0]
        tgt_dp4.append(float(np.mean(mp4n[si, ~main_is_lo[si]][:, t_idx]) - np.mean(cp4n[si, ~ctrl_is_lo_ctrl[si]][:, t_idx])))
    tgt_stat = _stat(tgt_dp4)

    p5_ratio = float(abs(go_by_area["V1"]["mean"]) / max(abs(go_by_area["PFC"]["mean"]), 1e-6))
    guardrails = {
        "rates_E_in_2_20_hz": all(2.0 <= r <= 20.0 for r in mean_e_p4.values()),
        "PFC_tgt_dP4_lt_30_hz": bool(tgt_stat["mean"] < 30.0),
        "p5_v1_go_ratio_lt_0p15": bool(p5_ratio < 0.15),
    }
    guardrails["all_pass"] = bool(all(guardrails.values()))

    wall = float(time.perf_counter() - t0)
    print(
        f"[{arm_name:26s}] {wall:.1f}s | V1_LO(M/S/D/S-M)={np.mean(v1_lo_m):+.2f}/{np.mean(v1_lo_s):+.2f}/{np.mean(v1_lo_d):+.2f}/{np.mean(v1_s_minus_m):+.2f} | "
        f"GO(V1/PFC)={go_by_area['V1']['mean']:+.2f}/{go_by_area['PFC']['mean']:+.2f} (ratio={p5_ratio:.3f}) | "
        f"PFC_tgt_dP4={tgt_stat['mean']:+.2f} | guard={guardrails['all_pass']}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "params": {"v1_ms_scale": v1_ms_scale, "v1_ss_scale": v1_ss_scale, "ff14_mult": ff14_mult},
        "wall_clock_s": wall,
        "mean_rates_e_p4_hz": mean_e_p4,
        "LO_hz": lo_by_area,
        "GO_hz": go_by_area,
        "V1_LO_laminar_hz": {
            "M": _stat(v1_lo_m),
            "S": _stat(v1_lo_s),
            "D": _stat(v1_lo_d),
            "S_minus_M": _stat(v1_s_minus_m),
        },
        "PFC_tgt_dP4_hz": tgt_stat,
        "p5_v1_over_pfc_go_ratio": p5_ratio,
        "guardrails": guardrails,
    }
