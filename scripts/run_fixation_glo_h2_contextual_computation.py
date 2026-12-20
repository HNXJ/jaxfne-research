#!/usr/bin/env python3
"""Fixation-GLO Horizon II — Block D: Contextual Computation & Integrated Control.

Protocol: docs/programme/SPEC_FIXATION_GLO_H2_CONTROL_AND_NETWORK.md (sealed at babea75f).
Strictly DEV_SEEDS_8 = [2018..2025] ONLY; seed 2026 strictly locked; zero omissions.

Tasks (240 trials = 80 ep1 + 80 ep2 reversed + 80 ep3 neutral, i.i.d. Bernoulli):
  D1: 1st_order_80_20 (positive control)
  D2: 2nd_order_p1p3_xor_det & 2nd_order_p1p3_xor_80_20 (H(p4|p1)=H(p4|p3)=1.0 bit)
  D3: nonadj_distractor_p1p3_xor_80_20 (p2 independent distractor; H(p4|p2,p3)=1.0 bit)

Comparators:
  M0_Reactive, M1_ConstCarrier, M2_1DOF_LeakyTracker, M2_Cond_1Step_Tracker,
  M2_Cond_2Step_SufficientTable, M2_MinRNN,
  M4_Static_288, M5_Frozen_Ep1_288, M5_OnlineReplay_288 (genuine online W_p replay),
  M5a_Additive_288, M5b_Conjunctive_288_0ms, M5b_Conjunctive_288_80ms.

Block D-Int:
  Couples strictly causal pre-p4 predictions (s_est-free, k_v=0.0, g_pred=0.35) into
  the best qualified Block B spiking controller on D1 and D2 (only after verifying
  Blocks B and C receipts exist).

Output:
  results/fixation_boat/fixation_glo_h2_contextual_computation_v1.json
"""
from __future__ import annotations

import json
import math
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

from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    assert_omission_free,
    basis_dim,
    build_calibrated_weights,
    build_full288_runner,
    guard_seed,
    make_init_state,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt  # noqa: E402
from jomission.fixation_boat.glo_stats import binary_entropy, paired_contrast, roc_auc, seed_inference  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402

BLOCK_B_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_control_dissection_v1.json"
BLOCK_C_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_full288_stabilization_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_contextual_computation_v1.json"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
G_PRED_INT = 0.35


def _gen_task_stream(seed: int, task_name: str, *, salt: int) -> list[tuple[str, str, str, str]]:
    guard_seed(seed)
    rg = np.random.default_rng(seed + salt)
    stream: list[tuple[str, str, str, str]] = []
    if task_name == "1st_order_80_20":
        p_rule = 0.80
        for _ in range(80):  # ep1: p4 != p3
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = ("B" if p3 == "A" else "A") if (rg.random() < p_rule) else p3
            stream.append((p3, p3, p3, p4))
        for _ in range(80):  # ep2: p4 == p3
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = p3 if (rg.random() < p_rule) else ("B" if p3 == "A" else "A")
            stream.append((p3, p3, p3, p4))
        for _ in range(80):  # ep3: neutral
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = "A" if rg.random() < 0.5 else "B"
            stream.append((p3, p3, p3, p4))
    elif task_name in ("2nd_order_p1p3_xor_det", "2nd_order_p1p3_xor_80_20", "nonadj_distractor_p1p3_xor_80_20"):
        p_rule = 1.0 if task_name.endswith("_det") else 0.80
        indep_p2 = task_name.startswith("nonadj_")
        for _ in range(80):  # ep1: p4 = B iff p1 == p3
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            same = (p1 == p3)
            target = "B" if same else "A"
            p4 = target if (rg.random() < p_rule) else ("A" if target == "B" else "B")
            stream.append((p1, p2, p3, p4))
        for _ in range(80):  # ep2: reversed (p4 = A iff p1 == p3)
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            same = (p1 == p3)
            target = "A" if same else "B"
            p4 = target if (rg.random() < p_rule) else ("A" if target == "B" else "B")
            stream.append((p1, p2, p3, p4))
        for _ in range(80):  # ep3: neutral 50/50
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = "A" if rg.random() < 0.5 else "B"
            stream.append((p1, p2, p3, p4))
    else:
        raise ValueError(f"Unknown task_name: {task_name!r}")
    return stream


def _cond_entropy(y: np.ndarray, keys: list[tuple[int, ...]]) -> float:
    unique_keys = set(keys)
    h = 0.0
    n = float(len(y))
    for k in unique_keys:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        if idx:
            h += (len(idx) / n) * binary_entropy(float(np.mean(y[idx])))
    return float(h)


def _entropy_audit_epoch(epoch_stream: list[tuple[str, str, str, str]]) -> dict[str, float]:
    p1 = [1 if s[0] == "B" else 0 for s in epoch_stream]
    p2 = [1 if s[1] == "B" else 0 for s in epoch_stream]
    p3 = [1 if s[2] == "B" else 0 for s in epoch_stream]
    p4 = np.array([1.0 if s[3] == "B" else 0.0 for s in epoch_stream], dtype=np.float64)
    h_p4 = binary_entropy(float(np.mean(p4)))
    h_p1 = _cond_entropy(p4, [(x,) for x in p1])
    h_p3 = _cond_entropy(p4, [(x,) for x in p3])
    h_p23 = _cond_entropy(p4, list(zip(p2, p3)))
    h_p13 = _cond_entropy(p4, list(zip(p1, p3)))
    if p4.size > 2 and float(np.std(p4[:-1])) > 1e-12 and float(np.std(p4[1:])) > 1e-12:
        rho1 = float(np.corrcoef(p4[:-1], p4[1:])[0, 1])
    else:
        rho1 = 0.0
    return {
        "P_p4_B": float(np.mean(p4)),
        "H_p4_bits": h_p4,
        "H_p4_given_p1_bits": h_p1,
        "H_p4_given_p3_bits": h_p3,
        "H_p4_given_p2p3_bits": h_p23,
        "H_p4_given_p1p3_bits": h_p13,
        "MI_p3_p4_bits": max(0.0, h_p4 - h_p3),
        "MI_p1p3_p4_bits": max(0.0, h_p4 - h_p13),
        "lag1_autocorr_p4": rho1,
    }


def _eval_1step_tracker(stream: list[tuple[str, str, str, str]], alpha: float = 0.15) -> np.ndarray:
    p_b = {"A": 0.5, "B": 0.5}
    ctx = np.zeros(len(stream), dtype=np.float64)
    for ti, seq in enumerate(stream):
        p3 = seq[2]
        ctx[ti] = 2.0 * p_b[p3] - 1.0
        p_b[p3] = (1.0 - alpha) * p_b[p3] + alpha * (1.0 if seq[3] == "B" else 0.0)
    return ctx


def _eval_2step_sufficient_table(stream: list[tuple[str, str, str, str]], alpha: float = 0.15) -> np.ndarray:
    p_b = {(a, b): 0.5 for a in ("A", "B") for b in ("A", "B")}
    ctx = np.zeros(len(stream), dtype=np.float64)
    for ti, seq in enumerate(stream):
        key = (seq[0], seq[2])
        ctx[ti] = 2.0 * p_b[key] - 1.0
        p_b[key] = (1.0 - alpha) * p_b[key] + alpha * (1.0 if seq[3] == "B" else 0.0)
    return ctx


def _eval_min_rnn(stream: list[tuple[str, str, str, str]], seed: int, *, n_hid: int = 8, lr: float = 0.25) -> np.ndarray:
    """Conventional 8-unit leaky tanh RNN with strictly causal online delta readout."""
    rg = np.random.default_rng(seed + 92000)
    W_rec = rg.normal(0.0, 0.45 / math.sqrt(n_hid), size=(n_hid, n_hid))
    W_in = rg.normal(0.0, 0.85, size=(n_hid, 2))
    W_out = np.zeros((2, n_hid), dtype=np.float64)
    ctx = np.zeros(len(stream), dtype=np.float64)
    for ti, seq in enumerate(stream):
        h = np.zeros(n_hid, dtype=np.float64)
        for pos in range(3):
            x = np.array([1.0 if seq[pos] == "A" else 0.0, 1.0 if seq[pos] == "B" else 0.0], dtype=np.float64)
            h = 0.55 * h + 0.45 * np.tanh(W_rec @ h + W_in @ x)
        # Prediction strictly BEFORE observing p4
        y_hat = W_out @ h
        ctx[ti] = float(y_hat[1] - y_hat[0])
        # Update strictly AFTER observing p4
        y_true = np.array([1.0 if seq[3] == "A" else 0.0, 1.0 if seq[3] == "B" else 0.0], dtype=np.float64)
        W_out += lr * np.outer(y_true - y_hat, h) / max(float(np.dot(h, h)) + 0.5, 1e-6)
        W_out = np.clip(W_out, -3.0, 3.0)
    return ctx


def _eval_closed_loop_int(
    ctx_preds: np.ndarray,
    p4_dirs: np.ndarray,
    *,
    best_ctrl_name: str,
    W_lt: np.ndarray,
    seed_val: int,
    eval_idx: np.ndarray,
    g_pred: float = G_PRED_INT,
    gain_match_200: float = 1.0,
) -> dict[str, float]:
    """Feed strictly causal pre-p4 prediction (s_est-free, k_v=0.0) into Block B spiking controller."""
    import jax
    import jax.numpy as jnp
    from run_fixation_gain_compensation_and_credit_oracle import _build_drive_compensated
    from run_fixation_stage1_dev_qualification import (
        CALIBRATED_G_D,
        DT_MS,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        build_dev100,
    )
    from run_fixation_glo_h2_control_dissection import (
        LEAD_TONIC_BIAS,
        MOTOR_POOLS_20,
        NONMOTOR_E_200,
        T2_GAIN_DIFF,
        _build_dev200,
    )
    from jaxfne._construct_lif import lif_edge_arrays
    from jaxfne.emitters_lif import simulate_lif_edge

    # Use shared compiled runner cached on function attribute
    if not hasattr(_eval_closed_loop_int, "_cache"):
        _eval_closed_loop_int._cache = {}
    cache = _eval_closed_loop_int._cache
    use_pop20 = "Pop20" in best_ctrl_name
    tau_out_ms = 40.0 if "40ms" in best_ctrl_name else (20.0 if "20ms" in best_ctrl_name else (15.0 if "Syn15" in best_ctrl_name else 0.0))
    alpha_out = 1.0 if tau_out_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_out_ms * 1e-3)))

    if best_ctrl_name not in cache:
        if use_pop20:
            m200 = _build_dev200(seed_model=0, dt_ms=DT_MS, control_ms=20.0)
            e200 = lif_edge_arrays(m200)
            lp200 = m200.params["emitter"].to_lif_params()
            ep, epo, ew, ed = e200["pre"], e200["post"], e200["weight"], e200["delay_steps"]
            if "EI" in best_ctrl_name:
                is_pv_e = (np.asarray(ep) >= 160) & (np.asarray(epo) < 160)
                ew = jnp.asarray(np.where(is_pv_e, np.asarray(ew) * 1.25, np.asarray(ew)), dtype=jnp.float32)

            @jax.jit
            def _j200(d1, st):
                d2 = jnp.broadcast_to(d1, (20, 200))
                ii = None if st is None else {**st, "t_last": st["t_last"] - 20, "step_index": 0}
                return simulate_lif_edge(lp200, n_steps=20, dt_ms=DT_MS, edge_pre=ep, edge_post=epo, edge_weight=ew, edge_delay_steps=ed, I_ext_pA=d2, record_v=False, init_state=ii, return_state=True)

            cache[best_ctrl_name] = (
                jax.jit(jax.vmap(lambda d: _j200(d, None))),
                jax.jit(jax.vmap(lambda d, st: _j200(d, {k: v for k, v in st.items() if k != "step_index"}))),
            )
        else:
            m100 = build_dev100()
            r100 = JitLifRunner(m100)
            cache[best_ctrl_name] = (
                jax.jit(jax.vmap(lambda d: r100._jit_fn(d, None))),
                jax.jit(jax.vmap(lambda d, st: r100._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"}))),
            )
    v_step0, v_stepn = cache[best_ctrl_name]

    n_tr = int(eval_idx.size)
    rng_e = np.random.default_rng(seed_val + 66000)
    p = np.zeros((n_tr, 2), dtype=np.float64)
    v = np.zeros((n_tr, 2), dtype=np.float64)
    af, as1 = DT_S / 0.020, DT_S / 0.100
    ff = np.zeros((n_tr, 4), dtype=np.float64)
    fs1 = np.zeros((n_tr, 4), dtype=np.float64)
    lst_b = None
    act_filt = np.zeros((n_tr, 2), dtype=np.float64)
    peak_r = np.zeros(n_tr, dtype=np.float64)
    hold_ok = np.ones(n_tr, dtype=bool)
    c_ev = np.clip(ctx_preds[eval_idx], -1.5, 1.5)
    d_ev = p4_dirs[eval_idx]
    tonic_5 = np.full(5, LEAD_TONIC_BIAS, dtype=np.float64)
    tonic_20 = np.full(20, LEAD_TONIC_BIAS, dtype=np.float64)

    # 30 steps (600 ms): 0..9 anticipatory window (pre-p4), 10..19 p4 impulse, 20..29 recovery
    for st in range(30):
        x, y = p[:, 0], p[:, 1]
        up = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
        up = up / (up + 1.0)
        ff = (1.0 - af) * ff + af * up
        fs1 = (1.0 - as1) * fs1 + as1 * up
        on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
        off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
        psi = np.concatenate([ff, on1, off1], axis=1)
        m_amps = CALIBRATED_G_D * (psi @ W_lt.T)
        # Strictly causal anticipatory bias opposing expected p4 push along x-axis
        bias_x = -float(g_pred) * c_ev * (1.0 if st < 15 else 0.35)
        m_amps[:, 0] += np.maximum(0.0, bias_x)
        m_amps[:, 1] += np.maximum(0.0, -bias_x)

        if use_pop20:
            drv_b = np.zeros((n_tr, 200), dtype=np.float32)
            ed = np.hypot(p[:, 0], p[:, 1])
            drv_b[:, NONMOTOR_E_200] = (CALIBRATED_G_D * ed / (ed + 1.0))[:, None]
            for mi, pool in enumerate(MOTOR_POOLS_20):
                drv_b[:, pool] = np.maximum(0.0, m_amps[:, mi : mi + 1] + tonic_20[None, :])
            out_b = v_step0(jnp.asarray(drv_b)) if lst_b is None else v_stepn(jnp.asarray(drv_b), lst_b)
            spk = np.asarray(out_b["spikes"], dtype=np.float32)
            lst_b = out_b["lif_state"]
            r0 = spk[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
            r1 = spk[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
            r2 = spk[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
            r3 = spk[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
        else:
            drv_b = np.array([_build_drive_compensated(m_amps[bi], p[bi], True, pool_offsets=tonic_5, sched_gain=0.0) for bi in range(n_tr)], dtype=np.float32)
            out_b = v_step0(jnp.asarray(drv_b)) if lst_b is None else v_stepn(jnp.asarray(drv_b), lst_b)
            spk = np.asarray(out_b["spikes"], dtype=np.float32)
            lst_b = out_b["lif_state"]
            r0 = spk[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
            r1 = spk[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
            r2 = spk[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
            r3 = spk[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)

        raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
        if use_pop20:
            raw = float(gain_match_200) * raw
        act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
        act = np.clip(act_filt, -6.0, 6.0)
        f_ext = np.zeros((n_tr, 2), dtype=np.float64)
        if 10 <= st < 20:
            f_ext[:, 0] = 0.85 * d_ev  # p4 visual perturbation along x-axis
        f_ext += rng_e.normal(0.0, 0.10, size=(n_tr, 2))
        a_acc = act + f_ext - 0.50 * v
        p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
        v = v + DT_S * a_acc
        rad = np.linalg.norm(p, axis=1)
        if st >= 10:
            peak_r = np.maximum(peak_r, rad)
        hold_ok &= (rad <= 0.50)

    return {
        "peak_r_mean": float(np.mean(peak_r)),
        "valid_rate_r050": float(np.mean(hold_ok)),
        "roc_auc": roc_auc(c_ev[d_ev > 0], c_ev[d_ev < 0]),
    }


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        guard_seed(s)

    import jax
    import jax.numpy as jnp

    assert BLOCK_B_JSON.exists(), "Block B receipt required before running Block D-Int"
    assert BLOCK_C_JSON.exists(), "Block C receipt required before running Block D"
    b_rec = json.loads(BLOCK_B_JSON.read_text(encoding="utf-8"))
    c_rec = json.loads(BLOCK_C_JSON.read_text(encoding="utf-8"))
    best_ctrl = str(b_rec["best_spiking_controller"])
    gain_match_200 = float(b_rec["network_structure_ratios"]["gain_match_200"])
    v4_spont_cal = float(c_rec["v4_spont_base_calibrated"])
    print(f"[Block D] Using best Block B controller={best_ctrl} (gain_match_200={gain_match_200:.3f}), Block C v4_spont_base={v4_spont_cal:.3f}", flush=True)

    S = len(DEV_SEEDS_8)
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", 2.0)
    t_p_base, t_d = int(drives["A"].shape[0]), int(drives["D"].shape[0])
    t_p_max = t_p_base + 40  # headroom for +80 ms jitter
    drv_lut = jnp.asarray(np.stack([
        np.pad(np.asarray(drives["A"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
        np.pad(np.asarray(drives["B"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
    ], axis=0))
    drv_d = jnp.asarray(np.pad(np.asarray(drives["D"], np.float32), ((0, t_p_max - t_d), (0, 0))))
    w_cpl = build_calibrated_weights(DEV_SEEDS_8, coupled=True, fb_scale=1.0)
    st0 = make_init_state(S, 2.0)

    d_add = basis_dim("additive")
    d_conj = basis_dim("conjunctive")
    run_add = build_full288_runner(S, t_p_max, t_d, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=1.0, record_w_traj=False)
    run_conj_rec = build_full288_runner(S, t_p_max, t_d, dt_ms_val=2.0, basis_mode="conjunctive", v4_spont_base=v4_spont_cal, lr_scale=1.0, record_w_traj=True)
    run_conj = build_full288_runner(S, t_p_max, t_d, dt_ms_val=2.0, basis_mode="conjunctive", v4_spont_base=v4_spont_cal, lr_scale=1.0, record_w_traj=False)

    eval_idx = np.array(list(range(15, 80)) + list(range(95, 160)), dtype=np.int64)
    ep2_idx = np.array(list(range(95, 160)), dtype=np.int64)

    tasks = [
        ("1st_order_80_20", 83000),
        ("2nd_order_p1p3_xor_det", 84000),
        ("2nd_order_p1p3_xor_80_20", 85000),
        ("nonadj_distractor_p1p3_xor_80_20", 86000),
    ]

    entropy_audits: dict[str, Any] = {}
    task_results: dict[str, Any] = {}
    saved_ctx: dict[str, dict[str, np.ndarray]] = {}
    saved_dirs: dict[str, np.ndarray] = {}

    for tname, salt in tasks:
        print(f"\n[Task {tname}] Generating streams & running multi-seed/multi-epoch entropy audit...", flush=True)
        streams = [_gen_task_stream(s, tname, salt=salt) for s in DEV_SEEDS_8]
        assert_omission_free(streams)

        # Multi-seed, multi-epoch entropy audit across ALL 8 seeds and epochs 1, 2, 3
        entropy_audits[tname] = {}
        for ep_name, lo, hi in (("ep1", 0, 80), ("ep2", 80, 160), ("ep3", 160, 240)):
            auds = [_entropy_audit_epoch(streams[si][lo:hi]) for si in range(S)]
            entropy_audits[tname][ep_name] = {
                k: seed_inference([a[k] for a in auds], null_value=0.0, metric_kind="autocorr")
                if k == "lag1_autocorr_p4"
                else seed_inference([a[k] for a in auds], metric_kind="descriptive")
                for k in auds[0].keys()
            }
        e1 = entropy_audits[tname]["ep1"]
        print(
            f"  Entropy ep1 (n=8): H(p4)={e1['H_p4_bits']['mean']:.3f}, H(|p1)={e1['H_p4_given_p1_bits']['mean']:.3f}, "
            f"H(|p3)={e1['H_p4_given_p3_bits']['mean']:.3f}, H(|p2,p3)={e1['H_p4_given_p2p3_bits']['mean']:.3f}, "
            f"H(|p1,p3)={e1['H_p4_given_p1p3_bits']['mean']:.3f}, rho1={e1['lag1_autocorr_p4']['mean']:+.3f}",
            flush=True,
        )

        seq_np = np.zeros((240, S, 4), dtype=np.int32)
        p4_dirs = np.zeros((240, S), dtype=np.float64)
        for si in range(S):
            for ti, seq in enumerate(streams[si]):
                for pos in range(4):
                    seq_np[ti, si, pos] = 0 if seq[pos] == "A" else 1
                p4_dirs[ti, si] = 1.0 if seq[3] == "B" else -1.0
        seq_j = jnp.asarray(seq_np)
        saved_dirs[tname] = p4_dirs

        # Per-seed independent jitter lengths (shape (240, S))
        slen_0 = jnp.full((240, S), t_p_base, dtype=jnp.int32)
        slen_80_np = np.zeros((240, S), dtype=np.int32)
        for si, s_val in enumerate(DEV_SEEDS_8):
            rg_j = np.random.default_rng(s_val + 77000 + salt)
            slen_80_np[:, si] = np.clip(t_p_base + rg_j.integers(-40, 41, size=240), 100, t_p_max)
        slen_80 = jnp.asarray(slen_80_np)

        # Permuted trial sequence for genuine online synaptic replay control
        seq_perm_np = seq_np.copy()
        p4_dirs_perm = p4_dirs.copy()
        for si, s_val in enumerate(DEV_SEEDS_8):
            rg_p = np.random.default_rng(s_val + 99100 + salt)
            for lo, hi in ((0, 80), (80, 160), (160, 240)):
                perm = rg_p.permutation(hi - lo)
                seq_perm_np[lo:hi, si, :] = seq_perm_np[lo + perm, si, :]
                p4_dirs_perm[lo:hi, si] = p4_dirs[lo + perm, si]
        seq_perm_j = jnp.asarray(seq_perm_np)

        arms_ctx: dict[str, np.ndarray] = {}
        # Reference / baseline predictors
        arms_ctx["M0_Reactive"] = np.zeros((240, S), dtype=np.float64)
        arms_ctx["M1_ConstCarrier"] = np.full((240, S), 0.65, dtype=np.float64)
        m2_1dof = np.zeros((240, S), dtype=np.float64)
        for si in range(S):
            m = 0.5
            for ti, seq in enumerate(streams[si]):
                m2_1dof[ti, si] = 2.0 * m - 1.0
                m = 0.85 * m + 0.15 * (1.0 if seq[3] == "B" else 0.0)
        arms_ctx["M2_1DOF_LeakyTracker"] = m2_1dof
        arms_ctx["M2_Cond_1Step_Tracker"] = np.stack([_eval_1step_tracker(streams[si]) for si in range(S)], axis=1)
        arms_ctx["M2_Cond_2Step_SufficientTable"] = np.stack([_eval_2step_sufficient_table(streams[si]) for si in range(S)], axis=1)
        arms_ctx["M2_MinRNN"] = np.stack([_eval_min_rnn(streams[si], DEV_SEEDS_8[si]) for si in range(S)], axis=1)

        # Full 288-neuron hierarchy arms
        Wp_add = jnp.zeros((S, 2, d_add), jnp.float32)
        Wp_conj = jnp.zeros((S, 2, d_conj), jnp.float32)
        dummy_add = jnp.zeros((240, S, 2, d_add), jnp.float32)
        dummy_conj = jnp.zeros((240, S, 2, d_conj), jnp.float32)

        pr_m4, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_cpl, jax.random.PRNGKey(61001 + salt), slen_0, jnp.float32(0.0), dummy_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M4_Static_288"] = np.asarray(pr_m4, np.float64)

        mask_f = jnp.asarray([1.0] * 80 + [0.0] * 160, jnp.float32)
        pr_frz, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, mask_f, w_cpl, jax.random.PRNGKey(61002 + salt), slen_0, jnp.float32(0.0), dummy_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M5_Frozen_Ep1_288"] = np.asarray(pr_frz, np.float64)

        pr_add, _, _, _, _, _ = run_add(st0, Wp_add, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_cpl, jax.random.PRNGKey(61003 + salt), slen_0, jnp.float32(0.0), dummy_add, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M5a_Additive_288"] = np.asarray(pr_add, np.float64)

        # Record exact W_p(t) trajectory for genuine online synaptic replay
        pr_m5b0, _, _, _, _, w_traj_conj = run_conj_rec(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_cpl, jax.random.PRNGKey(61004 + salt), slen_0, jnp.float32(0.0), dummy_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M5b_Conjunctive_288_0ms"] = np.asarray(pr_m5b0, np.float64)

        # Genuine online synaptic replay inside the 288-neuron network against permuted online input
        pr_rep, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_perm_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_cpl, jax.random.PRNGKey(61005 + salt), slen_0, jnp.float32(1.0), w_traj_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M5_OnlineReplay_288"] = np.asarray(pr_rep, np.float64)

        pr_m5b80, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_cpl, jax.random.PRNGKey(61006 + salt), slen_80, jnp.float32(0.0), dummy_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        arms_ctx["M5b_Conjunctive_288_80ms"] = np.asarray(pr_m5b80, np.float64)

        saved_ctx[tname] = arms_ctx

        arms_summary: dict[str, Any] = {}
        for aname, cmat in arms_ctx.items():
            # For M5_OnlineReplay_288 evaluate against original (unpermuted) trial p4 labels
            a12 = [roc_auc(cmat[eval_idx, si][p4_dirs[eval_idx, si] > 0], cmat[eval_idx, si][p4_dirs[eval_idx, si] < 0]) for si in range(S)]
            a2 = [roc_auc(cmat[ep2_idx, si][p4_dirs[ep2_idx, si] > 0], cmat[ep2_idx, si][p4_dirs[ep2_idx, si] < 0]) for si in range(S)]
            arms_summary[aname] = {
                "roc_auc_ep12": seed_inference(a12, null_value=0.5, metric_kind="roc_auc"),
                "roc_auc_ep2": seed_inference(a2, null_value=0.5, metric_kind="roc_auc"),
            }
            if aname == "M5_OnlineReplay_288":
                a12_rep = [roc_auc(cmat[eval_idx, si][p4_dirs_perm[eval_idx, si] > 0], cmat[eval_idx, si][p4_dirs_perm[eval_idx, si] < 0]) for si in range(S)]
                arms_summary[aname]["roc_auc_vs_replayed_stream_ep12"] = seed_inference(a12_rep, null_value=0.5, metric_kind="roc_auc")
            print(f"  [{tname}] {aname:30s}: AUC12={np.mean(a12):.3f} (p={arms_summary[aname]['roc_auc_ep12']['paired_t_p']:.3g}), AUC2={np.mean(a2):.3f}", flush=True)

        contrasts: dict[str, Any] = {}
        for comp in (
            "M2_Cond_1Step_Tracker",
            "M5a_Additive_288",
            "M2_MinRNN",
            "M2_Cond_2Step_SufficientTable",
            "M4_Static_288",
            "M5_Frozen_Ep1_288",
            "M5_OnlineReplay_288",
        ):
            contrasts[f"M5b_Conjunctive_288_0ms_minus_{comp}__ep12"] = paired_contrast(
                arms_summary["M5b_Conjunctive_288_0ms"]["roc_auc_ep12"]["per_seed"],
                arms_summary[comp]["roc_auc_ep12"]["per_seed"],
                label=f"{tname}__M5b_minus_{comp}__ep12",
            )
        task_results[tname] = {"arms": arms_summary, "paired_contrasts": contrasts}

    # Block D-Int: Integrated closed-loop predictive control (only on D1 & D2 with best Block B spiking controller)
    print(f"\n[Block D-Int] Running integrated closed-loop predictive control ({best_ctrl}, g_pred={G_PRED_INT}, k_v=0.0)...", flush=True)
    p4_ref = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    from run_fixation_glo_h2_control_dissection import build_lead_tonic_weights
    W_lt = build_lead_tonic_weights(np.asarray(p4_ref["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64))

    int_results: dict[str, Any] = {}
    for tname in ("1st_order_80_20", "2nd_order_p1p3_xor_80_20"):
        int_results[tname] = {}
        for aname in ("M0_Reactive", "M2_Cond_1Step_Tracker", "M4_Static_288", "M5_Frozen_Ep1_288", "M5_OnlineReplay_288", "M5b_Conjunctive_288_0ms"):
            res = [
                _eval_closed_loop_int(
                    saved_ctx[tname][aname][:, si],
                    saved_dirs[tname][:, si],
                    best_ctrl_name=best_ctrl,
                    W_lt=W_lt,
                    seed_val=DEV_SEEDS_8[si],
                    eval_idx=eval_idx,
                    g_pred=G_PRED_INT,
                    gain_match_200=gain_match_200,
                )
                for si in range(S)
            ]
            int_results[tname][aname] = {
                "peak_r_mean": seed_inference([r["peak_r_mean"] for r in res], metric_kind="descriptive"),
                "valid_rate_r050": seed_inference([r["valid_rate_r050"] for r in res], metric_kind="descriptive"),
                "roc_auc": seed_inference([r["roc_auc"] for r in res], null_value=0.5, metric_kind="roc_auc"),
            }
            print(
                f"  [D-Int {tname}] {aname:24s}: peak_r={int_results[tname][aname]['peak_r_mean']['mean']:.4f}, "
                f"valid_r050={int_results[tname][aname]['valid_rate_r050']['mean']:.3f}, "
                f"AUC={int_results[tname][aname]['roc_auc']['mean']:.3f}",
                flush=True,
            )

    int_contrasts: dict[str, Any] = {}
    for tname in ("1st_order_80_20", "2nd_order_p1p3_xor_80_20"):
        int_contrasts[tname] = {}
        for comp in ("M0_Reactive", "M2_Cond_1Step_Tracker", "M4_Static_288", "M5_Frozen_Ep1_288", "M5_OnlineReplay_288"):
            int_contrasts[tname][f"M5b_Conjunctive_288_0ms_minus_{comp}"] = {
                mk: paired_contrast(
                    int_results[tname]["M5b_Conjunctive_288_0ms"][mk]["per_seed"],
                    int_results[tname][comp][mk]["per_seed"],
                    label=f"dint__{tname}__M5b_minus_{comp}__{mk}",
                )
                for mk in ("peak_r_mean", "valid_rate_r050")
            }

    receipt = {
        "schema_version": "fixation_glo_h2_contextual_computation_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-V1",
        "spec_sha": "babea75f",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "s_est_free_readout": True,
        "k_v_neural_arms": 0.0,
        "best_spiking_controller_from_blockB": best_ctrl,
        "g_pred_integrated": G_PRED_INT,
        "wall_clock_s": float(time.perf_counter() - t0),
        "entropy_audits_8seeds_3epochs": entropy_audits,
        "tasks": task_results,
        "block_D_int_integrated_closed_loop": int_results,
        "block_D_int_paired_contrasts": int_contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK D DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
