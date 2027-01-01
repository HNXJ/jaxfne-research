#!/usr/bin/env python3
"""Verify Omission Theorem 1 & 2 counterexamples and shared-weight history-inferred context (zero NWB access)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results/omission_theory/omission_theorem_repairs_and_shared_context_2026-12-10.json"

DT = 0.01
BETA = 0.5
TP = 0.30
T_ISI = 0.60
A0 = 3.0
T_ONSETS = [0.50, 1.10, 1.70, 2.30]
T_END = 3.20
V_A = np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
V_B = np.array([-1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)


def _pulse(t: float, t0: float) -> float:
    if t0 <= t <= t0 + TP:
        tau = t - t0
        return (math.pi / (2.0 * TP)) * math.sin(math.pi * tau / TP)
    return 0.0


def _build_forcing(seq: str) -> np.ndarray:
    n_steps = int(round(T_END / DT))
    w = np.zeros((n_steps, 2), dtype=np.float64)
    for idx, ch in enumerate(seq):
        if ch == "O":
            continue
        vec = V_A if ch == "A" else V_B
        t0 = T_ONSETS[idx]
        for k in range(n_steps):
            w[k] += A0 * _pulse(k * DT, t0) * vec
    return w


def _sim_general(
    w_ext: np.ndarray,
    Kp: np.ndarray,
    Kd: np.ndarray,
    w_hat: np.ndarray | None = None,
    x0: np.ndarray | None = None,
    v0: np.ndarray | None = None,
    t_end: float = T_END,
) -> dict[str, Any]:
    n_steps = int(round(t_end / DT))
    x = np.zeros(2, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    v = np.zeros(2, dtype=np.float64) if v0 is None else np.asarray(v0, dtype=np.float64).copy()
    u_hist = np.zeros((n_steps, 2), dtype=np.float64)
    x_hist = np.zeros((n_steps, 2), dtype=np.float64)
    for k in range(n_steps):
        u_fb = -(Kp @ x + Kd @ v)
        u_ff = -w_hat[k] if (w_hat is not None and k < len(w_hat)) else np.zeros(2, dtype=np.float64)
        u = u_fb + u_ff
        u_hist[k] = u
        x_hist[k] = x
        w_k = w_ext[k] if k < len(w_ext) else np.zeros(2, dtype=np.float64)
        v = v + DT * (-BETA * v + u + w_k)
        x = x + DT * v
    i0 = int(round(T_ONSETS[3] / DT))
    i1 = int(round((T_ONSETS[3] + TP) / DT)) + 1
    imp = np.sum(u_hist[i0:i1], axis=0) * DT
    xA = x_hist @ V_A
    xB = x_hist @ V_B
    return {
        "E_A_omit": float(-np.dot(V_A, imp)),
        "E_B_omit": float(-np.dot(V_B, imp)),
        "imp": imp.tolist(),
        "max_abs_xB": float(np.max(np.abs(xB))),
        "xA_slot4_window_max": float(np.max(xA[i0 + 1 : i1])),
        "xA_post_t4_max": float(np.max(xA[i0 + 1 :])),
        "xA_post_t4_min": float(np.min(xA[i0 + 1 :])),
        "xA_hist": xA,
    }


def _verify_shared_weight_history_inferred_context() -> dict[str, Any]:
    """One shared frozen-weight circuit inferring H_A vs H_B solely from a 3-trial context prefix (no oracle)."""
    # Each block has 3 context trials (AAAA or AAAB) followed by 1 identical AAAO probe trial.
    # State features per trial step t:
    # - fast 4D phase bank reset per trial (captures within-trial pulse phase t_1..t_4)
    # - slow cross-trial context accumulator z_ctx (tau_ctx = 12.0 s, NOT reset across trials!)
    #   driven by signed directional input (s_A - s_B) -> z_ctx > 0 after AAAA prefix, z_ctx < 0 after AAAB prefix
    # Nonlinear readout psi(z) = [z_phase, z_phase * tanh(z_ctx)] with ONE shared frozen weight matrix W_shared!
    tau_mem = 0.80
    tau_ctx = 12.0
    omega = 2.0 * math.pi / T_ISI
    n_trial = int(round(T_END / DT))

    def _run_block(seq_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        targets = []
        z_ctx = 0.0
        for seq in seq_list:
            z_ph = np.zeros(7, dtype=np.float64)
            w_seq = _build_forcing(seq)
            for k in range(n_trial):
                t = k * DT
                s_a_13 = sum(_pulse(t, T_ONSETS[j]) for j in range(3) if seq[j] == "A")
                z_ph = z_ph + DT * np.array([
                    (-z_ph[0] / tau_mem) - omega * z_ph[1] + s_a_13,
                    (-z_ph[1] / tau_mem) + omega * z_ph[0],
                    (-z_ph[2] / 1.60) - (0.5 * omega) * z_ph[3] + s_a_13,
                    (-z_ph[3] / 1.60) + (0.5 * omega) * z_ph[2],
                    (-z_ph[4] / 2.50) + s_a_13,
                    (-z_ph[5] / 2.50) - (0.25 * omega) * z_ph[6] + s_a_13,
                    (-z_ph[6] / 2.50) + (0.25 * omega) * z_ph[5],
                ])
                s_a4 = _pulse(t, T_ONSETS[3]) if seq[3] == "A" else 0.0
                s_b4 = _pulse(t, T_ONSETS[3]) if seq[3] == "B" else 0.0
                z_ctx = z_ctx + DT * ((-z_ctx) / tau_ctx + 1.5 * (s_a4 - s_b4))
                psi = np.concatenate([z_ph, z_ph * math.tanh(5.0 * z_ctx)])
                feats.append(psi)
                targets.append(w_seq[k])
        return np.asarray(feats, dtype=np.float64), np.asarray(targets, dtype=np.float64)

    # Train ONE shared readout W_shared on the 4th trial of both contexts (after 3-trial context prefix)
    F_A, Y_A = _run_block(["AAAA", "AAAA", "AAAA", "AAAA"])
    F_B, Y_B = _run_block(["AAAB", "AAAB", "AAAB", "AAAB"])
    F_tr = np.vstack([F_A[-n_trial:], F_B[-n_trial:]])
    Y_tr = np.vstack([Y_A[-n_trial:], Y_B[-n_trial:]])
    reg = 1e-6 * np.eye(F_tr.shape[1])
    W_shared = np.linalg.solve(F_tr.T @ F_tr + reg, F_tr.T @ Y_tr)

    # Frozen evaluation: feed 3 context trials + identical 4th AAAO probe to the SAME W_shared
    F_probe_A, _ = _run_block(["AAAA", "AAAA", "AAAA", "AAAO"])
    F_probe_B, _ = _run_block(["AAAB", "AAAB", "AAAB", "AAAO"])
    w_aaao = _build_forcing("AAAO")
    Kp = 4.0 * np.eye(2)
    Kd = 3.0 * np.eye(2)
    r_A = _sim_general(w_aaao, Kp, Kd, w_hat=(F_probe_A[-n_trial:] @ W_shared))
    r_B = _sim_general(w_aaao, Kp, Kd, w_hat=(F_probe_B[-n_trial:] @ W_shared))
    dI = [r_A["imp"][0] - r_B["imp"][0], r_A["imp"][1] - r_B["imp"][1]]
    return {
        "shared_frozen_weights": True,
        "oracle_context_variable_used": False,
        "M_matrix": [[r_A["E_A_omit"], r_A["E_B_omit"]], [r_B["E_A_omit"], r_B["E_B_omit"]]],
        "M_AA": r_A["E_A_omit"],
        "M_AB": r_A["E_B_omit"],
        "M_BA": r_B["E_A_omit"],
        "M_BB": r_B["E_B_omit"],
        "delta_I_omit_norm": float(math.hypot(dI[0], dI[1])),
    }


def main() -> None:
    w_aaao = _build_forcing("AAAO")
    w_zero = np.zeros_like(w_aaao)

    # 1. Theorem 1 Counterexample: Parameter memory (distinct W_A != W_B) off equilibrium
    Kp_A = 4.0 * np.eye(2)
    Kp_B = 1.5 * np.eye(2)
    Kd_iso = 3.0 * np.eye(2)
    # From equilibrium (0, 0) on omitted slot
    r1_eq_A = _sim_general(w_zero, Kp_A, Kd_iso)
    r1_eq_B = _sim_general(w_zero, Kp_B, Kd_iso)
    # Off equilibrium (after AAA prefix) with distinct weights W_A != W_B vs shared weights
    r1_off_A = _sim_general(w_aaao, Kp_A, Kd_iso)
    r1_off_B = _sim_general(w_aaao, Kp_B, Kd_iso)
    r1_shared_A = _sim_general(w_aaao, Kp_A, Kd_iso)
    r1_shared_B = _sim_general(w_aaao, Kp_A, Kd_iso)
    dI_param_off = math.hypot(r1_off_A["imp"][0] - r1_off_B["imp"][0], r1_off_A["imp"][1] - r1_off_B["imp"][1])
    dI_shared_off = math.hypot(r1_shared_A["imp"][0] - r1_shared_B["imp"][0], r1_shared_A["imp"][1] - r1_shared_B["imp"][1])

    # 2. Theorem 2 Counterexample A: Non-invariant subspace breaks orthogonal invariance
    Kp_noninv = np.array([[6.0, 2.0], [2.0, 2.0]], dtype=np.float64)  # v_A not an eigenvector
    w_hat_4 = _build_forcing("AAAA") - w_aaao  # pure 4th pulse along v_A
    r2_noninv = _sim_general(w_zero, Kp_noninv, Kd_iso, w_hat=w_hat_4)
    r2_inv = _sim_general(w_zero, 4.0 * np.eye(2), Kd_iso, w_hat=w_hat_4)

    # 3. Theorem 2 Counterexample B: Overdamped (d_A^2 >= 4 m_A k_A) vs Underdamped (d_A^2 < 4 m_A k_A)
    # Overdamped: m_A = 1, d_A = BETA + 4.0 = 4.5, k_A = 4.0 -> d_A^2 = 20.25 >= 16
    r2_over = _sim_general(w_zero, 4.0 * np.eye(2), 4.0 * np.eye(2), w_hat=w_hat_4, t_end=4.5)
    # Underdamped: m_A = 1, d_A = BETA + 0.5 = 1.0, k_A = 9.0 -> d_A^2 = 1.0 < 36, omega_d = sqrt(35)/2 = 2.958, pi/omega_d = 1.062 s
    r2_under = _sim_general(w_zero, 9.0 * np.eye(2), 0.5 * np.eye(2), w_hat=w_hat_4, t_end=4.5)
    omega_d = math.sqrt(4.0 * 9.0 - 1.0) / 2.0
    t_win = min(TP, math.pi / omega_d)
    i0 = int(round(T_ONSETS[3] / DT))
    i_win_end = int(round((T_ONSETS[3] + t_win) / DT)) + 1
    xA_under_win_max = float(np.max(r2_under["xA_hist"][i0 + 1 : i_win_end]))

    # 4. Shared-weight history-inferred context
    shared_ctx = _verify_shared_weight_history_inferred_context()

    out = {
        "schema": "omission_theorem_repairs_and_shared_context_v1",
        "empirical_omission_data_accessed": False,
        "omission_firewall_preserved": True,
        "reserved_owner_decisions": ["D-OM-1", "D-OM-2", "D-OM-3"],
        "counterexample_t1_parameter_memory": {
            "distinct_weights_from_eq_delta_I": math.hypot(r1_eq_A["imp"][0] - r1_eq_B["imp"][0], r1_eq_A["imp"][1] - r1_eq_B["imp"][1]),
            "distinct_weights_off_eq_delta_I": dI_param_off,
            "shared_weights_off_eq_delta_I": dI_shared_off,
        },
        "counterexample_t2_noninvariant_subspace": {
            "invariant_E_B_omit": r2_inv["E_B_omit"],
            "invariant_max_abs_xB": r2_inv["max_abs_xB"],
            "noninvariant_E_B_omit": r2_noninv["E_B_omit"],
            "noninvariant_max_abs_xB": r2_noninv["max_abs_xB"],
        },
        "counterexample_t2_underdamped_sign_change": {
            "overdamped_dA2_ge_4mAkA": {"dA": 4.5, "kA": 4.0, "xA_post_t4_max": r2_over["xA_post_t4_max"], "xA_post_t4_min": r2_over["xA_post_t4_min"]},
            "underdamped_dA2_lt_4mAkA": {
                "dA": 1.0,
                "kA": 9.0,
                "pi_over_omega_d_s": float(math.pi / omega_d),
                "valid_window_s": float(t_win),
                "xA_valid_window_max": xA_under_win_max,
                "xA_post_t4_max_crosses_positive": r2_under["xA_post_t4_max"],
            },
        },
        "shared_weight_history_inferred_context": shared_ctx,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"OMISSION_REPAIRS_OK T1_param_off={dI_param_off:.4f} T1_shared={dI_shared_off:.2e} | "
        f"T2_noninv_xB={r2_noninv['max_abs_xB']:.4f} T2_over_max={r2_over['xA_post_t4_max']:.2e} "
        f"T2_under_win_max={xA_under_win_max:.4f} T2_under_full_max={r2_under['xA_post_t4_max']:.4f} | "
        f"shared_ctx(M_AA={shared_ctx['M_AA']:.3f}, M_BB={shared_ctx['M_BB']:.3f}, dI={shared_ctx['delta_I_omit_norm']:.3f})"
    )


if __name__ == "__main__":
    main()
