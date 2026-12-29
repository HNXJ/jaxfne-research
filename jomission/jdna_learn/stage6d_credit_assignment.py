"""Stage 6D: Recurrent credit assignment (2x2 Spatial x Temporal eligibility factorial)
and independent XOR positive-control solvability ladder.

Preserves Stages 6A, 6B, and 6C untouched (including Stage 6C's D1-D5 failures).
Pure-NumPy CPU execution. Zero host backprop; zero passive xl_surprise reopening.

Disentangles spatial credit assignment (exact output-weight transpose ``Sym`` vs
fixed Dale-law random feedback ``DFA``) from temporal credit assignment (immediate
``Imm``, beta=0 vs synapse-local persistent eligibility ``Elig``, beta=0.50),
alongside strong comparators: 1-step BPTT (``B_online_rnn_bptt1``), explicit
delay-buffer linear readout (``B_lag_buffer_k2``), frozen Dale reservoir
(``JDNA_frozen_rec``), memoryless linear baseline, norm-matched random null, and
exact alpha=0 null.

Literature anchors: Bellec et al. (2020) eligibility propagation; Lillicrap et al.
(2016) feedback alignment; Nokland (2016) direct feedback alignment. Note: the
simplified synapse-local eligibility trace here is a candidate local rule, not a
full derivation of e-prop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .causal_shift_bench import (
    _clip_mat_norm,
    _clip_vec_norm,
    _fit_multinomial_l2,
    _paired_bootstrap_ci,
    _softmax,
)
from .rung1_benchmark import DEV_SEEDS_8
from .stage6c_nonconvex_po_assay import (
    Stage6CConfig,
    _build_dale_init_6c,
    analytical_stage6c_ceilings,
)

CAL_SEEDS_4: tuple[int, ...] = (12010, 12011, 12012, 12013)
DEV_SEEDS_4: tuple[int, ...] = (12018, 12019, 12020, 12021)
ETA_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.60, 1.00)

REGIMES_6D: tuple[str, ...] = (
    "N0_stationary_linear",
    "N2_lag1",
    "N2_lag2",
)

FACTORIAL_6D: tuple[str, ...] = (
    "CA_Sym_Imm",
    "CA_Sym_Elig",
    "CA_DFA_Imm",
    "CA_DFA_Elig",
)

ALL_ADAPTIVE_6D: tuple[str, ...] = (
    *FACTORIAL_6D,
    "B_online_rnn_bptt1",
    "B_lag_buffer_k2",
    "JDNA_frozen_rec",
    "B_online_linear",
)

ALL_ARMS_6D: tuple[str, ...] = (
    *ALL_ADAPTIVE_6D,
    "N_rand_norm_matched",
    "N_alpha0_null",
)


@dataclass(frozen=True)
class Stage6DConfig:
    vocab_size: int = 4
    d_model: int = 16
    hidden_dim: int = 12
    stream_len: int = 1200
    shift_step: int = 200
    cal_len: int = 640
    p_dom: float = 0.85
    sig_amp: float = 0.45
    beta_elig: float = 0.50
    eps_z_max: float = 8.0
    w_norm_max: float = 6.0
    wd: float = 0.005


def _generate_stream_6d(seed: int, regime: str, cfg: Stage6DConfig) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    g_raw = rng.normal(0.0, 1.0, size=(cfg.d_model, cfg.d_model))
    q_rot, _ = np.linalg.qr(g_raw)
    nuis_dim = cfg.d_model - 4
    nuis_amp = math.sqrt(max(1e-8, (1.0 - 4.0 * cfg.sig_amp * cfg.sig_amp) / float(nuis_dim)))
    p_slip = (1.0 - cfg.p_dom) / float(cfg.vocab_size - 1)

    def _sample(n_steps: int, reg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.zeros((n_steps, cfg.d_model), dtype=np.float64)
        y = np.zeros((n_steps,), dtype=np.int64)
        p_or = np.zeros((n_steps, cfg.vocab_size), dtype=np.float64)
        b_p2 = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
        b_p1 = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
        for t in range(n_steps):
            b_c = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
            nuis = rng.choice(np.asarray([-1.0, 1.0]), size=(nuis_dim,))
            u = np.concatenate([cfg.sig_amp * b_c, nuis_amp * nuis])
            h[t] = q_rot @ u
            a_c, b_cur = int(b_c[0] > 0), int(b_c[1] > 0)
            a_m1, a_m2 = int(b_p1[0] > 0), int(b_p2[0] > 0)
            if reg == "N0_stationary_linear" or t < cfg.shift_step:
                tgt = 2 * a_c + b_cur
            elif reg == "N2_lag1":
                tgt = 2 * a_m1 + b_cur
            elif reg == "N2_lag2":
                tgt = 2 * a_m2 + b_cur
            else:
                raise ValueError(f"Unknown Stage 6D regime: {reg}")
            probs = np.full((cfg.vocab_size,), p_slip, dtype=np.float64)
            probs[tgt] = cfg.p_dom
            y[t] = int(rng.choice(cfg.vocab_size, p=probs))
            p_or[t] = probs
            b_p2, b_p1 = b_p1, b_c
        return h, y, p_or

    h_cal, y_cal, _ = _sample(cfg.cal_len, "N0_stationary_linear")
    h_ev, y_ev, p_oracle = _sample(cfg.stream_len, regime)
    return {"h_cal": h_cal, "y_cal": y_cal, "h_ev": h_ev, "y_ev": y_ev, "p_oracle": p_oracle}


def _prep_6d(seed: int, regime: str, cfg: Stage6DConfig) -> dict[str, Any]:
    stream = _generate_stream_6d(seed, regime, cfg)
    w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=8.0)
    c6 = Stage6CConfig(vocab_size=cfg.vocab_size, d_model=cfg.d_model, hidden_dim=cfg.hidden_dim)
    p_in, w_rec, b_dfa = _build_dale_init_6c(seed, c6)
    r_rand = np.random.default_rng(int(seed) + 991).normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))
    return {"stream": stream, "w0": w0, "p_in": p_in, "w_rec": w_rec, "b_dfa": b_dfa, "r_rand": r_rand}


def budget_6d(cfg: Stage6DConfig = Stage6DConfig()) -> dict[str, dict[str, int]]:
    """Explicit parameter, eligibility/buffer state, frozen param, and FLOPs accounting."""
    v, d, r_h = cfg.vocab_size, cfg.d_model, cfg.hidden_dim
    rec_plastic = r_h * d + r_h * r_h + r_h + v * r_h  # 396
    elig_floats = r_h * d + r_h * r_h + r_h            # 348
    return {
        "CA_Sym_Imm": {
            "active_plastic_params": rec_plastic, "extra_state_floats": 0,
            "total_state_floats": rec_plastic, "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * rec_plastic),
        },
        "CA_Sym_Elig": {
            "active_plastic_params": rec_plastic, "extra_state_floats": elig_floats,
            "total_state_floats": rec_plastic + elig_floats, "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * rec_plastic + elig_floats),
        },
        "CA_DFA_Imm": {
            "active_plastic_params": rec_plastic, "extra_state_floats": 0,
            "total_state_floats": rec_plastic, "frozen_params": r_h * v,
            "approx_flops_per_token": 2 * (2 * rec_plastic + r_h * v),
        },
        "CA_DFA_Elig": {
            "active_plastic_params": rec_plastic, "extra_state_floats": elig_floats,
            "total_state_floats": rec_plastic + elig_floats, "frozen_params": r_h * v,
            "approx_flops_per_token": 2 * (2 * rec_plastic + elig_floats + r_h * v),
        },
        "B_online_rnn_bptt1": {
            "active_plastic_params": rec_plastic, "extra_state_floats": d + 2 * r_h,
            "total_state_floats": rec_plastic + d + 2 * r_h, "frozen_params": 0,
            "approx_flops_per_token": 2 * (3 * rec_plastic),
        },
        "B_lag_buffer_k2": {
            "active_plastic_params": v * 3 * d, "extra_state_floats": 2 * d,
            "total_state_floats": v * 3 * d + 2 * d, "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * v * 3 * d),
        },
        "JDNA_frozen_rec": {
            "active_plastic_params": r_h * d + r_h + v * r_h, "extra_state_floats": 0,
            "total_state_floats": r_h * d + r_h + v * r_h, "frozen_params": r_h * r_h + r_h * v,
            "approx_flops_per_token": 2 * (2 * (r_h * d + r_h + v * r_h) + r_h * r_h + r_h * v),
        },
        "B_online_linear": {
            "active_plastic_params": v * d, "extra_state_floats": 0,
            "total_state_floats": v * d, "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * v * d),
        },
        "N_rand_norm_matched": {
            "active_plastic_params": 0, "extra_state_floats": 0,
            "total_state_floats": 0, "frozen_params": v * d,
            "approx_flops_per_token": 2 * (v * d),
        },
        "N_alpha0_null": {
            "active_plastic_params": 0, "extra_state_floats": 0,
            "total_state_floats": 0, "frozen_params": 0,
            "approx_flops_per_token": 0,
        },
    }


def _convergence_step(correct: np.ndarray, shift_step: int, target: float = 0.60, win: int = 50) -> float:
    seg = correct[shift_step:]
    for off in range(win, len(seg) + 1):
        if float(np.mean(seg[off - win : off])) >= target:
            return float(off)
    return float(len(seg) + 1)


def _roll_6d(
    arm: str,
    pack: dict[str, Any],
    seed: int,
    cfg: Stage6DConfig,
    *,
    eta: float = 0.0,
    jdna_delta_norms: np.ndarray | None = None,
    beta_override: float | None = None,
) -> dict[str, Any]:
    stream = pack["stream"]
    w0 = pack["w0"]
    h_ev = stream["h_ev"]
    y_ev = stream["y_ev"]
    p_oracle = stream["p_oracle"]
    t_len = h_ev.shape[0]
    v, d, r_h = cfg.vocab_size, cfg.d_model, cfg.hidden_dim

    nll = np.zeros((t_len,), dtype=np.float64)
    correct = np.zeros((t_len,), dtype=np.float64)
    regret = np.zeros((t_len,), dtype=np.float64)
    delta_norms = np.zeros((t_len,), dtype=np.float64)
    dw_norms = np.zeros((t_len,), dtype=np.float64)
    max_abs_vs_host = 0.0
    rand_norm_err = 0.0
    has_nan_inf = False

    rng_init = np.random.default_rng(int(seed) + 64001)
    w_lin = np.zeros((v, d), dtype=np.float64)
    w_buf = np.zeros((v, 3 * d), dtype=np.float64)
    h_p1 = np.zeros((d,), dtype=np.float64)
    h_p2 = np.zeros((d,), dtype=np.float64)

    # Recurrent weights (shared init scale across BPTT, Sym, DFA factorial)
    w1_bp = rng_init.normal(0.0, 0.65 / math.sqrt(d), size=(r_h, d))
    wrec_bp = rng_init.normal(0.0, 0.75 / math.sqrt(r_h), size=(r_h, r_h))
    b1_bp = np.zeros((r_h,), dtype=np.float64)
    w2_bp = np.zeros((v, r_h), dtype=np.float64)

    p_in = pack["p_in"].copy()
    w_rec = pack["w_rec"].copy()
    b_dfa = pack["b_dfa"]
    r_rand = pack["r_rand"]
    b1_j = np.zeros((r_h,), dtype=np.float64)
    w_fast = np.zeros((v, r_h), dtype=np.float64)

    s_prev = np.zeros((r_h,), dtype=np.float64)
    s_prev2 = np.zeros((r_h,), dtype=np.float64)
    h_prev = np.zeros((d,), dtype=np.float64)

    # Synapse-local eligibility traces (for Elig cells)
    eps_in = np.zeros((r_h, d), dtype=np.float64)
    eps_rec = np.zeros((r_h, r_h), dtype=np.float64)
    eps_b = np.zeros((r_h,), dtype=np.float64)

    is_ca = arm in FACTORIAL_6D
    use_sym = arm in ("CA_Sym_Imm", "CA_Sym_Elig")
    beta = (cfg.beta_elig if arm in ("CA_Sym_Elig", "CA_DFA_Elig") else 0.0) if beta_override is None else float(beta_override)

    for t in range(t_len):
        ht = h_ev[t]
        yt = int(y_ev[t])
        z0 = w0 @ ht

        if arm == "N_alpha0_null":
            dz = np.zeros((v,), dtype=np.float64)
        elif arm == "N_rand_norm_matched":
            raw_r = r_rand @ ht
            rn = float(np.linalg.norm(raw_r))
            target_n = 0.0 if jdna_delta_norms is None else float(jdna_delta_norms[t])
            dz = (raw_r * (target_n / rn)) if rn > 1e-12 else np.zeros((v,), dtype=np.float64)
            rand_norm_err = max(rand_norm_err, abs(float(np.linalg.norm(dz)) - target_n))
        elif arm == "B_online_linear":
            dz = _clip_vec_norm(w_lin @ ht, cfg.eps_z_max)
        elif arm == "B_lag_buffer_k2":
            x_buf = np.concatenate([ht, h_p1, h_p2])
            dz = _clip_vec_norm(w_buf @ x_buf, cfg.eps_z_max)
        elif arm == "B_online_rnn_bptt1":
            s_t = np.tanh(w1_bp @ ht + wrec_bp @ s_prev + b1_bp)
            dz = _clip_vec_norm(w2_bp @ s_t, cfg.eps_z_max)
        elif is_ca or arm == "JDNA_frozen_rec":
            s_t = np.tanh(p_in @ ht + w_rec @ s_prev + b1_j)
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
        else:
            raise ValueError(f"Unknown Stage 6D arm: {arm}")

        z = z0 + dz
        if not np.all(np.isfinite(z)):
            has_nan_inf = True
            probs = np.full((v,), 1.0 / float(v), dtype=np.float64)
        else:
            probs = _softmax(z)

        delta_norms[t] = float(np.linalg.norm(dz))
        max_abs_vs_host = max(max_abs_vs_host, float(np.max(np.abs(z - z0))))
        loss_t = -math.log(max(1e-15, float(probs[yt])))
        loss_o = -math.log(max(1e-15, float(p_oracle[t, yt])))
        nll[t] = loss_t
        regret[t] = loss_t - loss_o
        correct[t] = 1.0 if int(np.argmax(probs)) == yt else 0.0

        # Strictly post-score causal update
        y_oh = np.zeros((v,), dtype=np.float64)
        y_oh[yt] = 1.0
        err = y_oh - probs

        if arm == "B_online_linear":
            dw = eta * np.outer(err, ht) - cfg.wd * w_lin
            w_lin = _clip_mat_norm(w_lin + dw, cfg.w_norm_max)
            dw_norms[t] = float(np.linalg.norm(dw))
        elif arm == "B_lag_buffer_k2":
            dw = eta * np.outer(err, x_buf) - cfg.wd * w_buf
            w_buf = _clip_mat_norm(w_buf + dw, cfg.w_norm_max)
            dw_norms[t] = float(np.linalg.norm(dw))
            h_p2, h_p1 = h_p1, ht
        elif arm == "B_online_rnn_bptt1":
            dh = (w2_bp.T @ err) * (1.0 - s_t * s_t)
            dh_prev = (wrec_bp.T @ dh) * (1.0 - s_prev * s_prev) if t > 0 else np.zeros((r_h,), dtype=np.float64)
            dw2 = eta * np.outer(err, s_t) - cfg.wd * w2_bp
            dw1 = eta * (np.outer(dh, ht) + np.outer(dh_prev, h_prev)) - cfg.wd * w1_bp
            dwr = eta * (np.outer(dh, s_prev) + np.outer(dh_prev, s_prev2)) - cfg.wd * wrec_bp
            db1 = eta * (dh + dh_prev) - cfg.wd * b1_bp
            w2_bp = _clip_mat_norm(w2_bp + dw2, cfg.w_norm_max)
            w1_bp = _clip_mat_norm(w1_bp + dw1, cfg.w_norm_max)
            wrec_bp = _clip_mat_norm(wrec_bp + dwr, cfg.w_norm_max)
            b1_bp = _clip_vec_norm(b1_bp + db1, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(dw2 * dw2) + np.sum(dw1 * dw1) + np.sum(dwr * dwr) + np.sum(db1 * db1)))
            s_prev2, s_prev, h_prev = s_prev, s_t, ht
        elif is_ca:
            # Learning signal: exact W_fast^T @ err (Sym) or fixed random B_dfa @ err (DFA)
            l_sig = (w_fast.T @ err) if use_sym else (b_dfa @ err)
            phi_p = 1.0 - s_t * s_t
            # Synapse-local eligibility traces: eps(t) = beta * eps(t-1) + pre(t)
            if beta == 0.0:
                eps_in = np.broadcast_to(ht[None, :], (r_h, d))
                eps_rec = np.broadcast_to(s_prev[None, :], (r_h, r_h))
                eps_b = np.ones((r_h,), dtype=np.float64)
            else:
                eps_in = beta * eps_in + ht[None, :]
                eps_rec = beta * eps_rec + s_prev[None, :]
                eps_b = beta * eps_b + 1.0
            e_in = phi_p[:, None] * eps_in
            e_rec = phi_p[:, None] * eps_rec
            e_b = phi_p * eps_b

            dwf = eta * np.outer(err, s_t) - cfg.wd * w_fast
            dpin = eta * (l_sig[:, None] * e_in) - cfg.wd * p_in
            dwr = eta * (l_sig[:, None] * e_rec) - cfg.wd * w_rec
            db1 = eta * (l_sig * e_b) - cfg.wd * b1_j
            w_fast = _clip_mat_norm(w_fast + dwf, cfg.w_norm_max)
            p_in = _clip_mat_norm(p_in + dpin, cfg.w_norm_max)
            w_rec = _clip_mat_norm(w_rec + dwr, cfg.w_norm_max)
            b1_j = _clip_vec_norm(b1_j + db1, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(dwf * dwf) + np.sum(dpin * dpin) + np.sum(dwr * dwr) + np.sum(db1 * db1)))
            s_prev = s_t
        elif arm == "JDNA_frozen_rec":
            dh = (b_dfa @ err) * (1.0 - s_t * s_t)
            dwf = eta * np.outer(err, s_t) - cfg.wd * w_fast
            dpin = eta * np.outer(dh, ht) - cfg.wd * p_in
            db1 = eta * dh - cfg.wd * b1_j
            w_fast = _clip_mat_norm(w_fast + dwf, cfg.w_norm_max)
            p_in = _clip_mat_norm(p_in + dpin, cfg.w_norm_max)
            b1_j = _clip_vec_norm(b1_j + db1, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(dwf * dwf) + np.sum(dpin * dpin) + np.sum(db1 * db1)))
            s_prev = s_t

    return {
        "nll": nll, "correct": correct, "regret": regret,
        "delta_norms": delta_norms,
        "mean_delta_z_norm": float(np.mean(delta_norms)),
        "max_delta_norm": float(np.max(delta_norms)),
        "mean_delta_w_norm": float(np.mean(dw_norms)),
        "max_abs_vs_host": max_abs_vs_host,
        "rand_norm_err": rand_norm_err,
        "has_nan_inf": has_nan_inf,
    }


def _sum_6d(res: dict[str, Any], shift_step: int) -> dict[str, float]:
    return {
        "post_shift_acc": float(np.mean(res["correct"][shift_step:])),
        "post_shift_nll": float(np.mean(res["nll"][shift_step:])),
        "post_shift_regret": float(np.sum(res["regret"][shift_step:])),
        "tail_acc_200": float(np.mean(res["correct"][-200:])),
        "conv_step_60": _convergence_step(res["correct"], shift_step, target=0.60, win=50),
        "mean_delta_z_norm": float(res["mean_delta_z_norm"]),
        "max_delta_norm": float(res["max_delta_norm"]),
        "mean_delta_w_norm": float(res["mean_delta_w_norm"]),
        "max_abs_vs_host": float(res["max_abs_vs_host"]),
        "rand_norm_err": float(res["rand_norm_err"]),
        "has_nan_inf": 1.0 if res["has_nan_inf"] else 0.0,
    }


def calibrate_6d_symmetric(
    cal_seeds: tuple[int, ...] = CAL_SEEDS_4,
    eta_grid: tuple[float, ...] = ETA_GRID,
    cfg: Stage6DConfig = Stage6DConfig(),
) -> dict[str, Any]:
    """Symmetric calibration on CAL_SEEDS_4 (N0 + N2_lag1 ONLY; zero peeking at N2_lag2/DEV)."""
    p0 = [_prep_6d(s, "N0_stationary_linear", cfg) for s in cal_seeds]
    p2 = [_prep_6d(s, "N2_lag1", cfg) for s in cal_seeds]
    null_acc = float(np.mean([_sum_6d(_roll_6d("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_acc"] for s, p in zip(cal_seeds, p0)]))
    null_nll = float(np.mean([_sum_6d(_roll_6d("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_nll"] for s, p in zip(cal_seeds, p0)]))

    chosen: dict[str, float] = {}
    grid_table: dict[str, list[dict[str, Any]]] = {}
    for arm in ALL_ADAPTIVE_6D:
        rows, feasible = [], []
        for eta in eta_grid:
            a0, l0, r0, r2 = [], [], [], []
            for s, pk0, pk2 in zip(cal_seeds, p0, p2):
                s0 = _sum_6d(_roll_6d(arm, pk0, s, cfg, eta=eta), cfg.shift_step)
                s2 = _sum_6d(_roll_6d(arm, pk2, s, cfg, eta=eta), cfg.shift_step)
                a0.append(s0["post_shift_acc"])
                l0.append(s0["post_shift_nll"])
                r0.append(s0["post_shift_regret"])
                r2.append(s2["post_shift_regret"])
            m_a0, m_l0, m_r0, m_r2 = float(np.mean(a0)), float(np.mean(l0)), float(np.mean(r0)), float(np.mean(r2))
            ok = (m_a0 >= null_acc - 0.015) and (m_l0 <= null_nll + 0.05)
            row = {"eta": float(eta), "n0_acc": m_a0, "n0_nll": m_l0, "n0_reg": m_r0, "n2_lag1_reg": m_r2, "stable": bool(ok)}
            rows.append(row)
            if ok:
                feasible.append(row)
        pick = min(feasible, key=lambda r: (round(r["n2_lag1_reg"], 1), r["n0_reg"])) if feasible else rows[0]
        chosen[arm] = float(pick["eta"])
        grid_table[arm] = rows
    return {"cal_seeds": list(cal_seeds), "eta_grid": list(eta_grid), "null_n0_acc": null_acc, "null_n0_nll": null_nll, "chosen_eta": chosen, "grid_table": grid_table}


def _run_xor_case(
    seed: int,
    *,
    task: str,
    vocab_size: int,
    nuis_dim: int,
    r_h: int,
    t_post: int,
    lag: int,
    p_dom: float = 0.90,
    eta: float = 0.25,
    arm: str = "mlp_bp",
) -> float:
    """Single XOR ladder trial returning final-200-step accuracy."""
    rng = np.random.default_rng(int(seed))
    n_sig = 2 if vocab_size == 2 else 4
    d = n_sig + nuis_dim
    sig_amp = 0.45 if n_sig == 4 else 0.65
    nuis_amp = math.sqrt(max(0.0, (1.0 - n_sig * sig_amp * sig_amp) / float(max(1, nuis_dim)))) if nuis_dim > 0 else 0.0
    p_slip = (1.0 - p_dom) / float(vocab_size - 1)
    q_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))

    w_lin = np.zeros((vocab_size, d), dtype=np.float64)
    w1 = rng.normal(0.0, 0.8 / math.sqrt(d), size=(r_h, d))
    w_rec = rng.normal(0.0, 0.7 / math.sqrt(r_h), size=(r_h, r_h))
    b1 = np.zeros((r_h,), dtype=np.float64)
    w2 = np.zeros((vocab_size, r_h), dtype=np.float64)
    b_raw = rng.normal(0.0, 1.0, size=(r_h, vocab_size))
    b_dfa = b_raw / np.where(np.linalg.norm(b_raw, axis=0, keepdims=True) < 1e-8, 1.0, np.linalg.norm(b_raw, axis=0, keepdims=True))

    s_prev = np.zeros((r_h,), dtype=np.float64)
    s_prev2 = np.zeros((r_h,), dtype=np.float64)
    h_prev = np.zeros((d,), dtype=np.float64)
    eps_in = np.zeros((r_h, d), dtype=np.float64)
    eps_rec = np.zeros((r_h, r_h), dtype=np.float64)
    eps_b = np.zeros((r_h,), dtype=np.float64)
    beta = 0.50

    hist_bits = [rng.choice(np.asarray([-1.0, 1.0]), size=(n_sig,)) for _ in range(3)]
    correct = np.zeros((t_post,), dtype=np.float64)
    for t in range(t_post):
        bc = rng.choice(np.asarray([-1.0, 1.0]), size=(n_sig,))
        u = np.concatenate([sig_amp * bc, nuis_amp * rng.choice(np.asarray([-1.0, 1.0]), size=(nuis_dim,))]) if nuis_dim > 0 else sig_amp * bc
        ht = q_rot @ u
        bp = hist_bits[-lag] if lag > 0 else bc
        if task == "N1":
            tgt = (int(bc[0] > 0) ^ int(bc[1] > 0)) if vocab_size == 2 else (2 * (int(bc[0] > 0) ^ int(bc[1] > 0)) + (int(bc[2] > 0) ^ int(bc[3] > 0)))
        else:
            tgt = (int(bp[0] > 0) ^ int(bc[1] > 0)) if vocab_size == 2 else (2 * (int(bp[0] > 0) ^ int(bc[1] > 0)) + (int(bp[1] > 0) ^ int(bc[0] > 0)))
        probs_or = np.full((vocab_size,), p_slip, dtype=np.float64)
        probs_or[tgt] = p_dom
        yt = int(rng.choice(vocab_size, p=probs_or))

        if arm == "linear":
            z = w_lin @ ht
        elif arm == "mlp_bp":
            s_t = np.tanh(w1 @ ht + b1)
            z = w2 @ s_t
        elif arm in ("rnn_bptt1", "sym_elig", "dfa_elig"):
            s_t = np.tanh(w1 @ ht + w_rec @ s_prev + b1)
            z = w2 @ s_t
        else:
            raise ValueError(arm)

        probs = _softmax(_clip_vec_norm(z, 8.0))
        correct[t] = 1.0 if int(np.argmax(probs)) == yt else 0.0
        y_oh = np.zeros((vocab_size,), dtype=np.float64)
        y_oh[yt] = 1.0
        err = y_oh - probs

        if arm == "linear":
            w_lin = _clip_mat_norm(w_lin + eta * np.outer(err, ht) - 0.002 * w_lin, 6.0)
        elif arm == "mlp_bp":
            dh = (w2.T @ err) * (1.0 - s_t * s_t)
            w2 = _clip_mat_norm(w2 + eta * np.outer(err, s_t) - 0.002 * w2, 6.0)
            w1 = _clip_mat_norm(w1 + eta * np.outer(dh, ht) - 0.002 * w1, 6.0)
            b1 = _clip_vec_norm(b1 + eta * dh - 0.002 * b1, 6.0)
        elif arm == "rnn_bptt1":
            dh = (w2.T @ err) * (1.0 - s_t * s_t)
            dh_p = (w_rec.T @ dh) * (1.0 - s_prev * s_prev) if t > 0 else np.zeros((r_h,), dtype=np.float64)
            w2 = _clip_mat_norm(w2 + eta * np.outer(err, s_t) - 0.002 * w2, 6.0)
            w1 = _clip_mat_norm(w1 + eta * (np.outer(dh, ht) + np.outer(dh_p, h_prev)) - 0.002 * w1, 6.0)
            w_rec = _clip_mat_norm(w_rec + eta * (np.outer(dh, s_prev) + np.outer(dh_p, s_prev2)) - 0.002 * w_rec, 6.0)
            b1 = _clip_vec_norm(b1 + eta * (dh + dh_p) - 0.002 * b1, 6.0)
            s_prev2, s_prev, h_prev = s_prev, s_t, ht
        else:
            l_sig = (w2.T @ err) if arm == "sym_elig" else (b_dfa @ err)
            phi_p = 1.0 - s_t * s_t
            eps_in = beta * eps_in + ht[None, :]
            eps_rec = beta * eps_rec + s_prev[None, :]
            eps_b = beta * eps_b + 1.0
            w2 = _clip_mat_norm(w2 + eta * np.outer(err, s_t) - 0.002 * w2, 6.0)
            w1 = _clip_mat_norm(w1 + eta * (l_sig[:, None] * (phi_p[:, None] * eps_in)) - 0.002 * w1, 6.0)
            w_rec = _clip_mat_norm(w_rec + eta * (l_sig[:, None] * (phi_p[:, None] * eps_rec)) - 0.002 * w_rec, 6.0)
            b1 = _clip_vec_norm(b1 + eta * (l_sig * (phi_p * eps_b)) - 0.002 * b1, 6.0)
            s_prev = s_t
        hist_bits.append(bc)
        hist_bits.pop(0)
    return float(np.mean(correct[-200:]))


def run_xor_solvability_ladder(seeds: tuple[int, ...] = DEV_SEEDS_4) -> dict[str, Any]:
    """Structured one-factor-at-a-time XOR capability-boundary ladder."""
    def _eval(task: str, v: int, nuis: int, rh: int, tp: int, lag: int, arms: tuple[str, ...]) -> dict[str, float]:
        return {a: float(np.mean([_run_xor_case(s, task=task, vocab_size=v, nuis_dim=nuis, r_h=rh, t_post=tp, lag=lag, arm=a) for s in seeds])) for a in arms}

    n1_nuis = [{"nuis": n, **_eval("N1", 2, n, 16, 2000, 0, ("linear", "mlp_bp"))} for n in (0, 4, 12)]
    n3_nuis = [{"nuis": n, **_eval("N3", 2, n, 16, 2000, 1, ("linear", "rnn_bptt1"))} for n in (0, 4, 12)]
    order_sweep = [
        {"task": "N1", "vocab_size": v, **_eval("N1", v, 0, 16, 2000, 0, ("linear", "mlp_bp"))} for v in (2, 4)
    ] + [
        {"task": "N3", "vocab_size": v, **_eval("N3", v, 0, 16, 2000, 1, ("linear", "rnn_bptt1"))} for v in (2, 4)
    ]
    horizon_sweep = [{"t_post": tp, **_eval("N3", 2, 0, 16, tp, 1, ("linear", "rnn_bptt1"))} for tp in (500, 1000, 2000, 4000)]
    hidden_sweep = [{"r_h": rh, **_eval("N3", 2, 0, rh, 2000, 1, ("linear", "rnn_bptt1"))} for rh in (8, 12, 24)]
    lag_sweep = [{"lag": lg, **_eval("N3", 2, 0, 16, 2000, lg, ("linear", "rnn_bptt1", "sym_elig", "dfa_elig"))} for lg in (0, 1, 2)]
    return {
        "seeds": list(seeds),
        "base_easy": {"vocab_size": 2, "nuis": 0, "r_h": 16, "t_post": 2000, "p_dom": 0.90, "eta": 0.25},
        "n1_nuis_sweep": n1_nuis,
        "n3_nuis_sweep": n3_nuis,
        "order_vocab_sweep": order_sweep,
        "n3_horizon_sweep": horizon_sweep,
        "n3_hidden_sweep": hidden_sweep,
        "n3_lag_sweep": lag_sweep,
    }


def evaluate_stage6d_criteria(
    summary: dict[str, dict[str, dict[str, float]]],
    paired: dict[str, Any],
    factorial_ci: dict[str, dict[str, dict[str, Any]]],
    ladder: dict[str, Any],
) -> dict[str, Any]:
    n0, n2_1, n2_2 = (summary[r] for r in REGIMES_6D)
    e1_checks = {
        "n0_null_ceiling": n0["N_alpha0_null"]["post_shift_acc"] >= 0.78,
        "n2_linear_capped": n2_1["B_online_linear"]["post_shift_acc"] <= 0.50 and n2_2["B_online_linear"]["post_shift_acc"] <= 0.50,
        "n2_lag_buffer_solves": n2_1["B_lag_buffer_k2"]["post_shift_acc"] >= 0.65 and n2_2["B_lag_buffer_k2"]["post_shift_acc"] >= 0.65,
        "n2_lag1_rnn_solves": n2_1["B_online_rnn_bptt1"]["post_shift_acc"] >= 0.65,
        "exact_alpha0_zero": max(summary[r]["N_alpha0_null"]["max_abs_vs_host"] for r in REGIMES_6D) == 0.0,
        "rand_norm_exact_and_finite": (
            max(summary[r]["N_rand_norm_matched"]["rand_norm_err"] for r in REGIMES_6D) < 1e-12
            and max(summary[r][a]["has_nan_inf"] for r in REGIMES_6D for a in ALL_ARMS_6D) == 0.0
        ),
        "rand_nonbeneficial": n2_1["N_rand_norm_matched"]["post_shift_acc"] <= 0.50 and n2_2["N_rand_norm_matched"]["post_shift_acc"] <= 0.50,
    }
    e1 = all(e1_checks.values())

    def _elig_beats_imm(reg: str) -> bool:
        p = paired["dfa_elig_vs_dfa_imm"][reg]
        return p["post_shift_regret"]["ci95"][1] < 0.0 and p["post_shift_acc"]["ci95"][0] > 0.0

    e2 = n0["CA_DFA_Elig"]["post_shift_acc"] >= 0.80 and (_elig_beats_imm("N2_lag1") or _elig_beats_imm("N2_lag2"))
    e3 = any(
        factorial_ci[reg][eff]["ci95"][1] < 0.0 or factorial_ci[reg][eff]["ci95"][0] > 0.0
        for reg in ("N2_lag1", "N2_lag2")
        for eff in ("spatial_sym_minus_dfa_regret", "temporal_elig_minus_imm_regret")
    )
    gap_l1 = n2_1["B_online_rnn_bptt1"]["post_shift_acc"] - n2_1["CA_DFA_Elig"]["post_shift_acc"]
    beats_l2 = paired["dfa_elig_vs_rnn_bptt1"]["N2_lag2"]["post_shift_regret"]["ci95"][1] < 0.0
    e4 = (gap_l1 <= 0.091) or beats_l2

    n1_e = ladder["n1_nuis_sweep"]
    n3_e = ladder["n3_nuis_sweep"]
    e5 = (
        n1_e[0]["mlp_bp"] >= 0.75 and n1_e[0]["linear"] <= 0.58
        and n3_e[0]["rnn_bptt1"] >= 0.70 and n3_e[0]["linear"] <= 0.58
        and (n1_e[0]["mlp_bp"] - n1_e[2]["mlp_bp"] >= 0.10)
        and (n3_e[0]["rnn_bptt1"] - n3_e[2]["rnn_bptt1"] >= 0.10)
    )
    return {
        "e1_checks": e1_checks,
        "criteria": {
            "E1_assay_and_nulls": bool(e1),
            "E2_eligibility_improves_local_dfa": bool(e2),
            "E3_spatial_vs_temporal_disentangled": bool(e3),
            "E4_locality_gap_narrowed_vs_bptt": bool(e4),
            "E5_xor_positive_control_boundary_established": bool(e5),
        },
        "n2_lag1_acc_gap_rnn_minus_dfa_elig": float(gap_l1),
        "n2_lag1_headroom_recovery_dfa_elig": float((n2_1["CA_DFA_Elig"]["post_shift_acc"] - 0.45) / 0.40),
        "n2_lag1_headroom_recovery_rnn_bptt1": float((n2_1["B_online_rnn_bptt1"]["post_shift_acc"] - 0.45) / 0.40),
        "n2_lag2_headroom_recovery_dfa_elig": float((n2_2["CA_DFA_Elig"]["post_shift_acc"] - 0.45) / 0.40),
        "n2_lag2_headroom_recovery_rnn_bptt1": float((n2_2["B_online_rnn_bptt1"]["post_shift_acc"] - 0.45) / 0.40),
    }


def run_stage6d(seeds: tuple[int, ...] = tuple(DEV_SEEDS_8), cfg: Stage6DConfig = Stage6DConfig()) -> dict[str, Any]:
    assert not (set(CAL_SEEDS_4) & set(seeds)), "CAL_SEEDS_4 must be disjoint from eval seeds"
    ceilings = analytical_stage6c_ceilings(cfg.vocab_size, cfg.p_dom)
    cal = calibrate_6d_symmetric(CAL_SEEDS_4, ETA_GRID, cfg)
    chosen = cal["chosen_eta"]

    per_seed: dict[str, dict[str, list[dict[str, float]]]] = {r: {a: [] for a in ALL_ARMS_6D} for r in REGIMES_6D}
    for seed in seeds:
        for reg in REGIMES_6D:
            pk = _prep_6d(seed, reg, cfg)
            rd = _roll_6d("CA_DFA_Elig", pk, seed, cfg, eta=chosen["CA_DFA_Elig"])
            per_seed[reg]["CA_DFA_Elig"].append(_sum_6d(rd, cfg.shift_step))
            for arm in ALL_ARMS_6D:
                if arm == "CA_DFA_Elig":
                    continue
                rr = _roll_6d(
                    arm, pk, seed, cfg,
                    eta=chosen.get(arm, 0.0),
                    jdna_delta_norms=rd["delta_norms"] if arm == "N_rand_norm_matched" else None,
                )
                per_seed[reg][arm].append(_sum_6d(rr, cfg.shift_step))

    mkeys = (
        "post_shift_acc", "post_shift_nll", "post_shift_regret", "tail_acc_200", "conv_step_60",
        "mean_delta_z_norm", "max_delta_norm", "mean_delta_w_norm",
        "max_abs_vs_host", "rand_norm_err", "has_nan_inf",
    )
    summary = {
        r: {a: {m: float(np.mean([row[m] for row in per_seed[r][a]])) for m in mkeys} for a in ALL_ARMS_6D}
        for r in REGIMES_6D
    }

    def _pair(a: str, b: str) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            r: {
                m: _paired_bootstrap_ci(np.asarray([x[m] - y[m] for x, y in zip(per_seed[r][a], per_seed[r][b])]))
                for m in ("post_shift_regret", "post_shift_acc", "tail_acc_200")
            }
            for r in REGIMES_6D
        }

    paired = {
        "dfa_elig_vs_dfa_imm": _pair("CA_DFA_Elig", "CA_DFA_Imm"),
        "sym_elig_vs_sym_imm": _pair("CA_Sym_Elig", "CA_Sym_Imm"),
        "dfa_elig_vs_sym_elig": _pair("CA_DFA_Elig", "CA_Sym_Elig"),
        "dfa_elig_vs_rnn_bptt1": _pair("CA_DFA_Elig", "B_online_rnn_bptt1"),
        "dfa_elig_vs_lag_buffer_k2": _pair("CA_DFA_Elig", "B_lag_buffer_k2"),
        "dfa_elig_vs_frozen_rec": _pair("CA_DFA_Elig", "JDNA_frozen_rec"),
    }

    # Exact 2x2 Spatial x Temporal factorial contrasts with paired bootstrap 95% CIs
    factorial_ci: dict[str, dict[str, dict[str, Any]]] = {}
    for r in REGIMES_6D:
        s00 = np.asarray([x["post_shift_regret"] for x in per_seed[r]["CA_DFA_Imm"]])
        s01 = np.asarray([x["post_shift_regret"] for x in per_seed[r]["CA_DFA_Elig"]])
        s10 = np.asarray([x["post_shift_regret"] for x in per_seed[r]["CA_Sym_Imm"]])
        s11 = np.asarray([x["post_shift_regret"] for x in per_seed[r]["CA_Sym_Elig"]])
        a00 = np.asarray([x["post_shift_acc"] for x in per_seed[r]["CA_DFA_Imm"]])
        a01 = np.asarray([x["post_shift_acc"] for x in per_seed[r]["CA_DFA_Elig"]])
        a10 = np.asarray([x["post_shift_acc"] for x in per_seed[r]["CA_Sym_Imm"]])
        a11 = np.asarray([x["post_shift_acc"] for x in per_seed[r]["CA_Sym_Elig"]])
        factorial_ci[r] = {
            "spatial_sym_minus_dfa_regret": _paired_bootstrap_ci(0.5 * ((s10 - s00) + (s11 - s01))),
            "temporal_elig_minus_imm_regret": _paired_bootstrap_ci(0.5 * ((s01 - s00) + (s11 - s10))),
            "interaction_regret": _paired_bootstrap_ci((s11 - s10) - (s01 - s00)),
            "spatial_sym_minus_dfa_acc": _paired_bootstrap_ci(0.5 * ((a10 - a00) + (a11 - a01))),
            "temporal_elig_minus_imm_acc": _paired_bootstrap_ci(0.5 * ((a01 - a00) + (a11 - a10))),
        }

    ladder = run_xor_solvability_ladder(DEV_SEEDS_4)
    crit = evaluate_stage6d_criteria(summary, paired, factorial_ci, ladder)
    return {
        "schema": "jomission.jdna_learn.stage6d_credit_assignment.v1",
        "cal_seeds": list(CAL_SEEDS_4),
        "eval_seeds": list(seeds),
        "config": cfg.__dict__,
        "analytical_ceilings": ceilings,
        "calibration": cal,
        "budget": budget_6d(cfg),
        "summary": summary,
        "factorial_2x2_ci": factorial_ci,
        "paired": paired,
        "xor_solvability_ladder": ladder,
        "criteria": crit,
    }
