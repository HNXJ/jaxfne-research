"""Stage 6C: Non-convex and partially-observable causal shift assay (N0-N3).

Preserves Stages 6A and 6B untouched. Tests the exact mathematical regimes where
memoryless linear (N1, N2, N3) and memoryless nonlinear MLP (N2, N3) learners
provably fail under closed-form analytical ceilings, and compares strictly local,
zero-weight-transport, zero-BPTT recurrent JDNA (JDNA_rec_dfa) against exact
parameter-matched nonlinear MLP (B_online_mlp_bp) and recurrent Elman BPTT RNN
(B_online_rnn_bp) without tuning JDNA to win.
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
from .codec import canonical_genome, decompress_scaffold
from .rung1_benchmark import DEV_SEEDS_8

CAL_SEEDS_4: tuple[int, ...] = (12010, 12011, 12012, 12013)
ETA_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.60, 1.00)

REGIMES_6C: tuple[str, ...] = (
    "N0_stationary_linear",
    "N1_nonlinear_xor_shift",
    "N2_aliased_temporal_lag",
    "N3_spatiotemporal_xor",
)

ALL_ADAPTIVE_6C: tuple[str, ...] = (
    "B_online_linear",
    "B_online_lora",
    "B_online_mlp_bp",
    "B_online_rnn_bp",
    "JDNA_rec_dfa",
    "JDNA_frozen_rec",
    "JDNA_no_rec",
)

ALL_ARMS_6C: tuple[str, ...] = (
    *ALL_ADAPTIVE_6C,
    "N_rand_norm_matched",
    "N_alpha0_null",
)


@dataclass(frozen=True)
class Stage6CConfig:
    vocab_size: int = 4
    d_model: int = 16
    hidden_dim: int = 12
    lora_rank: int = 4
    stream_len: int = 1200
    shift_step: int = 200
    cal_len: int = 640
    p_dom: float = 0.85
    sig_amp: float = 0.45
    eps_z_max: float = 8.0
    w_norm_max: float = 6.0
    wd: float = 0.005


def analytical_stage6c_ceilings(vocab_size: int = 4, p_dom: float = 0.85) -> dict[str, float]:
    """Closed-form Bayes, chance, and memoryless-lag optimality ceilings."""
    p_slip = (1.0 - p_dom) / float(vocab_size - 1)
    nll_bayes = -p_dom * math.log(p_dom) - (1.0 - p_dom) * math.log(p_slip)
    acc_chance = 1.0 / float(vocab_size)
    nll_chance = math.log(float(vocab_size))
    # On N2 (y_t* = 2*I[a_{t-1}>0] + I[b_t>0]), optimal memoryless predictor puts
    # 0.5*(p_dom + p_slip) on both classes matching b_t and p_slip on the other two.
    p_match = 0.5 * (p_dom + p_slip)
    acc_memless_lag = p_match
    nll_memless_lag = -(2.0 * p_match * math.log(p_match) + 2.0 * p_slip * math.log(p_slip))
    return {
        "vocab_size": float(vocab_size),
        "p_dom": float(p_dom),
        "p_slip": float(p_slip),
        "acc_bayes": float(p_dom),
        "nll_bayes": float(nll_bayes),
        "acc_chance": float(acc_chance),
        "nll_chance": float(nll_chance),
        "acc_memoryless_lag": float(acc_memless_lag),
        "nll_memoryless_lag": float(nll_memless_lag),
    }


def _target_6c(regime: str, t: int, bits_prev: np.ndarray, bits_curr: np.ndarray, shift_step: int) -> int:
    a_c, b_c, c_c, d_c = (int(bits_curr[i] > 0) for i in range(4))
    a_p, b_p = int(bits_prev[0] > 0), int(bits_prev[1] > 0)
    if regime == "N0_stationary_linear" or t < shift_step:
        return 2 * a_c + b_c
    if regime == "N1_nonlinear_xor_shift":
        return 2 * (a_c ^ b_c) + (c_c ^ d_c)
    if regime == "N2_aliased_temporal_lag":
        return 2 * a_p + b_c
    if regime == "N3_spatiotemporal_xor":
        return 2 * (a_p ^ b_c) + (b_p ^ a_c)
    raise ValueError(f"Unknown Stage 6C regime: {regime}")


def generate_stream_6c(seed: int, regime: str, cfg: Stage6CConfig = Stage6CConfig()) -> dict[str, Any]:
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
        bits_prev = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
        for t in range(n_steps):
            bits_curr = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
            nuis = rng.choice(np.asarray([-1.0, 1.0]), size=(nuis_dim,))
            u = np.concatenate([cfg.sig_amp * bits_curr, nuis_amp * nuis])
            h[t] = q_rot @ u
            tgt = _target_6c(reg, t, bits_prev, bits_curr, cfg.shift_step)
            probs = np.full((cfg.vocab_size,), p_slip, dtype=np.float64)
            probs[tgt] = cfg.p_dom
            y[t] = int(rng.choice(cfg.vocab_size, p=probs))
            p_or[t] = probs
            bits_prev = bits_curr
        return h, y, p_or

    h_cal, y_cal, _ = _sample(cfg.cal_len, "N0_stationary_linear")
    h_ev, y_ev, p_oracle = _sample(cfg.stream_len, regime)
    return {"h_cal": h_cal, "y_cal": y_cal, "h_ev": h_ev, "y_ev": y_ev, "p_oracle": p_oracle}


def _build_dale_init_6c(seed: int, cfg: Stage6CConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompress Dale-law genome initializers (P_in, W_rec, B_dfa) deterministically."""
    n_scaff = max(cfg.d_model, cfg.hidden_dim)
    genome = canonical_genome(n_areas=1, n_layers=6, n_neurons=n_scaff, seed=seed)
    scaff = decompress_scaffold(genome, materialize_dense=True)
    assert scaff.w_dense is not None
    w_d = np.asarray(scaff.w_dense, dtype=np.float64)

    p_in = w_d[: cfg.hidden_dim, : cfg.d_model].copy()
    p_norms = np.linalg.norm(p_in, axis=1, keepdims=True)
    p_in = (p_in / np.where(p_norms < 1e-8, 1.0, p_norms)) * 0.65

    w_rec = w_d[: cfg.hidden_dim, : cfg.hidden_dim].copy()
    sr = float(np.max(np.abs(np.linalg.eigvals(w_rec))))
    if sr > 1e-8:
        w_rec = w_rec * (0.75 / sr)

    b_raw = w_d[: cfg.hidden_dim, : cfg.vocab_size].copy()
    b_norms = np.linalg.norm(b_raw, axis=0, keepdims=True)
    b_dfa = b_raw / np.where(b_norms < 1e-8, 1.0, b_norms)
    return p_in, w_rec, b_dfa


def budget_6c(cfg: Stage6CConfig = Stage6CConfig()) -> dict[str, dict[str, int]]:
    v, d, r_h, r_l = cfg.vocab_size, cfg.d_model, cfg.hidden_dim, cfg.lora_rank
    return {
        "B_online_linear": {"active_plastic_params": v * d, "frozen_params": 0},
        "B_online_lora": {"active_plastic_params": r_l * d + v * r_l, "frozen_params": 0},
        "B_online_mlp_bp": {"active_plastic_params": r_h * d + r_h + v * r_h, "frozen_params": 0},
        "B_online_rnn_bp": {"active_plastic_params": r_h * d + r_h * r_h + r_h + v * r_h, "frozen_params": 0},
        "JDNA_rec_dfa": {"active_plastic_params": r_h * d + r_h * r_h + r_h + v * r_h, "frozen_params": r_h * v},
        "JDNA_frozen_rec": {"active_plastic_params": r_h * d + r_h + v * r_h, "frozen_params": r_h * r_h + r_h * v},
        "JDNA_no_rec": {"active_plastic_params": r_h * d + r_h + v * r_h, "frozen_params": r_h * v},
        "N_rand_norm_matched": {"active_plastic_params": 0, "frozen_params": v * d},
        "N_alpha0_null": {"active_plastic_params": 0, "frozen_params": 0},
    }


def _roll_6c(
    arm: str,
    pack: dict[str, Any],
    seed: int,
    cfg: Stage6CConfig,
    *,
    eta: float = 0.0,
    jdna_delta_norms: np.ndarray | None = None,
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

    rng_init = np.random.default_rng(int(seed) + 66001)
    w_lin = np.zeros((v, d), dtype=np.float64)
    a_lora = rng_init.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.lora_rank, d))
    b_lora = np.zeros((v, cfg.lora_rank), dtype=np.float64)

    # Nonlinear MLP / Elman RNN / JDNA parameters (zero readout init -> exact zero-harm at t=0)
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
        elif arm == "B_online_lora":
            u_t = a_lora @ ht
            dz = _clip_vec_norm(b_lora @ u_t, cfg.eps_z_max)
        elif arm == "B_online_mlp_bp":
            s_t = np.tanh(w1_bp @ ht + b1_bp)
            dz = _clip_vec_norm(w2_bp @ s_t, cfg.eps_z_max)
        elif arm == "B_online_rnn_bp":
            s_t = np.tanh(w1_bp @ ht + wrec_bp @ s_prev + b1_bp)
            dz = _clip_vec_norm(w2_bp @ s_t, cfg.eps_z_max)
        elif arm == "JDNA_no_rec":
            s_t = np.tanh(p_in @ ht + b1_j)
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
        elif arm in ("JDNA_rec_dfa", "JDNA_frozen_rec"):
            s_t = np.tanh(p_in @ ht + w_rec @ s_prev + b1_j)
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
        else:
            raise ValueError(f"Unknown Stage 6C arm: {arm}")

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
        elif arm == "B_online_lora":
            db = eta * np.outer(err, u_t) - cfg.wd * b_lora
            da = eta * np.outer(b_lora.T @ err, ht) - cfg.wd * a_lora
            b_lora = _clip_mat_norm(b_lora + db, cfg.w_norm_max)
            a_lora = _clip_mat_norm(a_lora + da, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(db * db)) + float(np.sum(da * da)))
        elif arm == "B_online_mlp_bp":
            # Exact backprop (weight transport W2^T @ err)
            dh = (w2_bp.T @ err) * (1.0 - s_t * s_t)
            dw2 = eta * np.outer(err, s_t) - cfg.wd * w2_bp
            dw1 = eta * np.outer(dh, ht) - cfg.wd * w1_bp
            db1 = eta * dh - cfg.wd * b1_bp
            w2_bp = _clip_mat_norm(w2_bp + dw2, cfg.w_norm_max)
            w1_bp = _clip_mat_norm(w1_bp + dw1, cfg.w_norm_max)
            b1_bp = _clip_vec_norm(b1_bp + db1, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(dw2 * dw2) + np.sum(dw1 * dw1) + np.sum(db1 * db1)))
        elif arm == "B_online_rnn_bp":
            # Exact weight transport + 1-step truncated BPTT through t and t-1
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
        elif arm in ("JDNA_rec_dfa", "JDNA_frozen_rec", "JDNA_no_rec"):
            # Strictly local 3-factor DFA (ZERO weight transport, ZERO BPTT, ZERO host backprop)
            dh = (b_dfa @ err) * (1.0 - s_t * s_t)
            dwf = eta * np.outer(err, s_t) - cfg.wd * w_fast
            dpin = eta * np.outer(dh, ht) - cfg.wd * p_in
            db1 = eta * dh - cfg.wd * b1_j
            w_fast = _clip_mat_norm(w_fast + dwf, cfg.w_norm_max)
            p_in = _clip_mat_norm(p_in + dpin, cfg.w_norm_max)
            b1_j = _clip_vec_norm(b1_j + db1, cfg.w_norm_max)
            sq = float(np.sum(dwf * dwf) + np.sum(dpin * dpin) + np.sum(db1 * db1))
            if arm == "JDNA_rec_dfa":
                dwr = eta * np.outer(dh, s_prev) - cfg.wd * w_rec
                w_rec = _clip_mat_norm(w_rec + dwr, cfg.w_norm_max)
                sq += float(np.sum(dwr * dwr))
            dw_norms[t] = math.sqrt(sq)
            if arm != "JDNA_no_rec":
                s_prev = s_t

    return {
        "nll": nll,
        "correct": correct,
        "regret": regret,
        "delta_norms": delta_norms,
        "mean_delta_z_norm": float(np.mean(delta_norms)),
        "max_delta_norm": float(np.max(delta_norms)),
        "mean_delta_w_norm": float(np.mean(dw_norms)),
        "max_abs_vs_host": max_abs_vs_host,
        "rand_norm_err": rand_norm_err,
        "has_nan_inf": has_nan_inf,
    }


def _prep_6c(seed: int, regime: str, cfg: Stage6CConfig) -> dict[str, Any]:
    stream = generate_stream_6c(seed, regime, cfg)
    w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=8.0)
    p_in, w_rec, b_dfa = _build_dale_init_6c(seed, cfg)
    r_rand = np.random.default_rng(int(seed) + 991).normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))
    return {"stream": stream, "w0": w0, "p_in": p_in, "w_rec": w_rec, "b_dfa": b_dfa, "r_rand": r_rand}


def _sum_6c(res: dict[str, Any], shift_step: int) -> dict[str, float]:
    return {
        "post_shift_acc": float(np.mean(res["correct"][shift_step:])),
        "post_shift_nll": float(np.mean(res["nll"][shift_step:])),
        "post_shift_regret": float(np.sum(res["regret"][shift_step:])),
        "tail_acc_200": float(np.mean(res["correct"][-200:])),
        "mean_delta_z_norm": float(res["mean_delta_z_norm"]),
        "max_delta_norm": float(res["max_delta_norm"]),
        "mean_delta_w_norm": float(res["mean_delta_w_norm"]),
        "max_abs_vs_host": float(res["max_abs_vs_host"]),
        "rand_norm_err": float(res["rand_norm_err"]),
        "has_nan_inf": 1.0 if res["has_nan_inf"] else 0.0,
    }


def calibrate_6c_symmetric(
    cal_seeds: tuple[int, ...] = CAL_SEEDS_4,
    eta_grid: tuple[float, ...] = ETA_GRID,
    cfg: Stage6CConfig = Stage6CConfig(),
) -> dict[str, Any]:
    """Symmetric calibration on CAL_SEEDS_4 (N0 + N1 ONLY; zero peeking at N2/N3/DEV)."""
    p0 = [_prep_6c(s, "N0_stationary_linear", cfg) for s in cal_seeds]
    p1 = [_prep_6c(s, "N1_nonlinear_xor_shift", cfg) for s in cal_seeds]
    null_acc = float(np.mean([_sum_6c(_roll_6c("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_acc"] for s, p in zip(cal_seeds, p0)]))
    null_nll = float(np.mean([_sum_6c(_roll_6c("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_nll"] for s, p in zip(cal_seeds, p0)]))

    chosen: dict[str, float] = {}
    grid_table: dict[str, list[dict[str, Any]]] = {}
    for arm in ALL_ADAPTIVE_6C:
        rows, feasible = [], []
        for eta in eta_grid:
            a0, l0, r0, r1 = [], [], [], []
            for s, pk0, pk1 in zip(cal_seeds, p0, p1):
                s0 = _sum_6c(_roll_6c(arm, pk0, s, cfg, eta=eta), cfg.shift_step)
                s1 = _sum_6c(_roll_6c(arm, pk1, s, cfg, eta=eta), cfg.shift_step)
                a0.append(s0["post_shift_acc"])
                l0.append(s0["post_shift_nll"])
                r0.append(s0["post_shift_regret"])
                r1.append(s1["post_shift_regret"])
            m_a0, m_l0, m_r0, m_r1 = float(np.mean(a0)), float(np.mean(l0)), float(np.mean(r0)), float(np.mean(r1))
            ok = (m_a0 >= null_acc - 0.015) and (m_l0 <= null_nll + 0.05)
            row = {"eta": float(eta), "n0_acc": m_a0, "n0_nll": m_l0, "n0_reg": m_r0, "n1_reg": m_r1, "stable": bool(ok)}
            rows.append(row)
            if ok:
                feasible.append(row)
        pick = min(feasible, key=lambda r: (round(r["n1_reg"], 1), r["n0_reg"])) if feasible else rows[0]
        chosen[arm] = float(pick["eta"])
        grid_table[arm] = rows
    return {"cal_seeds": list(cal_seeds), "eta_grid": list(eta_grid), "null_n0_acc": null_acc, "null_n0_nll": null_nll, "chosen_eta": chosen, "grid_table": grid_table}


def evaluate_stage6c_criteria(
    summary: dict[str, dict[str, dict[str, float]]],
    paired: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    n0, n1, n2, n3 = (summary[r] for r in REGIMES_6C)
    d1_checks = {
        "n0_null_ceiling": n0["N_alpha0_null"]["post_shift_acc"] >= 0.78,
        "n1_linear_trapped": n1["B_online_linear"]["post_shift_acc"] <= 0.32 and n1["B_online_lora"]["post_shift_acc"] <= 0.32,
        "n1_mlp_solves": n1["B_online_mlp_bp"]["post_shift_acc"] >= 0.55,
        "n2_memoryless_capped": n2["B_online_linear"]["post_shift_acc"] <= 0.50 and n2["B_online_mlp_bp"]["post_shift_acc"] <= 0.50,
        "n2_rnn_solves": n2["B_online_rnn_bp"]["post_shift_acc"] >= 0.60,
        "n3_memoryless_trapped": n3["B_online_linear"]["post_shift_acc"] <= 0.32 and n3["B_online_mlp_bp"]["post_shift_acc"] <= 0.32,
        "n3_rnn_solves": n3["B_online_rnn_bp"]["post_shift_acc"] >= 0.50,
        "rand_null_nonbeneficial": (
            n1["N_rand_norm_matched"]["post_shift_acc"] <= 0.35
            and n2["N_rand_norm_matched"]["post_shift_acc"] <= 0.50
            and n3["N_rand_norm_matched"]["post_shift_acc"] <= 0.35
        ),
        "exact_alpha0_zero": max(summary[r]["N_alpha0_null"]["max_abs_vs_host"] for r in REGIMES_6C) == 0.0,
        "rand_norm_exact_and_finite": (
            max(summary[r]["N_rand_norm_matched"]["rand_norm_err"] for r in REGIMES_6C) < 1e-12
            and max(summary[r][a]["has_nan_inf"] for r in REGIMES_6C for a in ALL_ARMS_6C) == 0.0
        ),
    }
    d1 = all(d1_checks.values())

    d2 = (
        n0["JDNA_rec_dfa"]["post_shift_acc"] >= 0.80
        and paired["vs_linear"]["N2_aliased_temporal_lag"]["post_shift_regret"]["ci95"][1] < 0.0
        and paired["vs_linear"]["N3_spatiotemporal_xor"]["post_shift_regret"]["ci95"][1] < 0.0
        and paired["vs_mlp_bp"]["N2_aliased_temporal_lag"]["post_shift_regret"]["ci95"][1] < 0.0
        and paired["vs_mlp_bp"]["N3_spatiotemporal_xor"]["post_shift_regret"]["ci95"][1] < 0.0
    )
    d3 = (
        paired["vs_no_rec"]["N2_aliased_temporal_lag"]["post_shift_regret"]["ci95"][1] < 0.0
        and paired["vs_no_rec"]["N3_spatiotemporal_xor"]["post_shift_regret"]["ci95"][1] < 0.0
    )
    beats_rnn = any(
        paired["vs_rnn_bp"][r]["post_shift_regret"]["ci95"][1] < 0.0
        for r in ("N1_nonlinear_xor_shift", "N2_aliased_temporal_lag", "N3_spatiotemporal_xor")
    )
    within_10pct = all(
        summary[r]["JDNA_rec_dfa"]["post_shift_regret"] <= 1.10 * summary[r]["B_online_rnn_bp"]["post_shift_regret"]
        for r in REGIMES_6C
    )
    d4 = beats_rnn or within_10pct
    d5 = d1 and d2 and d3 and d4
    return {
        "d1_checks": d1_checks,
        "criteria": {
            "D1_linear_and_memoryless_barriers_verified": bool(d1),
            "D2_jdna_breaks_linear_and_memoryless_barriers": bool(d2),
            "D3_recurrence_causally_necessary": bool(d3),
            "D4_jdna_competitive_with_matched_rnn_bp": bool(d4),
            "D5_downstream_promotion_gate": bool(d5),
        },
        "jdna_beats_rnn_ci": bool(beats_rnn),
        "jdna_within_10pct_rnn_all": bool(within_10pct),
    }


def run_stage6c(seeds: tuple[int, ...] = tuple(DEV_SEEDS_8), cfg: Stage6CConfig = Stage6CConfig()) -> dict[str, Any]:
    assert not (set(CAL_SEEDS_4) & set(seeds)), "CAL_SEEDS_4 must be disjoint from eval seeds"
    ceilings = analytical_stage6c_ceilings(cfg.vocab_size, cfg.p_dom)
    cal = calibrate_6c_symmetric(CAL_SEEDS_4, ETA_GRID, cfg)
    chosen = cal["chosen_eta"]

    per_seed: dict[str, dict[str, list[dict[str, float]]]] = {r: {a: [] for a in ALL_ARMS_6C} for r in REGIMES_6C}
    for seed in seeds:
        for reg in REGIMES_6C:
            pk = _prep_6c(seed, reg, cfg)
            rj = _roll_6c("JDNA_rec_dfa", pk, seed, cfg, eta=chosen["JDNA_rec_dfa"])
            per_seed[reg]["JDNA_rec_dfa"].append(_sum_6c(rj, cfg.shift_step))
            for arm in ALL_ARMS_6C:
                if arm == "JDNA_rec_dfa":
                    continue
                rr = _roll_6c(
                    arm, pk, seed, cfg,
                    eta=chosen.get(arm, 0.0),
                    jdna_delta_norms=rj["delta_norms"] if arm == "N_rand_norm_matched" else None,
                )
                per_seed[reg][arm].append(_sum_6c(rr, cfg.shift_step))

    mkeys = (
        "post_shift_acc", "post_shift_nll", "post_shift_regret", "tail_acc_200",
        "mean_delta_z_norm", "max_delta_norm", "mean_delta_w_norm",
        "max_abs_vs_host", "rand_norm_err", "has_nan_inf",
    )
    summary = {
        r: {a: {m: float(np.mean([row[m] for row in per_seed[r][a]])) for m in mkeys} for a in ALL_ARMS_6C}
        for r in REGIMES_6C
    }

    def _pair(other: str) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            r: {
                m: _paired_bootstrap_ci(np.asarray([x[m] - y[m] for x, y in zip(per_seed[r]["JDNA_rec_dfa"], per_seed[r][other])]))
                for m in ("post_shift_regret", "post_shift_acc", "tail_acc_200")
            }
            for r in REGIMES_6C
        }

    paired = {
        "vs_linear": _pair("B_online_linear"),
        "vs_mlp_bp": _pair("B_online_mlp_bp"),
        "vs_rnn_bp": _pair("B_online_rnn_bp"),
        "vs_no_rec": _pair("JDNA_no_rec"),
        "vs_frozen_rec": _pair("JDNA_frozen_rec"),
    }
    crit = evaluate_stage6c_criteria(summary, paired)
    return {
        "schema": "jomission.jdna_learn.stage6c_nonconvex_po.v1",
        "cal_seeds": list(CAL_SEEDS_4),
        "eval_seeds": list(seeds),
        "config": cfg.__dict__,
        "analytical_ceilings": ceilings,
        "calibration": cal,
        "budget": budget_6c(cfg),
        "summary": summary,
        "paired_jdna_rec_dfa": paired,
        "criteria": crit,
    }
