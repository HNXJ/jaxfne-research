"""Stage 6E: Jacobian-propagating forward eligibility vs exact RTRL and fixed buffers.

Preserves Stages 6A, 6B, 6C, and 6D untouched (including D1-D5 and E1-E5 negative
results). Pure-NumPy CPU execution. Zero host backprop; zero passive xl_surprise
reopening.

Implements:
- Exact forward sensitivity (``RTRL_Exact``) as the mathematical reference.
- Exact forward sensitivity with fixed Dale-law random feedback (``RTRL_DFA``),
  isolating spatial feedback transport from diagonalization.
- Diagonal/local Jacobian-propagating eligibility (``DiagJac_Sym`` and candidate
  ``DiagJac_DFA``), keeping strictly synapse-local state and zero cross-layer
  weight transport.
- Immediate DFA (``CA_DFA_Imm``), 1-step truncated BPTT (``B_online_rnn_bptt1``),
  explicit lag buffers (``B_lag_buffer_k2``, ``B_lag_buffer_k6``), frozen Dale
  reservoir (``JDNA_frozen_rec``), memoryless linear baseline, norm-matched
  random null, and exact alpha=0 null.

Hard gate F1 numerically verifies exact RTRL against central finite differences,
diagonal-W_rec equivalence between ``DiagJac_Sym`` and ``RTRL_Exact``, and 1-step
BPTT equivalence against 1-step-truncated RTRL BEFORE running learning experiments.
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
)

CAL_SEEDS_4: tuple[int, ...] = (12010, 12011, 12012, 12013)
DEV_SEEDS_4: tuple[int, ...] = (12018, 12019, 12020, 12021)
ETA_GRID: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.35, 0.60)
R4_BUDGET_CAP_FLOATS: int = 224

REGIMES_6E: tuple[str, ...] = (
    "R0_stationary_linear",
    "R1_fixed_lag2",
    "R2_variable_lag",
    "R3_distractor_latch",
    "R4_memory_budget",
)

RECURRENT_RULES_6E: tuple[str, ...] = (
    "RTRL_Exact",
    "RTRL_DFA",
    "DiagJac_Sym",
    "DiagJac_DFA",
    "CA_DFA_Imm",
    "B_online_rnn_bptt1",
)

ALL_ADAPTIVE_6E: tuple[str, ...] = (
    *RECURRENT_RULES_6E,
    "B_lag_buffer_k2",
    "B_lag_buffer_k6",
    "JDNA_frozen_rec",
    "B_online_linear",
)

ALL_ARMS_6E: tuple[str, ...] = (
    *ALL_ADAPTIVE_6E,
    "N_rand_norm_matched",
    "N_alpha0_null",
)

OVER_BUDGET_R4_ARMS: frozenset[str] = frozenset({
    "RTRL_Exact",
    "RTRL_DFA",
    "B_lag_buffer_k6",
})

VARIABLE_LAG_BLOCKS: tuple[int, ...] = (3, 5, 1, 4)


@dataclass(frozen=True)
class Stage6EConfig:
    vocab_size: int = 4
    d_model: int = 16
    hidden_dim: int = 12
    hidden_dim_budget: int = 4
    stream_len: int = 1400
    shift_step: int = 200
    cal_len: int = 640
    p_dom: float = 0.85
    p_cue: float = 0.20
    sig_amp: float = 0.45
    tau_min: float = 0.5
    tau_max: float = 6.0
    eps_z_max: float = 8.0
    w_norm_max: float = 6.0
    wd: float = 0.005


def _leaky_alpha(hidden_dim: int, cfg: Stage6EConfig) -> np.ndarray:
    """Deterministic log-spaced leak rates alpha = 1 - exp(-1/tau) in (0, 1)."""
    taus = np.geomspace(cfg.tau_min, cfg.tau_max, num=hidden_dim, dtype=np.float64)
    return 1.0 - np.exp(-1.0 / taus)


def analytical_stage6e_ceilings(cfg: Stage6EConfig = Stage6EConfig()) -> dict[str, Any]:
    """Closed-form Bayes, memoryless, and lag-buffer accuracy/NLL ceilings."""
    v = cfg.vocab_size
    p_dom = cfg.p_dom
    p_slip = (1.0 - p_dom) / float(v - 1)
    p_cue = cfg.p_cue
    nll_bayes = -p_dom * math.log(p_dom) - (1.0 - p_dom) * math.log(p_slip)

    # Generic memoryless ceiling when lagged bit a is unobserved (exact on R1 & R2)
    p_match_half = 0.5 * (p_dom + p_slip)
    nll_memless_lag = -(2.0 * p_match_half * math.log(p_match_half) + 2.0 * p_slip * math.log(p_slip))

    # R2_variable_lag: 4 equal blocks [3, 5, 1, 4]; k2 covers only lag=1 (1/4 of post-shift)
    frac_k2_r2 = sum(1 for lag in VARIABLE_LAG_BLOCKS if lag <= 2) / float(len(VARIABLE_LAG_BLOCKS))
    acc_k2_r2 = frac_k2_r2 * p_dom + (1.0 - frac_k2_r2) * p_match_half
    frac_k6_r2 = sum(1 for lag in VARIABLE_LAG_BLOCKS if lag <= 6) / float(len(VARIABLE_LAG_BLOCKS))
    acc_k6_r2 = frac_k6_r2 * p_dom + (1.0 - frac_k6_r2) * p_match_half

    # R3_distractor_latch: cue visible with prob 1 - (1 - p_cue)^(k + 1) for buffer [h_t..h_{t-k}]
    def _latch_acc(k: int) -> tuple[float, float]:
        vis = 1.0 - (1.0 - p_cue) ** (k + 1)
        return float(vis), float(vis * p_dom + (1.0 - vis) * p_match_half)

    vis_k0, acc_k0_r3 = _latch_acc(0)
    vis_k2, acc_k2_r3 = _latch_acc(2)
    vis_k6, acc_k6_r3 = _latch_acc(6)

    return {
        "vocab_size": float(v),
        "p_dom": float(p_dom),
        "p_slip": float(p_slip),
        "p_cue": float(p_cue),
        "acc_bayes": float(p_dom),
        "nll_bayes": float(nll_bayes),
        "acc_memless_lag": float(p_match_half),
        "nll_memless_lag": float(nll_memless_lag),
        "R2_k2_visible_frac": float(frac_k2_r2),
        "R2_acc_k2_ceiling": float(acc_k2_r2),
        "R2_acc_k6_ceiling": float(acc_k6_r2),
        "R3_k0_visible_frac": vis_k0,
        "R3_acc_memless_ceiling": acc_k0_r3,
        "R3_k2_visible_frac": vis_k2,
        "R3_acc_k2_ceiling": acc_k2_r3,
        "R3_k6_visible_frac": vis_k6,
        "R3_acc_k6_ceiling": acc_k6_r3,
    }


def _generate_stream_6e(seed: int, regime: str, cfg: Stage6EConfig) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    g_raw = rng.normal(0.0, 1.0, size=(cfg.d_model, cfg.d_model))
    q_rot, _ = np.linalg.qr(g_raw)
    nuis_dim = cfg.d_model - 4
    nuis_amp = math.sqrt(max(1e-8, (1.0 - 4.0 * cfg.sig_amp * cfg.sig_amp) / float(nuis_dim)))
    p_slip = (1.0 - cfg.p_dom) / float(cfg.vocab_size - 1)
    block_len = max(1, (cfg.stream_len - cfg.shift_step) // len(VARIABLE_LAG_BLOCKS))

    def _sample(n_steps: int, reg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.zeros((n_steps, cfg.d_model), dtype=np.float64)
        y = np.zeros((n_steps,), dtype=np.int64)
        p_or = np.zeros((n_steps, cfg.vocab_size), dtype=np.float64)
        hist_a = [int(rng.integers(0, 2)) for _ in range(8)]
        latch_a = int(rng.integers(0, 2))
        for t in range(n_steps):
            b_c = rng.choice(np.asarray([-1.0, 1.0]), size=(4,))
            nuis = rng.choice(np.asarray([-1.0, 1.0]), size=(nuis_dim,))
            a_c = int(b_c[0] > 0)
            b_cur = int(b_c[1] > 0)

            u_sig = cfg.sig_amp * b_c.copy()
            if reg in ("R3_distractor_latch", "R4_memory_budget") and t >= cfg.shift_step:
                is_cue = bool(rng.random() < cfg.p_cue)
                if is_cue:
                    latch_a = a_c
                    u_sig[2] = cfg.sig_amp
                else:
                    u_sig[0] = 0.0
                    u_sig[2] = -cfg.sig_amp
                tgt = 2 * latch_a + b_cur
            elif reg == "R0_stationary_linear" or t < cfg.shift_step:
                tgt = 2 * a_c + b_cur
            elif reg == "R1_fixed_lag2":
                tgt = 2 * hist_a[-2] + b_cur
            elif reg == "R2_variable_lag":
                b_idx = min(len(VARIABLE_LAG_BLOCKS) - 1, (t - cfg.shift_step) // block_len)
                lag = VARIABLE_LAG_BLOCKS[b_idx]
                tgt = 2 * hist_a[-lag] + b_cur
            else:
                raise ValueError(f"Unknown Stage 6E regime: {reg}")

            u = np.concatenate([u_sig, nuis_amp * nuis])
            h[t] = q_rot @ u
            probs = np.full((cfg.vocab_size,), p_slip, dtype=np.float64)
            probs[tgt] = cfg.p_dom
            y[t] = int(rng.choice(cfg.vocab_size, p=probs))
            p_or[t] = probs
            hist_a.append(a_c)
            hist_a.pop(0)
        return h, y, p_or

    h_cal, y_cal, _ = _sample(cfg.cal_len, "R0_stationary_linear")
    h_ev, y_ev, p_oracle = _sample(cfg.stream_len, regime)
    return {"h_cal": h_cal, "y_cal": y_cal, "h_ev": h_ev, "y_ev": y_ev, "p_oracle": p_oracle}


def _prep_6e(seed: int, regime: str, cfg: Stage6EConfig, *, hidden_dim: int | None = None) -> dict[str, Any]:
    r_h = int(cfg.hidden_dim if hidden_dim is None else hidden_dim)
    stream = _generate_stream_6e(seed, regime, cfg)
    w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=8.0)
    c6 = Stage6CConfig(vocab_size=cfg.vocab_size, d_model=cfg.d_model, hidden_dim=r_h)
    p_in, w_rec, b_dfa = _build_dale_init_6c(seed, c6)
    r_rand = np.random.default_rng(int(seed) + 991).normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))
    return {
        "stream": stream,
        "w0": w0,
        "p_in": p_in,
        "w_rec": w_rec,
        "b_dfa": b_dfa,
        "r_rand": r_rand,
        "hidden_dim": r_h,
    }


def budget_6e(hidden_dim: int = 12, cfg: Stage6EConfig = Stage6EConfig()) -> dict[str, dict[str, Any]]:
    """Explicit parameter, sensitivity/eligibility/buffer state, frozen param, and FLOPs accounting."""
    v, d, r_h = cfg.vocab_size, cfg.d_model, int(hidden_dim)
    rec_plastic = r_h * d + r_h * r_h + r_h + v * r_h
    hid_params = r_h * d + r_h * r_h + r_h
    rtrl_floats = r_h * hid_params
    out: dict[str, dict[str, Any]] = {
        "RTRL_Exact": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": rtrl_floats,
            "total_state_floats": rec_plastic + rtrl_floats,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * rec_plastic + r_h * rtrl_floats),
        },
        "RTRL_DFA": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": rtrl_floats,
            "total_state_floats": rec_plastic + rtrl_floats,
            "frozen_params": r_h * v,
            "approx_flops_per_token": 2 * (2 * rec_plastic + r_h * rtrl_floats + r_h * v),
        },
        "DiagJac_Sym": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": hid_params,
            "total_state_floats": rec_plastic + hid_params,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * rec_plastic + 2 * hid_params),
        },
        "DiagJac_DFA": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": hid_params,
            "total_state_floats": rec_plastic + hid_params,
            "frozen_params": r_h * v,
            "approx_flops_per_token": 2 * (2 * rec_plastic + 2 * hid_params + r_h * v),
        },
        "CA_DFA_Imm": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": 0,
            "total_state_floats": rec_plastic,
            "frozen_params": r_h * v,
            "approx_flops_per_token": 2 * (2 * rec_plastic + r_h * v),
        },
        "B_online_rnn_bptt1": {
            "active_plastic_params": rec_plastic,
            "extra_state_floats": d + 3 * r_h,
            "total_state_floats": rec_plastic + d + 3 * r_h,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (3 * rec_plastic),
        },
        "B_lag_buffer_k2": {
            "active_plastic_params": v * 3 * d,
            "extra_state_floats": 2 * d,
            "total_state_floats": v * 3 * d + 2 * d,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * v * 3 * d),
        },
        "B_lag_buffer_k6": {
            "active_plastic_params": v * 7 * d,
            "extra_state_floats": 6 * d,
            "total_state_floats": v * 7 * d + 6 * d,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * v * 7 * d),
        },
        "JDNA_frozen_rec": {
            "active_plastic_params": r_h * d + r_h + v * r_h,
            "extra_state_floats": 0,
            "total_state_floats": r_h * d + r_h + v * r_h,
            "frozen_params": r_h * r_h + r_h * v,
            "approx_flops_per_token": 2 * (2 * (r_h * d + r_h + v * r_h) + r_h * r_h + r_h * v),
        },
        "B_online_linear": {
            "active_plastic_params": v * d,
            "extra_state_floats": 0,
            "total_state_floats": v * d,
            "frozen_params": 0,
            "approx_flops_per_token": 2 * (2 * v * d),
        },
        "N_rand_norm_matched": {
            "active_plastic_params": 0,
            "extra_state_floats": 0,
            "total_state_floats": 0,
            "frozen_params": v * d,
            "approx_flops_per_token": 2 * (v * d),
        },
        "N_alpha0_null": {
            "active_plastic_params": 0,
            "extra_state_floats": 0,
            "total_state_floats": 0,
            "frozen_params": 0,
            "approx_flops_per_token": 0,
        },
    }
    for arm, rec in out.items():
        rec["over_budget_for_r4"] = bool(arm in OVER_BUDGET_R4_ARMS or (r_h == cfg.hidden_dim_budget and rec["total_state_floats"] > R4_BUDGET_CAP_FLOATS))
    return out


def _convergence_step(correct: np.ndarray, shift_step: int, target: float = 0.60, win: int = 50) -> float:
    seg = correct[shift_step:]
    for off in range(win, len(seg) + 1):
        if float(np.mean(seg[off - win : off])) >= target:
            return float(off)
    return float(len(seg) + 1)


def _leaky_seq_nll(
    w_fast: np.ndarray,
    p_in: np.ndarray,
    w_rec: np.ndarray,
    b1: np.ndarray,
    w0: np.ndarray,
    h_ev: np.ndarray,
    y_ev: np.ndarray,
    alpha: np.ndarray,
) -> float:
    """Exact unclipped sum of NLLs for finite-difference gradient verification."""
    r_h = p_in.shape[0]
    one_m_a = 1.0 - alpha
    s_prev = np.zeros((r_h,), dtype=np.float64)
    total = 0.0
    for t in range(h_ev.shape[0]):
        ht = h_ev[t]
        u_t = p_in @ ht + w_rec @ s_prev + b1
        s_t = one_m_a * s_prev + alpha * np.tanh(u_t)
        probs = _softmax(w0 @ ht + w_fast @ s_t)
        total += -math.log(max(1e-15, float(probs[int(y_ev[t])])))
        s_prev = s_t
    return total


def _leaky_seq_grads(
    mode: str,
    w_fast: np.ndarray,
    p_in: np.ndarray,
    w_rec: np.ndarray,
    b1: np.ndarray,
    b_dfa: np.ndarray,
    w0: np.ndarray,
    h_ev: np.ndarray,
    y_ev: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulated ascent gradients (-d sum NLL / d theta) for verification & alignment."""
    r_h, d = p_in.shape
    v = w_fast.shape[0]
    one_m_a = 1.0 - alpha
    idx = np.arange(r_h)

    s_prev = np.zeros((r_h,), dtype=np.float64)
    s_prev2 = np.zeros((r_h,), dtype=np.float64)
    h_prev = np.zeros((d,), dtype=np.float64)
    a_prev = np.zeros((r_h,), dtype=np.float64)

    g_wf = np.zeros_like(w_fast)
    g_p = np.zeros_like(p_in)
    g_r = np.zeros_like(w_rec)
    g_b = np.zeros_like(b1)

    G_p = np.zeros((r_h, r_h, d), dtype=np.float64)
    G_r = np.zeros((r_h, r_h, r_h), dtype=np.float64)
    G_b = np.zeros((r_h, r_h), dtype=np.float64)

    E_p = np.zeros((r_h, d), dtype=np.float64)
    E_r = np.zeros((r_h, r_h), dtype=np.float64)
    E_b = np.zeros((r_h,), dtype=np.float64)

    for t in range(h_ev.shape[0]):
        ht = h_ev[t]
        u_t = p_in @ ht + w_rec @ s_prev + b1
        th = np.tanh(u_t)
        s_t = one_m_a * s_prev + alpha * th
        a_t = alpha * (1.0 - th * th)

        probs = _softmax(w0 @ ht + w_fast @ s_t)
        y_oh = np.zeros((v,), dtype=np.float64)
        y_oh[int(y_ev[t])] = 1.0
        err = y_oh - probs
        g_wf += np.outer(err, s_t)

        if mode in ("RTRL_Exact", "RTRL_DFA", "RTRL_Trunc1"):
            J_t = a_t[:, None] * w_rec
            J_t[idx, idx] += one_m_a
            if mode == "RTRL_Trunc1":
                G_p = np.zeros((r_h, r_h, d), dtype=np.float64)
                G_r = np.zeros((r_h, r_h, r_h), dtype=np.float64)
                G_b = np.zeros((r_h, r_h), dtype=np.float64)
                if t > 0:
                    G_p[idx, idx, :] = a_prev[:, None] * h_prev[None, :]
                    G_r[idx, idx, :] = a_prev[:, None] * s_prev2[None, :]
                    G_b[idx, idx] = a_prev
            G_p = (J_t @ G_p.reshape(r_h, r_h * d)).reshape(r_h, r_h, d)
            G_r = (J_t @ G_r.reshape(r_h, r_h * r_h)).reshape(r_h, r_h, r_h)
            G_b = J_t @ G_b
            G_p[idx, idx, :] += a_t[:, None] * ht[None, :]
            G_r[idx, idx, :] += a_t[:, None] * s_prev[None, :]
            G_b[idx, idx] += a_t
            l_sig = (b_dfa @ err) if mode == "RTRL_DFA" else (w_fast.T @ err)
            g_p += np.tensordot(l_sig, G_p, axes=(0, 0))
            g_r += np.tensordot(l_sig, G_r, axes=(0, 0))
            g_b += l_sig @ G_b
        elif mode in ("DiagJac_Sym", "DiagJac_DFA"):
            d_t = one_m_a + a_t * np.diag(w_rec)
            E_p = d_t[:, None] * E_p + a_t[:, None] * ht[None, :]
            E_r = d_t[:, None] * E_r + a_t[:, None] * s_prev[None, :]
            E_b = d_t * E_b + a_t
            l_sig = (w_fast.T @ err) if mode == "DiagJac_Sym" else (b_dfa @ err)
            g_p += l_sig[:, None] * E_p
            g_r += l_sig[:, None] * E_r
            g_b += l_sig * E_b
        elif mode == "CA_DFA_Imm":
            l_sig = b_dfa @ err
            g_p += np.outer(l_sig * a_t, ht)
            g_r += np.outer(l_sig * a_t, s_prev)
            g_b += l_sig * a_t
        elif mode == "B_online_rnn_bptt1":
            l_sym = w_fast.T @ err
            delta_t = a_t * l_sym
            if t > 0:
                l_prev = one_m_a * l_sym + w_rec.T @ delta_t
                delta_p = a_prev * l_prev
            else:
                delta_p = np.zeros((r_h,), dtype=np.float64)
            g_p += np.outer(delta_t, ht) + np.outer(delta_p, h_prev)
            g_r += np.outer(delta_t, s_prev) + np.outer(delta_p, s_prev2)
            g_b += delta_t + delta_p
        else:
            raise ValueError(f"Unknown grad mode: {mode}")

        s_prev2, s_prev, h_prev, a_prev = s_prev, s_t, ht, a_t

    return g_wf, g_p, g_r, g_b


def _central_fd_grads(
    w_fast: np.ndarray,
    p_in: np.ndarray,
    w_rec: np.ndarray,
    b1: np.ndarray,
    w0: np.ndarray,
    h_ev: np.ndarray,
    y_ev: np.ndarray,
    alpha: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Central finite-difference ascent gradients (-d sum NLL / d theta) for all 396 params."""
    def _fd_arr(arr: np.ndarray, name: str) -> np.ndarray:
        out = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            ix = it.multi_index
            orig = float(arr[ix])
            arr[ix] = orig + eps
            lp = _leaky_seq_nll(w_fast, p_in, w_rec, b1, w0, h_ev, y_ev, alpha)
            arr[ix] = orig - eps
            lm = _leaky_seq_nll(w_fast, p_in, w_rec, b1, w0, h_ev, y_ev, alpha)
            arr[ix] = orig
            out[ix] = -(lp - lm) / (2.0 * eps)
            it.iternext()
        return out

    return (
        _fd_arr(w_fast, "w_fast"),
        _fd_arr(p_in, "p_in"),
        _fd_arr(w_rec, "w_rec"),
        _fd_arr(b1, "b1"),
    )


def _flat_hid(gp: np.ndarray, gr: np.ndarray, gb: np.ndarray) -> np.ndarray:
    return np.concatenate([gp.ravel(), gr.ravel(), gb.ravel()])


def _err_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a - b)
    denom = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
    return {
        "max_abs_err": float(np.max(diff)),
        "max_rel_err": float(np.max(diff / denom)),
    }


def _cosine_and_ratio(cand: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    nc = float(np.linalg.norm(cand))
    nr = float(np.linalg.norm(ref))
    if nr < 1e-12:
        return 0.0, 0.0
    cos = float(np.dot(cand, ref) / (nc * nr)) if nc > 1e-12 else 0.0
    return cos, nc / nr


def verify_stage6e_gradients(
    seed: int = 12018,
    seq_len: int = 12,
    eps: float = 1e-6,
    cfg: Stage6EConfig = Stage6EConfig(),
) -> dict[str, Any]:
    """Hard numerical gradient verification gate (F1) + dense-W_rec alignment diagnostics."""
    pk = _prep_6e(seed, "R3_distractor_latch", cfg, hidden_dim=cfg.hidden_dim)
    h_ev = pk["stream"]["h_ev"][cfg.shift_step : cfg.shift_step + seq_len]
    y_ev = pk["stream"]["y_ev"][cfg.shift_step : cfg.shift_step + seq_len]
    w0 = pk["w0"]
    p_in = pk["p_in"].copy()
    w_rec = pk["w_rec"].copy()
    b_dfa = pk["b_dfa"].copy()
    alpha = _leaky_alpha(cfg.hidden_dim, cfg)

    rng = np.random.default_rng(int(seed) + 6501)
    w_fast = rng.normal(0.0, 0.4, size=(cfg.vocab_size, cfg.hidden_dim))
    b1 = rng.normal(0.0, 0.2, size=(cfg.hidden_dim,))

    # 1. Exact RTRL vs central finite differences across ALL 396 parameters (dense Dale W_rec)
    g_rtrl = _leaky_seq_grads("RTRL_Exact", w_fast, p_in, w_rec, b1, b_dfa, w0, h_ev, y_ev, alpha)
    g_fd = _central_fd_grads(w_fast, p_in, w_rec, b1, w0, h_ev, y_ev, alpha, eps=eps)
    v_rtrl_all = np.concatenate([x.ravel() for x in g_rtrl])
    v_fd_all = np.concatenate([x.ravel() for x in g_fd])
    rtrl_fd_stats = _err_stats(v_rtrl_all, v_fd_all)

    # 2. Diagonal-W_rec identity: DiagJac_Sym == RTRL_Exact < 1e-12 AND == FD < 1e-7
    w_diag = np.diag(np.diag(w_rec))
    # Guarantee nonzero diagonal entries so the test is non-vacuous
    if float(np.max(np.abs(np.diag(w_diag)))) < 0.05:
        w_diag = w_diag + np.diag(np.linspace(0.15, -0.25, cfg.hidden_dim))
    g_rtrl_d = _leaky_seq_grads("RTRL_Exact", w_fast, p_in, w_diag, b1, b_dfa, w0, h_ev, y_ev, alpha)
    g_dj_d = _leaky_seq_grads("DiagJac_Sym", w_fast, p_in, w_diag, b1, b_dfa, w0, h_ev, y_ev, alpha)
    g_fd_d = _central_fd_grads(w_fast, p_in, w_diag, b1, w0, h_ev, y_ev, alpha, eps=eps)
    diag_vs_rtrl = _err_stats(
        np.concatenate([x.ravel() for x in g_dj_d]),
        np.concatenate([x.ravel() for x in g_rtrl_d]),
    )
    diag_vs_fd = _err_stats(
        np.concatenate([x.ravel() for x in g_dj_d]),
        np.concatenate([x.ravel() for x in g_fd_d]),
    )

    # 3. 1-step BPTT == exact 1-step-truncated RTRL on dense Dale W_rec
    g_bp1 = _leaky_seq_grads("B_online_rnn_bptt1", w_fast, p_in, w_rec, b1, b_dfa, w0, h_ev, y_ev, alpha)
    g_tr1 = _leaky_seq_grads("RTRL_Trunc1", w_fast, p_in, w_rec, b1, b_dfa, w0, h_ev, y_ev, alpha)
    bptt1_vs_trunc1 = _err_stats(
        np.concatenate([x.ravel() for x in g_bp1]),
        np.concatenate([x.ravel() for x in g_tr1]),
    )

    # 4. Exact d_t = 0 reduction in online rollout
    cfg_small = Stage6EConfig(stream_len=240, shift_step=60)
    pk_small = _prep_6e(seed, "R3_distractor_latch", cfg_small, hidden_dim=cfg_small.hidden_dim)
    r_imm = _roll_6e("CA_DFA_Imm", pk_small, seed, cfg_small, eta=0.10)
    r_d0 = _roll_6e("DiagJac_DFA", pk_small, seed, cfg_small, eta=0.10, diag_override=0.0)
    d0_reduction_err = float(np.max(np.abs(r_imm["nll"] - r_d0["nll"])))

    # 5. Dense-W_rec hidden-gradient alignment diagnostics across DEV_SEEDS_4
    align_modes = ("RTRL_DFA", "DiagJac_Sym", "DiagJac_DFA", "CA_DFA_Imm", "B_online_rnn_bptt1")
    align_acc: dict[str, dict[str, list[float]]] = {m: {"cos": [], "ratio": []} for m in align_modes}
    for sd in DEV_SEEDS_4:
        pks = _prep_6e(sd, "R3_distractor_latch", cfg, hidden_dim=cfg.hidden_dim)
        hs = pks["stream"]["h_ev"][cfg.shift_step : cfg.shift_step + seq_len]
        ys = pks["stream"]["y_ev"][cfg.shift_step : cfg.shift_step + seq_len]
        rs = np.random.default_rng(int(sd) + 6501)
        wfs = rs.normal(0.0, 0.4, size=(cfg.vocab_size, cfg.hidden_dim))
        bs = rs.normal(0.0, 0.2, size=(cfg.hidden_dim,))
        g_ref = _leaky_seq_grads("RTRL_Exact", wfs, pks["p_in"], pks["w_rec"], bs, pks["b_dfa"], pks["w0"], hs, ys, alpha)
        v_ref = _flat_hid(g_ref[1], g_ref[2], g_ref[3])
        for m in align_modes:
            gm = _leaky_seq_grads(m, wfs, pks["p_in"], pks["w_rec"], bs, pks["b_dfa"], pks["w0"], hs, ys, alpha)
            cos, rat = _cosine_and_ratio(_flat_hid(gm[1], gm[2], gm[3]), v_ref)
            align_acc[m]["cos"].append(cos)
            align_acc[m]["ratio"].append(rat)
    alignment = {
        m: {
            "mean_cosine_vs_rtrl": float(np.mean(align_acc[m]["cos"])),
            "mean_norm_ratio_vs_rtrl": float(np.mean(align_acc[m]["ratio"])),
        }
        for m in align_modes
    }

    checks = {
        "rtrl_vs_fd_abs_ok": bool(rtrl_fd_stats["max_abs_err"] < 1e-7),
        "rtrl_vs_fd_rel_ok": bool(rtrl_fd_stats["max_rel_err"] < 1e-6),
        "diag_eq_rtrl_ok": bool(diag_vs_rtrl["max_abs_err"] < 1e-12),
        "diag_vs_fd_ok": bool(diag_vs_fd["max_abs_err"] < 1e-7),
        "bptt1_eq_trunc1_ok": bool(bptt1_vs_trunc1["max_abs_err"] < 1e-12),
        "diag_zero_reduction_ok": bool(d0_reduction_err == 0.0),
    }
    return {
        "seed": int(seed),
        "seq_len": int(seq_len),
        "eps": float(eps),
        "n_params_checked": int(v_rtrl_all.size),
        "rtrl_vs_fd": rtrl_fd_stats,
        "diag_wrec_diagjac_vs_rtrl": diag_vs_rtrl,
        "diag_wrec_diagjac_vs_fd": diag_vs_fd,
        "bptt1_vs_trunc1_rtrl": bptt1_vs_trunc1,
        "diag_zero_reduction_max_abs_err": d0_reduction_err,
        "dense_wrec_alignment_dev4": alignment,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
    }


def _roll_6e(
    arm: str,
    pack: dict[str, Any],
    seed: int,
    cfg: Stage6EConfig,
    *,
    eta: float = 0.0,
    jdna_delta_norms: np.ndarray | None = None,
    diag_override: float | None = None,
    hid_norm_match: float | None = None,
    eta_out_override: float | None = None,
) -> dict[str, Any]:
    stream = pack["stream"]
    w0 = pack["w0"]
    h_ev = stream["h_ev"]
    y_ev = stream["y_ev"]
    p_oracle = stream["p_oracle"]
    t_len = h_ev.shape[0]
    v, d = cfg.vocab_size, cfg.d_model
    r_h = int(pack["hidden_dim"])
    alpha = _leaky_alpha(r_h, cfg)
    one_m_a = 1.0 - alpha
    idx = np.arange(r_h)
    eta_out = float(eta if eta_out_override is None else eta_out_override)

    nll = np.zeros((t_len,), dtype=np.float64)
    correct = np.zeros((t_len,), dtype=np.float64)
    regret = np.zeros((t_len,), dtype=np.float64)
    delta_norms = np.zeros((t_len,), dtype=np.float64)
    dw_norms = np.zeros((t_len,), dtype=np.float64)
    dhid_norms = np.zeros((t_len,), dtype=np.float64)
    max_abs_vs_host = 0.0
    rand_norm_err = 0.0
    has_nan_inf = False

    w_lin = np.zeros((v, d), dtype=np.float64)
    w_buf2 = np.zeros((v, 3 * d), dtype=np.float64)
    w_buf6 = np.zeros((v, 7 * d), dtype=np.float64)
    buf_h = [np.zeros((d,), dtype=np.float64) for _ in range(6)]

    # Shared Dale-law initializers across all recurrent arms
    p_in = pack["p_in"].copy()
    w_rec = pack["w_rec"].copy()
    b_dfa = pack["b_dfa"]
    r_rand = pack["r_rand"]
    b1 = np.zeros((r_h,), dtype=np.float64)
    w_fast = np.zeros((v, r_h), dtype=np.float64)

    s_prev = np.zeros((r_h,), dtype=np.float64)
    s_prev2 = np.zeros((r_h,), dtype=np.float64)
    h_prev = np.zeros((d,), dtype=np.float64)
    a_prev = np.zeros((r_h,), dtype=np.float64)

    # Sensitivity / eligibility state
    G_p = np.zeros((r_h, r_h, d), dtype=np.float64) if arm in ("RTRL_Exact", "RTRL_DFA") else None
    G_r = np.zeros((r_h, r_h, r_h), dtype=np.float64) if arm in ("RTRL_Exact", "RTRL_DFA") else None
    G_b = np.zeros((r_h, r_h), dtype=np.float64) if arm in ("RTRL_Exact", "RTRL_DFA") else None

    E_p = np.zeros((r_h, d), dtype=np.float64)
    E_r = np.zeros((r_h, r_h), dtype=np.float64)
    E_b = np.zeros((r_h,), dtype=np.float64)

    is_recurrent = arm in RECURRENT_RULES_6E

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
            x_buf2 = np.concatenate([ht, buf_h[0], buf_h[1]])
            dz = _clip_vec_norm(w_buf2 @ x_buf2, cfg.eps_z_max)
        elif arm == "B_lag_buffer_k6":
            x_buf6 = np.concatenate([ht, *buf_h])
            dz = _clip_vec_norm(w_buf6 @ x_buf6, cfg.eps_z_max)
        elif is_recurrent or arm == "JDNA_frozen_rec":
            u_t = p_in @ ht + w_rec @ s_prev + b1
            th = np.tanh(u_t)
            s_t = one_m_a * s_prev + alpha * th
            a_t = alpha * (1.0 - th * th)
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
        else:
            raise ValueError(f"Unknown Stage 6E arm: {arm}")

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
            dw = eta * np.outer(err, x_buf2) - cfg.wd * w_buf2
            w_buf2 = _clip_mat_norm(w_buf2 + dw, cfg.w_norm_max)
            dw_norms[t] = float(np.linalg.norm(dw))
            buf_h = [ht, *buf_h[:-1]]
        elif arm == "B_lag_buffer_k6":
            dw = eta * np.outer(err, x_buf6) - cfg.wd * w_buf6
            w_buf6 = _clip_mat_norm(w_buf6 + dw, cfg.w_norm_max)
            dw_norms[t] = float(np.linalg.norm(dw))
            buf_h = [ht, *buf_h[:-1]]
        elif is_recurrent:
            g_wf = np.outer(err, s_t)
            if arm in ("RTRL_Exact", "RTRL_DFA"):
                assert G_p is not None and G_r is not None and G_b is not None
                J_t = a_t[:, None] * w_rec
                J_t[idx, idx] += one_m_a
                G_p = (J_t @ G_p.reshape(r_h, r_h * d)).reshape(r_h, r_h, d)
                G_r = (J_t @ G_r.reshape(r_h, r_h * r_h)).reshape(r_h, r_h, r_h)
                G_b = J_t @ G_b
                G_p[idx, idx, :] += a_t[:, None] * ht[None, :]
                G_r[idx, idx, :] += a_t[:, None] * s_prev[None, :]
                G_b[idx, idx] += a_t
                l_sig = (w_fast.T @ err) if arm == "RTRL_Exact" else (b_dfa @ err)
                g_p = np.tensordot(l_sig, G_p, axes=(0, 0))
                g_r = np.tensordot(l_sig, G_r, axes=(0, 0))
                g_b = l_sig @ G_b
            elif arm in ("DiagJac_Sym", "DiagJac_DFA"):
                if diag_override is None:
                    d_t = one_m_a + a_t * np.diag(w_rec)
                else:
                    d_t = np.full((r_h,), float(diag_override), dtype=np.float64)
                if diag_override == 0.0:
                    E_p = a_t[:, None] * ht[None, :]
                    E_r = a_t[:, None] * s_prev[None, :]
                    E_b = a_t.copy()
                else:
                    E_p = d_t[:, None] * E_p + a_t[:, None] * ht[None, :]
                    E_r = d_t[:, None] * E_r + a_t[:, None] * s_prev[None, :]
                    E_b = d_t * E_b + a_t
                l_sig = (w_fast.T @ err) if arm == "DiagJac_Sym" else (b_dfa @ err)
                g_p = l_sig[:, None] * E_p
                g_r = l_sig[:, None] * E_r
                g_b = l_sig * E_b
            elif arm == "CA_DFA_Imm":
                l_sig = b_dfa @ err
                g_p = l_sig[:, None] * (a_t[:, None] * ht[None, :])
                g_r = l_sig[:, None] * (a_t[:, None] * s_prev[None, :])
                g_b = l_sig * a_t
            elif arm == "B_online_rnn_bptt1":
                l_sym = w_fast.T @ err
                delta_t = a_t * l_sym
                if t > 0:
                    l_prev = one_m_a * l_sym + w_rec.T @ delta_t
                    delta_p = a_prev * l_prev
                else:
                    delta_p = np.zeros((r_h,), dtype=np.float64)
                g_p = np.outer(delta_t, ht) + np.outer(delta_p, h_prev)
                g_r = np.outer(delta_t, s_prev) + np.outer(delta_p, s_prev2)
                g_b = delta_t + delta_p
            else:
                raise ValueError(arm)

            if hid_norm_match is not None:
                gn = math.sqrt(float(np.sum(g_p * g_p) + np.sum(g_r * g_r) + np.sum(g_b * g_b)))
                scale = (float(hid_norm_match) / gn) if gn > 1e-12 else 0.0
                sp, sr_d, sb = scale * g_p, scale * g_r, scale * g_b
            else:
                sp, sr_d, sb = eta * g_p, eta * g_r, eta * g_b

            dwf = eta_out * g_wf - cfg.wd * w_fast
            dpin = sp - cfg.wd * p_in
            dwr = sr_d - cfg.wd * w_rec
            db1 = sb - cfg.wd * b1
            w_fast = _clip_mat_norm(w_fast + dwf, cfg.w_norm_max)
            p_in = _clip_mat_norm(p_in + dpin, cfg.w_norm_max)
            w_rec = _clip_mat_norm(w_rec + dwr, cfg.w_norm_max)
            b1 = _clip_vec_norm(b1 + db1, cfg.w_norm_max)
            dhid_n = math.sqrt(float(np.sum(dpin * dpin) + np.sum(dwr * dwr) + np.sum(db1 * db1)))
            dhid_norms[t] = dhid_n
            dw_norms[t] = math.sqrt(float(np.sum(dwf * dwf)) + dhid_n * dhid_n)
            s_prev2, s_prev, h_prev, a_prev = s_prev, s_t, ht, a_t
        elif arm == "JDNA_frozen_rec":
            l_sig = b_dfa @ err
            dwf = eta_out * np.outer(err, s_t) - cfg.wd * w_fast
            dpin = eta * np.outer(l_sig * a_t, ht) - cfg.wd * p_in
            db1 = eta * (l_sig * a_t) - cfg.wd * b1
            w_fast = _clip_mat_norm(w_fast + dwf, cfg.w_norm_max)
            p_in = _clip_mat_norm(p_in + dpin, cfg.w_norm_max)
            b1 = _clip_vec_norm(b1 + db1, cfg.w_norm_max)
            dhid_n = math.sqrt(float(np.sum(dpin * dpin) + np.sum(db1 * db1)))
            dhid_norms[t] = dhid_n
            dw_norms[t] = math.sqrt(float(np.sum(dwf * dwf)) + dhid_n * dhid_n)
            s_prev = s_t

    return {
        "nll": nll,
        "correct": correct,
        "regret": regret,
        "delta_norms": delta_norms,
        "mean_delta_z_norm": float(np.mean(delta_norms)),
        "max_delta_norm": float(np.max(delta_norms)),
        "mean_delta_w_norm": float(np.mean(dw_norms)),
        "mean_delta_hid_norm": float(np.mean(dhid_norms)),
        "max_abs_vs_host": max_abs_vs_host,
        "rand_norm_err": rand_norm_err,
        "has_nan_inf": has_nan_inf,
    }


def _sum_6e(res: dict[str, Any], shift_step: int) -> dict[str, float]:
    return {
        "post_shift_acc": float(np.mean(res["correct"][shift_step:])),
        "post_shift_nll": float(np.mean(res["nll"][shift_step:])),
        "post_shift_regret": float(np.sum(res["regret"][shift_step:])),
        "tail_acc_200": float(np.mean(res["correct"][-200:])),
        "conv_step_60": _convergence_step(res["correct"], shift_step, target=0.60, win=50),
        "mean_delta_z_norm": float(res["mean_delta_z_norm"]),
        "max_delta_norm": float(res["max_delta_norm"]),
        "mean_delta_w_norm": float(res["mean_delta_w_norm"]),
        "mean_delta_hid_norm": float(res["mean_delta_hid_norm"]),
        "max_abs_vs_host": float(res["max_abs_vs_host"]),
        "rand_norm_err": float(res["rand_norm_err"]),
        "has_nan_inf": 1.0 if res["has_nan_inf"] else 0.0,
    }


def calibrate_6e_symmetric(
    cal_seeds: tuple[int, ...] = CAL_SEEDS_4,
    eta_grid: tuple[float, ...] = ETA_GRID,
    cfg: Stage6EConfig = Stage6EConfig(),
    *,
    hidden_dim: int = 12,
    arms: tuple[str, ...] = ALL_ADAPTIVE_6E,
) -> dict[str, Any]:
    """Symmetric calibration on CAL_SEEDS_4 (R0 + R1 ONLY; zero peeking at R2/R3/R4/DEV)."""
    p0 = [_prep_6e(s, "R0_stationary_linear", cfg, hidden_dim=hidden_dim) for s in cal_seeds]
    p1 = [_prep_6e(s, "R1_fixed_lag2", cfg, hidden_dim=hidden_dim) for s in cal_seeds]
    null_acc = float(np.mean([_sum_6e(_roll_6e("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_acc"] for s, p in zip(cal_seeds, p0)]))
    null_nll = float(np.mean([_sum_6e(_roll_6e("N_alpha0_null", p, s, cfg), cfg.shift_step)["post_shift_nll"] for s, p in zip(cal_seeds, p0)]))

    chosen: dict[str, float] = {}
    grid_table: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        rows, feasible = [], []
        for eta in eta_grid:
            a0, l0, r0, r1 = [], [], [], []
            for s, pk0, pk1 in zip(cal_seeds, p0, p1):
                s0 = _sum_6e(_roll_6e(arm, pk0, s, cfg, eta=eta), cfg.shift_step)
                s1 = _sum_6e(_roll_6e(arm, pk1, s, cfg, eta=eta), cfg.shift_step)
                a0.append(s0["post_shift_acc"])
                l0.append(s0["post_shift_nll"])
                r0.append(s0["post_shift_regret"])
                r1.append(s1["post_shift_regret"])
            m_a0, m_l0, m_r0, m_r1 = float(np.mean(a0)), float(np.mean(l0)), float(np.mean(r0)), float(np.mean(r1))
            ok = (m_a0 >= null_acc - 0.015) and (m_l0 <= null_nll + 0.05) and math.isfinite(m_r1)
            row = {"eta": float(eta), "r0_acc": m_a0, "r0_nll": m_l0, "r0_reg": m_r0, "r1_reg": m_r1, "stable": bool(ok)}
            rows.append(row)
            if ok:
                feasible.append(row)
        pick = min(feasible, key=lambda r: (round(r["r1_reg"], 1), r["r0_reg"])) if feasible else rows[0]
        chosen[arm] = float(pick["eta"])
        grid_table[arm] = rows
    return {
        "hidden_dim": int(hidden_dim),
        "cal_seeds": list(cal_seeds),
        "eta_grid": list(eta_grid),
        "null_r0_acc": null_acc,
        "null_r0_nll": null_nll,
        "chosen_eta": chosen,
        "grid_table": grid_table,
    }


def _run_rule_vs_stepsize_audit(
    packs: dict[str, list[tuple[int, dict[str, Any]]]],
    cfg: Stage6EConfig,
) -> dict[str, Any]:
    """Separate learning-rule effects from learning-rate & update-magnitude effects."""
    audit_regimes = ("R1_fixed_lag2", "R2_variable_lag", "R3_distractor_latch")
    modes: dict[str, dict[str, Any]] = {
        "fixed_eta_005": {"eta": 0.05, "hid_norm_match": None, "eta_out_override": None},
        "fixed_eta_015": {"eta": 0.15, "hid_norm_match": None, "eta_out_override": None},
        "norm_matched_008": {"eta": 0.15, "hid_norm_match": 0.08, "eta_out_override": 0.15},
    }
    out: dict[str, Any] = {}
    for m_name, kw in modes.items():
        per_reg: dict[str, dict[str, list[dict[str, float]]]] = {}
        summary_m: dict[str, dict[str, dict[str, float]]] = {}
        contrasts_m: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        for reg in audit_regimes:
            per_reg[reg] = {a: [] for a in RECURRENT_RULES_6E}
            for sd, pk in packs[reg]:
                for a in RECURRENT_RULES_6E:
                    per_reg[reg][a].append(_sum_6e(_roll_6e(a, pk, sd, cfg, **kw), cfg.shift_step))
            summary_m[reg] = {
                a: {
                    k: float(np.mean([x[k] for x in per_reg[reg][a]]))
                    for k in ("post_shift_acc", "tail_acc_200", "post_shift_regret", "mean_delta_z_norm", "mean_delta_w_norm", "mean_delta_hid_norm")
                }
                for a in RECURRENT_RULES_6E
            }
            contrasts_m[reg] = {
                "diagjac_dfa_minus_imm": {
                    k: _paired_bootstrap_ci(np.asarray([x[k] - y[k] for x, y in zip(per_reg[reg]["DiagJac_DFA"], per_reg[reg]["CA_DFA_Imm"])]))
                    for k in ("post_shift_regret", "post_shift_acc")
                },
                "diagjac_sym_minus_rtrl_exact": {
                    k: _paired_bootstrap_ci(np.asarray([x[k] - y[k] for x, y in zip(per_reg[reg]["DiagJac_Sym"], per_reg[reg]["RTRL_Exact"])]))
                    for k in ("post_shift_regret", "post_shift_acc")
                },
                "diagjac_dfa_minus_diagjac_sym": {
                    k: _paired_bootstrap_ci(np.asarray([x[k] - y[k] for x, y in zip(per_reg[reg]["DiagJac_DFA"], per_reg[reg]["DiagJac_Sym"])]))
                    for k in ("post_shift_regret", "post_shift_acc")
                },
            }
        out[m_name] = {"settings": kw, "summary": summary_m, "contrasts": contrasts_m}
    return out


def _ci_neg(ci: dict[str, Any]) -> bool:
    return float(ci["ci95"][1]) < 0.0


def _ci_pos(ci: dict[str, Any]) -> bool:
    return float(ci["ci95"][0]) > 0.0


def evaluate_stage6e_criteria(
    grad_check: dict[str, Any],
    summary: dict[str, dict[str, dict[str, float]]],
    paired: dict[str, dict[str, dict[str, dict[str, Any]]]],
    audit: dict[str, Any],
) -> dict[str, Any]:
    """Frozen F1-F6 criteria and deterministic branch closure decision."""
    f1 = bool(grad_check["all_passed"])

    f2_checks = {
        "alpha0_exact_zero_all": all(summary[r]["N_alpha0_null"]["max_abs_vs_host"] == 0.0 for r in REGIMES_6E),
        "rand_norm_matched_exact_all": all(summary[r]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12 for r in REGIMES_6E),
        "zero_nan_inf_all": all(summary[r][a]["has_nan_inf"] == 0.0 for r in REGIMES_6E for a in ALL_ARMS_6E),
        "r0_stable_diagjac_dfa": summary["R0_stationary_linear"]["DiagJac_DFA"]["post_shift_acc"] >= summary["R0_stationary_linear"]["N_alpha0_null"]["post_shift_acc"] - 0.015,
        "r1_k2_solvable": summary["R1_fixed_lag2"]["B_lag_buffer_k2"]["post_shift_acc"] >= 0.72,
        "r2_long_mem_solvable": max(summary["R2_variable_lag"]["RTRL_Exact"]["post_shift_acc"], summary["R2_variable_lag"]["B_lag_buffer_k6"]["post_shift_acc"]) >= 0.62,
        "r3_rtrl_solvable": summary["R3_distractor_latch"]["RTRL_Exact"]["post_shift_acc"] >= 0.70,
        "r4_rtrl_solvable": summary["R4_memory_budget"]["RTRL_Exact"]["post_shift_acc"] >= 0.66,
    }
    f2 = bool(all(f2_checks.values()))

    n_beats_imm = sum(
        1
        for r in ("R1_fixed_lag2", "R2_variable_lag", "R3_distractor_latch")
        if _ci_neg(paired["diagjac_dfa_vs_imm"][r]["post_shift_regret"])
        and _ci_pos(paired["diagjac_dfa_vs_imm"][r]["post_shift_acc"])
    )
    audit_r3_pos = any(
        _ci_pos(audit[m]["contrasts"]["R3_distractor_latch"]["diagjac_dfa_minus_imm"]["post_shift_acc"])
        for m in ("fixed_eta_005", "fixed_eta_015", "norm_matched_008")
    )
    f3 = bool(n_beats_imm >= 2 and audit_r3_pos)

    def _any_sig(pair_key: str, regs: tuple[str, ...]) -> bool:
        return any(
            _ci_neg(paired[pair_key][r]["post_shift_regret"])
            or _ci_pos(paired[pair_key][r]["post_shift_regret"])
            or _ci_neg(paired[pair_key][r]["post_shift_acc"])
            or _ci_pos(paired[pair_key][r]["post_shift_acc"])
            for r in regs
        )

    f4 = bool(
        _any_sig("diagjac_sym_vs_rtrl_exact", ("R2_variable_lag", "R3_distractor_latch"))
        or _any_sig("diagjac_dfa_vs_diagjac_sym", ("R2_variable_lag", "R3_distractor_latch"))
        or _any_sig("diagjac_dfa_vs_imm", ("R2_variable_lag", "R3_distractor_latch"))
    )

    f5_a = (
        _ci_neg(paired["diagjac_dfa_vs_lag_k2"]["R2_variable_lag"]["post_shift_regret"])
        and _ci_pos(paired["diagjac_dfa_vs_lag_k2"]["R2_variable_lag"]["post_shift_acc"])
        and _ci_neg(paired["diagjac_dfa_vs_lag_k2"]["R3_distractor_latch"]["post_shift_regret"])
        and _ci_pos(paired["diagjac_dfa_vs_lag_k2"]["R3_distractor_latch"]["post_shift_acc"])
        and _ci_pos(paired["diagjac_dfa_vs_frozen_rec"]["R3_distractor_latch"]["post_shift_acc"])
    )
    r4_gap = summary["R4_memory_budget"]["DiagJac_DFA"]["post_shift_acc"] - summary["R4_memory_budget"]["B_lag_buffer_k2"]["post_shift_acc"]
    f5_b = (
        _ci_neg(paired["diagjac_dfa_vs_lag_k2"]["R4_memory_budget"]["post_shift_regret"])
        and _ci_pos(paired["diagjac_dfa_vs_lag_k2"]["R4_memory_budget"]["post_shift_acc"])
        and r4_gap >= 0.02
        and _ci_pos(paired["diagjac_dfa_vs_frozen_rec"]["R4_memory_budget"]["post_shift_acc"])
    )
    f5 = bool(f5_a or f5_b)

    disposition = "CONTINUE_ELIGIBILITY_BRANCH" if (f1 and f2 and f3 and f5) else "CLOSE_LOCAL_ELIGIBILITY_BRANCH"

    return {
        "f2_checks": f2_checks,
        "criteria": {
            "F1_gradient_verification": f1,
            "F2_assay_and_nulls": f2,
            "F3_diagjac_improves_over_imm": f3,
            "F4_spatial_and_diagonal_decomposition": f4,
            "F5_distinctive_advantage_over_buffers": f5,
        },
        "F6_branch_disposition": disposition,
        "f3_n_regimes_beat_imm": int(n_beats_imm),
        "f3_audit_r3_pos": bool(audit_r3_pos),
        "f5_a_beats_k2_r2_and_r3_and_frozen": bool(f5_a),
        "f5_b_beats_k2_r4_budget_and_frozen": bool(f5_b),
        "r4_diagjac_dfa_minus_k2_acc": float(r4_gap),
        "r3_gap_rtrl_minus_diagjac_dfa_acc": float(
            summary["R3_distractor_latch"]["RTRL_Exact"]["post_shift_acc"]
            - summary["R3_distractor_latch"]["DiagJac_DFA"]["post_shift_acc"]
        ),
        "r2_gap_rtrl_minus_diagjac_dfa_acc": float(
            summary["R2_variable_lag"]["RTRL_Exact"]["post_shift_acc"]
            - summary["R2_variable_lag"]["DiagJac_DFA"]["post_shift_acc"]
        ),
    }


def run_stage6e(
    seeds: tuple[int, ...] = tuple(DEV_SEEDS_8),
    cfg: Stage6EConfig = Stage6EConfig(),
) -> dict[str, Any]:
    assert not (set(CAL_SEEDS_4) & set(seeds)), "CAL_SEEDS_4 must be disjoint from eval seeds"
    grad_check = verify_stage6e_gradients(seed=DEV_SEEDS_4[0], seq_len=12, eps=1e-6, cfg=cfg)
    if not grad_check["all_passed"]:
        raise RuntimeError(f"Stage 6E F1 numerical gradient verification failed: {grad_check['checks']}")

    ceilings = analytical_stage6e_ceilings(cfg)
    cal_r12 = calibrate_6e_symmetric(CAL_SEEDS_4, ETA_GRID, cfg, hidden_dim=cfg.hidden_dim, arms=ALL_ADAPTIVE_6E)
    cal_r4 = calibrate_6e_symmetric(
        CAL_SEEDS_4, ETA_GRID, cfg, hidden_dim=cfg.hidden_dim_budget,
        arms=(*RECURRENT_RULES_6E, "JDNA_frozen_rec"),
    )
    chosen_r12 = cal_r12["chosen_eta"]
    chosen_r4 = dict(chosen_r12)
    chosen_r4.update(cal_r4["chosen_eta"])

    # Pre-build evaluation packs once so primary and rule-vs-stepsize share identical streams
    packs: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for reg in REGIMES_6E:
        rh = cfg.hidden_dim_budget if reg == "R4_memory_budget" else cfg.hidden_dim
        packs[reg] = [(s, _prep_6e(s, reg, cfg, hidden_dim=rh)) for s in seeds]

    per_seed: dict[str, dict[str, list[dict[str, float]]]] = {r: {a: [] for a in ALL_ARMS_6E} for r in REGIMES_6E}
    for reg in REGIMES_6E:
        chosen = chosen_r4 if reg == "R4_memory_budget" else chosen_r12
        for sd, pk in packs[reg]:
            rd = _roll_6e("DiagJac_DFA", pk, sd, cfg, eta=chosen["DiagJac_DFA"])
            per_seed[reg]["DiagJac_DFA"].append(_sum_6e(rd, cfg.shift_step))
            for arm in ALL_ARMS_6E:
                if arm == "DiagJac_DFA":
                    continue
                rr = _roll_6e(
                    arm, pk, sd, cfg,
                    eta=chosen.get(arm, 0.0),
                    jdna_delta_norms=rd["delta_norms"] if arm == "N_rand_norm_matched" else None,
                )
                per_seed[reg][arm].append(_sum_6e(rr, cfg.shift_step))

    mkeys = (
        "post_shift_acc", "post_shift_nll", "post_shift_regret", "tail_acc_200", "conv_step_60",
        "mean_delta_z_norm", "max_delta_norm", "mean_delta_w_norm", "mean_delta_hid_norm",
        "max_abs_vs_host", "rand_norm_err", "has_nan_inf",
    )
    summary = {
        r: {a: {m: float(np.mean([row[m] for row in per_seed[r][a]])) for m in mkeys} for a in ALL_ARMS_6E}
        for r in REGIMES_6E
    }

    def _pair(a: str, b: str) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            r: {
                m: _paired_bootstrap_ci(np.asarray([x[m] - y[m] for x, y in zip(per_seed[r][a], per_seed[r][b])]))
                for m in ("post_shift_regret", "post_shift_acc", "tail_acc_200")
            }
            for r in REGIMES_6E
        }

    paired = {
        "diagjac_dfa_vs_imm": _pair("DiagJac_DFA", "CA_DFA_Imm"),
        "diagjac_sym_vs_rtrl_exact": _pair("DiagJac_Sym", "RTRL_Exact"),
        "rtrl_dfa_vs_rtrl_exact": _pair("RTRL_DFA", "RTRL_Exact"),
        "diagjac_dfa_vs_diagjac_sym": _pair("DiagJac_DFA", "DiagJac_Sym"),
        "diagjac_dfa_vs_rtrl_exact": _pair("DiagJac_DFA", "RTRL_Exact"),
        "diagjac_dfa_vs_bptt1": _pair("DiagJac_DFA", "B_online_rnn_bptt1"),
        "diagjac_dfa_vs_lag_k2": _pair("DiagJac_DFA", "B_lag_buffer_k2"),
        "diagjac_dfa_vs_lag_k6": _pair("DiagJac_DFA", "B_lag_buffer_k6"),
        "diagjac_dfa_vs_frozen_rec": _pair("DiagJac_DFA", "JDNA_frozen_rec"),
    }

    audit = _run_rule_vs_stepsize_audit(packs, cfg)
    crit = evaluate_stage6e_criteria(grad_check, summary, paired, audit)

    return {
        "schema": "jomission.jdna_learn.stage6e_jacobian_eligibility.v1",
        "cal_seeds": list(CAL_SEEDS_4),
        "eval_seeds": list(seeds),
        "config": cfg.__dict__,
        "gradient_verification": grad_check,
        "analytical_ceilings": ceilings,
        "calibration_r12": cal_r12,
        "calibration_r4": cal_r4,
        "budget_r12": budget_6e(cfg.hidden_dim, cfg),
        "budget_r4": budget_6e(cfg.hidden_dim_budget, cfg),
        "summary": summary,
        "paired": paired,
        "rule_vs_stepsize_audit": audit,
        "criteria": crit,
    }
