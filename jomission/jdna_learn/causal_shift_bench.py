"""Stage 6A: Minimal shared causal JDNA nonstationary-shift benchmark.

Pure-NumPy (float64) analytical + synthetic falsification substrate shared with
downstream causal-intervention evaluations. Strictly causal predict-then-observe:
no regime IDs, boundary cues, or future tokens are ever visible to any arm.

Zero backpropagation through the frozen host model. All confirmation seeds and
empirical omission data remain completely untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .codec import canonical_genome, decompress_scaffold
from .rung1_benchmark import DEV_SEEDS_8

VOCAB_SIZE = 8
D_MODEL = 32
JDNA_HIDDEN = 16
LORA_RANK = 8
STREAM_LEN = 640
CAL_LEN = 640
P_DOM = 0.85
ROLLING_WIN = 16
EPS_Z_MAX = 8.0
W_NORM_MAX = 6.0

SIX_ARMS: tuple[str, ...] = (
    "JDNA_online_plasticity_fb",
    "B_online_lora",
    "B_static_lora",
    "B_hidden_probe",
    "N_rand_norm_matched",
    "N_alpha0_null",
)

REGIMES: tuple[str, ...] = (
    "S0_stationary",
    "S1_transition_shift",
    "S2_rule_switch",
    "S3_domain_recurrence",
)


@dataclass(frozen=True)
class BenchConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = D_MODEL
    jdna_hidden: int = JDNA_HIDDEN
    lora_rank: int = LORA_RANK
    stream_len: int = STREAM_LEN
    cal_len: int = CAL_LEN
    p_dom: float = P_DOM
    rolling_win: int = ROLLING_WIN
    eps_z_max: float = EPS_Z_MAX
    w_norm_max: float = W_NORM_MAX
    # JDNA 3-factor HDP parameters (matched non-oscillatory step size with B_online_lora)
    jdna_eta_f: float = 0.60
    jdna_lambda_f: float = 0.04
    jdna_eta_s: float = 0.015
    jdna_gamma_m: float = 0.65
    jdna_beta_fb: float = 0.30
    jdna_eta_fb: float = 0.08
    # Matched online LoRA parameters (identical step size & decay order)
    lora_eta: float = 0.60
    lora_wd: float = 0.005


def _softmax(z: np.ndarray) -> np.ndarray:
    zs = z - float(np.max(z))
    e = np.exp(zs)
    return e / float(np.sum(e))


def _clip_vec_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > max_norm and n > 0.0:
        return v * (max_norm / n)
    return v


def _clip_mat_norm(m: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(m))
    if n > max_norm and n > 0.0:
        return m * (max_norm / n)
    return m


def _encode_features(x_prev: int, x_curr: int, vocab_size: int, q_rot: np.ndarray) -> np.ndarray:
    """Normalized 4-block 2-token feature vector rotated by orthogonal Q in O(32)."""
    phi = np.zeros((4 * vocab_size,), dtype=np.float64)
    phi[x_curr] = 0.5
    phi[vocab_size + x_prev] = 0.5
    phi[2 * vocab_size + ((x_curr + x_prev) % vocab_size)] = 0.5
    phi[3 * vocab_size + ((2 * x_curr + x_prev) % vocab_size)] = 0.5
    return q_rot @ phi


def _transition_prob_vector(target: int, vocab_size: int, p_dom: float) -> np.ndarray:
    p = np.full((vocab_size,), (1.0 - p_dom) / float(vocab_size - 1), dtype=np.float64)
    p[target] = p_dom
    return p


def _regime_target(regime: str, t: int, x_prev: int, x_curr: int, vocab_size: int) -> tuple[int, str]:
    """Return (dominant_next_token, phase_label) for step t."""
    if regime == "S0_stationary":
        return (x_curr + 1) % vocab_size, "A"
    if regime == "S1_transition_shift":
        if t < 160:
            return (x_curr + 1) % vocab_size, "A"
        return (x_curr + 4) % vocab_size, "B"
    if regime == "S2_rule_switch":
        if t < 160:
            return (x_curr + 1) % vocab_size, "R1"
        if t < 400:
            return (x_curr + x_prev) % vocab_size, "R2"
        return (2 * x_curr + x_prev + 3) % vocab_size, "R3"
    if regime == "S3_domain_recurrence":
        if t < 160:
            return (x_curr + 1) % vocab_size, "A1"
        if t < 400:
            return (x_curr + 4) % vocab_size, "B"
        return (x_curr + 1) % vocab_size, "A2"
    raise ValueError(f"Unknown regime: {regime}")


def analytical_bayes_bounds(vocab_size: int = VOCAB_SIZE, p_dom: float = P_DOM) -> dict[str, float]:
    """Closed-form Bayes-optimal and disjoint-shift static bounds."""
    p_slip = (1.0 - p_dom) / float(vocab_size - 1)
    nll_bayes = -p_dom * math.log(p_dom) - (1.0 - p_dom) * math.log(p_slip)
    acc_static_disjoint = p_slip
    nll_static_disjoint = -math.log(p_slip)
    return {
        "vocab_size": float(vocab_size),
        "p_dom": float(p_dom),
        "p_slip": float(p_slip),
        "acc_bayes": float(p_dom),
        "nll_bayes": float(nll_bayes),
        "acc_static_disjoint": float(acc_static_disjoint),
        "nll_static_disjoint": float(nll_static_disjoint),
        "acc_headroom": float(p_dom - acc_static_disjoint),
        "nll_headroom": float(nll_static_disjoint - nll_bayes),
    }


def analytical_plasticity_stability_tradeoff(
    eta_f: float,
    lambda_f: float,
    eta_s: float,
    l_b: int,
) -> dict[str, float]:
    """Closed-form single-timescale vs two-timescale (fast + slow anchor) dynamics.

    Tracks the fraction of an old memory w_A remaining during exposure to a new
    orthogonal target w_B for ``l_b`` steps (initial state [w_f, w_s] = [1, 1]):

        [w_f(t+1), w_s(t+1)]^T = A @ [w_f(t), w_s(t)]^T
        A = [[1 - eta_f - lambda_f, lambda_f], [eta_s, 1 - eta_s]]
    """
    a_mat = np.asarray(
        [[1.0 - eta_f - lambda_f, lambda_f], [eta_s, 1.0 - eta_s]],
        dtype=np.float64,
    )
    eigs = np.linalg.eigvals(a_mat)
    rho = float(np.max(np.abs(eigs)))
    vec = np.linalg.matrix_power(a_mat, int(l_b)) @ np.asarray([1.0, 1.0], dtype=np.float64)
    single_rem = float((1.0 - eta_f) ** int(l_b))
    anchor_drag = float(lambda_f / (eta_f + lambda_f)) if (eta_f + lambda_f) > 0.0 else 0.0

    # Stationary noise variance under unit-variance target noise xi_t (via exact Lyapunov)
    # x_{t+1} = A x_t + b xi_t, b = [eta_f, 0]^T
    b_vec = np.asarray([eta_f, 0.0], dtype=np.float64)
    q_noise = np.outer(b_vec, b_vec)
    var_single = float((eta_f ** 2) / max(1e-12, 1.0 - (1.0 - eta_f) ** 2))
    # Solve (I - A kron A) vec(Sigma) = vec(Q)
    eye4 = np.eye(4, dtype=np.float64)
    k_mat = eye4 - np.kron(a_mat, a_mat)
    if rho < 1.0 - 1e-12:
        sigma_vec = np.linalg.solve(k_mat, q_noise.reshape(4))
        var_two_fast = float(sigma_vec[0])
    else:
        var_two_fast = float("inf")

    return {
        "spectral_radius": rho,
        "non_returning_anchor_drag": anchor_drag,
        "two_timescale_wf_remaining": float(vec[0]),
        "two_timescale_ws_remaining": float(vec[1]),
        "single_timescale_remaining": single_rem,
        "retention_advantage_ws_minus_single": float(vec[1] - single_rem),
        "var_noise_single": var_single,
        "var_noise_two_fast": var_two_fast,
        "noise_variance_ratio_two_over_single": (
            float(var_two_fast / var_single) if math.isfinite(var_two_fast) and var_single > 0.0 else float("inf")
        ),
    }


def _fit_multinomial_l2(
    x: np.ndarray,
    y: np.ndarray,
    vocab_size: int,
    *,
    l2: float = 0.5,
    n_steps: int = 80,
    lr: float = 1.5,
) -> np.ndarray:
    """Deterministic L2-regularized multinomial logistic regression (W in R^{V x d})."""
    n, d = x.shape
    w = np.zeros((vocab_size, d), dtype=np.float64)
    y_oh = np.eye(vocab_size, dtype=np.float64)[y]
    for _ in range(n_steps):
        logits = x @ w.T
        logits -= np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        probs = e / np.sum(e, axis=1, keepdims=True)
        grad = ((probs - y_oh).T @ x) / float(n) + (l2 / float(n)) * w
        w -= lr * grad
    return w


def generate_stream(
    seed: int,
    regime: str,
    cfg: BenchConfig = BenchConfig(),
) -> dict[str, Any]:
    """Generate calibration split D0 (always regime A) and evaluation stream for ``regime``."""
    rng = np.random.default_rng(int(seed))
    g_raw = rng.normal(0.0, 1.0, size=(cfg.d_model, cfg.d_model))
    q_rot, _ = np.linalg.qr(g_raw)

    def _sample_seq(n_steps: int, reg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        h = np.zeros((n_steps, cfg.d_model), dtype=np.float64)
        y = np.zeros((n_steps,), dtype=np.int64)
        oracle_probs = np.zeros((n_steps, cfg.vocab_size), dtype=np.float64)
        phases: list[str] = []
        x_prev = int(rng.integers(0, cfg.vocab_size))
        x_curr = int(rng.integers(0, cfg.vocab_size))
        for t in range(n_steps):
            h[t] = _encode_features(x_prev, x_curr, cfg.vocab_size, q_rot)
            target, ph = _regime_target(reg, t, x_prev, x_curr, cfg.vocab_size)
            probs = _transition_prob_vector(target, cfg.vocab_size, cfg.p_dom)
            nxt = int(rng.choice(cfg.vocab_size, p=probs))
            y[t] = nxt
            oracle_probs[t] = probs
            phases.append(ph)
            x_prev, x_curr = x_curr, nxt
        return h, y, oracle_probs, phases

    h_cal, y_cal, _, _ = _sample_seq(cfg.cal_len, "S0_stationary")
    h_ev, y_ev, p_oracle, phases = _sample_seq(cfg.stream_len, regime)
    return {
        "q_rot": q_rot,
        "h_cal": h_cal,
        "y_cal": y_cal,
        "h_ev": h_ev,
        "y_ev": y_ev,
        "p_oracle": p_oracle,
        "phases": phases,
    }


def _build_jdna_projection(seed: int, cfg: BenchConfig) -> np.ndarray:
    """Decompress fixed Dale-law JDNA genome projection P_in in R^{jdna_hidden x d_model}."""
    genome = canonical_genome(n_areas=1, n_layers=6, n_neurons=cfg.d_model, seed=seed)
    scaff = decompress_scaffold(genome, materialize_dense=True)
    assert scaff.w_dense is not None
    p_in = np.asarray(scaff.w_dense[: cfg.jdna_hidden, : cfg.d_model], dtype=np.float64).copy()
    row_norms = np.linalg.norm(p_in, axis=1, keepdims=True)
    row_norms = np.where(row_norms < 1e-8, 1.0, row_norms)
    return p_in / row_norms


def parameter_and_compute_budget(cfg: BenchConfig = BenchConfig()) -> dict[str, dict[str, int]]:
    """Exact active plastic parameter counts, total state floats, and approx FLOPs/token."""
    v, d, r_h, r_l = cfg.vocab_size, cfg.d_model, cfg.jdna_hidden, cfg.lora_rank
    return {
        "JDNA_online_plasticity_fb": {
            "active_plastic_params": v * r_h + r_h * v,  # W_fast + W_fb = 256
            "consolidation_state_floats": v * r_h,       # W_slow = 128 (disclosed explicitly)
            "total_state_floats": 2 * v * r_h + r_h * v, # 384
            "frozen_proj_params": r_h * d,               # decompressed from <2KB genome
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (r_h * d + 2 * v * r_h + 2 * r_h * v),
        },
        "B_online_lora": {
            "active_plastic_params": r_l * d + v * r_l,  # A + B = 320
            "consolidation_state_floats": 0,
            "total_state_floats": r_l * d + v * r_l,     # 320
            "frozen_proj_params": 0,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * r_l * d + 2 * v * r_l),
        },
        "B_static_lora": {
            "active_plastic_params": 0,
            "consolidation_state_floats": r_l * d + v * r_l,
            "total_state_floats": r_l * d + v * r_l,
            "frozen_proj_params": 0,
            "update_steps_per_token": 0,
            "approx_flops_per_token": 2 * (r_l * d + v * r_l),
        },
        "B_hidden_probe": {
            "active_plastic_params": 0,
            "consolidation_state_floats": v * d,         # 256
            "total_state_floats": v * d,
            "frozen_proj_params": 0,
            "update_steps_per_token": 0,
            "approx_flops_per_token": 2 * (v * d),
        },
        "N_rand_norm_matched": {
            "active_plastic_params": 0,
            "consolidation_state_floats": v * d,
            "total_state_floats": v * d,
            "frozen_proj_params": 0,
            "update_steps_per_token": 0,
            "approx_flops_per_token": 2 * (v * d),
        },
        "N_alpha0_null": {
            "active_plastic_params": 0,
            "consolidation_state_floats": 0,
            "total_state_floats": 0,
            "frozen_proj_params": 0,
            "update_steps_per_token": 0,
            "approx_flops_per_token": 0,
        },
    }


def _roll_arm(
    arm: str,
    stream: dict[str, Any],
    w0: np.ndarray,
    w_static_lora: np.ndarray,
    w_probe: np.ndarray,
    p_in: np.ndarray,
    r_rand: np.ndarray,
    cfg: BenchConfig,
    *,
    jdna_delta_norms: np.ndarray | None = None,
    lambda_f_override: float | None = None,
    beta_fb_override: float | None = None,
) -> dict[str, Any]:
    h_ev = stream["h_ev"]
    y_ev = stream["y_ev"]
    p_oracle = stream["p_oracle"]
    t_len = h_ev.shape[0]
    v, d = cfg.vocab_size, cfg.d_model

    nll = np.zeros((t_len,), dtype=np.float64)
    correct = np.zeros((t_len,), dtype=np.float64)
    regret = np.zeros((t_len,), dtype=np.float64)
    delta_norms = np.zeros((t_len,), dtype=np.float64)
    max_w_norm = 0.0
    max_abs_vs_host = 0.0
    has_nan_inf = False

    # Arm-specific plastic states
    rng_a = np.random.default_rng(77001)
    w_fast = np.zeros((v, cfg.jdna_hidden), dtype=np.float64)
    w_slow = np.zeros((v, cfg.jdna_hidden), dtype=np.float64)
    w_fb = np.zeros((cfg.jdna_hidden, v), dtype=np.float64)
    p_prev = np.zeros((v,), dtype=np.float64)

    a_lora = rng_a.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.lora_rank, d))
    b_lora = np.zeros((v, cfg.lora_rank), dtype=np.float64)

    lambda_f = cfg.jdna_lambda_f if lambda_f_override is None else float(lambda_f_override)
    beta_fb = cfg.jdna_beta_fb if beta_fb_override is None else float(beta_fb_override)

    rand_norm_err = 0.0

    for t in range(t_len):
        ht = h_ev[t]
        yt = int(y_ev[t])
        z0 = w0 @ ht

        if arm == "N_alpha0_null":
            dz = np.zeros((v,), dtype=np.float64)
        elif arm == "B_hidden_probe":
            dz = _clip_vec_norm(w_probe @ ht, cfg.eps_z_max)
        elif arm == "B_static_lora":
            dz = _clip_vec_norm(w_static_lora @ ht, cfg.eps_z_max)
        elif arm == "N_rand_norm_matched":
            raw_r = r_rand @ ht
            rn = float(np.linalg.norm(raw_r))
            target_n = 0.0 if jdna_delta_norms is None else float(jdna_delta_norms[t])
            dz = (raw_r * (target_n / rn)) if rn > 1e-12 else np.zeros((v,), dtype=np.float64)
            rand_norm_err = max(rand_norm_err, abs(float(np.linalg.norm(dz)) - target_n))
        elif arm == "JDNA_online_plasticity_fb":
            s_t = np.tanh(p_in @ ht + beta_fb * (w_fb @ p_prev))
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
        elif arm == "B_online_lora":
            u_t = a_lora @ ht
            dz = _clip_vec_norm(b_lora @ u_t, cfg.eps_z_max)
        else:
            raise ValueError(f"Unknown arm: {arm}")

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

        # Strictly post-score causal update (only sees yt AFTER prediction)
        y_oh = np.zeros((v,), dtype=np.float64)
        y_oh[yt] = 1.0
        err = y_oh - probs
        if arm == "JDNA_online_plasticity_fb":
            m_t = min(1.0, 0.5 * float(np.linalg.norm(err)))
            lr_eff = cfg.jdna_eta_f * (1.0 + 0.5 * m_t)
            pull = lambda_f * (1.0 - cfg.jdna_gamma_m * m_t)
            w_fast = w_fast + lr_eff * np.outer(err, s_t) - pull * (w_fast - w_slow)
            w_fast = _clip_mat_norm(w_fast, cfg.w_norm_max)
            w_slow = w_slow + cfg.jdna_eta_s * (w_fast - w_slow)
            w_slow = _clip_mat_norm(w_slow, cfg.w_norm_max)
            if t > 0 and beta_fb != 0.0:
                pred_s = w_fb @ p_prev
                w_fb = w_fb + cfg.jdna_eta_fb * np.outer(s_t - pred_s, p_prev)
                w_fb = _clip_mat_norm(w_fb, cfg.w_norm_max)
            p_prev = y_oh
            max_w_norm = max(
                max_w_norm,
                float(np.linalg.norm(w_fast)),
                float(np.linalg.norm(w_slow)),
                float(np.linalg.norm(w_fb)),
            )
        elif arm == "B_online_lora":
            g_b = np.outer(err, u_t)
            g_a = np.outer(b_lora.T @ err, ht)
            b_lora = b_lora + cfg.lora_eta * g_b - cfg.lora_wd * b_lora
            a_lora = a_lora + cfg.lora_eta * g_a - cfg.lora_wd * a_lora
            b_lora = _clip_mat_norm(b_lora, cfg.w_norm_max)
            a_lora = _clip_mat_norm(a_lora, cfg.w_norm_max)
            max_w_norm = max(max_w_norm, float(np.linalg.norm(b_lora)), float(np.linalg.norm(a_lora)))

    return {
        "nll": nll,
        "correct": correct,
        "regret": regret,
        "delta_norms": delta_norms,
        "max_delta_norm": float(np.max(delta_norms)),
        "max_weight_norm": max_w_norm,
        "max_abs_vs_host": max_abs_vs_host,
        "rand_norm_err": rand_norm_err,
        "has_nan_inf": has_nan_inf,
    }


def _recovery_steps(correct: np.ndarray, start: int, end: int, target_acc: float, win: int) -> int:
    """First step offset after ``start`` whose trailing rolling window meets ``target_acc``."""
    seg = correct[start:end]
    for offset in range(win, len(seg) + 1):
        if float(np.mean(seg[offset - win : offset])) >= target_acc:
            return offset
    return len(seg) + 1  # did not recover within window


def _summarize_seed_regime(regime: str, res: dict[str, Any], cfg: BenchConfig) -> dict[str, float]:
    nll = res["nll"]
    correct = res["correct"]
    regret = res["regret"]
    bounds = analytical_bayes_bounds(cfg.vocab_size, cfg.p_dom)
    target_80 = bounds["acc_static_disjoint"] + 0.80 * (bounds["acc_bayes"] - bounds["acc_static_disjoint"])

    out = {
        "mean_nll": float(np.mean(nll)),
        "mean_acc": float(np.mean(correct)),
        "total_regret": float(np.sum(regret)),
        "max_delta_norm": float(res["max_delta_norm"]),
        "max_weight_norm": float(res["max_weight_norm"]),
        "max_abs_vs_host": float(res["max_abs_vs_host"]),
        "rand_norm_err": float(res["rand_norm_err"]),
        "has_nan_inf": 1.0 if res["has_nan_inf"] else 0.0,
    }
    if regime == "S0_stationary":
        out["post_shift_regret"] = float(np.sum(regret[160:]))
        out["post_shift_acc"] = float(np.mean(correct[160:]))
        out["post_shift_nll"] = float(np.mean(nll[160:]))
        out["recovery_steps_80"] = 0.0
        out["return_acc_16"] = float(np.mean(correct[:16]))
        out["return_regret"] = 0.0
    elif regime == "S1_transition_shift":
        out["post_shift_regret"] = float(np.sum(regret[160:]))
        out["post_shift_acc"] = float(np.mean(correct[160:]))
        out["post_shift_nll"] = float(np.mean(nll[160:]))
        out["recovery_steps_80"] = float(_recovery_steps(correct, 160, len(correct), target_80, cfg.rolling_win))
        out["return_acc_16"] = 0.0
        out["return_regret"] = 0.0
    elif regime == "S2_rule_switch":
        out["post_shift_regret"] = float(np.sum(regret[160:]))
        out["post_shift_acc"] = float(np.mean(correct[160:]))
        out["post_shift_nll"] = float(np.mean(nll[160:]))
        r1 = _recovery_steps(correct, 160, 400, target_80, cfg.rolling_win)
        r2 = _recovery_steps(correct, 400, len(correct), target_80, cfg.rolling_win)
        out["recovery_steps_80"] = 0.5 * float(r1 + r2)
        out["return_acc_16"] = 0.0
        out["return_regret"] = 0.0
    elif regime == "S3_domain_recurrence":
        out["post_shift_regret"] = float(np.sum(regret[160:]))
        out["post_shift_acc"] = float(np.mean(correct[160:]))
        out["post_shift_nll"] = float(np.mean(nll[160:]))
        out["recovery_steps_80"] = float(_recovery_steps(correct, 160, 400, target_80, cfg.rolling_win))
        out["return_acc_16"] = float(np.mean(correct[400:416]))
        out["return_regret"] = float(np.sum(regret[400:]))
    return out


def _paired_bootstrap_ci(diff: np.ndarray, *, n_boot: int = 2000, seed: int = 60100) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty((n_boot,), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(diff[idx]))
    return {
        "mean": float(np.mean(diff)),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def evaluate_assay_sensitivity(summary: dict[str, Any], bounds: dict[str, float]) -> dict[str, Any]:
    """Automated 7-point assay-sensitivity gate prior to any downstream LLM run."""
    s0 = summary["S0_stationary"]
    s1 = summary["S1_transition_shift"]
    s2 = summary["S2_rule_switch"]
    s3 = summary["S3_domain_recurrence"]

    a1 = s0["N_alpha0_null"]["post_shift_acc"] >= 0.78
    a2 = bounds["nll_headroom"] >= 1.5
    a3 = (
        s1["N_alpha0_null"]["post_shift_acc"] <= 0.10
        and s1["B_static_lora"]["post_shift_acc"] <= 0.10
        and s1["B_hidden_probe"]["post_shift_acc"] <= 0.10
    )
    a4 = (
        s1["B_online_lora"]["post_shift_acc"] >= 0.50
        and s1["B_online_lora"]["recovery_steps_80"] <= 120.0
        and s2["B_online_lora"]["post_shift_acc"] >= 0.50
        and s2["B_online_lora"]["recovery_steps_80"] <= 120.0
        and s3["B_online_lora"]["post_shift_acc"] >= 0.50
        and s3["B_online_lora"]["recovery_steps_80"] <= 120.0
    )
    a5 = (
        s1["N_rand_norm_matched"]["post_shift_regret"] >= s1["N_alpha0_null"]["post_shift_regret"] - 5.0
        and s1["N_rand_norm_matched"]["post_shift_acc"] <= 0.15
    )
    a6 = max(summary[r]["N_alpha0_null"]["max_abs_vs_host"] for r in REGIMES) == 0.0
    a7 = (
        max(summary[r][a]["has_nan_inf"] for r in REGIMES for a in SIX_ARMS) == 0.0
        and max(summary[r]["N_rand_norm_matched"]["rand_norm_err"] for r in REGIMES) < 1e-12
    )
    checks = {
        "A1_stationary_ceiling": bool(a1),
        "A2_shift_headroom": bool(a2),
        "A3_static_fails_shift": bool(a3),
        "A4_online_solvable": bool(a4),
        "A5_rand_null_nonbeneficial": bool(a5),
        "A6_exact_alpha0_identity": bool(a6),
        "A7_stability_no_nan": bool(a7),
    }
    return {"all_passed": all(checks.values()), "checks": checks}


def run_benchmark(seeds: tuple[int, ...] = tuple(DEV_SEEDS_8), cfg: BenchConfig = BenchConfig()) -> dict[str, Any]:
    """Run all 6 arms + 2 mechanistic ablations across 4 regimes and ``seeds``."""
    bounds = analytical_bayes_bounds(cfg.vocab_size, cfg.p_dom)
    tradeoff = analytical_plasticity_stability_tradeoff(
        cfg.jdna_eta_f, cfg.jdna_lambda_f, cfg.jdna_eta_s, 240
    )
    budgets = parameter_and_compute_budget(cfg)

    per_seed: dict[str, dict[str, list[dict[str, float]]]] = {
        r: {a: [] for a in (*SIX_ARMS, "JDNA_no_slow_anchor", "JDNA_no_fb")} for r in REGIMES
    }

    for seed in seeds:
        p_in = _build_jdna_projection(seed, cfg)
        rng_r = np.random.default_rng(int(seed) + 991)
        r_rand = rng_r.normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))

        for reg in REGIMES:
            stream = generate_stream(seed, reg, cfg)
            # Modestly regularized frozen host W0 (l2=8.0) so static probe & static LoRA
            # produce genuinely nonzero pre-shift residual corrections on D0 while still failing shift.
            w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=8.0)
            w_probe = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=0.5) - w0
            # Rank-8 SVD approximation of residual+head delta fit on D0
            u_s, s_v, vt_s = np.linalg.svd(w_probe, full_matrices=False)
            r_k = min(cfg.lora_rank, len(s_v))
            w_static_lora = (u_s[:, :r_k] * s_v[:r_k]) @ vt_s[:r_k, :]

            # Run JDNA first so N_rand_norm_matched mirrors its exact step-by-step ||delta_z||_2
            r_jdna = _roll_arm("JDNA_online_plasticity_fb", stream, w0, w_static_lora, w_probe, p_in, r_rand, cfg)
            per_seed[reg]["JDNA_online_plasticity_fb"].append(_summarize_seed_regime(reg, r_jdna, cfg))

            for arm in SIX_ARMS:
                if arm == "JDNA_online_plasticity_fb":
                    continue
                res = _roll_arm(
                    arm, stream, w0, w_static_lora, w_probe, p_in, r_rand, cfg,
                    jdna_delta_norms=r_jdna["delta_norms"] if arm == "N_rand_norm_matched" else None,
                )
                per_seed[reg][arm].append(_summarize_seed_regime(reg, res, cfg))

            # Mechanistic ablations (separate diagnostics, NOT extra main arms)
            r_no_anch = _roll_arm(
                "JDNA_online_plasticity_fb", stream, w0, w_static_lora, w_probe, p_in, r_rand, cfg,
                lambda_f_override=0.0,
            )
            r_no_fb = _roll_arm(
                "JDNA_online_plasticity_fb", stream, w0, w_static_lora, w_probe, p_in, r_rand, cfg,
                beta_fb_override=0.0,
            )
            per_seed[reg]["JDNA_no_slow_anchor"].append(_summarize_seed_regime(reg, r_no_anch, cfg))
            per_seed[reg]["JDNA_no_fb"].append(_summarize_seed_regime(reg, r_no_fb, cfg))

    summary: dict[str, dict[str, dict[str, float]]] = {r: {} for r in REGIMES}
    diagnostics: dict[str, dict[str, dict[str, float]]] = {r: {} for r in REGIMES}
    paired_contrasts: dict[str, dict[str, Any]] = {r: {} for r in REGIMES}

    metrics = (
        "mean_nll", "mean_acc", "total_regret",
        "post_shift_regret", "post_shift_acc", "post_shift_nll",
        "recovery_steps_80", "return_acc_16", "return_regret",
        "max_delta_norm", "max_weight_norm", "max_abs_vs_host",
        "rand_norm_err", "has_nan_inf",
    )
    for r in REGIMES:
        for a in SIX_ARMS:
            rows = per_seed[r][a]
            summary[r][a] = {m: float(np.mean([row[m] for row in rows])) for m in metrics}
        for da in ("JDNA_no_slow_anchor", "JDNA_no_fb"):
            rows = per_seed[r][da]
            diagnostics[r][da] = {m: float(np.mean([row[m] for row in rows])) for m in metrics}

        j_rows = per_seed[r]["JDNA_online_plasticity_fb"]
        l_rows = per_seed[r]["B_online_lora"]
        n_rows = per_seed[r]["N_rand_norm_matched"]
        paired_contrasts[r] = {
            "jdna_minus_online_lora_post_regret": _paired_bootstrap_ci(
                np.asarray([a["post_shift_regret"] - b["post_shift_regret"] for a, b in zip(j_rows, l_rows)])
            ),
            "jdna_minus_online_lora_post_acc": _paired_bootstrap_ci(
                np.asarray([a["post_shift_acc"] - b["post_shift_acc"] for a, b in zip(j_rows, l_rows)])
            ),
            "jdna_minus_online_lora_recovery_80": _paired_bootstrap_ci(
                np.asarray([a["recovery_steps_80"] - b["recovery_steps_80"] for a, b in zip(j_rows, l_rows)])
            ),
            "jdna_minus_rand_post_regret": _paired_bootstrap_ci(
                np.asarray([a["post_shift_regret"] - b["post_shift_regret"] for a, b in zip(j_rows, n_rows)])
            ),
            "jdna_minus_online_lora_return_acc_16": _paired_bootstrap_ci(
                np.asarray([a["return_acc_16"] - b["return_acc_16"] for a, b in zip(j_rows, l_rows)])
            ),
        }

    assay_gate = evaluate_assay_sensitivity(summary, bounds)
    return {
        "schema": "jomission.jdna_learn.stage6a_causal_shift_assay.v1",
        "seeds": list(seeds),
        "config": cfg.__dict__,
        "analytical_bayes_bounds": bounds,
        "analytical_plasticity_stability_tradeoff": tradeoff,
        "parameter_and_compute_budget": budgets,
        "assay_sensitivity": assay_gate,
        "summary": summary,
        "diagnostics": diagnostics,
        "paired_contrasts": paired_contrasts,
    }
