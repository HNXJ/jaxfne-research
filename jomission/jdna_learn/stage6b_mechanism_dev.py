"""Stage 6B: Fair-comparator synthetic causal mechanism development.

Preserves Stage 6A untouched as the negative/partial baseline and repairs every
comparator-fairness gap before any downstream small-model integration:
1. Information matching: NO arm ever receives raw unrotated token one-hot
   ``y_oh[t-1]``. Predictive feedback ``W_fb`` in ``F1`` cells consumes ONLY
   the model's own previous predicted probability vector ``p_hat_{t-1} =
   softmax(z_{t-1})``.
2. Strong simple comparator: adds ``B_online_linear_256`` (convex 1-step online
   SGD residual learner, exact 256 adaptive params, 1024 FLOPs/tok).
3. Symmetric independent calibration: every adaptive arm selects its fixed base
   step size ``eta*`` on disjoint ``CAL_SEEDS_4 = (12010..12013)`` over
   ``S0_stationary + S1_transition_shift`` ONLY (zero peeking at ``DEV_SEEDS_8``
   or ``S2/S3``). Uncalibrated surprise LR multiplier is removed.
4. Randomized ``a_lora`` init per outer seed and ``B_static_lora`` rank = 4
   (strictly < ``V = 8`` and distinct from full-rank ``B_hidden_probe``).
5. Minimal 2x2 factorial isolating frozen vs locally plastic DFA ``P_in``
   (``P0`` vs ``P1``) and internal predictive feedback ``W_fb`` (``F0`` vs
   ``F1``), plus a separate Pareto test for ``W_slow`` (Criterion ``C4``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .causal_shift_bench import (
    D_MODEL,
    P_DOM,
    REGIMES,
    ROLLING_WIN,
    STREAM_LEN,
    VOCAB_SIZE,
    BenchConfig,
    _clip_mat_norm,
    _clip_vec_norm,
    _fit_multinomial_l2,
    _paired_bootstrap_ci,
    _recovery_steps,
    _softmax,
    analytical_bayes_bounds,
    generate_stream,
)
from .codec import canonical_genome, decompress_scaffold
from .rung1_benchmark import DEV_SEEDS_8

CAL_SEEDS_4: tuple[int, ...] = (12010, 12011, 12012, 12013)
ETA_GRID: tuple[float, ...] = (0.10, 0.20, 0.35, 0.60, 1.00, 1.50)

JDNA_HIDDEN_6B = 8
STATIC_LORA_RANK = 4

FACTORIAL_ARMS: tuple[str, ...] = (
    "JDNA_F0_P0",
    "JDNA_F1_P0",
    "JDNA_F0_P1",
    "JDNA_F1_P1",
)

ALL_ADAPTIVE_ARMS: tuple[str, ...] = (
    "B_online_linear_256",
    "B_online_lora",
    *FACTORIAL_ARMS,
)

ALL_EVAL_ARMS: tuple[str, ...] = (
    *ALL_ADAPTIVE_ARMS,
    "JDNA_best_plus_Wslow",
    "B_static_lora",
    "B_hidden_probe",
    "N_rand_norm_matched",
    "N_alpha0_null",
)


@dataclass(frozen=True)
class Stage6BConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = D_MODEL
    jdna_hidden: int = JDNA_HIDDEN_6B
    lora_rank: int = 8
    static_lora_rank: int = STATIC_LORA_RANK
    stream_len: int = STREAM_LEN
    cal_len: int = 640
    p_dom: float = P_DOM
    rolling_win: int = ROLLING_WIN
    eps_z_max: float = 8.0
    w_norm_max: float = 6.0
    wd: float = 0.005
    fb_beta: float = 0.30
    fb_eta_ratio: float = 0.25
    dfa_eta_ratio: float = 0.75
    wslow_lambda_f: float = 0.04
    wslow_eta_s: float = 0.015


def _build_dale_proj_and_dfa(seed: int, cfg: Stage6BConfig) -> tuple[np.ndarray, np.ndarray]:
    """Decompress deterministic Dale-law genome matrices ``P_in`` (r x d) and ``B_dfa`` (r x V)."""
    genome = canonical_genome(n_areas=1, n_layers=6, n_neurons=cfg.d_model, seed=seed)
    scaff = decompress_scaffold(genome, materialize_dense=True)
    assert scaff.w_dense is not None
    p_in = np.asarray(scaff.w_dense[: cfg.jdna_hidden, : cfg.d_model], dtype=np.float64).copy()
    p_norms = np.linalg.norm(p_in, axis=1, keepdims=True)
    p_in = p_in / np.where(p_norms < 1e-8, 1.0, p_norms)

    b_raw = np.asarray(
        scaff.w_dense[cfg.jdna_hidden : 2 * cfg.jdna_hidden, : cfg.vocab_size],
        dtype=np.float64,
    ).copy()
    b_norms = np.linalg.norm(b_raw, axis=0, keepdims=True)
    b_dfa = b_raw / np.where(b_norms < 1e-8, 1.0, b_norms)
    return p_in, b_dfa


def parameter_and_compute_budget_6b(cfg: Stage6BConfig = Stage6BConfig()) -> dict[str, dict[str, int]]:
    """Exact active plastic params, consolidation state, frozen params, and approx FLOPs/tok."""
    v, d, r_c, r_l, r_s = cfg.vocab_size, cfg.d_model, cfg.jdna_hidden, cfg.lora_rank, cfg.static_lora_rank
    return {
        "B_online_linear_256": {
            "active_plastic_params": v * d,
            "consolidation_state_floats": 0,
            "total_state_floats": v * d,
            "frozen_proj_params": 0,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * v * d),
        },
        "B_online_lora": {
            "active_plastic_params": r_l * d + v * r_l,
            "consolidation_state_floats": 0,
            "total_state_floats": r_l * d + v * r_l,
            "frozen_proj_params": 0,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * r_l * d + 2 * v * r_l),
        },
        "JDNA_F0_P0": {
            "active_plastic_params": v * r_c,
            "consolidation_state_floats": 0,
            "total_state_floats": v * r_c,
            "frozen_proj_params": r_c * d,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (r_c * d + 2 * v * r_c),
        },
        "JDNA_F1_P0": {
            "active_plastic_params": v * r_c + r_c * v,
            "consolidation_state_floats": 0,
            "total_state_floats": v * r_c + r_c * v,
            "frozen_proj_params": r_c * d,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (r_c * d + 2 * v * r_c + 2 * r_c * v),
        },
        "JDNA_F0_P1": {
            "active_plastic_params": r_c * d + v * r_c,
            "consolidation_state_floats": 0,
            "total_state_floats": r_c * d + v * r_c,
            "frozen_proj_params": r_c * v,  # fixed B_dfa
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * r_c * d + 2 * v * r_c + r_c * v),
        },
        "JDNA_F1_P1": {
            "active_plastic_params": r_c * d + v * r_c + r_c * v,
            "consolidation_state_floats": 0,
            "total_state_floats": r_c * d + v * r_c + r_c * v,
            "frozen_proj_params": r_c * v,  # fixed B_dfa
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * r_c * d + 2 * v * r_c + 3 * r_c * v),
        },
        "JDNA_best_plus_Wslow": {
            "active_plastic_params": r_c * d + v * r_c,  # nominal P1; exact cell recorded in receipt
            "consolidation_state_floats": v * r_c,
            "total_state_floats": r_c * d + 2 * v * r_c,
            "frozen_proj_params": r_c * v,
            "update_steps_per_token": 1,
            "approx_flops_per_token": 2 * (2 * r_c * d + 2 * v * r_c + r_c * v),
        },
        "B_static_lora": {
            "active_plastic_params": 0,
            "consolidation_state_floats": r_s * d + v * r_s,
            "total_state_floats": r_s * d + v * r_s,
            "frozen_proj_params": 0,
            "update_steps_per_token": 0,
            "approx_flops_per_token": 2 * (r_s * d + v * r_s),
        },
        "B_hidden_probe": {
            "active_plastic_params": 0,
            "consolidation_state_floats": v * d,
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


def _roll_arm_6b(
    arm: str,
    stream: dict[str, Any],
    w0: np.ndarray,
    w_static_lora: np.ndarray,
    w_probe: np.ndarray,
    p_in_init: np.ndarray,
    b_dfa: np.ndarray,
    r_rand: np.ndarray,
    seed: int,
    cfg: Stage6BConfig,
    *,
    eta: float = 0.0,
    jdna_delta_norms: np.ndarray | None = None,
    use_wslow: bool = False,
    base_jdna_arm: str | None = None,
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
    dw_norms = np.zeros((t_len,), dtype=np.float64)
    max_w_norm = 0.0
    max_abs_vs_host = 0.0
    rand_norm_err = 0.0
    has_nan_inf = False

    eff_arm = base_jdna_arm if (arm == "JDNA_best_plus_Wslow" and base_jdna_arm is not None) else arm
    is_jdna = eff_arm in FACTORIAL_ARMS
    use_fb = eff_arm in ("JDNA_F1_P0", "JDNA_F1_P1")
    plastic_pin = eff_arm in ("JDNA_F0_P1", "JDNA_F1_P1")

    # Per-seed randomized LoRA input projection A (fixes Stage 6A constant seed 77001)
    rng_a = np.random.default_rng(int(seed) + 77001)
    a_lora = rng_a.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.lora_rank, d))
    b_lora = np.zeros((v, cfg.lora_rank), dtype=np.float64)
    w_lin = np.zeros((v, d), dtype=np.float64)

    p_in = p_in_init.copy()
    w_fast = np.zeros((v, cfg.jdna_hidden), dtype=np.float64)
    w_slow = np.zeros((v, cfg.jdna_hidden), dtype=np.float64)
    w_fb = np.zeros((cfg.jdna_hidden, v), dtype=np.float64)
    # Strictly internal previous predicted distribution (NO raw token y_oh[t-1] shortcut!)
    p_hat_prev = np.zeros((v,), dtype=np.float64)

    for t in range(t_len):
        ht = h_ev[t]
        yt = int(y_ev[t])
        z0 = w0 @ ht

        if eff_arm == "N_alpha0_null":
            dz = np.zeros((v,), dtype=np.float64)
        elif eff_arm == "B_hidden_probe":
            dz = _clip_vec_norm(w_probe @ ht, cfg.eps_z_max)
        elif eff_arm == "B_static_lora":
            dz = _clip_vec_norm(w_static_lora @ ht, cfg.eps_z_max)
        elif eff_arm == "N_rand_norm_matched":
            raw_r = r_rand @ ht
            rn = float(np.linalg.norm(raw_r))
            target_n = 0.0 if jdna_delta_norms is None else float(jdna_delta_norms[t])
            dz = (raw_r * (target_n / rn)) if rn > 1e-12 else np.zeros((v,), dtype=np.float64)
            rand_norm_err = max(rand_norm_err, abs(float(np.linalg.norm(dz)) - target_n))
        elif eff_arm == "B_online_linear_256":
            dz = _clip_vec_norm(w_lin @ ht, cfg.eps_z_max)
        elif eff_arm == "B_online_lora":
            u_t = a_lora @ ht
            dz = _clip_vec_norm(b_lora @ u_t, cfg.eps_z_max)
        elif is_jdna:
            fb_drive = cfg.fb_beta * (w_fb @ p_hat_prev) if use_fb else 0.0
            s_t = np.tanh(p_in @ ht + fb_drive)
            dz = _clip_vec_norm(w_fast @ s_t, cfg.eps_z_max)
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

        if eff_arm == "B_online_linear_256":
            dw = eta * np.outer(err, ht) - cfg.wd * w_lin
            w_lin = _clip_mat_norm(w_lin + dw, cfg.w_norm_max)
            dw_norms[t] = float(np.linalg.norm(dw))
            max_w_norm = max(max_w_norm, float(np.linalg.norm(w_lin)))
        elif eff_arm == "B_online_lora":
            g_b = np.outer(err, u_t)
            g_a = np.outer(b_lora.T @ err, ht)
            db = eta * g_b - cfg.wd * b_lora
            da = eta * g_a - cfg.wd * a_lora
            b_lora = _clip_mat_norm(b_lora + db, cfg.w_norm_max)
            a_lora = _clip_mat_norm(a_lora + da, cfg.w_norm_max)
            dw_norms[t] = math.sqrt(float(np.sum(db * db)) + float(np.sum(da * da)))
            max_w_norm = max(max_w_norm, float(np.linalg.norm(b_lora)), float(np.linalg.norm(a_lora)))
        elif is_jdna:
            sq = 0.0
            if use_wslow:
                pull = cfg.wslow_lambda_f * (w_fast - w_slow)
                dw_f = eta * np.outer(err, s_t) - pull
                w_fast = _clip_mat_norm(w_fast + dw_f, cfg.w_norm_max)
                w_slow = _clip_mat_norm(w_slow + cfg.wslow_eta_s * (w_fast - w_slow), cfg.w_norm_max)
                max_w_norm = max(max_w_norm, float(np.linalg.norm(w_slow)))
            else:
                dw_f = eta * np.outer(err, s_t) - cfg.wd * w_fast
                w_fast = _clip_mat_norm(w_fast + dw_f, cfg.w_norm_max)
            sq += float(np.sum(dw_f * dw_f))
            max_w_norm = max(max_w_norm, float(np.linalg.norm(w_fast)))

            if plastic_pin:
                # Strictly local 3-factor Direct Feedback Alignment (zero weight transport, zero host backprop)
                delta_hid = (b_dfa @ err) * (1.0 - s_t * s_t)
                dw_p = (cfg.dfa_eta_ratio * eta) * np.outer(delta_hid, ht) - cfg.wd * p_in
                p_in = _clip_mat_norm(p_in + dw_p, cfg.w_norm_max)
                sq += float(np.sum(dw_p * dw_p))
                max_w_norm = max(max_w_norm, float(np.linalg.norm(p_in)))

            if use_fb and t > 0:
                pred_s = w_fb @ p_hat_prev
                dw_fb = (cfg.fb_eta_ratio * eta) * np.outer(s_t - pred_s, p_hat_prev) - cfg.wd * w_fb
                w_fb = _clip_mat_norm(w_fb + dw_fb, cfg.w_norm_max)
                sq += float(np.sum(dw_fb * dw_fb))
                max_w_norm = max(max_w_norm, float(np.linalg.norm(w_fb)))

            dw_norms[t] = math.sqrt(sq)
            p_hat_prev = probs

    return {
        "nll": nll,
        "correct": correct,
        "regret": regret,
        "delta_norms": delta_norms,
        "mean_delta_z_norm": float(np.mean(delta_norms)),
        "max_delta_norm": float(np.max(delta_norms)),
        "mean_delta_w_norm": float(np.mean(dw_norms)),
        "max_weight_norm": max_w_norm,
        "max_abs_vs_host": max_abs_vs_host,
        "rand_norm_err": rand_norm_err,
        "has_nan_inf": has_nan_inf,
    }


def _summarize_6b(regime: str, res: dict[str, Any], cfg: Stage6BConfig) -> dict[str, float]:
    nll = res["nll"]
    correct = res["correct"]
    regret = res["regret"]
    bounds = analytical_bayes_bounds(cfg.vocab_size, cfg.p_dom)
    target_80 = bounds["acc_static_disjoint"] + 0.80 * (bounds["acc_bayes"] - bounds["acc_static_disjoint"])
    out = {
        "mean_nll": float(np.mean(nll)),
        "mean_acc": float(np.mean(correct)),
        "total_regret": float(np.sum(regret)),
        "mean_delta_z_norm": float(res["mean_delta_z_norm"]),
        "max_delta_norm": float(res["max_delta_norm"]),
        "mean_delta_w_norm": float(res["mean_delta_w_norm"]),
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
        out["return_acc_16"] = 0.0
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


def _prep_seed_regime(seed: int, regime: str, cfg: Stage6BConfig) -> dict[str, Any]:
    s_cfg = BenchConfig(
        vocab_size=cfg.vocab_size, d_model=cfg.d_model, stream_len=cfg.stream_len,
        cal_len=cfg.cal_len, p_dom=cfg.p_dom, rolling_win=cfg.rolling_win,
        eps_z_max=cfg.eps_z_max, w_norm_max=cfg.w_norm_max,
    )
    stream = generate_stream(seed, regime, s_cfg)
    w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=8.0)
    w_probe = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=0.5) - w0
    u_s, s_v, vt_s = np.linalg.svd(w_probe, full_matrices=False)
    r_s = min(cfg.static_lora_rank, len(s_v))
    w_static_lora = (u_s[:, :r_s] * s_v[:r_s]) @ vt_s[:r_s, :]
    p_in, b_dfa = _build_dale_proj_and_dfa(seed, cfg)
    r_rand = np.random.default_rng(int(seed) + 991).normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))
    return {
        "stream": stream, "w0": w0, "w_probe": w_probe,
        "w_static_lora": w_static_lora, "p_in": p_in, "b_dfa": b_dfa, "r_rand": r_rand,
    }


def calibrate_eta_symmetric(
    cal_seeds: tuple[int, ...] = CAL_SEEDS_4,
    eta_grid: tuple[float, ...] = ETA_GRID,
    cfg: Stage6BConfig = Stage6BConfig(),
) -> dict[str, Any]:
    """Select each adaptive arm's ``eta*`` strictly on ``CAL_SEEDS_4`` (``S0 + S1`` ONLY)."""
    pack_s0 = [_prep_seed_regime(s, "S0_stationary", cfg) for s in cal_seeds]
    pack_s1 = [_prep_seed_regime(s, "S1_transition_shift", cfg) for s in cal_seeds]
    null_s0_acc = float(np.mean([
        _summarize_6b("S0_stationary", _roll_arm_6b(
            "N_alpha0_null", p["stream"], p["w0"], p["w_static_lora"], p["w_probe"],
            p["p_in"], p["b_dfa"], p["r_rand"], s, cfg,
        ), cfg)["post_shift_acc"]
        for s, p in zip(cal_seeds, pack_s0)
    ]))
    null_s0_nll = float(np.mean([
        _summarize_6b("S0_stationary", _roll_arm_6b(
            "N_alpha0_null", p["stream"], p["w0"], p["w_static_lora"], p["w_probe"],
            p["p_in"], p["b_dfa"], p["r_rand"], s, cfg,
        ), cfg)["post_shift_nll"]
        for s, p in zip(cal_seeds, pack_s0)
    ]))

    chosen_eta: dict[str, float] = {}
    table: dict[str, list[dict[str, Any]]] = {}
    s1_best_by_arm: dict[str, float] = {}
    for arm in ALL_ADAPTIVE_ARMS:
        rows = []
        feasible = []
        for eta in eta_grid:
            s0_accs, s0_nlls, s1_regs = [], [], []
            for s, p0, p1 in zip(cal_seeds, pack_s0, pack_s1):
                r0 = _summarize_6b("S0_stationary", _roll_arm_6b(
                    arm, p0["stream"], p0["w0"], p0["w_static_lora"], p0["w_probe"],
                    p0["p_in"], p0["b_dfa"], p0["r_rand"], s, cfg, eta=eta,
                ), cfg)
                r1 = _summarize_6b("S1_transition_shift", _roll_arm_6b(
                    arm, p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
                    p1["p_in"], p1["b_dfa"], p1["r_rand"], s, cfg, eta=eta,
                ), cfg)
                s0_accs.append(r0["post_shift_acc"])
                s0_nlls.append(r0["post_shift_nll"])
                s1_regs.append(r1["post_shift_regret"])
            m_acc, m_nll, m_reg = float(np.mean(s0_accs)), float(np.mean(s0_nlls)), float(np.mean(s1_regs))
            ok = (m_acc >= null_s0_acc - 0.015) and (m_nll <= null_s0_nll + 0.05)
            row = {"eta": float(eta), "s0_post_acc": m_acc, "s0_post_nll": m_nll, "s1_post_regret": m_reg, "stable": bool(ok)}
            rows.append(row)
            if ok:
                feasible.append(row)
        pick = min(feasible, key=lambda r: r["s1_post_regret"]) if feasible else rows[0]
        chosen_eta[arm] = float(pick["eta"])
        s1_best_by_arm[arm] = float(pick["s1_post_regret"])
        table[arm] = rows

    jdna_primary = min(FACTORIAL_ARMS, key=lambda a: s1_best_by_arm[a])
    return {
        "cal_seeds": list(cal_seeds),
        "eta_grid": list(eta_grid),
        "null_s0_post_acc": null_s0_acc,
        "null_s0_post_nll": null_s0_nll,
        "chosen_eta": chosen_eta,
        "jdna_primary_cal_s1": jdna_primary,
        "grid_table": table,
    }


def evaluate_stage6b_criteria(
    summary: dict[str, dict[str, dict[str, float]]],
    paired_vs_lin: dict[str, dict[str, dict[str, Any]]],
    paired_vs_lora: dict[str, dict[str, dict[str, Any]]],
    wslow_vs_best: dict[str, dict[str, dict[str, Any]]],
    bounds: dict[str, float],
    static_probe_max_diff: float,
    best_jdna_arm: str,
) -> dict[str, Any]:
    """Evaluate frozen Stage 6B criteria C1-C5 without post-hoc retuning."""
    s0, s1, s2, s3 = (summary[r] for r in REGIMES)

    a_checks = {
        "A1_stationary_ceiling": s0["N_alpha0_null"]["post_shift_acc"] >= 0.78,
        "A2_shift_headroom": bounds["nll_headroom"] >= 1.5,
        "A3_static_fails_shift": (
            s1["N_alpha0_null"]["post_shift_acc"] <= 0.10
            and s1["B_static_lora"]["post_shift_acc"] <= 0.10
            and s1["B_hidden_probe"]["post_shift_acc"] <= 0.10
            and static_probe_max_diff > 1e-3
        ),
        "A4_online_solvable": (
            s1["B_online_lora"]["post_shift_acc"] >= 0.50
            and s1["B_online_lora"]["recovery_steps_80"] <= 120.0
            and s2["B_online_lora"]["post_shift_acc"] >= 0.50
            and s2["B_online_lora"]["recovery_steps_80"] <= 120.0
            and s3["B_online_lora"]["post_shift_acc"] >= 0.50
            and s3["B_online_lora"]["recovery_steps_80"] <= 120.0
        ),
        "A5_rand_null_nonbeneficial": (
            s1["N_rand_norm_matched"]["post_shift_regret"] >= s1["N_alpha0_null"]["post_shift_regret"] - 5.0
            and s1["N_rand_norm_matched"]["post_shift_acc"] <= 0.15
        ),
        "A6_exact_alpha0_identity": max(summary[r]["N_alpha0_null"]["max_abs_vs_host"] for r in REGIMES) == 0.0,
        "A7_stability_no_nan": (
            max(summary[r][a]["has_nan_inf"] for r in REGIMES for a in ALL_EVAL_ARMS) == 0.0
            and max(summary[r]["N_rand_norm_matched"]["rand_norm_err"] for r in REGIMES) < 1e-12
        ),
    }
    c1 = all(a_checks.values())

    c2 = (
        s2[best_jdna_arm]["post_shift_regret"] <= 445.70
        and s2[best_jdna_arm]["post_shift_acc"] >= 0.45
    )
    c3 = (
        s0[best_jdna_arm]["post_shift_acc"] >= 0.820
        and s0[best_jdna_arm]["post_shift_regret"] <= 95.0
        and s1[best_jdna_arm]["post_shift_acc"] >= 0.60
        and s1[best_jdna_arm]["recovery_steps_80"] <= 65.0
        and s3[best_jdna_arm]["post_shift_acc"] >= 0.64
        and s3[best_jdna_arm]["return_acc_16"] >= 0.60
    )

    ret_ci = wslow_vs_best["S3_domain_recurrence"]["return_acc_16"]["ci95"]
    rreg_ci = wslow_vs_best["S3_domain_recurrence"]["return_regret"]["ci95"]
    s1_drag = s1["JDNA_best_plus_Wslow"]["post_shift_regret"] - s1[best_jdna_arm]["post_shift_regret"]
    s2_drag = s2["JDNA_best_plus_Wslow"]["post_shift_regret"] - s2[best_jdna_arm]["post_shift_regret"]
    c4 = ((ret_ci[0] > 0.0) or (rreg_ci[1] < 0.0)) and (s1_drag <= 10.0) and (s2_drag <= 10.0)

    def _strictly_beats(pair_d: dict[str, dict[str, Any]]) -> bool:
        for reg in ("S1_transition_shift", "S2_rule_switch", "S3_domain_recurrence"):
            if pair_d[reg]["post_shift_regret"]["ci95"][1] < 0.0:
                return True
            if pair_d[reg]["recovery_steps_80"]["ci95"][1] < 0.0:
                return True
        if pair_d["S3_domain_recurrence"]["return_acc_16"]["ci95"][0] > 0.0:
            return True
        return False

    no_catastrophic = all(
        summary[r][best_jdna_arm]["post_shift_regret"]
        <= 1.25 * min(summary[r]["B_online_linear_256"]["post_shift_regret"], summary[r]["B_online_lora"]["post_shift_regret"])
        for r in REGIMES
    )
    c5 = c1 and c2 and c3 and _strictly_beats(paired_vs_lin) and _strictly_beats(paired_vs_lora) and no_catastrophic

    return {
        "best_jdna_arm": best_jdna_arm,
        "assay_checks": a_checks,
        "criteria": {
            "C1_assay_and_nulls": bool(c1),
            "C2_s2_rule_switch_repaired": bool(c2),
            "C3_no_s0_s1_s3_regression": bool(c3),
            "C4_wslow_pareto_benefit": bool(c4),
            "C5_downstream_promotion_gate": bool(c5),
        },
        "wslow_s1_drag_nats": float(s1_drag),
        "wslow_s2_drag_nats": float(s2_drag),
        "no_catastrophic_inferiority": bool(no_catastrophic),
    }


def run_stage6b(
    seeds: tuple[int, ...] = tuple(DEV_SEEDS_8),
    cfg: Stage6BConfig = Stage6BConfig(),
) -> dict[str, Any]:
    """Run symmetric pre-evaluation calibration on CAL_SEEDS_4, then evaluate DEV_SEEDS_8."""
    assert not (set(CAL_SEEDS_4) & set(seeds)), "CAL_SEEDS_4 must be strictly disjoint from eval seeds"
    bounds = analytical_bayes_bounds(cfg.vocab_size, cfg.p_dom)
    cal = calibrate_eta_symmetric(CAL_SEEDS_4, ETA_GRID, cfg)
    chosen_eta = cal["chosen_eta"]
    jdna_primary = cal["jdna_primary_cal_s1"]

    budgets = parameter_and_compute_budget_6b(cfg)
    # Match JDNA_best_plus_Wslow budget fields to the actual calibration-selected base cell
    base_b = budgets[jdna_primary]
    budgets["JDNA_best_plus_Wslow"] = {
        "active_plastic_params": base_b["active_plastic_params"],
        "consolidation_state_floats": cfg.vocab_size * cfg.jdna_hidden,
        "total_state_floats": base_b["total_state_floats"] + cfg.vocab_size * cfg.jdna_hidden,
        "frozen_proj_params": base_b["frozen_proj_params"],
        "update_steps_per_token": 1,
        "approx_flops_per_token": base_b["approx_flops_per_token"],
    }

    per_seed: dict[str, dict[str, list[dict[str, float]]]] = {
        r: {a: [] for a in ALL_EVAL_ARMS} for r in REGIMES
    }
    static_probe_max_diff = 0.0

    for seed in seeds:
        for reg in REGIMES:
            p = _prep_seed_regime(seed, reg, cfg)
            static_probe_max_diff = max(
                static_probe_max_diff,
                float(np.max(np.abs(p["w_static_lora"] - p["w_probe"]))),
            )

            # Primary JDNA arm first so N_rand_norm_matched mirrors its exact step-for-step norm
            r_prim = _roll_arm_6b(
                jdna_primary, p["stream"], p["w0"], p["w_static_lora"], p["w_probe"],
                p["p_in"], p["b_dfa"], p["r_rand"], seed, cfg, eta=chosen_eta[jdna_primary],
            )
            per_seed[reg][jdna_primary].append(_summarize_6b(reg, r_prim, cfg))

            for arm in ALL_EVAL_ARMS:
                if arm == jdna_primary:
                    continue
                res = _roll_arm_6b(
                    arm, p["stream"], p["w0"], p["w_static_lora"], p["w_probe"],
                    p["p_in"], p["b_dfa"], p["r_rand"], seed, cfg,
                    eta=chosen_eta.get(arm, chosen_eta[jdna_primary] if arm == "JDNA_best_plus_Wslow" else 0.0),
                    jdna_delta_norms=r_prim["delta_norms"] if arm == "N_rand_norm_matched" else None,
                    use_wslow=(arm == "JDNA_best_plus_Wslow"),
                    base_jdna_arm=jdna_primary if arm == "JDNA_best_plus_Wslow" else None,
                )
                per_seed[reg][arm].append(_summarize_6b(reg, res, cfg))

    metrics = (
        "mean_nll", "mean_acc", "total_regret",
        "post_shift_regret", "post_shift_acc", "post_shift_nll",
        "recovery_steps_80", "return_acc_16", "return_regret",
        "mean_delta_z_norm", "max_delta_norm", "mean_delta_w_norm",
        "max_weight_norm", "max_abs_vs_host", "rand_norm_err", "has_nan_inf",
    )
    summary: dict[str, dict[str, dict[str, float]]] = {r: {} for r in REGIMES}
    for r in REGIMES:
        for a in ALL_EVAL_ARMS:
            rows = per_seed[r][a]
            summary[r][a] = {m: float(np.mean([row[m] for row in rows])) for m in metrics}

    def _pair_dict(arm_a: str, arm_b: str) -> dict[str, dict[str, dict[str, Any]]]:
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for r in REGIMES:
            ra, rb = per_seed[r][arm_a], per_seed[r][arm_b]
            out[r] = {
                m: _paired_bootstrap_ci(np.asarray([x[m] - y[m] for x, y in zip(ra, rb)]))
                for m in ("post_shift_regret", "post_shift_acc", "recovery_steps_80", "return_acc_16", "return_regret")
            }
        return out

    paired_vs_lin = _pair_dict(jdna_primary, "B_online_linear_256")
    paired_vs_lora = _pair_dict(jdna_primary, "B_online_lora")
    wslow_vs_best = _pair_dict("JDNA_best_plus_Wslow", jdna_primary)
    criteria = evaluate_stage6b_criteria(
        summary, paired_vs_lin, paired_vs_lora, wslow_vs_best, bounds, static_probe_max_diff, jdna_primary,
    )

    # 2x2 factorial main effects (F1-F0 and P1-P0) on post_shift_regret for clean mechanistic readout
    factorial_effects: dict[str, dict[str, float]] = {}
    for r in REGIMES:
        f00 = summary[r]["JDNA_F0_P0"]["post_shift_regret"]
        f10 = summary[r]["JDNA_F1_P0"]["post_shift_regret"]
        f01 = summary[r]["JDNA_F0_P1"]["post_shift_regret"]
        f11 = summary[r]["JDNA_F1_P1"]["post_shift_regret"]
        factorial_effects[r] = {
            "feedback_effect_at_P0": float(f10 - f00),
            "feedback_effect_at_P1": float(f11 - f01),
            "plastic_pin_effect_at_F0": float(f01 - f00),
            "plastic_pin_effect_at_F1": float(f11 - f10),
            "interaction_F_x_P": float((f11 - f10) - (f01 - f00)),
        }

    return {
        "schema": "jomission.jdna_learn.stage6b_mechanism_dev.v1",
        "cal_seeds": list(CAL_SEEDS_4),
        "eval_seeds": list(seeds),
        "config": cfg.__dict__,
        "analytical_bayes_bounds": bounds,
        "calibration": cal,
        "parameter_and_compute_budget": budgets,
        "static_lora_vs_probe_max_diff": float(static_probe_max_diff),
        "summary": summary,
        "factorial_effects_post_regret": factorial_effects,
        "paired_primary_vs_linear_256": paired_vs_lin,
        "paired_primary_vs_online_lora": paired_vs_lora,
        "paired_wslow_vs_primary": wslow_vs_best,
        "criteria": criteria,
    }
