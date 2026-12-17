"""Fixation Stage 1 mechanistic dissection (seed 2025 ONLY; seed 2026 strictly locked)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne import paradigm as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    ACTIVE_STEPS,
    BETA,
    CALIBRATED_G_D,
    DT_MS,
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    K_V_DECODER,
    MOTOR_POOLS,
    N,
    RESTORING_K,
    JitLifRunner,
    _build_drive_from_motor,
    _decode_opponent_mean,
    _dev_starts_2025,
    _encode_u,
    _kp_eff_from_w,
    _motor_rates,
    _run_eval_episode,
    _summarize_arm_eval,
    _train_spiking_plasticity_arm,
    _u_of,
    build_dev100,
    verify_jit_equivalence,
)


def _guard_seed(seed: int) -> None:
    if seed == 2026:
        raise ValueError("Held-out seed 2026 is strictly locked and must never be used.")


def _quadrant_label(p: np.ndarray) -> str:
    sx = "+" if p[0] >= 0.0 else "-"
    sy = "+" if p[1] >= 0.0 else "-"
    return f"{sx}{sy}"


def _audit_existing_trajectories(stage1_data: dict[str, Any], starts: list[np.ndarray]) -> dict[str, Any]:
    """Audit angular & quadrant breakdown from existing Stage 1b trajectories."""
    arms = stage1_data["arms"]
    per_arm: dict[str, Any] = {}
    for arm_name in ("P1", "S4_rpe_homeostatic", "S3_rpe_centered", "S5_fast_stdp_20ms"):
        a = arms[arm_name]
        quad_counts: dict[str, list[float]] = {"++": [], "+-": [], "-+": [], "--": []}
        rows = []
        for idx, p0 in enumerate(starts):
            q = _quadrant_label(p0)
            sust = float(a["per_start_sustained"][idx])
            occ = float(a["per_start_occupancy"][idx])
            quad_counts[q].append(sust)
            rows.append({
                "start_idx": idx,
                "angle_deg": float(math.degrees(math.atan2(float(p0[1]), float(p0[0])))),
                "quadrant": q,
                "sustained": sust,
                "occupancy": occ,
                "surv_time_s": float(a["per_start_surv_time_s"][idx]),
            })
        per_arm[arm_name] = {
            "quadrant_sustained_rate": {q: float(np.mean(v)) for q, v in quad_counts.items()},
            "per_start": rows,
        }
    return per_arm


def _analyze_spiking_policy(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    case: str = "case2",
    k_v: float = K_V_DECODER,
    starts: list[np.ndarray],
    n_eval_intervals: int = 500,
) -> dict[str, Any]:
    """Extract row norms, weight pinning, quadrant spiking Jacobians, eigenvalues, saturation, and noise."""
    row_norms = np.linalg.norm(W, axis=1)
    imbalance = float(np.max(row_norms) / max(float(np.min(row_norms)), 1e-12))
    frac_zero = float(np.mean(W <= 1e-6))
    frac_max = float(np.mean(W >= 3.0 - 1e-6))

    # Measure static neural force a_neural(p) on dev-100 (10-interval steady average at v=0)
    def _neural_force(p_xy: tuple[float, float]) -> tuple[np.ndarray, float]:
        p_np = np.array([p_xy[0], p_xy[1]], dtype=np.float64)
        u = _encode_u(p_np, case=case, available=True)
        motor_amps = CALIBRATED_G_D * (W @ u)
        drive = _build_drive_from_motor(motor_amps, p_np, True)
        state = None
        forces = []
        rates_list = []
        for it in range(10):
            spk, state = runner.step_interval(drive, state)
            if it >= 2:
                forces.append(_decode_opponent_mean(spk, np.zeros(2, dtype=np.float64)))
                rates_list.append(float(np.max(_motor_rates(spk))))
        return np.mean(forces, axis=0).astype(np.float64), float(np.max(rates_list))

    f0, max_r0 = _neural_force((0.0, 0.0))
    quad_pts = {
        "++": (2.0, 2.0),
        "+-": (2.0, -2.0),
        "-+": (-2.0, 2.0),
        "--": (-2.0, -2.0),
    }
    quad_stats: dict[str, Any] = {}
    max_eig_all = -1e9
    for qname, (qx, qy) in quad_pts.items():
        fx, r_x = _neural_force((qx, 0.0))
        fy, r_y = _neural_force((0.0, qy))
        # F(p) ~ K * p => column 0 = (F(qx,0) - F(0,0)) / qx; column 1 = (F(0,qy) - F(0,0)) / qy
        col0 = (fx - f0) / qx
        col1 = (fy - f0) / qy
        K_mat = np.column_stack([col0, col1])  # 2x2 Jacobian dF/dp
        kx_rest = -float(K_mat[0, 0])
        ky_rest = -float(K_mat[1, 1])
        k_iso = 0.5 * (kx_rest + ky_rest)
        anisotropy = abs(kx_rest - ky_rest) / max(abs(kx_rest) + abs(ky_rest), 1e-9)
        curl = 0.5 * float(K_mat[1, 0] - K_mat[0, 1])
        shear = 0.5 * float(K_mat[1, 0] + K_mat[0, 1])
        zeta_eff = (BETA + k_v) / (2.0 * math.sqrt(max(k_iso, 1e-6)))
        # 4-state linearized dynamics [p, v]' = [[0, I], [K_mat, -(beta + k_v) I]] [p, v]
        A4 = np.block([
            [np.zeros((2, 2)), np.eye(2)],
            [K_mat, -(BETA + k_v) * np.eye(2)],
        ])
        eigs = np.linalg.eigvals(A4)
        max_re = float(np.max(np.real(eigs)))
        max_eig_all = max(max_eig_all, max_re)
        quad_stats[qname] = {
            "K_jacobian": K_mat.tolist(),
            "kx_restoring": kx_rest,
            "ky_restoring": ky_rest,
            "k_iso": k_iso,
            "anisotropy": anisotropy,
            "rotational_curl": curl,
            "symmetric_shear": shear,
            "zeta_eff": zeta_eff,
            "max_real_eig": max_re,
            "max_motor_rate_Hz": max(max_r0, r_x, r_y),
        }

    # Measure runtime saturation & motor-rate noise across evaluation starts
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    clip_count = 0
    total_steps = 0
    high_rate_count = 0
    rate_stds = []
    for p0 in starts[:min(6, len(starts))]:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        ep_rates = []
        for _ in range(min(150, n_eval_intervals)):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            u = _encode_u(p_np, case=case, available=True)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, True)
            spk, lif_state = runner.step_interval(drive, lif_state)
            mr = _motor_rates(spk)
            ep_rates.append(mr)
            if np.max(mr) > 100.0:
                high_rate_count += 1
            act = _decode_opponent_mean(spk, v_np)
            if np.any(np.abs(act) >= 5.99):
                clip_count += 1
            total_steps += 1
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
        rate_stds.append(float(np.mean(np.std(np.diff(np.asarray(ep_rates), axis=0), axis=0))))

    return {
        "W": W.tolist(),
        "kp_eff_restoring": _kp_eff_from_w(W, case),
        "weight_norm_fro": float(np.linalg.norm(W)),
        "row_norms": row_norms.tolist(),
        "row_norm_imbalance_ratio": imbalance,
        "frac_pinned_zero": frac_zero,
        "frac_pinned_max": frac_max,
        "zero_pos_bias_norm": float(np.linalg.norm(f0)),
        "quadrant_jacobians": quad_stats,
        "mean_k_iso": float(np.mean([q["k_iso"] for q in quad_stats.values()])),
        "mean_anisotropy": float(np.mean([q["anisotropy"] for q in quad_stats.values()])),
        "mean_abs_curl": float(np.mean([abs(q["rotational_curl"]) for q in quad_stats.values()])),
        "mean_zeta_eff": float(np.mean([q["zeta_eff"] for q in quad_stats.values()])),
        "worst_quadrant_max_real_eig": float(max_eig_all),
        "actuator_clip_fraction": float(clip_count / max(1, total_steps)),
        "motor_high_rate_gt100Hz_fraction": float(high_rate_count / max(1, total_steps)),
        "motor_rate_diff_noise_sd_Hz": float(np.mean(rate_stds)),
    }


def _symmetrized_w(kp_eff: float) -> np.ndarray:
    """Pure isotropic Case-2 restoring matrix with exact kp_eff and zero anisotropy/cross-axis."""
    W = np.zeros((4, 4), dtype=np.float64)
    val = max(0.0, float(kp_eff))
    # Restoring pairs: (1,0), (0,2), (3,1), (2,3)
    W[1, 0] = val
    W[0, 2] = val
    W[3, 1] = val
    W[2, 3] = val
    return W


def _run_eval_custom_kv(
    runner: JitLifRunner,
    *,
    p0: np.ndarray,
    mode: str,
    W: np.ndarray | None = None,
    case: str = "case2",
    k_v: float = 0.0,
    n_intervals: int = 500,
    use_vel_input: bool = False,
) -> dict[str, Any]:
    """Evaluate closed-loop spiking policy with explicit k_v (supporting 4x8 neural-velocity input)."""
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
    lif_state = None
    trial_state = "ACQUISITION"
    iti_counter = 0
    active_counter = 0
    n_acquired = 0
    n_completed = 0
    n_aborted = 0
    ever_acquired = False
    escaped_after_acq = False
    recovered_after_escape = False
    first_escape_step: int | None = None
    in_fix_steps = 0
    errs: list[float] = []

    t0 = time.perf_counter()
    for step_idx in range(n_intervals):
        p_np = np.asarray(s_state.p, dtype=np.float64)
        v_np = np.asarray(s_state.v, dtype=np.float64)
        available = trial_state != "ITI"

        if mode == "N1":
            motor_amps = np.zeros(4, dtype=np.float64)
            drive = np.zeros(N, dtype=np.float64)
        elif mode == "P1":
            motor_amps = CALIBRATED_G_D * np.array([_u_of(-p_np[0]), _u_of(p_np[0]), _u_of(-p_np[1]), _u_of(p_np[1])], dtype=np.float64)
            drive = _build_drive_from_motor(motor_amps, p_np, available)
        elif mode == "plastic_W":
            assert W is not None
            u_p = _encode_u(p_np, case=case, available=available)
            if use_vel_input:
                u_v = np.array([_u_of(v_np[0]), _u_of(v_np[1]), _u_of(-v_np[0]), _u_of(-v_np[1])], dtype=np.float64) if available else np.zeros(4, dtype=np.float64)
                u = np.concatenate([u_p, u_v])
            else:
                u = u_p
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, available)
        else:
            raise ValueError(mode)

        spk, lif_state = runner.step_interval(drive, lif_state)
        if mode == "N1":
            act = np.zeros(2, dtype=np.float32)
        else:
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0 - k_v * float(v_np[0])
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0 - k_v * float(v_np[1])
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)

        s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
        p_clamped = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
        v_clamped = np.asarray(s_state.v, dtype=np.float32).copy()
        for ax in (0, 1):
            if (p_clamped[ax] <= -10.0 and v_clamped[ax] < 0.0) or (p_clamped[ax] >= 10.0 and v_clamped[ax] > 0.0):
                v_clamped[ax] = 0.0
        s_state = s_state._replace(p=jnp.asarray(p_clamped), v=jnp.asarray(v_clamped))

        r_now = float(math.hypot(float(p_clamped[0]), float(p_clamped[1])))
        errs.append(r_now)
        if available and r_now <= ACQ_RADIUS:
            in_fix_steps += 1
        if trial_state == "ITI":
            iti_counter += 1
            if iti_counter >= ITI_STEPS:
                trial_state = "ACQUISITION"
                iti_counter = 0
        elif trial_state == "ACQUISITION":
            if r_now <= ACQ_RADIUS:
                trial_state = "ACTIVE"
                active_counter = 0
                n_acquired += 1
                if escaped_after_acq:
                    recovered_after_escape = True
                ever_acquired = True
        elif trial_state == "ACTIVE":
            if r_now > ACQ_RADIUS:
                trial_state = "ITI"
                iti_counter = 0
                active_counter = 0
                n_aborted += 1
                if not escaped_after_acq:
                    escaped_after_acq = True
                    first_escape_step = step_idx + 1
            else:
                active_counter += 1
                if active_counter >= ACTIVE_STEPS:
                    trial_state = "ITI"
                    iti_counter = 0
                    active_counter = 0
                    n_completed += 1

    wall_s = time.perf_counter() - t0
    sustained = n_completed >= 1
    if not ever_acquired:
        surv_time_s, surv_event = 0.0, True
    elif escaped_after_acq and first_escape_step is not None:
        surv_time_s, surv_event = float(first_escape_step) * DT_S, True
    else:
        surv_time_s, surv_event = float(n_intervals) * DT_S, False

    return {
        "acquired": ever_acquired,
        "sustained_fixation": sustained,
        "escaped_after_acq": escaped_after_acq,
        "recovered_after_escape": recovered_after_escape,
        "occupancy": float(in_fix_steps / float(n_intervals)),
        "final_r": float(errs[-1]),
        "min_r": float(min(errs)),
        "surv_time_s": surv_time_s,
        "surv_event": surv_event,
        "wall_s": float(wall_s),
    }


def _train_zero_kv_arm(
    runner: JitLifRunner,
    *,
    use_vel_input: bool,
    starts: list[np.ndarray],
    n_train_episodes: int,
    seed: int,
) -> dict[str, Any]:
    """Train S4 (RPE + homeostasis) at k_v = 0.0 strictly, with or without neural velocity input."""
    rng = np.random.default_rng(seed)
    dim = 8 if use_vel_input else 4
    W = np.full((4, dim), 0.45 if not use_vel_input else 0.30, dtype=np.float64)
    w_norm_target = 1.15
    delay_steps = 3
    alpha_e = DT_S / 0.40
    eta = 4.50
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    cap_checks = 0
    cap_engaged = 0

    def _u_vec(p_np: np.ndarray, v_np: np.ndarray) -> np.ndarray:
        up = _encode_u(p_np, case="case2", available=True)
        if not use_vel_input:
            return up
        uv = np.array([_u_of(v_np[0]), _u_of(v_np[1]), _u_of(-v_np[0]), _u_of(-v_np[1])], dtype=np.float64)
        return np.concatenate([up, uv])

    t0 = time.perf_counter()
    for ep in range(n_train_episodes):
        p0 = starts[ep % len(starts)]
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec(p0, np.zeros(2, dtype=np.float64))] * (delay_steps + 1)
        prev_r = float(math.hypot(float(p0[0]), float(p0[1])))

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, 0.85, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_from_motor(motor_amps, p_np, True)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0  # k_v = 0.0 strictly
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_clamped = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_clamped = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_clamped[a_i] <= -10.0 and v_clamped[a_i] < 0.0) or (p_clamped[a_i] >= 10.0 and v_clamped[a_i] > 0.0):
                    v_clamped[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_clamped), v=jnp.asarray(v_clamped))

            r_now = float(math.hypot(float(p_clamped[0]), float(p_clamped[1])))
            u_hist.pop(0)
            u_hist.append(_u_vec(np.asarray(p_clamped, dtype=np.float64), np.asarray(v_clamped, dtype=np.float64)))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del)

            raw_rew = (prev_r - r_now) / DT_S
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar
            W = np.clip(W + eta * DT_S * mod * elig, 0.0, 3.0)
            row_norms = np.linalg.norm(W, axis=1, keepdims=True)
            cap_checks += 4
            cap_engaged += int(np.sum(row_norms > w_norm_target))
            W = W * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_r = r_now

    train_wall_s = time.perf_counter() - t0
    kp_learned = _kp_eff_from_w(W[:, :4], "case2")
    kd_learned = _kp_eff_from_w(W[:, 4:8], "case2") if use_vel_input else 0.0
    return {
        "W": W,
        "kp_eff_learned": kp_learned,
        "kd_eff_learned": kd_learned,
        "cap_engagement_fraction": float(cap_engaged / max(1, cap_checks)),
        "train_wall_s": float(train_wall_s),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t_start = time.perf_counter()
    stage1_data = json.loads((ROOT / "results/fixation_boat/stage1_dev_qualification_2025.json").read_text(encoding="utf-8"))
    import os as _os
    _jaxfne_dir = _os.environ.get("JAXFNE_REPO")
    jaxfne_sha = (
        subprocess.run(["git", "-C", _jaxfne_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        if _jaxfne_dir
        else "installed_wheel"
    ) or "installed_wheel"
    jomission_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    n_starts = 2 if args.smoke else 20
    n_train_ep = 5 if args.smoke else 120
    n_eval_intervals = 150 if args.smoke else 500
    starts = _dev_starts_2025(n_starts=n_starts, radius=5.0)
    starts_full = _dev_starts_2025(n_starts=20, radius=5.0)

    traj_audit = _audit_existing_trajectories(stage1_data, starts_full)
    print(f"Part A existing audit S4 quadrants: {traj_audit['S4_rpe_homeostatic']['quadrant_sustained_rate']}", flush=True)
    print(f"Part A existing audit S3 quadrants: {traj_audit['S3_rpe_centered']['quadrant_sustained_rate']}", flush=True)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    # Replay S3, S4, S5 deterministically to extract exact W matrices
    replayed = {}
    for arm_name, seed_off, tau_e, use_hom in (
        ("S3_rpe_centered", 2, 0.40, False),
        ("S4_rpe_homeostatic", 3, 0.40, True),
        ("S5_fast_stdp_20ms", 4, 0.02, True),
    ):
        tr = _train_spiking_plasticity_arm(
            runner,
            name=arm_name,
            case="case2",
            eta=4.50,
            tau_e_s=tau_e,
            use_rpe=True,
            use_homeostasis=use_hom,
            starts=starts_full if not args.smoke else starts,
            n_train_episodes=n_train_ep,
            seed=args.seed + seed_off,
        )
        if not args.smoke:
            saved_kp = float(stage1_data["arms"][arm_name]["kp_eff_restoring"])
            saved_norm = float(stage1_data["arms"][arm_name]["weight_norm_fro"])
            if abs(tr["kp_eff_restoring"] - saved_kp) > 1e-6 or abs(tr["weight_norm_fro"] - saved_norm) > 1e-6:
                raise RuntimeError(f"Replay mismatch on {arm_name}: {tr['kp_eff_restoring']} vs {saved_kp}")
        replayed[arm_name] = tr

    policy_decomp = {
        k: _analyze_spiking_policy(runner, W=replayed[k]["W"], starts=starts, n_eval_intervals=n_eval_intervals)
        for k in ("S4_rpe_homeostatic", "S3_rpe_centered", "S5_fast_stdp_20ms")
    }
    print(
        f"Part A replay verified: S4 k_iso={policy_decomp['S4_rpe_homeostatic']['mean_k_iso']:.3f}, "
        f"aniso={policy_decomp['S4_rpe_homeostatic']['mean_anisotropy']:.3f}, "
        f"curl={policy_decomp['S4_rpe_homeostatic']['mean_abs_curl']:.3f}; "
        f"S3 k_iso={policy_decomp['S3_rpe_centered']['mean_k_iso']:.3f}, "
        f"aniso={policy_decomp['S3_rpe_centered']['mean_anisotropy']:.3f}, "
        f"curl={policy_decomp['S3_rpe_centered']['mean_abs_curl']:.3f}",
        flush=True,
    )

    # Part B: 2x2 Causal Counterfactual Dissection (gain/saturation vs anisotropy/cross-axis)
    W_s3 = replayed["S3_rpe_centered"]["W"]
    W_s4 = replayed["S4_rpe_homeostatic"]["W"]
    kp_s3 = max(1e-6, replayed["S3_rpe_centered"]["kp_eff_restoring"])
    kp_s4 = replayed["S4_rpe_homeostatic"]["kp_eff_restoring"]
    cf_specs = {
        "S3_raw": W_s3,
        "S3_scaled_to_S4_kp": W_s3 * (kp_s4 / kp_s3),
        "S3_symmetrized_same_kp": _symmetrized_w(kp_s3),
        "S4_raw": W_s4,
        "S4_symmetrized_same_kp": _symmetrized_w(kp_s4),
    }
    counterfactual_2x2 = {}
    for cname, W_c in cf_specs.items():
        eps = [_run_eval_custom_kv(runner, p0=p0, mode="plastic_W", W=W_c, k_v=K_V_DECODER, n_intervals=n_eval_intervals) for p0 in starts]
        counterfactual_2x2[cname] = _summarize_arm_eval(eps, extra={"kp_eff_restoring": _kp_eff_from_w(W_c, "case2")})
        print(
            f"CF {cname}: acq={counterfactual_2x2[cname]['acquisition_rate']:.2f} "
            f"sust={counterfactual_2x2[cname]['sustained_fixation_rate']:.2f} "
            f"occ={counterfactual_2x2[cname]['mean_occupancy']:.3f}",
            flush=True,
        )

    # Part C1: Eval-time k_v decoder damping ablation
    kv_ablation: dict[str, Any] = {}
    for kv_val in ([0.0, 1.2] if args.smoke else [0.0, 0.3, 0.6, 1.2]):
        kv_key = f"kv_{kv_val:.1f}"
        kv_ablation[kv_key] = {}
        for aname, mode, W_a in (
            ("P1", "P1", None),
            ("S4_raw", "plastic_W", W_s4),
            ("S3_raw", "plastic_W", W_s3),
            ("S5_raw", "plastic_W", replayed["S5_fast_stdp_20ms"]["W"]),
        ):
            eps = [_run_eval_custom_kv(runner, p0=p0, mode=mode, W=W_a, k_v=kv_val, n_intervals=n_eval_intervals) for p0 in starts]
            kv_ablation[kv_key][aname] = _summarize_arm_eval(eps)
            print(
                f"k_v={kv_val:.1f} {aname}: acq={kv_ablation[kv_key][aname]['acquisition_rate']:.2f} "
                f"sust={kv_ablation[kv_key][aname]['sustained_fixation_rate']:.2f} "
                f"occ={kv_ablation[kv_key][aname]['mean_occupancy']:.3f}",
                flush=True,
            )

    # Part C2: Zero-k_v learning (pure plant beta=0.5, k=0.0, k_v=0.0 strictly)
    zero_kv_learning: dict[str, Any] = {}
    for zname, use_vel in (("S4_pos_only_kv0", False), ("S4_neural_vel_kv0", True)):
        tr_z = _train_zero_kv_arm(runner, use_vel_input=use_vel, starts=starts, n_train_episodes=n_train_ep, seed=args.seed + (10 if not use_vel else 11))
        eps_z = [_run_eval_custom_kv(runner, p0=p0, mode="plastic_W", W=tr_z["W"], k_v=0.0, n_intervals=n_eval_intervals, use_vel_input=use_vel) for p0 in starts]
        zero_kv_learning[zname] = _summarize_arm_eval(
            eps_z,
            extra={
                "kp_eff_learned": tr_z["kp_eff_learned"],
                "kd_eff_learned": tr_z["kd_eff_learned"],
                "cap_engagement_fraction": tr_z["cap_engagement_fraction"],
                "train_wall_s": tr_z["train_wall_s"],
            },
        )
        print(
            f"{zname}: kp={tr_z['kp_eff_learned']:.4f} kd={tr_z['kd_eff_learned']:.4f} "
            f"acq={zero_kv_learning[zname]['acquisition_rate']:.2f} sust={zero_kv_learning[zname]['sustained_fixation_rate']:.2f} "
            f"occ={zero_kv_learning[zname]['mean_occupancy']:.3f}",
            flush=True,
        )

    if args.smoke:
        print("DISSECTION_SMOKE_OK", flush=True)
        return

    total_wall_s = time.perf_counter() - t_start
    payload = {
        "schema": "jomission.fixation_boat.stage1_mechanistic_dissection_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "jaxfne_version": "0.5.13",
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "jit_equivalence_check": jit_eq,
        "part_a_existing_trajectory_audit": traj_audit,
        "part_a_policy_decomposition": policy_decomp,
        "part_b_2x2_counterfactual": counterfactual_2x2,
        "part_c1_kv_eval_ablation": kv_ablation,
        "part_c2_zero_kv_learning": zero_kv_learning,
        "total_dissection_gpu_wall_s": float(total_wall_s),
    }
    out_path = ROOT / "results/fixation_boat/stage1_mechanistic_dissection_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_dissection_gpu_wall_s={total_wall_s:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
