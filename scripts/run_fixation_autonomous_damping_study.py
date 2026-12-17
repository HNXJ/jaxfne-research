"""Fixation isolated S3 curl/anisotropy counterfactuals and autonomous restoring-dissipative control (seed 2025 ONLY; seed 2026 strictly locked)."""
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
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    K_V_DECODER,
    MOTOR_POOLS,
    N,
    JitLifRunner,
    _build_drive_from_motor,
    _decode_opponent_mean,
    _dev_starts_2025,
    _encode_u,
    _kp_eff_from_w,
    _motor_rates,
    _summarize_arm_eval,
    _u_of,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import (  # noqa: E402
    _analyze_spiking_policy,
    _guard_seed,
    _quadrant_label,
    _run_eval_custom_kv,
    _symmetrized_w,
)

# 4x4 indexing: motor rows {0:+x, 1:-x, 2:+y, 3:-y}; sensory cols {0:px+, 1:py+, 2:px-, 3:py-}
_SAME_AXIS_MASK_4X4 = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
], dtype=np.float64)

# 4x8 axis-segregated push-pull mask: x-motor {0,1} <- {px+, px-, vx+, vx-}; y-motor {2,3} <- {py+, py-, vy+, vy-}
_AXIS_SEGREGATED_MASK_4X8 = np.array([
    [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
], dtype=np.float64)


def _isolate_cross_axis_zeroed(W: np.ndarray) -> np.ndarray:
    """Zero ONLY the 8 cross-axis synapses (x<->y), keeping x/y diagonal weights, anisotropy & sign asymmetry intact."""
    return (np.asarray(W, dtype=np.float64) * _SAME_AXIS_MASK_4X4).copy()


def _isolate_anisotropy_removed_only(W: np.ndarray) -> np.ndarray:
    """Equalize x/y same-axis restoring and anti-restoring weights while preserving all 8 cross-axis synapses untouched."""
    out = np.asarray(W, dtype=np.float64).copy()
    rest_mean = float(np.mean([out[1, 0], out[0, 2], out[3, 1], out[2, 3]]))
    anti_mean = float(np.mean([out[0, 0], out[1, 2], out[2, 1], out[3, 3]]))
    out[1, 0] = out[0, 2] = out[3, 1] = out[2, 3] = rest_mean
    out[0, 0] = out[1, 2] = out[2, 1] = out[3, 3] = anti_mean
    return out


def _measure_circulatory_energy_budget(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    quad_stats: dict[str, Any],
    starts: list[np.ndarray],
    k_v: float = K_V_DECODER,
    n_intervals: int = 500,
) -> dict[str, float]:
    """Evaluate trajectory-level dissipative (-v^T B v) and circulatory (-v^T K_a x) energy rates."""
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    b_damp = BETA + k_v
    ka_by_q = {}
    for qname, qd in quad_stats.items():
        # K_jacobian is dF/dp, so restoring matrix K = -dF/dp and antisymmetric curl part K_a = (K - K^T)/2
        k_mat = -np.asarray(qd["K_jacobian"], dtype=np.float64)
        ka_by_q[qname] = 0.5 * (k_mat - k_mat.T)

    diss_powers: list[float] = []
    circ_powers: list[float] = []
    circ_inject_count = 0
    net_growth_count = 0
    total_steps = 0

    for p0 in starts[:min(8, len(starts))]:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        for _ in range(min(250, n_intervals)):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            u = _encode_u(p_np, case="case2", available=True)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, True)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0 - k_v * float(v_np[0])
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0 - k_v * float(v_np[1])
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)

            ka = ka_by_q[_quadrant_label(p_np)]
            p_diss = -b_damp * float(np.dot(v_np, v_np))
            p_circ = -float(v_np @ ka @ p_np)
            diss_powers.append(p_diss)
            circ_powers.append(p_circ)
            if p_circ > 0.0:
                circ_inject_count += 1
            if p_circ + p_diss > 0.0:
                net_growth_count += 1
            total_steps += 1

            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_clamped = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_clamped = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_clamped[a_i] <= -10.0 and v_clamped[a_i] < 0.0) or (p_clamped[a_i] >= 10.0 and v_clamped[a_i] > 0.0):
                    v_clamped[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_clamped), v=jnp.asarray(v_clamped))

    return {
        "mean_dissipative_power": float(np.mean(diss_powers)),
        "mean_circulatory_power": float(np.mean(circ_powers)),
        "frac_circulatory_injection": float(circ_inject_count / max(1, total_steps)),
        "frac_net_energy_growth": float(net_growth_count / max(1, total_steps)),
    }


def _u_vec_8(p_np: np.ndarray, v_np: np.ndarray, available: bool = True) -> np.ndarray:
    up = _encode_u(p_np, case="case2", available=available)
    if not available:
        return np.concatenate([up, np.zeros(4, dtype=np.float64)])
    uv = np.array([_u_of(v_np[0]), _u_of(v_np[1]), _u_of(-v_np[0]), _u_of(-v_np[1])], dtype=np.float64)
    return np.concatenate([up, uv])


def _measure_4x8_jacobians(
    runner: JitLifRunner,
    W: np.ndarray,
    *,
    beta: float = BETA,
    k_v: float = 0.0,
) -> dict[str, Any]:
    """Extract 2x2 position Jacobian K = -da/dp and 2x2 velocity Jacobian D = -da/dv around origin."""
    def _force_pv(p_xy: tuple[float, float], v_xy: tuple[float, float]) -> np.ndarray:
        p_np = np.array([p_xy[0], p_xy[1]], dtype=np.float64)
        v_np = np.array([v_xy[0], v_xy[1]], dtype=np.float64)
        u = _u_vec_8(p_np, v_np, available=True)
        motor_amps = CALIBRATED_G_D * (W @ u)
        drive = _build_drive_from_motor(motor_amps, p_np, True)
        state = None
        forces = []
        for it in range(8):
            spk, state = runner.step_interval(drive, state)
            if it >= 2:
                rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                ax = F0_DECODER * (rates[0] - rates[1]) / 60.0 - k_v * float(v_np[0])
                ay = F0_DECODER * (rates[2] - rates[3]) / 60.0 - k_v * float(v_np[1])
                forces.append(np.clip(np.array([ax, ay], dtype=np.float64), -6.0, 6.0))
        return np.mean(forces, axis=0)

    probe = 2.0
    f_px_p = _force_pv((probe, 0.0), (0.0, 0.0))
    f_px_m = _force_pv((-probe, 0.0), (0.0, 0.0))
    f_py_p = _force_pv((0.0, probe), (0.0, 0.0))
    f_py_m = _force_pv((0.0, -probe), (0.0, 0.0))
    K_mat = -np.column_stack([(f_px_p - f_px_m) / (2.0 * probe), (f_py_p - f_py_m) / (2.0 * probe)])

    f_vx_p = _force_pv((0.0, 0.0), (probe, 0.0))
    f_vx_m = _force_pv((0.0, 0.0), (-probe, 0.0))
    f_vy_p = _force_pv((0.0, 0.0), (0.0, probe))
    f_vy_m = _force_pv((0.0, 0.0), (0.0, -probe))
    D_mat = -np.column_stack([(f_vx_p - f_vx_m) / (2.0 * probe), (f_vy_p - f_vy_m) / (2.0 * probe)])

    Ks = 0.5 * (K_mat + K_mat.T)
    Ka = 0.5 * (K_mat - K_mat.T)
    Ds = 0.5 * (D_mat + D_mat.T)
    Da = 0.5 * (D_mat - D_mat.T)

    A4 = np.block([
        [np.zeros((2, 2)), np.eye(2)],
        [-K_mat, -(beta * np.eye(2) + D_mat)],
    ])
    eigs = np.linalg.eigvals(A4)
    return {
        "K": K_mat.tolist(),
        "K_s": Ks.tolist(),
        "K_a": Ka.tolist(),
        "kp_iso": float(0.5 * np.trace(Ks)),
        "curl_K": float(abs(Ka[1, 0])),
        "D": D_mat.tolist(),
        "D_s": Ds.tolist(),
        "D_a": Da.tolist(),
        "kd_iso": float(0.5 * np.trace(Ds)),
        "curl_D": float(abs(Da[1, 0])),
        "max_real_eig_kv0": float(np.max(np.real(eigs))),
        "kp_eff_w": _kp_eff_from_w(W[:, :4], "case2"),
        "kd_eff_w": _kp_eff_from_w(W[:, 4:8], "case2"),
    }


def _train_autonomous_4x8_arm(
    runner: JitLifRunner,
    *,
    name: str,
    reward_mode: str,  # "r_prog" | "lyap_settling"
    decorr_v0: bool,
    axis_segregated: bool,
    starts: list[np.ndarray],
    n_train_episodes: int,
    snapshot_eps: set[int],
    seed: int,
    alpha_v: float = 1.0,
) -> dict[str, Any]:
    """Train 4x8 spiking policy at k_v = 0.0 strictly while logging K(t), D(t), and corr(p, v)."""
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8 if axis_segregated else np.ones((4, 8), dtype=np.float64)
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    w_norm_target = 1.60
    delay_steps = 3
    alpha_e = DT_S / 0.40
    eta = 4.50
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    cap_checks = 0
    cap_engaged = 0

    snapshots: list[dict[str, Any]] = []
    if 0 in snapshot_eps:
        jac0 = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
        snapshots.append({"episode": 0, **jac0})

    p_traj_samples: list[np.ndarray] = []
    v_traj_samples: list[np.ndarray] = []

    t0 = time.perf_counter()
    for ep in range(1, n_train_episodes + 1):
        p0 = starts[(ep - 1) % len(starts)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32) if decorr_v0 else np.zeros(2, dtype=np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)

        prev_r = float(math.hypot(float(p0[0]), float(p0[1])))
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * alpha_v * float(np.dot(v0, v0))

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            p_traj_samples.append(p_np.copy())
            v_traj_samples.append(v_np.copy())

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

            p_next = np.asarray(p_clamped, dtype=np.float64)
            v_next = np.asarray(v_clamped, dtype=np.float64)
            r_now = float(math.hypot(float(p_next[0]), float(p_next[1])))
            v_lyap_now = 0.5 * float(np.dot(p_next, p_next)) + 0.5 * alpha_v * float(np.dot(v_next, v_next))

            u_hist.pop(0)
            u_hist.append(_u_vec_8(p_next, v_next, available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask

            if reward_mode == "r_prog":
                raw_rew = (prev_r - r_now) / DT_S
            elif reward_mode == "lyap_settling":
                raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            else:
                raise ValueError(reward_mode)

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar
            W = np.clip(W + eta * DT_S * mod * elig, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W, axis=1, keepdims=True)
            cap_checks += 4
            cap_engaged += int(np.sum(row_norms > w_norm_target))
            W = W * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))

            prev_r = r_now
            prev_v_lyap = v_lyap_now

        if ep in snapshot_eps:
            jac = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            snapshots.append({"episode": ep, **jac})
            print(
                f"  [{name}] ep={ep}: kp_iso={jac['kp_iso']:+.3f} kd_iso={jac['kd_iso']:+.3f} "
                f"curl_K={jac['curl_K']:.3f} max_eig={jac['max_real_eig_kv0']:+.3f}",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    p_arr = np.asarray(p_traj_samples, dtype=np.float64)
    v_arr = np.asarray(v_traj_samples, dtype=np.float64)
    corr_x = float(np.corrcoef(p_arr[:, 0], v_arr[:, 0])[0, 1])
    corr_y = float(np.corrcoef(p_arr[:, 1], v_arr[:, 1])[0, 1])

    return {
        "W": W,
        "snapshots": snapshots,
        "final_jacobian": snapshots[-1],
        "train_corr_pv_x": corr_x,
        "train_corr_pv_y": corr_y,
        "train_corr_pv_mean": 0.5 * (corr_x + corr_y),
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
    diss_path = ROOT / "results/fixation_boat/stage1_mechanistic_dissection_2025.json"
    diss_data = json.loads(diss_path.read_text(encoding="utf-8"))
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
    snapshot_eps = {0, 2, 5} if args.smoke else {0, 20, 40, 60, 80, 100, 120}
    starts = _dev_starts_2025(n_starts=n_starts, radius=5.0)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    # Part 1: Isolated S3 curl vs anisotropy counterfactuals + circulatory energy budget
    W_s3 = np.asarray(diss_data["part_a_policy_decomposition"]["S3_rpe_centered"]["W"], dtype=np.float64)
    W_s4 = np.asarray(diss_data["part_a_policy_decomposition"]["S4_rpe_homeostatic"]["W"], dtype=np.float64)
    kp_s3 = max(1e-6, _kp_eff_from_w(W_s3, "case2"))
    kp_s4 = _kp_eff_from_w(W_s4, "case2")
    W_s3_cross0 = _isolate_cross_axis_zeroed(W_s3)
    kp_cross0 = max(1e-6, _kp_eff_from_w(W_s3_cross0, "case2"))

    part1_specs = {
        "S3_raw": W_s3,
        "S3_cross_axis_zeroed": W_s3_cross0,
        "S3_anisotropy_removed_only": _isolate_anisotropy_removed_only(W_s3),
        "S3_cross_axis_zeroed_gain_matched": W_s3_cross0 * (kp_s4 / kp_cross0),
        "S3_isotropic_sym": _symmetrized_w(kp_s3),
        "S4_raw": W_s4,
    }
    part1_results: dict[str, Any] = {}
    for cname, W_c in part1_specs.items():
        decomp = _analyze_spiking_policy(runner, W=W_c, starts=starts, n_eval_intervals=n_eval_intervals)
        ebudget = _measure_circulatory_energy_budget(
            runner, W=W_c, quad_stats=decomp["quadrant_jacobians"], starts=starts, k_v=K_V_DECODER, n_intervals=n_eval_intervals
        )
        eps = [_run_eval_custom_kv(runner, p0=p0, mode="plastic_W", W=W_c, k_v=K_V_DECODER, n_intervals=n_eval_intervals) for p0 in starts]
        part1_results[cname] = _summarize_arm_eval(
            eps,
            extra={
                "kp_eff_restoring": decomp["kp_eff_restoring"],
                "mean_k_iso": decomp["mean_k_iso"],
                "mean_anisotropy": decomp["mean_anisotropy"],
                "mean_abs_curl": decomp["mean_abs_curl"],
                "worst_quadrant_max_real_eig": decomp["worst_quadrant_max_real_eig"],
                "actuator_clip_fraction": decomp["actuator_clip_fraction"],
                "motor_high_rate_gt100Hz_fraction": decomp["motor_high_rate_gt100Hz_fraction"],
                "energy_budget": ebudget,
            },
        )
        print(
            f"Part1 {cname}: sust={part1_results[cname]['sustained_fixation_rate']:.2f} "
            f"aniso={decomp['mean_anisotropy']:.3f} curl={decomp['mean_abs_curl']:.3f} "
            f"circ_inj={ebudget['frac_circulatory_injection']:.3f} clip={decomp['actuator_clip_fraction']:.3f}",
            flush=True,
        )

    # Part 2: Autonomous Restoring-Dissipative Control at k_v = 0.0 strictly (H1, H2, H3)
    arm_configs = [
        ("A0_baseline_rprog_unconstrained", "r_prog", False, False, 20),
        ("A1_H1_lyap_modulator", "lyap_settling", False, False, 21),
        ("A2_H2_decorr_starts", "r_prog", True, False, 22),
        ("A3_H1_H2_lyap_decorr", "lyap_settling", True, False, 23),
        ("A4_H1_H3_lyap_axis_segregated", "lyap_settling", False, True, 24),
        ("A5_H1_H2_H3_combined", "lyap_settling", True, True, 25),
    ]
    part2_results: dict[str, Any] = {}
    for aname, rew_mode, dec_v0, ax_seg, soff in arm_configs:
        print(f"Training {aname} (k_v=0.0 strictly)...", flush=True)
        tr = _train_autonomous_4x8_arm(
            runner,
            name=aname,
            reward_mode=rew_mode,
            decorr_v0=dec_v0,
            axis_segregated=ax_seg,
            starts=starts,
            n_train_episodes=n_train_ep,
            snapshot_eps=snapshot_eps,
            seed=args.seed + soff,
        )
        eps = [
            _run_eval_custom_kv(runner, p0=p0, mode="plastic_W", W=tr["W"], k_v=0.0, n_intervals=n_eval_intervals, use_vel_input=True)
            for p0 in starts
        ]
        part2_results[aname] = _summarize_arm_eval(
            eps,
            extra={
                "reward_mode": rew_mode,
                "decorr_v0": dec_v0,
                "axis_segregated": ax_seg,
                "W": tr["W"].tolist(),
                "snapshots": tr["snapshots"],
                "final_jacobian": tr["final_jacobian"],
                "train_corr_pv_x": tr["train_corr_pv_x"],
                "train_corr_pv_y": tr["train_corr_pv_y"],
                "train_corr_pv_mean": tr["train_corr_pv_mean"],
                "cap_engagement_fraction": tr["cap_engagement_fraction"],
                "train_wall_s": tr["train_wall_s"],
            },
        )
        fj = tr["final_jacobian"]
        print(
            f"Eval {aname} (k_v=0.0): kp={fj['kp_iso']:+.3f} kd={fj['kd_iso']:+.3f} "
            f"curl_K={fj['curl_K']:.3f} eig={fj['max_real_eig_kv0']:+.3f} "
            f"acq={part2_results[aname]['acquisition_rate']:.2f} sust={part2_results[aname]['sustained_fixation_rate']:.2f} "
            f"occ={part2_results[aname]['mean_occupancy']:.3f}",
            flush=True,
        )

    if args.smoke:
        print("AUTONOMOUS_DAMPING_SMOKE_OK", flush=True)
        return

    total_wall_s = time.perf_counter() - t_start
    payload = {
        "schema": "jomission.fixation_boat.stage1_autonomous_damping_study_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "k_v_autonomous_learning_and_eval": 0.0,
        "plant_beta": BETA,
        "plant_k": 0.0,
        "jaxfne_version": "0.5.13",
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "jit_equivalence_check": jit_eq,
        "part1_isolated_s3_counterfactuals": part1_results,
        "part2_autonomous_damping_kv0_arms": part2_results,
        "total_gpu_wall_s": float(total_wall_s),
    }
    out_path = ROOT / "results/fixation_boat/stage1_autonomous_damping_study_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_gpu_wall_s={total_wall_s:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
