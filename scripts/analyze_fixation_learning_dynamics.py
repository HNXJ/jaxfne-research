"""Reconstruct Fixation learning vector field and adjudicate exit-instability hypotheses (seed 2025 ONLY; seed 2026 locked)."""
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

from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _measure_4x8_jacobians,
    _u_vec_8,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    JitLifRunner,
    _build_drive_from_motor,
    _dev_starts_2025,
    _kp_eff_from_w,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402


def _decompose_4x8_weights(W: np.ndarray) -> dict[str, Any]:
    """Exact orthogonal decomposition into common-mode nullspace W_cm and differential control W_diff."""
    W = np.asarray(W, dtype=np.float64)
    # Opponent motor pools: (+x=row 0, -x=row 1) and (+y=row 2, -y=row 3)
    w_cm_x = 0.5 * (W[0:1, :] + W[1:2, :])
    w_cm_y = 0.5 * (W[2:3, :] + W[3:4, :])
    w_diff_x = 0.5 * (W[0:1, :] - W[1:2, :])
    w_diff_y = 0.5 * (W[2:3, :] - W[3:4, :])

    cm_stack = np.vstack([w_cm_x, w_cm_x, w_cm_y, w_cm_y])
    diff_stack = np.vstack([w_diff_x, -w_diff_x, w_diff_y, -w_diff_y])

    norm2_tot = max(float(np.sum(W * W)), 1e-12)
    norm2_pos = max(float(np.sum(W[:, :4] * W[:, :4])), 1e-12)
    norm2_vel = max(float(np.sum(W[:, 4:8] * W[:, 4:8])), 1e-12)

    cm_frac_total = float(np.sum(cm_stack * cm_stack) / norm2_tot)
    cm_frac_pos = float(np.sum(cm_stack[:, :4] * cm_stack[:, :4]) / norm2_pos)
    cm_frac_vel = float(np.sum(cm_stack[:, 4:8] * cm_stack[:, 4:8]) / norm2_vel)

    # Half-space restoring weights: x+ needs W[1,0] (-x <- +px), x- needs W[0,2] (+x <- -px)
    # y+ needs W[3,1] (-y <- +py), y- needs W[2,3] (+y <- -py)
    w_rest = [float(W[1, 0]), float(W[0, 2]), float(W[3, 1]), float(W[2, 3])]
    asym_pos = 0.5 * (abs(W[1, 0] - W[0, 2]) + abs(W[3, 1] - W[2, 3]))
    asym_vel = 0.5 * (abs(W[1, 4] - W[0, 6]) + abs(W[3, 5] - W[2, 7]))

    return {
        "cm_frac_total": cm_frac_total,
        "cm_frac_pos": cm_frac_pos,
        "cm_frac_vel": cm_frac_vel,
        "diff_frac_total": float(np.sum(diff_stack * diff_stack) / norm2_tot),
        "kp_eff_w": _kp_eff_from_w(W[:, :4], "case2"),
        "kd_eff_w": _kp_eff_from_w(W[:, 4:8], "case2"),
        "restoring_halfspace_weights": {
            "W_negx_pospx": w_rest[0],
            "W_posx_negpx": w_rest[1],
            "W_negy_pospy": w_rest[2],
            "W_posy_negpy": w_rest[3],
        },
        "n_restoring_pinned_zero": int(sum(1 for val in w_rest if val <= 1e-6)),
        "opponent_asym_pos": float(asym_pos),
        "opponent_asym_vel": float(asym_vel),
    }


def _analyze_all_sealed_arms(
    tsf_data: dict[str, Any],
    auto_data: dict[str, Any],
) -> dict[str, Any]:
    """Zero-sim forensics across all 15 sealed seed-2025 4x8 arms (9 factorial + 6 autonomous-damping)."""
    all_arms: dict[str, dict[str, Any]] = {}
    for k, v in tsf_data["factorial_3x3_arms"].items():
        all_arms[f"tsf::{k}"] = v
    for k, v in auto_data["part2_autonomous_damping_kv0_arms"].items():
        all_arms[f"auto::{k}"] = v

    stable_entered = 0
    stable_stay = 0
    stable_exit = 0
    deltas_while_stable_kp: list[float] = []
    deltas_while_stable_kd: list[float] = []
    deltas_all_kp: list[float] = []
    deltas_all_kd: list[float] = []

    per_arm_summary: dict[str, Any] = {}
    for arm_name, arm in all_arms.items():
        snaps = arm["snapshots"]
        w_decomp = _decompose_4x8_weights(np.asarray(arm["W"], dtype=np.float64))

        dkp_list: list[float] = []
        dkd_list: list[float] = []
        axis_k_gaps: list[float] = []
        single_axis_exits = 0
        for s0, s1 in zip(snaps, snaps[1:]):
            dkp = float(s1["kp_iso"] - s0["kp_iso"])
            dkd = float(s1["kd_iso"] - s0["kd_iso"])
            dkp_list.append(dkp)
            dkd_list.append(dkd)
            deltas_all_kp.append(dkp)
            deltas_all_kd.append(dkd)

            k1 = np.asarray(s1["K"], dtype=np.float64)
            axis_k_gaps.append(abs(float(k1[0, 0] - k1[1, 1])))

            is_st0 = float(s0["max_real_eig_kv0"]) < -1e-6
            is_st1 = float(s1["max_real_eig_kv0"]) < -1e-6
            if is_st0:
                stable_entered += 1
                deltas_while_stable_kp.append(dkp)
                deltas_while_stable_kd.append(dkd)
                if is_st1:
                    stable_stay += 1
                else:
                    stable_exit += 1
                    if float(k1[0, 0]) * float(k1[1, 1]) <= 0.0:
                        single_axis_exits += 1

        mu_kp = float(np.mean(dkp_list))
        sd_kp = float(np.std(dkp_list))
        mu_kd = float(np.mean(dkd_list))
        sd_kd = float(np.std(dkd_list))
        per_arm_summary[arm_name] = {
            "final_kp_iso": float(arm["final_jacobian"]["kp_iso"]),
            "final_kd_iso": float(arm["final_jacobian"]["kd_iso"]),
            "final_max_eig": float(arm["final_jacobian"]["max_real_eig_kv0"]),
            "peclet_kp_20ep": float(abs(mu_kp) / max(sd_kp, 1e-12)),
            "peclet_kd_20ep": float(abs(mu_kd) / max(sd_kd, 1e-12)),
            "mean_dkp_20ep": mu_kp,
            "sd_dkp_20ep": sd_kp,
            "mean_dkd_20ep": mu_kd,
            "sd_dkd_20ep": sd_kd,
            "max_axis_K_gap": float(max(axis_k_gaps)) if axis_k_gaps else 0.0,
            "single_axis_exits": single_axis_exits,
            **w_decomp,
        }

    return {
        "n_arms_analyzed": len(all_arms),
        "stability_transitions_20ep": {
            "stable_checkpoints_with_next": stable_entered,
            "stayed_stable": stable_stay,
            "exited_stability": stable_exit,
            "exit_fraction": float(stable_exit / max(1, stable_entered)),
            "mean_dkp_given_stable": float(np.mean(deltas_while_stable_kp)) if deltas_while_stable_kp else 0.0,
            "mean_dkd_given_stable": float(np.mean(deltas_while_stable_kd)) if deltas_while_stable_kd else 0.0,
        },
        "aggregate_common_mode_fractions": {
            "mean_cm_frac_total": float(np.mean([v["cm_frac_total"] for v in per_arm_summary.values()])),
            "mean_cm_frac_pos": float(np.mean([v["cm_frac_pos"] for v in per_arm_summary.values()])),
            "mean_cm_frac_vel": float(np.mean([v["cm_frac_vel"] for v in per_arm_summary.values()])),
            "mean_opponent_asym_pos": float(np.mean([v["opponent_asym_pos"] for v in per_arm_summary.values()])),
            "mean_opponent_asym_vel": float(np.mean([v["opponent_asym_vel"] for v in per_arm_summary.values()])),
            "total_restoring_weights_pinned_zero": int(sum(v["n_restoring_pinned_zero"] for v in per_arm_summary.values())),
        },
        "per_arm": per_arm_summary,
    }


def _replay_episode_wise(
    runner: JitLifRunner,
    *,
    arm_label: str,
    reward_mode: str,  # "lyap_av0p15" | "lyap_av1p0"
    tau_e_s: float,
    starts: list[np.ndarray],
    n_train_episodes: int,
    seed: int,
    sealed_W: np.ndarray | None,
    probe_jac_eps: set[int],
) -> dict[str, Any]:
    """Deterministic episode-by-episode replay recording theta_n, delta_theta_n, and symmetry breaking."""
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    w_norm_target = 1.60
    delay_steps = 3
    alpha_e = DT_S / tau_e_s
    eta = 4.50
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    av = 1.0 if reward_mode == "lyap_av1p0" else 0.15

    ep_records: list[dict[str, Any]] = []
    d0 = _decompose_4x8_weights(W)
    ep_records.append({"episode": 0, "rpe_std": 0.0, "update_norm_fro": 0.0, **d0})
    jac_probes: list[dict[str, Any]] = []

    for ep in range(1, n_train_episodes + 1):
        p0 = starts[(ep - 1) % len(starts)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        W_start = W.copy()
        mods: list[float] = []

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, 0.85, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_from_motor(motor_amps, p_np, True)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))

            p_next = np.asarray(p_c, dtype=np.float64)
            v_next = np.asarray(v_c, dtype=np.float64)
            u_hist.pop(0)
            u_hist.append(_u_vec_8(p_next, v_next, available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask

            v_lyap_now = 0.5 * float(np.dot(p_next, p_next)) + 0.5 * av * float(np.dot(v_next, v_next))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar
            mods.append(mod)

            W = np.clip(W + eta * DT_S * mod * elig, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W, axis=1, keepdims=True)
            W = W * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        d_ep = _decompose_4x8_weights(W)
        ep_records.append({
            "episode": ep,
            "rpe_std": float(np.std(mods)),
            "update_norm_fro": float(np.linalg.norm(W - W_start)),
            **d_ep,
        })
        if ep in probe_jac_eps:
            jac = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            jac_probes.append({"episode": ep, **jac})

    parity_err = float(np.max(np.abs(W - sealed_W))) if sealed_W is not None else 0.0
    if sealed_W is not None and parity_err > 1e-6:
        raise RuntimeError(f"Replay parity mismatch on {arm_label}: max_abs_diff={parity_err}")

    kps = np.array([r["kp_eff_w"] for r in ep_records], dtype=np.float64)
    kds = np.array([r["kd_eff_w"] for r in ep_records], dtype=np.float64)
    dkps = np.diff(kps)
    dkds = np.diff(kds)
    lag1_kp = float(np.corrcoef(dkps[:-1], dkps[1:])[0, 1]) if len(dkps) > 2 else 0.0
    lag1_kd = float(np.corrcoef(dkds[:-1], dkds[1:])[0, 1]) if len(dkds) > 2 else 0.0

    # Detect first episode where any restoring half-space weight hits absorbing zero (<= 1e-6)
    first_zero_ep: dict[str, int | None] = {}
    for wkey in ("W_negx_pospx", "W_posx_negpx", "W_negy_pospy", "W_posy_negpy"):
        hit = next((r["episode"] for r in ep_records if r["restoring_halfspace_weights"][wkey] <= 1e-6), None)
        first_zero_ep[wkey] = hit

    return {
        "arm_label": arm_label,
        "replay_parity_max_abs_diff": parity_err,
        "episode_vector_field_summary": {
            "n_steps": len(dkps),
            "mean_dkp": float(np.mean(dkps)),
            "sd_dkp": float(np.std(dkps)),
            "peclet_kp": float(abs(np.mean(dkps)) / max(float(np.std(dkps)), 1e-12)),
            "lag1_autocorr_dkp": lag1_kp,
            "mean_dkd": float(np.mean(dkds)),
            "sd_dkd": float(np.std(dkds)),
            "peclet_kd": float(abs(np.mean(dkds)) / max(float(np.std(dkds)), 1e-12)),
            "lag1_autocorr_dkd": lag1_kd,
            "late_ep_update_norm_mean_80_120": float(np.mean([r["update_norm_fro"] for r in ep_records[80:]])),
            "first_absorbing_zero_episode": first_zero_ep,
        },
        "jacobian_exit_window_probes": jac_probes,
        "episode_records": ep_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    tsf_data = json.loads((ROOT / "results/fixation_boat/stage1_timescale_factorial_2025.json").read_text(encoding="utf-8"))
    auto_data = json.loads((ROOT / "results/fixation_boat/stage1_autonomous_damping_study_2025.json").read_text(encoding="utf-8"))

    part_a = _analyze_all_sealed_arms(tsf_data, auto_data)
    print(
        f"Part A (15 sealed arms): stable_transitions={part_a['stability_transitions_20ep']['stable_checkpoints_with_next']}, "
        f"exited={part_a['stability_transitions_20ep']['exited_stability']}, "
        f"mean_cm_frac_total={part_a['aggregate_common_mode_fractions']['mean_cm_frac_total']:.3f}",
        flush=True,
    )

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    n_ep = 5 if args.smoke else 120
    starts = _dev_starts_2025(n_starts=20, radius=5.0)
    probe_eps = {2, 5} if args.smoke else {100, 105, 110, 115, 120}

    w_lyap_0p8 = None if args.smoke else np.asarray(tsf_data["factorial_3x3_arms"]["lyap_av0p15__tau_0p8"]["W"], dtype=np.float64)
    w_a5 = None if args.smoke else np.asarray(auto_data["part2_autonomous_damping_kv0_arms"]["A5_H1_H2_H3_combined"]["W"], dtype=np.float64)

    rep_lyap_0p8 = _replay_episode_wise(
        runner,
        arm_label="lyap_av0p15__tau_0p8",
        reward_mode="lyap_av0p15",
        tau_e_s=0.80,
        starts=starts,
        n_train_episodes=n_ep,
        seed=args.seed + 35,
        sealed_W=w_lyap_0p8,
        probe_jac_eps=probe_eps,
    )
    rep_a5 = _replay_episode_wise(
        runner,
        arm_label="A5_H1_H2_H3_combined",
        reward_mode="lyap_av1p0",
        tau_e_s=0.40,
        starts=starts,
        n_train_episodes=n_ep,
        seed=args.seed + 25,
        sealed_W=w_a5,
        probe_jac_eps=probe_eps,
    )
    print(
        f"Part B replay parity: lyap_av0p15_0p8={rep_lyap_0p8['replay_parity_max_abs_diff']:.2e}, "
        f"A5={rep_a5['replay_parity_max_abs_diff']:.2e}",
        flush=True,
    )
    if args.smoke:
        print("LEARNING_DYNAMICS_FORENSICS_SMOKE_OK", flush=True)
        return

    import os as _os
    _jaxfne_dir = _os.environ.get("JAXFNE_REPO")
    jaxfne_sha = (
        subprocess.run(["git", "-C", _jaxfne_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        if _jaxfne_dir
        else "installed_wheel"
    ) or "installed_wheel"
    jomission_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    payload = {
        "schema": "jomission.fixation_boat.stage1_learning_dynamics_forensics_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "jaxfne_version": "0.5.13",
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "jit_equivalence_check": jit_eq,
        "part_a_all_15_sealed_arms": part_a,
        "part_b_episode_wise_replays": {
            "lyap_av0p15__tau_0p8": rep_lyap_0p8,
            "A5_H1_H2_H3_combined": rep_a5,
        },
        "total_gpu_wall_s": float(time.perf_counter() - t0),
    }
    out_path = ROOT / "results/fixation_boat/stage1_learning_dynamics_forensics_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_gpu_wall_s={payload['total_gpu_wall_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
