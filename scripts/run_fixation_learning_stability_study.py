"""Pre-sealed controlled Fixation learning-stability interventions L0-L4 at k_v=0.0 (seed 2025 ONLY; seed 2026 locked)."""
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
from analyze_fixation_learning_dynamics import _decompose_4x8_weights  # noqa: E402
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    JitLifRunner,
    _build_drive_from_motor,
    _dev_starts_2025,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import _eval_spiking_arm_with_J  # noqa: E402


def _cd_decomposition(W: np.ndarray) -> dict[str, Any]:
    """Compute opponent-pair (c, d) coordinates and exact excess common-mode energy."""
    W = np.asarray(W, dtype=np.float64)
    # Active same-axis columns: x -> {0,2,4,6}, y -> {1,3,5,7}
    x_cols = [0, 2, 4, 6]
    y_cols = [1, 3, 5, 7]
    wp = np.concatenate([W[0, x_cols], W[2, y_cols]])
    wm = np.concatenate([W[1, x_cols], W[3, y_cols]])
    c = 0.5 * (wp + wm)
    d = 0.5 * (wp - wm)
    e_cm = float(np.sum(c * c))
    e_d = float(np.sum(d * d))
    e_tot = max(e_cm + e_d, 1e-12)
    excess_cm = float(np.sum(wp * wm) / e_tot)  # 2*wp*wm / (wp^2 + wm^2) = wp*wm / (c^2 + d^2)
    return {
        "c_vec": c,
        "d_vec": d,
        "cm_frac_total": float(e_cm / e_tot),
        "excess_cm_frac": excess_cm,
        "mean_c": float(np.mean(c)),
        "mean_abs_d": float(np.mean(np.abs(d))),
        "kd_eff_w": _decompose_4x8_weights(W)["kd_eff_w"],
        "kp_eff_w": _decompose_4x8_weights(W)["kp_eff_w"],
    }


def _project_opponent_paired_update(delta_w: np.ndarray) -> np.ndarray:
    """Project raw 4x8 update onto differential opponent subspace (Delta c = 0, Delta d = (dW+ - dW-)/2)."""
    out = np.zeros_like(delta_w)
    dx = 0.5 * (delta_w[0, :] - delta_w[1, :])
    dy = 0.5 * (delta_w[2, :] - delta_w[3, :])
    out[0, :] = dx
    out[1, :] = -dx
    out[2, :] = dy
    out[3, :] = -dy
    return out * _AXIS_SEGREGATED_MASK_4X8


def _run_l_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    opp_paired: bool,
    anneal_eta: bool,
    anneal_xi: bool,
    starts: list[np.ndarray],
    n_train_episodes: int,
    probe_eps: set[int],
    seed: int,
    sealed_l0_W: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    w_norm_target = 1.60
    delay_steps = 3
    tau_e_s = 0.80
    alpha_e = DT_S / tau_e_s
    eta0 = 4.50
    sigma_xi0 = 0.85
    av = 0.15
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    s_ema = 0.0
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    active_mask = mask > 0.5  # 16 active synapses
    ep_records: list[dict[str, Any]] = []
    jac_probes: list[dict[str, Any]] = []

    cd0 = _cd_decomposition(W)
    ep_records.append({
        "episode": 0,
        "eta_eff": eta0,
        "sigma_xi_eff": sigma_xi0,
        "s_ema": s_ema,
        "update_norm_fro": 0.0,
        "diff_update_norm_fro": 0.0,
        "cm_frac_total": cd0["cm_frac_total"],
        "excess_cm_frac": cd0["excess_cm_frac"],
        "kp_eff_w": cd0["kp_eff_w"],
        "kd_eff_w": cd0["kd_eff_w"],
        "n_pinned_zero": 0,
        "boundary_return_events_ep": 0,
    })
    if 0 in probe_eps:
        jac0 = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
        jac_probes.append({"episode": 0, **jac0})

    prev_pinned_zero = (W <= 1e-6) & active_mask
    clip0_steps = 0
    clip3_steps = 0
    total_syn_steps = 0
    cap_engaged = 0
    cap_checks = 0
    total_boundary_returns = 0

    t0 = time.perf_counter()
    for ep in range(1, n_train_episodes + 1):
        eta_eff = eta0 * (1.0 - 0.85 * s_ema) if anneal_eta else eta0
        sigma_xi_eff = sigma_xi0 * (1.0 - 0.85 * s_ema) if anneal_xi else sigma_xi0

        p0 = starts[(ep - 1) % len(starts)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        W_start = W.copy()
        cd_start = _cd_decomposition(W_start)
        r_ep_hist: list[float] = []

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi_eff, size=4)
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
            r_ep_hist.append(float(math.hypot(float(p_next[0]), float(p_next[1]))))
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

            raw_dw = eta_eff * DT_S * mod * elig * mask
            dw = _project_opponent_paired_update(raw_dw) if opp_paired else raw_dw
            W_pre = W + dw
            clip0_steps += int(np.sum((W_pre <= 0.0) & active_mask))
            clip3_steps += int(np.sum((W_pre >= 3.0) & active_mask))
            total_syn_steps += int(np.sum(active_mask))

            W = np.clip(W_pre, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W, axis=1, keepdims=True)
            cap_checks += 4
            cap_engaged += int(np.sum(row_norms > w_norm_target))
            W = W * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        # Update settling EMA from terminal 50 steps (1.0 s)
        mean_r_end = float(np.mean(r_ep_hist[-50:]))
        s_ep = math.exp(-mean_r_end / 2.5)
        s_ema = 0.85 * s_ema + 0.15 * s_ep

        # Boundary return check: previously <= 1e-6 and now > 1e-3
        ret_events = int(np.sum(prev_pinned_zero & (W > 1e-3) & active_mask))
        total_boundary_returns += ret_events
        prev_pinned_zero = (W <= 1e-6) & active_mask

        cd_ep = _cd_decomposition(W)
        ep_records.append({
            "episode": ep,
            "eta_eff": float(eta_eff),
            "sigma_xi_eff": float(sigma_xi_eff),
            "s_ema": float(s_ema),
            "update_norm_fro": float(np.linalg.norm(W - W_start)),
            "diff_update_norm_fro": float(np.linalg.norm(cd_ep["d_vec"] - cd_start["d_vec"])),
            "cm_frac_total": cd_ep["cm_frac_total"],
            "excess_cm_frac": cd_ep["excess_cm_frac"],
            "kp_eff_w": cd_ep["kp_eff_w"],
            "kd_eff_w": cd_ep["kd_eff_w"],
            "n_pinned_zero": int(np.sum((W <= 1e-6) & active_mask)),
            "boundary_return_events_ep": ret_events,
        })
        if ep in probe_eps:
            jac = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            jac_probes.append({"episode": ep, **jac})

    train_wall_s = time.perf_counter() - t0
    parity_err = float(np.max(np.abs(W - sealed_l0_W))) if sealed_l0_W is not None else None
    if parity_err is not None and parity_err > 1e-6:
        raise RuntimeError(f"L0 parity mismatch vs sealed lyap_av0p15__tau_0p8: {parity_err}")

    # Compute the 7 pre-registered estimands
    probes_post = [j for j in jac_probes if j["episode"] >= 1]
    eigs_post = [float(j["max_real_eig_kv0"]) for j in probes_post]
    stable_flags = [e < -1e-6 for e in eigs_post]
    stability_occupancy = float(np.mean(stable_flags)) if stable_flags else 0.0

    # First enter and first exit
    enter_idx = next((i for i, fl in enumerate(stable_flags) if fl), None)
    if enter_idx is None:
        n_enter = None
        tau_s = None
        dwell_s = 0
    else:
        n_enter = probes_post[enter_idx]["episode"]
        exit_idx = next((i for i in range(enter_idx + 1, len(stable_flags)) if not stable_flags[i]), None)
        tau_s = probes_post[exit_idx]["episode"] if exit_idx is not None else n_train_episodes
        dwell_s = int(tau_s - n_enter)

    late_recs = ep_records[min(80, len(ep_records) - 1):]
    return {
        "arm_name": arm_name,
        "W": W.tolist(),
        "parity_vs_sealed_L0_max_abs_diff": parity_err,
        "train_wall_s": float(train_wall_s),
        "estimands": {
            "stability_occupancy": stability_occupancy,
            "n_enter_S": n_enter,
            "tau_S_first_exit": tau_s,
            "dwell_in_S_episodes": dwell_s,
            "mean_stability_margin": float(np.mean([-e for e in eigs_post])) if eigs_post else 0.0,
            "terminal_stability_margin": float(-eigs_post[-1]) if eigs_post else 0.0,
            "late_diff_update_norm_80_120": float(np.mean([r["diff_update_norm_fro"] for r in late_recs])),
            "late_total_update_norm_80_120": float(np.mean([r["update_norm_fro"] for r in late_recs])),
            "final_cm_frac_total": float(ep_records[-1]["cm_frac_total"]),
            "final_excess_cm_frac": float(ep_records[-1]["excess_cm_frac"]),
            "clip_zero_fraction": float(clip0_steps / max(1, total_syn_steps)),
            "clip_max_fraction": float(clip3_steps / max(1, total_syn_steps)),
            "cap_engagement_fraction": float(cap_engaged / max(1, cap_checks)),
            "total_boundary_return_events": total_boundary_returns,
        },
        "jacobian_probes": jac_probes,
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
    sealed_l0_W = None if args.smoke else np.asarray(tsf_data["factorial_3x3_arms"]["lyap_av0p15__tau_0p8"]["W"], dtype=np.float64)
    protocol_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    import os as _os
    _jaxfne_dir = _os.environ.get("JAXFNE_REPO")
    jaxfne_sha = (
        subprocess.run(["git", "-C", _jaxfne_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        if _jaxfne_dir
        else "installed_wheel"
    ) or "installed_wheel"

    n_starts = 2 if args.smoke else 20
    n_train_ep = 5 if args.smoke else 120
    n_eval_intervals = 150 if args.smoke else 500
    probe_eps = {0, 2, 5} if args.smoke else set(range(0, 121, 5))
    starts_train = _dev_starts_2025(n_starts=20, radius=5.0)
    starts_eval = _dev_starts_2025(n_starts=n_starts, radius=5.0)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    specs = [
        ("L0_baseline_replay", False, False, False, sealed_l0_W),
        ("L1_opponent_paired_plasticity", True, False, False, None),
        ("L2_settling_plasticity_anneal", False, True, False, None),
        ("L3_settling_exploration_anneal", False, False, True, None),
        ("L4_combined_intervention", True, True, True, None),
    ]
    arms_out: dict[str, Any] = {}
    for aname, opp, a_eta, a_xi, s_w in specs:
        print(f"Running {aname} (k_v=0.0 strictly)...", flush=True)
        res = _run_l_arm(
            runner,
            arm_name=aname,
            opp_paired=opp,
            anneal_eta=a_eta,
            anneal_xi=a_xi,
            starts=starts_train,
            n_train_episodes=n_train_ep,
            probe_eps=probe_eps,
            seed=args.seed + 35,
            sealed_l0_W=s_w,
        )
        ev = _eval_spiking_arm_with_J(runner, W=np.asarray(res["W"], dtype=np.float64), starts=starts_eval, n_intervals=n_eval_intervals)
        res["estimands"].update({
            "acquisition_rate": ev["acquisition_rate"],
            "sustained_fixation_rate": ev["sustained_fixation_rate"],
            "mean_occupancy": ev["mean_occupancy"],
            "rmst_10s_s": ev["rmst_10s_s"],
            "normative_J_mean": ev["normative_J_mean"],
        })
        arms_out[aname] = res
        est = res["estimands"]
        print(
            f"  {aname}: occ_S={est['stability_occupancy']:.2f} enter={est['n_enter_S']} exit={est['tau_S_first_exit']} "
            f"cm={est['final_cm_frac_total']:.3f} ex_cm={est['final_excess_cm_frac']:.3f} "
            f"late_dd={est['late_diff_update_norm_80_120']:.3f} J={est['normative_J_mean']:.1f} "
            f"acq={est['acquisition_rate']:.2f} sust={est['sustained_fixation_rate']:.2f}",
            flush=True,
        )

    if args.smoke:
        print("LEARNING_STABILITY_SMOKE_OK", flush=True)
        return

    payload = {
        "schema": "jomission.fixation_boat.stage1_learning_stability_study_2025.v1",
        "protocol_path": "docs/subprojects/plasticity-boat/PROTOCOL_LEARNING_STABILITY_INTERVENTIONS_2026-12-09.md",
        "pre_execution_protocol_git_sha": protocol_sha,
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "k_v_autonomous_learning_and_eval": 0.0,
        "jaxfne_version": "0.5.13",
        "jaxfne_git_sha": jaxfne_sha,
        "jit_equivalence_check": jit_eq,
        "arms": arms_out,
        "total_gpu_wall_s": float(time.perf_counter() - t0),
    }
    out_path = ROOT / "results/fixation_boat/stage1_learning_stability_study_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_gpu_wall_s={payload['total_gpu_wall_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
