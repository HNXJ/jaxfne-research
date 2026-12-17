"""Fixation 3x3 reward-timescale vs eligibility-timescale factorial at k_v = 0.0 strictly (seed 2025 ONLY; seed 2026 locked)."""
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
    ACTIVE_STEPS,
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    MOTOR_POOLS,
    JitLifRunner,
    _build_drive_from_motor,
    _dev_starts_2025,
    _motor_rates,
    _summarize_arm_eval,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402

QX = 1.0
QV = 0.25
QU = 1.0


def _compute_normative_lqr_reference(starts: list[np.ndarray], n_intervals: int) -> dict[str, Any]:
    """Exact CARE solution and trajectory evaluation for J = int (qx||p||^2 + qv||v||^2 + qu||u||^2) dt."""
    kp_star = math.sqrt(QX / QU)
    kd_star = math.sqrt(BETA * BETA + 2.0 * kp_star + QV / QU) - BETA
    a_mat = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [-kp_star, 0.0, -(BETA + kd_star), 0.0],
        [0.0, -kp_star, 0.0, -(BETA + kd_star)],
    ], dtype=np.float64)
    eigs = np.linalg.eigvals(a_mat)
    max_re = float(np.max(np.real(eigs)))
    tau_slow = -1.0 / max_re if max_re < 0.0 else None
    zeta_star = (BETA + kd_star) / (2.0 * math.sqrt(kp_star))

    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    j_vals: list[float] = []
    acq_count = 0
    sust_count = 0
    occ_vals: list[float] = []
    for p0 in starts:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        j_ep = 0.0
        in_fix = 0
        trial_state = "ACQUISITION"
        iti_cnt = 0
        act_cnt = 0
        ever_acq = False
        n_comp = 0
        for _ in range(n_intervals):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            avail = trial_state != "ITI"
            u_cmd = np.clip(-kp_star * p_np - kd_star * v_np, -6.0, 6.0) if avail else np.zeros(2, dtype=np.float64)
            j_ep += (QX * float(np.dot(p_np, p_np)) + QV * float(np.dot(v_np, v_np)) + QU * float(np.dot(u_cmd, u_cmd))) * DT_S
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, u_cmd.astype(np.float32))
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            r_now = float(math.hypot(float(p_c[0]), float(p_c[1])))
            if avail and r_now <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ITI":
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state = "ACQUISITION"
                    iti_cnt = 0
            elif trial_state == "ACQUISITION":
                if r_now <= ACQ_RADIUS:
                    trial_state = "ACTIVE"
                    act_cnt = 0
                    ever_acq = True
            elif trial_state == "ACTIVE":
                if r_now > ACQ_RADIUS:
                    trial_state = "ITI"
                    iti_cnt = 0
                    act_cnt = 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        trial_state = "ITI"
                        iti_cnt = 0
                        act_cnt = 0
                        n_comp += 1
        j_vals.append(j_ep)
        if ever_acq:
            acq_count += 1
        if n_comp >= 1:
            sust_count += 1
        occ_vals.append(in_fix / float(n_intervals))

    return {
        "q_x": QX,
        "q_v": QV,
        "q_u": QU,
        "kp_star": float(kp_star),
        "kd_star": float(kd_star),
        "zeta_star": float(zeta_star),
        "max_real_eig": max_re,
        "tau_slow_s": tau_slow,
        "modal_amp_10s_pct": float(100.0 * math.exp(-10.0 / tau_slow)) if tau_slow else None,
        "normative_J_mean": float(np.mean(j_vals)),
        "acquisition_rate": float(acq_count / len(starts)),
        "sustained_fixation_rate": float(sust_count / len(starts)),
        "mean_occupancy": float(np.mean(occ_vals)),
    }


def _eval_spiking_arm_with_J(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    starts: list[np.ndarray],
    n_intervals: int,
) -> dict[str, Any]:
    """Evaluate 4x8 spiking arm at k_v = 0.0 strictly and compute behavioral metrics + normative J."""
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    eps_list: list[dict[str, Any]] = []
    j_vals: list[float] = []

    for p0 in starts:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        trial_state = "ACQUISITION"
        iti_cnt = 0
        act_cnt = 0
        n_comp = 0
        ever_acq = False
        esc_after = False
        rec_after = False
        first_esc: int | None = None
        in_fix = 0
        errs: list[float] = []
        j_ep = 0.0
        t0 = time.perf_counter()

        for step_idx in range(n_intervals):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            avail = trial_state != "ITI"
            u = _u_vec_8(p_np, v_np, available=avail)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, avail)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0  # k_v = 0.0 strictly
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
            u_np = np.asarray(act, dtype=np.float64)
            j_ep += (QX * float(np.dot(p_np, p_np)) + QV * float(np.dot(v_np, v_np)) + QU * float(np.dot(u_np, u_np))) * DT_S

            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            r_now = float(math.hypot(float(p_c[0]), float(p_c[1])))
            errs.append(r_now)
            if avail and r_now <= ACQ_RADIUS:
                in_fix += 1

            if trial_state == "ITI":
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state = "ACQUISITION"
                    iti_cnt = 0
            elif trial_state == "ACQUISITION":
                if r_now <= ACQ_RADIUS:
                    trial_state = "ACTIVE"
                    act_cnt = 0
                    if esc_after:
                        rec_after = True
                    ever_acq = True
            elif trial_state == "ACTIVE":
                if r_now > ACQ_RADIUS:
                    trial_state = "ITI"
                    iti_cnt = 0
                    act_cnt = 0
                    if not esc_after:
                        esc_after = True
                        first_esc = step_idx + 1
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        trial_state = "ITI"
                        iti_cnt = 0
                        act_cnt = 0
                        n_comp += 1

        wall_s = time.perf_counter() - t0
        if not ever_acq:
            surv_t, surv_ev = 0.0, True
        elif esc_after and first_esc is not None:
            surv_t, surv_ev = float(first_esc) * DT_S, True
        else:
            surv_t, surv_ev = float(n_intervals) * DT_S, False

        j_vals.append(j_ep)
        eps_list.append({
            "acquired": ever_acq,
            "sustained_fixation": n_comp >= 1,
            "escaped_after_acq": esc_after,
            "recovered_after_escape": rec_after,
            "occupancy": float(in_fix / float(n_intervals)),
            "final_r": float(errs[-1]),
            "min_r": float(min(errs)),
            "surv_time_s": surv_t,
            "surv_event": surv_ev,
            "wall_s": float(wall_s),
        })

    return _summarize_arm_eval(eps_list, extra={"normative_J_mean": float(np.mean(j_vals))})


def _train_timescale_arm(
    runner: JitLifRunner,
    *,
    name: str,
    reward_mode: str,  # "lyap_av1p0" | "lyap_av0p15" | "task_integral"
    tau_e_s: float,
    starts: list[np.ndarray],
    n_train_episodes: int,
    snapshot_eps: set[int],
    seed: int,
) -> dict[str, Any]:
    """Train axis-segregated 4x8 spiking arm at k_v = 0.0 with decorrelated v0."""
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
    cap_checks = 0
    cap_engaged = 0
    snapshots: list[dict[str, Any]] = []

    def _enrich_jac(ep: int, jac: dict[str, Any]) -> dict[str, Any]:
        eig = jac["max_real_eig_kv0"]
        kp = jac["kp_iso"]
        kd = jac["kd_iso"]
        tau_slow = (-1.0 / eig) if eig < -1e-6 else None
        zeta_eff = ((BETA + kd) / (2.0 * math.sqrt(kp))) if kp > 1e-6 else None
        modal_10s = (100.0 * math.exp(-10.0 / tau_slow)) if tau_slow is not None else None
        return {"episode": ep, **jac, "tau_slow_s": tau_slow, "zeta_eff": zeta_eff, "modal_amp_10s_pct": modal_10s}

    if 0 in snapshot_eps:
        snapshots.append(_enrich_jac(0, _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)))

    t0 = time.perf_counter()
    for ep in range(1, n_train_episodes + 1):
        p0 = starts[(ep - 1) % len(starts)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)

        av = 1.0 if reward_mode == "lyap_av1p0" else 0.15
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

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
            if reward_mode in ("lyap_av1p0", "lyap_av0p15"):
                raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            elif reward_mode == "task_integral":
                r2 = float(np.dot(p_next, p_next))
                v2 = float(np.dot(v_next, v_next))
                raw_rew = -(QX * r2 + QV * v2) / 10.0 + (2.0 if r2 <= ACQ_RADIUS * ACQ_RADIUS else 0.0)
            else:
                raise ValueError(reward_mode)

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar
            W = np.clip(W + eta * DT_S * mod * elig, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W, axis=1, keepdims=True)
            cap_checks += 4
            cap_engaged += int(np.sum(row_norms > w_norm_target))
            W = W * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        if ep in snapshot_eps:
            snap = _enrich_jac(ep, _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0))
            snapshots.append(snap)
            print(
                f"  [{name}] ep={ep}: kp={snap['kp_iso']:+.3f} kd={snap['kd_iso']:+.3f} "
                f"eig={snap['max_real_eig_kv0']:+.3f} tau_slow={snap['tau_slow_s']}",
                flush=True,
            )

    return {
        "W": W,
        "snapshots": snapshots,
        "final_jacobian": snapshots[-1],
        "cap_engagement_fraction": float(cap_engaged / max(1, cap_checks)),
        "train_wall_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t_start = time.perf_counter()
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

    lqr_ref = _compute_normative_lqr_reference(starts, n_eval_intervals)
    print(
        f"Normative CARE LQR: kp*={lqr_ref['kp_star']:.3f} kd*={lqr_ref['kd_star']:.3f} "
        f"tau_slow*={lqr_ref['tau_slow_s']:.3f}s J={lqr_ref['normative_J_mean']:.2f} sust={lqr_ref['sustained_fixation_rate']:.2f}",
        flush=True,
    )

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    arms_results: dict[str, Any] = {}
    arm_idx = 0
    for rew_mode in ("lyap_av1p0", "lyap_av0p15", "task_integral"):
        for tau_e in (0.15, 0.40, 0.80):
            aname = f"{rew_mode}__tau_{str(tau_e).replace('.', 'p')}"
            print(f"Training {aname} (k_v=0.0 strictly)...", flush=True)
            tr = _train_timescale_arm(
                runner,
                name=aname,
                reward_mode=rew_mode,
                tau_e_s=tau_e,
                starts=starts,
                n_train_episodes=n_train_ep,
                snapshot_eps=snapshot_eps,
                seed=args.seed + 30 + arm_idx,
            )
            ev = _eval_spiking_arm_with_J(runner, W=tr["W"], starts=starts, n_intervals=n_eval_intervals)
            arms_results[aname] = {
                **ev,
                "reward_mode": rew_mode,
                "tau_e_s": tau_e,
                "W": tr["W"].tolist(),
                "snapshots": tr["snapshots"],
                "final_jacobian": tr["final_jacobian"],
                "cap_engagement_fraction": tr["cap_engagement_fraction"],
                "train_wall_s": tr["train_wall_s"],
            }
            fj = tr["final_jacobian"]
            print(
                f"Eval {aname}: kp={fj['kp_iso']:+.3f} kd={fj['kd_iso']:+.3f} eig={fj['max_real_eig_kv0']:+.3f} "
                f"tau={fj['tau_slow_s']} J={ev['normative_J_mean']:.2f} acq={ev['acquisition_rate']:.2f} "
                f"sust={ev['sustained_fixation_rate']:.2f} occ={ev['mean_occupancy']:.3f}",
                flush=True,
            )
            arm_idx += 1

    if args.smoke:
        print("TIMESCALE_FACTORIAL_SMOKE_OK", flush=True)
        return

    payload = {
        "schema": "jomission.fixation_boat.stage1_timescale_factorial_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "k_v_autonomous_learning_and_eval": 0.0,
        "plant_beta": BETA,
        "plant_k": 0.0,
        "jaxfne_version": "0.5.13",
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "jit_equivalence_check": jit_eq,
        "normative_lqr_reference": lqr_ref,
        "factorial_3x3_arms": arms_results,
        "total_gpu_wall_s": float(time.perf_counter() - t_start),
    }
    out_path = ROOT / "results/fixation_boat/stage1_timescale_factorial_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_gpu_wall_s={payload['total_gpu_wall_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
