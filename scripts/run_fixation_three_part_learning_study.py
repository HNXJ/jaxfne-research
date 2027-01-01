#!/usr/bin/env python3
"""Pre-sealed Fixation three-part learning rule & component ablations T0-T4 (seed 2025 ONLY; k_v=0.0)."""
from __future__ import annotations

import argparse
import json
import math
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_fixation_gain_noise_mechanism import _eval_spiking_and_measure_noise  # noqa: E402
from analyze_fixation_projection_and_reserve import _d_vec_from_w  # noqa: E402
from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _measure_4x8_jacobians,
    _u_vec_8,
)
from run_fixation_learning_stability_study import _cd_decomposition  # noqa: E402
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
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402

OUT_JSON = ROOT / "results/fixation_boat/stage1_three_part_learning_study_2025.json"
PROTOCOL_SHA = "e21fc84"


def _run_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    w_norm_target: float,
    bounded_mod: bool,
    consolidate: bool,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    n_train_episodes: int,
    n_eval_intervals: int,
    eval_checkpoints: set[int],
    seed: int,
    sealed_L0_W: np.ndarray | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_e = DT_S / 0.80
    eta0 = 4.50
    sigma_xi0 = 0.85
    av = 0.15
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    q_n = 0.0
    q_peak = 0.0
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    probe_every = 5
    probes: list[dict[str, Any]] = []
    j0 = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
    probes.append({"episode": 0, "alpha": float(j0["max_real_eig_kv0"]), "kp_iso": float(j0["kp_iso"]), "kd_iso": float(j0["kd_iso"])})

    checkpoints: dict[str, Any] = {}
    late_dd_norms: list[float] = []
    h_min_hist: list[float] = []

    for ep in range(1, n_train_episodes + 1):
        if consolidate:
            eta_eff = eta0 * max(0.10, 1.0 - 0.90 * min(1.0, q_peak / 0.35))
        else:
            eta_eff = eta0

        cd_start = _cd_decomposition(W)
        h_min_hist.append(float(np.min(cd_start["c_vec"] - np.abs(cd_start["d_vec"]))))

        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        r_ep_hist: list[float] = []
        d_ep_start = _d_vec_from_w(W)

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi0, size=4)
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
            if bounded_mod:
                mod = 2.0 * math.tanh(mod / 2.0)

            raw_dw = eta_eff * DT_S * mod * elig * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        c_n = float(np.mean(np.asarray(r_ep_hist[-50:]) <= ACQ_RADIUS))
        q_n = 0.90 * q_n + 0.10 * c_n
        q_peak = max(0.98 * q_peak, q_n)

        if ep > int(0.66 * n_train_episodes):
            late_dd_norms.append(float(np.linalg.norm(_d_vec_from_w(W) - d_ep_start)))

        if ep % probe_every == 0 or ep == n_train_episodes:
            jp = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            probes.append({"episode": ep, "alpha": float(jp["max_real_eig_kv0"]), "kp_iso": float(jp["kp_iso"]), "kd_iso": float(jp["kd_iso"])})

        if ep in eval_checkpoints:
            ev = _eval_spiking_and_measure_noise(runner, W=W, starts=starts_eval, n_intervals=n_eval_intervals)
            ev.pop("sustained_flags", None)
            ev["noise_stats"].pop("Sigma_u", None)
            jp_c = probes[-1] if probes[-1]["episode"] == ep else _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            checkpoints[f"ep{ep}"] = {
                "episode": ep,
                "alpha": float(jp_c["alpha"] if "alpha" in jp_c else jp_c["max_real_eig_kv0"]),
                "kp_iso": float(jp_c["kp_iso"]),
                "kd_iso": float(jp_c["kd_iso"]),
                "eta_eff_end": float(eta_eff),
                "q_n": float(q_n),
                "q_peak": float(q_peak),
                "max_row_norm": float(np.max(np.linalg.norm(W, axis=1))),
                "eval": ev,
            }

    parity_err = float(np.max(np.abs(W - sealed_L0_W))) if sealed_L0_W is not None else None
    if sealed_L0_W is not None and parity_err is not None and parity_err > 1e-9:
        raise RuntimeError(f"T0 baseline failed exact L0 parity: {parity_err}")

    # Stability occupancy & first-exit time tau_S
    alphas = [p["alpha"] for p in probes]
    n_enter = sum(1 for a in alphas if a < -1e-6)
    occ_S = float(n_enter / max(len(alphas), 1))
    entered = False
    tau_S: int | None = None
    for p in probes:
        if p["alpha"] < -1e-6:
            entered = True
        elif entered and p["alpha"] >= -1e-6:
            tau_S = int(p["episode"])
            break
    tau_S_censored = entered and (tau_S is None)

    ep100_key = "ep100" if "ep100" in checkpoints else f"ep{n_train_episodes}"
    ep120_key = f"ep{n_train_episodes}"
    sust_100 = float(checkpoints[ep100_key]["eval"]["sustained_fixation_rate"])
    sust_120 = float(checkpoints[ep120_key]["eval"]["sustained_fixation_rate"])

    return {
        "arm_name": arm_name,
        "w_norm_target": w_norm_target,
        "bounded_mod": bounded_mod,
        "consolidate": consolidate,
        "parity_vs_sealed_L0": parity_err,
        "stability_occupancy_S": occ_S,
        "tau_S_first_exit": tau_S if tau_S is not None else n_train_episodes,
        "tau_S_right_censored": tau_S_censored,
        "mean_late_dd_norm": float(np.mean(late_dd_norms)) if late_dd_norms else 0.0,
        "min_h_min_across_training": float(np.min(h_min_hist)),
        "max_row_norm_final": float(np.max(np.linalg.norm(W, axis=1))),
        "sustained_ep100": sust_100,
        "sustained_ep120": sust_120,
        "retention_ratio_120_over_100": float(sust_120 / max(sust_100, 1e-6)),
        "checkpoints": checkpoints,
        "probes": probes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    ls_data = json.loads((ROOT / "results/fixation_boat/stage1_learning_stability_study_2025.json").read_text(encoding="utf-8"))
    sealed_L0_W = None if args.smoke else np.asarray(ls_data["arms"]["L0_baseline_replay"]["W"], dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    n_train_ep = 5 if args.smoke else 120
    n_eval_intervals = 150 if args.smoke else 500
    n_starts_eval = 2 if args.smoke else 20
    eval_ckpts = {5} if args.smoke else {40, 80, 100, 120}
    starts_train = _dev_starts_2025(n_starts=20, radius=5.0)
    starts_eval = _dev_starts_2025(n_starts=n_starts_eval, radius=5.0)

    specs = [
        ("T0_baseline_L0", 1.60, False, False, sealed_L0_W),
        ("T1_headroom_only", 3.20, False, False, None),
        ("T2_headroom_plus_bounded_mod", 3.20, True, False, None),
        ("T3_headroom_plus_consolidation", 3.20, False, True, None),
        ("T4_full_three_part_rule", 3.20, True, True, None),
    ]

    arms: dict[str, Any] = {}
    for aname, w_cap, b_mod, cons, s_w in specs:
        res = _run_arm(
            runner,
            arm_name=aname,
            w_norm_target=w_cap,
            bounded_mod=b_mod,
            consolidate=cons,
            starts_train=starts_train,
            starts_eval=starts_eval,
            n_train_episodes=n_train_ep,
            n_eval_intervals=n_eval_intervals,
            eval_checkpoints=eval_ckpts,
            seed=args.seed + 35,
            sealed_L0_W=s_w,
        )
        arms[aname] = res
        print(
            f"{aname}: occ_S={res['stability_occupancy_S']:.2f} sust100={res['sustained_ep100']:.2f} "
            f"sust120={res['sustained_ep120']:.2f} max_row={res['max_row_norm_final']:.3f} parity={res['parity_vs_sealed_L0']}",
            flush=True,
        )

    if args.smoke:
        print(f"THREE_PART_SMOKE_OK ({time.perf_counter()-t0:.1f}s)")
        return

    out = {
        "schema": "fixation_stage1_three_part_learning_study_v1",
        "protocol_doc": "docs/subprojects/plasticity-boat/PROTOCOL_THREE_PART_LEARNING_RULE_2026-12-10.md",
        "protocol_commit_sha": PROTOCOL_SHA,
        "seed_used": 2025,
        "held_out_seed_2026_touched": False,
        "k_v_autonomous_learning_and_eval": 0.0,
        "development_target_sustained_fixation": 0.50,
        "frozen_acceptance_criteria_unchanged": True,
        "total_gpu_wall_s": float(time.perf_counter() - t0),
        "jit_equivalence_check": jit_eq,
        "arms": arms,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THREE_PART_COMPLETE ({out['total_gpu_wall_s']:.2f}s)")


if __name__ == "__main__":
    main()
