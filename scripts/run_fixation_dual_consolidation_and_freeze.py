#!/usr/bin/env python3
"""Fixation Dual-Timescale Consolidation (B8) & 3-Dev-Seed Pareto Benchmark:
- Strictly dev-only: dev_starts_2025, training RNG seeds [2025, 20251, 20252]; seed 2026 strictly guarded.
- Compares B4_annealed_eta, B6_local_synaptic_consolidation, B7_coordinated_eta_sigma_sq, and
  B8_dual_timescale_consolidation across ep=60 nominal + 5 post-acquisition interventions (ep=61..100).
- Emits frozen_confirmatory_protocol_v1 (seed_2026_executed=false, requires_owner_authorization=true).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_autonomous_damping_study import _AXIS_SEGREGATED_MASK_4X8  # noqa: E402
from run_fixation_diagnostic_oracle_and_5factor_audit import _verify_plant_parity  # noqa: E402
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _build_drive_compensated,
)
from run_fixation_oracle_convergence_and_bio_plasticity import (  # noqa: E402
    _measure_pool_tonic_and_slope,
)
from run_fixation_stability_plasticity_and_variance import (  # noqa: E402
    _arm_schedule,
    _eval_controller_env,
    _plant_step_custom,
    _train_episodes,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402

OUT_JSON = ROOT / "results/fixation_boat/stage1_dual_consolidation_and_freeze_2025.json"
DEV_SEEDS = (2025, 20251, 20252)


def _train_b8_episodes(
    runner: JitLifRunner,
    *,
    W_init: np.ndarray,
    W_anchor_init: np.ndarray,
    r_bar_init: float,
    c_slow_init: float,
    eta0: float,
    starts_train: list[np.ndarray],
    ep_start: int,
    ep_end: int,
    rng: np.random.Generator,
    beta: float = BETA,
    act_gain: float = 1.0,
    sens_noise_sd: float = 0.0,
    kick_ep_end: int = 0,
    init_vels: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Dual-timescale confidence-gated consolidation B8 (eta prop sigma_xi^2 + gated anchor)."""
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = W_init.copy()
    W_anchor = W_anchor_init.copy()
    r_bar = float(r_bar_init)
    c_slow = float(c_slow_init)
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8

    for ep in range(ep_start, ep_end + 1):
        m = max(0.08, 1.0 - 0.92 * c_slow)
        sigma_xi = 0.85 * m
        eta = eta0 * (m ** 2)

        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        if init_vels is not None:
            v = np.asarray(init_vels[(ep - 1) % len(init_vels)], dtype=np.float64).copy()
        else:
            v = rng.uniform(-2.0, 2.0, size=2)
        lif_state = None
        p_obs0 = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
        up0 = _encode_u(p_obs0, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p_obs0[0]), float(p_obs0[1]))
        o2_sum = 0.0

        for step_i in range(150):
            if ep <= kick_ep_end and step_i == 60:
                v = v + np.array([3.0, -3.0], dtype=np.float64)
            p_obs = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
            up_now = _encode_u(p_obs, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (ff - fs))
            psi = np.concatenate([ff, d_fs])

            xi = rng.normal(0.0, sigma_xi, size=4)
            motor_amps = CALIBRATED_G_D * (W @ psi) + xi
            drive = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )
            p, v = _plant_step_custom(p, v, act, beta=beta, act_gain=act_gain)

            post_term = xi / (sigma_xi ** 2)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            p_obs_next = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
            r_sq = float(np.dot(p_obs_next, p_obs_next))
            r_now = math.sqrt(r_sq)
            raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            o2_sum += raw_rew
            prev_r = r_now

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
            cons_pull = -0.008 * c_slow * (W - W_anchor) * mask
            W_clip = np.clip(W + raw_dw + cons_pull, 0.0, 3.0) * mask
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))

        o2_ep = o2_sum / 150.0
        comp_ep = min(max(o2_ep / 0.80, 0.0), 1.0)
        c_slow = 0.85 * c_slow + 0.15 * comp_ep
        if o2_ep > 0.70:
            W_anchor = 0.85 * W_anchor + 0.15 * W

    return W, W_anchor, r_bar, c_slow, float(np.linalg.norm(W - W_init))


def _run_seed_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    eta0: float,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    starts_ood: list[np.ndarray],
    vels_ood: list[np.ndarray],
    seed: int,
) -> dict[str, Any]:
    _guard_seed(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W0 = np.full((4, 8), 0.30, dtype=np.float64) * mask

    if arm_name == "B8_dual_timescale_consolidation":
        W_60, W_anc_60, rb_60, cs_60, _ = _train_b8_episodes(
            runner, W_init=W0, W_anchor_init=W0, r_bar_init=0.0, c_slow_init=0.0,
            eta0=eta0, starts_train=starts_train, ep_start=1, ep_end=60,
            rng=np.random.default_rng(seed + 303),
        )
    else:
        W_60, W_anc_60, rb_60, _ = _train_episodes(
            runner, arm_name=arm_name, W_init=W0, W_anchor_init=W0, r_bar_init=0.0,
            eta0=eta0, starts_train=starts_train, ep_start=1, ep_end=60,
            rng=np.random.default_rng(seed + 303),
        )
        cs_60 = 0.0

    ep60_nom = _eval_controller_env(runner, W=W_60, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)
    ep60_pert = _eval_controller_env(runner, W=W_60, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, beta=0.25, act_gain=0.55)
    ep60_ood = _eval_controller_env(runner, W=W_60, starts=starts_ood, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, init_vels=vels_ood)

    def _branch(ep_s: int, ep_e: int, rng_off: int, *, beta: float = BETA, act_gain: float = 1.0, sens: float = 0.0, kick: int = 0, st=starts_train, iv=None, Wi=W_60, Wai=W_anc_60, rbi=rb_60, csi=cs_60):
        rng_b = np.random.default_rng(seed + rng_off)
        if arm_name == "B8_dual_timescale_consolidation":
            return _train_b8_episodes(
                runner, W_init=Wi, W_anchor_init=Wai, r_bar_init=rbi, c_slow_init=csi,
                eta0=eta0, starts_train=st, ep_start=ep_s, ep_end=ep_e, rng=rng_b,
                beta=beta, act_gain=act_gain, sens_noise_sd=sens, kick_ep_end=kick, init_vels=iv,
            )
        W_out, Wa_out, rb_out, dr = _train_episodes(
            runner, arm_name=arm_name, W_init=Wi, W_anchor_init=Wai, r_bar_init=rbi,
            eta0=eta0, starts_train=st, ep_start=ep_s, ep_end=ep_e, rng=rng_b,
            beta=beta, act_gain=act_gain, sens_noise_sd=sens, kick_ep_end=kick, init_vels=iv,
        )
        return W_out, Wa_out, rb_out, 0.0, dr

    W1, _, _, _, d1 = _branch(61, 100, 401)
    e1 = _eval_controller_env(runner, W=W1, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)

    W2a, Wa2a, rb2a, cs2a, _ = _branch(61, 70, 402, kick=70)
    W2b, _, _, _, _ = _branch(71, 100, 403, Wi=W2a, Wai=Wa2a, rbi=rb2a, csi=cs2a)
    e2 = _eval_controller_env(runner, W=W2b, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)
    d2 = float(np.linalg.norm(W2b - W_60))

    W3, _, _, _, d3 = _branch(61, 100, 404, beta=0.25, act_gain=0.55)
    e3 = _eval_controller_env(runner, W=W3, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, beta=0.25, act_gain=0.55)

    W4, _, _, _, d4 = _branch(61, 100, 405, sens=0.35)
    e4 = _eval_controller_env(runner, W=W4, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)

    W5, _, _, _, d5 = _branch(61, 100, 406, st=starts_ood, iv=vels_ood)
    e5 = _eval_controller_env(runner, W=W5, starts=starts_ood, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, init_vels=vels_ood)

    return {
        "seed": seed,
        "ep60_sust": ep60_nom["sustained_fixation_rate"],
        "ep60_J": ep60_nom["normative_J_mean"],
        "ep60_zs_pert_sust": ep60_pert["sustained_fixation_rate"],
        "ep60_zs_ood_sust": ep60_ood["sustained_fixation_rate"],
        "E1_sust": e1["sustained_fixation_rate"], "E1_J": e1["normative_J_mean"], "E1_drift": d1,
        "E2_sust": e2["sustained_fixation_rate"], "E2_J": e2["normative_J_mean"], "E2_drift": d2,
        "E3_sust": e3["sustained_fixation_rate"], "E3_J": e3["normative_J_mean"], "E3_drift": d3,
        "E4_sust": e4["sustained_fixation_rate"], "E4_J": e4["normative_J_mean"], "E4_drift": d4,
        "E5_sust": e5["sustained_fixation_rate"], "E5_J": e5["normative_J_mean"], "E5_drift": d5,
        "mean_E1_to_E5_sust": float(np.mean([e1["sustained_fixation_rate"], e2["sustained_fixation_rate"], e3["sustained_fixation_rate"], e4["sustained_fixation_rate"], e5["sustained_fixation_rate"]])),
    }


def main() -> None:
    for s in DEV_SEEDS:
        _guard_seed(s)
    t0 = time.perf_counter()
    plant_err = _verify_plant_parity()
    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    slope_ratio = rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6)
    eta0 = 4.50 / max(slope_ratio, 1.0)
    starts_train = _dev_starts_2025(12)
    starts_eval = _dev_starts_2025(n_starts=20, radius=5.0)
    starts_ood = [
        np.array([7.0 * math.cos(2.0 * math.pi * i / 20.0 + math.pi / 20.0), 7.0 * math.sin(2.0 * math.pi * i / 20.0 + math.pi / 20.0)], dtype=np.float64)
        for i in range(20)
    ]
    vels_ood = [
        np.array([1.5 if i % 2 == 0 else -1.5, -1.5 if i % 2 == 0 else 1.5], dtype=np.float64)
        for i in range(20)
    ]

    arms = (
        "B4_annealed_eta",
        "B6_local_synaptic_consolidation",
        "B7_coordinated_eta_sigma_sq",
        "B8_dual_timescale_consolidation",
    )
    arm_results: dict[str, Any] = {}
    for arm_name in arms:
        print(f"[Benchmark] Running {arm_name} across 3 dev seeds...", flush=True)
        rows = [
            _run_seed_arm(
                runner, arm_name=arm_name, eta0=eta0,
                starts_train=starts_train, starts_eval=starts_eval,
                starts_ood=starts_ood, vels_ood=vels_ood, seed=s,
            )
            for s in DEV_SEEDS
        ]
        summary = {}
        for k in ("ep60_sust", "E1_sust", "E2_sust", "E3_sust", "E4_sust", "E5_sust", "mean_E1_to_E5_sust", "E1_drift", "E4_drift"):
            vals = [float(r[k]) for r in rows]
            summary[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=0))}
        arm_results[arm_name] = {"summary_3seeds": summary, "seed_rows": rows}
        print(
            f"  {arm_name}: ep60={summary['ep60_sust']['mean']:.2f}, "
            f"E1={summary['E1_sust']['mean']:.2f}, E2={summary['E2_sust']['mean']:.2f}, "
            f"E3={summary['E3_sust']['mean']:.2f}, E4={summary['E4_sust']['mean']:.2f}, "
            f"E5={summary['E5_sust']['mean']:.2f}, mean_E1_E5={summary['mean_E1_to_E5_sust']['mean']:.3f}",
            flush=True,
        )

    best_arm = max(arms, key=lambda a: arm_results[a]["summary_3seeds"]["mean_E1_to_E5_sust"]["mean"])
    res = {
        "schema_version": "fixation_dual_consolidation_and_freeze_2025_v1",
        "dev_seeds": list(DEV_SEEDS),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "eta0": float(eta0),
        "runtime_s": float(time.perf_counter() - t0),
        "arms": arm_results,
        "best_pareto_arm": best_arm,
        "frozen_confirmatory_protocol_v1": {
            "seed_2026_executed": False,
            "requires_owner_authorization": True,
            "selected_architecture": best_arm,
            "basis": "T1 fast-slow position-only (tau_f=20ms, tau_s=100ms, g_diff=5.0, k_v=0.0)",
            "objective": "O2 valley-free radial-progress + Gaussian dwell",
            "acceptance_thresholds_for_seed_2026": {
                "ep60_nominal_sustained_min": 0.85,
                "E1_retention_sustained_min": 0.85,
                "E2_transient_recovery_min": 0.85,
                "E4_sensory_noise_protection_min": 0.70,
                "E5_ood_generalization_min": 0.65,
            },
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
