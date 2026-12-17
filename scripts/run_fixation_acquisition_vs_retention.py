#!/usr/bin/env python3
"""Fixation Phase 1 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. Analytical & numerical band-limited differentiator peak f_* = 1 / (2*pi*sqrt(tau_f * tau_s))
   across (tau_f, tau_s) in {(20, 50), (20, 100), (20, 200)} ms + constructive T1 control.
2. 5-arm acquisition vs. retention experiment (B2..B6) over 80 episodes on T1 fast-slow basis,
   valley-free O2, RECRUIT_OFFSETS, tonic init, ZERO oracle, ZERO velocity sensor.
   Dense 10-ep probes (ep=10..80) + full starts_20 x 400 eval at ep=40, 60, 80.
"""
from __future__ import annotations

import argparse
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
from run_fixation_diagnostic_oracle_and_5factor_audit import (  # noqa: E402
    _fast_plant_step,
    _make_grid_W,
    _verify_plant_parity,
)
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _build_drive_compensated,
)
from run_fixation_oracle_convergence_and_bio_plasticity import (  # noqa: E402
    _measure_pool_tonic_and_slope,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    BETA,
    CALIBRATED_G_D,
    D0,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_temporal_representation_and_objectives import (  # noqa: E402
    _eval_fast_slow_controller,
)

OUT_JSON = ROOT / "results/fixation_boat/stage1_acquisition_vs_retention_2025.json"


def _effective_wp_wd(W: np.ndarray) -> tuple[float, float]:
    """Mean restoring position weight w_p_eff and damping weight w_d_eff on 4x8 opponent mask."""
    wp = float(np.mean([W[0, 2], W[1, 0], W[2, 3], W[3, 1]]))
    wd = float(np.mean([W[0, 6], W[1, 4], W[2, 7], W[3, 5]]))
    return wp, wd


def _closed_loop_linear_abscissa(
    w_p_eff: float,
    w_d_eff: float,
    *,
    eff_slope_hz_per_amp: float,
    tau_fast: float = 0.020,
    tau_slow: float = 0.100,
    gain_diff: float = 5.0,
) -> dict[str, float]:
    """2x2 planar closed-loop linear stability abscissa for [[0, 1], [-k_p, -(BETA + k_d)]]."""
    u_slope = 1.0 / float(D0)
    common = (F0_DECODER / 60.0) * eff_slope_hz_per_amp * CALIBRATED_G_D * u_slope
    k_p = common * w_p_eff
    k_d = common * w_d_eff * gain_diff * (tau_slow - tau_fast)
    mat = np.array([[0.0, 1.0], [-k_p, -(BETA + k_d)]], dtype=np.float64)
    eigs = np.linalg.eigvals(mat)
    abscissa = float(np.max(np.real(eigs)))
    return {
        "k_p_eff": float(k_p),
        "k_d_eff": float(k_d),
        "linear_stability_abscissa": abscissa,
    }


def _part1_differentiator_and_constructive(
    runner: JitLifRunner,
    starts_20: list[np.ndarray],
) -> dict[str, Any]:
    """Verify analytical band-limited differentiator peak and evaluate constructive T1 control."""
    freqs = np.logspace(-2, 2.5, 4000)
    omega = 2.0 * math.pi * freqs
    tau_f = 0.020
    gain_diff = 5.0
    W_const = _make_grid_W(0.80, 0.80)
    entries = []
    for tau_s in (0.050, 0.100, 0.200):
        f_ana = 1.0 / (2.0 * math.pi * math.sqrt(tau_f * tau_s))
        H = gain_diff * (1.0 / (1.0 + 1j * omega * tau_f) - 1.0 / (1.0 + 1j * omega * tau_s))
        mag = np.abs(H)
        idx = int(np.argmax(mag))
        f_num = float(freqs[idx])
        rel_err = abs(f_num - f_ana) / f_ana
        ctrl = _eval_fast_slow_controller(
            runner,
            W=W_const,
            starts=starts_20,
            n_intervals=400,
            pool_offsets=RECRUIT_OFFSETS,
            tau_fast=tau_f,
            tau_slow=tau_s,
            gain_diff=gain_diff,
        )
        entries.append({
            "tau_fast_ms": 20.0,
            "tau_slow_ms": float(tau_s * 1000.0),
            "f_peak_analytical_hz": float(f_ana),
            "f_peak_numerical_hz": f_num,
            "rel_err": float(rel_err),
            "peak_gain_mag": float(mag[idx]),
            "low_freq_slope_s": float(gain_diff * (tau_s - tau_f)),
            "constructive_control": ctrl,
        })
    return {
        "gain_diff": gain_diff,
        "constructive_W_grid": [0.80, 0.80],
        "tau_s_sweep": entries,
    }


def _run_retention_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    slope_ratio: float,
    eff_slope_hz_per_amp: float,
    tonic_rec_hz: float,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    seed: int = 2025,
    n_episodes: int = 80,
) -> dict[str, Any]:
    """Run one 80-episode learning/retention arm with dense 10-ep probes and full ep=40/60/80 evals."""
    rng = np.random.default_rng(seed + 303)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    W_anchor = W.copy()
    W_block_start = W.copy()

    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    eta0 = 4.50 / max(slope_ratio, 1.0)
    sigma_xi0 = 0.85
    w_norm_target = 2.8
    r_bar = 0.0

    probes: list[dict[str, Any]] = []
    full_evals: dict[str, dict[str, Any]] = {}
    ep_dw_norms: list[float] = []

    for ep in range(1, n_episodes + 1):
        W_ep_start = W.copy()
        if arm_name == "B3_freeze_ep40_diagnostic" and ep > 40:
            eta = 0.0
            sigma_xi = 0.0
        elif arm_name == "B4_annealed_eta":
            eta = eta0 / (1.0 + (ep / 25.0) ** 2)
            sigma_xi = sigma_xi0
        elif arm_name == "B5_annealed_sigma_xi":
            eta = eta0
            sigma_xi = max(0.15, sigma_xi0 * math.exp(-ep / 30.0))
        elif arm_name == "B6_local_synaptic_consolidation":
            gate = 1.0 / (1.0 + 3.0 * max(0.0, r_bar))
            eta = eta0 * gate
            sigma_xi = sigma_xi0 * math.sqrt(gate)
        else:
            eta = eta0
            sigma_xi = sigma_xi0

        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        v = rng.uniform(-2.0, 2.0, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))

        for _ in range(150):
            up_now = _encode_u(p, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (ff - fs))
            psi = np.concatenate([ff, d_fs])

            xi = rng.normal(0.0, sigma_xi, size=4) if sigma_xi > 0.0 else np.zeros(4, dtype=np.float64)
            motor_amps = CALIBRATED_G_D * (W @ psi) + xi
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )
            p, v = _fast_plant_step(p, v, act)

            if sigma_xi > 0.0 and eta > 0.0:
                post_term = xi / (sigma_xi ** 2)
                elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
            else:
                elig = (1.0 - alpha_e) * elig
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            r_sq = float(np.dot(p, p))
            r_now = math.sqrt(r_sq)
            raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            prev_r = r_now

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            if eta > 0.0:
                raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
                if arm_name == "B6_local_synaptic_consolidation":
                    raw_dw = raw_dw - 0.004 * (W - W_anchor) * mask
                W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
                W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
                if arm_name == "B6_local_synaptic_consolidation" and r_bar > 0.25:
                    W_anchor = 0.97 * W_anchor + 0.03 * W

        ep_dw_norms.append(float(np.linalg.norm(W - W_ep_start)))

        if ep % 10 == 0:
            probe_10 = _eval_fast_slow_controller(
                runner, W=W, starts=starts_eval[:10], n_intervals=400, pool_offsets=RECRUIT_OFFSETS
            )
            wp_eff, wd_eff = _effective_wp_wd(W)
            stab = _closed_loop_linear_abscissa(
                wp_eff, wd_eff, eff_slope_hz_per_amp=eff_slope_hz_per_amp
            )
            probes.append({
                "ep": ep,
                "eta_active": float(eta),
                "sigma_xi_active": float(sigma_xi),
                "w_p_eff": wp_eff,
                "w_d_eff": wd_eff,
                "mean_row_norm": float(np.mean(np.linalg.norm(W, axis=1))),
                "block_weight_displacement": float(np.linalg.norm(W - W_block_start)),
                "block_mean_ep_dw_norm": float(np.mean(ep_dw_norms[-10:])),
                **stab,
                **probe_10,
            })
            W_block_start = W.copy()

        if ep in (40, 60, 80):
            full_evals[f"ep{ep}"] = _eval_fast_slow_controller(
                runner, W=W, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS
            )

    peak_probe = max(probes, key=lambda d: d["sustained_fixation_rate"])
    ep40_sust = full_evals["ep40"]["sustained_fixation_rate"]
    ep80_sust = full_evals["ep80"]["sustained_fixation_rate"]
    out: dict[str, Any] = {
        "arm_name": arm_name,
        "probes_10ep": probes,
        "full_eval_20x400": full_evals,
        "peak_probe_sustained_fixation_rate": float(peak_probe["sustained_fixation_rate"]),
        "peak_probe_ep": int(peak_probe["ep"]),
        "ep40_full_sustained_fixation_rate": float(ep40_sust),
        "ep60_full_sustained_fixation_rate": float(full_evals["ep60"]["sustained_fixation_rate"]),
        "ep80_full_sustained_fixation_rate": float(ep80_sust),
        "ep40_to_ep80_delta_pp": float((ep80_sust - ep40_sust) * 100.0),
        "peak_probe_to_ep80_full_drop_pp": float((peak_probe["sustained_fixation_rate"] - ep80_sust) * 100.0),
    }
    if arm_name == "B3_freeze_ep40_diagnostic":
        out["diagnostic_only_not_autonomous_stopping_rule"] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    plant_err = _verify_plant_parity()
    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    starts_train = _dev_starts_2025(12)
    starts_eval = _dev_starts_2025(n_starts=20, radius=5.0)

    print("[Part 1] Analytical & numerical band-limited differentiator peak + constructive T1...", flush=True)
    part1 = _part1_differentiator_and_constructive(runner, starts_eval)
    for e in part1["tau_s_sweep"]:
        print(
            f"  tau_s={e['tau_slow_ms']:.0f}ms: f_ana={e['f_peak_analytical_hz']:.3f}Hz, "
            f"f_num={e['f_peak_numerical_hz']:.3f}Hz (err={e['rel_err']:.4f}), "
            f"sust={e['constructive_control']['sustained_fixation_rate']:.2f}",
            flush=True,
        )

    print("[Part 2] Running 5-arm acquisition vs. retention (B2..B6, 80 ep)...", flush=True)
    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    eff_slope = rec_st["eff_slope_hz_per_amp"]
    slope_ratio = eff_slope / max(hom_s, 1e-6)
    tonic_rec = rec_st["tonic_rate_hz"]

    part2: dict[str, Any] = {}
    for arm_name in (
        "B2_baseline_node_pert",
        "B3_freeze_ep40_diagnostic",
        "B4_annealed_eta",
        "B5_annealed_sigma_xi",
        "B6_local_synaptic_consolidation",
    ):
        part2[arm_name] = _run_retention_arm(
            runner,
            arm_name=arm_name,
            slope_ratio=slope_ratio,
            eff_slope_hz_per_amp=eff_slope,
            tonic_rec_hz=tonic_rec,
            starts_train=starts_train,
            starts_eval=starts_eval,
            seed=args.seed,
            n_episodes=80,
        )
        r = part2[arm_name]
        print(
            f"  {arm_name}: ep40={r['ep40_full_sustained_fixation_rate']:.2f}, "
            f"ep60={r['ep60_full_sustained_fixation_rate']:.2f}, "
            f"ep80={r['ep80_full_sustained_fixation_rate']:.2f}, "
            f"peak_probe={r['peak_probe_sustained_fixation_rate']:.2f}@ep{r['peak_probe_ep']}",
            flush=True,
        )

    res = {
        "schema_version": "fixation_acquisition_vs_retention_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "eff_slope_hz_per_amp": float(eff_slope),
        "slope_ratio": float(slope_ratio),
        "runtime_s": float(time.perf_counter() - t0),
        "part1_differentiator_and_constructive": part1,
        "part2_acquisition_vs_retention_arms": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
