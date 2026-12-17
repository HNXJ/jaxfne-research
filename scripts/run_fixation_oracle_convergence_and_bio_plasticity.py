#!/usr/bin/env python3
"""Fixation Block 2 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. FD gradient oracle convergence across eps in {0.02, 0.04, 0.08, 0.16} on W_ep15 & W_ep100,
   plus recruitment destabilization diagnostics (tonic rates, LIF slope ratio, post_dev, ||raw_dw||, oracle alignment).
2. 6-arm strictly biological closed-loop learning (R0..R5, 60 episodes, k_v=0.0, evaluated at ep40 & ep60;
   NO oracle in any biological learning rule).
"""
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

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jaxfne import paradigm as sp  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _measure_4x8_jacobians,
    _u_vec_8,
)
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _add_iso_basis,
    _build_drive_compensated,
    _eval_spiking_compensated,
    _iso_kp_kd,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    N,
    JitLifRunner,
    _dev_starts_2025,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402

IN_L2_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
OUT_JSON = ROOT / "results/fixation_boat/stage1_oracle_convergence_and_bio_plasticity_2025.json"


def _reconstruct_W_ep15(runner: JitLifRunner, seed: int = 2025) -> np.ndarray:
    """Reproduce exact W_ep15 from the 30-episode baseline trajectory in credit_oracle."""
    starts_train = _dev_starts_2025(12)
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_slow = DT_S / 0.80
    eta0, sigma_xi0, av, w_norm_target = 4.50, 0.85, 0.15, 2.8
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    for ep in range(1, 16):
        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        el_slow = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))
        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi0, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_compensated(motor_amps, p_np, True, pool_offsets=np.zeros(5))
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
            u_hist.pop(0)
            u_hist.append(_u_vec_8(np.asarray(p_c, dtype=np.float64), np.asarray(v_c, dtype=np.float64), available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            el_slow = (1.0 - alpha_slow) * el_slow + alpha_slow * np.outer(post_dev, u_del) * mask
            v_lyap_now = 0.5 * float(np.dot(p_c, p_c)) + 0.5 * av * float(np.dot(v_c, v_c))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            raw_dw = eta0 * DT_S * (raw_rew - r_bar) * el_slow * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now
    return W


def _measure_pool_tonic_and_slope(runner: JitLifRunner, pool_offsets: np.ndarray) -> dict[str, float]:
    """Measure resting tonic rate (drive=offsets) and effective LIF slope around operating point."""
    def _mean_rate(amp: float) -> float:
        drive = np.zeros(N, dtype=np.float64)
        for pool in MOTOR_POOLS:
            drive[pool] = np.maximum(0.0, amp + pool_offsets)
        lif_state = None
        tot = 0.0
        for _ in range(25):
            spk, lif_state = runner.step_interval(drive, lif_state)
            tot += float(np.mean(_motor_rates(spk)))
        return tot / 25.0

    r0 = _mean_rate(0.0)
    r_lo = _mean_rate(0.4)
    r_hi = _mean_rate(1.2)
    slope = (r_hi - r_lo) / 0.8
    return {"tonic_rate_hz": float(r0), "rate_at_0p4_hz": float(r_lo), "rate_at_1p2_hz": float(r_hi), "eff_slope_hz_per_amp": float(slope)}


def _oracle_convergence_and_recruitment_diag(
    runner: JitLifRunner, W_ep15: np.ndarray, W_ep100: np.ndarray, seed: int
) -> dict[str, Any]:
    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    eps_grid = (0.02, 0.04, 0.08, 0.16)
    convergence: dict[str, Any] = {}
    for wlabel, W_ref in (("W_ep15", W_ep15), ("W_ep100", W_ep100)):
        j_center = float(_eval_spiking_compensated(runner, W=W_ref, starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"])
        rows = []
        for eps in eps_grid:
            jp_p = float(_eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, eps, 0.0), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"])
            jp_m = float(_eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, -eps, 0.0), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"])
            jd_p = float(_eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, 0.0, eps), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"])
            jd_m = float(_eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, 0.0, -eps), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"])
            rows.append({
                "eps": float(eps),
                "g_p_oracle": float(-(jp_p - jp_m) / (2.0 * eps)),
                "g_d_oracle": float(-(jd_p - jd_m) / (2.0 * eps)),
            })
        convergence[wlabel] = {"j_center": j_center, "eps_sweep": rows}

    # Recruitment destabilization diagnostics
    homog_stat = _measure_pool_tonic_and_slope(runner, np.zeros(5))
    recruit_stat = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    slope_ratio = recruit_stat["eff_slope_hz_per_amp"] / max(homog_stat["eff_slope_hz_per_amp"], 1e-6)

    # 15-episode raw_dw alignment against W_ep15 oracle (at eps=0.08)
    or_ep15 = next(r for r in convergence["W_ep15"]["eps_sweep"] if abs(r["eps"] - 0.08) < 1e-9)
    or_vec = np.array([or_ep15["g_p_oracle"], or_ep15["g_d_oracle"]], dtype=np.float64)
    or_norm = float(np.linalg.norm(or_vec))

    starts_train = _dev_starts_2025(12)
    mask = _AXIS_SEGREGATED_MASK_4X8
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    align_diag = {}
    for label, offs, eta_scale in (
        ("homog_fast_elig", np.zeros(5), 1.0),
        ("recruit_raw_eta", RECRUIT_OFFSETS, 1.0),
        ("recruit_sens_norm_eta", RECRUIT_OFFSETS, 1.0 / max(slope_ratio, 1.0)),
    ):
        rng = np.random.default_rng(seed + 50)
        W = np.full((4, 8), 0.30, dtype=np.float64) * mask
        alpha_e = DT_S / 0.10
        eta = 4.50 * eta_scale
        r_bar = 0.0
        rate_bar = np.full(4, _measure_pool_tonic_and_slope(runner, offs)["tonic_rate_hz"], dtype=np.float64)
        post_dev_rms_list, dw_norm_list, cos_list, sign_d_list = [], [], [], []
        for ep in range(1, 16):
            p0 = starts_train[(ep - 1) % len(starts_train)]
            v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
            s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
            lif_state = None
            elig = np.zeros_like(W)
            el_hist = [np.zeros_like(W)] * 2
            u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * 4
            prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * 0.15 * float(np.dot(v0, v0))
            ep_dw = np.zeros_like(W)
            for _ in range(150):
                p_np = np.asarray(s_state.p, dtype=np.float64)
                u_del = u_hist[0]
                motor_amps = CALIBRATED_G_D * (W @ u_del) + rng.normal(0.0, 0.85, size=4)
                drive = _build_drive_compensated(motor_amps, p_np, True, pool_offsets=offs)
                spk, lif_state = runner.step_interval(drive, lif_state)
                rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0], dtype=np.float32), -6.0, 6.0)
                s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
                p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
                v_c = np.asarray(s_state.v, dtype=np.float32).copy()
                for a_i in (0, 1):
                    if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                        v_c[a_i] = 0.0
                s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
                u_hist.pop(0)
                u_hist.append(_u_vec_8(np.asarray(p_c, dtype=np.float64), np.asarray(v_c, dtype=np.float64), available=True))
                rates_post = _motor_rates(spk)
                rate_bar = 0.90 * rate_bar + 0.10 * rates_post
                post_dev = (rates_post - rate_bar) / 15.0
                post_dev_rms_list.append(float(np.sqrt(np.mean(post_dev ** 2))))
                elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask
                el_hist.append(elig.copy())
                el_used = el_hist.pop(0)
                v_lyap_now = 0.5 * float(np.dot(p_c, p_c)) + 0.5 * 0.15 * float(np.dot(v_c, v_c))
                raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
                r_bar = 0.95 * r_bar + 0.05 * raw_rew
                raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
                ep_dw += raw_dw
                dw_norm_list.append(float(np.linalg.norm(raw_dw)))
                W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
                row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
                W = W_clip * np.minimum(1.0, 2.8 / np.maximum(row_norms, 1e-12))
                prev_v_lyap = v_lyap_now
            dkp, dkd = _iso_kp_kd(ep_dw)
            dvec = np.array([dkp, dkd], dtype=np.float64)
            dn = float(np.linalg.norm(dvec))
            cos_list.append(float(np.dot(dvec, or_vec) / max(dn * or_norm, 1e-12)))
            sign_d_list.append(1.0 if dkd * or_ep15["g_d_oracle"] > 0.0 else 0.0)
        align_diag[label] = {
            "post_dev_rms": float(np.mean(post_dev_rms_list)),
            "raw_dw_norm_mean": float(np.mean(dw_norm_list)),
            "oracle_cosine_mean": float(np.mean(cos_list)),
            "oracle_kd_sign_match_frac": float(np.mean(sign_d_list)),
        }

    return {
        "fd_oracle_convergence": convergence,
        "pool_operating_point": {
            "homogeneous": homog_stat,
            "recruit_offsets": recruit_stat,
            "effective_lif_slope_ratio": float(slope_ratio),
        },
        "recruitment_alignment_15ep": align_diag,
    }


def _run_bio_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    tau_e_s: float,
    elig_lag_steps: int,
    recruit_mode: str,
    eta_base: float,
    rate_init_tonic: bool,
    episodic_update: bool,
    slope_ratio: float,
    tonic_recruit_hz: float,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    seed: int = 2025,
    n_episodes: int = 60,
) -> dict[str, Any]:
    """Strictly biological closed-loop learning arm (zero FD oracle usage)."""
    rng = np.random.default_rng(seed + 101)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_e = DT_S / tau_e_s
    sigma_xi0, av, w_norm_target = 0.85, 0.15, 2.8
    r_bar = 0.0
    rate_bar = np.full(4, tonic_recruit_hz if (rate_init_tonic and recruit_mode == "full") else 0.0, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    probes = []
    eval_ep40: dict[str, Any] = {}
    for ep in range(1, n_episodes + 1):
        if recruit_mode == "none":
            frac = 0.0
        elif recruit_mode == "full":
            frac = 1.0
        elif recruit_mode == "staged":
            frac = 0.0 if ep <= 20 else min(1.0, (ep - 20) / 20.0)
        else:
            raise ValueError(f"Unknown recruit_mode={recruit_mode!r}")

        pool_offsets = frac * RECRUIT_OFFSETS
        eff_slope = 1.0 + frac * (slope_ratio - 1.0)
        eta_ep = eta_base / max(eff_slope, 1.0)

        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * (elig_lag_steps + 1)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))
        ep_accum_dw = np.zeros_like(W)

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            motor_amps = CALIBRATED_G_D * (W @ u_del) + rng.normal(0.0, sigma_xi0, size=4)
            drive = _build_drive_compensated(motor_amps, p_np, True, pool_offsets=pool_offsets, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0], dtype=np.float32),
                -6.0, 6.0,
            )
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            u_hist.pop(0)
            u_hist.append(_u_vec_8(np.asarray(p_c, dtype=np.float64), np.asarray(v_c, dtype=np.float64), available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            v_lyap_now = 0.5 * float(np.dot(p_c, p_c)) + 0.5 * av * float(np.dot(v_c, v_c))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            raw_dw = eta_ep * DT_S * (raw_rew - r_bar) * el_used * mask
            if episodic_update:
                ep_accum_dw += raw_dw
            else:
                W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
                row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
                W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        if episodic_update:
            # Consolidate accumulated biological episode update with bounded step norm
            dw_norm = float(np.linalg.norm(ep_accum_dw))
            dw_step = ep_accum_dw * min(1.0, 0.35 / max(dw_norm, 1e-12))
            W_clip = np.clip(W + dw_step, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))

        if ep % 5 == 0 or ep == n_episodes:
            jp = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            probes.append({"episode": ep, "alpha": float(jp["max_real_eig_kv0"]), "kp_iso": float(jp["kp_iso"]), "kd_iso": float(jp["kd_iso"])})
        if ep == 40:
            eval_ep40 = _eval_spiking_compensated(runner, W=W, starts=starts_eval, n_intervals=500, pool_offsets=pool_offsets, sched_gain=0.0)

    eval_ep60 = _eval_spiking_compensated(runner, W=W, starts=starts_eval, n_intervals=500, pool_offsets=(RECRUIT_OFFSETS if recruit_mode != "none" else np.zeros(5)), sched_gain=0.0)
    occ_S = float(sum(1 for p in probes if p["alpha"] < -1e-6) / max(len(probes), 1))
    return {
        "arm_name": arm_name,
        "tau_e_s": tau_e_s,
        "elig_lag_steps": elig_lag_steps,
        "recruit_mode": recruit_mode,
        "episodic_update": episodic_update,
        "stability_occupancy_S": occ_S,
        "ep40_kp_iso": next(p["kp_iso"] for p in probes if p["episode"] == 40),
        "ep40_kd_iso": next(p["kd_iso"] for p in probes if p["episode"] == 40),
        "ep40_alpha": next(p["alpha"] for p in probes if p["episode"] == 40),
        "ep40_eval": eval_ep40,
        "ep60_kp_iso": probes[-1]["kp_iso"],
        "ep60_kd_iso": probes[-1]["kd_iso"],
        "ep60_alpha": probes[-1]["alpha"],
        "ep60_eval": eval_ep60,
        "probes": probes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    src_data = json.loads(IN_L2_JSON.read_text(encoding="utf-8"))
    W_ep100 = np.asarray(src_data["part_a_l2_ep100_deficit"]["W_ep100"], dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    print("[Part 1] Reconstructing W_ep15 & running FD oracle convergence + recruitment diagnostics...", flush=True)
    W_ep15 = _reconstruct_W_ep15(runner, seed=args.seed)
    part1 = _oracle_convergence_and_recruitment_diag(runner, W_ep15, W_ep100, seed=args.seed)
    slope_ratio = part1["pool_operating_point"]["effective_lif_slope_ratio"]
    tonic_rec = part1["pool_operating_point"]["recruit_offsets"]["tonic_rate_hz"]
    print(f"  slope_ratio={slope_ratio:.3f}, tonic_recruit_hz={tonic_rec:.2f}", flush=True)

    print("[Part 2] Running 6 strictly biological closed-loop learning arms (R0..R5, ep40 & ep60 eval)...", flush=True)
    starts_train = _dev_starts_2025(12)
    starts_eval = _dev_starts_2025(n_starts=20, radius=5.0)
    arm_specs = [
        ("R0_baseline_homog", 0.80, 0, "none", 4.50, False, False),
        ("R1_fast_elig_homog", 0.10, 1, "none", 4.50, False, False),
        ("R2_recruit_sens_norm_eta", 0.10, 1, "full", 4.50, False, False),
        ("R3_recruit_rate_init_and_sens_norm", 0.10, 1, "full", 4.50, True, False),
        ("R4_staged_recruitment", 0.10, 1, "staged", 4.50, False, False),
        ("R5_timescale_separated_episodic", 0.10, 1, "staged", 4.50, False, True),
    ]
    part2 = {}
    for arm_name, tau_e, lag, rmode, eta_b, r_init, ep_up in arm_specs:
        print(f"  Running {arm_name}...", flush=True)
        part2[arm_name] = _run_bio_arm(
            runner,
            arm_name=arm_name,
            tau_e_s=tau_e,
            elig_lag_steps=lag,
            recruit_mode=rmode,
            eta_base=eta_b,
            rate_init_tonic=r_init,
            episodic_update=ep_up,
            slope_ratio=slope_ratio,
            tonic_recruit_hz=tonic_rec,
            starts_train=starts_train,
            starts_eval=starts_eval,
            seed=args.seed,
            n_episodes=60,
        )
        e60 = part2[arm_name]["ep60_eval"]
        print(
            f"    {arm_name}: ep60 sust={e60['sustained_fixation_rate']:.2f}, J={e60['normative_J_mean']:.2f}, "
            f"alpha={part2[arm_name]['ep60_alpha']:.3f}, occ_S={part2[arm_name]['stability_occupancy_S']:.2f}",
            flush=True,
        )

    res = {
        "schema_version": "fixation_oracle_convergence_and_bio_plasticity_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "runtime_s": float(time.perf_counter() - t0),
        "part1_oracle_convergence_and_recruitment_diag": part1,
        "part2_biological_closed_loop_arms": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
