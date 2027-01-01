"""Priorities 1-5 existing-trajectory diagnostics: projection-resolved variance, boundary reserve B_n, S vs F, annealing audit, and conditional dynamics (seed 2025 ONLY; seed 2026 locked)."""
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
from scipy.stats import spearmanr

from jaxfne import paradigm as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _measure_4x8_jacobians,
    _u_vec_8,
)
from run_fixation_learning_stability_study import (  # noqa: E402
    _cd_decomposition,
    _project_opponent_paired_update,
)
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


def _d_vec_from_w(W: np.ndarray) -> np.ndarray:
    x_cols = [0, 2, 4, 6]
    y_cols = [1, 3, 5, 7]
    wp = np.concatenate([W[0, x_cols], W[2, y_cols]])
    wm = np.concatenate([W[1, x_cols], W[3, y_cols]])
    return 0.5 * (wp - wm)


def _var_decomp(arr_raw: np.ndarray, arr_clip: np.ndarray, arr_cap: np.ndarray) -> dict[str, float]:
    """Summed coordinate-wise variance decomposition of dd = dd_raw + dd_clip + dd_cap."""
    arr_proj = arr_clip + arr_cap
    arr_tot = arr_raw + arr_proj
    v_tot = float(np.sum(np.var(arr_tot, axis=0)))
    v_raw = float(np.sum(np.var(arr_raw, axis=0)))
    v_proj = float(np.sum(np.var(arr_proj, axis=0)))
    v_clip = float(np.sum(np.var(arr_clip, axis=0)))
    v_cap = float(np.sum(np.var(arr_cap, axis=0)))
    cov_rp = float(np.sum([np.cov(arr_raw[:, j], arr_proj[:, j], ddof=0)[0, 1] for j in range(arr_raw.shape[1])]))
    identity_err = abs(v_tot - (v_raw + v_proj + 2.0 * cov_rp))
    return {
        "var_total": v_tot,
        "var_raw": v_raw,
        "var_proj": v_proj,
        "var_clip": v_clip,
        "var_cap": v_cap,
        "two_cov_raw_proj": 2.0 * cov_rp,
        "var_identity_residual": float(identity_err),
        "amplification_ratio_tot_over_raw": float(v_tot / max(v_raw, 1e-18)),
    }


def _replay_instrumented_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    opp_paired: bool,
    anneal_eta: bool,
    anneal_xi: bool,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    n_train_episodes: int,
    n_eval_intervals: int,
    seed: int,
    sealed_W: np.ndarray | None,
    sealed_probes: list[dict[str, Any]] | None,
    eval_checkpoints: set[int],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    active_mask = mask > 0.5
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    w_norm_target = 1.60
    delay_steps = 3
    alpha_e = DT_S / 0.80
    eta0 = 4.50
    sigma_xi0 = 0.85
    av = 0.15
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    s_ema = 0.0
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    # Interval-level & episode-level arrays
    iv_raw_list: list[np.ndarray] = []
    iv_clip_list: list[np.ndarray] = []
    iv_cap_list: list[np.ndarray] = []
    ep_raw_list: list[np.ndarray] = []
    ep_clip_list: list[np.ndarray] = []
    ep_cap_list: list[np.ndarray] = []
    max_alg_closure_err = 0.0

    ep_logs: list[dict[str, Any]] = []
    intermediate_evals: list[dict[str, Any]] = []

    probe_by_ep = {p["episode"]: p for p in sealed_probes} if sealed_probes else {}

    for ep in range(1, n_train_episodes + 1):
        eta_eff = eta0 * (1.0 - 0.85 * s_ema) if anneal_eta else eta0
        sigma_xi_eff = sigma_xi0 * (1.0 - 0.85 * s_ema) if anneal_xi else sigma_xi0

        cd_start = _cd_decomposition(W)
        h_start = cd_start["c_vec"] - np.abs(cd_start["d_vec"])

        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        r_ep_hist: list[float] = []
        ep_raw_acc = np.zeros(8, dtype=np.float64)
        ep_clip_acc = np.zeros(8, dtype=np.float64)
        ep_cap_acc = np.zeros(8, dtype=np.float64)
        clip0_ep = 0
        cap_ep = 0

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
            clip0_ep += int(np.sum((W_pre <= 0.0) & active_mask))
            W_clip = np.clip(W_pre, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            cap_ep += int(np.sum(row_norms > w_norm_target))
            W_next = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))

            d_0 = _d_vec_from_w(W)
            d_pre = _d_vec_from_w(W_pre)
            d_clip = _d_vec_from_w(W_clip)
            d_next = _d_vec_from_w(W_next)

            dd_raw = d_pre - d_0
            dd_clip = d_clip - d_pre
            dd_cap = d_next - d_clip
            dd_tot = d_next - d_0
            max_alg_closure_err = max(max_alg_closure_err, float(np.max(np.abs(dd_tot - (dd_raw + dd_clip + dd_cap)))))

            iv_raw_list.append(dd_raw)
            iv_clip_list.append(dd_clip)
            iv_cap_list.append(dd_cap)
            ep_raw_acc += dd_raw
            ep_clip_acc += dd_clip
            ep_cap_acc += dd_cap

            W = W_next
            prev_v_lyap = v_lyap_now

        mean_r_end = float(np.mean(r_ep_hist[-50:]))
        s_ep = math.exp(-mean_r_end / 2.5)
        s_ema = 0.85 * s_ema + 0.15 * s_ep

        ep_raw_list.append(ep_raw_acc)
        ep_clip_list.append(ep_clip_acc)
        ep_cap_list.append(ep_cap_acc)

        sigma_raw_rms = float(math.sqrt(np.mean(ep_raw_acc * ep_raw_acc)))
        b_min = float(np.min(h_start) / (sigma_raw_rms + 1e-6))
        b_mean = float(np.mean(h_start) / (sigma_raw_rms + 1e-6))

        # Nearest probe checkpoint (every 5 eps)
        p_bin = ((ep - 1) // 5) * 5
        next_p_bin = min(n_train_episodes, p_bin + 5)
        alpha_pre = float(probe_by_ep[p_bin]["max_real_eig_kv0"]) if p_bin in probe_by_ep else None
        alpha_next = float(probe_by_ep[next_p_bin]["max_real_eig_kv0"]) if next_p_bin in probe_by_ep else None

        ep_logs.append({
            "episode": ep,
            "mean_r_last50": mean_r_end,
            "s_ep": float(s_ep),
            "s_ema": float(s_ema),
            "eta_ratio": float(eta_eff / eta0),
            "sigma_xi_ratio": float(sigma_xi_eff / sigma_xi0),
            "h_min": float(np.min(h_start)),
            "h_mean": float(np.mean(h_start)),
            "sigma_d_raw_rms": sigma_raw_rms,
            "B_min": b_min,
            "B_mean": b_mean,
            "clip0_frac_ep": float(clip0_ep / (150.0 * 16.0)),
            "cap_frac_ep": float(cap_ep / (150.0 * 4.0)),
            "norm_dd_raw": float(np.linalg.norm(ep_raw_acc)),
            "norm_dd_proj": float(np.linalg.norm(ep_clip_acc + ep_cap_acc)),
            "alpha_pre_probe": alpha_pre,
            "alpha_next_probe": alpha_next,
        })

        if ep in eval_checkpoints:
            ev = _eval_spiking_arm_with_J(runner, W=W, starts=starts_eval, n_intervals=n_eval_intervals)
            jac_c = probe_by_ep[ep] if ep in probe_by_ep else _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            intermediate_evals.append({
                "arm": arm_name,
                "episode": ep,
                "alpha": float(jac_c["max_real_eig_kv0"]),
                "kp_iso": float(jac_c["kp_iso"]),
                "kd_iso": float(jac_c["kd_iso"]),
                "normative_J_mean": float(ev["normative_J_mean"]),
                "acquisition_rate": float(ev["acquisition_rate"]),
                "sustained_fixation_rate": float(ev["sustained_fixation_rate"]),
                "mean_occupancy": float(ev["mean_occupancy"]),
            })

    parity_err = float(np.max(np.abs(W - sealed_W))) if sealed_W is not None else 0.0
    if sealed_W is not None and parity_err > 1e-9:
        raise RuntimeError(f"Exact replay parity failed on {arm_name}: {parity_err}")

    return {
        "arm_name": arm_name,
        "parity_max_abs_diff": parity_err,
        "max_algebraic_closure_err": max_alg_closure_err,
        "interval_var_decomp": _var_decomp(np.asarray(iv_raw_list), np.asarray(iv_clip_list), np.asarray(iv_cap_list)),
        "episode_var_decomp": _var_decomp(np.asarray(ep_raw_list), np.asarray(ep_clip_list), np.asarray(ep_cap_list)),
        "episode_logs": ep_logs,
        "intermediate_evals": intermediate_evals,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    ls_data = json.loads((ROOT / "results/fixation_boat/stage1_learning_stability_study_2025.json").read_text(encoding="utf-8"))
    tsf_data = json.loads((ROOT / "results/fixation_boat/stage1_timescale_factorial_2025.json").read_text(encoding="utf-8"))
    auto_data = json.loads((ROOT / "results/fixation_boat/stage1_autonomous_damping_study_2025.json").read_text(encoding="utf-8"))

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)

    n_train_ep = 5 if args.smoke else 120
    n_eval_intervals = 150 if args.smoke else 500
    n_starts_eval = 2 if args.smoke else 20
    starts_train = _dev_starts_2025(n_starts=20, radius=5.0)
    starts_eval = _dev_starts_2025(n_starts=n_starts_eval, radius=5.0)

    specs = [
        ("L0_baseline_replay", False, False, False, {20, 60, 100} if not args.smoke else {5}),
        ("L1_opponent_paired_plasticity", True, False, False, set()),
        ("L2_settling_plasticity_anneal", False, True, False, {20, 60, 100} if not args.smoke else {5}),
        ("L3_settling_exploration_anneal", False, False, True, set()),
        ("L4_combined_intervention", True, True, True, set()),
    ]
    arm_audits: dict[str, Any] = {}
    all_ep_logs: list[dict[str, Any]] = []
    inter_evals_all: list[dict[str, Any]] = []

    for aname, opp, a_eta, a_xi, eval_ckpts in specs:
        sealed_W = None if args.smoke else np.asarray(ls_data["arms"][aname]["W"], dtype=np.float64)
        sealed_probes = None if args.smoke else ls_data["arms"][aname]["jacobian_probes"]
        res = _replay_instrumented_arm(
            runner,
            arm_name=aname,
            opp_paired=opp,
            anneal_eta=a_eta,
            anneal_xi=a_xi,
            starts_train=starts_train,
            starts_eval=starts_eval,
            n_train_episodes=n_train_ep,
            n_eval_intervals=n_eval_intervals,
            seed=args.seed + 35,
            sealed_W=sealed_W,
            sealed_probes=sealed_probes,
            eval_checkpoints=eval_ckpts,
        )
        arm_audits[aname] = res
        all_ep_logs.extend([{**r, "arm": aname} for r in res["episode_logs"]])
        inter_evals_all.extend(res["intermediate_evals"])
        epv = res["episode_var_decomp"]
        print(
            f"{aname}: parity={res['parity_max_abs_diff']:.2e} alg_err={res['max_algebraic_closure_err']:.2e} "
            f"var_tot={epv['var_total']:.4f} var_raw={epv['var_raw']:.4f} var_proj={epv['var_proj']:.4f} "
            f"2cov={epv['two_cov_raw_proj']:+.4f} amp={epv['amplification_ratio_tot_over_raw']:.2f}x",
            flush=True,
        )

    # Priority 2: Boundary Reserve B_n Predictor across all 5 arms
    b_min_arr = np.array([r["B_min"] for r in all_ep_logs], dtype=np.float64)
    b_mean_arr = np.array([r["B_mean"] for r in all_ep_logs], dtype=np.float64)
    clip0_arr = np.array([r["clip0_frac_ep"] for r in all_ep_logs], dtype=np.float64)
    rho_min, p_min = spearmanr(b_min_arr, clip0_arr)
    rho_mean, p_mean = spearmanr(b_mean_arr, clip0_arr)

    low_b = [r for r in all_ep_logs if r["B_min"] < 1.0]
    high_b = [r for r in all_ep_logs if r["B_min"] >= 1.0]
    next_instab_low = float(np.mean([r["alpha_next_probe"] >= -1e-6 for r in low_b if r["alpha_next_probe"] is not None])) if any(r["alpha_next_probe"] is not None for r in low_b) else None
    next_instab_high = float(np.mean([r["alpha_next_probe"] >= -1e-6 for r in high_b if r["alpha_next_probe"] is not None])) if any(r["alpha_next_probe"] is not None for r in high_b) else None

    priority2_reserve = {
        "n_episodes_pooled": len(all_ep_logs),
        "spearman_B_min_vs_clip0": {"rho": float(rho_min), "p": float(p_min)},
        "spearman_B_mean_vs_clip0": {"rho": float(rho_mean), "p": float(p_mean)},
        "n_B_min_lt_1": len(low_b),
        "n_B_min_ge_1": len(high_b),
        "mean_clip0_given_B_min_lt_1": float(np.mean([r["clip0_frac_ep"] for r in low_b])) if low_b else 0.0,
        "mean_clip0_given_B_min_ge_1": float(np.mean([r["clip0_frac_ep"] for r in high_b])) if high_b else 0.0,
        "next_probe_instability_given_B_min_lt_1": next_instab_low,
        "next_probe_instability_given_B_min_ge_1": next_instab_high,
    }

    # Priority 3: S vs F across all 20 terminal arms + 6 intermediate checkpoints
    controllers_sf: list[dict[str, Any]] = []
    for k, v in auto_data["part2_autonomous_damping_kv0_arms"].items():
        fj = v["final_jacobian"]
        controllers_sf.append({
            "id": f"auto::{k}",
            "alpha": float(fj["max_real_eig_kv0"]),
            "kp_iso": float(fj["kp_iso"]),
            "kd_iso": float(fj["kd_iso"]),
            "normative_J_mean": None,
            "acquisition_rate": float(v["acquisition_rate"]),
            "sustained_fixation_rate": float(v["sustained_fixation_rate"]),
        })
    for k, v in tsf_data["factorial_3x3_arms"].items():
        fj = v["final_jacobian"]
        controllers_sf.append({
            "id": f"tsf::{k}",
            "alpha": float(fj["max_real_eig_kv0"]),
            "kp_iso": float(fj["kp_iso"]),
            "kd_iso": float(fj["kd_iso"]),
            "normative_J_mean": float(v["normative_J_mean"]),
            "acquisition_rate": float(v["acquisition_rate"]),
            "sustained_fixation_rate": float(v["sustained_fixation_rate"]),
        })
    for k, v in ls_data["arms"].items():
        fj = v["jacobian_probes"][-1]
        est = v["estimands"]
        controllers_sf.append({
            "id": f"ls::{k}",
            "alpha": float(fj["max_real_eig_kv0"]),
            "kp_iso": float(fj["kp_iso"]),
            "kd_iso": float(fj["kd_iso"]),
            "normative_J_mean": float(est["normative_J_mean"]),
            "acquisition_rate": float(est["acquisition_rate"]),
            "sustained_fixation_rate": float(est["sustained_fixation_rate"]),
        })
    for ie in inter_evals_all:
        controllers_sf.append({
            "id": f"ckpt::{ie['arm']}@ep{ie['episode']}",
            "alpha": ie["alpha"],
            "kp_iso": ie["kp_iso"],
            "kd_iso": ie["kd_iso"],
            "normative_J_mean": ie["normative_J_mean"],
            "acquisition_rate": ie["acquisition_rate"],
            "sustained_fixation_rate": ie["sustained_fixation_rate"],
        })

    in_S = [c for c in controllers_sf if c["alpha"] < -1e-6]
    in_F_task = [c for c in in_S if c["sustained_fixation_rate"] >= 0.50]
    in_F_exp = [c for c in in_S if c["sustained_fixation_rate"] >= 0.10]
    priority3_sf = {
        "n_controllers_total": len(controllers_sf),
        "n_in_S_hurwitz": len(in_S),
        "n_in_F_task_sust_ge_0p50": len(in_F_task),
        "n_in_F_exp_sust_ge_0p10": len(in_F_exp),
        "controllers": controllers_sf,
    }

    # Priority 4: Annealing trigger audit (L2 & L3)
    l2_logs = arm_audits["L2_settling_plasticity_anneal"]["episode_logs"]
    ep_eta_lt_075 = next((r["episode"] for r in l2_logs if r["eta_ratio"] < 0.75), None)
    ep_eta_lt_050 = next((r["episode"] for r in l2_logs if r["eta_ratio"] < 0.50), None)
    priority4_anneal = {
        "L2_first_ep_eta_lt_075": ep_eta_lt_075,
        "L2_first_ep_eta_lt_050": ep_eta_lt_050,
        "L2_min_eta_ratio": float(min(r["eta_ratio"] for r in l2_logs)),
        "L2_final_eta_ratio": float(l2_logs[-1]["eta_ratio"]),
        "L2_intermediate_evals": arm_audits["L2_settling_plasticity_anneal"]["intermediate_evals"],
        "L0_intermediate_evals": arm_audits["L0_baseline_replay"]["intermediate_evals"],
    }

    # Priority 5: Conditional learning dynamics (pre-entry alpha>=0 vs inside-S alpha<0)
    pre_s = [r for r in all_ep_logs if r["alpha_pre_probe"] is not None and r["alpha_pre_probe"] >= -1e-6]
    in_s_ep = [r for r in all_ep_logs if r["alpha_pre_probe"] is not None and r["alpha_pre_probe"] < -1e-6]
    priority5_cond = {
        "n_episodes_pre_S": len(pre_s),
        "n_episodes_in_S": len(in_s_ep),
        "mean_norm_dd_raw_pre_S": float(np.mean([r["norm_dd_raw"] for r in pre_s])) if pre_s else 0.0,
        "mean_norm_dd_raw_in_S": float(np.mean([r["norm_dd_raw"] for r in in_s_ep])) if in_s_ep else 0.0,
        "mean_norm_dd_proj_pre_S": float(np.mean([r["norm_dd_proj"] for r in pre_s])) if pre_s else 0.0,
        "mean_norm_dd_proj_in_S": float(np.mean([r["norm_dd_proj"] for r in in_s_ep])) if in_s_ep else 0.0,
        "mean_clip0_pre_S": float(np.mean([r["clip0_frac_ep"] for r in pre_s])) if pre_s else 0.0,
        "mean_clip0_in_S": float(np.mean([r["clip0_frac_ep"] for r in in_s_ep])) if in_s_ep else 0.0,
    }

    if args.smoke:
        print("PROJECTION_RESERVE_SMOKE_OK", flush=True)
        return

    payload = {
        "schema": "jomission.fixation_boat.stage1_projection_and_reserve_audit_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "k_v_autonomous_learning_and_eval": 0.0,
        "jit_equivalence_check": jit_eq,
        "priority1_projection_variance_by_arm": {
            k: {
                "parity_max_abs_diff": v["parity_max_abs_diff"],
                "max_algebraic_closure_err": v["max_algebraic_closure_err"],
                "interval_var_decomp": v["interval_var_decomp"],
                "episode_var_decomp": v["episode_var_decomp"],
            }
            for k, v in arm_audits.items()
        },
        "priority2_boundary_reserve_Bn": priority2_reserve,
        "priority3_S_vs_F_correspondence": priority3_sf,
        "priority4_annealing_trigger_audit": priority4_anneal,
        "priority5_conditional_learning_dynamics": priority5_cond,
        "total_gpu_wall_s": float(time.perf_counter() - t0),
    }
    out_path = ROOT / "results/fixation_boat/stage1_projection_and_reserve_audit_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_gpu_wall_s={payload['total_gpu_wall_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
