#!/usr/bin/env python3
"""Fail-closed single-shot prospective confirmation runner for SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.

STRICTLY REFUSES to execute reserved confirmation seeds 9901..9930 unless:
  1. ``--owner-authorized-sha`` is supplied (40 hex chars);
  2. It matches a signed, non-placeholder ``Authorized Commit SHA:`` in the spec;
  3. Either it equals ``git rev-parse HEAD`` or (avoiding the git self-hash paradox)
     it equals ``git rev-parse HEAD~1`` and the signature-only tip commit modified
     ONLY ``docs/programme/SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md``;
  4. The target immutable receipt path does not already exist.

Use ``--dry-run-check`` to verify spec SHA-256, seed disjointness, budgets, and
fail-closed refusal behavior WITHOUT executing any confirmation seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jaxfne  # noqa: E402
from jomission.biophysics_identifiability import (  # noqa: E402
    BOUNDS_ADEX_6,
    DT_MS,
    SIGMA_T_MS,
    SIGMA_V_MV,
    T_MS,
    THETA_TRUE,
    actual_spike_times_ms,
    git_head,
    make_trial_battery_kernels,
    run_equal_budget_lm,
)

SPEC_PATH = REPO_ROOT / "docs" / "programme" / "SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md"
SPEC_REL = "docs/programme/SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md"
RECEIPT_PATH = REPO_ROOT / "works" / "biophys-oed" / "data" / "biophys_oed2_prospective_confirm_v1.json"

SEEDS_HC1 = list(range(9901, 9911))
SEEDS_HC2 = list(range(9911, 9921))
SEEDS_HC3 = list(range(9921, 9931))
ALL_CONFIRM_SEEDS = SEEDS_HC1 + SEEDS_HC2 + SEEDS_HC3
DEV_SEED_RANGE = set(range(9301, 9900))

REGIME_FS = np.array([14.0, 120.0, 0.8, 18.0, 75.0, 1.6], dtype=np.float64)
REGIME_RS_STRONG = np.array([8.0, 260.0, 3.8, 110.0, 220.0, 2.5], dtype=np.float64)

# Reparameterized 7-parameter adaptive E-I circuit: kappa_a = g_a * b_a
CIRC7_PARAMS = ("w_EE", "w_EI", "w_IE", "w_II", "tau_E_ms", "kappa_a", "tau_a_ms")
THETA_CIRC7_TRUE = np.array([1.2, 1.5, 1.1, 0.6, 15.0, 0.8 * 0.4, 120.0], dtype=np.float64)


def _spec_sha256() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def _parse_signed_sha(spec_text: str) -> str | None:
    m = re.search(r"Authorized Commit SHA:\**\s*`([0-9a-f]{40})`", spec_text)
    return m.group(1) if m else None


def _git_out(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True).strip()


def check_authorization_gate(owner_sha: str | None) -> tuple[bool, str]:
    if not owner_sha or not re.fullmatch(r"[0-9a-f]{40}", owner_sha):
        return False, "REFUSED: --owner-authorized-sha missing or not a 40-char lowercase hex SHA."
    head_sha = git_head(REPO_ROOT)
    signed = _parse_signed_sha(SPEC_PATH.read_text(encoding="utf-8"))
    if signed is None:
        return False, "REFUSED: SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md is UNSIGNED (placeholder SHA)."
    if signed != owner_sha:
        return False, f"REFUSED: spec signed SHA ({signed[:8]}) != --owner-authorized-sha ({owner_sha[:8]})."
    if owner_sha != head_sha:
        parent_sha = _git_out("rev-parse", "HEAD~1")
        changed = [p for p in _git_out("diff", "--name-only", "HEAD~1", "HEAD").splitlines() if p]
        if owner_sha != parent_sha or changed != [SPEC_REL]:
            return (
                False,
                f"REFUSED: --owner-authorized-sha ({owner_sha[:8]}) != HEAD ({head_sha[:8]}) "
                f"and is not a signature-only parent commit (parent={parent_sha[:8]}, changed={changed}).",
            )
    if RECEIPT_PATH.exists():
        return False, f"REFUSED: immutable receipt already exists at {RECEIPT_PATH}."
    return True, "AUTHORIZED"


def _np_clip_v(v: np.ndarray, v_cap: float = -46.0, beta: float = 0.5) -> np.ndarray:
    z = beta * (v_cap - v)
    return v_cap - np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0)))) / beta


def _build_train_protocols(dt_ms: float = DT_MS) -> dict[str, np.ndarray]:
    n = int(round(T_MS / dt_ms))
    t = np.arange(n, dtype=np.float64) * dt_ms
    return {
        "S1_sub": np.where((t >= 20.0) & (t < 160.0), 120.0, 0.0),
        "S2_hyper": np.where((t >= 20.0) & (t < 90.0), -120.0, np.where((t >= 90.0) & (t < 170.0), 160.0, 0.0)),
        "S3_supra": np.where((t >= 20.0) & (t < 170.0), 260.0, 0.0),
        "S4_ramp": np.where((t >= 10.0) & (t < 180.0), 240.0 * (t - 10.0) / 170.0, 0.0),
        "S5_dp": np.where(((t >= 20.0) & (t < 55.0)) | ((t >= 95.0) & (t < 130.0)), 320.0, 0.0),
        "S7_chirp": 150.0 + 130.0 * np.sin(2.0 * np.pi * (5.0 * t + 17.5 * (t ** 2) / T_MS) * 1e-3),
    }


def _build_unseen_protocols(dt_ms: float = DT_MS) -> dict[str, np.ndarray]:
    n = int(round(T_MS / dt_ms))
    t = np.arange(n, dtype=np.float64) * dt_ms
    return {
        "U2_chirp_down": 145.0 + 100.0 * np.sin(2.0 * np.pi * (35.0 * t - 12.0 * (t ** 2) / T_MS) * 1e-3),
        "U3_double_ramp": np.where(t < 100.0, 220.0 * (t / 100.0), 220.0 * (2.0 - t / 100.0)),
        "U4_sub_burst_sub": np.where(
            (t >= 15.0) & (t < 65.0), 95.0,
            np.where((t >= 65.0) & (t < 115.0), 290.0, np.where((t >= 115.0) & (t < 175.0), 75.0, 0.0)),
        ),
        "U5_biphasic": np.where(
            (t >= 20.0) & (t < 45.0), 280.0,
            np.where(
                (t >= 45.0) & (t < 70.0), -110.0,
                np.where((t >= 100.0) & (t < 125.0), 260.0, np.where((t >= 125.0) & (t < 150.0), -90.0, 0.0)),
            ),
        ),
    }


def _rate_perturbations(n_steps: int = 800, dt_ms: float = 0.5) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t = np.arange(n_steps, dtype=np.float64) * dt_ms
    p1 = (np.where((t >= 60.0) & (t < 320.0), 2.5, 0.5), np.full(n_steps, 0.4))
    p4_e = np.where((t >= 40.0) & (t < 200.0), 2.8, np.where((t >= 200.0) & (t < 360.0), 1.4, 0.4))
    p4_i = np.where((t >= 120.0) & (t < 300.0), 2.2, 0.3)
    return {
        "P1_E_step": p1,
        "P4_paired_E_I_protocol": (p4_e, p4_i),
    }


@jax.jit
def _sim_ei_rate_7param(eta: jax.Array, ie_ext: jax.Array, ii_ext: jax.Array, dt_ms: float = 0.5):
    """Reparameterized full-rank 7-param adaptive E-I circuit (kappa_a = g_a * b_a)."""
    w_ee, w_ei, w_ie, w_ii, tau_e, kappa_a, tau_a = jnp.exp(eta)
    tau_i = 10.0

    def _step(st, inp):
        r_e, r_i, a_tilde = st
        u_e, u_i = inp
        in_e = w_ee * r_e - w_ei * r_i - kappa_a * a_tilde + u_e
        in_i = w_ie * r_e - w_ii * r_i + u_i
        f_e = jax.nn.softplus(in_e * 2.0) / 2.0
        f_i = jax.nn.softplus(in_i * 2.0) / 2.0
        r_e_n = r_e + dt_ms * (-r_e + f_e) / tau_e
        r_i_n = r_i + dt_ms * (-r_i + f_i) / tau_i
        a_n = a_tilde + dt_ms * (-a_tilde + r_e) / tau_a
        return (r_e_n, r_i_n, a_n), (r_e_n, r_i_n)

    _, (re_tr, ri_tr) = jax.lax.scan(
        _step, (jnp.array(0.2), jnp.array(0.2), jnp.array(0.0)), (ie_ext, ii_ext)
    )
    return re_tr[::10], ri_tr[::10]


def _paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray, *, boot_seed: int = 20261228) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    med = float(np.median(diffs))
    rng = np.random.default_rng(boot_seed)
    boot_meds = np.empty(10000, dtype=np.float64)
    n = diffs.size
    for i in range(10000):
        boot_meds[i] = np.median(diffs[rng.integers(0, n, size=n)])
    if np.allclose(diffs, 0.0):
        stat, p_val = 0.0, 1.0
    else:
        w = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        stat, p_val = float(w.statistic), float(w.pvalue)
    return {
        "n": int(n),
        "median_diff_a_minus_b": med,
        "mean_diff_a_minus_b": float(np.mean(diffs)),
        "ci95_boot_low": float(np.percentile(boot_meds, 2.5)),
        "ci95_boot_high": float(np.percentile(boot_meds, 97.5)),
        "wilcoxon_stat": stat,
        "p_two_sided": p_val,
        "n_a_lt_b": int(np.sum(diffs < 0.0)),
        "n_a_gt_b": int(np.sum(diffs > 0.0)),
    }


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = float(running)
    return out


def _run_adex_battery_seeds(
    i_batch: np.ndarray,
    theta_true: np.ndarray,
    algo: str,
    seeds: list[int],
    max_evals: int,
    sim_b,
    jac_raw,
    jac_clip,
    *,
    init_half_width: float = 0.35,
) -> dict[str, Any]:
    eta0 = np.log(theta_true)
    i_j = jnp.asarray(i_batch, dtype=jnp.float64)
    v_c, s_c, d_c = sim_b(jnp.asarray(eta0), i_j)
    v_np, s_np, d_np = np.asarray(v_c), np.asarray(s_c), np.asarray(d_c)
    use_clip = algo != "A1_raw_lm"
    jac_fn = jac_clip if use_clip else jac_raw
    per_seed = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        targets = []
        for ti in range(i_batch.shape[0]):
            vr = v_np[ti][::5] + rng.normal(0.0, SIGMA_V_MV, size=v_np[ti][::5].shape)
            vc = _np_clip_v(v_np[ti])[::5] + rng.normal(0.0, SIGMA_V_MV, size=v_np[ti][::5].shape)
            ts = actual_spike_times_ms(s_np[ti], d_np[ti], dt_ms=DT_MS)
            if ts.size > 0:
                ts = np.clip(ts + rng.normal(0.0, SIGMA_T_MS, size=ts.shape), 0.0, T_MS)
            targets.append({"v_raw": vr, "v_clip": vc, "t_spk": ts, "n_spk": int(ts.size)})
        init_rng = np.random.default_rng(sd + 10000)
        eta_init = eta0 + init_rng.uniform(-init_half_width, init_half_width, size=6)
        t0 = time.perf_counter()
        res = run_equal_budget_lm(
            algo,
            eta_init,
            BOUNDS_ADEX_6,
            i_j,
            targets,
            sim_b,
            jac_fn,
            dt_ms=DT_MS,
            v_stride=5,
            max_fwd_equiv_evals=max_evals,
            use_clipped_target=use_clip,
            seed=sd + 20000,
        )
        wall = time.perf_counter() - t0
        rel = np.abs(res["theta_hat"] - theta_true) / theta_true * 100.0
        per_seed.append({
            "seed": sd,
            "mean_rel_err_pct": float(np.mean(rel)),
            "max_rel_err_pct": float(np.max(rel)),
            "converged": bool(res["converged"]),
            "fwd_equiv_evals": int(res["fwd_equiv_evals"]),
            "wall_s": float(wall),
            "theta_hat": [float(x) for x in res["theta_hat"]],
        })
    errs = np.array([r["mean_rel_err_pct"] for r in per_seed], dtype=np.float64)
    return {
        "algo": algo,
        "max_fwd_equiv_evals": max_evals,
        "mean_rel_err_pct": float(np.mean(errs)),
        "median_rel_err_pct": float(np.median(errs)),
        "p90_rel_err_pct": float(np.percentile(errs, 90)),
        "converged_frac": float(np.mean([r["converged"] for r in per_seed])),
        "mean_fwd_equiv_evals": float(np.mean([r["fwd_equiv_evals"] for r in per_seed])),
        "total_wall_s": float(np.sum([r["wall_s"] for r in per_seed])),
        "per_seed": per_seed,
    }


def _run_hc3_condition(
    pert_name: str,
    obs_name: str,
    seeds: list[int],
    *,
    maxfev: int = 180,
    sigma_obs: float = 0.05,
) -> dict[str, Any]:
    perts = _rate_perturbations()
    ie, ii = perts[pert_name]
    ie_j, ii_j = jnp.asarray(ie, dtype=jnp.float64), jnp.asarray(ii, dtype=jnp.float64)
    eta0 = np.log(THETA_CIRC7_TRUE)

    def _obs(eta: jax.Array) -> jax.Array:
        re_s, ri_s = _sim_ei_rate_7param(eta, ie_j, ii_j)
        if obs_name == "O1_E_rate_only":
            return re_s
        return jnp.concatenate([re_s, ri_s])

    y_clean = np.asarray(_obs(jnp.asarray(eta0)), dtype=np.float64)
    models = {
        "M_full": [0, 1, 2, 3, 4, 5, 6],
        "M_no_adapt": [0, 1, 2, 3, 4],        # kappa_a = 0
        "M_no_I_rec": [0, 1, 2, 4, 5, 6],     # w_II = 0
        "M_fast_E_fixed": [0, 1, 2, 3, 5, 6], # tau_E = 5 ms
    }
    per_seed = []
    t0 = time.perf_counter()
    for sd in seeds:
        rng = np.random.default_rng(sd)
        y_obs = y_clean + rng.normal(0.0, sigma_obs, size=y_clean.shape)
        rmses: dict[str, float] = {}
        evals: dict[str, int] = {}
        for mname, active in models.items():
            x0 = eta0[active] + rng.uniform(-0.15, 0.15, size=len(active))
            bnds = [(float(eta0[j] - 1.5), float(eta0[j] + 1.5)) for j in active]

            def _obj(x, _m=mname, _a=active):
                e = eta0.copy()
                if _m == "M_no_adapt":
                    e[5] = -20.0
                elif _m == "M_no_I_rec":
                    e[3] = -20.0
                elif _m == "M_fast_E_fixed":
                    e[4] = np.log(5.0)
                for k, j in enumerate(_a):
                    e[j] = x[k]
                pred = np.asarray(_obs(jnp.asarray(e)), dtype=np.float64)
                return float(np.mean(((pred - y_obs) / sigma_obs) ** 2))

            res = minimize(_obj, x0, method="Powell", bounds=bnds, options={"maxfev": maxfev, "ftol": 1e-4})
            rmses[mname] = float(np.sqrt(res.fun) * sigma_obs)
            evals[mname] = int(res.nfev)
        min_abl = min(rmses["M_no_adapt"], rmses["M_no_I_rec"], rmses["M_fast_E_fixed"])
        per_seed.append({
            "seed": sd,
            "rmses": rmses,
            "evals": evals,
            "sep_gap": float(min_abl - rmses["M_full"]),
        })
    gaps = np.array([r["sep_gap"] for r in per_seed], dtype=np.float64)
    return {
        "perturbation": pert_name,
        "observable": obs_name,
        "maxfev": maxfev,
        "mean_sep_gap": float(np.mean(gaps)),
        "median_sep_gap": float(np.median(gaps)),
        "p90_sep_gap": float(np.percentile(gaps, 90)),
        "wall_s": float(time.perf_counter() - t0),
        "per_seed": per_seed,
    }


def dry_run_check() -> dict[str, object]:
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    overlap = sorted(set(ALL_CONFIRM_SEEDS) & DEV_SEED_RANGE)
    signed = _parse_signed_sha(spec_text)
    ok_empty, msg_empty = check_authorization_gate(None)
    return {
        "mode": "dry_run_check_only_zero_seeds_executed",
        "spec_path": SPEC_REL,
        "spec_sha256": _spec_sha256(),
        "spec_signed": signed is not None,
        "head_sha": git_head(REPO_ROOT),
        "receipt_path": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
        "n_confirm_seeds": len(ALL_CONFIRM_SEEDS),
        "seed_allocation": {"H-C1": [9901, 9910], "H-C2": [9911, 9920], "H-C3": [9921, 9930]},
        "overlap_with_dev_9301_9899": overlap,
        "budgets_fwd_equiv": {"H-C1": 700, "H-C2": 600, "H-C3_powell": 180},
        "multiplicity": "Holm-Bonferroni (m=3 paired two-sided Wilcoxon, alpha=0.05)",
        "immutable_receipt_exists": RECEIPT_PATH.exists(),
        "fail_closed_without_owner_sha": (not ok_empty),
        "fail_closed_message": msg_empty,
    }


def execute_confirmation(owner_sha: str) -> dict[str, Any]:
    t_total = time.perf_counter()
    p_train = _build_train_protocols()
    p_unseen = _build_unseen_protocols()

    i_dpe = np.stack([p_train["S1_sub"], p_train["S2_hyper"], p_train["S4_ramp"]], axis=0)
    i_dopt = np.stack([p_train["S3_supra"], p_train["S5_dp"], p_train["S7_chirp"]], axis=0)
    sim_b, jac_raw = make_trial_battery_kernels(i_dpe, dt_ms=DT_MS, v_stride=5, use_clipped=False)
    _, jac_clip = make_trial_battery_kernels(i_dpe, dt_ms=DT_MS, v_stride=5, use_clipped=True)

    # --- H-C1 (9901..9910): A5_multistart_clipped_lm vs A1_raw_lm on D_per_energy ---
    print("Running H-C1 (seeds 9901..9910)...", flush=True)
    hc1_a5 = _run_adex_battery_seeds(i_dpe, THETA_TRUE, "A5_multistart_clipped_lm", SEEDS_HC1, 700, sim_b, jac_raw, jac_clip)
    hc1_a1 = _run_adex_battery_seeds(i_dpe, THETA_TRUE, "A1_raw_lm", SEEDS_HC1, 700, sim_b, jac_raw, jac_clip)
    hc1_a2 = _run_adex_battery_seeds(i_dpe, THETA_TRUE, "A2_clipped_lm", SEEDS_HC1, 700, sim_b, jac_raw, jac_clip)
    hc1_dopt_a5 = _run_adex_battery_seeds(i_dopt, THETA_TRUE, "A5_multistart_clipped_lm", SEEDS_HC1, 700, sim_b, jac_raw, jac_clip)
    hc1_test = _paired_wilcoxon_stats(
        np.array([r["mean_rel_err_pct"] for r in hc1_a5["per_seed"]]),
        np.array([r["mean_rel_err_pct"] for r in hc1_a1["per_seed"]]),
        boot_seed=990101,
    )
    hc1_a5_vs_a2 = _paired_wilcoxon_stats(
        np.array([r["mean_rel_err_pct"] for r in hc1_a5["per_seed"]]),
        np.array([r["mean_rel_err_pct"] for r in hc1_a2["per_seed"]]),
        boot_seed=990102,
    )

    # Repeat determinism check on seed 9901
    hc1_rep = _run_adex_battery_seeds(i_dpe, THETA_TRUE, "A5_multistart_clipped_lm", [9901], 700, sim_b, jac_raw, jac_clip)
    rep_diff = abs(hc1_rep["per_seed"][0]["mean_rel_err_pct"] - hc1_a5["per_seed"][0]["mean_rel_err_pct"])

    # --- H-C2 (9911..9920): E_optimal (U2,U4,U5) vs D_optimal (U2,U3,U4) on Regime_Test_FS ---
    print("Running H-C2 (seeds 9911..9920)...", flush=True)
    i_eopt = np.stack([p_unseen["U2_chirp_down"], p_unseen["U4_sub_burst_sub"], p_unseen["U5_biphasic"]], axis=0)
    i_dopt_u = np.stack([p_unseen["U2_chirp_down"], p_unseen["U3_double_ramp"], p_unseen["U4_sub_burst_sub"]], axis=0)
    hc2_fs_e = _run_adex_battery_seeds(i_eopt, REGIME_FS, "A2_clipped_lm", SEEDS_HC2, 600, sim_b, jac_raw, jac_clip)
    hc2_fs_d = _run_adex_battery_seeds(i_dopt_u, REGIME_FS, "A2_clipped_lm", SEEDS_HC2, 600, sim_b, jac_raw, jac_clip)
    hc2_rs_e = _run_adex_battery_seeds(i_eopt, REGIME_RS_STRONG, "A2_clipped_lm", SEEDS_HC2, 600, sim_b, jac_raw, jac_clip)
    hc2_rs_d = _run_adex_battery_seeds(i_dopt_u, REGIME_RS_STRONG, "A2_clipped_lm", SEEDS_HC2, 600, sim_b, jac_raw, jac_clip)
    hc2_test = _paired_wilcoxon_stats(
        np.array([r["mean_rel_err_pct"] for r in hc2_fs_e["per_seed"]]),
        np.array([r["mean_rel_err_pct"] for r in hc2_fs_d["per_seed"]]),
        boot_seed=991101,
    )

    # --- H-C3 (9921..9930): 7-param kappa_a = g_a*b_a P4xO2 vs P1xO1 ---
    print("Running H-C3 (seeds 9921..9930)...", flush=True)
    hc3_p4_o2 = _run_hc3_condition("P4_paired_E_I_protocol", "O2_E_and_I_rates", SEEDS_HC3, maxfev=180)
    hc3_p1_o1 = _run_hc3_condition("P1_E_step", "O1_E_rate_only", SEEDS_HC3, maxfev=180)
    hc3_test = _paired_wilcoxon_stats(
        np.array([r["sep_gap"] for r in hc3_p4_o2["per_seed"]]),
        np.array([r["sep_gap"] for r in hc3_p1_o1["per_seed"]]),
        boot_seed=992101,
    )

    # Holm-Bonferroni multiplicity (m=3)
    p_holm = _holm_adjust({
        "H-C1": hc1_test["p_two_sided"],
        "H-C2": hc2_test["p_two_sided"],
        "H-C3": hc3_test["p_two_sided"],
    })
    hc1_test["p_holm_m3"] = p_holm["H-C1"]
    hc2_test["p_holm_m3"] = p_holm["H-C2"]
    hc3_test["p_holm_m3"] = p_holm["H-C3"]

    payload = {
        "schema_version": "jaxfne_research.biophys_oed2_prospective_confirm.v1",
        "spec_path": SPEC_REL,
        "spec_sha256": _spec_sha256(),
        "head_sha": git_head(REPO_ROOT),
        "owner_authorized_sha": owner_sha,
        "jaxfne_version": jaxfne.__version__,
        "jax_version": jax.__version__,
        "platform": jax.default_backend(),
        "float64_enabled": bool(jax.config.jax_enable_x64),
        "empirical_omission_data_accessed": False,
        "retired_block5_custom_criterion_used": False,
        "seeds": {"H-C1": SEEDS_HC1, "H-C2": SEEDS_HC2, "H-C3": SEEDS_HC3},
        "repeat_check_seed9901_max_abs_diff_pct": float(rep_diff),
        "total_wall_s": float(time.perf_counter() - t_total),
        "primary_summary": {
            "H-C1_A5_minus_A1_err_pct": hc1_test,
            "H-C2_Eopt_minus_Dopt_FS_err_pct": hc2_test,
            "H-C3_P4O2_minus_P1O1_sep_gap": hc3_test,
        },
        "H-C1": {
            "A5_multistart_clipped_lm_D_per_energy": hc1_a5,
            "A1_raw_lm_D_per_energy": hc1_a1,
            "A2_clipped_lm_D_per_energy_secondary": hc1_a2,
            "A5_D_optimal_secondary": hc1_dopt_a5,
            "secondary_A5_minus_A2": hc1_a5_vs_a2,
        },
        "H-C2": {
            "Regime_Test_FS_E_optimal": hc2_fs_e,
            "Regime_Test_FS_D_optimal": hc2_fs_d,
            "Regime_Test_RS_StrongAdapt_E_optimal_secondary": hc2_rs_e,
            "Regime_Test_RS_StrongAdapt_D_optimal_secondary": hc2_rs_d,
        },
        "H-C3": {
            "params": list(CIRC7_PARAMS),
            "theta_true": THETA_CIRC7_TRUE.tolist(),
            "P4_paired_E_I_protocol_O2_E_and_I_rates": hc3_p4_o2,
            "P1_E_step_O1_E_rate_only": hc3_p1_o1,
        },
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed OED-2 prospective confirmation runner.")
    parser.add_argument("--dry-run-check", action="store_true", help="Verify protocol and gate without running seeds.")
    parser.add_argument("--owner-authorized-sha", type=str, default=None, help="Exact 40-char signed commit SHA.")
    args = parser.parse_args()

    if args.dry_run_check:
        rep = dry_run_check()
        print(json.dumps(rep, indent=2))
        if rep["overlap_with_dev_9301_9899"] or not rep["fail_closed_without_owner_sha"]:
            return 2
        return 0

    ok, msg = check_authorization_gate(args.owner_authorized_sha)
    if not ok:
        print(msg, file=sys.stderr)
        return 3

    res = execute_confirmation(args.owner_authorized_sha)
    print(f"Wrote immutable confirmation receipt to {RECEIPT_PATH} in {res['total_wall_s']:.2f}s")
    print(json.dumps(res["primary_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
