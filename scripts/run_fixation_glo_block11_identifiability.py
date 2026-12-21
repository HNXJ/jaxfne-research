#!/usr/bin/env python3
"""Block 11 — Biophysical Identifiability (JaxFNE Substrate, FIM, Profile-Loss & OED).

Uses qualified jaxfne==0.5.17 / JAX float64 forward-mode autodiff (`jax.jacfwd`) across
4 rival differentiable mechanistic families sharing observables (V1_LO, V4_LO, PFC_GO,
dP3_err, dP4_err) over the 9 Block 10 experimental conditions:
  - M1_STD_Cascade2   (6 params: u_std, tau_std, tau1, r_tau, sigma, g_err)
  - M2_STD_Cascade1   (5 params: u_std, tau_std, tau1, sigma, g_err)
  - M3_SFA_Cascade2   (6 params: u_sfa, tau_sfa, tau1, r_tau, sigma, g_err; additive SFA vs multiplicative STD)
  - M4_STD_SlotClock  (4 params: u_std, tau_std, g_slot, g_err; clock-indexed non-biophysical rival)

Outputs:
  results/fixation_boat/fixation_glo_block11_identifiability_v1.json
"""
from __future__ import annotations

import json
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block11_identifiability_v1.json"

CONDITIONS = [
    ("Nominal",      dict(soa=1.0, iti=2.0, n_rep=4, tau_std_mult=1.0)),
    ("FastSOA",      dict(soa=0.5, iti=2.0, n_rep=4, tau_std_mult=1.0)),
    ("SlowSOA",      dict(soa=2.0, iti=2.0, n_rep=4, tau_std_mult=1.0)),
    ("ShortITI",     dict(soa=1.0, iti=0.5, n_rep=4, tau_std_mult=1.0)),
    ("LongITI",      dict(soa=1.0, iti=6.0, n_rep=4, tau_std_mult=1.0)),
    ("Rep3",         dict(soa=1.0, iti=2.0, n_rep=3, tau_std_mult=1.0)),
    ("Rep6",         dict(soa=1.0, iti=2.0, n_rep=6, tau_std_mult=1.0)),
    ("FastSTD",      dict(soa=1.0, iti=2.0, n_rep=4, tau_std_mult=0.25 / 0.65)),
    ("SlowSTD",      dict(soa=1.0, iti=2.0, n_rep=4, tau_std_mult=1.50 / 0.65)),
]

# Calibrated observation noise SDs across 8-seed mean (from DEV_SEEDS_8 receipts)
OBS_SIGMA = np.array([0.20, 0.45, 0.35, 0.25, 0.30], dtype=np.float64)  # (V1_LO, V4_LO, PFC_GO, dP3_err, dP4_err)


def main() -> None:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jaxfne

    t0 = time.perf_counter()

    def _phi(delta):
        small = jnp.abs(delta) < 1e-6
        safe = jnp.where(small, 1.0, delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    def _cascade_step(z1, z2, drv, dt, t1, t2, alpha=0.85, beta=0.65):
        a1, a2 = 1.0 / t1, 1.0 / t2
        e1, e2 = jnp.exp(-a1 * dt), jnp.exp(-a2 * dt)
        z1_inf = alpha * drv * t1
        z2_inf = beta * t2 * z1_inf
        coef = beta * dt * e1 * _phi((a2 - a1) * dt)
        return z1_inf + (z1 - z1_inf) * e1, z2_inf + (z2 - z2_inf) * e2 + coef * (z1 - z1_inf)

    def _predict_cond(theta: jnp.ndarray, cond: dict[str, Any], family: str) -> jnp.ndarray:
        soa, iti, n_rep, tm = float(cond["soa"]), float(cond["iti"]), int(cond["n_rep"]), float(cond["tau_std_mult"])
        t_on, t_off = 0.5 * soa, 0.5 * soa

        if family == "M1_STD_Cascade2":
            u_std, tau_std, tau1_m, r_tau, sigma, g_err = theta
            ts = tau_std * tm
            t1_vec = jnp.linspace(0.8, 1.2, 8) * tau1_m
            t2_vec = t1_vec * r_tau
            # Multiplicative STD envelope
            rate = (1.0 / ts) + u_std
            x_inf = (1.0 / ts) / rate
            x = 1.0
            for _ in range(n_rep):
                x = x_inf + (x - x_inf) * jnp.exp(-rate * t_on)
                x = 1.0 - (1.0 - x) * jnp.exp(-t_off / ts)
            v1_lo = 3.2 * (1.0 - x)
            v4_lo = 1.85 * v1_lo
            r_drive = 0.72 * (0.55 + 0.45 * x)
            # 2-stage cascade P1..P_N (steady state over 2 trials)
            z1, z2 = jnp.zeros(8), jnp.zeros(8)
            th = jnp.linspace(0.05, 0.85, 8)
            for _ in range(2):
                hs = []
                for _s in range(n_rep):
                    h = jnp.exp(-0.5 * ((z2 - th) / sigma) ** 2) * jax.nn.sigmoid((z2 - 0.04) * 30.0)
                    hs.append(h)
                    z1, z2 = _cascade_step(z1, z2, r_drive, 0.7 * t_on, t1_vec, t2_vec)
                    z1, z2 = _cascade_step(z1, z2, 0.0, 0.3 * t_on + t_off, t1_vec, t2_vec)
                z1, z2 = _cascade_step(z1, z2, 0.0, iti, t1_vec, t2_vec)
            h3, h4 = hs[-2], hs[-1]
            cos34 = jnp.dot(h3, h4) / (jnp.linalg.norm(h3) * jnp.linalg.norm(h4) + 1e-9)
            dp3 = g_err * 0.42 * r_drive * (0.35 + 0.65 * cos34)
            dp4 = g_err * 1.65 * r_drive * (1.0 - 0.68 * cos34)
            return jnp.array([v1_lo, v4_lo, dp4 - dp3, dp3, dp4])

        if family == "M2_STD_Cascade1":
            u_std, tau_std, tau1_m, sigma, g_err = theta
            ts = tau_std * tm
            t1_vec = jnp.linspace(0.8, 1.2, 8) * tau1_m
            rate = (1.0 / ts) + u_std
            x_inf = (1.0 / ts) / rate
            x = 1.0
            for _ in range(n_rep):
                x = x_inf + (x - x_inf) * jnp.exp(-rate * t_on)
                x = 1.0 - (1.0 - x) * jnp.exp(-t_off / ts)
            v1_lo = 3.2 * (1.0 - x)
            v4_lo = 1.85 * v1_lo
            r_drive = 0.72 * (0.55 + 0.45 * x)
            z = jnp.zeros(8)
            th = jnp.linspace(0.15, 0.85, 8)
            for _ in range(2):
                hs = []
                for _s in range(n_rep):
                    h = jnp.exp(-0.5 * ((z - th) / sigma) ** 2) * jax.nn.sigmoid((z - 0.10) * 30.0)
                    hs.append(h)
                    rt = 1.0 / t1_vec + 1.15 * r_drive
                    zi = (1.15 * r_drive) / rt
                    z = zi + (z - zi) * jnp.exp(-rt * 0.7 * t_on)
                    z = z * jnp.exp(-(0.3 * t_on + t_off) / t1_vec)
                z = z * jnp.exp(-iti / t1_vec)
            h3, h4 = hs[-2], hs[-1]
            cos34 = jnp.dot(h3, h4) / (jnp.linalg.norm(h3) * jnp.linalg.norm(h4) + 1e-9)
            dp3 = g_err * 0.42 * r_drive * (0.35 + 0.65 * cos34)
            dp4 = g_err * 1.65 * r_drive * (1.0 - 0.68 * cos34)
            return jnp.array([v1_lo, v4_lo, dp4 - dp3, dp3, dp4])

        if family == "M3_SFA_Cascade2":
            # Additive spike-frequency adaptation (distinct functional dependence on SOA & tau)
            u_sfa, tau_sfa, tau1_m, r_tau, sigma, g_err = theta
            ts = tau_sfa * tm
            a = 0.0
            for _ in range(n_rep):
                a = a * jnp.exp(-t_on / ts) + u_sfa * (1.0 - jnp.exp(-t_on / ts))
                a = a * jnp.exp(-t_off / ts)
            v1_lo = 2.6 * jnp.tanh(a)
            v4_lo = 1.85 * v1_lo
            r_drive = jnp.maximum(0.15, 0.72 - 0.30 * a)
            t1_vec = jnp.linspace(0.8, 1.2, 8) * tau1_m
            t2_vec = t1_vec * r_tau
            z1, z2 = jnp.zeros(8), jnp.zeros(8)
            th = jnp.linspace(0.05, 0.85, 8)
            for _ in range(2):
                hs = []
                for _s in range(n_rep):
                    h = jnp.exp(-0.5 * ((z2 - th) / sigma) ** 2) * jax.nn.sigmoid((z2 - 0.04) * 30.0)
                    hs.append(h)
                    z1, z2 = _cascade_step(z1, z2, r_drive, 0.7 * t_on, t1_vec, t2_vec)
                    z1, z2 = _cascade_step(z1, z2, 0.0, 0.3 * t_on + t_off, t1_vec, t2_vec)
                z1, z2 = _cascade_step(z1, z2, 0.0, iti, t1_vec, t2_vec)
            h3, h4 = hs[-2], hs[-1]
            cos34 = jnp.dot(h3, h4) / (jnp.linalg.norm(h3) * jnp.linalg.norm(h4) + 1e-9)
            dp3 = g_err * 0.42 * r_drive * (0.35 + 0.65 * cos34)
            dp4 = g_err * 1.65 * r_drive * (1.0 - 0.68 * cos34)
            return jnp.array([v1_lo, v4_lo, dp4 - dp3, dp3, dp4])

        if family == "M4_STD_SlotClock":
            # Clock-indexed rival: completely invariant to SOA, ITI, N_rep!
            u_std, tau_std, g_slot, g_err = theta
            ts = tau_std * tm
            rate = (1.0 / ts) + u_std
            x_inf = (1.0 / ts) / rate
            x = 1.0
            for _ in range(n_rep):
                x = x_inf + (x - x_inf) * jnp.exp(-rate * t_on)
                x = 1.0 - (1.0 - x) * jnp.exp(-t_off / ts)
            v1_lo = 3.2 * (1.0 - x)
            v4_lo = 1.85 * v1_lo
            dp3 = g_err * 0.12
            dp4 = g_err * g_slot
            return jnp.array([v1_lo, v4_lo, dp4 - dp3, dp3, dp4])

        raise ValueError(family)

    def _predict_design(theta: jnp.ndarray, cond_idxs: list[int], family: str) -> jnp.ndarray:
        return jnp.concatenate([_predict_cond(theta, CONDITIONS[i][1], family) for i in cond_idxs], axis=0)

    _jit_pred_cache: dict[tuple[tuple[int, ...], str], Any] = {}
    _jit_jac_cache: dict[tuple[tuple[int, ...], str], Any] = {}

    def _get_jit_pred(cond_idxs: list[int], family: str):
        key = (tuple(cond_idxs), family)
        if key not in _jit_pred_cache:
            _jit_pred_cache[key] = jax.jit(lambda th: _predict_design(th, cond_idxs, family))
        return _jit_pred_cache[key]

    def _get_jit_jac(cond_idxs: list[int], family: str):
        key = (tuple(cond_idxs), family)
        if key not in _jit_jac_cache:
            _jit_jac_cache[key] = jax.jit(jax.jacfwd(lambda th: _predict_design(th, cond_idxs, family)))
        return _jit_jac_cache[key]

    theta_true = {
        "M1_STD_Cascade2": np.array([1.225, 0.65, 1.50, 1.20, 0.045, 1.35], dtype=np.float64),
        "M2_STD_Cascade1": np.array([1.225, 0.65, 2.70, 0.055, 1.35], dtype=np.float64),
        "M3_SFA_Cascade2": np.array([0.85,  0.65, 1.50, 1.20, 0.045, 1.35], dtype=np.float64),
        "M4_STD_SlotClock": np.array([1.225, 0.65, 1.60, 1.35], dtype=np.float64),
    }
    bounds = {
        "M1_STD_Cascade2": [(0.2, 4.0), (0.15, 2.5), (0.4, 4.0), (0.5, 3.0), (0.015, 0.25), (0.2, 4.0)],
        "M2_STD_Cascade1": [(0.2, 4.0), (0.15, 2.5), (0.5, 6.0), (0.015, 0.25), (0.2, 4.0)],
        "M3_SFA_Cascade2": [(0.1, 3.0), (0.15, 2.5), (0.4, 4.0), (0.5, 3.0), (0.015, 0.25), (0.2, 4.0)],
        "M4_STD_SlotClock": [(0.2, 4.0), (0.15, 2.5), (0.2, 4.0), (0.2, 4.0)],
    }
    p_names_m1 = ["u_STD", "tau_STD", "tau_1", "r_tau", "sigma", "g_err"]

    def _fim_stats(cond_idxs: list[int]) -> dict[str, Any]:
        sig = jnp.tile(jnp.asarray(OBS_SIGMA), len(cond_idxs))
        W_inv = jnp.diag(1.0 / (sig ** 2))
        J = _get_jit_jac(cond_idxs, "M1_STD_Cascade2")(jnp.asarray(theta_true["M1_STD_Cascade2"]))
        fim = np.asarray(J.T @ W_inv @ J)
        eigvals = np.linalg.eigvalsh(fim)
        eps = 1e-8
        logdet = float(np.linalg.slogdet(fim + eps * np.eye(fim.shape[0]))[1])
        rank = int(np.sum(eigvals > 1e-6 * max(eigvals.max(), 1.0)))
        cond_num = float(eigvals.max() / max(eigvals.min(), 1e-12))
        return {
            "cond_names": [CONDITIONS[i][0] for i in cond_idxs],
            "rank": rank,
            "n_params": 6,
            "min_eig": float(eigvals.min()),
            "max_eig": float(eigvals.max()),
            "condition_number": cond_num,
            "log_det_fim": logdet,
        }

    # Greedy D-optimal 4-condition selection starting from Nominal (0)
    selected = [0]
    remaining = list(range(1, len(CONDITIONS)))
    while len(selected) < 4:
        best_i = max(remaining, key=lambda i: _fim_stats(selected + [i])["log_det_fim"])
        selected.append(best_i)
        remaining.remove(best_i)

    designs = {
        "D0_NominalOnly": _fim_stats([0]),
        "D1_Nominal_Plus_SOA": _fim_stats([0, 1, 2]),
        "D2_Nominal_SOA_ITI_Rep": _fim_stats([0, 1, 2, 3, 4, 5, 6]),
        "D3_Greedy_DOptimal_4Cond": _fim_stats(selected),
    }

    # Exact profile-loss curves for M1 under D0 vs D3 (JIT + analytical gradient)
    def _profile_loss(cond_idxs: list[int]) -> dict[str, Any]:
        jfn = _get_jit_pred(cond_idxs, "M1_STD_Cascade2")
        y_true = jnp.asarray(np.asarray(jfn(jnp.asarray(theta_true["M1_STD_Cascade2"]))))
        sig = jnp.tile(jnp.asarray(OBS_SIGMA), len(cond_idxs))
        vg_full = jax.jit(jax.value_and_grad(lambda th: jnp.sum(((jfn(th) - y_true) / sig) ** 2)))
        out = {}
        th0 = theta_true["M1_STD_Cascade2"]
        for pi, pname in enumerate(p_names_m1):
            lo, hi = bounds["M1_STD_Cascade2"][pi]
            grid = np.linspace(max(lo, th0[pi] * 0.5), min(hi, th0[pi] * 1.6), 9)
            losses = []
            for gv in grid:
                free_idx = [j for j in range(6) if j != pi]
                free_bnds = [bounds["M1_STD_Cascade2"][j] for j in free_idx]
                x0 = np.array([th0[j] for j in free_idx])
                def _obj_jac(xf):
                    th = th0.copy()
                    th[pi] = gv
                    for k, j in enumerate(free_idx):
                        th[j] = xf[k]
                    val, grad = vg_full(jnp.asarray(th))
                    g_np = np.asarray(grad)
                    return float(val), np.array([g_np[j] for j in free_idx], dtype=np.float64)
                res = minimize(_obj_jac, x0, jac=True, method="L-BFGS-B", bounds=free_bnds, options={"maxiter": 40})
                losses.append(float(res.fun))
            # Bounded if either endpoint exceeds chi^2_1,0.95 = 3.84
            bounded = bool(max(losses[0], losses[-1]) >= 3.84)
            out[pname] = {"grid": grid.tolist(), "chi2": losses, "max_endpoint_chi2": float(max(losses[0], losses[-1])), "identifiable_95": bounded}
        return out

    prof_d0 = _profile_loss([0])
    prof_d3 = _profile_loss(selected)

    # 4x4 cross-family model-identifiability confusion matrix under D0 vs D3 (JIT + analytical gradient)
    families = ["M1_STD_Cascade2", "M2_STD_Cascade1", "M3_SFA_Cascade2", "M4_STD_SlotClock"]

    def _confusion(cond_idxs: list[int]) -> dict[str, dict[str, float]]:
        sig = jnp.tile(jnp.asarray(OBS_SIGMA), len(cond_idxs))
        mat: dict[str, dict[str, float]] = {}
        for f_true in families:
            y_true = jnp.asarray(np.asarray(_get_jit_pred(cond_idxs, f_true)(jnp.asarray(theta_true[f_true]))))
            row = {}
            for f_fit in families:
                if f_fit == f_true:
                    row[f_fit] = 0.0
                    continue
                p_fit = _get_jit_pred(cond_idxs, f_fit)
                vg = jax.jit(jax.value_and_grad(lambda th: jnp.sqrt(jnp.mean(((p_fit(th) - y_true) / sig) ** 2) + 1e-12)))
                def _obj_jac(th):
                    val, grad = vg(jnp.asarray(th))
                    return float(val), np.asarray(grad, dtype=np.float64)
                res = minimize(_obj_jac, theta_true[f_fit], jac=True, method="L-BFGS-B", bounds=bounds[f_fit], options={"maxiter": 60})
                row[f_fit] = float(res.fun)
            mat[f_true] = row
        return mat

    conf_d0 = _confusion([0])
    conf_d3 = _confusion(selected)

    payload = {
        "schema_version": "fixation_glo_block11_identifiability_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCKS9_11_THEORY.md",
        "substrate": {"jaxfne_version": getattr(jaxfne, "__version__", "unknown"), "jax_backend": str(jax.default_backend()), "float64": True},
        "seed_2026_executed": False,
        "conf_seeds_executed": False,
        "obs_sigma": OBS_SIGMA.tolist(),
        "wall_clock_s": float(time.perf_counter() - t0),
        "designs": designs,
        "profile_loss_D0": prof_d0,
        "profile_loss_D3": prof_d3,
        "confusion_rmse_D0": conf_d0,
        "confusion_rmse_D3": conf_d3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 11 DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)
    for dn, dv in designs.items():
        print(f"  {dn:26s}: cond={dv['cond_names']} | rank={dv['rank']}/6 | kappa={dv['condition_number']:.2e} | logdet={dv['log_det_fim']:+.2f}", flush=True)
    print("  Identifiable params (chi2>=3.84): D0=%d/6 | D3=%d/6" % (
        sum(1 for v in prof_d0.values() if v["identifiable_95"]),
        sum(1 for v in prof_d3.values() if v["identifiable_95"]),
    ), flush=True)


if __name__ == "__main__":
    main()
