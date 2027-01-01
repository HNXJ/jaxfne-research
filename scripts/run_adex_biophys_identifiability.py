"""Bounded AdEx biophysical parameter identifiability and mechanistic falsification study.

Uses JaxFNE's qualified exponential integrator (``integrator="exp"``),
substep threshold-crossing interpolation (``substep_events=True, return_crossing_dt=True``),
and ``jaxfne.analysis.fisher_design`` to quantify identifiability of the 6 core AdEx
parameters ``theta = (gL_nS, C_pF, a_nS, b_pA, tauw_ms, Delta_mV)`` in log-coordinates
``eta = log(theta)`` across four progressively informative current-clamp protocols:

  P1_rate_only          : mean ISI-based firing rate at 2 suprathreshold DC levels (m=2, rank<=2)
  P2_subthreshold_step  : subthreshold V(t) under a sub-rheobase current step
  P3_suprathreshold_step: adapting suprathreshold V(t) (interspike) + interpolated spike times t_k
  P4_multi_protocol     : joint P2 + P3 + suprathreshold ramp/chirp perturbation

Then runs a falsifiable parameter-recovery experiment (dev seeds 9201..9203, zero held seeds)
comparing L-BFGS-B recovery under P2 vs P4, plus a competing adaptation-ablated 4-parameter
EIF model (a=0, b=0) evaluated on a held-out sinusoidal+step protocol.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import jaxfne  # noqa: E402
from jaxfne.analysis.fisher_design import fisher_report, protocol_gain  # noqa: E402
from jaxfne.emitters_adex import adex_step, make_adex_params  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "biophysics" / "adex_biophys_identifiability_v1.json"

PARAM_NAMES = ("gL_nS", "C_pF", "a_nS", "b_pA", "tauw_ms", "Delta_mV")
THETA_TRUE = np.array([10.0, 200.0, 2.0, 60.0, 150.0, 2.0], dtype=np.float64)
# Perturbed starting points:
# - global (+35% / -25%) for smooth subthreshold P2 (shows b_pA stays stuck at init along null vector [0,0,0,1,0,0])
# - local (+/-8%) for spike-indexed P4/EIF AD-based L-BFGS-B (tests Fisher CRLB vs empirical recovery)
THETA_INIT_FACTORS = np.array([1.35, 0.75, 1.35, 0.75, 1.35, 0.75], dtype=np.float64)
THETA_INIT = THETA_TRUE * THETA_INIT_FACTORS
THETA_LOCAL_INIT_FACTORS = np.array([1.08, 0.92, 1.08, 0.92, 1.08, 0.92], dtype=np.float64)
THETA_LOCAL_INIT = THETA_TRUE * THETA_LOCAL_INIT_FACTORS

# Fixed membrane/reset parameters (canonical cortical excitatory operating point)
EL_MV = -65.0
VT_MV = -50.0
VRESET_MV = -58.0
VPEAK_MV = 0.0
TREF_MS = 2.0

DT_MS = 0.2
T_MS = 200.0
N_STEPS = int(round(T_MS / DT_MS))  # 1000 steps

SIGMA_V_MV = 0.5
SIGMA_T_MS = 0.2
SIGMA_R_HZ = 0.5

DEV_SEEDS = (9201, 9202, 9203)


def _git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _build_params(theta: jax.Array):
    gL, C, a, b, tauw, Delta = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
    p = make_adex_params(["E"])
    return p._replace(
        gL_nS=jnp.reshape(gL, (1,)),
        C_pF=jnp.reshape(C, (1,)),
        a_nS=jnp.reshape(a, (1,)),
        b_pA=jnp.reshape(b, (1,)),
        tauw_ms=jnp.reshape(tauw, (1,)),
        Delta_mV=jnp.reshape(Delta, (1,)),
        EL_mV=jnp.array([EL_MV], dtype=jnp.float64),
        VT_mV=jnp.array([VT_MV], dtype=jnp.float64),
        Vreset_mV=jnp.array([VRESET_MV], dtype=jnp.float64),
        Vpeak_mV=jnp.array([VPEAK_MV], dtype=jnp.float64),
        Tref_ms=jnp.array([TREF_MS], dtype=jnp.float64),
    )


def _simulate_protocol(theta: jax.Array, i_ext_pA: jax.Array):
    """Run differentiable single-neuron AdEx with exact exp propagator + substep crossing."""
    p = _build_params(theta)
    st0 = (
        jnp.array([EL_MV], dtype=jnp.float64),
        jnp.array([0.0], dtype=jnp.float64),
        jnp.array([0], dtype=jnp.int32),
    )

    def _body(st, i_t):
        sn, spk, delta_ms = adex_step(
            st,
            jnp.reshape(i_t, (1,)),
            p,
            DT_MS,
            integrator="exp",
            substep_events=True,
            return_crossing_dt=True,
        )
        return sn, (sn[0][0], sn[1][0], spk[0], delta_ms[0])

    _, (v_tr, w_tr, spk_tr, delta_tr) = jax.lax.scan(_body, st0, i_ext_pA)
    return v_tr, w_tr, spk_tr, delta_tr


def _protocols() -> dict[str, np.ndarray]:
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_rate_lo = np.where((t >= 10.0) & (t < 190.0), 260.0, 0.0)
    i_rate_hi = np.where((t >= 10.0) & (t < 190.0), 340.0, 0.0)
    # Sub-rheobase step (stays subthreshold throughout)
    i_sub = np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0)
    # Adapting suprathreshold step
    i_sup = np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0)
    # Suprathreshold ramp + chirp perturbation (broadens spectral & adaptation excitation)
    chirp = 40.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t))
    i_ramp = np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + chirp, 0.0)
    # Held-out sinusoidal + step validation protocol
    i_hold = np.where(
        (t >= 15.0) & (t < 185.0),
        270.0 + 60.0 * np.sin(2.0 * np.pi * t / 55.0),
        0.0,
    )
    return {
        "rate_lo": i_rate_lo,
        "rate_hi": i_rate_hi,
        "sub": i_sub,
        "sup": i_sup,
        "ramp": i_ramp,
        "hold": i_hold,
    }


def _extract_spike_indices(spk_np: np.ndarray) -> np.ndarray:
    return np.flatnonzero(spk_np).astype(np.int32)


def _voltage_sample_indices(spk_idx: np.ndarray, stride: int = 5) -> np.ndarray:
    """Subsample voltage every 1.0 ms, excluding steps immediately adjacent to spikes."""
    cand = np.arange(0, N_STEPS, stride, dtype=np.int32)
    keep = np.ones_like(cand, dtype=bool)
    for sk in spk_idx:
        keep &= np.abs(cand - int(sk)) > 3
    return cand[keep]


def main() -> None:
    t0 = time.perf_counter()
    protos = _protocols()
    theta_true_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    eta_true = np.log(THETA_TRUE)
    eta_init = np.log(THETA_INIT)
    eta_local_init = np.log(THETA_LOCAL_INIT)

    # Probe ground-truth spike indices & interspike voltage sample indices
    sim_true = {}
    for name, curr in protos.items():
        v_tr, w_tr, spk_tr, delta_tr = _simulate_protocol(theta_true_j, jnp.asarray(curr))
        spk_idx = _extract_spike_indices(np.asarray(spk_tr))
        t_spk = spk_idx * DT_MS + np.asarray(delta_tr)[spk_idx]
        sim_true[name] = {
            "v": np.asarray(v_tr),
            "spk_idx": spk_idx,
            "t_spk": t_spk,
            "v_idx": _voltage_sample_indices(spk_idx, stride=5),
            "i_jnp": jnp.asarray(curr, dtype=jnp.float64),
        }

    # Verify operating point cleanly produces 0 spikes (sub) and >=3 spikes (rate_lo, rate_hi, sup, ramp, hold)
    assert sim_true["sub"]["spk_idx"].size == 0, f"sub should be subthreshold, got {sim_true['sub']['spk_idx'].size} spikes"
    for nm in ("rate_lo", "rate_hi", "sup", "ramp", "hold"):
        assert sim_true[nm]["spk_idx"].size >= 3, f"{nm} needs >=3 spikes for ISI adaptation, got {sim_true[nm]['spk_idx'].size}"

    # Build smooth differentiable observable functions in log-parameter space eta = log(theta)
    def obs_p1_rate(eta: jax.Array) -> jax.Array:
        th = jnp.exp(eta)
        rates = []
        for nm in ("rate_lo", "rate_hi"):
            _, _, _, d_tr = _simulate_protocol(th, sim_true[nm]["i_jnp"])
            sidx = jnp.asarray(sim_true[nm]["spk_idx"])
            t_sp = sidx.astype(jnp.float64) * DT_MS + d_tr[sidx]
            mean_isi = jnp.mean(t_sp[1:] - t_sp[:-1])
            rates.append(1000.0 / mean_isi)
        return jnp.stack(rates)

    def obs_p2_sub(eta: jax.Array) -> jax.Array:
        th = jnp.exp(eta)
        v_tr, _, _, _ = _simulate_protocol(th, sim_true["sub"]["i_jnp"])
        return v_tr[jnp.asarray(sim_true["sub"]["v_idx"])]

    def _make_supra_obs(nm: str):
        v_idx = jnp.asarray(sim_true[nm]["v_idx"])
        s_idx = jnp.asarray(sim_true[nm]["spk_idx"])
        i_jnp = sim_true[nm]["i_jnp"]

        def _obs_v(eta: jax.Array) -> jax.Array:
            v_tr, _, _, _ = _simulate_protocol(jnp.exp(eta), i_jnp)
            return v_tr[v_idx]

        def _obs_t(eta: jax.Array) -> jax.Array:
            _, _, _, d_tr = _simulate_protocol(jnp.exp(eta), i_jnp)
            return s_idx.astype(jnp.float64) * DT_MS + d_tr[s_idx]

        return _obs_v, _obs_t

    obs_sup_v, obs_sup_t = _make_supra_obs("sup")
    obs_ramp_v, obs_ramp_t = _make_supra_obs("ramp")
    obs_hold_v, obs_hold_t = _make_supra_obs("hold")

    # 1. Exact AD vs central finite-difference verification on all 6 log-parameters
    def scalar_p4_check(eta: jax.Array) -> jax.Array:
        return (
            jnp.mean(obs_p2_sub(eta) ** 2)
            + jnp.mean(obs_sup_v(eta) ** 2)
            + jnp.mean(obs_sup_t(eta) ** 2)
            + jnp.mean(obs_ramp_v(eta) ** 2)
            + jnp.mean(obs_ramp_t(eta) ** 2)
        )

    g_ad = np.asarray(jax.grad(scalar_p4_check)(jnp.asarray(eta_true)))
    eps_fd = 1e-6
    g_fd = np.zeros(6, dtype=np.float64)
    for j in range(6):
        ep = eta_true.copy()
        ep[j] += eps_fd
        em = eta_true.copy()
        em[j] -= eps_fd
        g_fd[j] = (float(scalar_p4_check(jnp.asarray(ep))) - float(scalar_p4_check(jnp.asarray(em)))) / (2.0 * eps_fd)
    ad_fd_rel_err = np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-12)
    # Also verify exact spike-time Jacobian (AD vs FD)
    j_ts_ad = np.asarray(jax.jacfwd(obs_sup_t)(jnp.asarray(eta_true)))
    j_ts_fd = np.zeros_like(j_ts_ad)
    for j in range(6):
        ep = eta_true.copy()
        ep[j] += eps_fd
        em = eta_true.copy()
        em[j] -= eps_fd
        j_ts_fd[:, j] = (np.asarray(obs_sup_t(jnp.asarray(ep))) - np.asarray(obs_sup_t(jnp.asarray(em)))) / (2.0 * eps_fd)
    t_spk_jac_rel_err = float(np.max(np.abs(j_ts_ad - j_ts_fd) / np.maximum(np.abs(j_ts_fd), 1e-8)))

    # 2. Fisher identifiability spectra across P1..P4
    sig_p1 = np.full(2, SIGMA_R_HZ)
    sig_p2 = np.full(sim_true["sub"]["v_idx"].size, SIGMA_V_MV)
    sig_p3 = np.concatenate([
        np.full(sim_true["sup"]["v_idx"].size, SIGMA_V_MV),
        np.full(sim_true["sup"]["spk_idx"].size, SIGMA_T_MS),
    ])
    sig_p4 = np.concatenate([
        sig_p2,
        sig_p3,
        np.full(sim_true["ramp"]["v_idx"].size, SIGMA_V_MV),
        np.full(sim_true["ramp"]["spk_idx"].size, SIGMA_T_MS),
    ])

    rep_p1 = fisher_report([obs_p1_rate], eta_true, noise_sigma=sig_p1)
    rep_p2 = fisher_report([obs_p2_sub], eta_true, noise_sigma=sig_p2)
    rep_p3 = fisher_report([obs_sup_v, obs_sup_t], eta_true, noise_sigma=sig_p3)
    rep_p4 = fisher_report([obs_p2_sub, obs_sup_v, obs_sup_t, obs_ramp_v, obs_ramp_t], eta_true, noise_sigma=sig_p4)

    def _summarize_rep(rep):
        if rep.rank == 6:
            cov = np.linalg.inv(rep.fisher)
            crlb_rel_pct = (np.sqrt(np.maximum(np.diag(cov), 0.0)) * 100.0).tolist()
        else:
            crlb_rel_pct = None
        return {
            "m_obs": int(rep.jacobian.shape[0]),
            "rank": int(rep.rank),
            "rank_tol": float(rep.rank_tol),
            "singular_values": rep.singular_values.tolist(),
            "condition": float(rep.condition) if np.isfinite(rep.condition) else None,
            "null_space_dim": int(rep.null_space.shape[1]),
            "null_space_vectors": rep.null_space.tolist(),
            "crlb_rel_pct": crlb_rel_pct,
        }

    gain_p2_to_p4 = protocol_gain(rep_p2, rep_p4)
    gain_p3_to_p4 = protocol_gain(rep_p3, rep_p4)

    # 3. Multi-seed noisy parameter recovery (P2 vs P4) & competing 4-param EIF falsification
    bounds_6 = [
        (np.log(2.0), np.log(40.0)),      # gL_nS
        (np.log(50.0), np.log(800.0)),    # C_pF
        (np.log(0.1), np.log(20.0)),      # a_nS
        (np.log(5.0), np.log(300.0)),     # b_pA
        (np.log(20.0), np.log(600.0)),    # tauw_ms
        (np.log(0.3), np.log(10.0)),      # Delta_mV
    ]
    bounds_eif = [bounds_6[0], bounds_6[1], bounds_6[5]]  # gL, C, Delta (a=0, b=0, tauw irrelevant)

    y_sub_clean = np.asarray(obs_p2_sub(jnp.asarray(eta_true)))
    y_sup_v_clean = np.asarray(obs_sup_v(jnp.asarray(eta_true)))
    y_sup_t_clean = np.asarray(obs_sup_t(jnp.asarray(eta_true)))
    y_ramp_v_clean = np.asarray(obs_ramp_v(jnp.asarray(eta_true)))
    y_ramp_t_clean = np.asarray(obs_ramp_t(jnp.asarray(eta_true)))
    y_hold_v_clean = np.asarray(obs_hold_v(jnp.asarray(eta_true)))
    y_hold_t_clean = np.asarray(obs_hold_t(jnp.asarray(eta_true)))

    def _fit(val_and_grad_fn, x0, bounds, maxiter=120):
        def _obj(x):
            v, g = val_and_grad_fn(jnp.asarray(x, dtype=jnp.float64))
            v_f = float(v)
            g_np = np.asarray(g, dtype=np.float64)
            if not np.isfinite(v_f) or not np.all(np.isfinite(g_np)):
                return 1e12, np.zeros_like(x)
            return v_f, g_np

        res = minimize(_obj, x0.copy(), method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": maxiter})
        return np.asarray(res.x, dtype=np.float64), float(res.fun), bool(res.success), int(res.nit)

    recovery_rows = []
    for seed in DEV_SEEDS:
        rng = np.random.default_rng(seed)
        y_sub_n = jnp.asarray(y_sub_clean + rng.normal(0.0, SIGMA_V_MV, y_sub_clean.shape))
        y_sup_v_n = jnp.asarray(y_sup_v_clean + rng.normal(0.0, SIGMA_V_MV, y_sup_v_clean.shape))
        y_sup_t_n = jnp.asarray(y_sup_t_clean + rng.normal(0.0, SIGMA_T_MS, y_sup_t_clean.shape))
        y_ramp_v_n = jnp.asarray(y_ramp_v_clean + rng.normal(0.0, SIGMA_V_MV, y_ramp_v_clean.shape))
        y_ramp_t_n = jnp.asarray(y_ramp_t_clean + rng.normal(0.0, SIGMA_T_MS, y_ramp_t_clean.shape))

        @jax.jit
        def loss_p2(eta):
            r = (obs_p2_sub(eta) - y_sub_n) / SIGMA_V_MV
            return 0.5 * jnp.mean(r * r)

        @jax.jit
        def loss_p4(eta):
            rs = [
                (obs_p2_sub(eta) - y_sub_n) / SIGMA_V_MV,
                (obs_sup_v(eta) - y_sup_v_n) / SIGMA_V_MV,
                (obs_sup_t(eta) - y_sup_t_n) / SIGMA_T_MS,
                (obs_ramp_v(eta) - y_ramp_v_n) / SIGMA_V_MV,
                (obs_ramp_t(eta) - y_ramp_t_n) / SIGMA_T_MS,
            ]
            return 0.5 * jnp.mean(jnp.concatenate(rs) ** 2)

        def loss_p4_eif(eta3):
            # Competing adaptation-ablated EIF model: a=0, b=0, tauw fixed at 150 ms
            eta6 = jnp.array([eta3[0], eta3[1], -50.0, -50.0, np.log(150.0), eta3[2]], dtype=jnp.float64)
            # Zero out a, b exactly via theta wrapper in simulation? Close enough: exp(-50) ~ 1.9e-22 == 0
            return loss_p4(eta6)

        eta_p2, f_p2, ok_p2, nit_p2 = _fit(jax.jit(jax.value_and_grad(loss_p2)), eta_init, bounds_6)
        eta_p4, f_p4, ok_p4, nit_p4 = _fit(jax.jit(jax.value_and_grad(loss_p4)), eta_local_init, bounds_6)
        eta_eif, f_eif, ok_eif, nit_eif = _fit(
            jax.jit(jax.value_and_grad(loss_p4_eif)),
            np.array([eta_local_init[0], eta_local_init[1], eta_local_init[5]]),
            bounds_eif,
        )

        th_p2 = np.exp(eta_p2)
        th_p4 = np.exp(eta_p4)
        th_eif_full = np.array([np.exp(eta_eif[0]), np.exp(eta_eif[1]), 0.0, 0.0, 150.0, np.exp(eta_eif[2])])
        eta_eif_full = np.array([eta_eif[0], eta_eif[1], -50.0, -50.0, np.log(150.0), eta_eif[2]])

        def _holdout_err(eta_vec):
            v_tr, _, spk_tr, d_tr = _simulate_protocol(jnp.exp(jnp.asarray(eta_vec)), sim_true["hold"]["i_jnp"])
            v_pred = np.asarray(v_tr)[sim_true["hold"]["v_idx"]]
            v_err = float(np.sqrt(np.mean((v_pred - y_hold_v_clean) ** 2)))
            s_pred = _extract_spike_indices(np.asarray(spk_tr))
            t_pred = s_pred * DT_MS + np.asarray(d_tr)[s_pred]
            n_match = min(int(t_pred.size), int(y_hold_t_clean.size))
            t_err = float(np.sqrt(np.mean((t_pred[:n_match] - y_hold_t_clean[:n_match]) ** 2))) if n_match > 0 else float("nan")
            return {
                "hold_v_rmse_mV": v_err,
                "hold_t_spk_rmse_ms": t_err if np.isfinite(t_err) else None,
                "hold_n_spk_pred": int(t_pred.size),
                "hold_n_spk_true": int(y_hold_t_clean.size),
            }

        recovery_rows.append({
            "seed": int(seed),
            "p2": {
                "theta_hat": th_p2.tolist(),
                "rel_err_pct": (np.abs(th_p2 - THETA_TRUE) / THETA_TRUE * 100.0).tolist(),
                "loss": f_p2,
                "converged": ok_p2,
                "nit": nit_p2,
                **_holdout_err(eta_p2),
            },
            "p4": {
                "theta_hat": th_p4.tolist(),
                "rel_err_pct": (np.abs(th_p4 - THETA_TRUE) / THETA_TRUE * 100.0).tolist(),
                "loss": f_p4,
                "converged": ok_p4,
                "nit": nit_p4,
                **_holdout_err(eta_p4),
            },
            "eif_no_adapt": {
                "theta_hat": th_eif_full.tolist(),
                "loss": f_eif,
                "converged": ok_eif,
                "nit": nit_eif,
                **_holdout_err(eta_eif_full),
            },
        })

    # Aggregate summary across dev seeds
    p2_err_mat = np.array([r["p2"]["rel_err_pct"] for r in recovery_rows])
    p4_err_mat = np.array([r["p4"]["rel_err_pct"] for r in recovery_rows])

    out = {
        "schema": "jaxfne_research.adex_biophys_identifiability.v1",
        "wall_s": round(time.perf_counter() - t0, 3),
        "provenance": {
            "jaxfne_file": str(jaxfne.__file__),
            "jaxfne_git_head": _git_head(Path(jaxfne.__file__).resolve().parents[1]),
            "research_git_head": _git_head(REPO_ROOT),
            "python": sys.executable,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "model": {
            "param_names": list(PARAM_NAMES),
            "theta_true": THETA_TRUE.tolist(),
            "theta_init_global": THETA_INIT.tolist(),
            "theta_init_local": THETA_LOCAL_INIT.tolist(),
            "fixed": {"EL_mV": EL_MV, "VT_mV": VT_MV, "Vreset_mV": VRESET_MV, "Vpeak_mV": VPEAK_MV, "Tref_ms": TREF_MS},
            "dt_ms": DT_MS,
            "duration_ms": T_MS,
            "noise": {"sigma_v_mV": SIGMA_V_MV, "sigma_t_spk_ms": SIGMA_T_MS, "sigma_r_hz": SIGMA_R_HZ},
            "dev_seeds": list(DEV_SEEDS),
            "spike_counts": {k: int(v["spk_idx"].size) for k, v in sim_true.items()},
        },
        "ad_verification": {
            "p4_loss_grad_rel_err": ad_fd_rel_err.tolist(),
            "p4_loss_grad_max_rel_err": float(np.max(ad_fd_rel_err)),
            "sup_spike_time_jac_max_rel_err": t_spk_jac_rel_err,
        },
        "fisher": {
            "P1_rate_only": _summarize_rep(rep_p1),
            "P2_subthreshold_step": _summarize_rep(rep_p2),
            "P3_suprathreshold_step": _summarize_rep(rep_p3),
            "P4_multi_protocol": _summarize_rep(rep_p4),
            "protocol_gain_P2_to_P4": {k: (float(v) if isinstance(v, (int, float)) and np.isfinite(v) else (int(v) if isinstance(v, int) else None)) for k, v in gain_p2_to_p4.items()},
            "protocol_gain_P3_to_P4": {k: (float(v) if isinstance(v, (int, float)) and np.isfinite(v) else (int(v) if isinstance(v, int) else None)) for k, v in gain_p3_to_p4.items()},
        },
        "recovery": {
            "seeds": recovery_rows,
            "summary": {
                "p2_mean_rel_err_pct": dict(zip(PARAM_NAMES, np.mean(p2_err_mat, axis=0).tolist())),
                "p4_mean_rel_err_pct": dict(zip(PARAM_NAMES, np.mean(p4_err_mat, axis=0).tolist())),
                "p2_mean_hold_v_rmse_mV": float(np.mean([r["p2"]["hold_v_rmse_mV"] for r in recovery_rows])),
                "p2_mean_hold_t_rmse_ms": float(np.nanmean([r["p2"]["hold_t_spk_rmse_ms"] if r["p2"]["hold_t_spk_rmse_ms"] is not None else np.nan for r in recovery_rows])),
                "p4_mean_hold_v_rmse_mV": float(np.mean([r["p4"]["hold_v_rmse_mV"] for r in recovery_rows])),
                "p4_mean_hold_t_rmse_ms": float(np.nanmean([r["p4"]["hold_t_spk_rmse_ms"] if r["p4"]["hold_t_spk_rmse_ms"] is not None else np.nan for r in recovery_rows])),
                "eif_mean_hold_v_rmse_mV": float(np.mean([r["eif_no_adapt"]["hold_v_rmse_mV"] for r in recovery_rows])),
                "eif_mean_hold_t_rmse_ms": float(np.nanmean([r["eif_no_adapt"]["hold_t_spk_rmse_ms"] if r["eif_no_adapt"]["hold_t_spk_rmse_ms"] is not None else np.nan for r in recovery_rows])),
            },
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} in {out['wall_s']:.2f}s")
    print(f"jaxfne={out['provenance']['jaxfne_file']} ({out['provenance']['jaxfne_git_head'][:8]})")
    print(f"AD/FD max_rel_err={out['ad_verification']['p4_loss_grad_max_rel_err']:.3e}  t_spk_jac={t_spk_jac_rel_err:.3e}")
    for nm in ("P1_rate_only", "P2_subthreshold_step", "P3_suprathreshold_step", "P4_multi_protocol"):
        f = out["fisher"][nm]
        print(f"  {nm:24s} m={f['m_obs']:3d} rank={f['rank']}/6 cond={f['condition']}")
    s = out["recovery"]["summary"]
    print(f"  P2  holdout: v_rmse={s['p2_mean_hold_v_rmse_mV']:.3f} mV, t_rmse={s['p2_mean_hold_t_rmse_ms']:.3f} ms")
    print(f"  P4  holdout: v_rmse={s['p4_mean_hold_v_rmse_mV']:.3f} mV, t_rmse={s['p4_mean_hold_t_rmse_ms']:.3f} ms")
    print(f"  EIF holdout: v_rmse={s['eif_mean_hold_v_rmse_mV']:.3f} mV, t_rmse={s['eif_mean_hold_t_rmse_ms']:.3f} ms")


if __name__ == "__main__":
    main()
