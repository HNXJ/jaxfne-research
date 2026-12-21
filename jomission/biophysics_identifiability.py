"""Shared primitives for biophysical identifiability and optimal experimental design.

Reuses JaxFNE's qualified exponential AdEx integrator (``integrator="exp"``),
substep threshold-crossing interpolation (``substep_events=True, return_crossing_dt=True``),
exact Ornstein-Uhlenbeck transition (``ou_step(..., exact=True)``), and
``jaxfne.analysis.fisher_design``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from jaxfne.emitters_adex import adex_step, make_adex_params
from jaxfne.emitters_hh import ou_step

PARAM_NAMES = ("gL_nS", "C_pF", "a_nS", "b_pA", "tauw_ms", "Delta_mV")
THETA_TRUE = np.array([10.0, 200.0, 2.0, 60.0, 150.0, 2.0], dtype=np.float64)

EL_MV = -65.0
VT_MV = -50.0
VRESET_MV = -58.0
VPEAK_MV = 0.0
TREF_MS = 2.0

DT_MS = 0.2
T_MS = 200.0
N_STEPS = int(round(T_MS / DT_MS))

SIGMA_V_MV = 0.5
SIGMA_T_MS = 0.2
SIGMA_R_HZ = 0.5

BOUNDS_ADEX_6 = [
    (float(np.log(2.0)), float(np.log(40.0))),     # gL_nS
    (float(np.log(50.0)), float(np.log(800.0))),   # C_pF
    (float(np.log(0.1)), float(np.log(20.0))),     # a_nS
    (float(np.log(5.0)), float(np.log(300.0))),    # b_pA
    (float(np.log(20.0)), float(np.log(600.0))),   # tauw_ms
    (float(np.log(0.3)), float(np.log(10.0))),     # Delta_mV
]
BOUNDS_EIF_3 = [BOUNDS_ADEX_6[0], BOUNDS_ADEX_6[1], BOUNDS_ADEX_6[5]]

SPEC_ASPB_SHA256 = "6ff4c7a11de7b71414063b06e3d378b273f1b272104d41b7f25282e8123f7b50"


def git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_adex_params(theta: jax.Array, *, eif_ablate: bool = False):
    """Build single-cell float64 AdExParams from length-6 vector (or length-3 EIF if ablated)."""
    if eif_ablate:
        gL, C, Delta = theta[0], theta[1], theta[2]
        a = jnp.asarray(0.0, dtype=jnp.float64)
        b = jnp.asarray(0.0, dtype=jnp.float64)
        tauw = jnp.asarray(150.0, dtype=jnp.float64)
    else:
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


def simulate_adex_exp(
    theta: jax.Array,
    i_ext_pA: jax.Array,
    dt_ms: float = DT_MS,
    *,
    eif_ablate: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Differentiable single-cell AdEx simulation using exact exp propagator + substep crossing."""
    p = build_adex_params(theta, eif_ablate=eif_ablate)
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
            dt_ms,
            integrator="exp",
            substep_events=True,
            return_crossing_dt=True,
        )
        return sn, (sn[0][0], sn[1][0], spk[0], delta_ms[0])

    _, (v_tr, w_tr, spk_tr, delta_tr) = jax.lax.scan(_body, st0, i_ext_pA)
    return v_tr, w_tr, spk_tr, delta_tr


def sample_ou_current(
    n_steps: int,
    dt_ms: float,
    mean_pA: float,
    sigma_pA: float,
    tau_ms: float,
    key: jax.Array,
) -> jax.Array:
    """Generate an exact OU current waveform using ``jaxfne.emitters_hh.ou_step(..., exact=True)``."""
    keys = jax.random.split(key, n_steps)
    n0 = jnp.asarray(mean_pA, dtype=jnp.float64)

    def _body(n_cur, k_t):
        n_next = ou_step(n_cur, k_t, mean=mean_pA, sigma=sigma_pA, tau=tau_ms, dt=dt_ms, exact=True)
        return n_next, n_next

    _, trace = jax.lax.scan(_body, n0, keys)
    return trace


def simulate_adex_stochastic_ou(
    theta: jax.Array,
    i_ext_pA: jax.Array,
    ou_sigma_pA: float,
    ou_tau_ms: float,
    key: jax.Array,
    dt_ms: float = DT_MS,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-cell AdEx driven by deterministic current plus exact OU background noise."""
    ou_trace = sample_ou_current(i_ext_pA.shape[0], dt_ms, 0.0, ou_sigma_pA, ou_tau_ms, key)
    return simulate_adex_exp(theta, i_ext_pA + ou_trace, dt_ms=dt_ms)


def clipped_voltage(v_tr: jax.Array, v_cap: float = -46.0, beta: float = 0.5) -> jax.Array:
    """Smooth soft-upper-clamped membrane potential removing 58 mV AP cliffs."""
    # v_cap - softplus(beta * (v_cap - v)) / beta -> v below v_cap, v_cap above
    return v_cap - jax.nn.softplus(beta * (v_cap - v_tr)) / beta


def soft_spike_rate_kernel(
    v_tr: jax.Array,
    dt_ms: float = DT_MS,
    taus_ms: Sequence[float] = (2.0, 8.0, 25.0),
    v_th: float = -30.0,
    width_mV: float = 4.0,
    stride: int = 10,
) -> jax.Array:
    """Multi-scale Gaussian-convolved smooth event density (differentiable across spike counts)."""
    s = jax.nn.sigmoid((v_tr - v_th) / width_mV)
    # Normalize as approximate instantaneous rate density (not exact spike count)
    n_t = int(v_tr.shape[0])
    out_parts = []
    for tau in taus_ms:
        half_w = max(3, int(round(3.0 * tau / dt_ms)))
        t_k = jnp.arange(-half_w, half_w + 1, dtype=jnp.float64) * dt_ms
        ker = jnp.exp(-0.5 * (t_k / tau) ** 2)
        ker = ker / jnp.sum(ker)
        conv = jnp.convolve(s, ker, mode="same")
        out_parts.append(conv[::stride])
    return jnp.concatenate(out_parts)


def actual_spike_times_ms(spk_tr: np.ndarray, delta_tr: np.ndarray, dt_ms: float = DT_MS) -> np.ndarray:
    """Extract actual interpolated spike crossing times (ms) without referencing ground-truth indices."""
    s_idx = np.flatnonzero(np.asarray(spk_tr))
    if s_idx.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return s_idx.astype(np.float64) * dt_ms + np.asarray(delta_tr, dtype=np.float64)[s_idx]


def matched_event_distance(
    t_pred: np.ndarray,
    t_obs: np.ndarray,
    *,
    t_max: float = T_MS,
    count_penalty_ms: float = 15.0,
) -> float:
    """1D optimal-transport-like sorted spike-time distance with explicit count-mismatch penalty."""
    tp = np.sort(np.asarray(t_pred, dtype=np.float64))
    to = np.sort(np.asarray(t_obs, dtype=np.float64))
    n_p, n_o = int(tp.size), int(to.size)
    if n_p == 0 and n_o == 0:
        return 0.0
    n_m = min(n_p, n_o)
    timing_err = float(np.sum((tp[:n_m] - to[:n_m]) ** 2)) if n_m > 0 else 0.0
    n_diff = abs(n_p - n_o)
    denom = max(n_o, 1)
    # Include both count mismatch penalty and bounded timing error
    return float(np.sqrt((timing_err + n_diff * (count_penalty_ms ** 2)) / denom))


def voltage_sample_indices(spk_idx: np.ndarray, n_steps: int = N_STEPS, stride: int = 5, excl: int = 3) -> np.ndarray:
    """Subsample voltage indices excluding steps immediately adjacent to spikes."""
    cand = np.arange(0, n_steps, stride, dtype=np.int32)
    keep = np.ones_like(cand, dtype=bool)
    for sk in spk_idx:
        keep &= np.abs(cand - int(sk)) > excl
    return cand[keep]


def make_smooth_protocol_obs(
    i_ext_jnp: jax.Array,
    *,
    dt_ms: float = DT_MS,
    eif_ablate: bool = False,
    v_stride: int = 5,
    k_stride: int = 10,
    w_clip: float = 1.0,
    w_kern: float = 25.0,
) -> Callable[[jax.Array], jax.Array]:
    """Build smooth event-aware observable vector combining clipped voltage + multi-scale event kernel."""
    def _obs(eta: jax.Array) -> jax.Array:
        v_tr, _, _, _ = simulate_adex_exp(jnp.exp(eta), i_ext_jnp, dt_ms=dt_ms, eif_ablate=eif_ablate)
        vc = clipped_voltage(v_tr)[::v_stride] * w_clip
        sk = soft_spike_rate_kernel(v_tr, dt_ms=dt_ms, stride=k_stride) * w_kern
        return jnp.concatenate([vc, sk])

    return _obs


def fit_two_stage_hybrid(
    eta_init: np.ndarray,
    bounds: Sequence[tuple[float, float]],
    smooth_loss_fn: Callable[[jax.Array], jax.Array],
    exact_loss_fn: Callable[[jax.Array], jax.Array],
    spike_count_match_fn: Callable[[np.ndarray], bool],
    *,
    stage1_maxiter: int = 80,
    stage2_maxiter: int = 60,
    gtol: float = 1e-8,
    ftol: float = 1e-12,
    pre_jitted_vg: bool = False,
) -> dict[str, Any]:
    """Stage 1 smooth event-aware L-BFGS-B -> Stage 2 exact substep-event L-BFGS-B polish.

    Stage 2 activates ONLY if Stage 1 lands in the exact matching spike-count basin.
    When ``pre_jitted_vg=True``, ``smooth_loss_fn`` and ``exact_loss_fn`` must already
    be JIT-compiled ``(value, grad)`` callables taking ``eta`` only (avoids recompiling
    per seed inside multi-seed loops).
    """
    nfev_total = 0

    def _run_lbfgs(fn_val_grad, x0, maxiter):
        nonlocal nfev_total

        def _obj(x):
            nonlocal nfev_total
            nfev_total += 1
            v, g = fn_val_grad(jnp.asarray(x, dtype=jnp.float64))
            vf = float(v)
            gnp = np.asarray(g, dtype=jnp.float64)
            if not np.isfinite(vf) or not np.all(np.isfinite(gnp)):
                return 1e12, np.zeros_like(x)
            return vf, gnp

        res = minimize(
            _obj,
            np.asarray(x0, dtype=np.float64).copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter},
        )
        return res

    s1_vg = smooth_loss_fn if pre_jitted_vg else jax.jit(jax.value_and_grad(smooth_loss_fn))
    res1 = _run_lbfgs(s1_vg, eta_init, stage1_maxiter)
    eta1 = np.asarray(res1.x, dtype=np.float64)
    in_basin = bool(spike_count_match_fn(eta1))

    stage2_activated = False
    stage2_converged = False
    stage2_nit = 0
    stage2_message = "skipped_spike_count_mismatch"
    exact_loss_final = float("nan")
    eta_final = eta1

    if in_basin:
        stage2_activated = True
        s2_vg = exact_loss_fn if pre_jitted_vg else jax.jit(jax.value_and_grad(exact_loss_fn))
        res2 = _run_lbfgs(s2_vg, eta1, stage2_maxiter)
        eta2 = np.asarray(res2.x, dtype=np.float64)
        stage2_converged = bool(res2.success)
        stage2_nit = int(res2.nit)
        stage2_message = str(res2.message)
        exact_loss_final = float(res2.fun)
        # Accept Stage 2 only if it stays in matching spike-count basin and is finite
        if np.isfinite(exact_loss_final) and spike_count_match_fn(eta2):
            eta_final = eta2
        else:
            stage2_message = f"reverted_to_stage1 ({stage2_message})"

    return {
        "eta_hat": eta_final,
        "theta_hat": np.exp(eta_final),
        "stage1_loss": float(res1.fun),
        "stage1_nit": int(res1.nit),
        "stage1_converged": bool(res1.success),
        "stage1_message": str(res1.message),
        "stage1_in_spike_basin": in_basin,
        "stage2_activated": stage2_activated,
        "stage2_converged": stage2_converged,
        "stage2_nit": stage2_nit,
        "stage2_message": stage2_message,
        "exact_loss_final": exact_loss_final if np.isfinite(exact_loss_final) else None,
        "nfev_total": int(nfev_total),
    }


def fit_event_aware_lm(
    eta_init: np.ndarray,
    bounds: Sequence[tuple[float, float]],
    sim_all_fn: Callable[[jax.Array], Sequence[tuple[jax.Array, jax.Array, jax.Array]]],
    targets: Sequence[dict[str, Any]],
    jac_res_fn: Callable[..., tuple[jax.Array, jax.Array]],
    *,
    stage1_maxfev: int = 600,
    stage2_maxiter: int = 40,
    sigma_v: float = SIGMA_V_MV,
    sigma_t: float = SIGMA_T_MS,
) -> dict[str, Any]:
    """Line-search-free Stage 1 Powell + Stage 2 dynamic-index damped Levenberg-Marquardt.

    Stage 1 minimizes forward-only ``clipped_voltage + matched_event_distance`` (immune to
    hard-reset micro-jumps that crash Wolfe line search in L-BFGS-B).
    Stage 2 activates iff Stage 1 lands with matching spike counts across all protocols,
    and dynamically re-binds each iterate's actual spike crossing indices ``s_cur`` as
    JAX integer array arguments to ``jac_res_fn(eta, s_cur)`` (compiling once per battery).
    """
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    target_counts = [int(t["n_spk"]) for t in targets]
    nfev_total = 0

    def _stage1_obj(eta_np: np.ndarray) -> float:
        nonlocal nfev_total
        nfev_total += 1
        outs = sim_all_fn(jnp.asarray(eta_np, dtype=jnp.float64))
        total = 0.0
        for out_p, tgt in zip(outs, targets):
            v_tr, spk_tr, d_tr = out_p
            vc_p = np.asarray(clipped_voltage(v_tr))[::5]
            total += float(np.mean(((vc_p - tgt["v_clip"]) / sigma_v) ** 2))
            if tgt["n_spk"] > 0 or int(np.sum(np.asarray(spk_tr))) > 0:
                tp = actual_spike_times_ms(np.asarray(spk_tr), np.asarray(d_tr))
                td = matched_event_distance(tp, tgt["t_spk"])
                # Balance timing distance against clipped-voltage MSE in Stage 1
                total += float((td / max(sigma_t * 10.0, 1.0)) ** 2)
        return 0.5 * total

    def _extract_counts_and_indices(eta_np: np.ndarray) -> tuple[list[int], list[np.ndarray]]:
        outs = sim_all_fn(jnp.asarray(eta_np, dtype=jnp.float64))
        cnts = []
        idxs = []
        for _, spk_tr, _ in outs:
            si = np.flatnonzero(np.asarray(spk_tr)).astype(np.int32)
            cnts.append(int(si.size))
            idxs.append(si)
        return cnts, idxs

    eta0_clip = np.clip(np.asarray(eta_init, dtype=np.float64), lo, hi)
    # Try Stage 1 only when not already in matching basin (or keep best of init vs Stage 1)
    init_cnts, init_idxs = _extract_counts_and_indices(eta0_clip)
    init_obj = _stage1_obj(eta0_clip)
    res1 = minimize(
        _stage1_obj,
        eta0_clip,
        method="Powell",
        bounds=bounds,
        options={"maxfev": stage1_maxfev, "ftol": 1e-5, "xtol": 1e-4},
    )
    eta_s1 = np.clip(np.asarray(res1.x, dtype=np.float64), lo, hi)
    if float(res1.fun) < init_obj:
        eta_cur = eta_s1
        cnts_cur, idxs_cur = _extract_counts_and_indices(eta_cur)
    else:
        eta_cur = eta0_clip
        cnts_cur, idxs_cur = init_cnts, init_idxs
    in_basin = cnts_cur == target_counts

    stage2_activated = False
    stage2_converged = False
    stage2_nit = 0
    stage2_message = "skipped_spike_count_mismatch"
    exact_loss_final: float | None = None

    if in_basin:
        stage2_activated = True
        lam = 1e-2
        s_args = tuple(jnp.asarray(si, dtype=jnp.int32) for si in idxs_cur)
        r_cur, j_cur = jac_res_fn(jnp.asarray(eta_cur, dtype=jnp.float64), *s_args)
        r_np = np.asarray(r_cur, dtype=np.float64)
        j_np = np.asarray(j_cur, dtype=np.float64)
        loss_cur = 0.5 * float(np.sum(r_np * r_np))
        nfev_total += 1
        stage2_message = "maxiter_reached"

        for k in range(stage2_maxiter):
            stage2_nit = k + 1
            jtj = j_np.T @ j_np
            g = j_np.T @ r_np
            diag_s = np.maximum(np.diag(jtj), 1e-6)
            accepted = False
            best_step_norm = float("inf")
            for _ in range(7):
                mat = jtj + lam * np.diag(diag_s)
                try:
                    step = -np.linalg.solve(mat, g)
                except np.linalg.LinAlgError:
                    lam = min(lam * 10.0, 1e8)
                    continue
                if not np.all(np.isfinite(step)):
                    lam = min(lam * 10.0, 1e8)
                    continue
                eta_cand = np.clip(eta_cur + step, lo, hi)
                step_norm = float(np.linalg.norm(eta_cand - eta_cur))
                best_step_norm = min(best_step_norm, step_norm)
                cnts_c, idxs_c = _extract_counts_and_indices(eta_cand)
                nfev_total += 1
                if cnts_c == target_counts:
                    sc_args = tuple(jnp.asarray(si, dtype=jnp.int32) for si in idxs_c)
                    rc, jc = jac_res_fn(jnp.asarray(eta_cand, dtype=jnp.float64), *sc_args)
                    rc_np = np.asarray(rc, dtype=np.float64)
                    jc_np = np.asarray(jc, dtype=np.float64)
                    loss_c = 0.5 * float(np.sum(rc_np * rc_np))
                    if np.isfinite(loss_c) and np.all(np.isfinite(jc_np)) and loss_c < loss_cur:
                        rel_dec = (loss_cur - loss_c) / max(loss_cur, 1e-12)
                        eta_cur = eta_cand
                        r_np = rc_np
                        j_np = jc_np
                        loss_cur = loss_c
                        lam = max(lam / 3.0, 1e-7)
                        accepted = True
                        if step_norm < 1e-7 or (rel_dec < 1e-12 and step_norm < 1e-4):
                            stage2_converged = True
                            stage2_message = "converged_step_or_loss"
                        break
                lam = min(lam * 5.0, 1e8)
            if stage2_converged:
                break
            if not accepted:
                if best_step_norm < 1e-6:
                    stage2_converged = True
                    stage2_message = "converged_min_step"
                else:
                    stage2_message = "damping_exhausted"
                break
        exact_loss_final = float(loss_cur / max(r_np.size, 1))

    return {
        "eta_hat": eta_cur,
        "theta_hat": np.exp(eta_cur),
        "stage1_loss": float(res1.fun),
        "stage1_nit": int(res1.nit),
        "stage1_converged": bool(res1.success),
        "stage1_message": str(res1.message),
        "stage1_in_spike_basin": in_basin,
        "stage2_activated": stage2_activated,
        "stage2_converged": stage2_converged,
        "stage2_nit": stage2_nit,
        "stage2_message": stage2_message,
        "exact_loss_final": exact_loss_final,
        "nfev_total": int(nfev_total),
    }


def fisher_summary(rep, p: int = 6) -> dict[str, Any]:
    """Compact JSON-safe summary of a ``FisherReport`` including CRLB relative errors (%)."""
    if rep.rank == p:
        cov = np.linalg.inv(rep.fisher)
        crlb_rel_pct = (np.sqrt(np.maximum(np.diag(cov), 0.0)) * 100.0).tolist()
        log_det = float(np.sum(np.log(np.maximum(rep.singular_values, 1e-300))) * 2.0)
        d_opt = float(log_det / p)
        e_opt = float(rep.singular_values[-1] ** 2)
        a_opt = float(np.trace(cov))
    else:
        crlb_rel_pct = None
        d_opt = None
        e_opt = float(rep.singular_values[-1] ** 2) if rep.singular_values.size >= p else 0.0
        a_opt = None
    return {
        "m_obs": int(rep.jacobian.shape[0]),
        "rank": int(rep.rank),
        "rank_tol": float(rep.rank_tol),
        "singular_values": rep.singular_values.tolist(),
        "condition": float(rep.condition) if np.isfinite(rep.condition) else None,
        "d_opt_logdet_over_p": d_opt,
        "e_opt_lam_min": e_opt,
        "a_opt_trace_inv": a_opt,
        "null_space_dim": int(rep.null_space.shape[1]),
        "null_space_vectors": rep.null_space.tolist(),
        "crlb_rel_pct": crlb_rel_pct,
    }


def evaluate_protocol_admissibility(
    i_ext_pA: np.ndarray,
    theta: np.ndarray = THETA_TRUE,
    *,
    dt_ms: float = DT_MS,
    max_abs_i_pA: float = 400.0,
    min_v_mV: float = -90.0,
    max_rate_hz: float = 80.0,
) -> dict[str, Any]:
    """Check physical admissibility constraints for one current-clamp protocol."""
    v_tr, _, spk_tr, delta_tr = simulate_adex_exp(
        jnp.asarray(theta, dtype=jnp.float64),
        jnp.asarray(i_ext_pA, dtype=jnp.float64),
        dt_ms=dt_ms,
    )
    v_np = np.asarray(v_tr, dtype=np.float64)
    t_spk = actual_spike_times_ms(np.asarray(spk_tr), np.asarray(delta_tr), dt_ms=dt_ms)
    dur_s = float(i_ext_pA.size * dt_ms * 1e-3)
    rate_hz = float(t_spk.size / max(dur_s, 1e-9))
    max_i = float(np.max(np.abs(i_ext_pA)))
    v_min = float(np.min(v_np))
    v_max = float(np.max(v_np))
    energy = float(np.sum(i_ext_pA ** 2) * dt_ms)
    charge = float(np.sum(np.abs(i_ext_pA)) * dt_ms)
    admissible = (max_i <= max_abs_i_pA + 1e-9) and (v_min >= min_v_mV - 1e-9) and (rate_hz <= max_rate_hz + 1e-9)
    return {
        "admissible": bool(admissible),
        "max_abs_i_pA": max_i,
        "v_min_mV": v_min,
        "v_max_mV": v_max,
        "n_spikes": int(t_spk.size),
        "mean_rate_hz": rate_hz,
        "energy_pA2_ms": energy,
        "charge_pA_ms": charge,
    }


# ---------------------------------------------------------------------------
# SCI-BIOPHYS-IDENT-OED-2 Extensions
# ---------------------------------------------------------------------------

def phase_aligned_voltage(
    v_tr: np.ndarray,
    spk_tr: np.ndarray,
    delta_tr: np.ndarray,
    *,
    dt_ms: float = DT_MS,
    n_phase_bins: int = 8,
    v_cap: float = -46.0,
    beta: float = 0.5,
) -> np.ndarray:
    """Compute clipped subthreshold/interspike phase-aligned voltage summary.

    Maps each interspike interval onto ``n_phase_bins`` normalized phase points
    ``phi in [0.1, 0.9]`` to separate waveform shape from discrete AP reset-cliff
    misalignment. Falls back to uniformly sampled clipped voltage when < 2 spikes.
    """
    v_np = np.asarray(v_tr, dtype=np.float64)
    # Soft upper clamp matching clipped_voltage in NumPy
    z = beta * (v_cap - v_np)
    vc = v_cap - np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0)))) / beta
    t_spk = actual_spike_times_ms(spk_tr, delta_tr, dt_ms=dt_ms)
    t_grid = np.arange(v_np.size, dtype=np.float64) * dt_ms
    if t_spk.size < 2:
        idx = np.linspace(0, max(v_np.size - 1, 0), n_phase_bins).astype(int)
        return vc[idx]
    phis = np.linspace(0.12, 0.88, n_phase_bins)
    isi_curves = []
    for k in range(t_spk.size - 1):
        t0 = t_spk[k] + TREF_MS
        t1 = t_spk[k + 1] - 0.5
        if t1 > t0 + dt_ms:
            tq = t0 + phis * (t1 - t0)
            isi_curves.append(np.interp(tq, t_grid, vc))
    if not isi_curves:
        idx = np.linspace(0, max(v_np.size - 1, 0), n_phase_bins).astype(int)
        return vc[idx]
    return np.mean(np.stack(isi_curves, axis=0), axis=0)


def compute_event_transition_density(
    theta_log: np.ndarray,
    i_ext_list: Sequence[np.ndarray],
    sim_count_fn: Callable[[jax.Array], Sequence[int]] | None = None,
    *,
    dt_ms: float = DT_MS,
    rel_step: float = 0.05,
    n_dirs: int = 12,
    seed: int = 9700,
) -> dict[str, Any]:
    """Estimate spike-count transition density across local log-parameter perturbations.

    Measures the fraction of orthogonal axis and random unit-sphere perturbations
    of radius ``rel_step`` in log-parameter space that change the spike count on
    at least one protocol, plus the mean absolute count change per perturbation.
    """
    eta0 = np.asarray(theta_log, dtype=np.float64)
    p = int(eta0.size)

    def _counts(eta_np: np.ndarray) -> np.ndarray:
        if sim_count_fn is not None:
            return np.asarray(sim_count_fn(jnp.asarray(eta_np, dtype=jnp.float64)), dtype=np.int32)
        th = jnp.exp(jnp.asarray(eta_np, dtype=jnp.float64))
        out = []
        for i_ext in i_ext_list:
            _, _, spk, _ = simulate_adex_exp(th, jnp.asarray(i_ext, dtype=jnp.float64), dt_ms=dt_ms)
            out.append(int(np.sum(np.asarray(spk))))
        return np.asarray(out, dtype=np.int32)

    base_c = _counts(eta0)
    rng = np.random.default_rng(seed)
    dirs: list[np.ndarray] = []
    for j in range(p):
        e = np.zeros(p, dtype=np.float64)
        e[j] = 1.0
        dirs.append(e)
        dirs.append(-e)
    for _ in range(n_dirs):
        v = rng.standard_normal(p)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        dirs.append(v)

    n_jump = 0
    total_abs_delta = 0.0
    max_delta = 0
    for d in dirs:
        c = _counts(eta0 + rel_step * d)
        diff = int(np.sum(np.abs(c - base_c)))
        if diff > 0:
            n_jump += 1
        total_abs_delta += float(diff)
        if diff > max_delta:
            max_delta = diff
    n_tot = len(dirs)
    return {
        "base_counts": [int(x) for x in base_c.tolist()],
        "rel_step": float(rel_step),
        "n_perturbations": int(n_tot),
        "jump_fraction": float(n_jump / max(n_tot, 1)),
        "mean_abs_count_delta": float(total_abs_delta / max(n_tot, 1)),
        "max_abs_count_delta": int(max_delta),
    }


def make_trial_battery_kernels(
    i_ext_batch: np.ndarray,
    *,
    dt_ms: float = DT_MS,
    v_stride: int = 5,
    sigma_v: float = SIGMA_V_MV,
    sigma_t: float = SIGMA_T_MS,
    use_clipped: bool = False,
    v_cap: float = -46.0,
    beta: float = 0.5,
) -> tuple[Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]], Callable[..., tuple[jax.Array, jax.Array]]]:
    """Build hoisted JIT forward and ``jax.jacfwd`` residual kernels for a fixed-shape battery.

    Compiles once per ``(dt_ms, n_trials, n_steps, use_clipped)`` regardless of which
    protocol waveforms are supplied if waveforms are closed over per battery; here
    ``i_ext_batch`` is passed as a JAX argument so a single compilation serves ALL
    batteries of identical ``(n_trials, n_steps)``!
    """
    n_trials, n_steps = i_ext_batch.shape
    v_idx = jnp.arange(0, n_steps, v_stride, dtype=jnp.int32)

    @jax.jit
    def _sim_batch(eta: jax.Array, i_batch: jax.Array):
        theta = jnp.exp(eta)

        def _one(i_ext):
            v_tr, _, spk_tr, d_tr = simulate_adex_exp(theta, i_ext, dt_ms=dt_ms)
            return v_tr, spk_tr, d_tr

        return jax.vmap(_one)(i_batch)

    @jax.jit
    def _res_and_jac_raw(
        eta: jax.Array,
        i_batch: jax.Array,
        v_tgt_batch: jax.Array,
        t_tgt_batch: jax.Array,
        t_mask_batch: jax.Array,
        spk_idx_batch: jax.Array,
    ):
        def _res(e):
            theta = jnp.exp(e)

            def _one(i_ext, v_tgt, t_tgt, t_mask, s_idx):
                v_tr, _, _, d_tr = simulate_adex_exp(theta, i_ext, dt_ms=dt_ms)
                vv = clipped_voltage(v_tr, v_cap=v_cap, beta=beta) if use_clipped else v_tr
                rv = (vv[v_idx] - v_tgt) / sigma_v
                # Dynamic safe gathering over padded s_idx (inactive slots masked to 0)
                s_safe = jnp.clip(s_idx, 0, n_steps - 1)
                t_pred = s_safe.astype(jnp.float64) * dt_ms + d_tr[s_safe]
                rt = ((t_pred - t_tgt) / sigma_t) * t_mask
                return jnp.concatenate([rv, rt])

            return jax.vmap(_one)(i_batch, v_tgt_batch, t_tgt_batch, t_mask_batch, spk_idx_batch).reshape(-1)

        r = _res(eta)
        j = jax.jacfwd(_res)(eta)
        return r, j

    return _sim_batch, _res_and_jac_raw


def run_equal_budget_lm(
    algorithm: str,
    eta_init: np.ndarray,
    bounds: Sequence[tuple[float, float]],
    i_batch_jnp: jax.Array,
    targets: Sequence[dict[str, Any]],
    sim_batch_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    jac_res_fn: Callable[..., tuple[jax.Array, jax.Array]],
    *,
    dt_ms: float = DT_MS,
    v_stride: int = 5,
    max_fwd_equiv_evals: int = 700,
    sigma_v: float = SIGMA_V_MV,
    sigma_t: float = SIGMA_T_MS,
    seed: int = 0,
    use_clipped_target: bool = True,
    max_spikes_pad: int = 32,
) -> dict[str, Any]:
    """Run one matched-budget inference algorithm counting exact forward-equivalent evaluations.

    Cost model: 1 forward simulation of the full battery = 1 fwd-equiv eval;
    1 ``jax.jacfwd`` residual+Jacobian over ``p`` parameters = ``p + 1`` fwd-equiv evals.
    Supported algorithms:
      - ``A1_raw_lm``: dynamic-index LM on raw voltage + timing.
      - ``A2_clipped_lm``: dynamic-index LM on clipped voltage + timing.
      - ``A3_subthresh_seq_clipped_lm``: subthreshold/clipped Stage-1 coordinate polish
        on ``(gL, C, a)`` -> full 6-param clipped LM.
      - ``A4_powell_clipped_lm``: bounded Powell warm start -> clipped LM.
      - ``A5_multistart_clipped_lm``: 4-start LHS multistart clipped LM under the same total budget.
    """
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    p = int(lo.size)
    n_trials = int(i_batch_jnp.shape[0])
    jac_cost = p + 1

    target_counts = [int(t["n_spk"]) for t in targets]
    max_k = max(max_spikes_pad, max(target_counts, default=1), 1)
    v_key = "v_clip" if use_clipped_target else "v_raw"
    v_tgt_mat = jnp.asarray(np.stack([t[v_key] for t in targets], axis=0), dtype=jnp.float64)
    t_tgt_mat = np.zeros((n_trials, max_k), dtype=np.float64)
    t_mask_mat = np.zeros((n_trials, max_k), dtype=np.float64)
    for ti, t in enumerate(targets):
        nk = int(t["n_spk"])
        if nk > 0:
            t_tgt_mat[ti, :nk] = t["t_spk"][:nk]
            t_mask_mat[ti, :nk] = 1.0
    t_tgt_jnp = jnp.asarray(t_tgt_mat, dtype=jnp.float64)
    t_mask_jnp = jnp.asarray(t_mask_mat, dtype=jnp.float64)

    budget_used = 0

    def _sim_and_stage1_obj(eta_np: np.ndarray) -> tuple[float, list[int], np.ndarray]:
        nonlocal budget_used
        budget_used += 1
        v_b, s_b, d_b = sim_batch_fn(jnp.asarray(eta_np, dtype=jnp.float64), i_batch_jnp)
        v_np = np.asarray(v_b, dtype=np.float64)
        s_np = np.asarray(s_b)
        d_np = np.asarray(d_b, dtype=np.float64)
        total = 0.0
        cnts: list[int] = []
        s_pad = np.zeros((n_trials, max_k), dtype=np.int32)
        for ti, tgt in enumerate(targets):
            si = np.flatnonzero(s_np[ti]).astype(np.int32)
            nk = int(si.size)
            cnts.append(nk)
            if nk > 0:
                s_pad[ti, : min(nk, max_k)] = si[:max_k]
            vv = v_np[ti]
            if use_clipped_target:
                z = 0.5 * (-46.0 - vv)
                vv = -46.0 - np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0)))) / 0.5
            total += float(np.mean(((vv[::v_stride] - tgt[v_key]) / sigma_v) ** 2))
            if tgt["n_spk"] > 0 or nk > 0:
                tp = actual_spike_times_ms(s_np[ti], d_np[ti], dt_ms=dt_ms)
                td = matched_event_distance(tp, tgt["t_spk"])
                total += float((td / max(sigma_t * 10.0, 1.0)) ** 2)
        return 0.5 * total, cnts, s_pad

    def _run_lm_from(eta_start: np.ndarray, local_cap: int) -> tuple[np.ndarray, float, bool, int, str]:
        nonlocal budget_used
        start_used = budget_used
        eta_cur = np.clip(np.asarray(eta_start, dtype=np.float64), lo, hi)
        s1_obj, cnts_cur, s_pad_cur = _sim_and_stage1_obj(eta_cur)
        best_eta = eta_cur.copy()
        best_s1 = s1_obj

        if cnts_cur != target_counts:
            # Quick bounded fallback? Caller handles warm start.
            return best_eta, best_s1, False, 0, "init_count_mismatch"

        if (budget_used - start_used) + jac_cost > local_cap:
            return best_eta, best_s1, False, 0, "budget_exhausted_before_jac"

        r_cur, j_cur = jac_res_fn(
            jnp.asarray(eta_cur, dtype=jnp.float64),
            i_batch_jnp,
            v_tgt_mat,
            t_tgt_jnp,
            t_mask_jnp,
            jnp.asarray(s_pad_cur, dtype=jnp.int32),
        )
        budget_used += jac_cost
        r_np = np.asarray(r_cur, dtype=np.float64)
        j_np = np.asarray(j_cur, dtype=np.float64)
        loss_cur = 0.5 * float(np.sum(r_np * r_np))
        lam = 1e-2
        converged = False
        nit = 0
        msg = "budget_or_maxiter"

        while (budget_used - start_used) + 1 + jac_cost <= local_cap and nit < 60:
            nit += 1
            jtj = j_np.T @ j_np
            g = j_np.T @ r_np
            diag_s = np.maximum(np.diag(jtj), 1e-6)
            accepted = False
            best_step = float("inf")
            for _ in range(6):
                if (budget_used - start_used) + 1 > local_cap:
                    break
                mat = jtj + lam * np.diag(diag_s)
                try:
                    step = -np.linalg.solve(mat, g)
                except np.linalg.LinAlgError:
                    lam = min(lam * 10.0, 1e8)
                    continue
                if not np.all(np.isfinite(step)):
                    lam = min(lam * 10.0, 1e8)
                    continue
                eta_c = np.clip(eta_cur + step, lo, hi)
                step_norm = float(np.linalg.norm(eta_c - eta_cur))
                best_step = min(best_step, step_norm)
                obj_c, cnts_c, s_pad_c = _sim_and_stage1_obj(eta_c)
                if obj_c < best_s1:
                    best_s1 = obj_c
                    best_eta = eta_c.copy()
                if cnts_c == target_counts and (budget_used - start_used) + jac_cost <= local_cap:
                    rc, jc = jac_res_fn(
                        jnp.asarray(eta_c, dtype=jnp.float64),
                        i_batch_jnp,
                        v_tgt_mat,
                        t_tgt_jnp,
                        t_mask_jnp,
                        jnp.asarray(s_pad_c, dtype=jnp.int32),
                    )
                    budget_used += jac_cost
                    rc_np = np.asarray(rc, dtype=np.float64)
                    jc_np = np.asarray(jc, dtype=np.float64)
                    loss_c = 0.5 * float(np.sum(rc_np * rc_np))
                    if np.isfinite(loss_c) and np.all(np.isfinite(jc_np)) and loss_c < loss_cur:
                        rel_dec = (loss_cur - loss_c) / max(loss_cur, 1e-12)
                        eta_cur = eta_c
                        best_eta = eta_c.copy()
                        r_np = rc_np
                        j_np = jc_np
                        loss_cur = loss_c
                        lam = max(lam / 3.0, 1e-7)
                        accepted = True
                        if step_norm < 1e-7 or (rel_dec < 1e-12 and step_norm < 1e-4):
                            converged = True
                            msg = "converged_step_or_loss"
                        break
                lam = min(lam * 5.0, 1e8)
            if converged:
                break
            if not accepted:
                if best_step < 1e-6:
                    converged = True
                    msg = "converged_min_step"
                else:
                    msg = "damping_exhausted"
                break
        return eta_cur, float(loss_cur / max(r_np.size, 1)), converged, nit, msg

    def _run_powell_slice(eta_start: np.ndarray, eval_cap: int, active_idx: list[int] | None = None) -> tuple[np.ndarray, float]:
        best_x = np.clip(np.asarray(eta_start, dtype=np.float64), lo, hi).copy()
        best_f = float("inf")
        start_b = budget_used

        def _f_sub(sub_x: np.ndarray) -> float:
            nonlocal best_f, best_x
            if budget_used - start_b >= eval_cap:
                return 1e9
            full = best_x.copy()
            if active_idx is None:
                full[:] = np.clip(sub_x, lo, hi)
            else:
                for k, j in enumerate(active_idx):
                    full[j] = np.clip(sub_x[k], lo[j], hi[j])
            fv, _, _ = _sim_and_stage1_obj(full)
            if fv < best_f:
                best_f = fv
                best_x = full.copy()
            return fv

        if active_idx is None:
            x0 = best_x.copy()
            bnds = list(bounds)
        else:
            x0 = np.array([best_x[j] for j in active_idx], dtype=np.float64)
            bnds = [bounds[j] for j in active_idx]
        minimize(_f_sub, x0, method="Powell", bounds=bnds, options={"maxfev": eval_cap, "ftol": 1e-5, "xtol": 1e-4})
        return best_x, best_f

    eta0 = np.clip(np.asarray(eta_init, dtype=np.float64), lo, hi)
    in_basin = False
    converged = False
    nit = 0
    msg = "unknown"
    final_loss = float("nan")
    eta_hat = eta0.copy()

    if algorithm in ("A1_raw_lm", "A2_clipped_lm"):
        # Direct LM if already in basin; otherwise tiny Powell scout (max 160 evals) -> LM
        obj0, cnts0, _ = _sim_and_stage1_obj(eta0)
        if cnts0 != target_counts:
            eta_w, _ = _run_powell_slice(eta0, min(180, max_fwd_equiv_evals // 2))
        else:
            eta_w = eta0
        rem = max(0, max_fwd_equiv_evals - budget_used)
        eta_hat, final_loss, converged, nit, msg = _run_lm_from(eta_w, rem)
        in_basin = msg not in ("init_count_mismatch",)
    elif algorithm == "A3_subthresh_seq_clipped_lm":
        # Stage 1: optimize (gL, C, a) = indices [0, 1, 2] on clipped/event objective first
        eta_sub, _ = _run_powell_slice(eta0, min(180, max_fwd_equiv_evals // 3), active_idx=[0, 1, 2])
        _, cnts_s, _ = _sim_and_stage1_obj(eta_sub)
        if cnts_s != target_counts and budget_used + 40 < max_fwd_equiv_evals:
            eta_sub, _ = _run_powell_slice(eta_sub, min(140, (max_fwd_equiv_evals - budget_used) // 2))
        rem = max(0, max_fwd_equiv_evals - budget_used)
        eta_hat, final_loss, converged, nit, msg = _run_lm_from(eta_sub, rem)
        in_basin = msg not in ("init_count_mismatch",)
    elif algorithm == "A4_powell_clipped_lm":
        eta_w, _ = _run_powell_slice(eta0, min(260, max_fwd_equiv_evals // 2))
        rem = max(0, max_fwd_equiv_evals - budget_used)
        eta_hat, final_loss, converged, nit, msg = _run_lm_from(eta_w, rem)
        in_basin = msg not in ("init_count_mismatch",)
    elif algorithm == "A5_multistart_clipped_lm":
        rng = np.random.default_rng(seed)
        n_starts = 4
        per_start = max(1, max_fwd_equiv_evals // n_starts)
        starts = [eta0]
        for _ in range(n_starts - 1):
            jitter = rng.uniform(-0.35, 0.35, size=p)
            starts.append(np.clip(eta0 + jitter, lo, hi))
        best_score = float("inf")
        for st in starts:
            rem_total = max_fwd_equiv_evals - budget_used
            if rem_total < 20:
                break
            cap = min(per_start, rem_total)
            eta_w, _ = _run_powell_slice(st, min(cap // 2, 70))
            rem_s = max(0, min(cap, max_fwd_equiv_evals - budget_used))
            eh, fl, cv, nt, ms = _run_lm_from(eta_w, rem_s)
            score = fl if np.isfinite(fl) and ms != "init_count_mismatch" else (1e6 + fl if np.isfinite(fl) else 1e9)
            if score < best_score:
                best_score = score
                eta_hat = eh
                final_loss = fl
                converged = cv
                nit = nt
                msg = ms
                in_basin = ms != "init_count_mismatch"
    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")

    return {
        "algorithm": algorithm,
        "eta_hat": eta_hat,
        "theta_hat": np.exp(eta_hat),
        "in_spike_basin": bool(in_basin),
        "converged": bool(converged),
        "nit": int(nit),
        "message": str(msg),
        "final_loss": float(final_loss) if np.isfinite(final_loss) else None,
        "fwd_equiv_evals": int(budget_used),
    }
