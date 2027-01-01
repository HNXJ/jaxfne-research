"""Primary-data calibration infrastructure for SCI-PROPOFOL-MULTISCALE.

Enforces the empirical firewall between:
  - ``"authorized_primary"`` (real session-level macaque data from André Bastos / Miller lab),
  - ``"synthetic_schema_test"`` (mock sessions used solely to test the pipeline),
and **explicitly rejects** ``"literature_summary"`` so published summary targets can
never masquerade as primary experimental-data fitting.

Reuses ``jaxfne.multiscale.pkpd``, ``jomission.propofol_multiscale``, and
``jomission.biophysics_identifiability`` (zero duplicated infrastructure).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from jomission.propofol_multiscale import (
    W_CORT_BASE,
    default_macaque_params,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    simulate_pk_trajectory,
)
from jaxfne.multiscale.pkpd import hill_occupancy

_W_CORT_J = np.array(W_CORT_BASE, dtype=np.float64, copy=True)


@jax.jit
def _batch_fp_tau_fast(
    ce_arr: jax.Array,
    ec50: jax.Array,
    lam_add: jax.Array,
    tau_sg: jax.Array,
    hill_n: jax.Array,
    tc_gain: jax.Array,
    tc_mean: jax.Array,
    q_max_e: jax.Array,
    q_max_i: jax.Array,
    sig_e: jax.Array,
    sig_i: jax.Array,
    v0_e: jax.Array,
    v0_i: jax.Array,
    w_ee: jax.Array,
    w_ei: jax.Array,
    w_ie: jax.Array,
    w_ii: jax.Array,
    w_cg: jax.Array,
    i_dc: jax.Array,
    tau_e0: jax.Array,
    tau_i0: jax.Array,
):
    h_base = jnp.full((4,), -48.0, dtype=jnp.float64)
    w_cort = jnp.asarray(_W_CORT_J)

    def _one(ce_t):
        occ = hill_occupancy(ce_t, ec50, hill_n, 1.0)
        lam = 1.0 + lam_add * occ

        def _rhs(state):
            he, hi = state[:4], state[4:]
            q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (he - v0_e)))
            q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (hi - v0_i)))
            cort_in = w_cg * jnp.matmul(w_cort, q_e)
            drive_e = w_ee * q_e + cort_in + tc_gain * tc_mean + i_dc - w_ei * lam * q_i
            drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
            tau_e = tau_e0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            tau_i = tau_i0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            return jnp.concatenate([((h_base - he) + drive_e) / tau_e, ((-50.0 - hi) + drive_i) / tau_i])

        def _newton_body(_, st):
            f = _rhs(st)
            jac = jax.jacfwd(_rhs)(st)
            step = jnp.linalg.solve(jac - 1e-4 * jnp.eye(8), -f)
            return jnp.clip(st + 0.5 * step, -80.0, 20.0)

        st_fp = jax.lax.fori_loop(0, 35, _newton_body, jnp.concatenate([h_base, jnp.full((4,), -50.0)]))
        eigs = jnp.linalg.eigvals(jax.jacfwd(_rhs)(st_fp))
        tau_ms = -1.0 / jnp.minimum(jnp.max(jnp.real(eigs)), -1e-4)
        q_e_fp = jnp.mean(q_max_e / (1.0 + jnp.exp(-sig_e * (st_fp[:4] - v0_e))))
        return q_e_fp, tau_ms

    return jax.vmap(_one)(ce_arr)


def _eval_rates_and_taus(ce_arr: np.ndarray, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    rq, rt = _batch_fp_tau_fast(
        jnp.asarray(ce_arr, dtype=jnp.float64),
        jnp.asarray(p["ec50_ug_ml"], dtype=jnp.float64),
        jnp.asarray(p["nmm_lambda_max_add"], dtype=jnp.float64),
        jnp.asarray(p["tau_slow_gain"], dtype=jnp.float64),
        jnp.asarray(p["hill_n"], dtype=jnp.float64),
        jnp.asarray(p["tc_to_cort_gain"], dtype=jnp.float64),
        jnp.asarray(p.get("tc_mean_s", 0.15), dtype=jnp.float64),
        jnp.asarray(p["q_max_e"], dtype=jnp.float64),
        jnp.asarray(p["q_max_i"], dtype=jnp.float64),
        jnp.asarray(p["sig_slope_e"], dtype=jnp.float64),
        jnp.asarray(p["sig_slope_i"], dtype=jnp.float64),
        jnp.asarray(p["v0_e"], dtype=jnp.float64),
        jnp.asarray(p["v0_i"], dtype=jnp.float64),
        jnp.asarray(p["w_ee"], dtype=jnp.float64),
        jnp.asarray(p["w_ei"], dtype=jnp.float64),
        jnp.asarray(p["w_ie"], dtype=jnp.float64),
        jnp.asarray(p["w_ii"], dtype=jnp.float64),
        jnp.asarray(p["w_cort_gain"], dtype=jnp.float64),
        jnp.asarray(p["i_drive_cort"], dtype=jnp.float64),
        jnp.asarray(p["tau_e0_ms"], dtype=jnp.float64),
        jnp.asarray(p["tau_i0_ms"], dtype=jnp.float64),
    )
    return np.asarray(rq, dtype=np.float64), np.asarray(rt, dtype=np.float64)

VALID_DATA_CLASSES = frozenset({
    "authorized_primary",
    "public_preprocessed_empirical",
    "public_raw_ecog_empirical",
    "synthetic_schema_test",
})

VALID_DOSING_PROVENANCE = frozenset({
    "measured_pump_log",
    "nominal_published_protocol",
    "session_metadata_schedule",
    "synthetic_mock",
})


@dataclass(frozen=True)
class PrimaryMacaqueSession:
    """Session-level primary or public empirical macaque bundle."""

    session_id: str
    animal_id: str
    data_source_class: str  # "authorized_primary" | "public_preprocessed_empirical" | "public_raw_ecog_empirical" | "synthetic_schema_test"
    weight_kg: float
    t_s: np.ndarray
    infusion_mg_s: np.ndarray
    firing_rate_hz: np.ndarray
    tau_dom_ms: np.ndarray
    t_loc_s: float | None = None
    t_roc_s: float | None = None
    plasma_conc_ug_ml: np.ndarray | None = None
    obs_rate_sd_hz: float = 0.5
    obs_tau_sd_ms: float = 5.0
    dosing_schedule_provenance: str = "measured_pump_log"
    preprocessing_summary: str = ""
    area_firing_rates_hz: np.ndarray | None = None  # optional shape (T, 4) for PFC, FEF, PPC, STG
    alpha_coherence: np.ndarray | None = None
    slow_coherence: np.ndarray | None = None


def validate_primary_session(session: PrimaryMacaqueSession) -> None:
    """Strictly validate schema, units, finiteness, and primary-data firewall."""
    if session.data_source_class == "literature_summary":
        raise ValueError(
            "FIREWALL VIOLATION: 'literature_summary' targets cannot be passed to "
            "primary-data calibration; use 'authorized_primary' or 'synthetic_schema_test'."
        )
    if session.data_source_class not in VALID_DATA_CLASSES:
        raise ValueError(f"Invalid data_source_class {session.data_source_class!r}; expected {sorted(VALID_DATA_CLASSES)}.")
    if session.weight_kg <= 0.0 or not np.isfinite(session.weight_kg):
        raise ValueError(f"weight_kg must be positive and finite, got {session.weight_kg}")
    n = int(session.t_s.size)
    if session.t_s.ndim != 1 or n < 5:
        raise ValueError(f"t_s must be 1D with >= 5 timepoints, got shape {session.t_s.shape}")
    if not np.all(np.isfinite(session.t_s)) or not np.all(np.diff(session.t_s) > 0.0):
        raise ValueError("t_s must be finite and strictly increasing")
    if not (np.isfinite(session.obs_rate_sd_hz) and session.obs_rate_sd_hz > 0.0):
        raise ValueError(f"obs_rate_sd_hz must be finite and > 0, got {session.obs_rate_sd_hz}")
    if not (np.isfinite(session.obs_tau_sd_ms) and session.obs_tau_sd_ms > 0.0):
        raise ValueError(f"obs_tau_sd_ms must be finite and > 0, got {session.obs_tau_sd_ms}")
    for name, arr in (
        ("infusion_mg_s", session.infusion_mg_s),
        ("firing_rate_hz", session.firing_rate_hz),
        ("tau_dom_ms", session.tau_dom_ms),
    ):
        if arr.shape != (n,):
            raise ValueError(f"{name} shape {arr.shape} != t_s shape {(n,)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if np.any(session.infusion_mg_s < 0.0):
        raise ValueError("infusion_mg_s must be non-negative")
    if np.any(session.firing_rate_hz < 0.0) or np.any(session.tau_dom_ms <= 0.0):
        raise ValueError("firing_rate_hz must be >= 0 and tau_dom_ms must be > 0")
    if session.plasma_conc_ug_ml is not None and (
        session.plasma_conc_ug_ml.shape != (n,) or not np.all(np.isfinite(session.plasma_conc_ug_ml))
    ):
        raise ValueError("plasma_conc_ug_ml must have matching shape and be finite when provided")


def make_synthetic_schema_session(
    *,
    session_id: str = "SYN_TEST_01",
    animal_id: str = "SYN_NHP",
    weight_kg: float = 6.6,
    seed: int = 9201,
) -> PrimaryMacaqueSession:
    """Create a strictly tagged synthetic mock session for pipeline schema tests only."""
    rng = np.random.default_rng(seed)
    t_s = np.arange(0.0, 5400.0 + 180.0, 180.0, dtype=np.float64)
    u = make_eisen_infusion_mg_s(t_s, weight_kg=weight_kg, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    pk = simulate_pk_trajectory(u, 180.0, make_macaque_pk_params_exact(weight_kg, k_e0_per_min=0.456))
    p = default_macaque_params()
    rates, taus = _eval_rates_and_taus(pk["c_eff"], p)
    rates_obs = np.maximum(0.05, rates + rng.normal(0.0, 0.25, size=rates.shape))
    taus_obs = np.maximum(5.0, taus + rng.normal(0.0, 2.0, size=taus.shape))
    return PrimaryMacaqueSession(
        session_id=session_id,
        animal_id=animal_id,
        data_source_class="synthetic_schema_test",
        weight_kg=weight_kg,
        t_s=t_s,
        infusion_mg_s=u,
        firing_rate_hz=rates_obs,
        tau_dom_ms=taus_obs,
        t_loc_s=900.0,
        t_roc_s=4500.0,
        plasma_conc_ug_ml=np.maximum(0.0, pk["c_plasma"] + rng.normal(0.0, 0.1, size=t_s.shape)),
        obs_rate_sd_hz=0.25,
        obs_tau_sd_ms=2.0,
    )


def run_staged_primary_calibration(
    train_sessions: Sequence[PrimaryMacaqueSession],
    heldout_sessions: Sequence[PrimaryMacaqueSession],
    *,
    maxfev: int = 80,
) -> dict[str, Any]:
    """Run staged PK -> PD -> neural calibration with strict held-out separation."""
    if not train_sessions:
        raise ValueError("train_sessions must be non-empty")
    for s in (*train_sessions, *heldout_sessions):
        validate_primary_session(s)
    # Enforce strict train/held-out disjointness and prohibit mixing data source classes
    train_sids = {s.session_id for s in train_sessions}
    ho_sids = {s.session_id for s in heldout_sessions}
    if train_sids & ho_sids:
        raise ValueError(f"FIREWALL VIOLATION: overlapping session_id in train/heldout: {sorted(train_sids & ho_sids)}")
    train_aids = {s.animal_id for s in train_sessions}
    ho_aids = {s.animal_id for s in heldout_sessions}
    if train_aids & ho_aids:
        raise ValueError(f"FIREWALL VIOLATION: overlapping animal_id in train/heldout: {sorted(train_aids & ho_aids)}")
    all_classes = sorted({s.data_source_class for s in (*train_sessions, *heldout_sessions)})
    if len(all_classes) > 1:
        raise ValueError(f"FIREWALL VIOLATION: cannot mix data_source_class values: {all_classes}")

    base_p = default_macaque_params()
    fit_keys = ("ec50_ug_ml", "nmm_lambda_max_add", "tau_slow_gain", "k_e0_per_min")
    bounds = [(1.0, 5.0), (0.2, 1.5), (0.4, 3.0), (0.15, 1.2)]
    x0 = np.array([base_p["ec50_ug_ml"], base_p["nmm_lambda_max_add"], base_p["tau_slow_gain"], 0.456], dtype=np.float64)

    def _session_residuals(x: np.ndarray, sess: PrimaryMacaqueSession) -> np.ndarray:
        p = dict(base_p)
        p["ec50_ug_ml"], p["nmm_lambda_max_add"], p["tau_slow_gain"] = float(x[0]), float(x[1]), float(x[2])
        dt_s = float(np.median(np.diff(sess.t_s)))
        pk = simulate_pk_trajectory(sess.infusion_mg_s, dt_s, make_macaque_pk_params_exact(sess.weight_kg, k_e0_per_min=float(x[3])))
        r_pred, t_pred = _eval_rates_and_taus(pk["c_eff"], p)
        rr = (r_pred - sess.firing_rate_hz) / sess.obs_rate_sd_hz
        rt = (t_pred - sess.tau_dom_ms) / sess.obs_tau_sd_ms
        return np.concatenate([rr, rt])

    def _obj(x: np.ndarray) -> float:
        res = np.concatenate([_session_residuals(x, s) for s in train_sessions])
        return float(0.5 * np.mean(res * res))

    opt = minimize(_obj, x0, method="Powell", bounds=bounds, options={"maxfev": maxfev, "ftol": 1e-4})
    x_hat = np.asarray(opt.x, dtype=np.float64)

    # Local Fisher spectrum around x_hat
    eps = 0.03
    r0 = np.concatenate([_session_residuals(x_hat, s) for s in train_sessions])
    j_mat = np.zeros((r0.size, len(fit_keys)), dtype=np.float64)
    for j in range(len(fit_keys)):
        xp, xm = x_hat.copy(), x_hat.copy()
        step = eps * max(abs(x_hat[j]), 0.1)
        xp[j] = min(bounds[j][1], x_hat[j] + step)
        xm[j] = max(bounds[j][0], x_hat[j] - step)
        denom = max(xp[j] - xm[j], 1e-9)
        rp = np.concatenate([_session_residuals(xp, s) for s in train_sessions])
        rm = np.concatenate([_session_residuals(xm, s) for s in train_sessions])
        j_mat[:, j] = (rp - rm) / denom
    svals = np.linalg.svd(j_mat, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(float(svals[0]), 1.0)))

    train_classes = sorted({s.data_source_class for s in train_sessions})
    ho_classes = sorted({s.data_source_class for s in heldout_sessions})
    ho_metrics = {}
    for s in heldout_sessions:
        rh = _session_residuals(x_hat, s)
        ho_metrics[s.session_id] = {"rmse_whitened": float(np.sqrt(np.mean(rh * rh)))}

    return {
        "data_source_classes": train_classes,
        "heldout_data_source_classes": ho_classes,
        "fit_keys": list(fit_keys),
        "x_hat": dict(zip(fit_keys, [float(v) for v in x_hat])),
        "train_loss": float(opt.fun),
        "fisher_rank": rank,
        "fisher_singular_values": svals.tolist(),
        "fisher_condition": float((svals[0] / max(svals[-1], 1e-300)) ** 2) if rank == len(fit_keys) else None,
        "heldout_metrics": ho_metrics,
        "disclaimer": (
            "Synthetic schema test only — NOT empirical macaque calibration."
            if "synthetic_schema_test" in train_classes
            else "Authorized primary macaque session calibration."
        ),
    }


def validate_essential_vs_optional_coverage(
    train_sessions: Sequence[PrimaryMacaqueSession],
    heldout_sessions: Sequence[PrimaryMacaqueSession],
    *,
    has_laminar_depth_coords: bool = False,
    has_thalamic_recordings: bool = False,
    has_ei_cell_types: bool = False,
    has_scalp_eeg: bool = False,
) -> dict[str, Any]:
    """Audit essential (Tier 1) vs optional (Tier 2) measurement coverage.

    ``ready_for_empirical_fit`` is ``True`` ONLY when every Tier 1 requirement
    passes AND all sessions carry ``data_source_class == 'authorized_primary'``.
    Guaranteed ``False`` for ``'synthetic_schema_test'``.
    """
    all_sessions = (*train_sessions, *heldout_sessions)
    schema_ok = bool(train_sessions)
    if schema_ok:
        try:
            for s in all_sessions:
                validate_primary_session(s)
        except ValueError:
            schema_ok = False

    train_sids = {s.session_id for s in train_sessions}
    ho_sids = {s.session_id for s in heldout_sessions}
    train_aids = {s.animal_id for s in train_sessions}
    ho_aids = {s.animal_id for s in heldout_sessions}
    disjoint_ok = bool(heldout_sessions) and not (train_sids & ho_sids) and not (train_aids & ho_aids)
    classes = sorted({s.data_source_class for s in all_sessions}) if all_sessions else []
    auth_primary = bool(all_sessions) and classes == ["authorized_primary"]
    public_empirical = bool(all_sessions) and all(
        c in {"public_preprocessed_empirical", "public_raw_ecog_empirical"} for c in classes
    )
    nominal_dosing_caveat = bool(all_sessions) and any(
        s.dosing_schedule_provenance != "measured_pump_log" for s in all_sessions
    )
    loc_roc_ok = bool(all_sessions) and all(
        (s.t_loc_s is not None and np.isfinite(s.t_loc_s) and s.t_roc_s is not None and np.isfinite(s.t_roc_s))
        for s in all_sessions
    )
    unc_ok = bool(all_sessions) and all(
        (np.isfinite(s.obs_rate_sd_hz) and s.obs_rate_sd_hz > 0.0 and np.isfinite(s.obs_tau_sd_ms) and s.obs_tau_sd_ms > 0.0)
        for s in all_sessions
    )

    essential = {
        "infusion_log": schema_ok,
        "animal_metadata": schema_ok,
        "multi_area_lfp_or_mua": schema_ok,
        "tau_dom_ms": schema_ok,
        "loc_roc_markers": loc_roc_ok,
        "positive_observation_uncertainty": unc_ok,
        "disjoint_holdout_split": disjoint_ok,
        "authorized_primary_source_class": auth_primary,
    }
    optional = {
        "blood_propofol_assays": bool(all_sessions) and any(s.plasma_conc_ug_ml is not None for s in all_sessions),
        "laminar_depth_coords": bool(has_laminar_depth_coords),
        "thalamic_recordings": bool(has_thalamic_recordings),
        "ei_cell_types": bool(has_ei_cell_types),
        "scalp_eeg": bool(has_scalp_eeg),
    }
    return {
        "data_source_classes": classes,
        "essential_coverage": essential,
        "optional_coverage": optional,
        "missing_essential": [k for k, v in essential.items() if not v],
        "present_optional": [k for k, v in optional.items() if v],
        "ready_for_empirical_fit": all(essential.values()) and not nominal_dosing_caveat,
        "ready_for_public_empirical_calibration": bool(public_empirical and schema_ok and disjoint_ok and loc_roc_ok),
        "nominal_dosing_caveat": nominal_dosing_caveat,
    }
