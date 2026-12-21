"""Canonical multiscale propofol modeling primitives (SCI-PROPOFOL-MULTISCALE).

Reuses read-only ``jaxfne.multiscale`` PK/PD primitives (``CompartmentPKParams``,
``step_compartment_pk(..., integrator="exp")``, ``hill_occupancy``) and reconciles
two prototype bugs identified in ``jaxfne/artifacts/etudes/papers/propofol_macaque_multiscale/``:
  1. Missing volume-ratio factors (V_j / V_i) in the concentration-coordinate PK matrix.
  2. Spurious quadratic ``o1_h`` rate ``k3_p`` and +2 mV RE T-current shift vs ``soplata2017_api.py``.

Also provides both literal adiabatic 1st-order and non-adiabatic 2nd-order synaptic-PSP
Liang (2015) / Steyn-Ross cortical NMM SDEs for Stage 1 permutation-entropy dissection.
"""

from __future__ import annotations

import functools
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.multiscale.pkpd import CompartmentPKParams, hill_occupancy, step_compartment_pk

MACAQUE_REGIONS = ("PFC", "FEF", "PPC", "STG")

# Structural inter-areal connectivity (symmetric baseline)
W_CORT_BASE = np.array(
    [
        [0.00, 0.35, 0.25, 0.20],
        [0.35, 0.00, 0.30, 0.35],
        [0.25, 0.30, 0.00, 0.30],
        [0.20, 0.35, 0.30, 0.00],
    ],
    dtype=np.float64,
)

# Eisen et al. (2024) published macaque dosing protocols
EISEN_PROTOCOLS: dict[str, dict[str, Any]] = {
    "NHP1": {
        "sex": "F",
        "age_yr": 8,
        "weight_kg": 6.6,
        "n_sessions": 10,
        "load_mg_kg_min": 0.58,
        "maint_mg_kg_min": 0.32,
    },
    "NHP2": {
        "sex": "M",
        "age_yr": 14,
        "weight_kg": 13.0,
        "n_sessions": 11,
        "load_mg_kg_min": 0.285,
        "maint_mg_kg_min": 0.075,
    },
}

# Liang et al. (2015) Table 2-3 representative volunteer #1
LIANG_VOLUNTEER_1 = {
    "sex": "M",
    "age": 39,
    "weight": 98.0,
    "height": 191.0,
    "t_obj_s": 180.0,
    "t_loc_s": 283.0,
    "t_num_s": 435.0,
    "t_roc_s": 475.0,
}


def git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. Mass-conserving PK + Hill PD
# ---------------------------------------------------------------------------

def make_macaque_pk_params_exact(
    weight_kg: float = 6.6,
    *,
    k_e0_per_min: float = 0.456,
    allometric_exp: float = 0.25,
    redistribution_scale: float = 1.0,
    legacy_buggy_matrix: bool = False,
) -> CompartmentPKParams:
    """Build allometrically scaled 3-compartment Schnider propofol PK in concentration units.

    Exact matrix satisfies ``d/dt(sum_i V_i C_i) = u(t) - Cl_1 C_1(t)`` identically.
    Set ``legacy_buggy_matrix=True`` ONLY to quantify the historical prototype defect.
    """
    scale = float(weight_kg) / 70.0
    v1 = 4.27 * scale
    v2 = 18.9 * scale
    v3 = 238.0 * scale

    k10 = (0.443 / 60.0) * ((70.0 / float(weight_kg)) ** allometric_exp)
    k12 = (0.302 / 60.0) * redistribution_scale
    k13 = (0.196 / 60.0) * redistribution_scale
    k21 = ((1.29 / 18.9) / 60.0) * redistribution_scale
    k31 = (0.0035 / 60.0) * redistribution_scale

    if legacy_buggy_matrix:
        # Reproduces multiscale_propofol_api.py lines 104-109 (missing volume ratios)
        A = np.array(
            [
                [-(k10 + k12 + k13), k21, k31],
                [k12, -k21, 0.0],
                [k13, 0.0, -k31],
            ],
            dtype=np.float64,
        )
    else:
        # Exact mass-conserving concentration-coordinate matrix
        A = np.array(
            [
                [-(k10 + k12 + k13), k21 * (v2 / v1), k31 * (v3 / v1)],
                [k12 * (v1 / v2), -k21, 0.0],
                [k13 * (v1 / v3), 0.0, -k31],
            ],
            dtype=np.float64,
        )
    return CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray(A, dtype=jnp.float64),
        input_scale=1.0,
        k_e0_per_s=float(k_e0_per_min) / 60.0,
        volumes_L=jnp.asarray([v1, v2, v3], dtype=jnp.float64),
    )


def simulate_pk_trajectory(
    infusion_mg_s: np.ndarray,
    dt_s: float,
    params: CompartmentPKParams,
    *,
    integrator: str = "exp",
) -> dict[str, np.ndarray]:
    """Simulate 3-compartment + effect-site PK via ``jaxfne.multiscale.step_compartment_pk``."""
    u_j = jnp.asarray(infusion_mg_s, dtype=jnp.float64)

    @jax.jit
    def _scan(u_arr):
        def _step(st, u):
            nxt, ce = step_compartment_pk(st, u, dt_s, params, integrator=integrator)
            return nxt, (nxt, ce)

        _, (states, ces) = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), u_arr)
        return states, ces

    st_np, ce_np = _scan(u_j)
    return {
        "states": np.asarray(st_np, dtype=np.float64),
        "c_plasma": np.asarray(st_np[:, 0], dtype=np.float64),
        "c_eff": np.asarray(ce_np, dtype=np.float64),
    }


def make_eisen_infusion_mg_s(
    t_s: np.ndarray,
    *,
    weight_kg: float,
    load_mg_kg_min: float,
    maint_mg_kg_min: float,
    load_end_s: float = 1800.0,
    maint_end_s: float = 3600.0,
) -> np.ndarray:
    """Eisen et al. (2024) 0-30 min loading / 30-60 min maintenance / >60 min recovery."""
    rate_mg_kg_min = np.where(
        t_s < load_end_s,
        load_mg_kg_min,
        np.where(t_s < maint_end_s, maint_mg_kg_min, 0.0),
    )
    return (rate_mg_kg_min * float(weight_kg)) / 60.0


# ---------------------------------------------------------------------------
# 2. Reconciled Soplata (2017) TC-RE Network (hoisted JIT)
# ---------------------------------------------------------------------------

def _v_over_expm1(x: jax.Array) -> jax.Array:
    small = jnp.abs(x) < 1e-6
    safe_x = jnp.where(small, 1.0, x)
    taylor = 1.0 - 0.5 * x + (x * x) / 12.0 - (x ** 4) / 720.0
    return jnp.where(small, taylor, safe_x / jnp.expm1(safe_x))


def _na_rates(v_s: jax.Array):
    am = 1.28 * _v_over_expm1((13.0 - v_s) / 4.0)
    bm = 1.40 * _v_over_expm1((v_s - 40.0) / 5.0)
    ah = 0.128 * jnp.exp((17.0 - v_s) / 18.0)
    bh = 4.0 / (1.0 + jnp.exp((40.0 - v_s) / 5.0))
    return am, bm, ah, bh


def _k_rates(v_s: jax.Array):
    an = 0.16 * _v_over_expm1((15.0 - v_s) / 5.0)
    bn = 0.5 * jnp.exp((10.0 - v_s) / 40.0)
    return an, bn


def make_soplata_tc_runner(n_tc: int = 16, n_re: int = 16, dt_ms: float = 0.01, *, legacy_proto_bugs: bool = False):
    """Return a hoisted-JIT runner simulating the reconciled Soplata (2017) TC-RE network."""
    f_const = 96485.3
    re_mask = jnp.asarray((1.0 - np.eye(n_re)) / max(n_re - 1, 1), dtype=jnp.float64)

    def _step(st: dict[str, jax.Array], inp: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        spm, g_h, i_tc_app, i_re_app = inp
        v_tc = st["v_tc"]
        v_re = st["v_re"]

        am_tc, bm_tc, ah_tc, bh_tc = _na_rates(v_tc + 35.0)
        an_tc, bn_tc = _k_rates(v_tc + 25.0)
        i_na_tc = 90.0 * (st["m_na_tc"] ** 3) * st["h_na_tc"] * (v_tc - 50.0)
        i_k_tc = 10.0 * (st["n_k_tc"] ** 4) * (v_tc + 100.0)

        ca_safe = jnp.maximum(st["ca_tc"], 1e-12)
        e_t_tc = 1000.0 * (8.31441 * 309.15) / (2.0 * f_const) * jnp.log(2.0 / ca_safe)
        v_t_tc = v_tc + 2.0
        m_t_inf_tc = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
        h_t_inf_tc = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
        tau_h_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
        i_t_tc = 2.0 * (m_t_inf_tc ** 2) * st["h_t_tc"] * (v_tc - e_t_tc)

        tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
        h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
        alpha_h = h_inf_h / tau_s_h
        beta_h = (1.0 - h_inf_h) / tau_s_h
        i_h_tc = g_h * (st["o1_h"] + 2.0 * (1.0 - st["c1_h"] - st["o1_h"])) * (v_tc + 43.0)

        i_leak_tc = 0.01 * (v_tc + 70.0) + 0.0172 * (v_tc + 100.0)

        am_re, bm_re, ah_re, bh_re = _na_rates(v_re + 55.0)
        an_re, bn_re = _k_rates(v_re + 55.0)
        i_na_re = 200.0 * (st["m_na_re"] ** 3) * st["h_na_re"] * (v_re - 50.0)
        i_k_re = 20.0 * (st["n_k_re"] ** 4) * (v_re + 100.0)

        v_t_re = v_re + 4.0
        if legacy_proto_bugs:
            m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 52.0) / 7.4))
            tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 27.0) / 10.0) + jnp.exp(-(v_t_re + 102.0) / 15.0))) / 6.81
            h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 80.0) / 5.0))
            tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 48.0) / 4.0) + jnp.exp(-(v_t_re + 407.0) / 50.0))) / 3.73
        else:
            m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 50.0) / 7.4))
            tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 25.0) / 10.0) + jnp.exp(-(v_t_re + 100.0) / 15.0))) / 6.81
            h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 78.0) / 5.0))
            tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 46.0) / 4.0) + jnp.exp(-(v_t_re + 405.0) / 50.0))) / 3.73
        i_t_re = 3.0 * (st["m_t_re"] ** 2) * st["h_t_re"] * (v_re - 120.0)
        i_leak_re = 0.05 * (v_re + 90.0)

        s_gabaa_mean = jnp.mean(st["s_gabaa"])
        s_gabaa_re = st["s_gabaa"] @ re_mask
        s_ampa_mean = jnp.mean(st["s_ampa"])
        g4 = st["g_gabab"] ** 4
        gabab_mean = jnp.mean(g4 / (g4 + 100.0))

        i_gabaa_tc = 0.069 * spm * s_gabaa_mean * (v_tc + 80.0)
        i_gabab_tc = 0.001 * gabab_mean * (v_tc + 95.0)
        i_ampa_re = 0.08 * s_ampa_mean * (v_re - 0.0)
        i_gabaa_re = 0.069 * spm * s_gabaa_re * (v_re + 80.0)

        dv_tc = i_tc_app - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_gabaa_tc - i_gabab_tc
        dv_re = i_re_app - i_na_re - i_k_re - i_t_re - i_leak_re - i_ampa_re - i_gabaa_re

        dca_tc = jnp.maximum(-10.0 * i_t_tc / (2.0 * f_const), 0.0) + (0.00024 - st["ca_tc"]) / 5.0
        dc1 = beta_h * st["o1_h"] - alpha_h * st["c1_h"]
        dp0 = 0.0004 * (1.0 - st["p0_h"]) - 0.0004 * ((st["ca_tc"] / 0.002) ** 4) * st["p0_h"]
        if legacy_proto_bugs:
            k3_p = 0.001 * (st["o1_h"] / 0.001)
            do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - k3_p * st["o1_h"]
        else:
            p_term = 1.0 - st["p0_h"]
            do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - 0.001 * (p_term / 0.01) * st["o1_h"]

        trans_tc = 1.0 + jnp.tanh(v_tc / 4.0)
        trans_re = 1.0 + jnp.tanh(v_re / 4.0)
        ds_ampa = 5.0 * trans_tc * (1.0 - st["s_ampa"]) - st["s_ampa"] / 2.0
        ds_gabaa = 2.0 * trans_re * (1.0 - st["s_gabaa"]) - st["s_gabaa"] / (5.0 * spm)
        dr_gabab = 0.5 * (2.0 / (1.0 + jnp.exp(-v_re / 2.0))) * (1.0 - st["r_gabab"]) - 0.0012 * st["r_gabab"]
        dg_gabab = 0.18 * st["r_gabab"] - 0.034 * st["g_gabab"]

        v_tc_n = jnp.clip(v_tc + dt_ms * dv_tc, -120.0, 80.0)
        v_re_n = jnp.clip(v_re + dt_ms * dv_re, -120.0, 80.0)
        spk_tc = jnp.mean((v_tc_n >= 0.0) & (v_tc < 0.0))

        nxt = {
            "v_tc": v_tc_n,
            "m_na_tc": jnp.clip(st["m_na_tc"] + dt_ms * (am_tc * (1.0 - st["m_na_tc"]) - bm_tc * st["m_na_tc"]), 0.0, 1.0),
            "h_na_tc": jnp.clip(st["h_na_tc"] + dt_ms * (ah_tc * (1.0 - st["h_na_tc"]) - bh_tc * st["h_na_tc"]), 0.0, 1.0),
            "n_k_tc": jnp.clip(st["n_k_tc"] + dt_ms * (an_tc * (1.0 - st["n_k_tc"]) - bn_tc * st["n_k_tc"]), 0.0, 1.0),
            "h_t_tc": jnp.clip(st["h_t_tc"] + dt_ms * (h_t_inf_tc - st["h_t_tc"]) / tau_h_tc, 0.0, 1.0),
            "ca_tc": jnp.maximum(1e-7, st["ca_tc"] + dt_ms * dca_tc),
            "c1_h": jnp.clip(st["c1_h"] + dt_ms * dc1, 0.0, 1.0),
            "p0_h": jnp.clip(st["p0_h"] + dt_ms * dp0, 0.0, 1.0),
            "o1_h": jnp.clip(st["o1_h"] + dt_ms * do1, 0.0, 1.0),
            "v_re": v_re_n,
            "m_na_re": jnp.clip(st["m_na_re"] + dt_ms * (am_re * (1.0 - st["m_na_re"]) - bm_re * st["m_na_re"]), 0.0, 1.0),
            "h_na_re": jnp.clip(st["h_na_re"] + dt_ms * (ah_re * (1.0 - st["h_na_re"]) - bh_re * st["h_na_re"]), 0.0, 1.0),
            "n_k_re": jnp.clip(st["n_k_re"] + dt_ms * (an_re * (1.0 - st["n_k_re"]) - bn_re * st["n_k_re"]), 0.0, 1.0),
            "m_t_re": jnp.clip(st["m_t_re"] + dt_ms * (m_t_inf_re - st["m_t_re"]) / tau_m_re, 0.0, 1.0),
            "h_t_re": jnp.clip(st["h_t_re"] + dt_ms * (h_t_inf_re - st["h_t_re"]) / tau_h_re, 0.0, 1.0),
            "s_ampa": jnp.clip(st["s_ampa"] + dt_ms * ds_ampa, 0.0, 1.0),
            "s_gabaa": jnp.clip(st["s_gabaa"] + dt_ms * ds_gabaa, 0.0, 1.0),
            "r_gabab": jnp.clip(st["r_gabab"] + dt_ms * dr_gabab, 0.0, 1.0),
            "g_gabab": jnp.maximum(0.0, st["g_gabab"] + dt_ms * dg_gabab),
        }
        return nxt, (jnp.mean(v_tc_n), spk_tc * (1000.0 / dt_ms), jnp.mean(nxt["s_ampa"]))

    @jax.jit
    def _run_ms(init_st, spm_ms, gh_ms, itc_ms, ire_ms):
        inner = max(1, int(round(1.0 / dt_ms)))

        def _outer(st, inp):
            st2, (vm, sr, sa) = jax.lax.scan(_step, st, (jnp.full((inner,), inp[0]), jnp.full((inner,), inp[1]), jnp.full((inner,), inp[2]), jnp.full((inner,), inp[3])))
            return st2, (jnp.mean(vm), jnp.mean(sr), jnp.mean(sa))

        _, (vm_tr, sr_tr, sa_tr) = jax.lax.scan(_outer, init_st, (spm_ms, gh_ms, itc_ms, ire_ms))
        return vm_tr, sr_tr, sa_tr

    return _run_ms


def init_soplata_state(n_tc: int = 16, n_re: int = 16, seed: int = 42) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "v_tc": jnp.full((n_tc,), -65.0, dtype=jnp.float64),
        "m_na_tc": jnp.asarray(0.05 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "h_na_tc": jnp.asarray(0.54 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "n_k_tc": jnp.asarray(0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_t_tc": jnp.asarray(0.34 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "ca_tc": jnp.asarray(2.4e-4 + 1e-5 * rng.random(n_tc), dtype=jnp.float64),
        "c1_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "p0_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "o1_h": jnp.zeros((n_tc,), dtype=jnp.float64),
        "v_re": jnp.full((n_re,), -65.0, dtype=jnp.float64),
        "m_na_re": jnp.asarray(0.05 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "h_na_re": jnp.asarray(0.54 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "n_k_re": jnp.asarray(0.34 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "m_t_re": jnp.asarray(0.04 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "h_t_re": jnp.asarray(0.34 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "s_ampa": jnp.full((n_tc,), 0.05, dtype=jnp.float64),
        "s_gabaa": jnp.asarray(0.05 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "r_gabab": jnp.full((n_re,), 0.05, dtype=jnp.float64),
        "g_gabab": jnp.full((n_re,), 0.05, dtype=jnp.float64),
    }


# ---------------------------------------------------------------------------
# 3. Liang (2015) Adiabatic vs Non-Adiabatic 2nd-Order Synaptic NMM
# ---------------------------------------------------------------------------

def _liang_drift(he: jax.Array, hi: jax.Array, lam: jax.Array, s_max: float = 1.1):
    e_const = float(np.e)
    ge_fac = (0.18 * e_const) / 0.3
    gi_fac = (0.37 * e_const) / 0.065
    se = s_max / (1.0 + jnp.exp(-0.28 * (he + 60.0)))
    si = s_max / (1.0 + jnp.exp(-0.14 * (hi + 60.0)))
    psi_ee = (45.0 - he) / 115.0
    psi_ei = (45.0 - hi) / 115.0
    psi_ie = (-90.0 - he) / 20.0
    psi_ii = (-90.0 - hi) / 20.0
    f1 = (-70.0 - he + psi_ee * (7034.0 * se + 1.1) * ge_fac + lam * psi_ie * (536.0 * si + 1.6) * gi_fac) / 40.0
    f2 = (-70.0 - hi + psi_ei * (5034.0 * se + 1.6) * ge_fac + lam * psi_ii * (536.0 * si + 1.1) * gi_fac) / 40.0
    return f1, f2


def permutation_entropy(x: np.ndarray, m: int = 6, tau: int = 1) -> float:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr) - (m - 1) * tau
    if n <= 0:
        return 0.0
    idx = np.arange(n)[:, None] + np.arange(m)[None, :] * tau
    patterns = np.argsort(arr[idx], axis=1, kind="mergesort")
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    p = counts / float(np.sum(counts))
    hp = -float(np.sum(p * np.log(p)))
    return hp / float(np.sum(np.log(np.arange(1, m + 1))))


def bispectral_sfs(x: np.ndarray, fs: float = 100.0, *, literal_eq9: bool = False) -> float:
    arr = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(arr)
    spec = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    idx_pos = np.where((freqs > 0.5) & (freqs <= 47.0))[0]
    if len(idx_pos) < 3:
        return 0.0
    f_max_idx = int(np.searchsorted(freqs, 47.0, side="right")) - 1
    f_40_idx = int(np.searchsorted(freqs, 40.0, side="left"))
    i1_grid, i2_grid = np.meshgrid(idx_pos, idx_pos, indexing="ij")
    i3_grid = i1_grid + i2_grid
    valid = (i2_grid > i1_grid) & (i3_grid <= f_max_idx)
    i1, i2, i3 = i1_grid[valid], i2_grid[valid], i3_grid[valid]
    b_vals = np.abs(spec[i1] * spec[i2] * np.conj(spec[i3]))
    sum_all = float(np.sum(b_vals))
    sum_fast = float(np.sum(b_vals[i3 >= f_40_idx]))
    if literal_eq9:
        return float(np.log10(max(1e-30, sum_all) / max(1e-30, sum_fast)))
    return float(np.log10(max(1e-30, sum_fast) / max(1e-30, sum_all)))


@functools.partial(jax.jit, static_argnums=(3, 4))
def simulate_liang_adiabatic_epoch(
    lam: jax.Array,
    alpha_noise: jax.Array,
    dt_ms: float,
    inner_steps: int,
    n_samples: int,
    key: jax.Array,
) -> jax.Array:
    """Simulate constant-lambda epoch of Liang (2015) literal 1st-order adiabatic SDE."""
    s_max = 1.1
    e_const = float(np.e)
    ge_fac = (0.18 * e_const) / 0.3
    gi_fac = (0.37 * e_const) / 0.065
    inv_sqrt_dt = 1.0 / jnp.sqrt(dt_ms)
    sq_pee, sq_pie = float(np.sqrt(1.1)), float(np.sqrt(1.6))
    sq_pei, sq_pii = float(np.sqrt(1.6)), float(np.sqrt(1.1))

    # Burn-in to deterministic fixed point
    def _fp(_, st):
        he, hi = st
        f1, f2 = _liang_drift(he, hi, lam, s_max)
        return jnp.clip(he + 0.2 * f1, -89.9, 44.9), jnp.clip(hi + 0.2 * f2, -89.9, 44.9)

    he0, hi0 = jax.lax.fori_loop(0, 400, _fp, (jnp.array(-52.0, dtype=jnp.float64), jnp.array(-58.0, dtype=jnp.float64)))

    def _outer(carry, _):
        he, hi, k = carry

        def _inner(c, _):
            h_e, h_i, kk = c
            kk, subk = jax.random.split(kk)
            eta = jax.random.normal(subk, (4,), dtype=jnp.float64)
            f1, f2 = _liang_drift(h_e, h_i, lam, s_max)
            psi_ee = (45.0 - h_e) / 115.0
            psi_ei = (45.0 - h_i) / 115.0
            psi_ie = (-90.0 - h_e) / 20.0
            psi_ii = (-90.0 - h_i) / 20.0
            gam_e = (alpha_noise / 40.0) * inv_sqrt_dt * (
                eta[0] * sq_pee * ge_fac * psi_ee + eta[1] * sq_pie * gi_fac * psi_ie * lam
            )
            gam_i = (alpha_noise / 40.0) * inv_sqrt_dt * (
                eta[2] * sq_pei * ge_fac * psi_ei + eta[3] * sq_pii * gi_fac * psi_ii * lam
            )
            return (
                jnp.clip(h_e + (f1 + gam_e) * dt_ms, -89.9, 44.9),
                jnp.clip(h_i + (f2 + gam_i) * dt_ms, -89.9, 44.9),
                kk,
            ), None

        (he_e, hi_e, k_e), _ = jax.lax.scan(_inner, (he, hi, k), None, length=inner_steps)
        return (he_e, hi_e, k_e), he_e - he0

    _, seeg = jax.lax.scan(_outer, (he0, hi0, key), None, length=n_samples)
    return seeg


@functools.partial(jax.jit, static_argnums=(3, 4))
def simulate_liang_second_order_epoch(
    lam: jax.Array,
    alpha_noise: jax.Array,
    dt_ms: float,
    inner_steps: int,
    n_samples: int,
    key: jax.Array,
) -> jax.Array:
    """Non-adiabatic 2nd-order alpha-function synaptic PSP Steyn-Ross SDE (same Table A params).

    Restores the 2nd-order synaptic filters:
      (d/dt + gamma_e)^2 I_ee = gamma_e * G_e * e * (N_ee * S_e(h_e) + p_ee + noise)
      (d/dt + gamma_i / lam)^2 I_ie = (gamma_i / lam) * G_i * e * lam * (N_ie * S_i(h_i) + p_ie + noise)
    producing C^1-smooth EEG trajectories whose temporal smoothness scales with propofol lam.
    """
    s_max = 1.1
    e_const = float(np.e)
    ge = 0.18
    gi = 0.37
    gam_e0 = 0.3  # ms^-1
    gam_i0 = 0.065  # ms^-1
    gam_i = gam_i0 / jnp.maximum(lam, 0.5)
    inv_sqrt_dt = 1.0 / jnp.sqrt(dt_ms)
    sq_pee, sq_pie = float(np.sqrt(1.1)), float(np.sqrt(1.6))

    # Fixed point baseline
    def _fp(_, st):
        he, hi = st
        f1, f2 = _liang_drift(he, hi, lam, s_max)
        return jnp.clip(he + 0.2 * f1, -89.9, 44.9), jnp.clip(hi + 0.2 * f2, -89.9, 44.9)

    he0, hi0 = jax.lax.fori_loop(0, 400, _fp, (jnp.array(-52.0, dtype=jnp.float64), jnp.array(-58.0, dtype=jnp.float64)))
    se0 = s_max / (1.0 + jnp.exp(-0.28 * (he0 + 60.0)))
    si0 = s_max / (1.0 + jnp.exp(-0.14 * (hi0 + 60.0)))
    iee0 = (ge * e_const / gam_e0) * (7034.0 * se0 + 1.1)
    iie0 = (gi * e_const / gam_i0) * lam * (536.0 * si0 + 1.6)
    iei0 = (ge * e_const / gam_e0) * (5034.0 * se0 + 1.6)
    iii0 = (gi * e_const / gam_i0) * lam * (536.0 * si0 + 1.1)

    st0 = (he0, hi0, iee0, jnp.array(0.0, dtype=jnp.float64), iie0, jnp.array(0.0, dtype=jnp.float64),
           iei0, jnp.array(0.0, dtype=jnp.float64), iii0, jnp.array(0.0, dtype=jnp.float64), key)

    def _outer(carry, _):
        def _inner(c, _):
            he, hi, iee, diee, iie, diie, iei, diei, iii, diii, kk = c
            kk, subk = jax.random.split(kk)
            eta = jax.random.normal(subk, (4,), dtype=jnp.float64)
            se = s_max / (1.0 + jnp.exp(-0.28 * (he + 60.0)))
            si = s_max / (1.0 + jnp.exp(-0.14 * (hi + 60.0)))
            psi_ee = (45.0 - he) / 115.0
            psi_ei = (45.0 - hi) / 115.0
            psi_ie = (-90.0 - he) / 20.0
            psi_ii = (-90.0 - hi) / 20.0

            dhe = (-70.0 - he + psi_ee * iee + psi_ie * iie) / 40.0
            dhi = (-70.0 - hi + psi_ei * iei + psi_ii * iii) / 40.0

            # 2nd-order damped PSP oscillators (critically damped alpha-functions)
            ddiee = -2.0 * gam_e0 * diee - (gam_e0 ** 2) * iee + gam_e0 * ge * e_const * (7034.0 * se + 1.1 + alpha_noise * sq_pee * inv_sqrt_dt * eta[0])
            ddiie = -2.0 * gam_i * diie - (gam_i ** 2) * iie + gam_i0 * gi * e_const * (536.0 * si + 1.6 + alpha_noise * sq_pie * inv_sqrt_dt * eta[1])
            ddiei = -2.0 * gam_e0 * diei - (gam_e0 ** 2) * iei + gam_e0 * ge * e_const * (5034.0 * se + 1.6 + alpha_noise * sq_pie * inv_sqrt_dt * eta[2])
            ddiii = -2.0 * gam_i * diii - (gam_i ** 2) * iii + gam_i0 * gi * e_const * (536.0 * si + 1.1 + alpha_noise * sq_pee * inv_sqrt_dt * eta[3])

            diee_n = diee + dt_ms * ddiee
            diie_n = diie + dt_ms * ddiie
            diei_n = diei + dt_ms * ddiei
            diii_n = diii + dt_ms * ddiii
            iee_n = jnp.clip(iee + dt_ms * diee_n, -50.0, 200.0)
            iie_n = jnp.clip(iie + dt_ms * diie_n, -50.0, 200.0)
            iei_n = jnp.clip(iei + dt_ms * diei_n, -50.0, 200.0)
            iii_n = jnp.clip(iii + dt_ms * diii_n, -50.0, 200.0)
            he_n = jnp.clip(he + dt_ms * dhe, -89.9, 44.9)
            hi_n = jnp.clip(hi + dt_ms * dhi, -89.9, 44.9)
            return (he_n, hi_n, iee_n, diee_n, iie_n, diie_n, iei_n, diei_n, iii_n, diii_n, kk), None

        nxt, _ = jax.lax.scan(_inner, carry, None, length=inner_steps)
        return nxt, nxt[0] - he0

    _, seeg = jax.lax.scan(_outer, st0, None, length=n_samples)
    return seeg


# ---------------------------------------------------------------------------
# 4. Coupled 4-Region Macaque Cortical NMM + Reduced TC-Feedback Surrogate
# ---------------------------------------------------------------------------

def cortical_nmm_jacobian_and_tau(
    ce_ug_ml: float,
    params: dict[str, float],
    *,
    reg_hetero: float = 0.0,
) -> dict[str, Any]:
    """Exact linearized stability eigenvalues and dominant timescale tau = -1/max(Re(lambda))."""
    occ = float(
        hill_occupancy(
            jnp.asarray(ce_ug_ml, dtype=jnp.float64),
            jnp.asarray(params["ec50_ug_ml"], dtype=jnp.float64),
            jnp.asarray(params["hill_n"], dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
    )
    lam = 1.0 + params["nmm_lambda_max_add"] * occ
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    h_base = jnp.asarray([-48.0, -48.0, -48.0, -48.0], dtype=jnp.float64) + jnp.asarray(
        [1.0, 0.4, -0.4, -1.0], dtype=jnp.float64
    ) * reg_hetero

    def _rhs(state: jax.Array) -> jax.Array:
        he, hi = state[:4], state[4:]
        q_e = params["q_max_e"] / (1.0 + jnp.exp(-params["sig_slope_e"] * (he - params["v0_e"])))
        q_i = params["q_max_i"] / (1.0 + jnp.exp(-params["sig_slope_i"] * (hi - params["v0_i"])))
        cort_in = params["w_cort_gain"] * jnp.matmul(w_cort, q_e)
        tc_drive = params["tc_to_cort_gain"] * params.get("tc_mean_s", 0.15)
        drive_e = params["w_ee"] * q_e + cort_in + tc_drive + params["i_drive_cort"] - params["w_ei"] * lam * q_i
        drive_i = params["w_ie"] * q_e + 0.3 * cort_in - params["w_ii"] * lam * q_i
        tau_e = params["tau_e0_ms"] * (1.0 + params["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        tau_i = params["tau_i0_ms"] * (1.0 + params["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        dhe = ((h_base - he) + drive_e) / tau_e
        dhi = ((-50.0 - hi) + drive_i) / tau_i
        return jnp.concatenate([dhe, dhi])

    # Damped Newton to fixed point
    st = jnp.concatenate([h_base, jnp.full((4,), -50.0, dtype=jnp.float64)])
    for _ in range(50):
        f = _rhs(st)
        jac = jax.jacfwd(_rhs)(st)
        step = jnp.linalg.solve(jac - 1e-4 * jnp.eye(8), -f)
        st = jnp.clip(st + 0.5 * step, -80.0, 20.0)
    jac = np.asarray(jax.jacfwd(_rhs)(st), dtype=np.float64)
    eigs = np.linalg.eigvals(jac)
    max_re = float(np.max(np.real(eigs)))  # ms^-1
    tau_dom_ms = float(-1.0 / min(max_re, -1e-4))
    he_fp = np.asarray(st[:4], dtype=np.float64)
    q_e_fp = float(np.mean(params["q_max_e"] / (1.0 + np.exp(-params["sig_slope_e"] * (he_fp - params["v0_e"])))))
    return {
        "ce_ug_ml": float(ce_ug_ml),
        "occ": occ,
        "lambda": float(lam),
        "q_e_mean_hz": q_e_fp,
        "q_e_regions_hz": (params["q_max_e"] / (1.0 + np.exp(-params["sig_slope_e"] * (he_fp - params["v0_e"])))).tolist(),
        "max_re_eig_per_s": float(max_re * 1000.0),
        "tau_dom_ms": tau_dom_ms,
        "spectral_gap_per_s": float((np.max(np.real(eigs)) - np.min(np.real(eigs))) * 1000.0),
    }


def simulate_4region_nmm_with_tc(
    ce_trace: np.ndarray,
    params: dict[str, float],
    *,
    dt_ms: float = 0.5,
    noise_scale: float = 0.22,
    tc_mode: str = "dynamic_surrogate",  # "none" | "matched_dc" | "dynamic_surrogate"
    reg_hetero: float = 0.0,
    seed: int = 9101,
) -> dict[str, Any]:
    """Simulate 4-region macaque cortical NMM coupled to a fast TC-RE oscillator surrogate.

    Runs in milliseconds per second of neural time so multistart calibration, profile
    losses, 7-mechanism factorials, and uncertainty-propagated dosing predictions are exact
    and reproducible on CPU.
    """
    n_steps = int(ce_trace.size)
    ce_j = jnp.asarray(ce_trace, dtype=jnp.float64)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    h_base = jnp.asarray([-48.0, -48.0, -48.0, -48.0], dtype=jnp.float64) + jnp.asarray(
        [1.0, 0.4, -0.4, -1.0], dtype=jnp.float64
    ) * reg_hetero

    tc_gain = float(params["tc_to_cort_gain"])
    fb_gain = float(params["cort_to_tc_gain"])
    spm_add = float(params["spm_max_add"])
    g_h = float(params.get("g_h_tc", 0.0032))
    lam_add = float(params["nmm_lambda_max_add"])
    ec50 = float(params["ec50_ug_ml"])
    hill_n = float(params["hill_n"])
    q_max_e = float(params["q_max_e"])
    q_max_i = float(params["q_max_i"])
    sig_e = float(params["sig_slope_e"])
    sig_i = float(params["sig_slope_i"])
    v0_e = float(params["v0_e"])
    v0_i = float(params["v0_i"])
    w_ee = float(params["w_ee"])
    w_ei = float(params["w_ei"])
    w_ie = float(params["w_ie"])
    w_ii = float(params["w_ii"])
    w_cg = float(params["w_cort_gain"])
    i_dc = float(params["i_drive_cort"])
    tau_e0 = float(params["tau_e0_ms"])
    tau_i0 = float(params["tau_i0_ms"])
    tau_sg = float(params["tau_slow_gain"])
    dc_val = float(params.get("tc_mean_s", 0.15))

    tc_flag = 0 if tc_mode == "none" else (1 if tc_mode == "matched_dc" else 2)

    @jax.jit
    def _run(ce_arr: jax.Array, key0: jax.Array):
        def _step(carry, ce_t):
            he, hi, x_tc, y_tc, k = carry
            k, sk = jax.random.split(k)
            eps = jax.random.normal(sk, (4,), dtype=jnp.float64)
            occ = hill_occupancy(ce_t, ec50, hill_n, 1.0)
            lam = 1.0 + lam_add * occ
            spm = 1.0 + spm_add * occ

            q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (he - v0_e)))
            q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (hi - v0_i)))
            cort_in = w_cg * jnp.matmul(w_cort, q_e)

            # TC oscillator surrogate (frequency slows with spm; amplitude boosted by I_H * occ)
            omega_tc = 2.0 * jnp.pi * (0.0115 / (1.0 + 0.12 * (spm - 1.0)))  # ~11.5 -> ~8.5 Hz
            amp_drive = (0.04 + 20.0 * g_h) * (0.2 + 1.8 * occ)
            fb = fb_gain * (jnp.mean(q_e) - 4.0) / 8.0
            dx_tc = omega_tc * y_tc - 0.015 * x_tc + 0.01 * fb
            dy_tc = -omega_tc * x_tc - 0.015 * y_tc + 0.01 * amp_drive
            x_tc_n = jnp.clip(x_tc + dt_ms * dx_tc, -2.0, 2.0)
            y_tc_n = jnp.clip(y_tc + dt_ms * dy_tc, -2.0, 2.0)

            tc_sig = jax.lax.switch(
                tc_flag,
                [
                    lambda: jnp.array(0.0, dtype=jnp.float64),
                    lambda: jnp.array(dc_val, dtype=jnp.float64),
                    lambda: jnp.clip(dc_val + 0.55 * x_tc_n, 0.0, 1.5),
                ],
            )
            tc_in = tc_gain * tc_sig

            drive_e = w_ee * q_e + cort_in + tc_in + i_dc - w_ei * lam * q_i
            drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
            tau_e = tau_e0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            tau_i = tau_i0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
            he_n = jnp.clip(he + dt_ms * ((h_base - he) + drive_e) / tau_e + noise_scale * jnp.sqrt(dt_ms) * eps, -85.0, 10.0)
            hi_n = jnp.clip(hi + dt_ms * ((-50.0 - hi) + drive_i) / tau_i, -85.0, 10.0)
            return (he_n, hi_n, x_tc_n, y_tc_n, k), (he_n, q_e, x_tc_n)

        st0 = (h_base, jnp.full((4,), -50.0, dtype=jnp.float64), jnp.array(0.1, dtype=jnp.float64), jnp.array(0.0, dtype=jnp.float64), key0)
        _, (he_tr, qe_tr, xtc_tr) = jax.lax.scan(_step, st0, ce_arr)
        return he_tr, qe_tr, xtc_tr

    he_tr, qe_tr, xtc_tr = _run(ce_j, jax.random.PRNGKey(seed))
    he_np = np.asarray(he_tr, dtype=np.float64)
    qe_np = np.asarray(qe_tr, dtype=np.float64)
    xtc_np = np.asarray(xtc_tr, dtype=np.float64)
    return {"he": he_np, "q_e": qe_np, "x_tc": xtc_np}


def compute_var1_tau_and_bands(he_tr: np.ndarray, dt_ms: float = 0.5, burn_ms: float = 500.0) -> dict[str, float]:
    """Estimate VAR(1) dominant decay timescale (ms) and spectral bandpowers from cortical LFP."""
    n_burn = int(round(burn_ms / dt_ms))
    x = np.asarray(he_tr[n_burn:], dtype=np.float64)
    x = x - np.mean(x, axis=0, keepdims=True)
    # Downsample to 2 ms for VAR(1) stability (matches Eisen DeLASE proxy)
    step = max(1, int(round(2.0 / dt_ms)))
    xd = x[::step]
    dt_s = (step * dt_ms) * 1e-3
    x0, x1 = xd[:-1], xd[1:]
    reg = 1e-6 * np.eye(x0.shape[1])
    A = np.linalg.solve(x0.T @ x0 + reg, x0.T @ x1).T
    eigs = np.linalg.eigvals(A)
    mags = np.clip(np.abs(eigs), 1e-6, 1.0 - 1e-5)
    taus_ms = (-dt_s / np.log(mags)) * 1000.0
    tau_dom_ms = float(np.max(taus_ms))

    # One-sided Welch-like FFT power on area-mean signal
    sig = np.mean(xd, axis=1)
    spec = np.fft.rfft(sig * np.hanning(sig.size))
    freqs = np.fft.rfftfreq(sig.size, d=dt_s)
    psd = (np.abs(spec) ** 2) / max(sig.size, 1)

    def _band(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.mean(psd[m])) if np.any(m) else 0.0

    p_sw = _band(0.5, 4.0)
    p_alpha = _band(8.0, 14.0)
    p_beta = _band(14.0, 30.0)
    p_gamma = _band(40.0, 100.0)
    return {
        "var1_tau_dom_ms": tau_dom_ms,
        "p_slow_wave": p_sw,
        "p_alpha": p_alpha,
        "p_beta": p_beta,
        "p_gamma": p_gamma,
    }


def default_macaque_params() -> dict[str, float]:
    """Baseline uncalibrated nominal parameters for the 4-region macaque model."""
    return {
        "ec50_ug_ml": 2.2,
        "hill_n": 2.2,
        "spm_max_add": 2.8,
        "g_h_tc": 0.0032,
        "nmm_lambda_max_add": 0.58,
        "tc_to_cort_gain": 1.6,
        "cort_to_tc_gain": 0.35,
        "tc_mean_s": 0.15,
        "q_max_e": 14.0,
        "q_max_i": 26.0,
        "sig_slope_e": 0.42,
        "sig_slope_i": 0.35,
        "v0_e": -49.5,
        "v0_i": -52.5,
        "w_ee": 0.48,
        "w_ei": 0.55,
        "w_ie": 0.65,
        "w_ii": 0.35,
        "w_cort_gain": 0.12,
        "i_drive_cort": 0.4,
        "tau_e0_ms": 18.0,
        "tau_i0_ms": 32.0,
        "tau_slow_gain": 1.15,
    }


# ---------------------------------------------------------------------------
# 5. True Closed-Loop Biophysical TC-RE <-> 4-Region NMM & Surrogates
# ---------------------------------------------------------------------------

def phase_shuffle_surrogate(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Exact FFT phase-randomized surrogate preserving mean, variance, and amplitude spectrum.

    Keeps DC (k=0) and even-N Nyquist strictly real and assigns uniform random phases
    on [0, 2*pi) to all interior frequencies with Hermitian symmetry.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < 3:
        return arr.copy()
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(arr)
    amps = np.abs(spec)
    phases = np.angle(spec).copy()
    n_interior = amps.size - 2 if (n % 2 == 0) else amps.size - 1
    if n_interior > 0:
        phases[1 : 1 + n_interior] = rng.uniform(0.0, 2.0 * np.pi, size=n_interior)
    spec_shuf = amps * np.exp(1j * phases)
    spec_shuf[0] = spec[0]
    if n % 2 == 0:
        spec_shuf[-1] = spec[-1]
    return np.asarray(np.fft.irfft(spec_shuf, n=n), dtype=np.float64)


def iaaft_spectrum_matched_surrogate(
    x: np.ndarray,
    seed: int = 0,
    *,
    n_iter: int = 25,
) -> np.ndarray:
    """Iterative Amplitude Adjusted Fourier Transform (IAAFT) surrogate.

    Simultaneously matches the exact empirical marginal distribution (including
    non-negativity) and closely matches the power spectral density of ``x``.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < 3:
        return arr.copy()
    rng = np.random.default_rng(seed)
    sorted_vals = np.sort(arr)
    target_amps = np.abs(np.fft.rfft(arr))
    y = rng.permutation(arr)
    for _ in range(max(1, int(n_iter))):
        spec = np.fft.rfft(y)
        phases = np.angle(spec)
        spec_adj = target_amps * np.exp(1j * phases)
        spec_adj[0] = target_amps[0] if np.mean(arr) >= 0.0 else -target_amps[0]
        if n % 2 == 0:
            spec_adj[-1] = np.real(spec[-1])
            if np.abs(spec_adj[-1]) > 0.0:
                spec_adj[-1] = np.sign(spec_adj[-1]) * target_amps[-1]
        y_spec = np.fft.irfft(spec_adj, n=n)
        order = np.argsort(y_spec, kind="mergesort")
        y = np.empty_like(arr)
        y[order] = sorted_vals
    return np.asarray(y, dtype=np.float64)


def make_open_loop_nmm_runner(
    cal_p: dict[str, float],
    *,
    dt_nmm_ms: float = 0.5,
    delay_ms: int = 8,
):
    """Return a hoisted-JIT 4-region macaque cortical NMM runner with explicit CRN noise.

    Matches the exact delay buffer (8 ms initialized to 0.05) and substep integration
    used by ``make_closed_loop_tc_nmm_runner`` so replaying ``M5``'s recorded ``s_ampa``
    trace reproduces ``he_ms`` to machine precision.
    """
    inner_nmm = max(1, int(round(1.0 / dt_nmm_ms)))
    delay_steps = max(1, int(delay_ms))
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    h_base = jnp.asarray([-47.0, -47.6, -48.4, -49.0], dtype=jnp.float64)
    w_tc_reg = jnp.asarray([1.3, 1.1, 0.85, 0.70], dtype=jnp.float64)

    q_max_e = float(cal_p["q_max_e"])
    q_max_i = float(cal_p["q_max_i"])
    sig_e = float(cal_p["sig_slope_e"])
    sig_i = float(cal_p["sig_slope_i"])
    v0_e = float(cal_p["v0_e"])
    v0_i = float(cal_p["v0_i"])
    w_ee = float(cal_p["w_ee"])
    w_ei = float(cal_p["w_ei"])
    w_ie = float(cal_p["w_ie"])
    w_ii = float(cal_p["w_ii"])
    w_cg = float(cal_p["w_cort_gain"])
    tc_gain = float(cal_p["tc_to_cort_gain"])
    i_dc = float(cal_p["i_drive_cort"])
    tau_e0 = float(cal_p["tau_e0_ms"])
    tau_i0 = float(cal_p["tau_i0_ms"])
    tau_sg = float(cal_p["tau_slow_gain"])

    @jax.jit
    def _run(tc_s_ampa_ms: jax.Array, lam_val: float, nmm_eps: jax.Array):
        lam = jnp.asarray(lam_val, dtype=jnp.float64)
        tau_e = tau_e0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
        tau_i = tau_i0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))

        def _outer(carry, inp):
            he, hi, sa_buf = carry
            sa_cur, eps_ms = inp
            sa_del = sa_buf[0]

            def _sub_local(c, eps):
                h_e, h_i = c
                q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (h_e - v0_e)))
                q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (h_i - v0_i)))
                cort_in = w_cg * jnp.matmul(w_cort, q_e)
                drive_e = w_ee * q_e + cort_in + tc_gain * w_tc_reg * sa_del + i_dc - w_ei * lam * q_i
                drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
                he_n = jnp.clip(h_e + dt_nmm_ms * ((h_base - h_e) + drive_e) / tau_e + 0.22 * jnp.sqrt(dt_nmm_ms) * eps, -85.0, 10.0)
                hi_n = jnp.clip(h_i + dt_nmm_ms * ((-50.0 - h_i) + drive_i) / tau_i, -85.0, 10.0)
                return (he_n, hi_n), (he_n, q_e)

            (he_n, hi_n), (he_sub, qe_sub) = jax.lax.scan(_sub_local, (he, hi), eps_ms)
            sa_buf_n = jnp.concatenate([sa_buf[1:], jnp.atleast_1d(sa_cur)])
            return (he_n, hi_n, sa_buf_n), (he_sub[0], qe_sub[0])

        init_carry = (
            h_base,
            jnp.full((4,), -50.0, dtype=jnp.float64),
            jnp.full((delay_steps,), 0.05, dtype=jnp.float64),
        )
        _, (he_tr, qe_tr) = jax.lax.scan(_outer, init_carry, (tc_s_ampa_ms, nmm_eps))
        return he_tr, qe_tr

    return _run


def make_closed_loop_tc_nmm_runner(
    cal_p: dict[str, float],
    *,
    n_tc: int = 10,
    n_re: int = 10,
    dt_tc_ms: float = 0.01,
    dt_nmm_ms: float = 0.5,
    delay_ms: int = 8,
    cort_to_tc_gain: float = 0.06,
    q_e_ref: float = 1.0,
):
    """Return a hoisted-JIT runner for genuine closed-loop Soplata TC-RE <-> 4-region NMM.

    Advances 1.0 ms macro steps with ring-buffer delays of ``delay_ms`` in both directions:
      - ``cort -> TC``: ``i_cort_fb = clip(cort_to_tc_gain * (qe_del - q_e_ref), -0.2, 0.4)``
      - ``TC -> cort``: ``sa_del`` (macro-averaged ``s_ampa`` from ``delay_ms`` earlier).
    """
    f_const = 96485.3
    re_mask = jnp.asarray((1.0 - np.eye(n_re)) / max(n_re - 1, 1), dtype=jnp.float64)
    inner_tc = max(1, int(round(1.0 / dt_tc_ms)))
    delay_steps = max(1, int(delay_ms))

    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    h_base = jnp.asarray([-47.0, -47.6, -48.4, -49.0], dtype=jnp.float64)
    w_tc_reg = jnp.asarray([1.3, 1.1, 0.85, 0.70], dtype=jnp.float64)

    q_max_e = float(cal_p["q_max_e"])
    q_max_i = float(cal_p["q_max_i"])
    sig_e = float(cal_p["sig_slope_e"])
    sig_i = float(cal_p["sig_slope_i"])
    v0_e = float(cal_p["v0_e"])
    v0_i = float(cal_p["v0_i"])
    w_ee = float(cal_p["w_ee"])
    w_ei = float(cal_p["w_ei"])
    w_ie = float(cal_p["w_ie"])
    w_ii = float(cal_p["w_ii"])
    w_cg = float(cal_p["w_cort_gain"])
    tc_gain = float(cal_p["tc_to_cort_gain"])
    i_dc = float(cal_p["i_drive_cort"])
    tau_e0 = float(cal_p["tau_e0_ms"])
    tau_i0 = float(cal_p["tau_i0_ms"])
    tau_sg = float(cal_p["tau_slow_gain"])

    def _tc_substep(st: dict[str, jax.Array], inp: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        spm, g_h, i_tc_app, i_re_app = inp
        v_tc = st["v_tc"]
        v_re = st["v_re"]

        am_tc, bm_tc, ah_tc, bh_tc = _na_rates(v_tc + 35.0)
        an_tc, bn_tc = _k_rates(v_tc + 25.0)
        i_na_tc = 90.0 * (st["m_na_tc"] ** 3) * st["h_na_tc"] * (v_tc - 50.0)
        i_k_tc = 10.0 * (st["n_k_tc"] ** 4) * (v_tc + 100.0)

        ca_safe = jnp.maximum(st["ca_tc"], 1e-12)
        e_t_tc = 1000.0 * (8.31441 * 309.15) / (2.0 * f_const) * jnp.log(2.0 / ca_safe)
        v_t_tc = v_tc + 2.0
        m_t_inf_tc = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
        h_t_inf_tc = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
        tau_h_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
        i_t_tc = 2.0 * (m_t_inf_tc ** 2) * st["h_t_tc"] * (v_tc - e_t_tc)

        tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
        h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
        alpha_h = h_inf_h / tau_s_h
        beta_h = (1.0 - h_inf_h) / tau_s_h
        i_h_tc = g_h * (st["o1_h"] + 2.0 * (1.0 - st["c1_h"] - st["o1_h"])) * (v_tc + 43.0)

        i_leak_tc = 0.01 * (v_tc + 70.0) + 0.0172 * (v_tc + 100.0)

        am_re, bm_re, ah_re, bh_re = _na_rates(v_re + 55.0)
        an_re, bn_re = _k_rates(v_re + 55.0)
        i_na_re = 200.0 * (st["m_na_re"] ** 3) * st["h_na_re"] * (v_re - 50.0)
        i_k_re = 20.0 * (st["n_k_re"] ** 4) * (v_re + 100.0)

        v_t_re = v_re + 4.0
        m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 50.0) / 7.4))
        tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 25.0) / 10.0) + jnp.exp(-(v_t_re + 100.0) / 15.0))) / 6.81
        h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 78.0) / 5.0))
        tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 46.0) / 4.0) + jnp.exp(-(v_t_re + 405.0) / 50.0))) / 3.73
        i_t_re = 3.0 * (st["m_t_re"] ** 2) * st["h_t_re"] * (v_re - 120.0)
        i_leak_re = 0.05 * (v_re + 90.0)

        s_gabaa_mean = jnp.mean(st["s_gabaa"])
        s_gabaa_re = st["s_gabaa"] @ re_mask
        s_ampa_mean = jnp.mean(st["s_ampa"])
        g4 = st["g_gabab"] ** 4
        gabab_mean = jnp.mean(g4 / (g4 + 100.0))

        i_gabaa_tc = 0.069 * spm * s_gabaa_mean * (v_tc + 80.0)
        i_gabab_tc = 0.001 * gabab_mean * (v_tc + 95.0)
        i_ampa_re = 0.08 * s_ampa_mean * (v_re - 0.0)
        i_gabaa_re = 0.069 * spm * s_gabaa_re * (v_re + 80.0)

        dv_tc = i_tc_app - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_gabaa_tc - i_gabab_tc
        dv_re = i_re_app - i_na_re - i_k_re - i_t_re - i_leak_re - i_ampa_re - i_gabaa_re

        dca_tc = jnp.maximum(-10.0 * i_t_tc / (2.0 * f_const), 0.0) + (0.00024 - st["ca_tc"]) / 5.0
        dc1 = beta_h * st["o1_h"] - alpha_h * st["c1_h"]
        dp0 = 0.0004 * (1.0 - st["p0_h"]) - 0.0004 * ((st["ca_tc"] / 0.002) ** 4) * st["p0_h"]
        p_term = 1.0 - st["p0_h"]
        do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - 0.001 * (p_term / 0.01) * st["o1_h"]

        trans_tc = 1.0 + jnp.tanh(v_tc / 4.0)
        trans_re = 1.0 + jnp.tanh(v_re / 4.0)
        ds_ampa = 5.0 * trans_tc * (1.0 - st["s_ampa"]) - st["s_ampa"] / 2.0
        ds_gabaa = 2.0 * trans_re * (1.0 - st["s_gabaa"]) - st["s_gabaa"] / (5.0 * spm)
        dr_gabab = 0.5 * (2.0 / (1.0 + jnp.exp(-v_re / 2.0))) * (1.0 - st["r_gabab"]) - 0.0012 * st["r_gabab"]
        dg_gabab = 0.18 * st["r_gabab"] - 0.034 * st["g_gabab"]

        v_tc_n = jnp.clip(v_tc + dt_tc_ms * dv_tc, -120.0, 80.0)
        v_re_n = jnp.clip(v_re + dt_tc_ms * dv_re, -120.0, 80.0)
        spk_tc = jnp.mean((v_tc_n >= 0.0) & (v_tc < 0.0))

        nxt = {
            "v_tc": v_tc_n,
            "m_na_tc": jnp.clip(st["m_na_tc"] + dt_tc_ms * (am_tc * (1.0 - st["m_na_tc"]) - bm_tc * st["m_na_tc"]), 0.0, 1.0),
            "h_na_tc": jnp.clip(st["h_na_tc"] + dt_tc_ms * (ah_tc * (1.0 - st["h_na_tc"]) - bh_tc * st["h_na_tc"]), 0.0, 1.0),
            "n_k_tc": jnp.clip(st["n_k_tc"] + dt_tc_ms * (an_tc * (1.0 - st["n_k_tc"]) - bn_tc * st["n_k_tc"]), 0.0, 1.0),
            "h_t_tc": jnp.clip(st["h_t_tc"] + dt_tc_ms * (h_t_inf_tc - st["h_t_tc"]) / tau_h_tc, 0.0, 1.0),
            "ca_tc": jnp.maximum(1e-7, st["ca_tc"] + dt_tc_ms * dca_tc),
            "c1_h": jnp.clip(st["c1_h"] + dt_tc_ms * dc1, 0.0, 1.0),
            "p0_h": jnp.clip(st["p0_h"] + dt_tc_ms * dp0, 0.0, 1.0),
            "o1_h": jnp.clip(st["o1_h"] + dt_tc_ms * do1, 0.0, 1.0),
            "v_re": v_re_n,
            "m_na_re": jnp.clip(st["m_na_re"] + dt_tc_ms * (am_re * (1.0 - st["m_na_re"]) - bm_re * st["m_na_re"]), 0.0, 1.0),
            "h_na_re": jnp.clip(st["h_na_re"] + dt_tc_ms * (ah_re * (1.0 - st["h_na_re"]) - bh_re * st["h_na_re"]), 0.0, 1.0),
            "n_k_re": jnp.clip(st["n_k_re"] + dt_tc_ms * (an_re * (1.0 - st["n_k_re"]) - bn_re * st["n_k_re"]), 0.0, 1.0),
            "m_t_re": jnp.clip(st["m_t_re"] + dt_tc_ms * (m_t_inf_re - st["m_t_re"]) / tau_m_re, 0.0, 1.0),
            "h_t_re": jnp.clip(st["h_t_re"] + dt_tc_ms * (h_t_inf_re - st["h_t_re"]) / tau_h_re, 0.0, 1.0),
            "s_ampa": jnp.clip(st["s_ampa"] + dt_tc_ms * ds_ampa, 0.0, 1.0),
            "s_gabaa": jnp.clip(st["s_gabaa"] + dt_tc_ms * ds_gabaa, 0.0, 1.0),
            "r_gabab": jnp.clip(st["r_gabab"] + dt_tc_ms * dr_gabab, 0.0, 1.0),
            "g_gabab": jnp.maximum(0.0, st["g_gabab"] + dt_tc_ms * dg_gabab),
        }
        return nxt, (jnp.mean(v_tc_n), spk_tc * (1000.0 / dt_tc_ms), jnp.mean(nxt["s_ampa"]))

    @jax.jit
    def _run(init_tc_st, spm_val: float, gh_val: float, lam_val: float, nmm_eps: jax.Array):
        spm = jnp.asarray(spm_val, dtype=jnp.float64)
        g_h = jnp.asarray(gh_val, dtype=jnp.float64)
        lam = jnp.asarray(lam_val, dtype=jnp.float64)
        tau_e = tau_e0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
        tau_i = tau_i0 * (1.0 + tau_sg * jnp.maximum(0.0, lam - 1.0))
        i_re_app = jnp.asarray(0.25, dtype=jnp.float64)

        def _outer(carry, eps_ms):
            tc_st, he, hi, qe_buf, sa_buf = carry
            qe_del = qe_buf[0]
            sa_del = sa_buf[0]
            i_cort_fb = jnp.clip(cort_to_tc_gain * (qe_del - q_e_ref), -0.2, 0.4)
            i_tc_app = jnp.asarray(0.30, dtype=jnp.float64) + i_cort_fb

            tc_st_n, (vm, sr, sa) = jax.lax.scan(
                _tc_substep,
                tc_st,
                (
                    jnp.full((inner_tc,), spm),
                    jnp.full((inner_tc,), g_h),
                    jnp.full((inner_tc,), i_tc_app),
                    jnp.full((inner_tc,), i_re_app),
                ),
            )
            vm_m = jnp.mean(vm)
            sr_m = jnp.mean(sr)
            sa_m = jnp.mean(sa)

            def _nmm_sub(c, eps):
                h_e, h_i = c
                q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (h_e - v0_e)))
                q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (h_i - v0_i)))
                cort_in = w_cg * jnp.matmul(w_cort, q_e)
                drive_e = w_ee * q_e + cort_in + tc_gain * w_tc_reg * sa_del + i_dc - w_ei * lam * q_i
                drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
                he_n = jnp.clip(h_e + dt_nmm_ms * ((h_base - h_e) + drive_e) / tau_e + 0.22 * jnp.sqrt(dt_nmm_ms) * eps, -85.0, 10.0)
                hi_n = jnp.clip(h_i + dt_nmm_ms * ((-50.0 - h_i) + drive_i) / tau_i, -85.0, 10.0)
                return (he_n, hi_n), (he_n, q_e)

            (he_n, hi_n), (he_sub, qe_sub) = jax.lax.scan(_nmm_sub, (he, hi), eps_ms)
            qe_out = qe_sub[0]
            qe_buf_n = jnp.concatenate([qe_buf[1:], jnp.atleast_1d(jnp.mean(qe_out))])
            sa_buf_n = jnp.concatenate([sa_buf[1:], jnp.atleast_1d(sa_m)])
            return (tc_st_n, he_n, hi_n, qe_buf_n, sa_buf_n), (he_sub[0], qe_out, vm_m, sr_m, sa_m, i_cort_fb)

        init_carry = (
            init_tc_st,
            h_base,
            jnp.full((4,), -50.0, dtype=jnp.float64),
            jnp.full((delay_steps,), q_e_ref, dtype=jnp.float64),
            jnp.full((delay_steps,), 0.05, dtype=jnp.float64),
        )
        _, outs = jax.lax.scan(_outer, init_carry, nmm_eps)
        return outs  # (he_ms, qe_ms, v_tc_ms, tc_rate_ms, s_ampa_ms, i_cort_fb_ms)

    return _run
