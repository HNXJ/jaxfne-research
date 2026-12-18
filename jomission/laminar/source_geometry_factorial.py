"""Unconfounded 2x2x2 SxMxD factorial, Shapley attribution, macaque population heterogeneity, and source covariance."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from jomission.laminar import apical_cable_plausibility as acp

LAYER_DEPTH_BOUNDS_MM: dict[str, tuple[float, float]] = {
    "S": (-0.55, -0.20),
    "M": (-0.15, 0.10),
    "D": (0.15, 0.40),
}

MACAQUE_AREA_PRIORS: dict[str, dict[str, dict[str, Any]]] = {
    "V1_macaque": {
        "S": {"L_mean_mm": 0.25, "d_mean_um": 2.0, "soma_um": 16.0},
        "M": {"L_mean_mm": 0.10, "d_mean_um": 1.5, "soma_um": 14.0},
        "D": {"L_mean_mm": 0.60, "d_mean_um": 3.0, "soma_um": 20.0},
    },
    "V4_IT_macaque": {
        "S": {"L_mean_mm": 0.35, "d_mean_um": 2.5, "soma_um": 18.0},
        "M": {"L_mean_mm": 0.15, "d_mean_um": 2.0, "soma_um": 15.0},
        "D": {"L_mean_mm": 0.80, "d_mean_um": 3.5, "soma_um": 22.0},
    },
    "dlPFC_macaque": {
        "S": {"L_mean_mm": 0.45, "d_mean_um": 2.5, "soma_um": 18.0},
        "M": {"L_mean_mm": 0.15, "d_mean_um": 2.0, "soma_um": 15.0},
        "D": {"L_mean_mm": 1.00, "d_mean_um": 4.0, "soma_um": 24.0},
    },
}


def compute_3way_factorial_and_shapley(values: dict[tuple[int, int, int], float]) -> dict[str, float]:
    """Compute exact main effects, 2/3-way interactions, and Shapley values for a 2x2x2 design."""
    if len(values) != 8:
        raise ValueError(f"Expected 8 cells for 2x2x2 design, got {len(values)}")

    # Main effects (average over the other 2 factors)
    main_s = 0.25 * sum(values[(1, m, d)] - values[(0, m, d)] for m in (0, 1) for d in (0, 1))
    main_m = 0.25 * sum(values[(s, 1, d)] - values[(s, 0, d)] for s in (0, 1) for d in (0, 1))
    main_d = 0.25 * sum(values[(s, m, 1)] - values[(s, m, 0)] for s in (0, 1) for m in (0, 1))

    # 2-way interactions (half difference-of-differences averaged over 3rd factor)
    int_sm = 0.25 * sum(
        (values[(1, 1, d)] - values[(1, 0, d)]) - (values[(0, 1, d)] - values[(0, 0, d)])
        for d in (0, 1)
    )
    int_sd = 0.25 * sum(
        (values[(1, m, 1)] - values[(1, m, 0)]) - (values[(0, m, 1)] - values[(0, m, 0)])
        for m in (0, 1)
    )
    int_md = 0.25 * sum(
        (values[(s, 1, 1)] - values[(s, 1, 0)]) - (values[(s, 0, 1)] - values[(s, 0, 0)])
        for s in (0, 1)
    )
    int_smd = 0.25 * (
        ((values[(1, 1, 1)] - values[(1, 0, 1)]) - (values[(0, 1, 1)] - values[(0, 0, 1)]))
        - ((values[(1, 1, 0)] - values[(1, 0, 0)]) - (values[(0, 1, 0)] - values[(0, 0, 0)]))
    )

    # Exact Shapley values over the 3! = 6 permutations
    shap = [0.0, 0.0, 0.0]
    for perm in itertools.permutations((0, 1, 2)):
        state = [0, 0, 0]
        prev_val = values[tuple(state)]
        for player in perm:
            state[player] = 1
            cur_val = values[tuple(state)]
            shap[player] += (cur_val - prev_val) / 6.0
            prev_val = cur_val

    total_delta = float(values[(1, 1, 1)] - values[(0, 0, 0)])
    shap_err = abs(sum(shap) - total_delta)
    return {
        "base_000": float(values[(0, 0, 0)]),
        "full_111": float(values[(1, 1, 1)]),
        "total_delta": total_delta,
        "main_S": float(main_s),
        "main_M": float(main_m),
        "main_D": float(main_d),
        "int_SM": float(int_sm),
        "int_SD": float(int_sd),
        "int_MD": float(int_md),
        "int_SMD": float(int_smd),
        "shapley_S": float(shap[0]),
        "shapley_M": float(shap[1]),
        "shapley_D": float(shap[2]),
        "shapley_sum_err": float(shap_err),
    }


def _trunc_normal(
    rng: np.random.Generator,
    mean: float,
    sd: float,
    lo: float,
    hi: float,
    size: int,
) -> np.ndarray:
    out = np.empty(size, dtype=np.float64)
    filled = 0
    while filled < size:
        draws = rng.normal(mean, sd, size=(size - filled) * 3)
        valid = draws[(draws >= lo) & (draws <= hi)]
        take = min(valid.size, size - filled)
        out[filled : filled + take] = valid[:take]
        filled += take
    return out


def draw_heterogeneous_macaque_population(
    area_name: str,
    z_contacts_mm: np.ndarray,
    freqs_hz: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    *,
    n_cells: int = 50,
    seed: int = 20261210,
    rm_kohm_cm2: float = 20.0,
    ra_ohm_cm: float = 150.0,
    cm_uf_cm2: float = 1.0,
) -> dict[str, Any]:
    """Build deterministic Monte Carlo heterogeneous macaque cable population [n_cells, C, F, 9]."""
    priors = MACAQUE_AREA_PRIORS[area_name]
    rng = np.random.default_rng(int(seed))
    K_pop = np.zeros((n_cells, z_contacts_mm.size, freqs_hz.size, len(channel_order)), dtype=np.complex128)
    max_kcl = 0.0

    sampled_stats: dict[str, dict[str, float]] = {}
    z_somas_by_layer: dict[str, np.ndarray] = {}
    for mod in ("S", "M", "D"):
        mp = priors[mod]
        z_lo, z_hi = LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        z_somas_by_layer[mod] = z_somas.copy()
        lengths = _trunc_normal(rng, mp["L_mean_mm"], 0.25 * mp["L_mean_mm"], 0.5 * mp["L_mean_mm"], 1.5 * mp["L_mean_mm"], n_cells)
        diams = _trunc_normal(rng, mp["d_mean_um"], 0.20 * mp["d_mean_um"], 1.0, 6.0, n_cells)
        x_pv = rng.uniform(0.0, 0.05, size=n_cells)
        x_ampa = rng.uniform(0.05, 0.35, size=n_cells)
        x_sst = rng.uniform(0.65, 0.95, size=n_cells)
        x_by_rec = {"PV": x_pv, "GABA_PV": x_pv, "AMPA": x_ampa, "SST": x_sst, "GABA_SST": x_sst}

        sampled_stats[mod] = {
            "L_mean_mm": float(np.mean(lengths)),
            "L_sd_mm": float(np.std(lengths)),
            "d_mean_um": float(np.mean(diams)),
            "z_soma_mean_mm": float(np.mean(z_somas)),
        }

        for ci, (c_mod, c_rec) in enumerate(channel_order):
            if c_mod != mod:
                continue
            x_arr = x_by_rec[c_rec]
            for mi in range(n_cells):
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=z_contacts_mm,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=float(lengths[mi]),
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=rm_kohm_cm2,
                    ra_ohm_cm=ra_ohm_cm,
                    cm_uf_cm2=cm_uf_cm2,
                    freqs_hz=freqs_hz,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(mp["soma_um"]),
                    n_seg=32,
                    direction=-1.0,
                )
                max_kcl = max(max_kcl, sol["kirchhoff_err"])
                K_pop[mi, :, :, ci] = K_cf

    return {
        "area_name": area_name,
        "n_cells": n_cells,
        "K_pop": K_pop,
        "K_coherent_mean": K_pop.mean(axis=0),
        "max_kirchhoff_err": max_kcl,
        "sampled_stats": sampled_stats,
        "z_somas_by_layer": z_somas_by_layer,
        "provenance": {
            "soma_depth_bounds": "ASSUMED_LAMINAR_BOUNDS",
            "trunk_lengths_V1_V4_dlPFC": "TRANSFERRED_AND_MEASURED_AMATRUDO2012_GILMAN2017_ELSTON2001",
            "cable_passive_constants": "TRANSFERRED_HAGEN2016 (Rm=20 kOhm*cm2, Ra=150 Ohm*cm, Cm=1 uF/cm2)",
            "compartment_targeting": "TRANSFERRED_SYNAPTIC_DOMAINS (PV 0-0.05, AMPA 0.05-0.35, SST 0.65-0.95)",
        },
    }


def decompose_source_covariance(
    K_9: np.ndarray,
    S_mean: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Exact decomposition P_full = P_diag + P_within + P_cross across 9 source channels."""
    n_ch = len(channel_order)
    idx = np.arange(n_ch)
    S_diag = np.zeros_like(S_mean)
    S_diag[:, idx, idx] = S_mean[:, idx, idx]

    w_mask = np.zeros((n_ch, n_ch), dtype=bool)
    for i, (m1, _) in enumerate(channel_order):
        for j, (m2, _) in enumerate(channel_order):
            if i != j and m1 == m2:
                w_mask[i, j] = True
    c_mask = np.ones((n_ch, n_ch), dtype=bool)
    c_mask[idx, idx] = False
    c_mask &= ~w_mask

    S_within = S_mean * w_mask[None, :, :]
    S_cross = S_mean * c_mask[None, :, :]

    P_full = np.einsum("cfi,fij,cfj->cf", K_9, S_mean, K_9.conj()).real
    P_diag = np.einsum("cfi,fij,cfj->cf", K_9, S_diag, K_9.conj()).real
    P_within = np.einsum("cfi,fij,cfj->cf", K_9, S_within, K_9.conj()).real
    P_cross = np.einsum("cfi,fij,cfj->cf", K_9, S_cross, K_9.conj()).real

    closure_err = float(np.max(np.abs(P_full - (P_diag + P_within + P_cross))))
    rel_closure_err = float(closure_err / max(float(np.max(np.abs(P_full))), 1e-30))
    return {
        "P_full": P_full,
        "P_diag": P_diag,
        "P_within": P_within,
        "P_cross": P_cross,
        "closure_err": closure_err,
        "rel_closure_err": rel_closure_err,
    }


def evaluate_coherent_incoherent_normalization(
    K_pop: np.ndarray,
    S_mean: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Decompose P_inc = P_coh + P_disp and compare layer-matched vs raw incoherent power."""
    n_cells = int(K_pop.shape[0])
    K_coh = K_pop.mean(axis=0)
    dK = K_pop - K_coh[None, :, :, :]

    P_coh = np.einsum("cfi,fij,cfj->cf", K_coh, S_mean, K_coh.conj()).real
    P_inc = np.einsum("mcfi,fij,mcfj->cf", K_pop, S_mean, K_pop.conj()).real / float(n_cells)
    P_disp = np.einsum("mcfi,fij,mcfj->cf", dK, S_mean, dK.conj()).real / float(n_cells)

    closure_err = float(np.max(np.abs(P_inc - (P_coh + P_disp))))
    rel_closure_err = float(closure_err / max(float(np.max(np.abs(P_inc))), 1e-30))

    # Layer-wise coherent vs RMS-incoherent kernel norms and layer-matched incoherent power.
    layer_retention: dict[str, float] = {}
    K_pop_layer_matched = K_pop.copy()
    for mod in ("S", "M", "D"):
        cidx = [ci for ci, (m, _) in enumerate(channel_order) if m == mod]
        coh_sq = float(np.sum(np.abs(K_coh[:, :, cidx]) ** 2))
        inc_sq = float(np.mean(np.sum(np.abs(K_pop[:, :, :, cidx]) ** 2, axis=(1, 2, 3))))
        ratio = coh_sq / max(inc_sq, 1e-30)
        layer_retention[mod] = float(ratio)
        K_pop_layer_matched[:, :, :, cidx] *= float(np.sqrt(ratio))

    P_inc_layer_matched = (
        np.einsum("mcfi,fij,mcfj->cf", K_pop_layer_matched, S_mean, K_pop_layer_matched.conj()).real
        / float(n_cells)
    )
    return {
        "P_coh": P_coh,
        "P_inc": P_inc,
        "P_disp": P_disp,
        "P_inc_layer_matched": P_inc_layer_matched,
        "layer_retention": layer_retention,
        "closure_err": closure_err,
        "rel_closure_err": rel_closure_err,
    }


def evaluate_cross_cell_coherence_vs_dispersion(
    K_pop: np.ndarray,
    S_mean: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    z_somas_by_layer: dict[str, np.ndarray],
    freqs_hz: np.ndarray,
    uniform_rhos: tuple[float, ...] = (0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
    m_eff_list: tuple[int, ...] = (50, 500, 5000),
    lambda_c_mm_list: tuple[float | None, ...] = (0.02, 0.05, 0.10, 0.25, 0.50, None),
) -> dict[str, Any]:
    """Separate morphological transfer-function dispersion from parameterized cross-cell coherence."""
    n_cells = int(K_pop.shape[0])
    n_freqs = int(freqs_hz.shape[0])
    n_ch = len(channel_order)

    K_coh = K_pop.mean(axis=0)
    dK = K_pop - K_coh[None, :, :, :]
    P_coh = np.einsum("cfi,fij,cfj->cf", K_coh, S_mean, K_coh.conj()).real
    P_inc = np.einsum("mcfi,fij,mcfj->cf", K_pop, S_mean, K_pop.conj()).real / float(n_cells)
    P_disp = np.einsum("mcfi,fij,mcfj->cf", dK, S_mean, dK.conj()).real / float(n_cells)

    # A. Uniform pairwise coherence rho at effective column size M_eff
    uniform_maps: dict[str, dict[str, np.ndarray]] = {}
    for m_eff in m_eff_list:
        m_key = str(m_eff)
        uniform_maps[m_key] = {}
        for rho in uniform_rhos:
            w_coh = float(rho + (1.0 - rho) / float(m_eff))
            w_disp = float((1.0 - rho) / float(m_eff))
            uniform_maps[m_key][f"{rho:g}"] = w_coh * P_coh + w_disp * P_disp

    # Direct eigendecomposition verification at M_eff = n_cells, rho = 0.1
    R_ver = 0.9 * np.eye(n_cells, dtype=np.float64) + 0.1 * np.ones((n_cells, n_cells), dtype=np.float64)
    lam_ver, U_ver = np.linalg.eigh(R_ver)
    min_psd_eig = float(np.min(lam_ver))
    K_ver = np.einsum("mk,mcfi->kcfi", U_ver * np.sqrt(np.maximum(lam_ver, 0.0))[None, :], K_pop)
    P_direct = np.einsum("kcfi,fij,kcfj->cf", K_ver, S_mean, K_ver.conj()).real / float(n_cells ** 2)
    P_formula = uniform_maps[str(n_cells)]["0.1"]
    uniform_direct_rel_err = float(
        np.max(np.abs(P_direct - P_formula)) / max(float(np.max(np.abs(P_direct))), 1e-30)
    )

    # B. Spatially decaying (depth-localized) cross-cell coherence R_mn(lambda_c)
    K_sorted = np.zeros_like(K_pop)
    for mod in ("S", "M", "D"):
        cidx = [ci for ci, (m, _) in enumerate(channel_order) if m == mod]
        order = np.argsort(z_somas_by_layer[mod])
        for ci in cidx:
            K_sorted[:, :, :, ci] = K_pop[order, :, :, ci]

    u = np.linspace(0.0, 1.0, n_cells, dtype=np.float64)
    dist_mm = np.abs(u[:, None] - u[None, :]) * 0.40
    depth_maps: dict[str, np.ndarray] = {}
    for lam_c in lambda_c_mm_list:
        if lam_c is None:
            R_lam = np.ones((n_cells, n_cells), dtype=np.float64)
            key = "inf"
        else:
            R_lam = np.exp(-dist_mm / float(lam_c))
            key = f"{lam_c:g}"
        lam_e, U_e = np.linalg.eigh(R_lam)
        min_psd_eig = min(min_psd_eig, float(np.min(lam_e)))
        K_e = np.einsum("mk,mcfi->kcfi", U_e * np.sqrt(np.maximum(lam_e, 0.0))[None, :], K_sorted)
        depth_maps[key] = np.einsum("kcfi,fij,kcfj->cf", K_e, S_mean, K_e.conj()).real / float(n_cells ** 2)

    # C. Layer- and band-differential PSD factor model at M_eff = 500
    m_eff_factor = 500.0
    layer_profiles = {
        "uniform_0p01": {"S": 0.01, "M": 0.01, "D": 0.01},
        "deep_enhanced": {"S": 0.005, "M": 0.005, "D": 0.10},
        "superficial_enhanced": {"S": 0.10, "M": 0.005, "D": 0.005},
        "deep_only_coherent": {"S": 0.0, "M": 0.0, "D": 0.05},
    }
    factor_maps: dict[str, np.ndarray] = {}

    def _eval_factor(rho_fc: np.ndarray) -> np.ndarray:
        d_coh = np.sqrt(rho_fc)
        d_rem = np.sqrt(1.0 - rho_fc)
        S_coh = d_coh[:, :, None] * S_mean * d_coh[:, None, :]
        S_rem = d_rem[:, :, None] * S_mean * d_rem[:, None, :]
        P_c = np.einsum("cfi,fij,cfj->cf", K_coh, S_coh, K_coh.conj()).real
        P_r = (
            np.einsum("mcfi,fij,mcfj->cf", K_pop, S_rem, K_pop.conj()).real
            / (float(n_cells) * m_eff_factor)
        )
        return P_c + P_r

    for name, prof in layer_profiles.items():
        rho_fc = np.zeros((n_freqs, n_ch), dtype=np.float64)
        for ci, (mod, _) in enumerate(channel_order):
            rho_fc[:, ci] = prof[mod]
        factor_maps[name] = _eval_factor(rho_fc)

    # Band-differential profile: alpha/beta (10-30 Hz) = 0.05, gamma (40-100 Hz) = 0.005, else 0.01
    rho_band = np.full((n_freqs, n_ch), 0.01, dtype=np.float64)
    rho_band[(freqs_hz >= 10.0) & (freqs_hz <= 30.0), :] = 0.05
    rho_band[(freqs_hz >= 40.0) & (freqs_hz <= 100.0), :] = 0.005
    factor_maps["band_differential_ab0p05_gm0p005"] = _eval_factor(rho_band)

    return {
        "P_coh": P_coh,
        "P_inc": P_inc,
        "P_disp": P_disp,
        "uniform_maps": uniform_maps,
        "depth_maps": depth_maps,
        "factor_maps": factor_maps,
        "uniform_direct_rel_err": uniform_direct_rel_err,
        "min_psd_eig": min_psd_eig,
    }
