#!/usr/bin/env python3
"""P4-LANSA: Natural Emergent Spectrolaminar Motif in Macaque V1 (Chen 2023 + PORT_SPEC/Campagnola).

Pre-sealed specification: docs/programme/SPEC_P4_NATURAL_EMERGENT_SL_MOTIF_2026-12-15.md
Outputs: results/lansa_divergence/lansa_p4_natural_emergent_motif_v1.json

Key properties:
1. Zero spectral optimization, zero hand-forced 3x D->D weight hacks.
2. Natural macaque V1 Chen et al. (2023) laminar cell-type densities (N=5,000).
3. PORT_SPEC recurrent conductance scale (Q_EE=2.0, Q_EI=3.0, Q_PV=5.0, Q_SST_E=2.667 nS)
   with uniform K-conserving probability scaling; SST is UNDRIVEN externally.
4. Strictly off-probe LFP referencing (z_ref = -0.80 mm guide tube, z_ref = -0.70 mm pia)
   in the Kirchhoff-conserving 12-channel cable operator (kirchhoff_max_err < 1e-12),
   never subtracting an interior probe channel.
5. Computes BOTH exact Mazzoni/e2 RWS-LFP and Physical Cable LFP from the same live run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal  # noqa: E402
from scipy.signal.windows import dpss  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import caminos_e0 as c0  # noqa: E402
from jomission.laminar import caminos_stack as cs  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _mean_sem,
)
from run_lansa_herrera_phase3 import _van_rossum_distance  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import (  # noqa: E402
    CHANNEL_ORDER_12,
    _simulate_cached_p1,
    _split_5comp_to_4comp,
    _ssim_2d,
)
from run_lansa_p1b_lfp_dipole_resolution import (  # noqa: E402
    _build_tuned_w_tc,
    _eval_w_int_1200_f1_decoding,
)
from run_lansa_p2_herrera_full_battery import _build_natural_stimulus_drive  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNELS,
    FREQS,
    PROTO,
    _pearson,
    _score_power_map_full,
)

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P4_NATURAL_EMERGENT_SL_MOTIF_2026-12-15.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p4_natural_emergent_motif_v1.json"

N_DEFAULT = 5000
SEEDS_DEV = [1001, 1002, 1003, 1004, 1005]
LAYER_DEPTHS = {"S": -0.4, "M": 0.0, "D": 0.3}
RHO_T1 = {"S": 0.25, "M": 1.0, "D": 2.0}
RWS_DELAY_MS = 6.0
RWS_ALPHA = 1.65
E2_CHANNELS = np.round(np.linspace(-0.6, 0.4, 21), 3)
E2_SIGMA = 0.15


def e2_cross_spectra(x: np.ndarray, fs: float, nper: int) -> tuple[np.ndarray, np.ndarray]:
    """[T, U] -> (f, S[window, f, U, U]); DPSS NW = 2.0 * T_s, K = 2NW - 1 tapers."""
    nw = 2.0 * nper / fs
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))
    S = []
    for i in range(x.shape[0] // nper):
        seg = x[i * nper : (i + 1) * nper]
        F = np.fft.rfft(tapers[:, :, None] * (seg - seg.mean(axis=0))[None], axis=1)
        S.append(np.einsum("kfu,kfv->fuv", F, F.conj()) / F.shape[0])
    return np.fft.rfftfreq(nper, 1.0 / fs), np.asarray(S)


def e2_probe_power(S: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.einsum("cu,...fuv,cv->...cf", K, S, K).real


def e2_score(f: np.ndarray, S: np.ndarray, K: np.ndarray, ys: np.ndarray, bands: tuple[tuple[float, float], tuple[float, float]]) -> dict[str, Any]:
    Sm = S.mean(axis=0)
    P = e2_probe_power(Sm, K)
    R = P / np.maximum(P.max(axis=-2, keepdims=True), 1e-30)
    (a0, a1), (g0, g1) = bands
    ab = R[..., (f >= a0) & (f <= a1)].mean(axis=-1)
    gm = R[..., (f >= g0) & (f <= g1)].mean(axis=-1)
    dlt = ab - gm
    yc = ys - ys.mean()
    M = float((dlt * yc).sum() / (yc ** 2).sum())
    rng = np.random.default_rng(0)
    shuf_M = []
    for _ in range(500):
        Ks = K[:, rng.permutation(K.shape[1])]
        Ps = e2_probe_power(Sm, Ks)
        Rs = Ps / np.maximum(Ps.max(axis=-2, keepdims=True), 1e-30)
        ds = Rs[..., (f >= a0) & (f <= a1)].mean(axis=-1) - Rs[..., (f >= g0) & (f <= g1)].mean(axis=-1)
        shuf_M.append(float((ds * yc).sum() / (yc ** 2).sum()))
    p_shuf = float((np.sum(np.asarray(shuf_M) >= M) + 1) / (len(shuf_M) + 1))
    return {"M": M, "p_shuffle": p_shuf, "crossing": None}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _score_map_with_gm50(P_raw: np.ndarray) -> dict[str, float]:
    sc = _score_power_map_full(P_raw)
    P = np.maximum(P_raw, 0.0)
    R = P / np.maximum(np.max(P, axis=0, keepdims=True), 1e-30)
    Y_norm = PROTO / np.maximum(np.max(PROTO, axis=0, keepdims=True), 1e-30)
    b_gm50 = (FREQS >= 50.0) & (FREQS <= 150.0)
    sc["r_gm50"] = _pearson(R[:, b_gm50].mean(axis=1), Y_norm[:, b_gm50].mean(axis=1))
    return sc


def _gaussian_probe_kernel(channels: np.ndarray, depths: tuple[float, ...], sigma: float) -> np.ndarray:
    d = np.asarray(depths, dtype=np.float64)[None, :] - np.asarray(channels, dtype=np.float64)[:, None]
    K = np.exp(-0.5 * (d / float(sigma)) ** 2)
    return K / np.maximum(K.sum(axis=1, keepdims=True), 1e-30)


def _build_12ch_cable_operator_offprobe(
    *,
    rm_by_layer: dict[str, float],
    layer_weights: dict[str, float],
    n_cells: int = 50,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """12-channel Kirchhoff-conserving cable operator + exact off-probe z_ref = -0.80 mm (GT) and -0.70 mm (pia)."""
    rng = np.random.default_rng(int(seed))
    L_means = {"S": 0.35, "M": 0.12, "D": 0.85}
    d_means = {"S": 2.0, "M": 1.5, "D": 3.2}
    soma_ums = {"S": 16.0, "M": 14.0, "D": 22.0}
    z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20),
        ("S", "AMPA_tuft"): (0.70, 0.90),
        ("S", "GABA_PV"): (0.00, 0.05),
        ("S", "GABA_SST_VIP"): (0.65, 0.95),
        ("M", "AMPA_basal"): (0.05, 0.20),
        ("M", "AMPA_tuft"): (0.05, 0.25),
        ("M", "GABA_PV"): (0.00, 0.05),
        ("M", "GABA_SST_VIP"): (0.65, 0.95),
        ("D", "AMPA_basal"): (0.05, 0.20),
        ("D", "AMPA_tuft"): (0.70, 0.90),
        ("D", "GABA_PV"): (0.00, 0.05),
        ("D", "GABA_SST_VIP"): (0.65, 0.95),
    }
    K_pop = np.zeros((n_cells, CHANNELS.size, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    K_ref_gt = np.zeros((n_cells, 1, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    K_ref_pia = np.zeros((n_cells, 1, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.20 * L_means[mod], 0.6 * L_means[mod], 1.4 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        lw = float(layer_weights[mod])
        rm_val = float(rm_by_layer[mod])
        for ci, (c_mod, c_comp) in enumerate(CHANNEL_ORDER_12):
            if c_mod != mod:
                continue
            lo_x, hi_x = x_ranges[(c_mod, c_comp)]
            x_arr = rng.uniform(lo_x, hi_x, size=n_cells)
            for mi in range(n_cells):
                len_use = float(lengths[mi])
                if mod == "S":
                    len_use = min(len_use, max(0.10, float(z_somas[mi]) - (-0.60)))
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=z_all,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=rm_val,
                    ra_ohm_cm=150.0,
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]),
                    n_seg=32,
                    direction=-1.0,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                K_pop[mi, :, :, ci] = lw * K_cf[:-2, :]
                K_ref_gt[mi, 0, :, ci] = lw * K_cf[-2, :]
                K_ref_pia[mi, 0, :, ci] = lw * K_cf[-1, :]
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: max_kcl={max_kcl}")
    return K_pop, K_ref_gt, K_ref_pia, max_kcl


def _apply_offprobe_ref(
    K_pop: np.ndarray,
    mode: str,
    K_ref_gt: np.ndarray,
    K_ref_pia: np.ndarray,
) -> np.ndarray:
    if mode == "unipolar":
        return K_pop
    if mode == "guide_tube_m0.80":
        return K_pop - K_ref_gt
    if mode == "pia_m0.70":
        return K_pop - K_ref_pia
    if mode == "csd":
        K_csd = np.zeros_like(K_pop)
        K_csd[:, 1:-1, :, :] = -(K_pop[:, 2:, :, :] - 2.0 * K_pop[:, 1:-1, :, :] + K_pop[:, :-2, :, :])
        K_csd[:, 0, :, :] = K_csd[:, 1, :, :]
        K_csd[:, -1, :, :] = K_csd[:, -2, :, :]
        return K_csd
    raise ValueError(f"Unknown ref mode: {mode}")


def _compute_macaque_counts(n_total: int, *, density_mode: str = "chen2023", include_vip: bool = True) -> dict[tuple[str, str], int]:
    """Compute exact (layer, ctype) counts for macaque Chen 2023, shuffled null, or T1 rho bridge."""
    ctypes = ("E", "PV", "SST", "VIP") if include_vip else ("E", "PV", "SST")
    counts: dict[tuple[str, str], int] = {}
    if density_mode == "t1_rho":
        # Exact caminos_stack RHO={S:0.25, M:1.0, D:2.0}, NE shares matching caminos_stack (5785/3668/2547 of 12000)
        ne_shares = {"S": 5785.0 / 12000.0, "M": 3668.0 / 12000.0, "D": 2547.0 / 12000.0}
        n_e_tot = int(round(n_total * (12000.0 / 14251.0)))
        for lay in em.LAYERS:
            ne_l = max(10, int(round(n_e_tot * ne_shares[lay])))
            u_sz = cs.unit_sizes(ne_l, RHO_T1[lay])
            counts[(lay, "E")] = u_sz["E"]
            counts[(lay, "PV")] = u_sz["PV"]
            counts[(lay, "SST")] = u_sz["SOM"]
            if include_vip:
                counts[(lay, "VIP")] = 0
        diff = int(n_total) - sum(counts.values())
        counts[("S", "E")] += diff
        return counts

    tensor = json.loads(em.MACAQUE_TENSOR_PATH.read_text(encoding="utf-8"))
    v1 = tensor["areas"]["V1"]["layers_6"]
    layer_groups = {"S": ("L2", "L3"), "M": ("L4",), "D": ("L5", "L6")}
    pop_weights: dict[tuple[str, str], float] = {}
    layer_totals: dict[str, float] = {}
    for lay, sublays in layer_groups.items():
        lt = 0.0
        for sl in sublays:
            sh = float(v1[sl]["derived_neuronal_share_of_area"])
            simp = v1[sl]["derived_neuronal_simplex"]
            for ct in ctypes:
                w = sh * float(simp[ct])
                pop_weights[(lay, ct)] = pop_weights.get((lay, ct), 0.0) + w
                lt += w
        layer_totals[lay] = lt

    if density_mode == "shuffled_uniform":
        # Keep exact total column E/PV/SST/VIP totals and layer shares, but make PV/SST/VIP fractions uniform across layers
        tot_w = sum(pop_weights.values())
        global_frac = {ct: sum(pop_weights[(lay, ct)] for lay in em.LAYERS) / tot_w for ct in ctypes}
        for lay in em.LAYERS:
            sh_l = layer_totals[lay] / tot_w
            for ct in ctypes:
                pop_weights[(lay, ct)] = sh_l * global_frac[ct]
    elif density_mode != "chen2023":
        raise ValueError(f"Unknown density_mode: {density_mode}")

    tot_w = sum(pop_weights.values())
    for k, w in pop_weights.items():
        counts[k] = max(4, int(round(n_total * (w / tot_w))))
    diff = int(n_total) - sum(counts.values())
    counts[("S", "E")] = max(4, counts[("S", "E")] + diff)
    return counts


def build_natural_column_spec(
    *,
    n_total: int = N_DEFAULT,
    density_mode: str = "chen2023",
    tau_pv_by_layer: dict[str, float] | None = None,
    vip_to_sst_scale: float = 1.0,
    use_campagnola_mod: bool = True,
    g_inh_global: float = 1.0,
    ext_rate_hz: float = 2240.0,
    seed: int = 1,
) -> dict[str, Any]:
    """Build an 8-slot AdEx+EPH1 cortical column at PORT_SPEC recurrent conductance scale with K-conservation."""
    rng = np.random.default_rng(int(seed))
    include_vip = density_mode != "t1_rho"
    counts = _compute_macaque_counts(n_total, density_mode=density_mode, include_vip=include_vip)
    ctypes = ("E", "PV", "SST", "VIP") if include_vip else ("E", "PV", "SST")

    labels_adex: list[str] = []
    pop_names: list[str] = []
    pop_slices: dict[str, slice] = {}
    neuron_layer: list[str] = []
    neuron_ctype: list[str] = []
    idx = 0
    for lay in em.LAYERS:
        for ct in ctypes:
            cnt = int(counts[(lay, ct)])
            pname = f"{lay}_{ct}"
            pop_names.append(pname)
            pop_slices[pname] = slice(idx, idx + cnt)
            labels_adex.extend([em._adex_label(ct)] * cnt)
            neuron_layer.extend([lay] * cnt)
            neuron_ctype.extend([ct] * cnt)
            idx += cnt
    actual_n = idx
    params = ea.make_adex_params(labels_adex)

    # Receptor slots matching _simulate_cached_p1 (8 slots)
    # 0: AMPA_rec_basal, 1: GABA_PV_S_M, 2: GABA_SST, 3: GABA_VIP,
    # 4: AMPA_ext, 5: AMPA_rec_tuft, 6: GABA_PV_D, 7: AMPA_rec_DD_slow
    tpv = tau_pv_by_layer or {"S": 8.0, "M": 8.0, "D": 8.0}
    tau_pv_sm = float(tpv["M"])
    tau_pv_d = float(tpv["D"])
    tau_sst = 15.0
    tau_vip = 8.0
    receptor_tau = (2.0, tau_pv_sm, tau_sst, tau_vip, 2.0, 2.0, tau_pv_d, 2.0)
    receptor_rev = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)

    # PORT_SPEC recurrent conductances (charge-conserved for tau_SST=15ms and tau_PV)
    # For Chen 2023 (N0..N3), scale inhibitory conductances uniformly by column-global g_inh_global
    # to compensate for macaque V1 having ~half the inhibitory fraction of PORT_SPEC (1500/8000).
    inh_scale = 1.0 if density_mode == "t1_rho" else float(g_inh_global)
    q_ee = 2.0
    q_e_inh = 3.0
    q_pv_e_sm = 5.0 * (8.0 / tau_pv_sm) * inh_scale
    q_pv_e_d = 5.0 * (8.0 / tau_pv_d) * inh_scale
    q_pv_pv_sm = 5.0 * (8.0 / tau_pv_sm) * inh_scale
    q_pv_pv_d = 5.0 * (8.0 / tau_pv_d) * inh_scale
    q_sst_e = 5.0 * (8.0 / tau_sst) * inh_scale
    q_sst_pv = 5.0 * inh_scale
    q_vip_sst = 5.0 * float(vip_to_sst_scale) * inh_scale

    # Scale probabilities uniformly by 14251 / actual_n for t1_rho; for Chen 2023 use real Allen/Campagnola
    # cell-type connectivity matrix scaled by one uniform K-conservation factor (column-mean local E->E = 0.14).
    scale_k = 14251.0 / float(actual_n)
    p_local_base = min(0.45, 0.07 * scale_k)
    p_inter_base = min(0.25, 0.01 * scale_k)

    em_probs = em._allen_collapse_probs(include_vip=include_vip)
    if use_campagnola_mod and include_vip:
        ee_local = [em_probs[(l, "E", l, "E")] for l in em.LAYERS]
        ee_mean = max(1e-6, float(np.mean(ee_local)))
        scale_allen = 0.14 / ee_mean
    else:
        scale_allen = 1.0

    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    edge_counts: dict[str, int] = {}

    adj_pairs = {("S", "M"), ("M", "S"), ("M", "D"), ("D", "M")}

    for b_pre in pop_names:
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        if idx_pre.size == 0:
            continue
        for b_post in pop_names:
            l_post, ct_post = b_post.split("_")
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            if idx_post.size == 0:
                continue

            is_local = l_pre == l_post
            is_adj = (l_pre, l_post) in adj_pairs
            if not is_local and not is_adj:
                continue

            # Interlaminar rules: E projects between adjacent layers (PORT_SPEC); VIP/PV/SST are local
            if not is_local and ct_pre != "E":
                continue

            # Determine receptor & PORT_SPEC weight
            if ct_pre == "E":
                rec = 5 if (l_pre == "S" and l_post == "D") else 0
                w0 = q_ee if ct_post == "E" else q_e_inh
            elif ct_pre == "PV":
                if ct_post == "SST" or ct_post == "VIP":
                    continue  # PORT_SPEC: PV targets E and PV
                rec = 6 if l_post == "D" else 1
                w0 = (q_pv_e_d if l_post == "D" else q_pv_e_sm) if ct_post == "E" else (q_pv_pv_d if l_post == "D" else q_pv_pv_sm)
            elif ct_pre == "SST":
                if ct_post == "SST" or ct_post == "VIP":
                    continue  # PORT_SPEC: SST targets E and PV
                rec = 2
                w0 = q_sst_e if ct_post == "E" else q_sst_pv
            elif ct_pre == "VIP":
                if ct_post != "SST":
                    continue  # Canonical disinhibitory VIP->SST motif
                if q_vip_sst <= 0.0:
                    continue
                rec = 3
                w0 = q_vip_sst
            else:
                continue

            if density_mode == "t1_rho":
                p_eff = p_local_base if is_local else p_inter_base
            else:
                p_raw = float(em_probs.get((l_pre, ct_pre, l_post, ct_post), 0.0))
                if ct_pre == "VIP" and ct_post == "SST" and p_raw <= 0.0:
                    p_raw = 0.25 / max(1e-6, scale_allen)
                p_eff = min(0.65, max(0.0, p_raw * scale_allen))
            if p_eff <= 0.0:
                continue

            mat = rng.random((idx_pre.size, idx_post.size)) < p_eff
            if b_pre == b_post:
                np.fill_diagonal(mat, False)
            ii, jj = np.nonzero(mat)
            if ii.size == 0:
                continue
            pre_list.append(idx_pre[ii])
            post_list.append(idx_post[jj])
            w_list.append(np.full(ii.size, w0, dtype=np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            edge_counts[f"{b_pre}->{b_post}"] = int(ii.size)

    # External background drive onto E, PV, and VIP ONLY — SST gets lambda=0.0 (undriven externally, PORT_SPEC)
    ext_targets = np.arange(actual_n, dtype=np.int32)
    ext_active_mask = np.ones(actual_n, dtype=bool)
    for pn, sl in pop_slices.items():
        if pn.endswith("_SST"):
            ext_active_mask[sl] = False

    return {
        "n_total": actual_n,
        "counts": {f"{l}_{c}": int(v) for (l, c), v in counts.items()},
        "density_mode": density_mode,
        "seed": seed,
        "pop_names": pop_names,
        "pop_slices": pop_slices,
        "neuron_layer": neuron_layer,
        "neuron_ctype": neuron_ctype,
        "params": params,
        "edge_pre": np.concatenate(pre_list),
        "edge_post": np.concatenate(post_list),
        "edge_weight_nS": np.concatenate(w_list),
        "edge_receptor": np.concatenate(rec_list),
        "edge_counts": edge_counts,
        "receptor_tau_ms": receptor_tau,
        "receptor_reversal_mV": receptor_rev,
        "ext_targets": ext_targets,
        "ext_active_mask": ext_active_mask,
        "ext_weight_nS": 2.5,
        "ext_rate_hz_base": float(ext_rate_hz),
        "tau_pv_by_layer": tpv,
        "vip_to_sst_scale": float(vip_to_sst_scale),
    }


def _compute_rws_and_spiking_metrics(
    spikes: np.ndarray,
    I_5comp_1ms: np.ndarray,
    pop_slices: dict[str, slice],
    *,
    discard_ms: int = 1000,
    dt_ms: float = 0.2,
) -> dict[str, Any]:
    """Compute firing rates, 4-150 Hz spiking PSDs, and exact e2_motif_figure RWS SL map + score."""
    bin_steps = int(round(1.0 / dt_ms))
    discard_steps = discard_ms * bin_steps
    sp_eval = np.asarray(spikes[discard_steps:], dtype=np.float64)
    eval_s = sp_eval.shape[0] * (dt_ms / 1000.0)
    rates = {pn: float(np.sum(sp_eval[:, sl]) / (max(1, sl.stop - sl.start) * eval_s)) for pn, sl in pop_slices.items()}

    # 1-ms binned layer E firing rates (Hz) for spiking PSDs (4-150 Hz, 1-s Hann/DPSS)
    n_ms_eval = sp_eval.shape[0] // bin_steps
    sp_1ms = sp_eval[: n_ms_eval * bin_steps].reshape(n_ms_eval, bin_steps, -1).sum(axis=1)
    freqs_sp = np.fft.rfftfreq(1000, d=0.001)
    f_mask = (freqs_sp >= 4.0) & (freqs_sp <= 150.0)
    f_sub = freqs_sp[f_mask]

    psds_e: dict[str, np.ndarray] = {}
    psds_all: dict[str, np.ndarray] = {}
    ab_pow: dict[str, float] = {}
    gm_pow: dict[str, float] = {}
    gm50_pow: dict[str, float] = {}
    b_ab = (f_sub >= 10.0) & (f_sub <= 30.0)
    b_gm = (f_sub >= 40.0) & (f_sub <= 100.0)
    b_gm50 = (f_sub >= 50.0) & (f_sub <= 150.0)
    for pn, sl in pop_slices.items():
        if sl.stop <= sl.start:
            continue
        r_hz = sp_1ms[:, sl].mean(axis=1) * 1000.0
        _, pxx = signal.welch(r_hz - np.mean(r_hz), fs=1000.0, nperseg=1000, noverlap=500, window="hann")
        p_sub = pxx[f_mask]
        psds_all[pn] = p_sub
        if pn.endswith("_E"):
            lay = pn.split("_")[0]
            psds_e[lay] = p_sub
            ab_pow[lay] = float(np.mean(p_sub[b_ab]))
            gm_pow[lay] = float(np.mean(p_sub[b_gm]))
            gm50_pow[lay] = float(np.mean(p_sub[b_gm50]))

    # Exact Mazzoni/e2 RWS per layer from 1-ms summed synaptic currents onto sampled E cells [n_ms, 3, 50, 5] -> [n_ms, 3, 5]
    i5_raw = np.asarray(I_5comp_1ms[discard_ms:], dtype=np.float64)
    i5 = i5_raw.reshape(i5_raw.shape[0], 3, -1, 5).mean(axis=2)  # [n_ms_eval, 3, 5]
    d_lag = int(round(RWS_DELAY_MS))
    i_ampa = np.abs(i5[:, :, 0] + i5[:, :, 1] + i5[:, :, 2])
    i_gaba = np.abs(i5[:, :, 3] + i5[:, :, 4])
    rws_ts = i_ampa[:-d_lag] - RWS_ALPHA * i_gaba[d_lag:]  # [T-6, 3]

    f_rws, S_win = e2_cross_spectra(rws_ts, fs=1000.0, nper=1000)
    K_e2 = _gaussian_probe_kernel(E2_CHANNELS, (-0.4, 0.0, 0.3), E2_SIGMA)
    P_rws = e2_probe_power(S_win.mean(axis=0), K_e2)  # [21, F]
    sc_e2 = e2_score(f_rws, S_win, K_e2, E2_CHANNELS, ((10.0, 30.0), (50.0, 150.0)))

    # Map P_rws onto FREQS (4..150 Hz) for direct PROTO comparison
    idx_f = np.array([int(np.argmin(np.abs(f_rws - fq))) for fq in FREQS], dtype=np.int64)
    P_rws_proto = np.maximum(P_rws[:, idx_f], 0.0)
    R_rws_proto = P_rws_proto / np.maximum(np.max(P_rws_proto, axis=0, keepdims=True), 1e-30)
    sc_rws = _score_map_with_gm50(P_rws_proto)
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    R100 = R_rws_proto[:, f100]
    sc_rws["ssim_100"] = _ssim_2d(R100, Y100)
    sc_rws["map_r_100"] = _pearson(R100.ravel(), Y100.ravel())
    sc_rws["M_slope"] = float(sc_e2["M"])
    sc_rws["p_shuffle"] = float(sc_e2["p_shuffle"])
    sc_rws["crossing_mm"] = sc_e2["crossing"]

    return {
        "rates_hz": rates,
        "freqs_sp": f_sub,
        "psds_e": psds_e,
        "psds_all": psds_all,
        "ab_pow": ab_pow,
        "gm_pow": gm_pow,
        "gm50_pow": gm50_pow,
        "rws_ts": rws_ts,
        "P_rws_proto": P_rws_proto,
        "R_rws_proto": R_rws_proto,
        "rws_scores": sc_rws,
    }


def _compute_physical_cable_lfp_offprobe(
    I_5comp_1ms: np.ndarray,
    *,
    K_pop: np.ndarray,
    K_ref_gt: np.ndarray,
    K_ref_pia: np.ndarray,
    f_tuft_ext: float = 0.50,
    discard_ms: int = 1000,
) -> dict[str, Any]:
    i5_raw = np.asarray(I_5comp_1ms[discard_ms:], dtype=np.float64)
    i5_layer = i5_raw.reshape(i5_raw.shape[0], 3, -1, 5).mean(axis=2)
    i4 = _split_5comp_to_4comp(i5_layer, f_tuft_ext=f_tuft_ext)
    X_12 = i4.reshape(i4.shape[0], 12)
    _, S_12 = e2_cross_spectra(X_12, fs=1000.0, nper=1000)
    S_mean_full = S_12.mean(axis=0)  # [F_rws, 12, 12]
    f_rws = np.fft.rfftfreq(1000, d=0.001)
    idx_f = np.array([int(np.argmin(np.abs(f_rws - fq))) for fq in FREQS], dtype=np.int64)
    S_12_proto = S_mean_full[idx_f]  # [70, 12, 12]

    out: dict[str, Any] = {}
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    for rmode in ("unipolar", "guide_tube_m0.80", "pia_m0.70", "csd"):
        K_use = _apply_offprobe_ref(K_pop, rmode, K_ref_gt, K_ref_pia)
        P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
        for fi in range(FREQS.size):
            Kf = K_use[:, :, fi, :]
            Pf = np.einsum("mci,ij,mcj->c", Kf, S_12_proto[fi], Kf.conj()).real / float(K_use.shape[0])
            P_c[:, fi] = np.maximum(Pf, 0.0)
        R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
        sc = _score_map_with_gm50(P_c)
        sc["ssim_100"] = _ssim_2d(R_c[:, f100], Y100)
        sc["map_r_100"] = _pearson(R_c[:, f100].ravel(), Y100.ravel())
        sc["row_max_min"] = float(np.min(np.max(R_c, axis=1)))
        out[rmode] = {"scores": sc, "R_map": R_c}
    return out


def _run_condition(
    sp: dict[str, Any],
    seeds: list[int],
    *,
    K_pop: np.ndarray,
    K_ref_gt: np.ndarray,
    K_ref_pia: np.ndarray,
    alpha_eph: float = 1.0,
    duration_ms: float = 5000.0,
    discard_ms: int = 1000,
    I_ext0: np.ndarray | None = None,
    lgn_stim_list: list[np.ndarray] | None = None,
    record_raster_seed0: bool = False,
) -> dict[str, Any]:
    dt_ms = 0.2
    n_steps = int(round(duration_ms / dt_ms))
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    if I_ext0 is None:
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    lv[sp["ext_active_mask"]] = float(sp["ext_rate_hz_base"]) * (dt_ms / 1000.0)

    eph = ec.build_eph1_operators_for_emergence_spec(sp, float(alpha_eph))
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        sl = sp["pop_slices"][f"{lay}_E"]
        em_masks[li, sl] = 1.0

    # Sample 50 E cells per layer (150 total, matching _simulate_cached_p1 I_5comp_sample contract)
    sample_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    n_ms_total = int(round(duration_ms))

    per_seed = []
    r_rws_list = []
    r_lfp_gt_list = []
    r_lfp_pia_list = []
    psd_list = {lay: [] for lay in em.LAYERS}
    psd_all_list: dict[str, list[np.ndarray]] = {pn: [] for pn in sp["pop_names"]}
    raster_seed0 = None
    rws_ts_seed0 = None

    for idx, s in enumerate(seeds):
        i_stim = (
            lgn_stim_list[idx]
            if lgn_stim_list is not None
            else np.zeros((n_ms_total, sp["n_total"]), dtype=np.float32)
        )
        sim = _simulate_cached_p1(
            sp["params"],
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=sp["edge_pre"],
            edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"],
            edge_receptor=sp["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"],
            receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0,
            ext_targets=sp["ext_targets"],
            ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(61000 + int(s)),
            sample_e_idx=sample_idx,
            R_eph=eph["R_eph"],
            C_eph=eph["C_eph"],
            e_op=eph["e_op"],
            alpha_eph=float(alpha_eph),
            q_replay=None,
            record_q=False,
            e_layer_masks=em_masks,
            I_stim_1ms_pA=i_stim,
        )
        met = _compute_rws_and_spiking_metrics(sim["spikes"], sim["I_5comp_1ms"], sp["pop_slices"], discard_ms=discard_ms, dt_ms=dt_ms)
        lfp = _compute_physical_cable_lfp_offprobe(
            sim["I_5comp_1ms"], K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, f_tuft_ext=0.50, discard_ms=discard_ms
        )
        r_rws_list.append(met["R_rws_proto"])
        r_lfp_gt_list.append(lfp["guide_tube_m0.80"]["R_map"])
        r_lfp_pia_list.append(lfp["pia_m0.70"]["R_map"])
        for lay in em.LAYERS:
            psd_list[lay].append(met["psds_e"][lay])
        for pn, arr_p in met["psds_all"].items():
            psd_all_list[pn].append(arr_p)
        per_seed.append({
            "seed": int(s),
            "rates_hz": met["rates_hz"],
            "ab_pow": met["ab_pow"],
            "gm_pow": met["gm_pow"],
            "gm50_pow": met["gm50_pow"],
            "rws_scores": met["rws_scores"],
            "lfp_scores": {rm: lfp[rm]["scores"] for rm in lfp},
            "dV_eph_rms_mV": [float(x) for x in sim["dV_eph_rms_mV"]],
        })
        if idx == 0 and record_raster_seed0:
            rws_ts_seed0 = met["rws_ts"][:2000].tolist()
            # Compact sampled spikes over 2000 ms (1-ms bins, 60 cells per layer)
            sp_1ms = np.asarray(sim["spikes"][discard_ms * 5 : (discard_ms + 2000) * 5], dtype=np.bool_)
            sampled = {}
            for pn, sl in sp["pop_slices"].items():
                n_pop = sl.stop - sl.start
                if n_pop <= 0:
                    continue
                take = min(40, n_pop)
                sub = sp_1ms[:, sl.start : sl.start + take]
                ts, cs_idx = np.nonzero(sub)
                sampled[pn] = {"t_ms": (ts * dt_ms).tolist(), "cell": cs_idx.tolist(), "n_sampled": int(take)}
            raster_seed0 = sampled

    # Aggregate 5-seed summaries
    rate_keys = list(per_seed[0]["rates_hz"].keys())
    rates_agg = {k: _mean_sem([p["rates_hz"][k] for p in per_seed]) for k in rate_keys}
    rws_keys = ("r_ab", "r_gm40", "r_gm50", "ssim_100", "map_r_100", "M_slope", "p_shuffle")
    rws_agg = {k: _mean_sem([p["rws_scores"][k] for p in per_seed]) for k in rws_keys}
    ab_agg = {lay: _mean_sem([p["ab_pow"][lay] for p in per_seed]) for lay in em.LAYERS}
    gm_agg = {lay: _mean_sem([p["gm_pow"][lay] for p in per_seed]) for lay in em.LAYERS}
    gm50_agg = {lay: _mean_sem([p["gm50_pow"][lay] for p in per_seed]) for lay in em.LAYERS}
    dv_agg = _mean_sem([float(np.mean(p["dV_eph_rms_mV"])) for p in per_seed])
    lfp_agg = {}
    for rm in ("unipolar", "guide_tube_m0.80", "pia_m0.70", "csd"):
        lfp_agg[rm] = {
            k: _mean_sem([p["lfp_scores"][rm][k] for p in per_seed])
            for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100", "map_r_100", "row_max_min")
        }

    out = {
        "n_seeds": len(seeds),
        "counts": sp["counts"],
        "rates_hz": rates_agg,
        "ab_pow": ab_agg,
        "gm_pow": gm_agg,
        "gm50_pow": gm50_agg,
        "dV_eph_rms_mV": dv_agg,
        "rws_summary": rws_agg,
        "lfp_summary": lfp_agg,
        "freqs_sp": met["freqs_sp"].tolist(),
        "psds_e_mean": {lay: np.mean(psd_list[lay], axis=0).tolist() for lay in em.LAYERS},
        "psds_all_mean": {pn: np.mean(v, axis=0).tolist() for pn, v in psd_all_list.items() if v},
        "rws_sl_map_mean": np.mean(r_rws_list, axis=0).tolist(),
        "lfp_gt_sl_map_mean": np.mean(r_lfp_gt_list, axis=0).tolist(),
        "lfp_pia_sl_map_mean": np.mean(r_lfp_pia_list, axis=0).tolist(),
    }
    if record_raster_seed0:
        out["raster_seed0"] = raster_seed0
        out["rws_ts_seed0"] = rws_ts_seed0
    return out


def _apply_silencing_p4(sp_base: dict[str, Any], sil_indices: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Clamp silenced neurons with strong hyperpolarizing current (-2000 pA) and zero outgoing edges."""
    sp = copy.deepcopy(sp_base)
    I_ext = np.zeros(sp["n_total"], dtype=np.float32)
    sil_set = set(int(i) for i in sil_indices)
    I_ext[sil_indices] = -2000.0
    keep = np.array([int(p) not in sil_set for p in sp["edge_pre"]], dtype=bool)
    sp["edge_pre"] = sp["edge_pre"][keep]
    sp["edge_post"] = sp["edge_post"][keep]
    sp["edge_weight_nS"] = sp["edge_weight_nS"][keep]
    sp["edge_receptor"] = sp["edge_receptor"][keep]
    return sp, I_ext


def _build_m_d_swap_spec(sp_base: dict[str, Any], swap_kind: str) -> dict[str, Any]:
    """Isolated M <-> D swaps on N2_Macaque_CampagnolaTau."""
    if swap_kind == "kinetics":
        return build_natural_column_spec(
            n_total=N_DEFAULT,
            density_mode="chen2023",
            tau_pv_by_layer={"S": 4.0, "M": 8.0, "D": 4.0},
            vip_to_sst_scale=1.0,
            seed=1,
        )
    sp = copy.deepcopy(sp_base)
    if swap_kind == "density":
        # Swap M and D layer neuron counts while keeping S unchanged
        # Re-seed with swapped M/D layer shares in Chen 2023
        sp_sw = build_natural_column_spec(
            n_total=N_DEFAULT,
            density_mode="chen2023",
            tau_pv_by_layer={"S": 4.0, "M": 4.0, "D": 8.0},
            vip_to_sst_scale=1.0,
            seed=1,
        )
        # Swap M_* and D_* receptor/weight roles by swapping neuron_layer labels M <-> D for connectivity
        # Equivalent clean way: swap M and D PV/SST fractions directly
        rng = np.random.default_rng(1)
        m_pv, m_sst = sp_sw["counts"]["M_PV"], sp_sw["counts"]["M_SST"]
        d_pv, d_sst = sp_sw["counts"]["D_PV"], sp_sw["counts"]["D_SST"]
        # Rebuild with M_PV/M_SST <-> D_PV/D_SST ratio swapped cleanly
        # Note: swap M_PV/D_PV via silencing excess or scaling outgoing PV/SST weights by ratio
        # Exact density swap: scale M_PV->* by d_pv/m_pv, D_PV->* by m_pv/d_pv, M_SST->* by d_sst/m_sst, D_SST->* by m_sst/d_sst
        pre_l = np.array([sp["neuron_layer"][i] for i in sp["edge_pre"]])
        pre_c = np.array([sp["neuron_ctype"][i] for i in sp["edge_pre"]])
        w = sp["edge_weight_nS"].copy()
        w[(pre_l == "M") & (pre_c == "PV")] *= float(d_pv) / max(1.0, float(m_pv))
        w[(pre_l == "D") & (pre_c == "PV")] *= float(m_pv) / max(1.0, float(d_pv))
        w[(pre_l == "M") & (pre_c == "SST")] *= float(d_sst) / max(1.0, float(m_sst))
        w[(pre_l == "D") & (pre_c == "SST")] *= float(m_sst) / max(1.0, float(d_sst))
        sp["edge_weight_nS"] = w
        return sp
    if swap_kind == "connectivity":
        # Swap M and D local E->E / E->I / I->E probability modulation (Allen M <-> D)
        pre_l = np.array([sp["neuron_layer"][i] for i in sp["edge_pre"]])
        post_l = np.array([sp["neuron_layer"][i] for i in sp["edge_post"]])
        pre_c = np.array([sp["neuron_ctype"][i] for i in sp["edge_pre"]])
        post_c = np.array([sp["neuron_ctype"][i] for i in sp["edge_post"]])
        em_probs = em._allen_collapse_probs(include_vip=True)
        w = sp["edge_weight_nS"].copy()
        for ct1 in ("E", "PV", "SST"):
            for ct2 in ("E", "PV", "SST"):
                pm = float(em_probs.get(("M", ct1, "M", ct2), 0.0))
                pd = float(em_probs.get(("D", ct1, "D", ct2), 0.0))
                if pm > 0 and pd > 0:
                    w[(pre_l == "M") & (post_l == "M") & (pre_c == ct1) & (post_c == ct2)] *= (pd / pm)
                    w[(pre_l == "D") & (post_l == "D") & (pre_c == ct1) & (post_c == ct2)] *= (pm / pd)
        sp["edge_weight_nS"] = w
        return sp
    raise ValueError(swap_kind)


def main() -> None:
    parser = argparse.ArgumentParser(description="P4 Natural Emergent Spectrolaminar Motif")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke test on N0..N4")
    args = parser.parse_args()

    t0 = time.time()
    seeds = [SEEDS_DEV[0]] if args.smoke else SEEDS_DEV

    # Uniform realistic cable operator (equal layer weights, physiological rm=20 kOhm*cm^2)
    K_pop, K_ref_gt, K_ref_pia, max_kcl = _build_12ch_cable_operator_offprobe(
        rm_by_layer={"S": 20.0, "M": 20.0, "D": 20.0},
        layer_weights={"S": 1.0, "M": 1.0, "D": 1.0},
        n_cells=50,
        seed=20261215,
    )

    arms_cfg = {
        "N0_Macaque_Natural_UnifTau": dict(density_mode="chen2023", tau_pv_by_layer={"S": 8.0, "M": 8.0, "D": 8.0}, vip_to_sst_scale=1.0),
        "N1_Macaque_VIP_Ablated": dict(density_mode="chen2023", tau_pv_by_layer={"S": 8.0, "M": 8.0, "D": 8.0}, vip_to_sst_scale=0.0),
        "N2_Macaque_CampagnolaTau": dict(density_mode="chen2023", tau_pv_by_layer={"S": 4.0, "M": 4.0, "D": 8.0}, vip_to_sst_scale=1.0),
        "N3_ShuffledDensity_Null": dict(density_mode="shuffled_uniform", tau_pv_by_layer={"S": 8.0, "M": 8.0, "D": 8.0}, vip_to_sst_scale=1.0),
        "N4_T1_RhoBridge_N5000": dict(density_mode="t1_rho", tau_pv_by_layer={"S": 8.0, "M": 8.0, "D": 8.0}, vip_to_sst_scale=1.0),
    }

    arms_out: dict[str, Any] = {}
    specs_by_name: dict[str, dict[str, Any]] = {}
    for name, cfg in arms_cfg.items():
        t_a = time.time()
        sp = build_natural_column_spec(n_total=N_DEFAULT, seed=1, **cfg)
        specs_by_name[name] = sp
        res = _run_condition(
            sp, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
            alpha_eph=1.0, record_raster_seed0=(name in ("N0_Macaque_Natural_UnifTau", "N2_Macaque_CampagnolaTau", "N4_T1_RhoBridge_N5000")),
        )
        res["wall_s"] = round(time.time() - t_a, 2)
        arms_out[name] = res
        print(
            f"[{name}] wall={res['wall_s']:.1f}s | "
            f"E=({res['rates_hz']['S_E']['mean']:.2f}, {res['rates_hz']['M_E']['mean']:.2f}, {res['rates_hz']['D_E']['mean']:.2f}) Hz | "
            f"RWS: r_ab={res['rws_summary']['r_ab']['mean']:+.3f}, r_gm50={res['rws_summary']['r_gm50']['mean']:+.3f}, "
            f"M={res['rws_summary']['M_slope']['mean']:+.3f}, SSIM={res['rws_summary']['ssim_100']['mean']:+.3f} | "
            f"LFP_pia(-0.70): r_ab={res['lfp_summary']['pia_m0.70']['r_ab']['mean']:+.3f}, "
            f"r_gm40={res['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}, SSIM={res['lfp_summary']['pia_m0.70']['ssim_100']['mean']:+.3f}",
            flush=True,
        )

    if args.smoke:
        print(f"SMOKE_DONE in {time.time() - t0:.1f}s | kirchhoff_max_err={max_kcl:.3e}")
        return

    # Primary macaque circuit: N2_Macaque_CampagnolaTau (all 3 E rates >= 1.1 Hz, measured Campagnola tau_PV)
    sp_n2 = _assign_orientation_and_tuning(copy.deepcopy(specs_by_name["N2_Macaque_CampagnolaTau"]), like_to_like=False, rec_balance=False)
    bank = build_lgn_filter_bank(dt_ms=1.0)
    W_tc_n2 = _build_tuned_w_tc(bank, sp_n2)

    def _mask_sst(st_arr: np.ndarray) -> np.ndarray:
        out_s = st_arr.copy()
        out_s[:, ~sp_n2["ext_active_mask"]] = 0.0
        return out_s

    stims_g0 = [_mask_sst(_build_lgn_cortical_drive(bank, sp_n2, duration_ms=5000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=3000 + s)[0]) for s in seeds]
    stims_g45 = [_mask_sst(_build_lgn_cortical_drive(bank, sp_n2, duration_ms=5000.0, theta_deg=45.0, contrast=0.8, tf_hz=2.0, seed=3100 + s)[0]) for s in seeds]
    stims_nat_sc = [_mask_sst(_build_natural_stimulus_drive(bank, W_tc_n2, duration_ms=5000.0, mode="natural_scene_static", seed=3200 + s)) for s in seeds]
    stims_nat_mv = [_mask_sst(_build_natural_stimulus_drive(bank, W_tc_n2, duration_ms=5000.0, mode="natural_movie_dynamic", seed=3300 + s)) for s in seeds]

    # Part 2: Herrera Fig. 1-2 Stimulus Invariance on N2
    part2_stimuli: dict[str, Any] = {"spontaneous": arms_out["N2_Macaque_CampagnolaTau"]}
    for sname, st_list in (("grating_0deg", stims_g0), ("grating_45deg", stims_g45), ("natural_scene_drift", stims_nat_sc), ("natural_movie_1f", stims_nat_mv)):
        t_s = time.time()
        res_s = _run_condition(sp_n2, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, alpha_eph=1.0, lgn_stim_list=st_list, record_raster_seed0=(sname != "grating_45deg"))
        res_s["wall_s"] = round(time.time() - t_s, 2)
        part2_stimuli[sname] = res_s
        print(f"[Part2 {sname}] wall={res_s['wall_s']:.1f}s | RWS M={res_s['rws_summary']['M_slope']['mean']:+.3f} | LFP_pia r_ab={res_s['lfp_summary']['pia_m0.70']['r_ab']['mean']:+.3f}, r_gm40={res_s['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}", flush=True)

    g0_rws_vec = np.asarray(part2_stimuli["grating_0deg"]["rws_sl_map_mean"], dtype=np.float64).ravel()
    part2_invariance = {k: _pearson(g0_rws_vec, np.asarray(v["rws_sl_map_mean"], dtype=np.float64).ravel()) for k, v in part2_stimuli.items()}

    # Part 3: Herrera Fig. 3-4 Causal Interneuron Silencing under grating_0deg
    part3_silencing: dict[str, Any] = {}
    sil_targets = []
    for frac in (0.25, 0.50, 0.75, 1.00):
        sl = sp_n2["pop_slices"]["M_PV"]
        n_sil = max(1, int(round(frac * (sl.stop - sl.start))))
        sil_targets.append((f"silence_M_PV_{int(round(frac * 100))}pct", np.arange(sl.start, sl.start + n_sil, dtype=np.int32)))
    for pn in ("S_PV", "S_VIP", "D_SST", "D_PV"):
        sl = sp_n2["pop_slices"][pn]
        sil_targets.append((f"silence_{pn}_100pct", np.arange(sl.start, sl.stop, dtype=np.int32)))

    base_g0 = part2_stimuli["grating_0deg"]
    for cname, idx_sil in sil_targets:
        t_c = time.time()
        sp_sil, i_ext_sil = _apply_silencing_p4(sp_n2, idx_sil)
        res_c = _run_condition(sp_sil, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, alpha_eph=1.0, I_ext0=i_ext_sil, lgn_stim_list=stims_g0)
        res_c["wall_s"] = round(time.time() - t_c, 2)
        res_c["ratios_vs_grating0"] = {
            "M_gm40": float(res_c["gm_pow"]["M"]["mean"] / max(base_g0["gm_pow"]["M"]["mean"], 1e-30)),
            "M_gm50": float(res_c["gm50_pow"]["M"]["mean"] / max(base_g0["gm50_pow"]["M"]["mean"], 1e-30)),
            "S_gm40": float(res_c["gm_pow"]["S"]["mean"] / max(base_g0["gm_pow"]["S"]["mean"], 1e-30)),
            "S_gm50": float(res_c["gm50_pow"]["S"]["mean"] / max(base_g0["gm50_pow"]["S"]["mean"], 1e-30)),
            "D_ab": float(res_c["ab_pow"]["D"]["mean"] / max(base_g0["ab_pow"]["D"]["mean"], 1e-30)),
        }
        part3_silencing[cname] = res_c
        print(f"[Part3 {cname}] wall={res_c['wall_s']:.1f}s | M_gm50_ratio={res_c['ratios_vs_grating0']['M_gm50']:.3f} | S_gm50_ratio={res_c['ratios_vs_grating0']['S_gm50']:.3f} | D_ab_ratio={res_c['ratios_vs_grating0']['D_ab']:.3f}", flush=True)

    # Part 4: Herrera Fig. 5 Isolated M <-> D Swaps under grating_0deg
    part4_swaps: dict[str, Any] = {}
    for skind in ("density", "connectivity", "kinetics"):
        t_w = time.time()
        sp_sw = _build_m_d_swap_spec(sp_n2, skind)
        res_w = _run_condition(sp_sw, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, alpha_eph=1.0, lgn_stim_list=stims_g0)
        res_w["wall_s"] = round(time.time() - t_w, 2)
        part4_swaps[f"swap_M_D_{skind}"] = res_w
        print(f"[Part4 swap_M_D_{skind}] wall={res_w['wall_s']:.1f}s | RWS M={res_w['rws_summary']['M_slope']['mean']:+.3f} | LFP_pia r_gm40={res_w['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}", flush=True)

    # Swap M <-> D drive (swap M and D LGN stimulus magnitudes)
    t_w = time.time()
    m_idx = np.concatenate([np.arange(sp_n2["pop_slices"][f"M_{ct}"].start, sp_n2["pop_slices"][f"M_{ct}"].stop) for ct in ("E", "PV", "VIP")])
    d_idx = np.concatenate([np.arange(sp_n2["pop_slices"][f"D_{ct}"].start, sp_n2["pop_slices"][f"D_{ct}"].stop) for ct in ("E", "PV", "VIP")])
    stims_sw_drive = []
    for st in stims_g0:
        st_d = st.copy()
        m_mean = np.mean(st[:, m_idx], axis=1, keepdims=True)
        d_mean = np.mean(st[:, d_idx], axis=1, keepdims=True)
        st_d[:, m_idx] = st[:, m_idx] * (d_mean / np.maximum(m_mean, 1e-6))
        st_d[:, d_idx] = st[:, d_idx] * (m_mean / np.maximum(d_mean, 1e-6))
        stims_sw_drive.append(st_d)
    res_wd = _run_condition(sp_n2, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, alpha_eph=1.0, lgn_stim_list=stims_sw_drive)
    res_wd["wall_s"] = round(time.time() - t_w, 2)
    part4_swaps["swap_M_D_drive"] = res_wd
    print(f"[Part4 swap_M_D_drive] wall={res_wd['wall_s']:.1f}s | RWS M={res_wd['rws_summary']['M_slope']['mean']:+.3f}", flush=True)

    # Part 5: Graded Endogenous Ephaptic Sweep + W_Int_1200ms_randPhi F1 Decoding
    part5_ephaptic: dict[str, Any] = {}
    lam_n2 = np.zeros(sp_n2["n_total"], dtype=np.float64)
    lam_n2[sp_n2["ext_active_mask"]] = float(sp_n2["ext_rate_hz_base"]) * (0.2 / 1000.0)
    for a_eph in (0.0, 1.0, 5.0, 20.0):
        t_e = time.time()
        res_e = base_g0 if a_eph == 1.0 else _run_condition(sp_n2, seeds, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia, alpha_eph=a_eph, lgn_stim_list=stims_g0)
        f1 = _eval_w_int_1200_f1_decoding(sp_n2, lam_n2, bank, W_tc_n2, alpha_eph=a_eph, n_per_class=8)
        part5_ephaptic[f"alpha_{a_eph:g}"] = {
            "alpha_eph": float(a_eph),
            "dV_eph_rms_mV": res_e["dV_eph_rms_mV"],
            "rws_M_slope": res_e["rws_summary"]["M_slope"],
            "lfp_pia_r_ab": res_e["lfp_summary"]["pia_m0.70"]["r_ab"],
            "lfp_pia_r_gm40": res_e["lfp_summary"]["pia_m0.70"]["r_gm40"],
            "f1_decoding": f1,
            "wall_s": round(time.time() - t_e, 2),
        }
        print(f"[Part5 alpha={a_eph:g}] dV_rms={res_e['dV_eph_rms_mV']['mean']:.4f} mV | F1 d'={f1['d_prime']:.3f}, acc={f1['accuracy']:.3f}", flush=True)

    payload = {
        "schema_version": "lansa_p4_natural_emergent_motif_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "kirchhoff_max_err": float(max_kcl),
        "n_total": N_DEFAULT,
        "seeds": seeds,
        "primary_circuit": "N2_Macaque_CampagnolaTau",
        "freqs_hz": FREQS.tolist(),
        "channels_mm": CHANNELS.tolist(),
        "part1_natural_emergence_arms": arms_out,
        "part2_herrera_stimuli": part2_stimuli,
        "part2_stimulus_invariance_r": part2_invariance,
        "part3_herrera_silencing": part3_silencing,
        "part4_herrera_m_to_d_swaps": part4_swaps,
        "part5_ephaptic_and_decoding": part5_ephaptic,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['runtime_s']}s")


if __name__ == "__main__":
    main()
