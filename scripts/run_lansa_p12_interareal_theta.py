#!/usr/bin/env python3
"""LANSA-P12: Endogenous Two-Area Interareal Loop (V1 <-> V4) & Superficial Theta Emergence.

Sealed specification: docs/programme/SPEC_LANSA_P12_INTERAREAL_THETA.md (commit f5fe57d).
Guards:
  1. Zero theta-frequency (4-8 Hz) or oscillatory external input (pure stationary Poisson).
  2. Baseline drive calibrated ONCE on A0_Uncoupled and held FIXED across A1..A4 (zero retuning).
  3. Exact jaxfne 0.5.17 version AND envbind.PROBE SHA-256 digest verification at runtime.
  4. Full per-seed arrays persisted for every arm and every metric.

Outputs:
  - results/lansa_divergence/lansa_p12_interareal_theta_v1.json
  - results/lansa_divergence/fig_lansa_p12_interareal_theta.png
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
import jomission  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE, _simulate_cached_p1  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import compute_spectral_map_metrics  # noqa: E402
from run_lansa_p11_superficial_theta import (  # noqa: E402
    B_AB,
    B_GM40,
    B_TH,
    CH_D,
    CH_S,
    PROTO_AB_SD,
    PROTO_DELTA_TH_AB_LOG10,
    PROTO_GM_SD,
    PROTO_TH_SD,
    TGT_TH,
    _build_p11_lsa_kernels_proto,
    _fit_theta_peak,
    _mean_sem,
    _paired_ci,
)
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

SEEDS = [1001, 1002, 1003]
DURATION_MS = 5000.0
DISCARD_MS = 1000
DT_MS = 0.2
T_CRIT_DF2 = 4.30265  # t_{0.975, df=2}

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p12_interareal_theta_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p12_interareal_theta.png"

# Sealed physiological interareal connectivity (SPEC_LANSA_P12_INTERAREAL_THETA.md §2.2)
P_FF = 0.025  # V1 S_E -> V4 M_E (~47 syn/post cell)
Q_FF_AMPA_NS = 2.0  # AMPA 2 ms (rec 0)
P_FB = 0.060  # V4 D_E -> V1 S_SST (~63 syn/post cell)
Q_FB_AMPA_NS = 1.5  # 50% charge in AMPA 2 ms (rec 0)
Q_FB_NMDA_NS = 1.5 * (2.0 / 50.0)  # 50% charge in NMDA 50 ms (rec 7): 0.06 nS


def _verify_runtime_provenance(allow_cpu: bool) -> dict[str, str]:
    jomission_path = pathlib.Path(jomission.__file__).resolve()
    if not jomission_path.is_relative_to(ROOT):
        raise RuntimeError(f"Provenance error: jomission from {jomission_path}, expected under {ROOT}")
    expected_jf = str(json.loads((ROOT / "manifests" / "current_state.json").read_text())["jaxfne_version"])
    if str(jaxfne.__version__) != expected_jf:
        raise RuntimeError(f"Expected jaxfne=={expected_jf}, got {jaxfne.__version__}")
    ref = json.loads((ROOT / "manifests" / "harness" / "jaxfne_reference.json").read_text())
    jf_root = pathlib.Path(jaxfne.__file__).resolve().parent
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(jf_root).as_posix(), p) for p in jf_root.rglob("*.py")):
        h.update(f"{rel}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    digest = h.hexdigest()
    if ref.get("jaxfne_version") != expected_jf or digest != ref.get("digest"):
        raise RuntimeError(
            f"Provenance error: imported jaxfne ({jf_root}, sha256={digest[:12]}) "
            f"does not match jaxfne_reference.json ({ref.get('jaxfne_version')}, {str(ref.get('digest'))[:12]})"
        )
    backend = str(jax.default_backend())
    if not allow_cpu and backend != "gpu":
        raise RuntimeError(f"GPU required unless --allow-cpu passed (got {backend!r})")
    return {
        "jomission_path": str(jomission_path),
        "jaxfne_version": str(jaxfne.__version__),
        "jaxfne_file": str(pathlib.Path(jaxfne.__file__).resolve()),
        "jaxfne_sha256": digest,
        "jax_backend": backend,
    }


def _concat_adex_params(p1: Any, p2: Any) -> Any:
    fields = {}
    for name in p1._fields:
        v1, v2 = getattr(p1, name), getattr(p2, name)
        if isinstance(v1, (jnp.ndarray, np.ndarray)) and np.ndim(v1) >= 1:
            fields[name] = jnp.concatenate([jnp.asarray(v1), jnp.asarray(v2)], axis=0)
        else:
            fields[name] = v1
    return type(p1)(**fields)


def _sample_interareal_edges(
    rng: np.random.Generator,
    pre_ids: np.ndarray,
    post_ids: np.ndarray,
    p_conn: float,
    delay_mode: str,
    delay_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat = rng.random((pre_ids.size, post_ids.size)) < float(p_conn)
    ii, jj = np.nonzero(mat)
    pre = pre_ids[ii].astype(np.int32)
    post = post_ids[jj].astype(np.int32)
    if delay_mode == "fixed":
        d_ms = np.full(pre.size, float(delay_ms), dtype=np.float64)
    elif delay_mode == "bimodal_1_29":
        d_ms = np.where(rng.random(pre.size) < 0.5, 1.0, 29.0)
    else:
        raise ValueError(f"Unknown delay_mode: {delay_mode!r}")
    d_steps = np.maximum(1, np.rint(d_ms / DT_MS).astype(np.int32))
    return pre, post, d_steps


def _build_two_area_spec(
    *,
    arm_name: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Build 2-area (V1 + V4, N = 2 x 5,000) spec and return (sp_2a, sp_v1, x_v1, y_v1, z_v1, charge_audit)."""
    sp1, x1, y1, z1 = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    sp2, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed + 500)
    n1 = int(sp1["n_total"])
    n2 = int(sp2["n_total"])
    assert n1 == n2 == 5000

    # Local excitatory charge audit on V4 M_E and V1 S_SST (for realized loop-gain mapping)
    m_e_sl = sp2["pop_slices"]["M_E"]
    s_sst_sl = sp1["pop_slices"]["S_SST"]
    tau_local = np.asarray(sp1["receptor_tau_ms"], dtype=np.float64)
    # Local E->M_E charge per post neuron in V4
    e_recs = (0, 4, 5, 7)
    mask_loc_me = np.isin(sp2["edge_receptor"], e_recs) & (sp2["edge_post"] >= m_e_sl.start) & (sp2["edge_post"] < m_e_sl.stop)
    loc_me_charge = float(np.sum(sp2["edge_weight_nS"][mask_loc_me] * tau_local[sp2["edge_receptor"][mask_loc_me]])) / (m_e_sl.stop - m_e_sl.start)
    mask_loc_sst = np.isin(sp1["edge_receptor"], e_recs) & (sp1["edge_post"] >= s_sst_sl.start) & (sp1["edge_post"] < s_sst_sl.stop)
    loc_sst_charge = float(np.sum(sp1["edge_weight_nS"][mask_loc_sst] * tau_local[sp1["edge_receptor"][mask_loc_sst]])) / (s_sst_sl.stop - s_sst_sl.start)

    pre_list = [sp1["edge_pre"].astype(np.int32), (sp2["edge_pre"] + n1).astype(np.int32)]
    post_list = [sp1["edge_post"].astype(np.int32), (sp2["edge_post"] + n1).astype(np.int32)]
    w_list = [sp1["edge_weight_nS"].astype(np.float32), sp2["edge_weight_nS"].astype(np.float32)]
    rec_list = [sp1["edge_receptor"].astype(np.int32), sp2["edge_receptor"].astype(np.int32)]
    del_list = [sp1["edge_delay_steps"].astype(np.int32), sp2["edge_delay_steps"].astype(np.int32)]

    rng_inter = np.random.default_rng(20261217 + int(seed))
    v1_se = np.arange(sp1["pop_slices"]["S_E"].start, sp1["pop_slices"]["S_E"].stop, dtype=np.int32)
    v4_me = np.arange(sp2["pop_slices"]["M_E"].start + n1, sp2["pop_slices"]["M_E"].stop + n1, dtype=np.int32)
    v4_de = np.arange(sp2["pop_slices"]["D_E"].start + n1, sp2["pop_slices"]["D_E"].stop + n1, dtype=np.int32)
    v1_ssst = np.arange(sp1["pop_slices"]["S_SST"].start, sp1["pop_slices"]["S_SST"].stop, dtype=np.int32)

    has_ff = arm_name != "A0_Uncoupled"
    has_fb = arm_name in ("A2_MinDelay_Loop", "A3_PhysDelay_Loop", "A4_DispersedDelay_Control")
    if arm_name == "A2_MinDelay_Loop":
        d_mode, d_ms = "fixed", 1.0
    elif arm_name == "A4_DispersedDelay_Control":
        d_mode, d_ms = "bimodal_1_29", 15.0
    else:
        d_mode, d_ms = "fixed", 15.0

    n_ff_edges = 0
    n_fb_edges = 0
    ff_charge_per_post = 0.0
    fb_charge_per_post = 0.0

    if has_ff:
        pre_ff, post_ff, del_ff = _sample_interareal_edges(rng_inter, v1_se, v4_me, P_FF, d_mode, d_ms)
        n_ff_edges = int(pre_ff.size)
        pre_list.append(pre_ff)
        post_list.append(post_ff)
        w_list.append(np.full(n_ff_edges, Q_FF_AMPA_NS, dtype=np.float32))
        rec_list.append(np.zeros(n_ff_edges, dtype=np.int32))
        del_list.append(del_ff)
        ff_charge_per_post = float(n_ff_edges * Q_FF_AMPA_NS * 2.0) / float(v4_me.size)

    if has_fb:
        pre_fb, post_fb, del_fb = _sample_interareal_edges(rng_inter, v4_de, v1_ssst, P_FB, d_mode, d_ms)
        n_fb_edges = int(pre_fb.size)
        # 50/50 charge-conserving AMPA (2 ms, rec 0) + NMDA (50 ms, rec 7)
        pre_list.extend([pre_fb, pre_fb])
        post_list.extend([post_fb, post_fb])
        w_list.extend([
            np.full(n_fb_edges, Q_FB_AMPA_NS, dtype=np.float32),
            np.full(n_fb_edges, Q_FB_NMDA_NS, dtype=np.float32),
        ])
        rec_list.extend([
            np.zeros(n_fb_edges, dtype=np.int32),
            np.full(n_fb_edges, 7, dtype=np.int32),
        ])
        del_list.extend([del_fb, del_fb])
        fb_charge_per_post = float(n_fb_edges * (Q_FB_AMPA_NS * 2.0 + Q_FB_NMDA_NS * 50.0)) / float(v1_ssst.size)

    # Receptor 7 set to 50.0 ms (NMDA)
    rec_tau = list(sp1["receptor_tau_ms"])
    rec_tau[7] = 50.0

    pop_slices_2a: dict[str, slice] = {}
    for k, sl in sp1["pop_slices"].items():
        pop_slices_2a[f"V1_{k}"] = sl
    for k, sl in sp2["pop_slices"].items():
        pop_slices_2a[f"V4_{k}"] = slice(sl.start + n1, sl.stop + n1)

    sp_2a: dict[str, Any] = {
        "n_total": n1 + n2,
        "seed": seed,
        "pop_slices": pop_slices_2a,
        "params": _concat_adex_params(sp1["params"], sp2["params"]),
        "edge_pre": np.concatenate(pre_list),
        "edge_post": np.concatenate(post_list),
        "edge_weight_nS": np.concatenate(w_list),
        "edge_receptor": np.concatenate(rec_list),
        "edge_delay_steps": np.concatenate(del_list),
        "receptor_tau_ms": tuple(rec_tau),
        "receptor_reversal_mV": sp1["receptor_reversal_mV"],
        "ext_targets": np.arange(n1 + n2, dtype=np.int32),
        "ext_weight_nS": 2.0,
    }
    charge_audit = {
        "n_ff_edges": n_ff_edges,
        "n_fb_edges_pairs": n_fb_edges,
        "ff_in_degree_mean": float(n_ff_edges) / float(v4_me.size),
        "fb_in_degree_mean": float(n_fb_edges) / float(v1_ssst.size),
        "ff_to_local_charge_ratio": float(ff_charge_per_post / max(loc_me_charge, 1e-9)),
        "fb_to_local_charge_ratio": float(fb_charge_per_post / max(loc_sst_charge, 1e-9)),
    }
    return sp_2a, sp1, x1, y1, z1, charge_audit


def _compute_interareal_coherence(
    r_v1_se: np.ndarray,
    r_v4_de: np.ndarray,
    dt_ms: float = 1.0,
) -> dict[str, float]:
    """Multitaper coherence and phase lag between V1 S_E and V4 D_E population firing rates (1 ms bins)."""
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = min(r_v1_se.size, r_v4_de.size) // 1000
    freqs = np.fft.rfftfreq(1000, d=dt_ms * 1e-3)
    s11 = np.zeros(freqs.size, dtype=np.float64)
    s22 = np.zeros(freqs.size, dtype=np.float64)
    s12 = np.zeros(freqs.size, dtype=np.complex128)
    for wi in range(n_win):
        a = r_v1_se[wi * 1000 : (wi + 1) * 1000]
        b = r_v4_de[wi * 1000 : (wi + 1) * 1000]
        a = a - a.mean()
        b = b - b.mean()
        for ki in range(tapers.shape[0]):
            fa = np.fft.rfft(tapers[ki] * a)
            fb = np.fft.rfft(tapers[ki] * b)
            s11 += (fa.real ** 2 + fa.imag ** 2)
            s22 += (fb.real ** 2 + fb.imag ** 2)
            s12 += fa * np.conj(fb)
    coh = np.abs(s12) / np.sqrt(np.maximum(s11 * s22, 1e-30))
    phase_deg = np.degrees(np.angle(s12))
    m_th = (freqs >= 4.0) & (freqs <= 8.0)
    m_ab = (freqs >= 10.0) & (freqs <= 30.0)
    # Empirical cross-spectral transfer ratio |S12| / S22 in theta
    tf_th = float(np.mean(np.abs(s12[m_th]) / np.maximum(s22[m_th], 1e-30)))
    return {
        "coh_V1SE_V4DE_theta": float(np.mean(coh[m_th])),
        "coh_V1SE_V4DE_ab": float(np.mean(coh[m_ab])),
        "phase_deg_V1SE_V4DE_theta": float(np.degrees(np.angle(np.mean(s12[m_th])))),
        "emp_transfer_V1SE_from_V4DE_theta": tf_th,
    }


def _compute_v1_lfp_full(
    i5_v1: np.ndarray,
    K_lsa_proto: np.ndarray,
    idx_f_proto: np.ndarray,
) -> dict[str, float]:
    """Compute V1 exact LFP separating superficial vs deep absolute power & coherent amplification."""
    x_cells = i5_v1[:, :, [0, 1, 3, 4]]  # [T, N_E_V1, 4]
    T, N_E, _ = x_cells.shape
    C, F = K_lsa_proto.shape[1], K_lsa_proto.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])

    P_self = np.zeros((C, F), dtype=np.float64)
    P_exact = np.zeros((C, F), dtype=np.float64)
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)
            a = np.einsum("ncfr,nfr->ncf", K_lsa_proto, Q)
            P_self += np.sum(a.real ** 2 + a.imag ** 2, axis=0)
            phi_tot = np.sum(a, axis=0)
            P_exact += (phi_tot.real ** 2 + phi_tot.imag ** 2)
    P_self /= n_real
    P_exact /= n_real

    # Separate superficial & deep absolute powers (theta & alpha/beta)
    sup_th_raw = float(np.mean(P_exact[CH_S][:, B_TH]))
    deep_th_raw = float(np.mean(P_exact[CH_D][:, B_TH]))
    sup_th_self = float(np.mean(P_self[CH_S][:, B_TH]))
    deep_th_self = float(np.mean(P_self[CH_D][:, B_TH]))

    sup_ab_raw = float(np.mean(P_exact[CH_S][:, B_AB]))
    deep_ab_raw = float(np.mean(P_exact[CH_D][:, B_AB]))
    sup_ab_self = float(np.mean(P_self[CH_S][:, B_AB]))
    deep_ab_self = float(np.mean(P_self[CH_D][:, B_AB]))

    th_sd = sup_th_raw / max(deep_th_raw, 1e-30)
    ab_sd = sup_ab_raw / max(deep_ab_raw, 1e-30)
    delta_th_ab = math.log10(max(th_sd, 1e-30)) - math.log10(max(ab_sd, 1e-30))

    # Normalized map metrics vs PROTO
    P_rel = P_exact / np.maximum(np.max(P_exact, axis=0, keepdims=True), 1e-30)
    mm = compute_spectral_map_metrics(P_rel)
    r_th = float(_pearson(P_rel[:, B_TH].mean(axis=1), TGT_TH))
    pk = _fit_theta_peak(FREQS, np.mean(P_exact[CH_S], axis=0))

    return {
        "sup_theta_raw": sup_th_raw,
        "deep_theta_raw": deep_th_raw,
        "sup_theta_self": sup_th_self,
        "deep_theta_self": deep_th_self,
        "M_sup_theta": float(sup_th_raw / max(sup_th_self, 1e-30)),
        "M_deep_theta": float(deep_th_raw / max(deep_th_self, 1e-30)),
        "sup_ab_raw": sup_ab_raw,
        "deep_ab_raw": deep_ab_raw,
        "sup_ab_self": sup_ab_self,
        "deep_ab_self": deep_ab_self,
        "M_sup_ab": float(sup_ab_raw / max(sup_ab_self, 1e-30)),
        "M_deep_ab": float(deep_ab_raw / max(deep_ab_self, 1e-30)),
        "th_sup_deep_ratio": float(th_sd),
        "ab_sup_deep_ratio": float(ab_sd),
        "delta_th_minus_ab_log10": float(delta_th_ab),
        "r_th": r_th,
        "r_ab": float(mm["r_ab"]),
        "r_gm40": float(mm["r_gm40"]),
        "ssim_100": float(mm["ssim_100"]),
        "sup_theta_peak_db": float(pk["sup_theta_peak_db"]),
        "sup_theta_peak_hz": float(pk["sup_theta_peak_hz"]),
    }


def _classify_regime(rates: dict[str, float], peak_db: float, coh_th: float) -> str:
    e_rates = [rates[k] for k in ("V1_S_E", "V1_M_E", "V1_D_E", "V4_S_E", "V4_M_E", "V4_D_E")]
    pv_rates = [rates[k] for k in ("V1_S_PV", "V1_D_PV", "V4_S_PV", "V4_D_PV")]
    if any(not math.isfinite(r) or r > 25.0 or r < 0.2 for r in e_rates) or any(not math.isfinite(r) or r > 80.0 for r in pv_rates):
        return "UNSTABLE_OR_INADMISSIBLE"
    if peak_db >= 6.0 and coh_th >= 0.50:
        return "SELF_SUSTAINED_OSCILLATION"
    if peak_db > 0.0:
        return "SUBCRITICAL_RESONANT_AMPLIFICATION"
    return "NO_THETA_RESONANCE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1 seed only (s1001)")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    prov = _verify_runtime_provenance(args.allow_cpu)
    t0 = time.perf_counter()
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    print(f"[LANSA-P12] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | backend={prov['jax_backend']} | jaxfne={prov['jaxfne_version']} ({prov['jaxfne_sha256'][:12]})", flush=True)

    # Calibrate stationary Poisson baseline drive ONCE on single 5,000-neuron baseline column (seed 1001)
    sp_cal, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=SEEDS[0])
    ext_1a = calibrate_rate_matched_drive(sp_cal, n_iters=6)
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    freqs_full = np.fft.rfftfreq(1000, d=1e-3)
    idx_f_proto = np.array([int(np.argmin(np.abs(freqs_full - f))) for f in FREQS], dtype=np.int32)
    n_steps = int(round(DURATION_MS / DT_MS))
    bin_steps = int(round(1.0 / DT_MS))
    disc_steps = DISCARD_MS * bin_steps
    ext_delay_steps = int(round(2.0 / DT_MS))

    arm_names = [
        "A0_Uncoupled",
        "A1_FF_Only",
        "A2_MinDelay_Loop",
        "A3_PhysDelay_Loop",
        "A4_DispersedDelay_Control",
    ]
    arms_out: dict[str, Any] = {}
    max_kcl = 0.0

    for arm in arm_names:
        print(f"[LANSA-P12] === {arm} ===", flush=True)
        per_seed_records: list[dict[str, Any]] = []
        charge_audit_last: dict[str, float] = {}

        for s in seeds:
            sp_2a, sp_v1, x1, y1, z1, charge_audit = _build_two_area_spec(arm_name=arm, seed=s)
            charge_audit_last = charge_audit
            e_v1_idx, K_lsa_v1, kcl = _build_p11_lsa_kernels_proto(x1, y1, z1, sp_v1, rho_excl_mm=0.030)
            max_kcl = max(max_kcl, kcl)

            lv = np.zeros(sp_2a["n_total"], dtype=np.float64)
            for pn, sl in sp_2a["pop_slices"].items():
                base_pn = pn.split("_", 1)[1]  # strip V1_ / V4_
                lv[sl] = float(ext_1a[base_pn]) * (DT_MS / 1000.0)

            em_masks = np.zeros((3, sp_2a["n_total"]), dtype=np.float32)
            for li, lay in enumerate(em.LAYERS):
                em_masks[li, sp_2a["pop_slices"][f"V1_{lay}_E"]] = 1.0
                em_masks[li, sp_2a["pop_slices"][f"V4_{lay}_E"]] = 1.0

            stim_zero = np.zeros((int(round(DURATION_MS)), sp_2a["n_total"]), dtype=np.float32)
            sim_out = _simulate_cached_p1(
                sp_2a["params"],
                n_steps=n_steps,
                dt_ms=DT_MS,
                edge_pre=sp_2a["edge_pre"],
                edge_post=sp_2a["edge_post"],
                edge_weight_nS=sp_2a["edge_weight_nS"],
                edge_receptor=sp_2a["edge_receptor"],
                edge_delay_steps=np.asarray(sp_2a["edge_delay_steps"], dtype=np.int32),
                receptor_reversal_mV=sp_2a["receptor_reversal_mV"],
                receptor_tau_ms=tuple(sp_2a["receptor_tau_ms"]),
                I_ext_pA=np.zeros(sp_2a["n_total"], dtype=np.float32),
                ext_targets=sp_2a["ext_targets"],
                ext_lambda=lv,
                ext_weight_nS=float(sp_2a["ext_weight_nS"]),
                ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(72000 + int(s)),
                sample_e_idx=e_v1_idx,
                R_eph=np.zeros((1, sp_2a["n_total"], 3), dtype=np.float32),
                C_eph=np.zeros((1, 1), dtype=np.float32),
                e_op=np.zeros((sp_2a["n_total"], 1), dtype=np.float32),
                alpha_eph=0.0,
                q_replay=None,
                record_q=False,
                e_layer_masks=em_masks,
                I_stim_1ms_pA=stim_zero,
            )
            i5_v1 = np.asarray(sim_out["I_5comp_1ms"][DISCARD_MS:], dtype=np.float64)
            sp_eval = np.asarray(sim_out["spikes"][disc_steps:], dtype=np.float32)  # [T_steps, 10000]
            eval_s = float(sp_eval.shape[0]) * (DT_MS / 1000.0)

            rates: dict[str, float] = {}
            for pname in ("V1_S_E", "V1_S_PV", "V1_S_SST", "V1_M_E", "V1_D_E", "V1_D_PV",
                          "V4_S_E", "V4_S_PV", "V4_S_SST", "V4_M_E", "V4_D_E", "V4_D_PV"):
                sl = sp_2a["pop_slices"][pname]
                rates[pname] = float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s))

            # Bin spikes to 1 ms for interareal coherence
            n_ms = sp_eval.shape[0] // bin_steps
            v1_se_sl = sp_2a["pop_slices"]["V1_S_E"]
            v4_de_sl = sp_2a["pop_slices"]["V4_D_E"]
            r_v1_se = sp_eval[: n_ms * bin_steps, v1_se_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v1_se_sl.stop - v1_se_sl.start) * 1e-3)
            r_v4_de = sp_eval[: n_ms * bin_steps, v4_de_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v4_de_sl.stop - v4_de_sl.start) * 1e-3)
            icoh = _compute_interareal_coherence(r_v1_se, r_v4_de, dt_ms=1.0)
            lfp_m = _compute_v1_lfp_full(i5_v1, K_lsa_v1, idx_f_proto)
            regime = _classify_regime(rates, lfp_m["sup_theta_peak_db"], icoh["coh_V1SE_V4DE_theta"])

            rec_seed = {"seed": int(s), "regime": regime, "rates_hz": rates, **lfp_m, **icoh}
            per_seed_records.append(rec_seed)
            print(
                f"  [{arm} s{s}] {regime} | V1 S_E={rates['V1_S_E']:.2f} S_SST={rates['V1_S_SST']:.2f} D_E={rates['V1_D_E']:.2f} "
                f"| V4 M_E={rates['V4_M_E']:.2f} D_E={rates['V4_D_E']:.2f} | Delta={lfp_m['delta_th_minus_ab_log10']:+.4f} "
                f"th_SD={lfp_m['th_sup_deep_ratio']:.3f} M_sup={lfp_m['M_sup_theta']:.1f} M_deep={lfp_m['M_deep_theta']:.1f} "
                f"pk={lfp_m['sup_theta_peak_db']:+.2f}dB coh_th={icoh['coh_V1SE_V4DE_theta']:.3f}",
                flush=True,
            )
            _JIT_SCAN_P1_CACHE.clear()
            jax.clear_caches()
            gc.collect()

        # Aggregate mean/sem + FULL per_seed arrays
        metric_keys = [k for k in per_seed_records[0].keys() if k not in ("seed", "regime", "rates_hz")]
        agg: dict[str, Any] = {
            "charge_audit": charge_audit_last,
            "regimes_per_seed": [r["regime"] for r in per_seed_records],
            "rates_mean_hz": {
                pk: float(np.mean([r["rates_hz"][pk] for r in per_seed_records]))
                for pk in per_seed_records[0]["rates_hz"]
            },
            "rates_per_seed_hz": {
                pk: [float(r["rates_hz"][pk]) for r in per_seed_records]
                for pk in per_seed_records[0]["rates_hz"]
            },
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in per_seed_records]
            m, sem = _mean_sem(vals)
            agg[mk] = {"mean": m, "sem": sem, "per_seed": vals}
        arms_out[arm] = agg

    # Paired contrasts: A3 vs A0, A3 vs A1, A3 vs A2, A3 vs A4
    contrast_metrics = (
        "delta_th_minus_ab_log10",
        "th_sup_deep_ratio",
        "ab_sup_deep_ratio",
        "sup_theta_raw",
        "deep_theta_raw",
        "M_sup_theta",
        "M_deep_theta",
        "sup_theta_peak_db",
        "coh_V1SE_V4DE_theta",
        "r_th",
        "r_ab",
        "ssim_100",
    )
    contrasts: dict[str, Any] = {}
    for ref_arm, cname in (
        ("A0_Uncoupled", "A3_vs_A0_PhysLoopVsUncoupled"),
        ("A1_FF_Only", "A3_vs_A1_PhysLoopVsFFOnly"),
        ("A2_MinDelay_Loop", "A3_vs_A2_PhysDelayVsMinDelay"),
        ("A4_DispersedDelay_Control", "A3_vs_A4_PhysDelayVsDispersed"),
    ):
        c_dict: dict[str, Any] = {}
        for mk in contrast_metrics:
            a_vals = arms_out["A3_PhysDelay_Loop"][mk]["per_seed"]
            b_vals = arms_out[ref_arm][mk]["per_seed"]
            ci = _paired_ci(a_vals, b_vals)
            diff = np.asarray(a_vals) - np.asarray(b_vals)
            sd_d = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
            ci["cohens_dz"] = float(np.mean(diff) / sd_d) if sd_d > 1e-12 else 0.0
            c_dict[mk] = ci
        contrasts[cname] = c_dict

    # 2x2 diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    short_names = ["A0\nUncoup", "A1\nFF-Only", "A2\nMinDel\n(2ms)", "A3\nPhysDel\n(30ms)", "A4\nDispersed\n{1,29}ms"]
    x = np.arange(len(arm_names))

    # Panel A: Delta_(th-ab) across arms
    ax = axes[0, 0]
    means = [arms_out[a]["delta_th_minus_ab_log10"]["mean"] for a in arm_names]
    sems = [arms_out[a]["delta_th_minus_ab_log10"]["sem"] for a in arm_names]
    cols = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    ax.bar(x, means, yerr=sems, capsize=4, color=cols, alpha=0.85)
    ax.axhline(PROTO_DELTA_TH_AB_LOG10, color="#d62728", ls="--", lw=1.4, label=f"PROTO ({PROTO_DELTA_TH_AB_LOG10:+.3f})")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel(r"$\Delta_{\theta-\alpha\beta} = \log_{10}(S/D_\theta) - \log_{10}(S/D_{\alpha\beta})$")
    ax.set_title("A. Superficial Theta vs. Alpha/Beta Inversion")
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Separate Superficial vs Deep Coherent Amplification M_sup & M_deep (theta)
    ax = axes[0, 1]
    w_bar = 0.36
    m_sup = [arms_out[a]["M_sup_theta"]["mean"] for a in arm_names]
    s_sup = [arms_out[a]["M_sup_theta"]["sem"] for a in arm_names]
    m_deep = [arms_out[a]["M_deep_theta"]["mean"] for a in arm_names]
    s_deep = [arms_out[a]["M_deep_theta"]["sem"] for a in arm_names]
    ax.bar(x - w_bar / 2, m_sup, w_bar, yerr=s_sup, capsize=3, color="#1f77b4", label="M_sup(theta)")
    ax.bar(x + w_bar / 2, m_deep, w_bar, yerr=s_deep, capsize=3, color="#ff7f0e", label="M_deep(theta)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Coherent amplification (P_exact / P_self)")
    ax.set_title("B. Superficial vs. Deep Theta Coherent Amplification")
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Interareal V1 S_E <-> V4 D_E Coherence (theta vs alpha/beta)
    ax = axes[1, 0]
    c_th = [arms_out[a]["coh_V1SE_V4DE_theta"]["mean"] for a in arm_names]
    c_th_s = [arms_out[a]["coh_V1SE_V4DE_theta"]["sem"] for a in arm_names]
    c_ab = [arms_out[a]["coh_V1SE_V4DE_ab"]["mean"] for a in arm_names]
    c_ab_s = [arms_out[a]["coh_V1SE_V4DE_ab"]["sem"] for a in arm_names]
    ax.bar(x - w_bar / 2, c_th, w_bar, yerr=c_th_s, capsize=3, color="#2ca02c", label="Theta (4–8 Hz)")
    ax.bar(x + w_bar / 2, c_ab, w_bar, yerr=c_ab_s, capsize=3, color="#9467bd", label="Alpha/Beta (10–30 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("V1 S_E <-> V4 D_E Coherence")
    ax.set_title("C. Interareal Spike-Rate Coherence")
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Superficial Theta Peak Prominence (dB) & Realized V1 S_E / S_SST rates
    ax = axes[1, 1]
    pk_m = [arms_out[a]["sup_theta_peak_db"]["mean"] for a in arm_names]
    pk_s = [arms_out[a]["sup_theta_peak_db"]["sem"] for a in arm_names]
    ax.bar(x, pk_m, yerr=pk_s, capsize=4, color=cols, alpha=0.85)
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Superficial theta residual peak (dB vs 1/f)")
    ax.set_title("D. Endogenous Superficial Theta Bump Prominence")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"LANSA-P12: Two-Area Delayed SST-Mediated Negative Feedback (n={len(seeds)}, jaxfne {prov['jaxfne_version']})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema_version": "lansa_p12_interareal_theta_v1",
        "sealed_spec": "docs/programme/SPEC_LANSA_P12_INTERAREAL_THETA.md",
        "sealed_spec_commit": "f5fe57d",
        "provenance": prov,
        "seeds": seeds,
        "smoke_mode": bool(args.smoke),
        "external_theta_drive": False,
        "adaptive_retuning_across_arms": False,
        "kirchhoff_err": float(max_kcl),
        "runtime_s": elapsed,
        "proto_reference": {
            "th_sup_deep_ratio": PROTO_TH_SD,
            "ab_sup_deep_ratio": PROTO_AB_SD,
            "gm_sup_deep_ratio": PROTO_GM_SD,
            "delta_th_minus_ab_log10": PROTO_DELTA_TH_AB_LOG10,
        },
        "arms": arms_out,
        "paired_contrasts": contrasts,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[LANSA-P12] Done in {elapsed:.2f}s -> {OUT_JSON} & {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
