#!/usr/bin/env python3
"""SCZ-M1 to SCZ-M4: Mechanistic Discrimination of Four Schizophrenia
Interneuron-Dysfunction Hypotheses in the Qualified 5,000-Neuron LANSA Column.

Specification: docs/programme/SPEC_SCZ_M1_M4_DISCRIMINATION.md (sealed on dev).
Execution authority: jaxfne==0.5.17, finite LSA O1_LSA_excl0.030, GPU.

Arms (all homeostatically rate-matched to M0_Healthy spontaneous rates):
  - M0_Healthy:           Reference healthy 5,000-neuron LANSA column.
  - M1_PV_Output_Loss:    g(S_PV -> {S_E, S_PV}) * 0.50 (GAD67 / output deficit).
  - M2_NMDAR_on_PV:       g({S_E, M_E, D_E} -> S_PV) * 0.50 (NMDAR hypofunction on PV).
  - M3_PV_Density_Loss:   50% S_PV silenced (outgoing=0) + alive S_PV outgoing * 2.0
                          (compensated mean conductance; tests structural loss vs efficacy loss).
  - M4_SST_Disinhibition: g(S_SST -> S_E) * 0.50 (dendritic-targeting SST deficit).

Outputs:
  - results/lansa_scz/scz_m1_m4_discrimination_v1.json
  - results/lansa_scz/fig_scz_m1_m4_discrimination.png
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jaxfne  # noqa: E402
import jomission  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from run_lansa_p12_interareal_theta import _verify_runtime_provenance  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics  # noqa: E402
from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import FREQS  # noqa: E402
from run_scz_h0_h3_healthy_gamma import (  # noqa: E402
    DT_MS,
    DURATION_MS,
    FREQS_FINE,
    SEEDS,
    T_CRIT_DF2,
    _build_lsa_kernels_for_freqs,
    _compute_epv_lag_and_coherence,
    _compute_fine_lfp_decomposition,
    _make_nonoscillatory_stim,
    _run_sim,
)

OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m1_m4_discrimination_v1.json"
OUT_FIG = ROOT / "results" / "lansa_scz" / "fig_scz_m1_m4_discrimination.png"

ARMS = [
    "M0_Healthy",
    "M1_PV_Output_Loss",
    "M2_NMDAR_on_PV",
    "M3_PV_Density_Loss",
    "M4_SST_Disinhibition",
]


def _check_provenance(allow_cpu: bool = False) -> dict[str, str]:
    jomission_path = pathlib.Path(jomission.__file__).resolve()
    if not jomission_path.is_relative_to(ROOT):
        raise RuntimeError(f"Provenance error: jomission imported from {jomission_path}")
    expected_jf = str(json.loads((ROOT / "manifests" / "current_state.json").read_text())["jaxfne_version"])
    if str(jaxfne.__version__) != expected_jf:
        raise RuntimeError(f"Provenance error: expected jaxfne=={expected_jf}, got {jaxfne.__version__}")
    ref = json.loads((ROOT / "manifests" / "harness" / "jaxfne_reference.json").read_text())
    jf_root = pathlib.Path(jaxfne.__file__).resolve().parent
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(jf_root).as_posix(), p) for p in jf_root.rglob("*.py")):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    digest = h.hexdigest()
    if digest != ref["digest"]:
        raise RuntimeError(f"Provenance error: envbind digest {digest[:12]} != {ref['digest'][:12]}")
    backend = str(jax.default_backend())
    if backend != "gpu" and not allow_cpu:
        raise RuntimeError(f"Expected GPU backend, got {backend} (pass --allow-cpu to override)")
    return {"jaxfne_version": str(jaxfne.__version__), "envbind_digest": digest, "backend": backend}


def build_scz_arm_spec(sp_base: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply the exact pre-specified M0..M4 perturbation to sp_base."""
    sp = copy.deepcopy(sp_base)
    w = sp["edge_weight_nS"].copy()
    pre = sp["edge_pre"]
    post = sp["edge_post"]
    s_e = sp["pop_slices"]["S_E"]
    s_pv = sp["pop_slices"]["S_PV"]
    s_sst = sp["pop_slices"]["S_SST"]
    m_e = sp["pop_slices"]["M_E"]
    d_e = sp["pop_slices"]["D_E"]

    in_s_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_s_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_s_e_post = (post >= s_e.start) & (post < s_e.stop)
    in_s_sst_pre = (pre >= s_sst.start) & (pre < s_sst.stop)
    in_any_e_pre = (
        ((pre >= s_e.start) & (pre < s_e.stop))
        | ((pre >= m_e.start) & (pre < m_e.stop))
        | ((pre >= d_e.start) & (pre < d_e.stop))
    )

    meta: dict[str, Any] = {"arm": arm, "n_alive_s_pv": int(s_pv.stop - s_pv.start)}
    if arm == "M0_Healthy":
        pass
    elif arm == "M1_PV_Output_Loss":
        mask = in_s_pv_pre & (in_s_e_post | in_s_pv_post)
        w[mask] *= 0.50
        meta["n_edges_modified"] = int(np.sum(mask))
    elif arm == "M2_NMDAR_on_PV":
        mask = in_any_e_pre & in_s_pv_post
        w[mask] *= 0.50
        meta["n_edges_modified"] = int(np.sum(mask))
    elif arm == "M3_PV_Density_Loss":
        mid = s_pv.start + (s_pv.stop - s_pv.start) // 2
        alive_pre = (pre >= s_pv.start) & (pre < mid)
        dead_pre = (pre >= mid) & (pre < s_pv.stop)
        dead_post = (post >= mid) & (post < s_pv.stop)
        # Silence dead half (outgoing=0, incoming=0); double alive outgoing to preserve mean conductance
        w[dead_pre | dead_post] = 0.0
        w[alive_pre] *= 2.0
        # Shrink S_PV slice to alive neurons so dead_pv gets zero external drive and zero spikes
        sp["pop_slices"]["S_PV"] = slice(s_pv.start, mid)
        meta["n_alive_s_pv"] = int(mid - s_pv.start)
        meta["n_silenced_s_pv"] = int(s_pv.stop - mid)
        meta["n_edges_zeroed"] = int(np.sum(dead_pre | dead_post))
        meta["n_edges_doubled"] = int(np.sum(alive_pre))
    elif arm == "M4_SST_Disinhibition":
        mask = in_s_sst_pre & in_s_e_post
        w[mask] *= 0.50
        meta["n_edges_modified"] = int(np.sum(mask))
    else:
        raise ValueError(f"Unknown SCZ arm: {arm!r}")

    sp["edge_weight_nS"] = w
    return sp, meta


def _paired_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = int(d.size)
    mean_d = float(np.mean(d))
    if n < 2:
        return {"mean_diff": mean_d, "sem": 0.0, "ci95_lo": mean_d, "ci95_hi": mean_d, "cohens_dz": 0.0, "n": n}
    sd = float(np.std(d, ddof=1))
    sem = sd / math.sqrt(n)
    t_crit = T_CRIT_DF2 if n == 3 else 1.96
    return {
        "mean_diff": mean_d,
        "sem": sem,
        "ci95_lo": mean_d - t_crit * sem,
        "ci95_hi": mean_d + t_crit * sem,
        "cohens_dz": float(mean_d / sd) if sd > 1e-12 else 0.0,
        "n": n,
    }


def _plot_figure(summary: dict[str, Any], contrasts: dict[str, Any], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=180)
    colors = ["#2b5c8f", "#d94f3d", "#e08b26", "#7a5195", "#3a9a6c"]
    short = ["M0\nHealthy", "M1\nPV Out", "M2\nNMDAR→PV", "M3\nPV Dens", "M4\nSST Out"]
    x = np.arange(len(ARMS))

    # Panel A: StimDC r_gm40 and ssim_100
    ax = axes[0]
    r_m = [summary[a]["StimDC"]["r_gm40"]["mean"] for a in ARMS]
    r_s = [summary[a]["StimDC"]["r_gm40"]["sem"] for a in ARMS]
    s_m = [summary[a]["StimDC"]["ssim_100"]["mean"] for a in ARMS]
    s_s = [summary[a]["StimDC"]["ssim_100"]["sem"] for a in ARMS]
    ax.bar(x - 0.18, r_m, 0.34, yerr=r_s, color=colors, alpha=0.9, capsize=3, label="r_gm40")
    ax.bar(x + 0.18, s_m, 0.34, yerr=s_s, color=colors, alpha=0.45, edgecolor="k", linewidth=0.6, capsize=3, label="SSIM_100")
    ax.axhline(0.0, color="k", linewidth=0.7, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Spatial-Spectral Correspondence")
    ax.set_title("A. StimDC Laminar Gamma & SSIM")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: StimDC S_epv_gamma_coh and PV current power (normalized to M0)
    ax = axes[1]
    coh_m = [summary[a]["StimDC"]["S_epv_gamma_coh"]["mean"] for a in ARMS]
    coh_s = [summary[a]["StimDC"]["S_epv_gamma_coh"]["sem"] for a in ARMS]
    pv0 = max(summary["M0_Healthy"]["StimDC"]["comp_PV"]["mean"], 1e-12)
    pv_m = [summary[a]["StimDC"]["comp_PV"]["mean"] / pv0 for a in ARMS]
    ax.bar(x - 0.18, coh_m, 0.34, yerr=coh_s, color=colors, alpha=0.9, capsize=3, label="S E-PV γ coh")
    ax.plot(x + 0.18, pv_m, "ko-", linewidth=1.4, markersize=5, label="PV curr / M0")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Coherence / Relative PV Power")
    ax.set_title("B. E-PV Coherence vs. PV Current Power")
    ax.legend(fontsize=8, frameon=False)

    # Panel C: Paired contrasts (StimDC r_gm40)
    ax = axes[2]
    c_keys = ["C1_M1_minus_M0", "C2_M2_minus_M1", "C3_M3_minus_M1", "C4_M1_minus_M4"]
    c_lbls = ["C1: M1-M0", "C2: M2-M1", "C3: M3-M1", "C4: M1-M4"]
    y_pos = np.arange(len(c_keys))
    means = [contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] for k in c_keys]
    lo = [contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] - contrasts[k]["StimDC"]["r_gm40"]["ci95_lo"] for k in c_keys]
    hi = [contrasts[k]["StimDC"]["r_gm40"]["ci95_hi"] - contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] for k in c_keys]
    ax.errorbar(means, y_pos, xerr=[lo, hi], fmt="o", color="#222222", ecolor="#d94f3d", elinewidth=2.0, capsize=4)
    ax.axvline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c_lbls, fontsize=9)
    ax.set_xlabel("Paired Δ r_gm40 (95% t-CI)")
    ax.set_title("C. Pre-Specified Paired Contrasts")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke verification")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend explicitly")
    args = parser.parse_args()

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=args.allow_cpu)
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    print(f"[SCZ-M1-M4] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | backend={prov['jax_backend']} | jaxfne={prov['jaxfne_version']}", flush=True)

    per_seed: dict[str, dict[str, dict[str, Any]]] = {a: {"Spont": {}, "StimDC": {}} for a in ARMS}
    arm_meta: dict[str, Any] = {}

    for seed in seeds:
        sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
        all_e_idx, K_std, _, _ = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
        K_fine, max_kcl = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
        n_e_layers = tuple(
            int(sp_base["pop_slices"][f"{l}_E"].stop - sp_base["pop_slices"][f"{l}_E"].start) for l in em.LAYERS
        )
        f_w = np.fft.rfftfreq(1000, d=0.001)
        idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
        idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
        n_ms = int(round(DURATION_MS))
        stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=n_ms)
        stim_dc, stim_audit = _make_nonoscillatory_stim(sp_base, "H1_DC_Step", seed=seed, n_ms=n_ms)
        if stim_audit["input_gamma_peak_db"] > 0.1:
            raise RuntimeError(f"Non-zero gamma peak in DC step input: {stim_audit}")

        for arm in ARMS:
            sp_arm, meta = build_scz_arm_spec(sp_base, arm)
            arm_meta[arm] = meta
            ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)

            for state_name, stim_arr in (("Spont", stim_spont), ("StimDC", stim_dc)):
                i5_all, sp_eval, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_arr)
                fine = _compute_fine_lfp_decomposition(i5_all, K_fine, n_e_layers, idx_f_fine)
                epv = _compute_epv_lag_and_coherence(sp_eval, sp_arm["pop_slices"], DT_MS)
                std_m = _exact_with_map_metrics(i5_all, K_std, n_e_layers, idx_f_proto)

                rec = {
                    "r_gm40": float(std_m["scores_exact"]["r_gm40"]),
                    "r_ab": float(std_m["scores_exact"]["r_ab"]),
                    "ssim_100": float(std_m["scores_exact"]["ssim_100"]),
                    "sup_deep_gamma_ratio": float(fine["sup_deep_gamma_ratio"]),
                    "sup_f_cross_gamma": float(fine["sup_f_cross_gamma"]),
                    "sup_gamma_peak_db": float(fine["fit_sup"]["peak_db"]),
                    "chi_12_140": float(fine["fit_sup"]["chi_exponent"]),
                    "S_epv_gamma_coh": float(epv["S_epv_gamma_coherence"]),
                    "comp_PV": float(fine["sup_gamma_components"]["PV"]),
                    "comp_SST_VIP": float(fine["sup_gamma_components"]["SST_VIP"]),
                    "comp_AMPA_local": float(fine["sup_gamma_components"]["AMPA_local"]),
                    "comp_cross": float(fine["sup_gamma_components"]["cross_component"]),
                    "rates_hz": rates,
                    "kirchhoff_err": float(max_kcl),
                }
                per_seed[arm][state_name][str(seed)] = rec
                print(
                    f"  [{arm} s{seed} {state_name}] r_gm40={rec['r_gm40']:+.3f} ssim={rec['ssim_100']:.3f} "
                    f"coh={rec['S_epv_gamma_coh']:.3f} PV={rec['comp_PV']:.2e} S_E={rates['S_E']:.2f} S_PV={rates['S_PV']:.2f}",
                    flush=True,
                )

    metrics = [
        "r_gm40", "r_ab", "ssim_100", "sup_deep_gamma_ratio", "sup_f_cross_gamma",
        "sup_gamma_peak_db", "chi_12_140", "S_epv_gamma_coh", "comp_PV", "comp_SST_VIP", "comp_cross",
    ]
    summary: dict[str, Any] = {}
    for arm in ARMS:
        summary[arm] = {}
        for st in ("Spont", "StimDC"):
            summary[arm][st] = {}
            for mk in metrics:
                vals = np.array([per_seed[arm][st][str(s)][mk] for s in seeds], dtype=np.float64)
                summary[arm][st][mk] = {
                    "mean": float(np.mean(vals)),
                    "sem": float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
                }

    contrast_pairs = {
        "C1_M1_minus_M0": ("M1_PV_Output_Loss", "M0_Healthy"),
        "C2_M2_minus_M1": ("M2_NMDAR_on_PV", "M1_PV_Output_Loss"),
        "C3_M3_minus_M1": ("M3_PV_Density_Loss", "M1_PV_Output_Loss"),
        "C4_M1_minus_M4": ("M1_PV_Output_Loss", "M4_SST_Disinhibition"),
    }
    contrasts: dict[str, Any] = {}
    for cname, (a, b) in contrast_pairs.items():
        contrasts[cname] = {}
        for st in ("Spont", "StimDC"):
            contrasts[cname][st] = {
                mk: _paired_contrast(
                    [per_seed[a][st][str(s)][mk] for s in seeds],
                    [per_seed[b][st][str(s)][mk] for s in seeds],
                )
                for mk in ("r_gm40", "ssim_100", "S_epv_gamma_coh", "comp_PV", "sup_deep_gamma_ratio", "chi_12_140")
            }

    c1_r = contrasts["C1_M1_minus_M0"]["StimDC"]["r_gm40"]
    c2_r = contrasts["C2_M2_minus_M1"]["StimDC"]["r_gm40"]
    c3_r = contrasts["C3_M3_minus_M1"]["StimDC"]["r_gm40"]
    c2_p = contrasts["C2_M2_minus_M1"]["StimDC"]["comp_PV"]
    c3_p = contrasts["C3_M3_minus_M1"]["StimDC"]["comp_PV"]
    c1_neg = c1_r["ci95_hi"] < 0.0
    sep_m2 = (c2_r["ci95_lo"] > 0.0) or (c2_p["ci95_lo"] > 0.0)
    sep_m3 = (c3_r["ci95_lo"] > 0.0) or (c3_p["ci95_lo"] > 0.0)
    if c1_neg and (sep_m2 or sep_m3):
        verdict = "DISCRIMINATED_4WAY"
    elif c1_neg:
        verdict = "PARTIAL_DISCRIMINATION"
    else:
        verdict = "NULL_OR_INCONCLUSIVE"

    payload = {
        "schema_version": "scz_m1_m4_discrimination_v1",
        "smoke": bool(args.smoke),
        "provenance": prov,
        "seeds": seeds,
        "arm_meta": arm_meta,
        "verdict": verdict,
        "summary": summary,
        "contrasts": contrasts,
        "per_seed": per_seed,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_figure(summary, contrasts, OUT_FIG)
    print(f"[SCZ-M1-M4] Done in {payload['runtime_s']:.2f}s | verdict={verdict}", flush=True)


if __name__ == "__main__":
    main()
