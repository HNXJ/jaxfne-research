#!/usr/bin/env python3
"""Analytical 4-Population (S_E, S_PV, S_SST, S_VIP) Circuit Transfer-Function Theory for LANSA-P17.

Derives the circuit-level origin of the frequency-dependent PV-SST phase relationship
from the exact realized build_p6_spec connectivity matrix, edge counts, delays, and
synaptic time constants (tau_AMPA=2ms, tau_PV=4ms, tau_SST=15ms, tau_VIP=8ms).

Computes:
  1. Exact realized edge counts, mean in-degrees, mean weights, and mean delays across
     all 16 superficial pairs (S_E, S_PV, S_SST, S_VIP), explicitly separating
     S_VIP -> S_E (rec 3) vs S_SST -> S_E (rec 2).
  2. Exact synaptic-kernel-only phase lag: arg H_PV(w) - arg H_SST(w) across 2-90 Hz.
  3. Linearized 4x4 recurrent resolvent R(w) = [I - g_op * W(w)]^{-1} and predicted
     population-rate & postsynaptic-current PV-SST phase cos(phi(w)) under:
       - Full_Circuit
       - Uniform_Kinetics (tau_PV = tau_SST = 8 ms, charge-matched)
       - No_SST_PV_Mutual (W_{SST->PV} = W_{PV->SST} = 0)
       - No_VIP_Disinhib (W_{VIP->SST} = W_{VIP->PV} = 0)

Output: results/lansa_divergence/lansa_p17_circuit_phase_theory_v1.json
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p17_circuit_phase_theory_v1.json"
POPS = ("S_E", "S_PV", "S_SST", "S_VIP")
# Effective driving force (E_rev - V_hold) at V_hold = -65 mV: E=+65 mV, Inh=-15 mV
DF_MV = {"S_E": 65.0, "S_PV": -15.0, "S_SST": -15.0, "S_VIP": -15.0}
TAU_MS = {"S_E": 2.0, "S_PV": 4.0, "S_SST": 15.0, "S_VIP": 8.0}


def extract_superficial_connectivity(seed: int = 1001) -> dict[str, Any]:
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec

    sp, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    pre = sp["edge_pre"]
    post = sp["edge_post"]
    w = sp["edge_weight_nS"]
    rec = sp["edge_receptor"]
    d_ms = sp["edge_delay_steps"].astype(np.float64) * 0.1  # dt = 0.1 ms

    n_pop = {p: int(sp["pop_slices"][p].stop - sp["pop_slices"][p].start) for p in POPS}
    pairs: dict[str, dict[str, float]] = {}
    for p_pre in POPS:
        s_pre = sp["pop_slices"][p_pre]
        m_pre = (pre >= s_pre.start) & (pre < s_pre.stop)
        for p_post in POPS:
            s_post = sp["pop_slices"][p_post]
            m = m_pre & (post >= s_post.start) & (post < s_post.stop)
            cnt = int(np.sum(m))
            if cnt > 0:
                k_in = float(cnt / n_pop[p_post])
                w_mean = float(np.mean(w[m]))
                d_mean = float(np.mean(d_ms[m]))
                rec_id = int(rec[m][0])
            else:
                k_in, w_mean, d_mean, rec_id = 0.0, 0.0, 0.0, -1
            # Effective charge per presyn spike per postsyn neuron: k_in * w_nS * tau_ms * DF_mV * 1e-3 (pA*s)
            q_eff = k_in * w_mean * TAU_MS[p_pre] * DF_MV[p_pre] * 1e-3
            pairs[f"{p_pre}->{p_post}"] = {
                "edge_count": cnt,
                "mean_in_degree": k_in,
                "mean_weight_nS": w_mean,
                "mean_delay_ms": d_mean,
                "receptor_idx": rec_id,
                "tau_ms": TAU_MS[p_pre],
                "eff_charge_pA_s": float(q_eff),
            }

    # Also check all cross-layer SST (rec 2) vs VIP (rec 3) onto S_E
    s_e = sp["pop_slices"]["S_E"]
    m_se_post = (post >= s_e.start) & (post < s_e.stop)
    m_rec2_se = m_se_post & (rec == 2)
    m_rec3_se = m_se_post & (rec == 3)
    sst_vs_vip_onto_se = {
        "rec2_SST_total_edges_onto_SE": int(np.sum(m_rec2_se)),
        "rec3_VIP_total_edges_onto_SE": int(np.sum(m_rec3_se)),
        "rec2_SST_mean_in_deg_SE": float(np.sum(m_rec2_se) / n_pop["S_E"]),
        "rec3_VIP_mean_in_deg_SE": float(np.sum(m_rec3_se) / n_pop["S_E"]),
        "rec2_SST_total_charge_nS_ms_per_SE": float(np.sum(w[m_rec2_se]) * 15.0 / n_pop["S_E"]),
        "rec3_VIP_total_charge_nS_ms_per_SE": float(np.sum(w[m_rec3_se]) * 8.0 / n_pop["S_E"]),
    }

    return {
        "seed": seed,
        "pop_counts": n_pop,
        "receptor_tau_ms": [float(x) for x in sp["receptor_tau_ms"]],
        "pairs": pairs,
        "sst_vs_vip_onto_se": sst_vs_vip_onto_se,
    }


def solve_linearized_4pop_phase(conn: dict[str, Any], gain_hz_per_pA: float = 0.04) -> dict[str, Any]:
    """Solve R(w) = [I - g_op * W(w)]^{-1} across 2-90 Hz for 4 circuit counterfactuals."""
    freqs = np.linspace(2.0, 90.0, 45)
    w_rad = 2.0 * math.pi * freqs
    m_th = (freqs >= 4.0) & (freqs <= 8.0)
    m_ab = (freqs >= 10.0) & (freqs <= 30.0)
    m_hb = (freqs >= 22.0) & (freqs <= 30.0)

    # Pure synaptic-kernel phase lag: H_PV(w) * conj(H_SST(w))
    h_pv = 1.0 / (1.0 + 1j * w_rad * (TAU_MS["S_PV"] * 1e-3))
    h_sst = 1.0 / (1.0 + 1j * w_rad * (TAU_MS["S_SST"] * 1e-3))
    syn_only_cos = np.real(h_pv * np.conj(h_sst)) / (np.abs(h_pv) * np.abs(h_sst))
    syn_only_deg = np.degrees(np.angle(h_pv * np.conj(h_sst)))

    # Empirical baseline firing rates (Hz) from LANSA-P16 R0_Baseline for white-noise drive variance D_i ~ r_i / N_i
    r_base = {"S_E": 1.77, "S_PV": 11.95, "S_SST": 3.77, "S_VIP": 6.98}
    d_noise = np.array([r_base[p] / conn["pop_counts"][p] for p in POPS], dtype=np.float64)
    Q_drive = np.diag(d_noise)

    scenarios = ("Full_Circuit", "Uniform_Kinetics", "No_SST_PV_Mutual", "No_VIP_Disinhib")
    scen_out: dict[str, Any] = {}

    for scen in scenarios:
        cos_spk = np.zeros(freqs.size, dtype=np.float64)
        cos_curr = np.zeros(freqs.size, dtype=np.float64)
        coh_curr = np.zeros(freqs.size, dtype=np.float64)
        max_rho = 0.0

        for fi, om in enumerate(w_rad):
            W = np.zeros((4, 4), dtype=np.complex128)
            for j, p_pre in enumerate(POPS):
                tau_s = (8.0 if (scen == "Uniform_Kinetics" and p_pre in ("S_PV", "S_SST")) else TAU_MS[p_pre]) * 1e-3
                h_j = 1.0 / (1.0 + 1j * om * tau_s)
                for i, p_post in enumerate(POPS):
                    if scen == "No_SST_PV_Mutual" and {p_pre, p_post} == {"S_PV", "S_SST"}:
                        continue
                    if scen == "No_VIP_Disinhib" and p_pre == "S_VIP" and p_post in ("S_SST", "S_PV"):
                        continue
                    info = conn["pairs"][f"{p_pre}->{p_post}"]
                    if info["edge_count"] == 0:
                        continue
                    # Charge-matched W_{ij}(w): eff_charge_pA_s * exp(-i w d) * H_j(w)
                    W[i, j] = info["eff_charge_pA_s"] * np.exp(-1j * om * (info["mean_delay_ms"] * 1e-3)) * h_j

            # Membrane low-pass filter on postsynaptic population (tau_m ~ 15 ms for E/SST/VIP, 8 ms for PV)
            tau_m = np.array([0.020, 0.010, 0.020, 0.020])
            G_mat = np.diag(gain_hz_per_pA / (1.0 + 1j * om * tau_m))
            L = G_mat @ W
            rho = float(np.max(np.abs(np.linalg.eigvals(L))))
            max_rho = max(max_rho, rho)
            R = np.linalg.inv(np.eye(4, dtype=np.complex128) - L)
            S_rate = R @ Q_drive @ R.conj().T

            # Spiking rate cross-spectrum PV (1) vs SST (2)
            s_12 = S_rate[1, 2]
            denom_spk = math.sqrt(max(S_rate[1, 1].real * S_rate[2, 2].real, 1e-30))
            cos_spk[fi] = float(s_12.real / denom_spk)

            # Postsynaptic current cross-spectrum on S_E: H_PV(w) * S_rate[1,2] * conj(H_SST(w))
            tau_pv_s = (8.0 if scen == "Uniform_Kinetics" else TAU_MS["S_PV"]) * 1e-3
            tau_sst_s = (8.0 if scen == "Uniform_Kinetics" else TAU_MS["S_SST"]) * 1e-3
            hp = 1.0 / (1.0 + 1j * om * tau_pv_s)
            hs = 1.0 / (1.0 + 1j * om * tau_sst_s)
            s_c12 = hp * s_12 * np.conj(hs)
            denom_c = math.sqrt(max((abs(hp) ** 2 * S_rate[1, 1].real) * (abs(hs) ** 2 * S_rate[2, 2].real), 1e-30))
            cos_curr[fi] = float(s_c12.real / denom_c)
            coh_curr[fi] = float(abs(s_c12) / denom_c)

        scen_out[scen] = {
            "max_spectral_radius": float(max_rho),
            "cos_spk_theta": float(np.mean(cos_spk[m_th])),
            "cos_spk_ab": float(np.mean(cos_spk[m_ab])),
            "cos_spk_high_beta": float(np.mean(cos_spk[m_hb])),
            "cos_curr_theta": float(np.mean(cos_curr[m_th])),
            "cos_curr_ab": float(np.mean(cos_curr[m_ab])),
            "cos_curr_high_beta": float(np.mean(cos_curr[m_hb])),
            "coh_curr_theta": float(np.mean(coh_curr[m_th])),
            "coh_curr_ab": float(np.mean(coh_curr[m_ab])),
        }

    return {
        "gain_hz_per_pA": gain_hz_per_pA,
        "synaptic_kernel_only": {
            "cos_theta": float(np.mean(syn_only_cos[m_th])),
            "cos_ab": float(np.mean(syn_only_cos[m_ab])),
            "cos_high_beta": float(np.mean(syn_only_cos[m_hb])),
            "deg_6hz": float(syn_only_deg[int(np.argmin(np.abs(freqs - 6.0)))]),
            "deg_28hz": float(syn_only_deg[int(np.argmin(np.abs(freqs - 28.0)))]),
        },
        "scenarios": scen_out,
    }


def main() -> None:
    conn = extract_superficial_connectivity(seed=1001)
    theory = solve_linearized_4pop_phase(conn, gain_hz_per_pA=0.04)
    payload = {
        "study": "LANSA-P17-Theory",
        "connectivity": conn,
        "linearized_4pop": theory,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    sv = conn["sst_vs_vip_onto_se"]
    print(f"[P17-Theory] Onto S_E: rec2(SST)={sv['rec2_SST_total_edges_onto_SE']} edges (Q={sv['rec2_SST_total_charge_nS_ms_per_SE']:.1f}), rec3(VIP)={sv['rec3_VIP_total_edges_onto_SE']} edges (Q={sv['rec3_VIP_total_charge_nS_ms_per_SE']:.1f})")
    sk = theory["synaptic_kernel_only"]
    print(f"[P17-Theory] Synaptic-kernel only: cos(th)={sk['cos_theta']:+.3f} (6Hz:{sk['deg_6hz']:.1f}deg), cos(hb)={sk['cos_high_beta']:+.3f} (28Hz:{sk['deg_28hz']:.1f}deg)")
    for k, v in theory["scenarios"].items():
        print(f"[P17-Theory] {k:18s} rho={v['max_spectral_radius']:.3f} | spk: th={v['cos_spk_theta']:+.3f} hb={v['cos_spk_high_beta']:+.3f} | curr: th={v['cos_curr_theta']:+.3f} hb={v['cos_curr_high_beta']:+.3f}")


if __name__ == "__main__":
    main()
