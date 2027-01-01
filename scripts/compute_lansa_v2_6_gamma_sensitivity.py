#!/usr/bin/env python3
"""Compute exact matched gamma-band sensitivity (40-100 Hz vs 50-150 Hz) for LANSA v2.6.

Zero extrapolation and zero new spiking-network simulations: evaluates every
measurement model on its retained 21 x 150 (1..150 Hz) spectrolaminar arrays.
Writes results/anatomy/lansa_v2_6_gamma_band_sensitivity.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

OUT_JSON = ROOT / "results" / "anatomy" / "lansa_v2_6_gamma_band_sensitivity.json"


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
    return 0.0 if den == 0.0 else float(np.dot(ac, bc) / den)


def main() -> None:
    yd = json.loads((ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json").read_text(encoding="utf-8"))
    ep = json.loads((ROOT / "results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json").read_text(encoding="utf-8"))
    json.loads((ROOT / "results/lansa_nulls/node0c_factorial/summary.json").read_text(encoding="utf-8"))

    depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    freqs = np.asarray(yd["axes"]["freq_hz"], dtype=float)  # 1..150 Hz
    Y = np.asarray(yd["Y"], dtype=float)  # [21, 150, 11]
    proto_map = Y.mean(axis=2)

    b_40_100 = (freqs >= 40.0) & (freqs <= 100.0)
    b_50_150 = (freqs >= 50.0) & (freqs <= 150.0)
    b_ab = (freqs >= 10.0) & (freqs <= 30.0)

    # 1. Empirical LFP (PROTO)
    emp_40_100 = proto_map[:, b_40_100].mean(axis=1)
    emp_50_150 = proto_map[:, b_50_150].mean(axis=1)

    # 2. Synaptic current proxy (Lminus_s015 in Stage2:Ref and T8B:ref)
    proxy_s2_map = np.asarray(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["mean_map_21x150"], dtype=float)
    proxy_t8_map = np.asarray(ep["profiles"]["T8B:ref"]["Lminus_s015"]["mean_map_21x150"], dtype=float)

    # 3. Direct forward LFP (RouteA_canonical in Stage2:Ref and T8B:ref)
    lfp_s2_map = np.asarray(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["mean_map_21x150"], dtype=float)
    lfp_t8_map = np.asarray(ep["profiles"]["T8B:ref"]["RouteA_canonical"]["mean_map_21x150"], dtype=float)

    # 4. Multi-kernel forward LFP (324 dendritic factorial + canonical distal-apical cell)
    import lansa_node0c_factorial as n0c_mod
    import generate_lansa_v2_5_supplement_atlas as s_mod

    S_mean, _ = s_mod._compute_3seed_csd_9ch()
    grids, _ = n0c_mod.build_node0c_kernels()
    K_prim = grids["primary_grid"]  # (4, 3, 3, 4, 3, 21, 150, 9)

    # Canonical dendritic cell: T=distal_apical(0), K=15ms(1), G=150(1), M=L5E_mean(0), R=200um(1)
    mk_canon_200 = s_mod._sl_map_from_kernel(K_prim[0, 1, 1, 0, 1], S_mean)
    mk_canon_uni = s_mod._sl_map_from_kernel(K_prim[0, 1, 1, 0, 0], S_mean)
    mk_canon_pia = s_mod._sl_map_from_kernel(K_prim[0, 1, 1, 0, 2], S_mean)

    # Full 324-config dendritic sweep (T in 0,1,3 i.e. distal, proximal, basal -> 3*3*3*4*3 = 324)
    dend_t_idxs = [0, 1, 3]
    r_gm_40_100 = np.zeros((3, 3, 3, 4, 3))
    r_gm_50_150 = np.zeros((3, 3, 3, 4, 3))
    r_ab_324 = np.zeros((3, 3, 3, 4, 3))
    for ti_i, ti in enumerate(dend_t_idxs):
        for ki in range(3):
            for gi in range(3):
                for mi in range(4):
                    for ri in range(3):
                        m = s_mod._sl_map_from_kernel(K_prim[ti, ki, gi, mi, ri], S_mean)
                        r_ab_324[ti_i, ki, gi, mi, ri] = _pearson(m[:, b_ab].mean(axis=1), proto_map[:, b_ab].mean(axis=1))
                        r_gm_40_100[ti_i, ki, gi, mi, ri] = _pearson(m[:, b_40_100].mean(axis=1), emp_40_100)
                        r_gm_50_150[ti_i, ki, gi, mi, ri] = _pearson(m[:, b_50_150].mean(axis=1), emp_50_150)

    joint_pass_40_100 = int(np.sum((r_ab_324 >= 0.60) & (r_gm_40_100 >= 0.60)))
    joint_pass_50_150 = int(np.sum((r_ab_324 >= 0.60) & (r_gm_50_150 >= 0.60)))

    def _entry(m21x150: np.ndarray) -> dict:
        p40 = m21x150[:, b_40_100].mean(axis=1)
        p50 = m21x150[:, b_50_150].mean(axis=1)
        return {
            "r_gm_40_100": _pearson(p40, emp_40_100),
            "r_gm_50_150": _pearson(p50, emp_50_150),
            "z_pk_40_100_mm": float(depths[int(np.argmax(p40))]),
            "z_pk_50_150_mm": float(depths[int(np.argmax(p50))]),
            "r_ab_10_30": _pearson(m21x150[:, b_ab].mean(axis=1), proto_map[:, b_ab].mean(axis=1)),
        }

    out = {
        "schema": "jomission.lansa_v2_6.gamma_band_sensitivity.v1",
        "zero_extrapolation": True,
        "empirical_lfp_proto": {
            "r_between_40_100_and_50_150": _pearson(emp_40_100, emp_50_150),
            "z_pk_40_100_mm": float(depths[int(np.argmax(emp_40_100))]),
            "z_pk_50_150_mm": float(depths[int(np.argmax(emp_50_150))]),
        },
        "synaptic_proxy_stage2_ref": _entry(proxy_s2_map),
        "synaptic_proxy_t8b_ref": _entry(proxy_t8_map),
        "direct_forward_lfp_stage2_ref": _entry(lfp_s2_map),
        "direct_forward_lfp_t8b_ref": _entry(lfp_t8_map),
        "multi_kernel_canon_distal_200um": _entry(mk_canon_200),
        "multi_kernel_canon_distal_unipolar": _entry(mk_canon_uni),
        "multi_kernel_canon_distal_pia0um": _entry(mk_canon_pia),
        "factorial_324_dendritic": {
            "joint_pass_40_100": joint_pass_40_100,
            "joint_pass_50_150": joint_pass_50_150,
            "max_r_gm_40_100": float(np.max(r_gm_40_100)),
            "max_r_gm_50_150": float(np.max(r_gm_50_150)),
            "median_r_gm_40_100": float(np.median(r_gm_40_100)),
            "median_r_gm_50_150": float(np.median(r_gm_50_150)),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
