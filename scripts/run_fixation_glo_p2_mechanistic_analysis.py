"""Run zero-simulation tri-orientation mechanistic analysis of Fixation-GLO P2 outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.fixation_boat.glo_p2_mechanistic_analysis import run_p2_mechanistic_analysis

OUT_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p2_mechanistic_analysis_v1.json"


def main() -> None:
    res = run_p2_mechanistic_analysis()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    pm = res["pure_mathematics"]
    it = res["information_theory"]
    ems = res["systems_ems"]
    print(f"[GLO-P2-MECH] Wrote {OUT_JSON} (zero_new_simulations={res['zero_new_simulations']})")
    print(
        f"  [Math] M narrow spacing={pm['basis_geometry']['multiscale']['spacing_ratio_primary_or_narrow']:.2f} sigma, "
        f"||h_M||_2^2={pm['quadrature_check_0ms']['l2_sq_multiscale_0ms']:.3f} vs "
        f"0.25*(N+B)={pm['quadrature_check_0ms']['quadrature_prediction_0p25_N_plus_B']:.3f}, "
        f"eta_eff(M/I)={pm['quadrature_check_0ms']['multiscale_to_intermediate_eta_eff_ratio']:.3f}"
    )
    ci_i0 = it["cells"]["intermediate"]["jitter_0ms"]
    print(
        f"  [Info] intermediate 0ms: h_pre pos4={ci_i0['h_pre_pos4_acc']:.3f} ({ci_i0['fano_mi_pos4_h_bits']:.3f} bits) -> "
        f"PFC pos4={ci_i0['pfc_pos4_acc']:.3f} ({ci_i0['fano_mi_pos4_pfc_bits']:.3f} bits, "
        f"retained={100.0 * ci_i0['fano_mi_pos4_retention_ratio']:.1f}%)"
    )
    ems_i0 = ems["cells"]["intermediate"]["jitter_0ms"]
    print(
        f"  [EMS] intermediate 0ms: p3_share_of_AAAA_p4={100.0 * ems_i0['p3_penalty_fraction_of_aaaa_p4']:.1f}%, "
        f"2*p3_share_of_asym={100.0 * ems_i0['asymmetry_2p3_share']:.1f}%, "
        f"Spearman(l2_sq, |W_p|)={ems['downstream_compensation']['spearman_l2_sq_vs_W_p_mean_abs_matched_12cells']:+.3f}"
    )


if __name__ == "__main__":
    main()
