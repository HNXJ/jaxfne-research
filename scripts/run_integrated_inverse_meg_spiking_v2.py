"""Run District 5 v2: Fixed JDNA fractions + Pharmacology OED + Structural Mismatch Stress."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.harness.seals import check_unsealed_overwrite
from jomission.integrated.inverse_meg_eeg_spiking import (
    INVERSE_MEG_DEV_8,
    run_three_domain_inverse_v2_benchmark,
)

OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "integrated_city"
    / "integrated_inverse_meg_spiking_v2.json"
)


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_three_domain_inverse_v2_benchmark(list(INVERSE_MEG_DEV_8))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"INVERSE_MEG_SPIKING_V2_DONE elapsed={res['elapsed_s']:.2f}s -> {OUT_PATH}")
    print(f"  zero_dose_delta={res['zero_dose_identity_max_abs_delta']}")
    print(f"  human_fracs={res['human_jdna_fractions']}")
    print(f"  macaque_fracs={res['macaque_jdna_fractions']}")
    for dom, d in res["domains"].items():
        fim = res["perturbation_oed_fim"][dom]
        p = d["passive_lm_inverse"]
        o = d["perturbation_oed_lm_inverse"]
        mac = d["macaque_cross_species_transfer"]
        print(
            f"  [{dom:9s}] FIM rank {fim['Passive_Joint_MEG_EEG']['rank']}->{fim['Perturbation_OED_MEG_EEG']['rank']} "
            f"dLogDet={fim['delta_log_det_fim']:+.2f} | "
            f"err passive={p['theta_mean_rel_err']*100:.2f}% oed={o['theta_mean_rel_err']*100:.2f}% | "
            f"MacLFP oed={mac['oed_scaled_lfp_r2_mean']:.3f} naive={mac['naive_unscaled_lfp_r2_mean']:.3f} "
            f"hum_vs_mac_diff={d['human_vs_macaque_gt_rate_max_abs_diff_hz']:.3f}Hz"
        )


if __name__ == "__main__":
    main()
