"""Run District 5: Human MEG/EEG -> Spiking reverse-engineering & Macaque validation benchmark."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.inverse_meg_eeg_spiking import (
    INVERSE_MEG_DEV_8,
    run_three_domain_inverse_benchmark,
)

OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "integrated_city"
    / "integrated_inverse_meg_spiking_v1.json"
)


def main() -> None:
    res = run_three_domain_inverse_benchmark(list(INVERSE_MEG_DEV_8))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"INVERSE_MEG_SPIKING_DONE elapsed={res['elapsed_s']:.2f}s -> {OUT_PATH}")
    print(f"  perm_nullity={res['single_unit_permutation_proof']['permutation_nullity_verified']}")
    for dom, d in res["domains"].items():
        lm = d["human_lm_inverse"]
        mne = d["human_linear_mne_baseline"]
        mac = d["macaque_cross_species_transfer"]
        print(
            f"  [{dom:9s}] theta_err={d['theta_mean_rel_err']*100:.2f}% | "
            f"LM(E/PV/SST)={lm['r_E_r2_mean']:.3f}/{lm['r_PV_r2_mean']:.3f}/{lm['r_SST_r2_mean']:.3f} vs "
            f"MNE={mne['r_E_r2_mean']:.3f}/{mne['r_PV_r2_mean']:.3f}/{mne['r_SST_r2_mean']:.3f} | "
            f"Mac LFP scaled={mac['allometry_scaled_lfp_r2_mean']:.3f} vs naive={mac['naive_unscaled_lfp_r2_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
