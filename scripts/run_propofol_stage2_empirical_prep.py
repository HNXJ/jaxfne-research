#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE Stage 2: Literature-Constrained Empirical Targets.

Builds a structured calibration target dataset from Xiong (2024), Eisen (2024),
Bastos (2021), Soplata (2017), and Liang (2015) with explicit three-way uncertainty
decomposition: digitization/literature range, biological variability, and model-class
discrepancy.
"""

from __future__ import annotations

import json
from pathlib import Path

from jomission.propofol_multiscale import EISEN_PROTOCOLS, git_head

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage2_empirical_targets_v1.json"


def main() -> None:
    payload = {
        "schema_version": "jaxfne_research.propofol_stage2_empirical_targets.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_authority": "literature_published_only_no_primary_data_accessed",
        "primary_data_request_doc": "docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md",
        "infusion_protocols": EISEN_PROTOCOLS,
        "calibration_split": {
            "train_protocol": "NHP1 (Eisen 2024, 6.6 kg F, 0.58/0.32 mg/kg/min, 10 sessions)",
            "heldout_protocol": "NHP2 (Eisen 2024, 13.0 kg M, 0.285/0.075 mg/kg/min, 11 sessions)",
        },
        "targets": {
            "awake_cortical_rate_hz": {
                "value": 7.0,
                "range": [6.0, 8.0],
                "source": "Xiong et al. 2024 (PNAS, PMC11494327)",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.5,
                    "biological_variability_sd": 1.2,
                    "model_discrepancy_note": "Mean-field NMM firing rate represents pooled population MUA rather than single-unit skewed distributions.",
                },
            },
            "loc_cortical_rate_hz": {
                "value": 1.0,
                "range": [0.7, 1.5],
                "source": "Xiong et al. 2024 (PNAS, PMC11494327)",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.2,
                    "biological_variability_sd": 0.4,
                    "model_discrepancy_note": "Absolute floor depends on cortical tonic drive and unmodeled subcortical arousal nuclei.",
                },
            },
            "delase_tau_ratio_loc_over_awake": {
                "value": 2.0,
                "range": [1.7, 2.3],
                "source": "Eisen et al. 2024 (Neuron, PMC11923585)",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.15,
                    "biological_variability_sd": 0.25,
                    "model_discrepancy_note": "VAR(1) on 4-region LFP is a reduced proxy for high-dimensional DeLASE delay-embedding eigenmodes.",
                },
            },
            "delase_dose_instability_r2_nhp1": {
                "value": 0.873,
                "source": "Eisen et al. 2024 (Neuron, PMC11923585)",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.01,
                    "biological_variability_sd": 0.05,
                    "model_discrepancy_note": "Assumes monotonic effect-site proxy without measured plasma propofol concentrations.",
                },
            },
            "delase_dose_instability_r2_nhp2": {
                "value": 0.853,
                "source": "Eisen et al. 2024 (Neuron, PMC11923585)",
                "role": "held_out_validation_only",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.01,
                    "biological_variability_sd": 0.05,
                    "model_discrepancy_note": "2-4x lower mg/kg/min dose vs NHP1 indicates inter-animal PK/PD variability unidentifiable without blood assays.",
                },
            },
            "tc_propofol_alpha_peak_hz": {
                "value": 10.5,
                "range": [8.5, 12.5],
                "source": "Soplata et al. 2017 (PLOS Comput Biol)",
                "uncertainty_decomposition": {
                    "digitization_sd": 0.5,
                    "biological_variability_sd": 1.0,
                    "model_discrepancy_note": "No macaque thalamic recordings in Eisen/Xiong; target constrains thalamic component only.",
                },
            },
            "loc_latency_min": {
                "value": 55.0,
                "range": [37.0, 77.0],
                "source": "Xiong et al. 2024 (PNAS, PMC11494327)",
                "uncertainty_decomposition": {
                    "digitization_sd": 2.0,
                    "biological_variability_sd": 15.0,
                    "model_discrepancy_note": "Xiong infusion protocol differs from Eisen 0-30-60 min schedule; used as qualitative sanity check.",
                },
            },
            "oddball_gamma_shift_hz": {
                "awake": 82.0,
                "loc": 40.0,
                "source": "Xiong et al. 2024 (PNAS, PMC11494327)",
                "role": "out_of_scope_model_discrepancy",
                "uncertainty_decomposition": {
                    "digitization_sd": 3.0,
                    "biological_variability_sd": 8.0,
                    "model_discrepancy_note": "Requires explicit oddball stimulus-adaptation circuitry not present in resting-state multiscale model.",
                },
            },
        },
        "spike_lfp_modulation_changes_pct": {
            "within_tpt_alpha_beta": -65.6,
            "within_fef_alpha_beta": -28.6,
            "within_tpt_gamma": -81.1,
            "within_fef_gamma": -79.9,
            "inter_tpt_mua_fef_alpha_beta": -24.8,
            "inter_fef_mua_tpt_alpha_beta": -31.9,
            "inter_tpt_mua_fef_gamma": -58.3,
            "inter_fef_mua_tpt_gamma": -61.3,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH}")


if __name__ == "__main__":
    main()
