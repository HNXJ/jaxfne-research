"""District 2: 4-modality pharmacology fingerprint & augmentation invariance benchmarks."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from jomission.integrated.core import (
    INTEGRATED_CITY_DEV_8,
    INTEGRATED_CITY_LOCKED_8,
    AugmentationConfig,
    IntegratedColumnConfig,
    compute_four_modality_observables,
    simulate_integrated_column_batch,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ach_modulation,
    da_modulation,
    ketamine_nmda_modulation,
    make_closed_pk_mass_balance_check,
    propofol_gabaa_modulation,
    verify_pk_mass_conservation,
)


def build_default_pharmacology_panel() -> list[ReceptorModulation]:
    return [
        ReceptorModulation.identity(label="Baseline"),
        propofol_gabaa_modulation(1.5, label="Propofol_Low_1p5"),
        propofol_gabaa_modulation(5.0, label="Propofol_High_5p0"),
        ketamine_nmda_modulation(0.25, label="Ketamine_Subanes_0p25"),
        ketamine_nmda_modulation(2.5, label="Ketamine_Anes_2p5"),
        ach_modulation(0.8, label="ACh_High_0p8"),
        da_modulation(0.5, label="DA_Optimal_D1_0p5"),
        da_modulation(1.8, label="DA_Excess_D1_1p8"),
        ketamine_nmda_modulation(0.25).compose(propofol_gabaa_modulation(1.5), label="Ket0p25+Prop1p5"),
    ]


def run_integrated_city_v1_benchmark(
    seeds: list[int] | None = None,
    *,
    cfg: IntegratedColumnConfig | None = None,
    aug: AugmentationConfig | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(INTEGRATED_CITY_DEV_8)
    cfg = cfg or IntegratedColumnConfig()
    aug = aug or AugmentationConfig()

    # 1. Physics & PK invariants
    zero_dose_checks = {
        "propofol_0": propofol_gabaa_modulation(0.0).max_abs_delta_from_identity(),
        "ketamine_0": ketamine_nmda_modulation(0.0).max_abs_delta_from_identity(),
        "ach_0": ach_modulation(0.0).max_abs_delta_from_identity(),
        "da_0": da_modulation(0.0).max_abs_delta_from_identity(),
    }
    radial_check = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_open = verify_pk_mass_conservation()
    pk_closed = make_closed_pk_mass_balance_check()

    # 2. 4-Modality pharmacology fingerprints (CRN-paired over identical seeds)
    panel = build_default_pharmacology_panel()
    conditions: dict[str, Any] = {}
    base_e_hz = None
    for mod in panel:
        batch = simulate_integrated_column_batch(seeds, cfg, mod, scale_n=1.0)
        obs = compute_four_modality_observables(batch, cfg, aug)
        if mod.label == "Baseline":
            base_e_hz = float(obs["spk"]["rate_e_hz_mean"])
        obs["modulation"] = mod.to_dict()
        obs["delta_rate_e_hz_vs_baseline"] = float(obs["spk"]["rate_e_hz_mean"] - (base_e_hz or 0.0))
        conditions[mod.label] = obs

    # 3. Augmentation invariance check: scale_n = 1.0, 2.0, 4.0
    aug_invariance: dict[str, Any] = {}
    base_mod = ReceptorModulation.identity(label="Baseline")
    for sn in (1.0, 2.0, 4.0):
        b_sn = simulate_integrated_column_batch(seeds, cfg, base_mod, scale_n=sn)
        o_sn = compute_four_modality_observables(b_sn, cfg, aug, scale_n=sn)
        aug_invariance[f"scale_{sn:g}"] = {
            "scale_n": float(sn),
            "rate_e_hz_mean": o_sn["spk"]["rate_e_hz_mean"],
            "rate_pv_hz_mean": o_sn["spk"]["rate_pv_hz_mean"],
            "fano_e_mean": o_sn["spk"]["fano_e_mean"],
            "lfp_rms_V": o_sn["lfp"]["rms_V"],
        }

    # Check qualitative physics signs (reported honestly, never suppressed)
    ket_sub_de = conditions["Ketamine_Subanes_0p25"]["delta_rate_e_hz_vs_baseline"]
    ket_anes_de = conditions["Ketamine_Anes_2p5"]["delta_rate_e_hz_vs_baseline"]
    prop_hi_de = conditions["Propofol_High_5p0"]["delta_rate_e_hz_vs_baseline"]
    all_zero_dose_ok = all(v == 0.0 for v in zero_dose_checks.values())
    kirchhoff_ok = all(c["lfp"]["kirchhoff_max_abs_net_nA"] < 1e-12 for c in conditions.values())
    parseval_ok = all(c["lfp"]["parseval_rel_err"] < 1e-4 for c in conditions.values())

    return {
        "schema": "jaxfne_integrated_city_v1",
        "integrated_city_dev_seeds_8": seeds,
        "integrated_city_locked_seeds_8": list(INTEGRATED_CITY_LOCKED_8),
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "invariants": {
            "zero_dose_max_abs_delta": zero_dose_checks,
            "all_zero_dose_exact": bool(all_zero_dose_ok),
            "radial_meg_vs_eeg": radial_check,
            "pk_open_mass_balance": pk_open,
            "pk_closed_mass_balance": pk_closed,
            "kirchhoff_all_pass": bool(kirchhoff_ok),
            "parseval_all_pass": bool(parseval_ok),
            "all_physics_pass": bool(
                all_zero_dose_ok
                and radial_check["passed"]
                and pk_open["passed"]
                and pk_closed["passed"]
                and kirchhoff_ok
                and parseval_ok
            ),
        },
        "conditions": conditions,
        "augmentation_invariance": aug_invariance,
        "qualitative_checks": {
            "propofol_high_suppresses_e": bool(prop_hi_de < 0.0),
            "ketamine_subanes_disinhibits_vs_anes": bool(ket_sub_de > ket_anes_de),
            "ketamine_subanes_delta_e_hz": float(ket_sub_de),
            "ketamine_anes_delta_e_hz": float(ket_anes_de),
            "propofol_high_delta_e_hz": float(prop_hi_de),
        },
    }
