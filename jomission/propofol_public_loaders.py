"""Read-only provenance-safe loaders for public macaque propofol datasets.

Currently supports:
  - Bastos et al. (2021) eLife 10:e60824 (`ABastos/Propofol-unconscious-NHP`,
    commit `0f758828628e961707b60c7d7da6849f25c1e708`):
      * 21 LOC-locked preprocessed SUA firing-rate files (Mary: 10, MrJones: 11)
      * 21 sliding-window cortico-cortical coherence files (Mary: 10, MrJones: 11)

Explicit provenance labeling:
  - ``data_source_class = "public_preprocessed_empirical"``
  - ``dosing_schedule_provenance = "session_metadata_schedule"`` (stepped rates
    and timestamps come from ``sessionInfo`` inside each MAT file; NOT continuous
    raw pump-flow logs!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

DEFAULT_ABASTOS_DIR = Path("/mnt/f/propofol_public_data/abastos_elife60824")
ABASTOS_WEIGHT_KG: dict[str, float] = {
    "Mary": 6.6,
    "MrJones": 13.0,
}
AREAS_4 = ("PFC", "FEF", "PPC", "STG")
BANDS_HZ: dict[str, tuple[float, float]] = {
    "slow_0p5_4": (0.5, 4.0),
    "theta_4_8": (4.0, 8.0),
    "alpha_8_14": (8.0, 14.0),
    "beta_14_30": (14.0, 30.0),
    "gamma_40_80": (40.0, 80.0),
}


def load_bastos_sua_sessions(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Load all 21 Bastos (2021) LOC-locked SUA firing-rate sessions.

    Returns per-session dicts with:
      - ``session_id``, ``animal_id``, ``weight_kg``, ``date_str``
      - ``timevec_s``: shape ``(421,)``, seconds relative to LOC (``-900..+1200 s``, 5 s bins)
      - ``drug_start_s``, ``drug_start2_s``, ``drug_end_s``, ``roc_s`` (relative to LOC)
      - ``drug_dose_mg_kg_min``: 2-element list ``[load_rate, maint_rate]``
      - ``drug_duration_min``: 2-element list ``[load_dur, maint_dur]``
      - ``area_rates_hz``: shape ``(421, 4)`` mean firing rate across units per area (PFC, FEF, PPC, STG)
      - ``n_units_per_area``: 4-element list
      - ``data_source_class``: ``"public_preprocessed_empirical"``
      - ``dosing_schedule_provenance``: ``"session_metadata_schedule"``
    """
    files = sorted(Path(data_dir).glob("*_SUA_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_SUA_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with h5py.File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            tv = np.asarray(hf["timevec_seconds"], dtype=np.float64).ravel()
            sr_ref = hf["spike_rates"]
            # In MATLAB v7.3, 1x4 cell array matches FiringRate_calc_Figure1_LOC.m order: PFC, FEF, PPC, STG
            n_areas = sr_ref.shape[1]
            area_means = np.full((tv.size, 4), np.nan, dtype=np.float64)
            n_units: list[int] = []
            for a_idx in range(min(4, n_areas)):
                mat = np.asarray(hf[sr_ref[0, a_idx]], dtype=np.float64)  # (421, n_units)
                n_u = int(mat.shape[1]) if mat.ndim == 2 else 0
                n_units.append(n_u)
                if n_u > 0:
                    area_means[:, a_idx] = np.nanmean(mat, axis=1)
            dose = [float(x) for x in np.asarray(si["drugDose"], dtype=np.float64).ravel()]
            dur = [float(x) for x in np.asarray(si["drugDuration"], dtype=np.float64).ravel()]
            sessions.append(
                {
                    "session_id": sid,
                    "animal_id": animal,
                    "date_str": date_str,
                    "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                    "file_name": p.name,
                    "timevec_s": tv,
                    "drug_start_s": float(np.asarray(hf["drugStart"]).flat[0]),
                    "drug_start2_s": float(np.asarray(hf["drugStart2"]).flat[0]),
                    "drug_end_s": float(np.asarray(hf["drugEnd"]).flat[0]),
                    "loc_raw_s": float(np.asarray(hf["LOC"]).flat[0]),
                    "roc_s": float(np.asarray(hf["ROC"]).flat[0]),
                    "drug_dose_mg_kg_min": dose,
                    "drug_duration_min": dur,
                    "area_names": list(AREAS_4),
                    "area_rates_hz": area_means,
                    "n_units_per_area": n_units,
                    "data_source_class": "public_preprocessed_empirical",
                    "dosing_schedule_provenance": "session_metadata_schedule",
                    "preprocessing_summary": "5 s integration windows, puff/tone stimulation excluded, LOC-locked (-900..+1200 s)",
                }
            )
    return sessions


def load_bastos_coherence_sessions(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Load all 21 Bastos (2021) sliding-window cortico-cortical coherence sessions.

    Each MAT file holds ``cx_coh_matrix`` of shape ``(79, 42, 4, 4)`` across
    ``toi_coherence`` (79 windows, -1170..+1170 s around LOC) and ``freqaxis``
    (42 log-spaced bins, 0.2..199.6 Hz).
    """
    files = sorted(Path(data_dir).glob("*_CxCxCoherence_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_CxCxCoherence_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with h5py.File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            toi = np.asarray(hf["toi_coherence"], dtype=np.float64).ravel()
            freqs = np.asarray(hf["freqaxis"], dtype=np.float64).ravel()
            coh = np.asarray(hf["cx_coh_matrix"], dtype=np.float64)  # (T, F, 4, 4)
            # Zero out diagonal for pairwise off-diagonal averaging
            off_mask = ~np.eye(4, dtype=bool)
            band_series: dict[str, np.ndarray] = {}
            awake_mask = (toi >= -900.0) & (toi <= -300.0)
            loc_mask = (toi >= 120.0) & (toi <= 900.0)
            band_shifts: dict[str, dict[str, float]] = {}
            for bname, (flo, fhi) in BANDS_HZ.items():
                fm = (freqs >= flo) & (freqs <= fhi)
                if not np.any(fm):
                    continue
                sub = coh[:, fm, :, :]  # (T, Fb, 4, 4)
                # mean across frequency bins and off-diagonal area pairs
                vals = np.nanmean(sub[:, :, off_mask], axis=(1, 2))
                band_series[bname] = vals
                aw = float(np.nanmean(vals[awake_mask])) if np.any(awake_mask) else float("nan")
                lc = float(np.nanmean(vals[loc_mask])) if np.any(loc_mask) else float("nan")
                band_shifts[bname] = {"awake_mean": aw, "loc_mean": lc, "delta": lc - aw}
            dose = [float(x) for x in np.asarray(si["drugDose"], dtype=np.float64).ravel()]
            dur = [float(x) for x in np.asarray(si["drugDuration"], dtype=np.float64).ravel()]
            sessions.append(
                {
                    "session_id": sid,
                    "animal_id": animal,
                    "date_str": date_str,
                    "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                    "file_name": p.name,
                    "toi_s": toi,
                    "freqs_hz": freqs,
                    "band_series": band_series,
                    "band_shifts": band_shifts,
                    "drug_dose_mg_kg_min": dose,
                    "drug_duration_min": dur,
                    "data_source_class": "public_preprocessed_empirical",
                    "dosing_schedule_provenance": "session_metadata_schedule",
                    "preprocessing_summary": "Sliding 60 s window, 2 Hz freq resolution, LOC-locked (-1170..+1170 s), DBS cohort files",
                }
            )
    return sessions


def make_stepped_infusion_from_session(
    t_rel_loc_s: np.ndarray,
    *,
    weight_kg: float,
    drug_start_s: float,
    drug_start2_s: float,
    drug_end_s: float,
    dose_mg_kg_min: list[float],
) -> np.ndarray:
    """Construct stepped IV propofol infusion (mg/s) from sessionInfo metadata.

    NOTE: This reconstructs the programmed stepped schedule from ``sessionInfo``;
    it is NOT a measured continuous pump-flow log.
    """
    r_load = float(dose_mg_kg_min[0]) if len(dose_mg_kg_min) >= 1 else 0.0
    r_maint = float(dose_mg_kg_min[1]) if len(dose_mg_kg_min) >= 2 else r_load
    rate = np.where(
        (t_rel_loc_s >= drug_start_s) & (t_rel_loc_s < drug_start2_s),
        r_load,
        np.where((t_rel_loc_s >= drug_start2_s) & (t_rel_loc_s < drug_end_s), r_maint, 0.0),
    )
    return (rate * float(weight_kg)) / 60.0
