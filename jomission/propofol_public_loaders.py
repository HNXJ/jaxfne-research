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

import numpy as np


def _require_h5py() -> Any:
    """Lazy import of h5py so pure-NumPy utilities work without HDF5 installed."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on active venv
        raise ImportError(
            "h5py is required to read Bastos et al. (2021) MATLAB v7.3 (.mat) files; "
            "run with an environment that provides h5py (e.g. ~/.venvs/jaxfne)."
        ) from exc
    return h5py

DEFAULT_ABASTOS_DIR = Path("/mnt/f/propofol_public_data/abastos_elife60824")
ABASTOS_WEIGHT_KG: dict[str, float] = {
    "Mary": 6.6,
    "MrJones": 13.0,
}
AREAS_4 = ("PFC", "FEF", "PPC", "STG")
PAIR_INDICES_6: tuple[tuple[int, int, str], ...] = (
    (0, 1, "PFC-FEF"),
    (0, 2, "PFC-PPC"),
    (0, 3, "PFC-STG"),
    (1, 2, "FEF-PPC"),
    (1, 3, "FEF-STG"),
    (2, 3, "PPC-STG"),
)
PAIR_NAMES_6: tuple[str, ...] = tuple(name for _, _, name in PAIR_INDICES_6)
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
        with _require_h5py().File(str(p), "r") as hf:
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
    (42 log-spaced bins, 0.2..199.6 Hz). In these files the matrix is strictly
    lower-triangular (upper triangle and diagonal are ``NaN``).

    Also extracts:
      - all 6 unique cortical pairs (``PAIR_NAMES_6``) across all 5 ``BANDS_HZ``,
      - ``dbs_audit`` using ``trialInfo.dbs_stimOn``/``dbs_amplitude`` aligned to
        ``sessionInfo.eyesClose`` so pre-DBS maintenance shifts can be verified
        independently of later thalamic-DBS wake-up trials.
    """
    files = sorted(Path(data_dir).glob("*_CxCxCoherence_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_CxCxCoherence_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with _require_h5py().File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            toi = np.asarray(hf["toi_coherence"], dtype=np.float64).ravel()
            freqs = np.asarray(hf["freqaxis"], dtype=np.float64).ravel()
            coh = np.asarray(hf["cx_coh_matrix"], dtype=np.float64)  # (T, F, 4, 4)
            # Symmetrize lower/upper triangles safely (diagonal stays NaN)
            coh_sym = np.full_like(coh, np.nan)
            for i, j, _ in PAIR_INDICES_6:
                pair_stack = np.stack([coh[:, :, i, j], coh[:, :, j, i]], axis=0)
                with np.errstate(all="ignore"):
                    pmean = np.nanmean(pair_stack, axis=0)
                coh_sym[:, :, i, j] = pmean
                coh_sym[:, :, j, i] = pmean

            # Audit DBS timing relative to sessionInfo.eyesClose (LOC)
            eyes_close_s = float(np.asarray(si["eyesClose"]).flat[0]) if "eyesClose" in si else float("nan")
            n_nz_dbs = 0
            n_dbs_in_awake = 0
            n_dbs_in_loc = 0
            first_post_loc_dbs_s: float | None = None
            pre_dbs_end_s = 900.0
            if "trialInfo" in hf and "dbs_amplitude" in hf["trialInfo"] and "dbs_stimOn" in hf["trialInfo"]:
                ti = hf["trialInfo"]
                amp = np.asarray(ti["dbs_amplitude"], dtype=np.float64).ravel()
                son = np.asarray(ti["dbs_stimOn"], dtype=np.float64).ravel()
                nz = np.isfinite(amp) & (amp > 0.0) & np.isfinite(son)
                n_nz_dbs = int(np.sum(nz))
                if n_nz_dbs > 0 and np.isfinite(eyes_close_s):
                    t_rel = son[nz] - eyes_close_s
                    n_dbs_in_awake = int(np.sum((t_rel >= -900.0) & (t_rel <= -300.0)))
                    n_dbs_in_loc = int(np.sum((t_rel >= 120.0) & (t_rel <= 900.0)))
                    post = t_rel[t_rel >= 0.0]
                    if post.size > 0:
                        first_post_loc_dbs_s = float(np.min(post))
                        pre_dbs_end_s = min(900.0, first_post_loc_dbs_s - 30.0)

            awake_mask = (toi >= -900.0) & (toi <= -300.0)
            loc_mask = (toi >= 120.0) & (toi <= 900.0)
            pre_dbs_loc_mask = (toi >= 120.0) & (toi <= pre_dbs_end_s)

            off_mask = ~np.eye(4, dtype=bool)
            band_series: dict[str, np.ndarray] = {}
            band_shifts: dict[str, dict[str, float]] = {}
            band_shifts_pre_dbs: dict[str, dict[str, float]] = {}
            pair_band_series: dict[str, dict[str, np.ndarray]] = {pname: {} for pname in PAIR_NAMES_6}
            pair_band_shifts: dict[str, dict[str, dict[str, float]]] = {pname: {} for pname in PAIR_NAMES_6}
            pair_band_shifts_pre_dbs: dict[str, dict[str, dict[str, float]]] = {pname: {} for pname in PAIR_NAMES_6}

            for bname, (flo, fhi) in BANDS_HZ.items():
                fm = (freqs >= flo) & (freqs <= fhi)
                if not np.any(fm):
                    continue
                sub = coh_sym[:, fm, :, :]  # (T, Fb, 4, 4)
                with np.errstate(all="ignore"):
                    vals = np.nanmean(sub[:, :, off_mask], axis=(1, 2))
                band_series[bname] = vals
                aw = float(np.nanmean(vals[awake_mask])) if np.any(awake_mask & np.isfinite(vals)) else float("nan")
                lc = float(np.nanmean(vals[loc_mask])) if np.any(loc_mask & np.isfinite(vals)) else float("nan")
                lc_pre = (
                    float(np.nanmean(vals[pre_dbs_loc_mask]))
                    if np.any(pre_dbs_loc_mask & np.isfinite(vals))
                    else float("nan")
                )
                band_shifts[bname] = {"awake_mean": aw, "loc_mean": lc, "delta": lc - aw}
                band_shifts_pre_dbs[bname] = {"awake_mean": aw, "loc_mean": lc_pre, "delta": lc_pre - aw}

                for i, j, pname in PAIR_INDICES_6:
                    with np.errstate(all="ignore"):
                        pvals = np.nanmean(sub[:, :, i, j], axis=1)
                    pair_band_series[pname][bname] = pvals
                    paw = float(np.nanmean(pvals[awake_mask])) if np.any(awake_mask & np.isfinite(pvals)) else float("nan")
                    plc = float(np.nanmean(pvals[loc_mask])) if np.any(loc_mask & np.isfinite(pvals)) else float("nan")
                    plc_pre = (
                        float(np.nanmean(pvals[pre_dbs_loc_mask]))
                        if np.any(pre_dbs_loc_mask & np.isfinite(pvals))
                        else float("nan")
                    )
                    pair_band_shifts[pname][bname] = {"awake_mean": paw, "loc_mean": plc, "delta": plc - paw}
                    pair_band_shifts_pre_dbs[pname][bname] = {
                        "awake_mean": paw,
                        "loc_mean": plc_pre,
                        "delta": plc_pre - paw,
                    }

            dbs_audit = {
                "eyes_close_s": eyes_close_s,
                "n_nonzero_dbs_trials": n_nz_dbs,
                "n_dbs_in_awake_window": n_dbs_in_awake,
                "n_dbs_in_loc_window_120_900": n_dbs_in_loc,
                "first_post_loc_dbs_rel_loc_s": first_post_loc_dbs_s,
                "pre_dbs_loc_end_s": float(pre_dbs_end_s),
                "n_pre_dbs_loc_toi": int(np.sum(pre_dbs_loc_mask)),
            }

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
                    "band_shifts_pre_dbs": band_shifts_pre_dbs,
                    "pair_band_series": pair_band_series,
                    "pair_band_shifts": pair_band_shifts,
                    "pair_band_shifts_pre_dbs": pair_band_shifts_pre_dbs,
                    "dbs_audit": dbs_audit,
                    "drug_dose_mg_kg_min": dose,
                    "drug_duration_min": dur,
                    "data_source_class": "public_preprocessed_empirical",
                    "dosing_schedule_provenance": "session_metadata_schedule",
                    "preprocessing_summary": "Sliding 60 s window, 2 Hz freq resolution, LOC-locked (-1170..+1170 s), DBS cohort files (audited)",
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


# ---------------------------------------------------------------------------
# v3 Append-Only Helpers (unit-level SUA, 42-bin spectra, disjoint DBS, ROC)
# ---------------------------------------------------------------------------

def _decode_matlab_str_cell(hf: Any, dset: Any) -> list[str]:
    """Best-effort decode of a MATLAB v7.3 cell array of UTF-16 char vectors."""
    out: list[str] = []
    try:
        arr = np.asarray(dset)
        for ref in arr.ravel():
            try:
                raw = np.asarray(hf[ref]).ravel()
                chars = "".join(chr(int(c)) for c in raw if int(c) > 0)
                out.append(chars.strip())
            except Exception:
                out.append("")
    except Exception:
        pass
    return out


def load_bastos_sua_unit_level(
    data_dir: Path = DEFAULT_ABASTOS_DIR,
    *,
    silence_thresh_hz: float = 0.1,
) -> list[dict[str, Any]]:
    """Load per-unit SUA distributions, silence fractions, CV, ROC, and metadata checks.

    Append-only helper leaving ``load_bastos_sua_sessions`` untouched.
    """
    files = sorted(Path(data_dir).glob("*_SUA_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_SUA_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with _require_h5py().File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            tv = np.asarray(hf["timevec_seconds"], dtype=np.float64).ravel()
            sr_ref = hf["spike_rates"]
            n_areas = sr_ref.shape[1]
            area_means = np.full((tv.size, 4), np.nan, dtype=np.float64)
            area_stds = np.full((tv.size, 4), np.nan, dtype=np.float64)
            area_cvs = np.full((tv.size, 4), np.nan, dtype=np.float64)
            area_silence = np.full((tv.size, 4), np.nan, dtype=np.float64)
            area_medians = np.full((tv.size, 4), np.nan, dtype=np.float64)
            n_units: list[int] = []
            for a_idx in range(min(4, n_areas)):
                mat = np.asarray(hf[sr_ref[0, a_idx]], dtype=np.float64)  # (421, n_units)
                n_u = int(mat.shape[1]) if mat.ndim == 2 else 0
                n_units.append(n_u)
                if n_u > 0:
                    with np.errstate(all="ignore"):
                        mu = np.nanmean(mat, axis=1)
                        sd = np.nanstd(mat, axis=1, ddof=1) if n_u > 1 else np.zeros_like(mu)
                        area_means[:, a_idx] = mu
                        area_stds[:, a_idx] = sd
                        area_cvs[:, a_idx] = np.where(mu > 1e-6, sd / mu, np.nan)
                        fin = np.isfinite(mat)
                        sil = np.sum((mat < silence_thresh_hz) & fin, axis=1)
                        cnt = np.sum(fin, axis=1)
                        area_silence[:, a_idx] = np.where(cnt > 0, sil / np.maximum(cnt, 1), np.nan)
                        area_medians[:, a_idx] = np.nanmedian(mat, axis=1)
            area_labels = _decode_matlab_str_cell(hf, si["areas"]) if "areas" in si else []
            dose = [float(x) for x in np.asarray(si["drugDose"], dtype=np.float64).ravel()]
            dur = [float(x) for x in np.asarray(si["drugDuration"], dtype=np.float64).ravel()]
            eyes_close = float(np.asarray(si["eyesClose"]).flat[0]) if "eyesClose" in si else float("nan")
            eyes_open = float(np.asarray(si["eyesOpen"]).flat[0]) if "eyesOpen" in si else float("nan")
            sessions.append(
                {
                    "session_id": sid,
                    "animal_id": animal,
                    "date_str": date_str,
                    "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                    "timevec_s": tv,
                    "drug_start_s": float(np.asarray(hf["drugStart"]).flat[0]),
                    "drug_start2_s": float(np.asarray(hf["drugStart2"]).flat[0]),
                    "drug_end_s": float(np.asarray(hf["drugEnd"]).flat[0]),
                    "loc_raw_s": float(np.asarray(hf["LOC"]).flat[0]),
                    "roc_s": float(np.asarray(hf["ROC"]).flat[0]),
                    "eyes_close_s": eyes_close,
                    "eyes_open_s": eyes_open,
                    "drug_dose_mg_kg_min": dose,
                    "drug_duration_min": dur,
                    "area_labels_raw": area_labels,
                    "n_units_per_area": n_units,
                    "area_rates_hz": area_means,
                    "area_stds_hz": area_stds,
                    "area_cvs": area_cvs,
                    "area_silence_frac": area_silence,
                    "area_medians_hz": area_medians,
                    "silence_thresh_hz": float(silence_thresh_hz),
                }
            )
    return sessions


def load_bastos_coherence_spectra(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Load full 42-bin coherence spectra (79, 42, 6) + disjoint pre-DBS vs post-DBS audit.

    Append-only helper leaving ``load_bastos_coherence_sessions`` untouched.
    """
    files = sorted(Path(data_dir).glob("*_CxCxCoherence_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_CxCxCoherence_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with _require_h5py().File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            toi = np.asarray(hf["toi_coherence"], dtype=np.float64).ravel()
            freqs = np.asarray(hf["freqaxis"], dtype=np.float64).ravel()
            coh = np.asarray(hf["cx_coh_matrix"], dtype=np.float64)  # (79, 42, 4, 4)

            coh_pair_tf = np.full((coh.shape[0], coh.shape[1], len(PAIR_INDICES_6)), np.nan, dtype=np.float64)
            tri_upper_finite = 0
            tri_lower_finite = 0
            for k, (i, j, _) in enumerate(PAIR_INDICES_6):
                # Lower triangle (j > i) vs upper triangle (i < j)
                lo = coh[:, :, j, i]
                hi = coh[:, :, i, j]
                tri_lower_finite += int(np.sum(np.isfinite(lo)))
                tri_upper_finite += int(np.sum(np.isfinite(hi)))
                with np.errstate(all="ignore"):
                    coh_pair_tf[:, :, k] = np.nanmean(np.stack([lo, hi], axis=0), axis=0)

            eyes_close_s = float(np.asarray(si["eyesClose"]).flat[0]) if "eyesClose" in si else float("nan")
            first_post_loc_dbs_s: float | None = None
            n_dbs_in_loc = 0
            if "trialInfo" in hf and "dbs_amplitude" in hf["trialInfo"] and "dbs_stimOn" in hf["trialInfo"]:
                ti = hf["trialInfo"]
                amp = np.asarray(ti["dbs_amplitude"], dtype=np.float64).ravel()
                son = np.asarray(ti["dbs_stimOn"], dtype=np.float64).ravel()
                nz = np.isfinite(amp) & (amp > 0.0) & np.isfinite(son)
                if np.any(nz) and np.isfinite(eyes_close_s):
                    t_rel = son[nz] - eyes_close_s
                    n_dbs_in_loc = int(np.sum((t_rel >= 120.0) & (t_rel <= 900.0)))
                    post = t_rel[t_rel >= 0.0]
                    if post.size > 0:
                        first_post_loc_dbs_s = float(np.min(post))

            awake_mask = (toi >= -900.0) & (toi <= -300.0)
            pre_end = min(900.0, first_post_loc_dbs_s - 30.0) if first_post_loc_dbs_s is not None else 900.0
            pre_dbs_mask = (toi >= 120.0) & (toi <= pre_end)
            post_dbs_mask = (
                (toi >= first_post_loc_dbs_s) & (toi <= min(1170.0, first_post_loc_dbs_s + 300.0))
                if first_post_loc_dbs_s is not None
                else np.zeros_like(awake_mask)
            )
            area_labels = _decode_matlab_str_cell(hf, si["areas"]) if "areas" in si else []
            sessions.append(
                {
                    "session_id": sid,
                    "animal_id": animal,
                    "date_str": date_str,
                    "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                    "toi_s": toi,
                    "freqs_hz": freqs,
                    "coh_pair_tf": coh_pair_tf,
                    "area_labels_raw": area_labels,
                    "tri_lower_finite": tri_lower_finite,
                    "tri_upper_finite": tri_upper_finite,
                    "eyes_close_s": eyes_close_s,
                    "first_post_loc_dbs_rel_loc_s": first_post_loc_dbs_s,
                    "n_dbs_in_loc_window_120_900": n_dbs_in_loc,
                    "awake_mask": awake_mask,
                    "pre_dbs_mask": pre_dbs_mask,
                    "post_dbs_mask": post_dbs_mask,
                }
            )
    return sessions


def roc_align_series(
    t_rel_loc_s: np.ndarray,
    series: np.ndarray,
    roc_s: float,
    out_grid_s: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a LOC-locked series onto a ROC-locked grid ``t - roc_s``."""
    t_roc = np.asarray(t_rel_loc_s, dtype=np.float64) - float(roc_s)
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        fin = np.isfinite(arr)
        if np.sum(fin) < 2:
            return np.full(out_grid_s.shape, np.nan, dtype=np.float64)
        return np.interp(out_grid_s, t_roc[fin], arr[fin], left=np.nan, right=np.nan)
    out = np.full((out_grid_s.size, arr.shape[1]), np.nan, dtype=np.float64)
    for col in range(arr.shape[1]):
        fin = np.isfinite(arr[:, col])
        if np.sum(fin) >= 2:
            out[:, col] = np.interp(out_grid_s, t_roc[fin], arr[fin, col], left=np.nan, right=np.nan)
    return out


# ---------------------------------------------------------------------------
# v4 Append-Only Helpers (Area Harmonization, ROC Audit, DBS Arousal Trials)
# ---------------------------------------------------------------------------

_CANON_AREA_MAP: dict[str, int] = {
    "vlPFC": 0,
    "PFC": 0,
    "FEF": 1,
    "7b": 2,
    "PPC": 2,
    "CPB": 3,
    "STG": 3,
}


def load_bastos_coherence_harmonized(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Load all 21 Bastos (2021) coherence sessions harmonized to canonical ``(PFC, FEF, PPC, STG)``.

    Uses per-session ``sessionInfo.areas[:4]`` to permute ``cx_coh_matrix`` axes so
    that swapped ``['vlPFC', 'FEF', 'CPB', '7b', 'Thal']`` sessions are mapped
    identically to ``['PFC', 'FEF', 'PPC', 'STG']`` (``vlPFC->0, FEF->1, 7b->2, CPB->3``).
    Also retains the raw unharmonized 4x4 matrix so transitive impact can be audited.
    """
    files = sorted(Path(data_dir).glob("*_CxCxCoherence_*.mat"))
    sessions: list[dict[str, Any]] = []
    for p in files:
        sid = p.name.split("_CxCxCoherence_")[0]
        animal = sid.split("-Anesthesia-")[0]
        date_str = sid.split("-Anesthesia-")[1].split("-")[0]
        with _require_h5py().File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            toi = np.asarray(hf["toi_coherence"], dtype=np.float64).ravel()
            freqs = np.asarray(hf["freqaxis"], dtype=np.float64).ravel()
            coh = np.asarray(hf["cx_coh_matrix"], dtype=np.float64)  # (79, 42, 4, 4)

            # Symmetrize raw lower/upper triangle first
            coh_raw = np.full_like(coh, np.nan)
            for i in range(4):
                for j in range(i + 1, 4):
                    with np.errstate(all="ignore"):
                        pm = np.nanmean(np.stack([coh[:, :, j, i], coh[:, :, i, j]], axis=0), axis=0)
                    coh_raw[:, :, i, j] = pm
                    coh_raw[:, :, j, i] = pm

            raw_labels = _decode_matlab_str_cell(hf, si["areas"]) if "areas" in si else []
            cort_labels = raw_labels[:4]
            if len(cort_labels) != 4:
                raise ValueError(f"{sid}: expected 4 cortical area labels in sessionInfo.areas, got {raw_labels!r}")
            unknown = [lbl for lbl in cort_labels if lbl not in _CANON_AREA_MAP]
            if unknown:
                raise ValueError(f"{sid}: unrecognized cortical area labels {unknown!r} in {raw_labels!r}")
            perm = [_CANON_AREA_MAP[lbl] for lbl in cort_labels]
            if sorted(perm) != [0, 1, 2, 3]:
                raise ValueError(f"{sid}: area label mapping {raw_labels!r} -> {perm!r} is not a permutation of [0,1,2,3]")
            was_swapped = bool(perm != [0, 1, 2, 3])

            # Map raw axis idx -> canonical axis perm[idx]
            coh_harm = np.full_like(coh_raw, np.nan)
            for i_raw in range(4):
                for j_raw in range(4):
                    if i_raw == j_raw:
                        continue
                    coh_harm[:, :, perm[i_raw], perm[j_raw]] = coh_raw[:, :, i_raw, j_raw]

            pair_tf_raw = np.stack([coh_raw[:, :, i, j] for i, j, _ in PAIR_INDICES_6], axis=-1)
            pair_tf_harm = np.stack([coh_harm[:, :, i, j] for i, j, _ in PAIR_INDICES_6], axis=-1)

            eyes_close_s = float(np.asarray(si["eyesClose"]).flat[0]) if "eyesClose" in si else float("nan")
            eyes_open_s = float(np.asarray(si["eyesOpen"]).flat[0]) if "eyesOpen" in si else float("nan")
            first_post_loc_dbs_s: float | None = None
            if "trialInfo" in hf and "dbs_amplitude" in hf["trialInfo"] and "dbs_stimOn" in hf["trialInfo"]:
                ti = hf["trialInfo"]
                amp = np.asarray(ti["dbs_amplitude"], dtype=np.float64).ravel()
                son = np.asarray(ti["dbs_stimOn"], dtype=np.float64).ravel()
                nz = np.isfinite(amp) & (amp > 0.0) & np.isfinite(son)
                if np.any(nz) and np.isfinite(eyes_close_s):
                    post = son[nz] - eyes_close_s
                    post = post[post >= 0.0]
                    if post.size > 0:
                        first_post_loc_dbs_s = float(np.min(post))

            awake_mask = (toi >= -900.0) & (toi <= -300.0)
            pre_end = min(900.0, first_post_loc_dbs_s - 30.0) if first_post_loc_dbs_s is not None else 900.0
            pre_dbs_mask = (toi >= 120.0) & (toi <= pre_end)
            post_dbs_mask = (
                (toi >= first_post_loc_dbs_s) & (toi <= min(1170.0, first_post_loc_dbs_s + 300.0))
                if first_post_loc_dbs_s is not None
                else np.zeros_like(awake_mask)
            )
            sessions.append(
                {
                    "session_id": sid,
                    "animal_id": animal,
                    "date_str": date_str,
                    "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                    "toi_s": toi,
                    "freqs_hz": freqs,
                    "area_labels_raw": raw_labels,
                    "perm_raw_to_canon": perm,
                    "was_swapped": was_swapped,
                    "coh_pair_tf_raw": pair_tf_raw,
                    "coh_pair_tf_harm": pair_tf_harm,
                    "eyes_close_s": eyes_close_s,
                    "eyes_open_s": eyes_open_s,
                    "first_post_loc_dbs_rel_loc_s": first_post_loc_dbs_s,
                    "awake_mask": awake_mask,
                    "pre_dbs_mask": pre_dbs_mask,
                    "post_dbs_mask": post_dbs_mask,
                }
            )
    return sessions


def load_bastos_dbs_arousal_trials(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Extract per-trial thalamic-DBS behavioral arousal scores from all 21 coherence files.

    NOTE: The 21 public ``*_CxCxCoherence_*.mat`` files contain 4x4 cortical coherence only;
    ``Thal`` in ``sessionInfo.areas`` refers to the thalamic DBS stimulation electrode.
    """
    files = sorted(Path(data_dir).glob("*_CxCxCoherence_*.mat"))
    out: list[dict[str, Any]] = []
    fields = ("dbs_amplitude", "dbs_frequency", "dbs_eyeScore", "dbs_wakeScore", "dbs_bodyScore", "dbs_puffScore", "dbs_stimOn", "dbs_stimOff")
    for p in files:
        sid = p.name.split("_CxCxCoherence_")[0]
        animal = sid.split("-Anesthesia-")[0]
        with _require_h5py().File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            ec = float(np.asarray(si["eyesClose"]).flat[0]) if "eyesClose" in si else float("nan")
            ti = hf["trialInfo"] if "trialInfo" in hf else None
            if ti is None:
                continue
            d: dict[str, Any] = {"session_id": sid, "animal_id": animal, "eyes_close_s": ec}
            for fn in fields:
                d[fn] = np.asarray(ti[fn], dtype=np.float64).ravel() if fn in ti else np.array([], dtype=np.float64)
            out.append(d)
    return out


def audit_roc_and_recovery_coverage(data_dir: Path = DEFAULT_ABASTOS_DIR) -> dict[str, Any]:
    """Audit ROC and drug-offset timestamps against the LOC-locked SUA window ``[-900, +1200] s``."""
    sua_u = load_bastos_sua_unit_level(data_dir)
    n_total = len(sua_u)
    roc_rel_vals = [float(s["roc_s"]) for s in sua_u if np.isfinite(s["roc_s"])]
    drug_end_vals = [float(s["drug_end_s"]) for s in sua_u if np.isfinite(s["drug_end_s"])]
    t_max = float(np.max(sua_u[0]["timevec_s"]))
    n_in_window = int(sum(float(s["roc_s"]) <= t_max for s in sua_u if np.isfinite(s["roc_s"])))
    n_drug_end_in_window = int(sum(float(s["drug_end_s"]) <= t_max for s in sua_u if np.isfinite(s["drug_end_s"])))
    return {
        "n_sua_sessions": n_total,
        "timevec_range_s": [float(np.min(sua_u[0]["timevec_s"])), t_max],
        "roc_rel_loc_min_s": float(min(roc_rel_vals)) if roc_rel_vals else None,
        "roc_rel_loc_median_s": float(np.median(roc_rel_vals)) if roc_rel_vals else None,
        "roc_rel_loc_max_s": float(max(roc_rel_vals)) if roc_rel_vals else None,
        "drug_end_rel_loc_min_s": float(min(drug_end_vals)) if drug_end_vals else None,
        "drug_end_rel_loc_median_s": float(np.median(drug_end_vals)) if drug_end_vals else None,
        "n_sessions_roc_within_sua_window": n_in_window,
        "n_sessions_drug_end_within_sua_window": n_drug_end_in_window,
        "explanation": (
            "ABastos/Propofol-unconscious-NHP provides FiringRate_calc_Figure1_ROC.m but released "
            "only *_SUA_LOC_Locked_NoPuffTones.mat ([-900, +1200] s). All 21 behavioral ROC "
            "timestamps and all 21 drug-offset timestamps lie strictly past +1200 s (beyond the "
            "released SUA time axis), explaining why v3's ROC-locked array had 0 contributing "
            "sessions; all offset/recovery predictions (including P6 recovery) are therefore "
            "model extrapolation with zero empirical support."
        ),
    }
