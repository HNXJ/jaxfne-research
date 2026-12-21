#!/usr/bin/env python3
"""Inventory all acquired public macaque propofol datasets.

Inspects every .mat / .pickle file in /mnt/f/propofol_public_data/ (ABastos eLife 60824,
johntauber/propofol_sensory, Eisen Zenodo 11167883, and NeuroTycho PF if present),
extracts exact MATLAB variable names, shapes, dtypes, timestamps, and animal/region
mappings, and parses verbatim Methods/Protocol numbers from PMC8079153 XML.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.io

DATA_ROOT = Path("/mnt/f/propofol_public_data")
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "propofol" / "propofol_public_data_inventory_v1.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _summarize_mat_value(val: Any) -> dict[str, Any]:
    if isinstance(val, np.ndarray):
        info: dict[str, Any] = {"shape": list(val.shape), "dtype": str(val.dtype)}
        if val.dtype.names:
            info["struct_fields"] = list(val.dtype.names)
        elif val.dtype == object:
            info["cell_size"] = int(val.size)
            if val.size > 0:
                first = val.flat[0]
                if isinstance(first, np.ndarray):
                    info["first_elem_shape"] = list(first.shape)
                    info["first_elem_dtype"] = str(first.dtype)
                else:
                    info["first_elem_type"] = type(first).__name__
        elif np.issubdtype(val.dtype, np.number) and val.size > 0:
            fin = val[np.isfinite(val)]
            info["n_nan"] = int(np.sum(np.isnan(val)))
            if fin.size > 0:
                info["min"] = float(np.min(fin))
                info["max"] = float(np.max(fin))
        return info
    return {"type": type(val).__name__}


def _inspect_mat_file(path: Path) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "name": path.name,
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }
    try:
        d = scipy.io.loadmat(str(path), simplify_cells=False)
        rec["format"] = "mat_v5_v7"
        rec["variables"] = {k: _summarize_mat_value(v) for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:
        rec["format"] = "mat_v73_hdf5"
        vars_info: dict[str, Any] = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    vars_info[k] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
                else:
                    vars_info[k] = {"hdf5_group_keys": list(obj.keys())[:20]}
        rec["variables"] = vars_info
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _inspect_abastos() -> dict[str, Any]:
    root = DATA_ROOT / "abastos_elife60824"
    mats = sorted(root.glob("*.mat"))
    sua_files = [p for p in mats if "_SUA_" in p.name]
    coh_files = [p for p in mats if "_CxCxCoherence_" in p.name]

    sua_inv = [_inspect_mat_file(p) for p in sua_files]
    coh_inv = [_inspect_mat_file(p) for p in coh_files]

    # Sample detailed structure of one SUA and one Coherence file (handles both v5/v7 and v7.3 HDF5)
    def _sample_structure(p: Path) -> dict[str, Any]:
        try:
            sm = scipy.io.loadmat(str(p), simplify_cells=True)
            out: dict[str, Any] = {}
            for k, v in sm.items():
                if k.startswith("__"):
                    continue
                if isinstance(v, np.ndarray):
                    out[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
                    if np.issubdtype(v.dtype, np.number) and v.size <= 12:
                        out[k]["values"] = [float(x) for x in v.flat]
                elif isinstance(v, (int, float, str)):
                    out[k] = v
                elif isinstance(v, dict):
                    out[k] = {sk: type(sv).__name__ for sk, sv in v.items()}
                else:
                    out[k] = type(v).__name__
            return out
        except NotImplementedError:
            def _walk_h5(grp: h5py.Group, depth: int = 0) -> dict[str, Any]:
                out_h: dict[str, Any] = {}
                for k in grp.keys():
                    if k.startswith("#"):
                        continue
                    obj = grp[k]
                    if isinstance(obj, h5py.Dataset):
                        info_h: dict[str, Any] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
                        if obj.dtype.kind in ("i", "u", "f") and obj.size <= 12:
                            info_h["values"] = [float(x) for x in np.asarray(obj).flat]
                        out_h[k] = info_h
                    elif isinstance(obj, h5py.Group) and depth < 3:
                        out_h[k] = _walk_h5(obj, depth + 1)
                return out_h
            with h5py.File(str(p), "r") as hf:
                return _walk_h5(hf)

    animals = sorted({p.name.split("-Anesthesia-")[0] for p in mats})
    return {
        "repo": "https://github.com/ABastos/Propofol-unconscious-NHP",
        "publication": "Bastos et al. (2021) eLife 10:e60824",
        "license": "None declared in GitHub repo (paper eLife CC-BY-4.0)",
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "n_sua_files": len(sua_files),
        "n_coh_files": len(coh_files),
        "animals": animals,
        "sua_sample_file": sua_files[0].name,
        "sua_sample_structure": _sample_structure(sua_files[0]),
        "coh_sample_file": coh_files[0].name,
        "coh_sample_structure": _sample_structure(coh_files[0]),
        "sua_files": sua_inv,
        "coh_files": coh_inv,
    }


def _inspect_tauber() -> dict[str, Any]:
    root = DATA_ROOT / "johntauber_propofol_sensory"
    files = sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)
    pickles = [str(p.relative_to(root)) for p in files if p.suffix == ".pickle"]
    mats = [str(p.relative_to(root)) for p in files if p.suffix == ".mat"]
    notebooks = [str(p.relative_to(root)) for p in files if p.suffix == ".ipynb"]
    return {
        "repo": "https://github.com/johntauber/propofol_sensory",
        "publication": "Tauber et al. (2024) PMC11161138",
        "license": "MIT",
        "data_source_class": "code_and_summary_only",
        "raw_or_preprocessed_lfp_present": False,
        "n_files_total": len(files),
        "mat_files": mats,
        "pickle_files": pickles,
        "n_notebooks": len(notebooks),
        "note": "Contains analysis notebooks, frequency-bin pickle metadata, and figures; raw/LFP arrays available upon request from corresponding author.",
    }


def _inspect_eisen() -> dict[str, Any]:
    root = DATA_ROOT / "eisen_zenodo11167883"
    all_files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "ChaoticConsciousness-v1.0.0.zip")
    mats = [_inspect_mat_file(p) for p in all_files if p.suffix == ".mat"]
    csvs = [str(p.relative_to(root)) for p in all_files if p.suffix in (".csv", ".pkl", ".pickle", ".npy", ".npz", ".h5")]
    return {
        "repo": "https://zenodo.org/records/11167883 (DOI 10.5281/zenodo.11167883)",
        "publication": "Eisen et al. (2024) Neuron 112(16):2799-2813",
        "license": "CC-BY-4.0",
        "data_source_class": "code_and_summary_only" if not mats else "public_preprocessed_empirical",
        "n_files_total": len(all_files),
        "n_mat_files": len(mats),
        "other_data_files": csvs[:30],
        "mat_files": mats[:40],
        "file_extensions": sorted({p.suffix for p in all_files if p.suffix}),
    }


def _parse_pmc_protocol() -> dict[str, Any]:
    p = DATA_ROOT / "literature_xml" / "PMC8079153_bastos2021.xml"
    raw = p.read_text(errors="replace")
    txt = re.sub(r"<[^>]+>", " ", raw)
    txt = re.sub(r"\s+", " ", txt)
    hits = {}
    for label, pat in (
        ("animals_weight", r".{0,100}(Mary|Jones|weight|kg|years old|macaca mulatta|four macaques|two macaques).{0,180}"),
        ("infusion_rates", r".{0,100}(280.{0,10}580|140.{0,10}230|285|580|320|142\.5|mcg/kg/min|mg/kg/min).{0,180}"),
        ("thalamic_targets", r".{0,100}(intralaminar|ILN|mediodorsal|VPL|central thalam).{0,180}"),
    ):
        matches = [m.group(0).strip() for m in re.finditer(pat, txt, flags=re.IGNORECASE)]
        hits[label] = matches[:8]
    return hits


def main() -> None:
    payload = {
        "schema_version": "jaxfne_research.propofol_public_data_inventory.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "abastos_elife60824": _inspect_abastos(),
        "johntauber_propofol_sensory": _inspect_tauber(),
        "eisen_zenodo11167883": _inspect_eisen(),
        "pmc8079153_protocol_extracts": _parse_pmc_protocol(),
        "priority2_registry_audit": {
            "neurotycho_anesthesia_sleep_pf": {
                "url": "https://neurotycho.org/anesthesia-and-sleep-task",
                "sessions_listed": 4,
                "monkeys": ["Chibi (20120730PF, 20120802PF)", "George (20120731PF, 20120803PF)"],
                "protocol": "IV propofol bolus 5.2 mg/kg (nominal, Yanagawa et al. 2013 PLoS ONE); 128-ch ECoG, 1000 Hz",
                "download_host": "http://neurotycho.brain.riken.jp/download/2014/...",
            },
            "figshare_26980630_xiong2024": {
                "url": "https://figshare.com/articles/dataset/Local_global_propofol_oddball/26980630",
                "file": "TFR_all.mat (590.85 MB, md5=fea31a7446464fa7456d76d55ff35da)",
                "contents": "Processed time-frequency representations only (no raw LFP/spikes)",
            },
            "zenodo_11168145_delase": {
                "file": "adamjeisen/DeLASE-v1.0.0.zip (17 KB)",
                "contents": "DeLASE algorithm source code only",
            },
            "dandi_001285_yousefi": {
                "species": "Homo sapiens (Purdon et al. 2013 PNAS)",
                "disposition": "EXCLUDED_HUMAN_SPECIES_FIREWALL",
            },
            "dryad_osf_openneuro": {
                "search_result": "0 additional open macaque propofol simultaneous thalamus+LFP+blood-assay datasets returned via public APIs",
            },
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}")
    print(f"  ABastos: {payload['abastos_elife60824']['n_sua_files']} SUA, {payload['abastos_elife60824']['n_coh_files']} Coh, animals={payload['abastos_elife60824']['animals']}")
    print(f"  Tauber:  {payload['johntauber_propofol_sensory']['n_files_total']} files, mat={len(payload['johntauber_propofol_sensory']['mat_files'])}")
    print(f"  Eisen:   {payload['eisen_zenodo11167883']['n_files_total']} files, mat={payload['eisen_zenodo11167883']['n_mat_files']}, exts={payload['eisen_zenodo11167883']['file_extensions']}")


if __name__ == "__main__":
    main()
