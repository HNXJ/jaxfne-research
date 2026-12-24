"""JDNA species compression/decompression scaffolds (mouse, macaque, human) atop jaxfne.jdna.

Provides valid ``pseudogenome_v1`` ``PseudoGenome`` definitions explicitly tagged
``qualitative_laminar_scaffold=True`` and ``quantitative_connectivity=False`` (no fabricated
empirical calibration claims). Decompresses deterministically via ``jaxfne.jdna.develop`` and
optional ``jaxfne.augment.ScaleN`` cardinality scaling, and bridges directly into
``IntegratedColumnConfig`` (4-modality SPK + LFP/CSD + EEG + MEG + pharmacology).
"""
from __future__ import annotations

import json
import math
from typing import Any

from jaxfne.augment import AugmentationSpec, ScaleN, augment
from jaxfne.jdna import (
    PseudoGenome,
    develop,
    genome_rules_hash,
    phenotype_sha256,
    pseudogenome_from_dict,
    validate_genome,
)

from jomission.integrated.core import IntegratedColumnConfig

SPECIES_SCAFFOLDS: dict[str, dict[str, Any]] = {
    "mouse": {
        "description": "Qualitative mouse V1 laminar JDNA scaffold (thicker L5/L6, Allen/Glatigny/Campagnola-inspired).",
        "area": "V1_mouse",
        "layers": [
            {"name": "L1", "n": 40, "band": [0.00, 0.08], "fracs": {"E": 0.45, "SST": 0.18, "VIP": 0.37}},
            {"name": "L2_3", "n": 150, "band": [0.08, 0.38], "fracs": {"E": 0.80, "PV": 0.08, "SST": 0.06, "VIP": 0.06}},
            {"name": "L4", "n": 70, "band": [0.38, 0.52], "fracs": {"E": 0.82, "PV": 0.12, "SST": 0.04, "VIP": 0.02}},
            {"name": "L5", "n": 140, "band": [0.52, 0.80], "fracs": {"E": 0.84, "PV": 0.09, "SST": 0.05, "VIP": 0.02}},
            {"name": "L6", "n": 100, "band": [0.80, 1.00], "fracs": {"E": 0.88, "PV": 0.06, "SST": 0.04, "VIP": 0.02}},
        ],
    },
    "macaque": {
        "description": "Qualitative macaque V1 laminar JDNA scaffold (balanced L2/3 and granular L4, Chen 2023/LANSA-inspired).",
        "area": "V1_macaque",
        "layers": [
            {"name": "L1", "n": 40, "band": [0.00, 0.08], "fracs": {"E": 0.45, "SST": 0.15, "VIP": 0.40}},
            {"name": "L2_3", "n": 190, "band": [0.08, 0.46], "fracs": {"E": 0.74, "PV": 0.12, "SST": 0.08, "VIP": 0.06}},
            {"name": "L4", "n": 80, "band": [0.46, 0.62], "fracs": {"E": 0.75, "PV": 0.18, "SST": 0.04, "VIP": 0.03}},
            {"name": "L5", "n": 100, "band": [0.62, 0.82], "fracs": {"E": 0.82, "PV": 0.10, "SST": 0.06, "VIP": 0.02}},
            {"name": "L6", "n": 90, "band": [0.82, 1.00], "fracs": {"E": 0.86, "PV": 0.07, "SST": 0.05, "VIP": 0.02}},
        ],
    },
    "human": {
        "description": "Qualitative human temporal/visual laminar JDNA scaffold (expanded supragranular L2/3, elevated VIP/interneuron share).",
        "area": "V1_human",
        "layers": [
            {"name": "L1", "n": 40, "band": [0.00, 0.08], "fracs": {"E": 0.40, "SST": 0.15, "VIP": 0.45}},
            {"name": "L2_3", "n": 230, "band": [0.08, 0.54], "fracs": {"E": 0.68, "PV": 0.13, "SST": 0.09, "VIP": 0.10}},
            {"name": "L4", "n": 60, "band": [0.54, 0.66], "fracs": {"E": 0.72, "PV": 0.19, "SST": 0.05, "VIP": 0.04}},
            {"name": "L5", "n": 90, "band": [0.66, 0.84], "fracs": {"E": 0.78, "PV": 0.12, "SST": 0.07, "VIP": 0.03}},
            {"name": "L6", "n": 80, "band": [0.84, 1.00], "fracs": {"E": 0.84, "PV": 0.08, "SST": 0.05, "VIP": 0.03}},
        ],
    },
}


def build_species_pseudogenome(species: str) -> PseudoGenome:
    """Build and validate a ``pseudogenome_v1`` ``PseudoGenome`` for ``mouse``, ``macaque``, or ``human``."""
    key = species.strip().lower()
    if key not in SPECIES_SCAFFOLDS:
        raise ValueError(f"Unknown species {species!r}; expected one of {tuple(SPECIES_SCAFFOLDS)}")
    spec = SPECIES_SCAFFOLDS[key]
    layers = []
    for ly in spec["layers"]:
        fracs = dict(ly["fracs"])
        tol = {k: [max(0.0, round(v - 0.04, 4)), min(1.0, round(v + 0.04, 4))] for k, v in fracs.items()}
        layers.append({
            "name": ly["name"],
            "n_neurons": int(ly["n"]),
            "depth_band": list(ly["band"]),
            "cell_type_fractions": fracs,
            "fraction_tolerance": tol,
            "geometry": {
                "distribution": "uniform_random",
                "x_range": [0.0, 1.0],
                "y_range": [0.0, 1.0],
                "value_tag": "relative",
            },
        })
    gdict: dict[str, Any] = {
        "schema_version": "pseudogenome_v1",
        "name": f"jdna-species-{key}-scaffold",
        "description": (
            f"{spec['description']} "
            "[qualitative_laminar_scaffold=true; quantitative_cell_fraction=false; "
            "quantitative_connectivity=false; value_tag=relative]"
        ),
        "development_parameters": {"fraction_jitter_sigma": 0.01},
        "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0},
        "areas": [
            {
                "name": spec["area"],
                "pose": {"plane": "xy", "rotation_deg": 0.0, "translation": [0.0, 0.0, 0.0], "value_tag": "relative"},
                "layers": layers,
                "inter_connections": [
                    {"source_layer": "L4", "source_neuron_type": "E", "target_layer": "L2_3", "target_neuron_type": "E", "mechanism": "AMPA"},
                    {"source_layer": "L2_3", "source_neuron_type": "E", "target_layer": "L5", "target_neuron_type": "E", "mechanism": "AMPA"},
                    {"source_layer": "L2_3", "source_neuron_type": "PV", "target_layer": "L2_3", "target_neuron_type": "E", "mechanism": "GABA_A"},
                    {"source_layer": "L2_3", "source_neuron_type": "VIP", "target_layer": "L2_3", "target_neuron_type": "SST", "mechanism": "GABA_A"},
                    {"source_layer": "L5", "source_neuron_type": "E", "target_layer": "L6", "target_neuron_type": "E", "mechanism": "AMPA"},
                    {"source_layer": "L6", "source_neuron_type": "E", "target_layer": "L4", "target_neuron_type": "E", "mechanism": "AMPA"},
                ],
            }
        ],
        "area_connections": [],
    }
    pg = pseudogenome_from_dict(gdict)
    validate_genome(pg)
    return pg


def _compact_genome_bytes(pg: PseudoGenome) -> int:
    raw = pg.to_dict() if hasattr(pg, "to_dict") else json.loads(json.dumps(pg.__dict__, default=str))
    # Strip verbose description text when measuring compact structural genome size
    structural = {
        "schema_version": raw.get("schema_version"),
        "name": raw.get("name"),
        "areas": raw.get("areas"),
        "area_connections": raw.get("area_connections"),
        "development_parameters": raw.get("development_parameters"),
    }
    return len(json.dumps(structural, separators=(",", ":"), sort_keys=True).encode("utf-8"))


def _layer_cell_type_fractions(layer: Any) -> dict[str, float]:
    """Read normalized per-type fractions from a developed jaxfne Layer."""
    neuron_types = list(getattr(layer, "neuron_types", None) or ())
    if neuron_types:
        if all(nt is not None and getattr(nt, "fraction", None) is not None for nt in neuron_types):
            raw = {str(nt.name): max(0.0, float(nt.fraction)) for nt in neuron_types}
            tot = sum(raw.values())
            if tot > 0.0:
                return {k: v / tot for k, v in raw.items()}
        names = [str(nt.name) for nt in neuron_types if nt is not None]
        if names:
            even = 1.0 / len(names)
            return {name: even for name in names}
    fallback = getattr(layer, "cell_type_fractions", None) or {}
    if fallback:
        raw = {str(k): max(0.0, float(v)) for k, v in fallback.items()}
        tot = sum(raw.values())
        if tot > 0.0:
            return {k: v / tot for k, v in raw.items()}
    return {}


def _allocate_counts_largest_remainder(n_total: int, fracs: dict[str, float]) -> dict[str, int]:
    """Allocate integer neuron counts per cell type summing exactly to n_total."""
    if n_total <= 0 or not fracs:
        return {}
    exact = {k: float(n_total) * float(v) for k, v in fracs.items()}
    floored = {k: int(math.floor(val)) for k, val in exact.items()}
    rem = int(n_total) - sum(floored.values())
    if rem > 0:
        order = sorted(exact.keys(), key=lambda k: (exact[k] - floored[k], k), reverse=True)
        for k in order[:rem]:
            floored[k] += 1
    return floored


def _count_cell_types(tensor: Any) -> dict[str, int]:
    counts: dict[str, int] = {"E": 0, "PV": 0, "SST": 0, "VIP": 0}
    for area in tensor.areas:
        for layer in area.layers:
            n_ly = int(layer.n_neurons)
            fracs = _layer_cell_type_fractions(layer)
            alloc = _allocate_counts_largest_remainder(n_ly, fracs)
            for ct, cnt in alloc.items():
                counts[ct] = counts.get(ct, 0) + int(cnt)
    return counts


def decompress_species_genome(
    species: str,
    *,
    scale_n: float = 1.0,
    dev_seed: int = 7100,
) -> dict[str, Any]:
    """Validate, develop, optionally ``ScaleN``-augment, and verify deterministic replay."""
    pg = build_species_pseudogenome(species)
    nt1 = develop(pg, int(dev_seed))
    nt2 = develop(pg, int(dev_seed))
    sha1 = phenotype_sha256(nt1)
    sha2 = phenotype_sha256(nt2)
    if sha1 != sha2:
        raise RuntimeError(f"Non-deterministic JDNA develop for species={species!r}")

    if float(scale_n) != 1.0:
        nt_final, _ = augment(nt1, AugmentationSpec(transforms=(ScaleN(float(scale_n)),)))
    else:
        nt_final = nt1
    total_neurons = int(sum(layer.n_neurons for area in nt_final.areas for layer in area.layers))
    ct_counts = _count_cell_types(nt_final)
    g_bytes = _compact_genome_bytes(pg)
    # Approximate realized phenotype tensor payload in float32 bytes (positions + cell types)
    phenotype_approx_bytes = total_neurons * (3 * 4 + 4)
    return {
        "species": species.strip().lower(),
        "scale_n": float(scale_n),
        "dev_seed": int(dev_seed),
        "genome_rules_hash": str(genome_rules_hash(pg)),
        "phenotype_sha256": str(sha1),
        "deterministic_replay_ok": bool(sha1 == sha2),
        "genome_bytes": int(g_bytes),
        "total_neurons": total_neurons,
        "cell_type_counts": ct_counts,
        "bytes_per_neuron": float(g_bytes / max(1, total_neurons)),
        "expansion_factor": float(phenotype_approx_bytes / max(1, g_bytes)),
        "tensor": nt_final,
        "qualitative_laminar_scaffold": True,
    }


def species_tensor_to_integrated_column_config(
    decompressed: dict[str, Any],
    *,
    target_column_neurons: int = 60,
    duration_ms: float = 600.0,
) -> IntegratedColumnConfig:
    """Map a decompressed JDNA species phenotype into ``IntegratedColumnConfig`` proportions."""
    ct = decompressed["cell_type_counts"]
    tot = max(1, sum(int(v) for v in ct.values()))
    n_e = max(8, int(round(target_column_neurons * ct["E"] / tot)))
    n_pv = max(2, int(round(target_column_neurons * ct["PV"] / tot)))
    n_sst = max(2, int(round(target_column_neurons * ct["SST"] / tot)))
    n_vip = max(2, int(round(target_column_neurons * ct["VIP"] / tot)))
    return IntegratedColumnConfig(
        n_e=n_e,
        n_pv=n_pv,
        n_sst=n_sst,
        n_vip=n_vip,
        duration_ms=float(duration_ms),
        warmup_ms=min(100.0, 0.25 * float(duration_ms)),
    )
