"""Reusable macaque cortical area x layer x cell-class population tensors & factorized architecture.

Constructs explicit 6-layer (L1..L6) and 4-module (L1, S=L2+L3, M=L4, D=L5+L6) population tensors
from Chen et al. (2023) Table S5 (mmc5.xlsx, 3 monkeys pooled, CC BY 4.0) and monkey #1 portal
Cell Summation exports (n=1 provisional, Clopper-Pearson counting-noise CIs only).

Separates empirical population composition strictly from connectivity, synaptic strength,
receptor kinetics, morphology/dipole geometry, and compartment targeting via
`FactorizedCorticalArchitecture`.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scipy.stats import beta

from jomission.anatomy.chen2023 import (
    CONFLICT_7A_AREAS,
    DEFAULT_SOURCE_DIR,
    FIXATION_TARGET_AREAS,
    VISUAL_TARGET_AREAS,
    load_mmc5_densities,
)

DEFAULT_PORTAL_DIR = Path("/mnt/d/_sources_open38/chen2023_portal")
LAYERS_6 = ("L1", "L2", "L3", "L4", "L5", "L6")
PORTAL_LAYER_KEYS = {"L1": "l1", "L2": "l2", "L3": "l3", "L4": "l4", "L5": "l5", "L6": "l6"}
MODULES_4 = {"L1": ("L1",), "S": ("L2", "L3"), "M": ("L4",), "D": ("L5", "L6")}
CANONICAL_18_AREAS: tuple[str, ...] = VISUAL_TARGET_AREAS + FIXATION_TARGET_AREAS[:9]
# Note: VISUAL_TARGET_AREAS (12) + FIXATION_TARGET_AREAS[:6] (6: LIPd, LIPv, 8Ad, 8Av, 46d, 46v) + F1, F2, F7 = 21;
# keep exact 18 canonical areas matching JaxFNE anatomy_chen2023.py:
CANONICAL_MACAQUE_18_AREAS: tuple[str, ...] = (
    "V1", "V2", "V3d", "V3v", "V4", "V4v", "MT", "MST", "TEO",
    "LIPd", "LIPv", "8Ad", "8Av", "46d", "46v", "F1", "F2", "F7",
)
AGRANULAR_AREAS = frozenset({"F1", "F2", "F7"})

_SUBCLASSES = ("SST", "PVALB", "PV_CHC", "VIP", "VIP_RELN")
_FILE_RE = re.compile(r"cell_summation_monkey_f001_(SST|PVALB|PV_CHC|VIP|VIP_RELN)\.(\d+)\.csv$")

# Laminar projection priors for classes lacking direct portal CSVs (Fig. 5A, Chen 2023):
# RELN enriched in L1/L2; LAMP5 enriched in L1/L2/L3. Used ONLY to project mmc5 area totals.
_RELN_LAMINAR_WEIGHTS = {"L1": 0.60, "L2": 0.25, "L3": 0.10, "L4": 0.02, "L5": 0.02, "L6": 0.01}
_LAMP5_LAMINAR_WEIGHTS = {"L1": 0.25, "L2": 0.30, "L3": 0.25, "L4": 0.10, "L5": 0.05, "L6": 0.05}

_FORBIDDEN_POPULATION_KEYS = frozenset({
    "weight", "w_mech", "g_nS", "weight_nS", "target_compartment", "compartment",
    "dipole", "z_apical", "tau_ms", "p_connect", "delay_ms",
})


def _clopper_pearson_ratio_ci(a: int, b: int, level: float = 0.95) -> tuple[float | None, float | None]:
    """95% CI for a/b from Clopper-Pearson interval on a/(a+b); counting noise only."""
    n = a + b
    if n == 0 or b == 0:
        return (None, None)
    q = (1.0 - level) / 2.0
    lo = float(beta.ppf(q, a, n - a + 1)) if a > 0 else 0.0
    hi = float(beta.ppf(1.0 - q, a + 1, n - a))
    return (lo / (1.0 - lo) if lo < 1.0 else None, hi / (1.0 - hi) if hi < 1.0 else None)


def _clopper_pearson_prop_ci(a: int, n: int, level: float = 0.95) -> tuple[float | None, float | None]:
    """95% CI for proportion a/n; counting noise only."""
    if n == 0:
        return (None, None)
    q = (1.0 - level) / 2.0
    lo = float(beta.ppf(q, a, n - a + 1)) if a > 0 else 0.0
    hi = float(beta.ppf(1.0 - q, a + 1, n - a)) if a < n else 1.0
    return (lo, hi)


def _read_portal_csv(path: Path) -> dict[str, int]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if rows[0] != ["region", "Cell Count"]:
        raise ValueError(f"{path.name}: unexpected header {rows[0]}")
    out: dict[str, int] = {}
    for region, val in rows[1:]:
        out[region] = int(val)
    return out


def load_portal_6layer_counts(portal_dir: Path = DEFAULT_PORTAL_DIR) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Load 87 GABA cluster exports and all-cell export from monkey_f001 portal cache."""
    cluster_dir = portal_dir / "clusters"
    all_csv = portal_dir / "cell_summation_monkey_f001_ALL.csv"
    counts: dict[str, dict[str, int]] = {s: defaultdict(int) for s in _SUBCLASSES}
    n_files = 0
    for f in sorted(cluster_dir.iterdir()):
        m = _FILE_RE.search(f.name)
        if not m:
            continue
        sub = m.group(1)
        n_files += 1
        for region, value in _read_portal_csv(f).items():
            counts[sub][region] += value
    if n_files != 87:
        raise RuntimeError(f"Expected 87 GABA cluster CSVs in {cluster_dir}, found {n_files}")
    all_cells = _read_portal_csv(all_csv)
    return counts, all_cells


def _glu_subclass_layer_weights(glu_subclasses: dict[str, float], present_layers: tuple[str, ...]) -> dict[str, float]:
    """Project mmc5 Glu layer-preference subclasses (L2..L6) onto present layers (L1=0.0)."""
    weights = {layer: 0.0 for layer in present_layers}
    for sub, dens in glu_subclasses.items():
        # e.g. "L2/3/4" -> ["L2", "L3", "L4"]
        parts = [f"L{p.lstrip('L')}" for p in sub.split("/")]
        valid = [p for p in parts if p in weights]
        if not valid:
            # Fallback to nearest infragranular if e.g. L4-only in agranular area
            valid = [p for p in ("L3", "L5") if p in weights]
        share = dens / len(valid)
        for p in valid:
            weights[p] += share
    tot = sum(weights.values())
    return {k: (v / tot if tot > 0 else 0.0) for k, v in weights.items()}


def _project_weighted_dict(prior: dict[str, float], present_layers: tuple[str, ...]) -> dict[str, float]:
    sub = {k: prior[k] for k in present_layers}
    tot = sum(sub.values())
    return {k: v / tot for k, v in sub.items()}


def build_macaque_population_tensor(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    portal_dir: Path = DEFAULT_PORTAL_DIR,
    areas: tuple[str, ...] = CANONICAL_MACAQUE_18_AREAS + CONFLICT_7A_AREAS,
) -> dict[str, Any]:
    """Build explicit area x layer (6L + 4-module) x cell-class population tensor."""
    mmc5 = load_mmc5_densities(source_dir)["by_region"]
    counts, all_cells = load_portal_6layer_counts(portal_dir)

    area_entries: dict[str, Any] = {}
    for area in areas:
        if area not in mmc5:
            raise KeyError(f"Area {area!r} missing from mmc5.xlsx")
        rec_mmc5 = mmc5[area]
        present_layers = tuple(
            l for l in LAYERS_6
            if f"{area}-{PORTAL_LAYER_KEYS[l]}" in all_cells
        )
        missing_layers = [l for l in LAYERS_6 if l not in present_layers]
        if area in AGRANULAR_AREAS and "L4" not in missing_layers:
            raise ValueError(f"Agranular area {area!r} unexpectedly has L4 in portal export")

        area_n_all = all_cells.get(area, 0)
        layer_n_all_sum = sum(all_cells[f"{area}-{PORTAL_LAYER_KEYS[l]}"] for l in present_layers)
        coverage_ratio = layer_n_all_sum / area_n_all if area_n_all > 0 else 0.0

        # Step 1: Measured n=1 6-layer GABA & n_all
        layers_6_out: dict[str, Any] = {}
        layer_gaba_shares: dict[str, dict[str, float]] = {s: {} for s in _SUBCLASSES}
        for sub in _SUBCLASSES:
            tot_sub = sum(counts[sub].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) for l in present_layers)
            for l in present_layers:
                c_val = counts[sub].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0)
                layer_gaba_shares[sub][l] = c_val / tot_sub if tot_sub > 0 else 0.0

        # Step 2: Project mmc5 3-monkey area densities across present layers so area neuronal sum matches mmc5
        glu_w = _glu_subclass_layer_weights(rec_mmc5["density_per_mm2"]["glu_subclasses"], present_layers)
        reln_w = _project_weighted_dict(_RELN_LAMINAR_WEIGHTS, present_layers)
        lamp5_w = _project_weighted_dict(_LAMP5_LAMINAR_WEIGHTS, present_layers)
        area_comp = rec_mmc5["neuronal_composition"]

        # Weight each class's area fraction by its layer allocation so sum_l mass(c, l) == area_comp[c]
        layer_masses: dict[str, dict[str, float]] = {}
        for l in present_layers:
            mass = {
                "E": area_comp["E"] * glu_w[l],
                "PV": area_comp["PV"] * layer_gaba_shares["PVALB"][l],
                "SST": area_comp["SST"] * layer_gaba_shares["SST"][l],
                "VIP": area_comp["VIP_total"] * (
                    0.5 * (layer_gaba_shares["VIP"][l] + layer_gaba_shares["VIP_RELN"][l])
                ),
                "CHC": area_comp["CHC"] * layer_gaba_shares["PV_CHC"][l],
                "LAMP5": area_comp["LAMP5"] * lamp5_w[l],
                "RELN": area_comp["RELN"] * reln_w[l],
            }
            # Refine VIP split using exact VIP vs VIP_RELN layer counts combined
            vip_l = counts["VIP"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) + counts["VIP_RELN"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0)
            vip_tot_area = sum(
                counts["VIP"].get(f"{area}-{PORTAL_LAYER_KEYS[k]}", 0) + counts["VIP_RELN"].get(f"{area}-{PORTAL_LAYER_KEYS[k]}", 0)
                for k in present_layers
            )
            mass["VIP"] = area_comp["VIP_total"] * (vip_l / vip_tot_area if vip_tot_area > 0 else 0.0)
            layer_masses[l] = mass

        for l in LAYERS_6:
            if l not in present_layers:
                layers_6_out[l] = None
                continue
            pkey = f"{area}-{PORTAL_LAYER_KEYS[l]}"
            n_all_l = all_cells[pkey]
            sst_l = counts["SST"].get(pkey, 0)
            pv_l = counts["PVALB"].get(pkey, 0)
            chc_l = counts["PV_CHC"].get(pkey, 0)
            vip_l = counts["VIP"].get(pkey, 0) + counts["VIP_RELN"].get(pkey, 0)
            r_lo, r_hi = _clopper_pearson_ratio_ci(sst_l, pv_l)
            pv_prop_lo, pv_prop_hi = _clopper_pearson_prop_ci(pv_l, pv_l + sst_l)

            m_l = layer_masses[l]
            tot_m_l = sum(m_l.values())
            simplex_l = {k: (v / tot_m_l if tot_m_l > 0 else 0.0) for k, v in m_l.items()}

            layers_6_out[l] = {
                "n_all_prop_n1": n_all_l / layer_n_all_sum if layer_n_all_sum > 0 else 0.0,
                "portal_n1_gaba_per_all": {
                    "SST": sst_l / n_all_l if n_all_l > 0 else 0.0,
                    "PV": pv_l / n_all_l if n_all_l > 0 else 0.0,
                    "CHC": chc_l / n_all_l if n_all_l > 0 else 0.0,
                    "VIP_total": vip_l / n_all_l if n_all_l > 0 else 0.0,
                },
                "sst_over_pv_n1": sst_l / pv_l if pv_l > 0 else None,
                "sst_over_pv_ci95_counting": [r_lo, r_hi],
                "pv_over_pv_plus_sst_n1": pv_l / (pv_l + sst_l) if (pv_l + sst_l) > 0 else None,
                "pv_over_pv_plus_sst_ci95_counting": [pv_prop_lo, pv_prop_hi],
                "derived_neuronal_simplex": simplex_l,
                "derived_neuronal_share_of_area": tot_m_l,
                "epistemic_tags": {
                    "n_all_prop_n1": "MEASURED_N1_PORTAL",
                    "portal_n1_gaba": "MEASURED_N1_PORTAL",
                    "derived_neuronal_simplex": "DERIVED_HYBRID_N3_N1",
                    "between_animal_status": "UNKNOWN_OPEN84",
                },
            }

        # Step 3: 4-module aggregation (L1, S=L2+L3, M=L4, D=L5+L6)
        modules_4_out: dict[str, Any] = {}
        for mod, m_layers in MODULES_4.items():
            active = [l for l in m_layers if l in present_layers]
            if not active:
                modules_4_out[mod] = None
                continue
            sst_m = sum(counts["SST"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) for l in active)
            pv_m = sum(counts["PVALB"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) for l in active)
            chc_m = sum(counts["PV_CHC"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) for l in active)
            vip_m = sum(
                counts["VIP"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0) + counts["VIP_RELN"].get(f"{area}-{PORTAL_LAYER_KEYS[l]}", 0)
                for l in active
            )
            n_all_m = sum(all_cells[f"{area}-{PORTAL_LAYER_KEYS[l]}"] for l in active)
            r_lo, r_hi = _clopper_pearson_ratio_ci(sst_m, pv_m)
            mass_m = {
                k: sum(layer_masses[l][k] for l in active)
                for k in ("E", "PV", "SST", "VIP", "CHC", "LAMP5", "RELN")
            }
            tot_m = sum(mass_m.values())
            modules_4_out[mod] = {
                "layers": active,
                "n_all_prop_n1": n_all_m / layer_n_all_sum if layer_n_all_sum > 0 else 0.0,
                "sst_over_pv_n1": sst_m / pv_m if pv_m > 0 else None,
                "sst_over_pv_ci95_counting": [r_lo, r_hi],
                "pv_over_pv_plus_sst_n1": pv_m / (pv_m + sst_m) if (pv_m + sst_m) > 0 else None,
                "chc_over_pv_n1": chc_m / pv_m if pv_m > 0 else None,
                "vip_over_all_n1": vip_m / n_all_m if n_all_m > 0 else None,
                "derived_neuronal_simplex": {k: v / tot_m for k, v in mass_m.items()},
                "derived_neuronal_share_of_area": tot_m,
            }

        # Verify area-level neuronal conservation residual
        recon_area = {
            k: sum(layer_masses[l][k] for l in present_layers)
            for k in ("E", "PV", "SST", "VIP", "CHC", "LAMP5", "RELN")
        }
        max_recon_err = max(
            abs(recon_area["E"] - area_comp["E"]),
            abs(recon_area["PV"] - area_comp["PV"]),
            abs(recon_area["SST"] - area_comp["SST"]),
            abs(recon_area["VIP"] - area_comp["VIP_total"]),
            abs(recon_area["CHC"] - area_comp["CHC"]),
            abs(recon_area["LAMP5"] - area_comp["LAMP5"]),
            abs(recon_area["RELN"] - area_comp["RELN"]),
        )

        area_entries[area] = {
            "status": "CONFLICT_7A_QUARANTINED" if area in CONFLICT_7A_AREAS else "CANONICAL_MAPPED",
            "agranular": area in AGRANULAR_AREAS,
            "present_layers": list(present_layers),
            "missing_layers": missing_layers,
            "portal_layer_coverage_ratio": coverage_ratio,
            "mmc5_area_neuronal_composition": area_comp,
            "area_conservation_max_err": max_recon_err,
            "layers_6": layers_6_out,
            "modules_4": modules_4_out,
        }

    return {
        "schema": "jomission.macaque_population_tensor.v1",
        "provenance": {
            "source": "Chen et al. (2023), Cell 186:3726-3743, doi:10.1016/j.cell.2023.06.009",
            "mmc5_license": "CC BY 4.0 (3 monkeys pooled)",
            "portal_n_animals": 1,
            "portal_animal_id": "monkey_f001 (119 sections)",
            "between_animal_uncertainty": "UNKNOWN_OPEN84",
            "direct_glu_per_layer_counts": "UNKNOWN (projected from mmc5 Glu layer-preference subclasses with L1=0.0)",
        },
        "areas": area_entries,
    }


@dataclass(frozen=True)
class FactorizedCorticalArchitecture:
    """Explicit separation of empirical population composition from model assumptions."""

    area: str
    population: dict[str, Any] = field(metadata={"epistemic_role": "EMPIRICAL_CONSTRAINT"})
    connectivity: dict[str, Any] = field(metadata={"epistemic_role": "MODEL_ASSUMPTION"})
    synaptic_strength: dict[str, Any] = field(metadata={"epistemic_role": "MODEL_ASSUMPTION"})
    receptor_kinetics: dict[str, Any] = field(metadata={"epistemic_role": "MODEL_ASSUMPTION"})
    morphology_dipole: dict[str, Any] = field(metadata={"epistemic_role": "BIOPHYSICAL_STRUCTURE"})
    compartment_targeting: dict[str, Any] = field(metadata={"epistemic_role": "BIOPHYSICAL_STRUCTURE"})

    def assert_factorized(self) -> None:
        """Verify empirical population slot contains zero weight, targeting, kinetics, or dipole keys."""
        def _scan(obj: Any, path: str) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k) in _FORBIDDEN_POPULATION_KEYS:
                        raise ValueError(
                            f"Factorization violation: empirical population contains non-population key {k!r} at {path}"
                        )
                    _scan(v, f"{path}.{k}")
            elif isinstance(obj, (list, tuple)):
                for idx, item in enumerate(obj):
                    _scan(item, f"{path}[{idx}]")

        _scan(self.population, "population")
