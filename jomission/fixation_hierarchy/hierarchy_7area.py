"""Vectorized 7-area laminar cortical hierarchy (V1->V2->V4->TEO->LIP->FEF->PFC).

Shared engine for:
  - Fixation-GLO 7-area WX v2 (N_FEAT = 2, omission-free)
  - Fixation-OGLO 7-area Stage 6 (N_FEAT = 2, blind omissions, calibrated Schmitt-IOI)
  - Fixation-FourGLO v1 (N_FEAT = 4, SSA vs expected-change vs novel-identity GO)
  - Fixation-DMS v1 (N_FEAT = 4, NMDA + STF working memory + DA D1 distractor resistance)

Zero oracle flags (``use_is_stim_flag = False``), zero slot clocks, zero trial resets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from jomission.fixation_hierarchy.gain_budget import AREAS_7

GLO_7AREA_DEV_8: list[int] = [2060, 2061, 2062, 2063, 2064, 2065, 2066, 2067]
OGLO_7AREA_DEV_8: list[int] = [4050, 4051, 4052, 4053, 4054, 4055, 4056, 4057]

_FORBIDDEN_GLO7: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2057),
    (3018, 3034),
    (4018, 4034),
    (5027, 5034),
    (6027, 6034),
    (7027, 7034),
)

_FORBIDDEN_OGLO7: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2057),
    (3018, 3034),
    (4018, 4034),
    (5027, 5034),
    (6027, 6034),
    (7027, 7034),
)


def _check_seeds(seeds: list[int], forbidden: tuple[tuple[int, int], ...], label: str) -> None:
    if not seeds:
        raise ValueError(f"{label}: seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in forbidden:
            if lo <= sv <= hi:
                raise RuntimeError(f"{label}: seed {sv} forbidden (overlaps retired/locked [{lo}..{hi}])")


def validate_glo7_dev_seeds(seeds: list[int]) -> None:
    _check_seeds(seeds, _FORBIDDEN_GLO7, "Fixation-GLO-7Area")


def validate_oglo7_dev_seeds(seeds: list[int]) -> None:
    _check_seeds(seeds, _FORBIDDEN_OGLO7, "Fixation-OGLO-7Area")


@dataclass(frozen=True)
class Hierarchy7Config:
    """Configuration for the 7-area laminar cortical hierarchy."""

    areas: tuple[str, ...] = AREAS_7
    n_feat: int = 2
    dt_ms: float = 5.0
    scale_n: float = 1.0
    v1_ms_scale: float = 1.0
    v1_ss_scale: float = 1.0
    use_std: bool = True
    use_nmda: bool = True
    use_stf: bool = False
    use_context_pe: bool = True
    # Backward-compatible Fixation Automata v2 upgrades (default False -> exact v1/Stage6/6b parity)
    use_transition_predictor: bool = False
    use_wm_hierarchy_gate: bool = False
    # Backward-compatible Fixation Automata v3 upgrades (default False -> exact v1/v2/Stage6/6b/6c parity)
    use_dual_pathway_pe: bool = False
    use_dms_calibrated_gate: bool = False
    use_omit_persev_cancel: bool = False
    # Backward-compatible Fixation Automata v4 upgrades (default False -> exact v1/v2/v3 parity)
    use_dms_dynamic_gate: bool = False
    use_stf_aware_omit_v4: bool = False
    # Backward-compatible Fixation Automata v5 upgrade (default False -> exact v1..v4 parity)
    use_subcritical_wm_v5: bool = False
    # Backward-compatible Fixation Automata v6 upgrade (default False -> exact v1..v5 parity)
    use_subcritical_gate_v6: bool = False
    # Calibrated causal Schmitt-IOI tracker (for OGLO)
    schmitt_on_th: float = 0.80
    schmitt_off_th: float = 0.04
    schmitt_refr_frac: float = 0.55
    schmitt_eta_t: float = 0.35
    schmitt_t_init_s: float = 0.70
    # Strict firewalls
    use_is_stim_flag: bool = False
    empirical_omission_data_accessed: bool = False
