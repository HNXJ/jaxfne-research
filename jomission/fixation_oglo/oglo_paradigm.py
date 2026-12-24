"""Canonical 12-condition OGLO paradigm generator and disjoint seed guards.

Builds directly on ``jomission.paradigm.conditions`` (CANONICAL_CONDITIONS):
  - A-family: AAAB (intact), AXAB (p2), AAXB (p3), AAAX (p4)
  - B-family: BBBA (intact), BXBA (p2), BBXA (p3), BBBX (p4)
  - R-family: RRRR (intact), RXRR (p2), RRXR (p3), RRRX (p4)

Disjoint seed namespaces (strictly separated from Fixation-GLO 2018..2042):
  - OGLO_DEV_SEEDS_8  = [3018..3025] (authorized for Stage 0 blind screen only)
  - OGLO_CONF_SEEDS_8 = [3027..3034] (RESERVED; requires explicit owner order)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from jomission.paradigm.conditions import (
    CANONICAL_CONDITIONS,
    STIMULUS_A,
    STIMULUS_B,
    STIMULUS_OMITTED,
    STIMULUS_R,
    validate_conditions,
)

TOKEN_A: int = 0
TOKEN_B: int = 1
TOKEN_X: int = 2

OGLO_DEV_SEEDS_8: list[int] = [3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]
OGLO_CONF_SEEDS_8: list[int] = [3027, 3028, 3029, 3030, 3031, 3032, 3033, 3034]

# Permanently locked/retired Fixation-GLO & S1-S8 seeds — forbidden in Fixation-OGLO.
_FORBIDDEN_GLO_SEEDS: frozenset[int] = frozenset(
    [1377] + list(range(2018, 2026)) + [2026] + list(range(2027, 2035)) + list(range(2035, 2043))
)

# Omission code per trial: 0 = intact, 1 = p2, 2 = p3, 3 = p4.
OMIT_CODE_INTACT: int = 0
OMIT_CODE_P2: int = 1
OMIT_CODE_P3: int = 2
OMIT_CODE_P4: int = 3
OMIT_CODE_TO_NAME: dict[int, str] = {
    0: "intact",
    1: "p2",
    2: "p3",
    3: "p4",
}

_FAMILY_BY_OMIT: dict[str, dict[int, str]] = {
    "A": {0: "AAAB", 1: "AXAB", 2: "AAXB", 3: "AAAX"},
    "B": {0: "BBBA", 1: "BXBA", 2: "BBXA", 3: "BBBX"},
    "R": {0: "RRRR", 1: "RXRR", 2: "RRXR", 3: "RRRX"},
}


def validate_oglo_dev_seeds(seeds: list[int]) -> None:
    """Fail-closed guard allowing only OGLO_DEV_SEEDS_8 in Stage 0."""
    if not seeds:
        raise ValueError("Seed list must be non-empty.")
    overlap_glo = sorted(set(seeds) & _FORBIDDEN_GLO_SEEDS)
    if overlap_glo:
        raise ValueError(f"Forbidden Fixation-GLO seeds detected in OGLO: {overlap_glo}")
    overlap_conf = sorted(set(seeds) & set(OGLO_CONF_SEEDS_8))
    if overlap_conf:
        raise ValueError(
            f"Reserved OGLO_CONF_SEEDS_8 detected in Stage 0 dev run: {overlap_conf}. "
            "Confirmation seeds require separate explicit owner authorization."
        )
    non_dev = sorted(set(seeds) - set(OGLO_DEV_SEEDS_8))
    if non_dev:
        raise ValueError(f"Unexpected non-dev seeds for Stage 0: {non_dev}")


def _encode_condition(cond_name: str, rng: np.random.Generator) -> np.ndarray:
    """Encode one CANONICAL_CONDITIONS entry to length-4 int32 tokens (0=A, 1=B, 2=X)."""
    seq = CANONICAL_CONDITIONS[cond_name]["sequence"]
    out = np.empty(4, dtype=np.int32)
    for idx, sym in enumerate(seq):
        if sym == STIMULUS_A:
            out[idx] = TOKEN_A
        elif sym == STIMULUS_B:
            out[idx] = TOKEN_B
        elif sym == STIMULUS_OMITTED:
            out[idx] = TOKEN_X
        elif sym == STIMULUS_R:
            out[idx] = int(rng.integers(0, 2))
        else:
            raise ValueError(f"Unknown canonical stimulus symbol: {sym!r}")
    return out


def generate_oglo_12cond_block(
    seeds: list[int],
    block_type: str,
    n_tr: int,
    offset: int,
    *,
    omission_frac_each: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate stratified, counterbalanced 12-condition OGLO sequences.

    Parameters
    ----------
    seeds:
        Seed list (length ``S``).
    block_type:
        One of ``"habituation"`` (100% intact A/B), ``"main"`` (stratified A/B
        intact/p2/p3/p4), ``"ctrl_warmup"`` (100% intact RRRR), ``"ctrl"``
        (stratified RRRR/RXRR/RRXR/RRRX).
    n_tr:
        Number of trials per seed.
    offset:
        RNG seed offset ensuring independent draws across blocks.
    omission_frac_each:
        Fraction of trials assigned to each omission position (``p2``, ``p3``,
        ``p4``) in ``main`` and ``ctrl`` blocks (default ``0.10`` -> ``70/10/10/10``).

    Returns
    -------
    tokens:
        ``int32`` array of shape ``(n_tr, S, 4)`` with values in ``{0=A, 1=B, 2=X}``.
    omit_codes:
        ``int32`` array of shape ``(n_tr, S)`` with values in ``{0=intact, 1=p2, 2=p3, 3=p4}``.
    """
    check = validate_conditions()
    if not check["valid"]:
        raise RuntimeError(f"Canonical conditions invalid: {check['issues']}")

    S = len(seeds)
    tokens = np.zeros((n_tr, S, 4), dtype=np.int32)
    omit_codes = np.zeros((n_tr, S), dtype=np.int32)

    for si, sv in enumerate(seeds):
        rng = np.random.default_rng(int(sv) + int(offset))
        main_fam = "A" if si % 2 == 0 else "B"

        if block_type == "habituation":
            codes = np.zeros(n_tr, dtype=np.int32)
            fam = main_fam
        elif block_type == "ctrl_warmup":
            codes = np.zeros(n_tr, dtype=np.int32)
            fam = "R"
        elif block_type in {"main", "ctrl"}:
            fam = main_fam if block_type == "main" else "R"
            n_each = int(round(n_tr * omission_frac_each))
            n_intact = n_tr - 3 * n_each
            if n_intact < 1 or n_each < 1:
                raise ValueError(
                    f"Invalid stratified counts for n_tr={n_tr}, "
                    f"omission_frac_each={omission_frac_each}: intact={n_intact}, each={n_each}"
                )
            codes = np.concatenate([
                np.full(n_intact, OMIT_CODE_INTACT, dtype=np.int32),
                np.full(n_each, OMIT_CODE_P2, dtype=np.int32),
                np.full(n_each, OMIT_CODE_P3, dtype=np.int32),
                np.full(n_each, OMIT_CODE_P4, dtype=np.int32),
            ])
            rng.shuffle(codes)
        else:
            raise ValueError(f"Unknown block_type: {block_type!r}")

        omit_codes[:, si] = codes
        for ti in range(n_tr):
            cond_name = _FAMILY_BY_OMIT[fam][int(codes[ti])]
            tokens[ti, si, :] = _encode_condition(cond_name, rng)

    return tokens, omit_codes


def summarize_oglo_block(tokens: np.ndarray, omit_codes: np.ndarray) -> dict[str, Any]:
    """Return compact count checks for a generated OGLO block."""
    return {
        "shape": list(tokens.shape),
        "n_intact_per_seed": [int(np.sum(omit_codes[:, si] == 0)) for si in range(tokens.shape[1])],
        "n_p2_per_seed": [int(np.sum(omit_codes[:, si] == 1)) for si in range(tokens.shape[1])],
        "n_p3_per_seed": [int(np.sum(omit_codes[:, si] == 2)) for si in range(tokens.shape[1])],
        "n_p4_per_seed": [int(np.sum(omit_codes[:, si] == 3)) for si in range(tokens.shape[1])],
    }
