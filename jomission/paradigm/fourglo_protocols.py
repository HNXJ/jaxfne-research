"""Fixation-FourGLO 4-stimulus omission-free oddball & SSA paradigm protocol.

Alphabet: {A, B, C, D} (0, 45, 90, 135 deg).
Separates:
  - Pure SSA: ``AAAA - ABCD`` (adaptation without deviance)
  - Expected-change LO: ``AAAB - ABCD`` (regular change vs many-standards)
  - Global repeat-oddball GO: ``AAAA - AAAB`` (unexpected repetition)
  - Novel-identity oddball GO: ``AAAC - AAAB`` (unexpected novel identity)
"""
from __future__ import annotations

import numpy as np

FOURGLO_ALPHABET: tuple[str, ...] = ("A", "B", "C", "D")
FOURGLO_TOK_IDX: dict[str, int] = {tok: i for i, tok in enumerate(FOURGLO_ALPHABET)}
FOURGLO_DEV_SEEDS_8: list[int] = [5018, 5019, 5020, 5021, 5022, 5023, 5024, 5025]
FOURGLO_LOCKED_SEEDS_8: list[int] = [5027, 5028, 5029, 5030, 5031, 5032, 5033, 5034]

_FORBIDDEN_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2057),
    (3018, 3034),
    (4018, 4034),
    (5027, 5034),
    (6027, 6034),
    (7027, 7034),
)


def validate_fourglo_dev_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"Fixation-FourGLO: seed {sv} forbidden (overlaps [{lo}..{hi}])")


def assert_fourglo_omission_free(sequences: list[tuple[str, ...]]) -> None:
    """Enforce strict omission firewall: zero 'X' / omitted tokens permitted."""
    for seq in sequences:
        for tok in seq:
            if tok == "X" or tok not in FOURGLO_ALPHABET:
                raise RuntimeError(f"FOURGLO OMISSION FIREWALL VIOLATION or invalid token: {tok!r} in {seq!r}")


def generate_fourglo_block(
    block_type: str,
    n_trials: int,
    *,
    seed: int,
) -> list[tuple[str, str, str, str]]:
    """Generate omission-free 4-stimulus sequences for FourGLO blocks."""
    validate_fourglo_dev_seeds([seed])
    rng = np.random.default_rng(int(seed))
    seqs: list[tuple[str, str, str, str]] = []
    if block_type == "habituation":
        seqs = [("A", "A", "A", "B") for _ in range(int(n_trials))]
    elif block_type == "main":
        for _ in range(int(n_trials)):
            r = rng.random()
            if r < 0.60:
                seqs.append(("A", "A", "A", "B"))  # standard expected change
            elif r < 0.80:
                seqs.append(("A", "A", "A", "A"))  # global repeat oddball
            else:
                seqs.append(("A", "A", "A", "C"))  # novel-identity global oddball
    elif block_type == "many_standards":
        # Equiprobable non-repeating 4-stimulus control (ABCD permutations)
        for _ in range(int(n_trials)):
            perm = list(FOURGLO_ALPHABET)
            rng.shuffle(perm)
            seqs.append((perm[0], perm[1], perm[2], perm[3]))
    elif block_type == "R4":
        for _ in range(int(n_trials)):
            idx = rng.integers(0, 4, size=4)
            seqs.append(tuple(FOURGLO_ALPHABET[int(i)] for i in idx))  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unknown FourGLO block_type {block_type!r}")
    assert_fourglo_omission_free(seqs)
    return seqs


def encode_fourglo_stream(
    sequences: list[tuple[str, str, str, str]],
    *,
    dt_ms: float = 5.0,
    slot_ms: float = 500.0,
) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """Encode FourGLO sequences as ``(T, 4)`` sensory stream + ``p4`` window spans."""
    n_slot = int(round(slot_ms / dt_ms))
    trial_len = 8 * n_slot  # p1 d1 p2 d2 p3 d3 p4 d4
    stream = np.zeros((len(sequences) * trial_len, 4), dtype=np.float32)
    p4_spans: list[tuple[int, int, str]] = []
    for ti, seq in enumerate(sequences):
        base = ti * trial_len
        for pos, tok in enumerate(seq):
            s0 = base + (2 * pos) * n_slot
            stream[s0 : s0 + n_slot, FOURGLO_TOK_IDX[tok]] = 1.0
        p4_s0 = base + 6 * n_slot
        p4_spans.append((p4_s0, p4_s0 + n_slot, "".join(seq)))
    return stream, p4_spans
