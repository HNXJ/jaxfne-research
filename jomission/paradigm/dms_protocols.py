"""Fixation-DMS (Delayed Match-to-Sample) working-memory & distractor paradigm protocol.

Timeline per trial:
  FX (500 ms) -> Sample S in {A,B,C,D} (500 ms) -> Delay (1500 ms; clean or mid-delay distractor X != S)
  -> Test T in {A,B,C,D} (500 ms; 50% match T==S, 50% non-match T!=S) -> ITI (500 ms).
Zero omissions permitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DMS_ALPHABET: tuple[str, ...] = ("A", "B", "C", "D")
DMS_TOK_IDX: dict[str, int] = {tok: i for i, tok in enumerate(DMS_ALPHABET)}
DMS_DEV_SEEDS_8: list[int] = [6018, 6019, 6020, 6021, 6022, 6023, 6024, 6025]
DMS_LOCKED_SEEDS_8: list[int] = [6027, 6028, 6029, 6030, 6031, 6032, 6033, 6034]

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


def validate_dms_dev_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"Fixation-DMS: seed {sv} forbidden (overlaps [{lo}..{hi}])")


@dataclass(frozen=True)
class DmsTrialSpec:
    sample: str
    distractor: str | None
    test: str
    is_match: int


def generate_dms_block(
    n_trials: int,
    *,
    seed: int,
    with_distractor: bool = False,
) -> list[DmsTrialSpec]:
    """Generate balanced 50/50 match/non-match DMS trials."""
    validate_dms_dev_seeds([seed])
    rng = np.random.default_rng(int(seed))
    trials: list[DmsTrialSpec] = []
    for ti in range(int(n_trials)):
        sample = DMS_ALPHABET[int(rng.integers(0, 4))]
        others = [c for c in DMS_ALPHABET if c != sample]
        distractor = others[int(rng.integers(0, 3))] if with_distractor else None
        is_match = 1 if (ti % 2 == 0) else 0
        test = sample if is_match else others[int(rng.integers(0, 3))]
        trials.append(DmsTrialSpec(sample=sample, distractor=distractor, test=test, is_match=is_match))
    rng.shuffle(trials)
    return trials


def encode_dms_stream(
    trials: list[DmsTrialSpec],
    *,
    dt_ms: float = 5.0,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Encode DMS trials into ``(T, 4)`` sensory stream and window indices."""
    n_fx = int(round(500.0 / dt_ms))
    n_s = int(round(500.0 / dt_ms))
    n_d1 = int(round(500.0 / dt_ms))
    n_dx = int(round(500.0 / dt_ms))
    n_d2 = int(round(500.0 / dt_ms))
    n_t = int(round(500.0 / dt_ms))
    n_iti = int(round(500.0 / dt_ms))
    trial_len = n_fx + n_s + n_d1 + n_dx + n_d2 + n_t + n_iti
    stream = np.zeros((len(trials) * trial_len, 4), dtype=np.float32)
    meta: list[dict[str, int]] = []
    for ti, tr in enumerate(trials):
        b = ti * trial_len
        s0 = b + n_fx
        dx0 = s0 + n_s + n_d1
        d2_0 = dx0 + n_dx
        t0 = d2_0 + n_d2
        stream[s0 : s0 + n_s, DMS_TOK_IDX[tr.sample]] = 1.0
        if tr.distractor is not None:
            stream[dx0 : dx0 + n_dx, DMS_TOK_IDX[tr.distractor]] = 1.0
        stream[t0 : t0 + n_t, DMS_TOK_IDX[tr.test]] = 1.0
        meta.append({
            "sample_idx": DMS_TOK_IDX[tr.sample],
            "test_idx": DMS_TOK_IDX[tr.test],
            "is_match": tr.is_match,
            "late_delay_start": d2_0,
            "late_delay_end": t0,
            "test_start": t0,
            "test_end": t0 + n_t,
        })
    return stream, meta
