"""Omission (Paper III) two-context protocol and rate-level reference model (OPEN-86).

Contexts ``AAAA`` (H_A) and ``AAAB`` (H_B) share the prefix ``AAA``; a trial omitted at slot 4 is
``AAAO``. ``RULED`` names the fields set by HN on 2026-12-24 and 2026-12-25; ``CHOSEN`` names the fields
set by the agent, with the reason for each value. Specification:
``docs/subprojects/omission/OMISSION_SETTINGS_AMENDMENT_2026-12-25.md``.

No spiking network and no empirical omission data are used here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from jomission.paradigm.epochs import DELAY_SLOT_MS, FIXATION_DURATION_MS, STIMULUS_SLOT_MS
from jomission.paradigm.fourglo_protocols import _FORBIDDEN_RANGES

OMISSION_DEV_SEEDS_8: list[int] = [8018, 8019, 8020, 8021, 8022, 8023, 8024, 8025]
# Lineage OM-SPK-2: 8018 is spent on the OM-SPK-1 pilot, 8026 takes its place. 8027-8034 are locked by another programme.
OM_SPK_2_SEEDS: list[int] = [8019, 8020, 8021, 8022, 8023, 8024, 8025, 8026]
# Lineage OM-SPK-2B: the repeat with new seeds.
OM_SPK_2B_SEEDS: list[int] = [8035, 8036, 8037, 8038, 8039, 8040, 8041, 8042]

RULED: dict[str, str] = {
    "omitted_fraction": "D-OM-1",
    "cue": "D-OM-2",
    "force": "D-OM-2",
    "on_ms": "D-OM-3",
    "off_ms": "D-OM-3",
    "contexts": "equal shares, learned in separate blocks",
    "block_trials": "40 trials, 6 omitted (2026-12-25)",
    "lead_in_trials": "no omission in the first 8 trials (2026-12-25)",
    "omission_removes": "an omitted slot delivers neither cue nor force (2026-12-25)",
}
CHOSEN: dict[str, str] = {
    "impulse": "keeps the cancelling command inside the plant bound |u_i| <= 6",
    "iti_ms": "same inter-trial interval as FixationBoatConfig",
}

V_FORCE: dict[str, np.ndarray] = {
    "A": np.array([1.0, 1.0]) / math.sqrt(2.0),
    "B": np.array([-1.0, 1.0]) / math.sqrt(2.0),
}


@dataclass(frozen=True)
class OmissionProtocol:
    omitted_fraction: float = 0.15
    cue: bool = True
    force: bool = True
    on_ms: float = STIMULUS_SLOT_MS
    off_ms: float = DELAY_SLOT_MS
    contexts: tuple[str, str] = ("AAAA", "AAAB")
    block_trials: int = 40
    lead_in_trials: int = 8
    omission_removes: str = "cue_and_force"  # or "force_only"
    impulse: float = 2.5
    iti_ms: float = 2000.0
    fix_ms: float = FIXATION_DURATION_MS
    dt_ms: float = 1.0
    u_max: float = 6.0

    def __post_init__(self) -> None:
        if self.omission_removes not in {"cue_and_force", "force_only"}:
            raise ValueError(f"unknown omission_removes: {self.omission_removes!r}")
        n = self.block_trials * self.omitted_fraction
        if abs(n - round(n)) > 1e-9 or round(n) < 1:
            raise ValueError(f"{self.block_trials} trials cannot hold exactly {self.omitted_fraction:.0%} omissions")
        if 2 * round(n) - 1 > self.block_trials - self.lead_in_trials:
            raise ValueError("too few trials after the lead-in to keep omissions apart")

    @property
    def n_omitted(self) -> int:
        return round(self.block_trials * self.omitted_fraction)

    @property
    def soa_ms(self) -> float:
        return self.on_ms + self.off_ms

    @property
    def trial_ms(self) -> float:
        return self.fix_ms + 4.0 * self.soa_ms

    def onset_ms(self, slot: int) -> float:
        """Onset of slot 1..4 from trial start."""
        return self.fix_ms + (slot - 1) * self.soa_ms

    def times_ms(self) -> np.ndarray:
        return np.arange(round(self.trial_ms / self.dt_ms)) * self.dt_ms

    def slot_mask(self, slot: int) -> np.ndarray:
        t = self.times_ms()
        return (t >= self.onset_ms(slot)) & (t < self.onset_ms(slot) + self.on_ms)


def validate_omission_seed(seed: int) -> None:
    """Accept the omission development seeds only; name the clash for locked or claimed seeds."""
    if any(lo <= int(seed) <= hi for lo, hi in _FORBIDDEN_RANGES):
        raise RuntimeError(f"omission protocol: seed {seed} is locked, retired or used by another programme")
    if int(seed) not in {*OMISSION_DEV_SEEDS_8, *OM_SPK_2_SEEDS, *OM_SPK_2B_SEEDS}:
        raise RuntimeError(f"omission protocol: seed {seed} is not an omission development seed")


def generate_blocks(p: OmissionProtocol, n_blocks: int, *, seed: int) -> list[list[str]]:
    """Alternating context blocks in equal number; the seed's parity picks the first context.

    Omissions (slot 4) have an exact count per block, never fall in the lead-in and are never adjacent.
    """
    validate_omission_seed(seed)
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("equal shares need an even number of blocks (>= 2)")
    rng = np.random.default_rng(seed)
    order = p.contexts if seed % 2 == 0 else p.contexts[::-1]
    k = p.n_omitted
    blocks = []
    for b in range(n_blocks):
        ctx = order[b % 2]
        # Draw k places from a line shortened by k-1, then widen by one per pick: uniform and non-adjacent.
        picks = np.sort(rng.choice(p.block_trials - p.lead_in_trials - (k - 1), size=k, replace=False))
        omitted = set((picks + np.arange(k) + p.lead_in_trials).tolist())
        blocks.append([ctx[:3] + "O" if i in omitted else ctx for i in range(p.block_trials)])
    return blocks


def generate_control_block(p: OmissionProtocol, *, seed: int) -> list[str]:
    """Matched-history control ``R_3 O``: prefix ``AAA``, then A or B in equal number, or an omission."""
    omitted = [s[3] == "O" for s in generate_blocks(p, 2, seed=seed)[0]]
    n = p.block_trials - p.n_omitted
    fourth = np.random.default_rng([seed, 1]).permutation(["A"] * (n - n // 2) + ["B"] * (n // 2)).tolist()
    return ["AAAO" if o else "AAA" + fourth.pop() for o in omitted]


def trial_force(p: OmissionProtocol, seq: str) -> np.ndarray:
    """External force (T, 2): a half-sine of integral ``impulse`` in each delivered slot."""
    t = p.times_ms()
    out = np.zeros((t.size, 2))
    if p.force:
        peak = p.impulse * np.pi / (2.0 * p.on_ms / 1000.0)
        for j, ch in enumerate(seq, start=1):
            if ch != "O":
                m = p.slot_mask(j)
                out[m] = peak * np.sin(np.pi * (t[m] - p.onset_ms(j)) / p.on_ms)[:, None] * V_FORCE[ch]
    return out


def trial_cue(p: OmissionProtocol, seq: str, context: str) -> np.ndarray:
    """Sensory cue (T, 2), channels A and B: on for the whole slot, coincident with the force."""
    out = np.zeros((p.times_ms().size, 2))
    if p.cue:
        for j, ch in enumerate(seq, start=1):
            if ch == "O":
                if p.omission_removes == "cue_and_force":
                    continue
                ch = context[j - 1]
            out[p.slot_mask(j), "AB".index(ch)] = 1.0
    return out


def simulate_plant(
    p: OmissionProtocol,
    force: np.ndarray,
    predicted_force: np.ndarray | None = None,
    *,
    kp: float = 4.0,
    kd: float = 3.0,
    beta: float = 0.5,
) -> dict[str, np.ndarray]:
    """Plant of spec section 1 under ``u = -kp x - kd v - predicted_force``, clipped to ``|u_i| <= u_max``."""
    dt = p.dt_ms / 1000.0
    x, v = np.zeros(2), np.zeros(2)
    xs, us = np.zeros_like(force), np.zeros_like(force)
    pred = np.zeros_like(force) if predicted_force is None else predicted_force
    for k in range(force.shape[0]):
        u = np.clip(-(kp * x + kd * v) - pred[k], -p.u_max, p.u_max)
        xs[k], us[k] = x, u
        v = v + dt * (-beta * v + u + force[k])
        x = x + dt * v
    return {"x": xs, "u": us}


def omission_impulse(p: OmissionProtocol, u: np.ndarray) -> np.ndarray:
    """``[E_A, E_B]`` of spec section 3 over the fourth slot (``T_w = T_p``)."""
    imp = u[p.slot_mask(4)].sum(axis=0) * p.dt_ms / 1000.0
    return np.array([-V_FORCE["A"] @ imp, -V_FORCE["B"] @ imp])


def phase_bank(p: OmissionProtocol, taus_s: tuple[float, float, float] = (0.80, 1.60, 2.50)) -> np.ndarray:
    """Seven-state bank of the 2026-12-10 verification: driven by slots 1-3 only, reset every trial."""
    dt = p.dt_ms / 1000.0
    w = 2.0 * np.pi / (p.soa_ms / 1000.0)
    a, b, c = (1.0 / tau for tau in taus_s)
    A = np.zeros((7, 7))
    A[0:2, 0:2] = [[-a, -w], [w, -a]]
    A[2:4, 2:4] = [[-b, -w / 2], [w / 2, -b]]
    A[4, 4] = -c
    A[5:7, 5:7] = [[-c, -w / 4], [w / 4, -c]]
    B = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    drive = trial_force(replace(p, impulse=1.0, force=True), "AAAO") @ V_FORCE["A"]
    z, out = np.zeros(7), np.zeros((drive.size, 7))
    for k, s in enumerate(drive):
        z = z + dt * (A @ z + B * s)
        out[k] = z
    return out


def context_memory(p: OmissionProtocol, trials: list[str], tau_s: float = 12.0) -> np.ndarray:
    """Context state at slot-4 onset of each trial, from earlier slot-4 events only (no context label).

    A step of +1 (A) or -1 (B) arrives at the end of each delivered fourth slot and decays with ``tau_s``.
    """
    on_s = p.on_ms / 1000.0
    period_s = (p.trial_ms + p.iti_ms) / 1000.0
    z, out = 0.0, np.zeros(len(trials))
    for i, seq in enumerate(trials):
        z *= math.exp(-(period_s - on_s) / tau_s)
        out[i] = z
        z = z * math.exp(-on_s / tau_s) + {"A": 1.0, "B": -1.0, "O": 0.0}[seq[3]]
    return out


class SharedReadout:
    """One linear readout of the predicted force, shared by both contexts and frozen after ``fit``.

    Features are the phase bank, the bank gated by the context state, and optionally the cue.
    ``cue_gates_memory`` adds the memory features while a cue is on, so the readout can use the cue as a
    signal that a force is present.
    """

    def __init__(
        self,
        p: OmissionProtocol,
        *,
        use_cue: bool,
        use_context: bool = True,
        cue_gates_memory: bool = False,
        taus_s: tuple[float, float, float] = (0.80, 1.60, 2.50),
    ) -> None:
        if cue_gates_memory and not use_cue:
            raise ValueError("cue_gates_memory needs use_cue=True")
        self.p, self.use_cue, self.use_context = p, use_cue, use_context
        self.cue_gates_memory = cue_gates_memory
        self.bank = phase_bank(p, taus_s)
        self.W: np.ndarray | None = None

    def _features(self, seq: str, context: str, z_ctx: float) -> np.ndarray:
        gate = math.tanh(5.0 * z_ctx) if self.use_context else 0.0
        parts = [self.bank, self.bank * gate]
        if self.use_cue:
            cue = trial_cue(self.p, seq, context)
            if self.cue_gates_memory:
                parts += [x * cue.sum(axis=1, keepdims=True) for x in parts]
            parts.append(cue)
        return np.hstack(parts)

    def fit(self, blocks: list[list[str]], ridge: float = 1e-6) -> SharedReadout:
        G, H = 0.0, 0.0
        for seq, ctx, z in labelled_trials(self.p, blocks):
            F = self._features(seq, ctx, z)
            G, H = G + F.T @ F, H + F.T @ trial_force(self.p, seq)
        self.W = np.linalg.solve(G + ridge * np.eye(len(G)), H)
        return self

    def predict(self, seq: str, context: str, z_ctx: float) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("fit the readout first")
        return self._features(seq, context, z_ctx) @ self.W


def labelled_trials(p: OmissionProtocol, blocks: list[list[str]]) -> list[tuple[str, str, float]]:
    """``(sequence, context, context state)`` per trial.

    The context label draws the cue of a force-only omission and sorts results; it is never a feature.
    """
    trials = [s for b in blocks for s in b]
    labels = [b[0] for b in blocks for _ in b]
    return list(zip(trials, labels, context_memory(p, trials).tolist()))


def compensation_matrix(ro: SharedReadout, blocks: list[list[str]]) -> np.ndarray:
    """``M_ij`` of spec section 4.4 over every omitted trial (rows H_A, H_B; columns A, B)."""
    omitted = [t for t in labelled_trials(ro.p, blocks) if t[0][3] == "O"]
    return np.array([mean_omission_impulse(ro, [t for t in omitted if t[1] == c]) for c in ro.p.contexts])


def mean_omission_impulse(ro: SharedReadout, omitted: list[tuple[str, str, float]]) -> np.ndarray:
    """Mean ``[E_A, E_B]`` over omitted ``(sequence, context, context state)`` trials."""
    return np.mean([
        omission_impulse(ro.p, simulate_plant(ro.p, trial_force(ro.p, seq), ro.predict(seq, ctx, z))["u"])
        for seq, ctx, z in omitted
    ], axis=0)
