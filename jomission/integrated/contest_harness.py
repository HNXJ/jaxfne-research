"""Autonomous Discovery Contest 2 Harness — Distractor-Resistant DMS + DA D1.

Implements ``docs/programme/SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md``:
  - Compact structural byte counter & numeric constant counter (strips names/defaults)
  - Open append-only JSONL ledger
  - Deterministic SHA-256 hash-derived 7 hidden seeds from the closed public ledger
  - Mandatory noncompensatory pass gates including ``d -> d+2`` Fano-factor scale-up gate
  - Exact tie-free Mann-Whitney U ROC-AUC vs null 0.50 + shuffled-label negative control
  - Decoupled DA D1 self-NMDA stabilization vs uniform lateral inhibition test
"""
from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import rankdata

from jomission.integrated.core import (
    _float_key_bits,
    _freeze_static_value,
    _thaw_static_value,
    _unfloat_key_bits,
)
from jomission.paradigm.dms_protocols import (
    DmsTrialSpec,
    encode_dms_stream,
)

CONTEST2_PUBLIC_SEEDS: list[int] = [9101, 9102]
_FORBIDDEN_CONTEST_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2067),
    (3018, 3034),
    (4018, 4057),
    (5018, 5034),
    (6018, 6034),
    (7018, 7034),
    (8018, 8034),
    (9018, 9034),
)


def _is_forbidden_seed(sv: int) -> bool:
    return any(lo <= sv <= hi for lo, hi in _FORBIDDEN_CONTEST_RANGES)


def score_genome_bytes(genome: dict[str, Any]) -> tuple[int, int]:
    """Return ``(structural_bytes, n_numeric_constants)`` ignoring names/notes."""
    stripped = {k: v for k, v in genome.items() if k not in ("name", "notes", "parent", "author")}
    compact = json.dumps(stripped, separators=(",", ":"), sort_keys=True)
    n_bytes = len(compact.encode("utf-8"))

    def _count_nums(obj: Any) -> int:
        if isinstance(obj, bool):
            return 0
        if isinstance(obj, (int, float)):
            return 1
        if isinstance(obj, dict):
            return sum(_count_nums(v) for v in obj.values())
        if isinstance(obj, list):
            return sum(_count_nums(v) for v in obj)
        return 0

    return n_bytes, _count_nums(stripped)


def derive_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = 7,
    lo: int = 9200,
    hi: int = 9999,
) -> list[int]:
    """Derive ``n_hidden`` unique seeds deterministically from SHA-256 of closed public ledger."""
    payload = json.dumps(ledger_entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    span = hi - lo + 1
    out: list[int] = []
    counter = 0
    while len(out) < int(n_hidden):
        h = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        val = lo + (int.from_bytes(h[:4], "big") % span)
        counter += 1
        if val not in out and not _is_forbidden_seed(val):
            out.append(val)
    return out


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    u_stat = float(np.sum(ranks[y == 1])) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


@dataclass(frozen=True)
class DmsContestCandidate:
    name: str
    parent: str
    notes: str
    genome: dict[str, Any]


_DMS_V1_FLOAT_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("g_nmda", 0.0),
    ("self_nmda_boost", 1.0),
    ("lat_inh", 0.18),
    ("da_d1_gate", 0.0),
    ("tau_nmda_ms", 480.0),
    ("tau_stf_ms", 1600.0),
    ("stf_reinstate_gain", 0.0),
    ("wta_self_protect", 0.0),
)
_DMS_V1_BOOL_DEFAULTS: tuple[tuple[str, bool], ...] = (
    ("use_stf", False),
    ("balanced_1_over_sqrt_n", True),
    ("bistable_attractor", False),
    ("sensory_buffer", False),
)


def _extract_genome_params(
    genome: dict[str, Any],
    float_defaults: tuple[tuple[str, float], ...],
    bool_defaults: tuple[tuple[str, bool], ...],
) -> dict[str, float | bool]:
    params: dict[str, float | bool] = {}
    for name, default in float_defaults:
        params[name] = float(genome.get(name, default))
    for name, default in bool_defaults:
        params[name] = bool(genome.get(name, default))
    return params


def _build_dms_wm_batch_fn(params: dict[str, float | bool], scale_n: float):
    """Build an uncached ``jax.jit(jax.vmap(_single))`` for Contest 2 (v1)."""
    dt_ms = 5.0
    g_nmda = jnp.float32(params["g_nmda"])
    use_stf = jnp.float32(1.0 if params["use_stf"] else 0.0)
    self_nmda_boost = jnp.float32(params["self_nmda_boost"])
    lat_inh = jnp.float32(params["lat_inh"])
    da_d1_gate = jnp.float32(params["da_d1_gate"])
    tau_nmda_ms = float(params["tau_nmda_ms"])
    tau_stf_ms = float(params["tau_stf_ms"])
    balanced_scale = bool(params["balanced_1_over_sqrt_n"])
    # Contest 2b optional biophysical working-memory extensions (default False/0 -> exact v1 parity)
    bistable_attractor = bool(params["bistable_attractor"])
    sensory_buffer = bool(params["sensory_buffer"])
    stf_reinstate_gain = jnp.float32(params["stf_reinstate_gain"])
    wta_self_protect = jnp.float32(params["wta_self_protect"])

    dec_e = jnp.float32(np.exp(-dt_ms / 18.0))
    dec_nmda = jnp.float32(np.exp(-dt_ms / max(50.0, tau_nmda_ms)))
    dec_stf = jnp.float32(np.exp(-dt_ms / max(100.0, tau_stf_ms)))
    dec_adapt = jnp.float32(np.exp(-dt_ms / 1400.0))
    noise_sd = jnp.float32(0.55 / np.sqrt(scale_n) if balanced_scale else 0.55 * np.sqrt(scale_n))

    def _single(key: jax.Array, st: jax.Array) -> jax.Array:
        init = (
            jnp.full((4,), 4.5, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.full((4,), 0.15, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),  # slow endogenous WM adaptation (no trial resets)
            key,
        )

        def _step(carry, u_t):
            r_f, s_n, u_stf, r_sens, w_wm, rng = carry
            rng, k1 = jax.random.split(rng)
            nz = jax.random.normal(k1, (4,), dtype=jnp.float32) * noise_sd

            # Fast transient sensory buffer (does not overwrite persistent attractor directly)
            r_sens_n = r_sens * dec_e + (1.0 - dec_e) * u_t

            # Selective self-NMDA stabilization protects active sample slot against mid-delay distractor
            stf_factor = jnp.where(use_stf > 0.5, 0.35 + 0.65 * u_stf, 1.0)
            wm_strength = jnp.max(u_stf)
            input_gate = 1.0 - da_d1_gate * jnp.clip((wm_strength - 0.35) / 0.45, 0.0, 0.65)
            ff_raw = r_sens_n if sensory_buffer else u_t

            if bistable_attractor:
                # Brunel-Wang (2001) UP-state basin shielding with endogenous slow adaptation:
                # holds sample through the 1.5 s delay while shielding distractors, then relaxes
                # naturally across the ITI+FX gap before the next trial's sample arrives.
                s_eff = jnp.maximum(0.0, s_n - 0.55 * w_wm)
                wm_up = jnp.max(s_eff) > 0.28
                is_active_slot = s_eff == jnp.max(s_eff)
                shield = jnp.where(wm_up & (~is_active_slot), 1.0 - jnp.clip(wta_self_protect, 0.0, 0.98), 1.0)
                ff_in = 11.0 * ff_raw * input_gate * shield
                bistable_gate = jax.nn.sigmoid((s_eff - 0.25) / 0.10)
                rec = g_nmda * self_nmda_boost * bistable_gate * s_eff * stf_factor * 11.0
                # Endogenous adaptation builds up slowly on the sustained UP slot so it self-terminates after delay
                adapt_term = 6.2 * w_wm
            else:
                ff_in = 9.5 * ff_raw * jnp.where(jnp.max(u_t) > 0.5, input_gate, 1.0)
                rec = g_nmda * self_nmda_boost * s_n * stf_factor * 7.5
                adapt_term = jnp.float32(0.0)

            # Mongillo-Barak-Tsodyks (2008) silent-calcium reinstatement drive
            reinstate = stf_reinstate_gain * jnp.maximum(0.0, u_stf - 0.25) * 4.5
            mean_other = (jnp.sum(r_f) - r_f) / 3.0
            inh = lat_inh * jnp.maximum(0.0, mean_other - 4.5)
            target = jnp.clip(4.0 + ff_in + rec + reinstate - inh - adapt_term + nz, 0.5, 19.5)
            r_n = target + (r_f - target) * dec_e

            act = jnp.clip((r_n - 4.5) / 12.0, 0.0, 1.4)
            sn_n = jnp.clip(s_n * dec_nmda + (1.0 - dec_nmda) * act * 1.15, 0.0, 1.4)
            stf_n = jnp.clip(u_stf * dec_stf + (1.0 - dec_stf) * (0.15 + 0.85 * act), 0.1, 1.0)
            w_wm_n = jnp.clip(w_wm * dec_adapt + (1.0 - dec_adapt) * jnp.maximum(0.0, act - 0.25) * 1.25, 0.0, 1.2)
            return (r_n, sn_n, stf_n, r_sens_n, w_wm_n, rng), r_n

        _, r_seq = jax.lax.scan(_step, init, st)
        return r_seq

    return jax.jit(jax.vmap(_single))


@functools.lru_cache(maxsize=64)
def _get_compiled_dms_wm_batch(
    params_key: Any,
    scale_n_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(_single))`` callable for Contest 2 (v1)."""
    _ = (use_x64, backend)
    return _build_dms_wm_batch_fn(_thaw_static_value(params_key), _unfloat_key_bits(scale_n_bits))


def _simulate_dms_wm_batch(
    seeds: list[int],
    stim_arr: np.ndarray,
    genome: dict[str, Any],
    *,
    scale_n: float = 1.0,
) -> np.ndarray:
    """Fast vectorized 4-channel working-memory + distractor circuit matching genome parameters."""
    stims = jnp.asarray(stim_arr, dtype=jnp.float32)  # (S, T, 4)
    params = _extract_genome_params(genome, _DMS_V1_FLOAT_DEFAULTS, _DMS_V1_BOOL_DEFAULTS)
    jit_fn = _get_compiled_dms_wm_batch(
        _freeze_static_value(params),
        _float_key_bits(scale_n),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    return np.asarray(jit_fn(keys, stims), dtype=np.float64)


def _score_trials(r_pfc: np.ndarray, meta: list[dict[str, int]], *, shuffle: bool = False, rng_seed: int = 0) -> tuple[float, float]:
    y_match = np.array([m["is_match"] for m in meta], dtype=np.int32)
    y_sample = np.array([m["sample_idx"] for m in meta], dtype=np.int32)
    scores = np.zeros(len(meta), dtype=np.float64)
    preds = np.zeros(len(meta), dtype=np.int32)
    for i, m in enumerate(meta):
        dv = np.mean(r_pfc[m["late_delay_start"] : m["late_delay_end"]], axis=0)
        preds[i] = int(np.argmax(dv))
        scores[i] = float(dv[m["test_idx"]] - np.mean(np.delete(dv, m["test_idx"])))
    if shuffle:
        rng = np.random.default_rng(rng_seed)
        y_match = rng.permutation(y_match)
        y_sample = rng.permutation(y_sample)
    return _roc_auc_binary(y_match, scores), float(np.mean(preds == y_sample))


def _gen_dms_safe(n_trials: int, seed: int, with_distractor: bool) -> list[DmsTrialSpec]:
    """Generate balanced 50/50 DMS trials using any valid non-forbidden contest seed."""
    if _is_forbidden_seed(int(seed)):
        raise RuntimeError(f"Contest 2: seed {seed} forbidden")
    rng = np.random.default_rng(int(seed))
    alphabet = ("A", "B", "C", "D")
    trials: list[DmsTrialSpec] = []
    for ti in range(int(n_trials)):
        sample = alphabet[int(rng.integers(0, 4))]
        others = [c for c in alphabet if c != sample]
        distractor = others[int(rng.integers(0, 3))] if with_distractor else None
        is_match = 1 if (ti % 2 == 0) else 0
        test = sample if is_match else others[int(rng.integers(0, 3))]
        trials.append(DmsTrialSpec(sample=sample, distractor=distractor, test=test, is_match=is_match))
    rng.shuffle(trials)
    return trials


def evaluate_dms_contest_candidate(
    cand: DmsContestCandidate,
    seeds: list[int],
    *,
    n_trials: int = 32,
    check_scaleup: bool = True,
) -> dict[str, Any]:
    for s in seeds:
        if _is_forbidden_seed(int(s)):
            raise RuntimeError(f"Contest 2: seed {s} forbidden")

    clean_s, clean_m, dist_s, dist_m = [], [], [], []
    for sv in seeds:
        tc = _gen_dms_safe(n_trials, sv + 1000, False)
        sc, mc = encode_dms_stream(tc, dt_ms=5.0)
        clean_s.append(sc)
        clean_m.append(mc)
        td = _gen_dms_safe(n_trials, sv + 2000, True)
        sd, md = encode_dms_stream(td, dt_ms=5.0)
        dist_s.append(sd)
        dist_m.append(md)

    clean_arr = np.stack(clean_s, axis=0)
    dist_arr = np.stack(dist_s, axis=0)

    r_clean = _simulate_dms_wm_batch(seeds, clean_arr, cand.genome, scale_n=1.0)
    r_dist = _simulate_dms_wm_batch(seeds, dist_arr, cand.genome, scale_n=1.0)

    c_accs, d_accs, d_aucs, sh_aucs = [], [], [], []
    for si in range(len(seeds)):
        _, ca = _score_trials(r_clean[si], clean_m[si])
        da, dacc = _score_trials(r_dist[si], dist_m[si])
        sa, _ = _score_trials(r_dist[si], dist_m[si], shuffle=True, rng_seed=seeds[si] + 555)
        c_accs.append(ca)
        d_accs.append(dacc)
        d_aucs.append(da)
        sh_aucs.append(sa)

    mean_rate = float(np.mean(r_dist))
    ff_scale4 = 1.0
    if check_scaleup:
        r_s4 = _simulate_dms_wm_batch(seeds, dist_arr, cand.genome, scale_n=4.0)
        # Approximate group count Fano factor over 50 ms bins (10 steps at dt=5ms)
        nb = r_s4.shape[1] // 10
        binned = np.mean(r_s4[:, : nb * 10, :].reshape(len(seeds), nb, 10, 4), axis=2) * 0.5
        ff_per = np.var(binned, axis=1) / np.maximum(1e-6, np.mean(binned, axis=1))
        ff_scale4 = float(np.mean(ff_per))

    clean_acc = float(np.mean(c_accs))
    dist_acc = float(np.mean(d_accs))
    dist_auc = float(np.mean(d_aucs))
    shuf_auc = float(np.mean(sh_aucs))
    n_bytes, n_nums = score_genome_bytes(cand.genome)

    gates = {
        "clean_acc_ge_0p70": bool(clean_acc >= 0.70),
        "dist_acc_ge_0p45": bool(dist_acc >= 0.45),
        "dist_auc_ge_0p75": bool(dist_auc >= 0.75),
        "shuf_auc_in_0p40_0p60": bool(0.40 <= shuf_auc <= 0.60),
        "calm_rates_1_20_hz": bool(1.0 <= mean_rate <= 20.0),
        "scaleup_ff_lt_8": bool(ff_scale4 < 8.0),
    }
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "structural_bytes": n_bytes,
        "n_numeric_constants": n_nums,
        "clean_acc_mean": clean_acc,
        "dist_acc_mean": dist_acc,
        "dist_auc_mean": dist_auc,
        "shuf_auc_mean": shuf_auc,
        "mean_rate_hz": mean_rate,
        "scaleup_ff_scale4": ff_scale4,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def append_contest_ledger(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Contest 2b (v2): strict admissibility bounds, cooperative NMDA Hill gating,
# continuous slow adaptation, distractor/carryover diagnostics, and mandatory
# scale-up paired-t >= 4.0 gate (SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md).
# All v1 definitions above remain untouched for backward compatibility.
# ---------------------------------------------------------------------------

CONTEST2B_PUBLIC_SEEDS: list[int] = [9111, 9112]

_CONTEST2B_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "g_nmda": (0.0, 2.5),
    "self_nmda_boost": (0.0, 2.5),
    "lat_inh": (0.0, 4.0),
    "da_d1_gate": (0.0, 1.0),
    "tau_nmda_ms": (50.0, 1500.0),
    "tau_stf_ms": (100.0, 3000.0),
    "nmda_hill_n": (1.0, 4.0),
    "nmda_half": (0.15, 0.90),
    "g_adapt": (0.0, 1.5),
    "tau_adapt_ms": (400.0, 4000.0),
}
_CONTEST2B_BOOL_KEYS: frozenset[str] = frozenset({"use_stf", "balanced_1_over_sqrt_n"})
_CONTEST2B_ALLOWED_KEYS: frozenset[str] = frozenset(_CONTEST2B_FLOAT_BOUNDS) | _CONTEST2B_BOOL_KEYS


def validate_contest2b_genome(genome: dict[str, Any]) -> None:
    """Enforce strict physical admissibility bounds on a Contest 2b DMS genome."""
    if not isinstance(genome, dict):
        raise ValueError(f"Contest 2b genome must be a dict, got {type(genome).__name__}")
    unknown = set(genome) - _CONTEST2B_ALLOWED_KEYS
    if unknown:
        raise ValueError(f"Contest 2b genome contains unknown key(s): {sorted(unknown)}")
    for k, v in genome.items():
        if k in _CONTEST2B_BOOL_KEYS:
            if not isinstance(v, bool):
                raise ValueError(f"Contest 2b parameter {k!r} must be bool, got {type(v).__name__}")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Contest 2b parameter {k!r} must be numeric, got {type(v).__name__}")
            fv = float(v)
            lo, hi = _CONTEST2B_FLOAT_BOUNDS[k]
            if not np.isfinite(fv) or not (lo <= fv <= hi):
                raise ValueError(
                    f"Contest 2b parameter {k!r}={fv} outside admissible bounds [{lo}, {hi}]"
                )


_DMS_V2_FLOAT_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("g_nmda", 0.0),
    ("self_nmda_boost", 1.0),
    ("lat_inh", 0.18),
    ("da_d1_gate", 0.0),
    ("tau_nmda_ms", 480.0),
    ("tau_stf_ms", 1600.0),
    ("nmda_hill_n", 1.0),
    ("nmda_half", 0.50),
    ("g_adapt", 0.0),
    ("tau_adapt_ms", 1200.0),
)
_DMS_V2_BOOL_DEFAULTS: tuple[tuple[str, bool], ...] = (
    ("use_stf", False),
    ("balanced_1_over_sqrt_n", True),
)


def _build_dms_wm_batch_v2_fn(params: dict[str, float | bool], scale_n: float):
    """Build an uncached ``jax.jit(jax.vmap(_single))`` for Contest 2b (v2)."""
    dt_ms = 5.0
    g_nmda = jnp.float32(params["g_nmda"])
    use_stf = jnp.float32(1.0 if params["use_stf"] else 0.0)
    self_nmda_boost = jnp.float32(params["self_nmda_boost"])
    lat_inh = jnp.float32(params["lat_inh"])
    da_d1_gate = jnp.float32(params["da_d1_gate"])
    tau_nmda_ms = float(params["tau_nmda_ms"])
    tau_stf_ms = float(params["tau_stf_ms"])
    nmda_hill_n = float(params["nmda_hill_n"])
    nmda_half = float(params["nmda_half"])
    g_adapt = jnp.float32(params["g_adapt"])
    tau_adapt_ms = float(params["tau_adapt_ms"])
    balanced_scale = bool(params["balanced_1_over_sqrt_n"])

    use_hill = nmda_hill_n > 1.0
    hill_n_j = jnp.float32(nmda_hill_n)
    half_pow = jnp.float32(nmda_half ** nmda_hill_n)

    dec_e = jnp.float32(np.exp(-dt_ms / 18.0))
    dec_nmda = jnp.float32(np.exp(-dt_ms / max(50.0, tau_nmda_ms)))
    dec_stf = jnp.float32(np.exp(-dt_ms / max(100.0, tau_stf_ms)))
    dec_adapt = jnp.float32(np.exp(-dt_ms / max(400.0, tau_adapt_ms)))
    noise_sd = jnp.float32(0.55 / np.sqrt(scale_n) if balanced_scale else 0.55 * np.sqrt(scale_n))

    def _single(key: jax.Array, st: jax.Array) -> jax.Array:
        init = (
            jnp.full((4,), 4.5, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.full((4,), 0.15, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            key,
        )

        def _step(carry, u_t):
            r_f, s_n, u_stf, a_n, rng = carry
            rng, k1 = jax.random.split(rng)
            nz = jax.random.normal(k1, (4,), dtype=jnp.float32) * noise_sd

            stf_factor = jnp.where(use_stf > 0.5, 0.35 + 0.65 * u_stf, 1.0)
            wm_strength = jnp.max(u_stf)
            input_gate = 1.0 - da_d1_gate * jnp.clip((wm_strength - 0.35) / 0.45, 0.0, 0.65)
            ff_in = 9.5 * u_t * jnp.where(jnp.max(u_t) > 0.5, input_gate, 1.0)

            if use_hill:
                s_pos = jnp.maximum(s_n, 0.0)
                s_pow = jnp.power(s_pos, hill_n_j)
                rec_drive = s_pow / (s_pow + half_pow)
            else:
                rec_drive = s_n

            mean_other = (jnp.sum(r_f) - r_f) / 3.0
            rec = g_nmda * self_nmda_boost * rec_drive * stf_factor * 7.5
            inh = lat_inh * jnp.maximum(0.0, mean_other - 4.5)
            adapt = g_adapt * a_n * 6.0
            target = jnp.clip(4.0 + ff_in + rec - inh - adapt + nz, 0.5, 19.5)
            r_n = target + (r_f - target) * dec_e

            act = jnp.clip((r_n - 4.5) / 12.0, 0.0, 1.4)
            sn_n = jnp.clip(s_n * dec_nmda + (1.0 - dec_nmda) * act * 1.15, 0.0, 1.4)
            stf_n = jnp.clip(u_stf * dec_stf + (1.0 - dec_stf) * (0.15 + 0.85 * act), 0.1, 1.0)
            a_next = jnp.clip(a_n * dec_adapt + (1.0 - dec_adapt) * act, 0.0, 1.4)
            return (r_n, sn_n, stf_n, a_next, rng), r_n

        _, r_seq = jax.lax.scan(_step, init, st)
        return r_seq

    return jax.jit(jax.vmap(_single))


@functools.lru_cache(maxsize=64)
def _get_compiled_dms_wm_batch_v2(
    params_key: Any,
    scale_n_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(_single))`` callable for Contest 2b (v2)."""
    _ = (use_x64, backend)
    return _build_dms_wm_batch_v2_fn(_thaw_static_value(params_key), _unfloat_key_bits(scale_n_bits))


def _simulate_dms_wm_batch_v2(
    seeds: list[int],
    stim_arr: np.ndarray,
    genome: dict[str, Any],
    *,
    scale_n: float = 1.0,
) -> np.ndarray:
    """Vectorized 4-channel DMS working-memory circuit with optional NMDA Hill nonlinearity
    and continuous slow adaptation (zero trial-boundary resets or oracle signals).

    When ``nmda_hill_n == 1.0`` and ``g_adapt == 0.0``, dynamics reduce identically to v1
    ``_simulate_dms_wm_batch``.
    """
    validate_contest2b_genome(genome)
    stims = jnp.asarray(stim_arr, dtype=jnp.float32)  # (S, T, 4)
    params = _extract_genome_params(genome, _DMS_V2_FLOAT_DEFAULTS, _DMS_V2_BOOL_DEFAULTS)
    jit_fn = _get_compiled_dms_wm_batch_v2(
        _freeze_static_value(params),
        _float_key_bits(scale_n),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    return np.asarray(jit_fn(keys, stims), dtype=np.float64)


def _trial_diagnostics(
    r_pfc: np.ndarray,
    trials: list[DmsTrialSpec],
    meta: list[dict[str, int]],
    *,
    shuffle: bool = False,
    rng_seed: int = 0,
) -> dict[str, float]:
    alphabet = ("A", "B", "C", "D")
    idx_map = {c: i for i, c in enumerate(alphabet)}
    y_match = np.array([m["is_match"] for m in meta], dtype=np.int32)
    y_sample = np.array([m["sample_idx"] for m in meta], dtype=np.int32)
    scores = np.zeros(len(meta), dtype=np.float64)
    preds = np.zeros(len(meta), dtype=np.int32)
    n_dist_ovw = 0
    n_dist_tot = 0
    n_carry = 0
    n_carry_tot = 0

    for i, (tr, m) in enumerate(zip(trials, meta)):
        dv = np.mean(r_pfc[m["late_delay_start"] : m["late_delay_end"]], axis=0)
        preds[i] = int(np.argmax(dv))
        scores[i] = float(dv[m["test_idx"]] - np.mean(np.delete(dv, m["test_idx"])))
        if tr.distractor is not None:
            n_dist_tot += 1
            if preds[i] == idx_map[tr.distractor]:
                n_dist_ovw += 1
        if i > 0:
            prev_s = idx_map[trials[i - 1].sample]
            if prev_s != m["sample_idx"]:
                n_carry_tot += 1
                if preds[i] == prev_s:
                    n_carry += 1

    if shuffle:
        rng = np.random.default_rng(rng_seed)
        y_match = rng.permutation(y_match)
        y_sample = rng.permutation(y_sample)

    # Signed match-minus-nonmatch t-statistic across trials (margin vs 0)
    signed = np.where(y_match == 1, scores, -scores)
    sd = float(np.std(signed, ddof=1)) if len(signed) > 1 else 0.0
    t_stat = float(np.mean(signed) / (sd / np.sqrt(len(signed)))) if sd > 1e-12 else (
        float(np.sign(np.mean(signed)) * 1e6) if abs(np.mean(signed)) > 1e-12 else 0.0
    )

    return {
        "roc_auc": _roc_auc_binary(y_match, scores),
        "acc": float(np.mean(preds == y_sample)),
        "paired_t": t_stat,
        "distractor_overwrite_rate": float(n_dist_ovw / max(1, n_dist_tot)) if n_dist_tot else 0.0,
        "prev_trial_carryover_rate": float(n_carry / max(1, n_carry_tot)) if n_carry_tot else 0.0,
    }


def evaluate_dms_contest2b_candidate(
    cand: DmsContestCandidate,
    seeds: list[int],
    *,
    n_trials: int = 32,
    check_scaleup: bool = True,
) -> dict[str, Any]:
    """Evaluate a Contest 2b candidate under all 7 noncompensatory gates."""
    validate_contest2b_genome(cand.genome)
    for s in seeds:
        if _is_forbidden_seed(int(s)):
            raise RuntimeError(f"Contest 2b: seed {s} forbidden")

    clean_s, clean_t, clean_m = [], [], []
    dist_s, dist_t, dist_m = [], [], []
    for sv in seeds:
        tc = _gen_dms_safe(n_trials, sv + 1000, False)
        sc, mc = encode_dms_stream(tc, dt_ms=5.0)
        clean_s.append(sc)
        clean_t.append(tc)
        clean_m.append(mc)
        td = _gen_dms_safe(n_trials, sv + 2000, True)
        sd, md = encode_dms_stream(td, dt_ms=5.0)
        dist_s.append(sd)
        dist_t.append(td)
        dist_m.append(md)

    clean_arr = np.stack(clean_s, axis=0)
    dist_arr = np.stack(dist_s, axis=0)

    r_clean = _simulate_dms_wm_batch_v2(seeds, clean_arr, cand.genome, scale_n=1.0)
    r_dist = _simulate_dms_wm_batch_v2(seeds, dist_arr, cand.genome, scale_n=1.0)
    all_finite = bool(np.all(np.isfinite(r_clean)) and np.all(np.isfinite(r_dist)))

    c_accs, d_accs, d_aucs, sh_aucs, d_ovw, d_carry = [], [], [], [], [], []
    for si in range(len(seeds)):
        cd = _trial_diagnostics(r_clean[si], clean_t[si], clean_m[si])
        dd = _trial_diagnostics(r_dist[si], dist_t[si], dist_m[si])
        sh = _trial_diagnostics(r_dist[si], dist_t[si], dist_m[si], shuffle=True, rng_seed=seeds[si] + 555)
        c_accs.append(cd["acc"])
        d_accs.append(dd["acc"])
        d_aucs.append(dd["roc_auc"])
        sh_aucs.append(sh["roc_auc"])
        d_ovw.append(dd["distractor_overwrite_rate"])
        d_carry.append(dd["prev_trial_carryover_rate"])

    mean_rate = float(np.mean(r_dist))
    ff_scale4 = 1.0
    t_scale4 = 0.0
    if check_scaleup:
        r_s4 = _simulate_dms_wm_batch_v2(seeds, dist_arr, cand.genome, scale_n=4.0)
        all_finite = all_finite and bool(np.all(np.isfinite(r_s4)))
        nb = r_s4.shape[1] // 10
        binned = np.mean(r_s4[:, : nb * 10, :].reshape(len(seeds), nb, 10, 4), axis=2) * 0.5
        ff_per = np.var(binned, axis=1) / np.maximum(1e-6, np.mean(binned, axis=1))
        ff_scale4 = float(np.mean(ff_per))
        t_list = [
            _trial_diagnostics(r_s4[si], dist_t[si], dist_m[si])["paired_t"]
            for si in range(len(seeds))
        ]
        t_scale4 = float(np.mean(t_list))

    clean_acc = float(np.mean(c_accs))
    dist_acc = float(np.mean(d_accs))
    dist_auc = float(np.mean(d_aucs))
    shuf_auc = float(np.mean(sh_aucs))
    n_bytes, n_nums = score_genome_bytes(cand.genome)

    gates = {
        "clean_acc_ge_0p70": bool(clean_acc >= 0.70),
        "dist_acc_ge_0p45": bool(dist_acc >= 0.45),
        "dist_auc_ge_0p75": bool(dist_auc >= 0.75),
        "shuf_auc_in_0p40_0p60": bool(0.40 <= shuf_auc <= 0.60),
        "calm_rates_1_20_hz": bool(1.0 <= mean_rate <= 20.0),
        "scaleup_ff_lt_8": bool(ff_scale4 < 8.0),
        "scaleup_paired_t_ge_4": bool(t_scale4 >= 4.0),
    }
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "structural_bytes": n_bytes,
        "n_numeric_constants": n_nums,
        "clean_acc_mean": clean_acc,
        "dist_acc_mean": dist_acc,
        "dist_auc_mean": dist_auc,
        "shuf_auc_mean": shuf_auc,
        "distractor_overwrite_rate_mean": float(np.mean(d_ovw)),
        "prev_trial_carryover_rate_mean": float(np.mean(d_carry)),
        "mean_rate_hz": mean_rate,
        "scaleup_ff_scale4": ff_scale4,
        "scaleup_paired_t_scale4": t_scale4,
        "all_finite": all_finite,
        "gates": gates,
        "passed": bool(all_finite and all(gates.values())),
    }


# ---------------------------------------------------------------------------
# Contest 2c (v3): Tsodyks-Markram feedforward short-term synaptic depression
# (x_ff) exploiting the 500 ms S->D vs 1000 ms T->S_{t+1} temporal asymmetry.
# All v1 and v2 definitions above remain untouched for backward compatibility.
# ---------------------------------------------------------------------------

CONTEST2C_PUBLIC_SEEDS: list[int] = [9121, 9122]

_CONTEST2C_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    **_CONTEST2B_FLOAT_BOUNDS,
    "u_ff_std": (0.0, 0.02),
    "tau_ff_rec_ms": (200.0, 2500.0),
}
_CONTEST2C_ALLOWED_KEYS: frozenset[str] = frozenset(_CONTEST2C_FLOAT_BOUNDS) | _CONTEST2B_BOOL_KEYS


def validate_contest2c_genome(genome: dict[str, Any]) -> None:
    """Enforce strict physical admissibility bounds on a Contest 2c DMS genome."""
    if not isinstance(genome, dict):
        raise ValueError(f"Contest 2c genome must be a dict, got {type(genome).__name__}")
    unknown = set(genome) - _CONTEST2C_ALLOWED_KEYS
    if unknown:
        raise ValueError(f"Contest 2c genome contains unknown key(s): {sorted(unknown)}")
    for k, v in genome.items():
        if k in _CONTEST2B_BOOL_KEYS:
            if not isinstance(v, bool):
                raise ValueError(f"Contest 2c parameter {k!r} must be bool, got {type(v).__name__}")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Contest 2c parameter {k!r} must be numeric, got {type(v).__name__}")
            fv = float(v)
            lo, hi = _CONTEST2C_FLOAT_BOUNDS[k]
            if not np.isfinite(fv) or not (lo <= fv <= hi):
                raise ValueError(
                    f"Contest 2c parameter {k!r}={fv} outside admissible bounds [{lo}, {hi}]"
                )


_DMS_V3_FLOAT_DEFAULTS: tuple[tuple[str, float], ...] = (
    *_DMS_V2_FLOAT_DEFAULTS,
    ("u_ff_std", 0.0),
    ("tau_ff_rec_ms", 900.0),
)
_DMS_V3_BOOL_DEFAULTS: tuple[tuple[str, bool], ...] = _DMS_V2_BOOL_DEFAULTS


def _build_dms_wm_batch_v3_fn(params: dict[str, float | bool], scale_n: float):
    """Build an uncached ``jax.jit(jax.vmap(_single))`` for Contest 2c (v3)."""
    dt_ms = 5.0
    g_nmda = jnp.float32(params["g_nmda"])
    use_stf = jnp.float32(1.0 if params["use_stf"] else 0.0)
    self_nmda_boost = jnp.float32(params["self_nmda_boost"])
    lat_inh = jnp.float32(params["lat_inh"])
    da_d1_gate = jnp.float32(params["da_d1_gate"])
    tau_nmda_ms = float(params["tau_nmda_ms"])
    tau_stf_ms = float(params["tau_stf_ms"])
    nmda_hill_n = float(params["nmda_hill_n"])
    nmda_half = float(params["nmda_half"])
    g_adapt = jnp.float32(params["g_adapt"])
    tau_adapt_ms = float(params["tau_adapt_ms"])
    u_ff_std = jnp.float32(params["u_ff_std"])
    tau_ff_rec_ms = float(params["tau_ff_rec_ms"])
    balanced_scale = bool(params["balanced_1_over_sqrt_n"])

    use_hill = nmda_hill_n > 1.0
    hill_n_j = jnp.float32(nmda_hill_n)
    half_pow = jnp.float32(nmda_half ** nmda_hill_n)

    dec_e = jnp.float32(np.exp(-dt_ms / 18.0))
    dec_nmda = jnp.float32(np.exp(-dt_ms / max(50.0, tau_nmda_ms)))
    dec_stf = jnp.float32(np.exp(-dt_ms / max(100.0, tau_stf_ms)))
    dec_adapt = jnp.float32(np.exp(-dt_ms / max(400.0, tau_adapt_ms)))
    dec_ff = jnp.float32(np.exp(-dt_ms / max(200.0, tau_ff_rec_ms)))
    ff_dep_step = jnp.float32(dt_ms) * u_ff_std
    noise_sd = jnp.float32(0.55 / np.sqrt(scale_n) if balanced_scale else 0.55 * np.sqrt(scale_n))

    def _single(key: jax.Array, st: jax.Array) -> jax.Array:
        init = (
            jnp.full((4,), 4.5, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.full((4,), 0.15, dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.float32(1.0),
            key,
        )

        def _step(carry, u_t):
            r_f, s_n, u_stf, a_n, x_ff, rng = carry
            rng, k1 = jax.random.split(rng)
            nz = jax.random.normal(k1, (4,), dtype=jnp.float32) * noise_sd

            stf_factor = jnp.where(use_stf > 0.5, 0.35 + 0.65 * u_stf, 1.0)
            wm_strength = jnp.max(u_stf)
            input_gate = 1.0 - da_d1_gate * jnp.clip((wm_strength - 0.35) / 0.45, 0.0, 0.65)
            stim_on = jnp.clip(jnp.max(u_t), 0.0, 1.0)
            ff_in = 9.5 * u_t * x_ff * jnp.where(jnp.max(u_t) > 0.5, input_gate, 1.0)

            if use_hill:
                s_pos = jnp.maximum(s_n, 0.0)
                s_pow = jnp.power(s_pos, hill_n_j)
                rec_drive = s_pow / (s_pow + half_pow)
            else:
                rec_drive = s_n

            mean_other = (jnp.sum(r_f) - r_f) / 3.0
            rec = g_nmda * self_nmda_boost * rec_drive * stf_factor * 7.5
            inh = lat_inh * jnp.maximum(0.0, mean_other - 4.5)
            adapt = g_adapt * a_n * 6.0
            target = jnp.clip(4.0 + ff_in + rec - inh - adapt + nz, 0.5, 19.5)
            r_n = target + (r_f - target) * dec_e

            act = jnp.clip((r_n - 4.5) / 12.0, 0.0, 1.4)
            sn_n = jnp.clip(s_n * dec_nmda + (1.0 - dec_nmda) * act * 1.15, 0.0, 1.4)
            stf_n = jnp.clip(u_stf * dec_stf + (1.0 - dec_stf) * (0.15 + 0.85 * act), 0.1, 1.0)
            a_next = jnp.clip(a_n * dec_adapt + (1.0 - dec_adapt) * act, 0.0, 1.4)
            x_ff_next = jnp.clip(1.0 + (x_ff - 1.0) * dec_ff - ff_dep_step * stim_on * x_ff, 0.05, 1.0)
            return (r_n, sn_n, stf_n, a_next, x_ff_next, rng), r_n

        _, r_seq = jax.lax.scan(_step, init, st)
        return r_seq

    return jax.jit(jax.vmap(_single))


@functools.lru_cache(maxsize=64)
def _get_compiled_dms_wm_batch_v3(
    params_key: Any,
    scale_n_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(_single))`` callable for Contest 2c (v3)."""
    _ = (use_x64, backend)
    return _build_dms_wm_batch_v3_fn(_thaw_static_value(params_key), _unfloat_key_bits(scale_n_bits))


def _simulate_dms_wm_batch_v3(
    seeds: list[int],
    stim_arr: np.ndarray,
    genome: dict[str, Any],
    *,
    scale_n: float = 1.0,
) -> np.ndarray:
    """Vectorized 4-channel DMS working-memory circuit with Tsodyks-Markram
    feedforward short-term synaptic depression (``x_ff``), optional NMDA Hill
    nonlinearity, and continuous slow adaptation (zero trial-boundary resets
    or oracle signals).

    When ``u_ff_std == 0.0``, ``x_ff`` remains identically ``1.0`` and dynamics
    reduce bit-identically to v2 ``_simulate_dms_wm_batch_v2``.
    """
    validate_contest2c_genome(genome)
    stims = jnp.asarray(stim_arr, dtype=jnp.float32)  # (S, T, 4)
    params = _extract_genome_params(genome, _DMS_V3_FLOAT_DEFAULTS, _DMS_V3_BOOL_DEFAULTS)
    jit_fn = _get_compiled_dms_wm_batch_v3(
        _freeze_static_value(params),
        _float_key_bits(scale_n),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    return np.asarray(jit_fn(keys, stims), dtype=np.float64)


def evaluate_dms_contest2c_candidate(
    cand: DmsContestCandidate,
    seeds: list[int],
    *,
    n_trials: int = 32,
    check_scaleup: bool = True,
) -> dict[str, Any]:
    """Evaluate a Contest 2c candidate under all 7 noncompensatory gates."""
    validate_contest2c_genome(cand.genome)
    for s in seeds:
        if _is_forbidden_seed(int(s)):
            raise RuntimeError(f"Contest 2c: seed {s} forbidden")

    clean_s, clean_t, clean_m = [], [], []
    dist_s, dist_t, dist_m = [], [], []
    for sv in seeds:
        tc = _gen_dms_safe(n_trials, sv + 1000, False)
        sc, mc = encode_dms_stream(tc, dt_ms=5.0)
        clean_s.append(sc)
        clean_t.append(tc)
        clean_m.append(mc)
        td = _gen_dms_safe(n_trials, sv + 2000, True)
        sd, md = encode_dms_stream(td, dt_ms=5.0)
        dist_s.append(sd)
        dist_t.append(td)
        dist_m.append(md)

    clean_arr = np.stack(clean_s, axis=0)
    dist_arr = np.stack(dist_s, axis=0)

    r_clean = _simulate_dms_wm_batch_v3(seeds, clean_arr, cand.genome, scale_n=1.0)
    r_dist = _simulate_dms_wm_batch_v3(seeds, dist_arr, cand.genome, scale_n=1.0)
    all_finite = bool(np.all(np.isfinite(r_clean)) and np.all(np.isfinite(r_dist)))

    c_accs, d_accs, d_aucs, sh_aucs, d_ovw, d_carry = [], [], [], [], [], []
    for si in range(len(seeds)):
        cd = _trial_diagnostics(r_clean[si], clean_t[si], clean_m[si])
        dd = _trial_diagnostics(r_dist[si], dist_t[si], dist_m[si])
        sh = _trial_diagnostics(r_dist[si], dist_t[si], dist_m[si], shuffle=True, rng_seed=seeds[si] + 555)
        c_accs.append(cd["acc"])
        d_accs.append(dd["acc"])
        d_aucs.append(dd["roc_auc"])
        sh_aucs.append(sh["roc_auc"])
        d_ovw.append(dd["distractor_overwrite_rate"])
        d_carry.append(dd["prev_trial_carryover_rate"])

    mean_rate = float(np.mean(r_dist))
    ff_scale4 = 1.0
    t_scale4 = 0.0
    if check_scaleup:
        r_s4 = _simulate_dms_wm_batch_v3(seeds, dist_arr, cand.genome, scale_n=4.0)
        all_finite = all_finite and bool(np.all(np.isfinite(r_s4)))
        nb = r_s4.shape[1] // 10
        binned = np.mean(r_s4[:, : nb * 10, :].reshape(len(seeds), nb, 10, 4), axis=2) * 0.5
        ff_per = np.var(binned, axis=1) / np.maximum(1e-6, np.mean(binned, axis=1))
        ff_scale4 = float(np.mean(ff_per))
        t_list = [
            _trial_diagnostics(r_s4[si], dist_t[si], dist_m[si])["paired_t"]
            for si in range(len(seeds))
        ]
        t_scale4 = float(np.mean(t_list))

    clean_acc = float(np.mean(c_accs))
    dist_acc = float(np.mean(d_accs))
    dist_auc = float(np.mean(d_aucs))
    shuf_auc = float(np.mean(sh_aucs))
    n_bytes, n_nums = score_genome_bytes(cand.genome)

    gates = {
        "clean_acc_ge_0p70": bool(clean_acc >= 0.70),
        "dist_acc_ge_0p45": bool(dist_acc >= 0.45),
        "dist_auc_ge_0p75": bool(dist_auc >= 0.75),
        "shuf_auc_in_0p40_0p60": bool(0.40 <= shuf_auc <= 0.60),
        "calm_rates_1_20_hz": bool(1.0 <= mean_rate <= 20.0),
        "scaleup_ff_lt_8": bool(ff_scale4 < 8.0),
        "scaleup_paired_t_ge_4": bool(t_scale4 >= 4.0),
    }
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "structural_bytes": n_bytes,
        "n_numeric_constants": n_nums,
        "clean_acc_mean": clean_acc,
        "dist_acc_mean": dist_acc,
        "dist_auc_mean": dist_auc,
        "shuf_auc_mean": shuf_auc,
        "distractor_overwrite_rate_mean": float(np.mean(d_ovw)),
        "prev_trial_carryover_rate_mean": float(np.mean(d_carry)),
        "mean_rate_hz": mean_rate,
        "scaleup_ff_scale4": ff_scale4,
        "scaleup_paired_t_scale4": t_scale4,
        "all_finite": all_finite,
        "gates": gates,
        "passed": bool(all_finite and all(gates.values())),
    }
