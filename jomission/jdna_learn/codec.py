"""4-factor biological decompression codec for JDNA(A, L, N).

Implements the zero-RAM-in-N static scaffold from SPEC_STAGE0_JDNA_LEARN_V1.md:

    W_base[i, j] = s_{c_j} * sigma(x_{c_i}^T O x_{c_j})
                           * K_D(r_i, r_j; rho)
                           * G(a_i, a_j)
                           * M_hash[i, j]

where:
- ``s_{c_j} in {+1, -1}`` enforces Dale's law (E: +1; PV, SST, VIP: -1),
- ``sigma(z) = 1 / (1 + exp(-z))`` is nonnegative before sign application,
- ``K_D`` combines hierarchical fractal/block locality and exponential distance decay,
- ``G(a_i, a_j)`` breaks symmetry across cortical hierarchy rank ``a in [0, 1]``
  (fast sensory Area 1 -> slow associative Area A, FF vs FB polarity),
- ``M_hash[i, j]`` is a deterministic hash-based sparse connectivity mask.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

CELL_CLASSES: tuple[str, ...] = ("E", "PV", "SST", "VIP")
DALE_SIGN: dict[str, int] = {"E": 1, "PV": -1, "SST": -1, "VIP": -1}
LAYER_NAMES: tuple[str, ...] = ("L1", "L2/3", "L4", "L5", "L6a", "L6b")
# Approximate cortical cell-type proportions per canonical column.
DEFAULT_TYPE_FRACTIONS: tuple[float, ...] = (0.76, 0.11, 0.08, 0.05)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _mix32(x: np.ndarray) -> np.ndarray:
    """Deterministic uint32 hash mixer (identical across runs, zero RNG state)."""
    v = np.asarray(x, dtype=np.uint32)
    v = (v ^ (v >> np.uint32(16))) * np.uint32(0x7FEB352D)
    v = (v ^ (v >> np.uint32(15))) * np.uint32(0x846CA68B)
    v = v ^ (v >> np.uint32(16))
    return v


@dataclass(frozen=True)
class JDNAGenome:
    """Compact (< 2 KB) biological genome parameterizing JDNA(A, L, N)."""

    name: str
    seed: int
    n_areas: int
    n_layers: int
    n_neurons: int
    rank_r: int = 8
    # Cell-type affinity matrix O in R^{4 x 4} (post row, pre col) over (E, PV, SST, VIP).
    affinity_O: tuple[tuple[float, ...], ...] = (
        (0.60, 0.90, 0.55, 0.15),   # -> E
        (1.05, 0.35, 0.20, 0.05),   # -> PV  (strong E->PV fast inhibition)
        (0.55, 0.10, 0.05, 0.65),   # -> SST (driven by E and disinhibited by VIP)
        (0.25, 0.05, 0.25, 0.05),   # -> VIP
    )
    # Hierarchical fractal/EDR parameters
    edr_lambda: float = 1.6
    fractal_rho: float = 0.55
    intra_density: float = 0.22
    inter_ff_density: float = 0.10
    inter_fb_density: float = 0.08
    # Sensory->association gradient coefficients G(a_i, a_j)
    ff_gain: float = 0.85
    fb_gain: float = 0.55
    ff_pv_gain: float = 0.75        # long-range E->PV feedforward inhibition
    tau_min_ms: float = 12.0        # fast sensory timescale (Area 1)
    tau_max_ms: float = 85.0        # slow associative timescale (Area A)
    # Base synaptic weight scale
    w_scale: float = 0.18
    # Canonical 4-timescale HDP cascade parameters
    tau_stp_ms: float = 150.0
    tau_elig_ms: float = 1500.0
    tau_homeo_ms: float = 20000.0
    tau_consol_ms: float = 120000.0
    kappa_12: float = 0.08
    kappa_23: float = 0.04
    kappa_34: float = 0.02

    def to_canonical_json(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def genome_bytes(self) -> int:
        return len(self.to_canonical_json().encode("utf-8"))

    @classmethod
    def from_json(cls, raw: str) -> "JDNAGenome":
        d = json.loads(raw)
        d["affinity_O"] = tuple(tuple(float(v) for v in row) for row in d["affinity_O"])
        return cls(**d)

    def with_scale(self, n_areas: int, n_layers: int, n_neurons: int) -> "JDNAGenome":
        """Reuse the exact same genetic parameters at a different (A, L, N) scale."""
        return JDNAGenome(
            **{
                **asdict(self),
                "n_areas": int(n_areas),
                "n_layers": int(n_layers),
                "n_neurons": int(n_neurons),
            }
        )


def canonical_genome(
    n_areas: int = 3,
    n_layers: int = 6,
    n_neurons: int = 540,
    *,
    seed: int = 12018,
    name: str = "jdna_learn_pr_v1",
    rank_r: int = 8,
) -> JDNAGenome:
    """Return the canonical < 2 KB Predictive-Routing JDNA(A, L, N) genome."""
    g = JDNAGenome(
        name=name,
        seed=int(seed),
        n_areas=int(n_areas),
        n_layers=int(n_layers),
        n_neurons=int(n_neurons),
        rank_r=int(rank_r),
    )
    if g.genome_bytes() >= 2048:
        raise ValueError(f"Genome exceeded 2 KB budget: {g.genome_bytes()} bytes")
    return g


@dataclass(frozen=True)
class DecompressedScaffold:
    """Decompressed JDNA(A, L, N) coordinates and optional dense weight matrix.

    For large ``N`` (e.g., ``18000``), ``materialize_dense=False`` leaves
    ``w_dense=None`` so memory stays ``O(N)`` instead of ``O(N^2)``.
    """

    genome: JDNAGenome
    area_id: np.ndarray          # (N,) int32 in [0, A-1]
    layer_id: np.ndarray         # (N,) int32 in [0, L-1]
    type_id: np.ndarray          # (N,) int32 in [0, 3] -> CELL_CLASSES
    dale_sign: np.ndarray        # (N,) float32 in {+1.0, -1.0}
    hierarchy_rank: np.ndarray   # (N,) float32 in [0, 1]
    tau_mem_ms: np.ndarray       # (N,) float32 sensory->assoc gradient
    coord_r: np.ndarray          # (N,) float32 normalized cortical sheet position
    w_dense: np.ndarray | None   # optional (N, N) float32 when small
    expected_edges: int
    genome_bytes: int
    bytes_per_neuron_h: int
    bytes_per_neuron_elig: int


def _assign_populations(n_areas: int, n_layers: int, n_neurons: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically assign every neuron to (area, layer, cell_type)."""
    idx = np.arange(n_neurons, dtype=np.int32)
    area_id = (idx * n_areas) // n_neurons
    # Within each area, partition cleanly across L layers.
    n_slots = n_areas * n_layers
    slot_id = (idx * n_slots) // n_neurons
    layer_id = slot_id % n_layers
    # Within each (area, layer) slot, assign (E, PV, SST, VIP) with exact proportions.
    type_id = np.zeros(n_neurons, dtype=np.int32)
    for s in range(n_slots):
        mask = slot_id == s
        m = int(np.sum(mask))
        if m == 0:
            continue
        counts = [int(math.floor(f * m)) for f in DEFAULT_TYPE_FRACTIONS]
        rem = m - sum(counts)
        for k in range(rem):
            counts[k % len(counts)] += 1
        arr = np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)])
        type_id[mask] = arr
    return area_id, layer_id, type_id


def expected_memory_accounting(genome: JDNAGenome) -> dict[str, Any]:
    """Compare O(E) per-edge storage vs O(N) + O(N*r) factorized JDNA storage."""
    n = genome.n_neurons
    a = max(1, genome.n_areas)
    # Approximate mean edge density across intra-area and adjacent inter-area pairs.
    p_intra = genome.intra_density / a
    p_inter = (genome.inter_ff_density + genome.inter_fb_density) * (max(0, a - 1) / (a * a))
    p_eff = min(1.0, p_intra + p_inter)
    est_edges = int(round(p_eff * n * n))

    # Native float32 storage estimates (bytes)
    h_state_bytes = n * 4 * 4          # vector H (d_H = 4) per neuron
    elig_lr_bytes = n * genome.rank_r * 4  # O(N*r) low-rank active eligibility
    per_edge_bytes = est_edges * 3 * 4     # e.g., pcl_stdp (ltp, ltd, ypost) float32
    dense_w_bytes = n * n * 4
    g_bytes = genome.genome_bytes()

    return {
        "n_areas": genome.n_areas,
        "n_layers": genome.n_layers,
        "n_neurons": n,
        "rank_r": genome.rank_r,
        "genome_bytes": g_bytes,
        "estimated_edges": est_edges,
        "dense_w_mb": dense_w_bytes / (1024.0 * 1024.0),
        "per_edge_elig_mb": per_edge_bytes / (1024.0 * 1024.0),
        "factorized_h_plus_lr_mb": (h_state_bytes + elig_lr_bytes) / (1024.0 * 1024.0),
        "compression_ratio_vs_dense_w": float(dense_w_bytes / max(1, g_bytes)),
        "elig_savings_factor": float(per_edge_bytes / max(1, h_state_bytes + elig_lr_bytes)),
        "bytes_per_neuron_factorized": float((h_state_bytes + elig_lr_bytes) / max(1, n)),
    }


def evaluate_edge_block(
    scaffold_meta: dict[str, np.ndarray],
    genome: JDNAGenome,
    post_idx: np.ndarray,
    pre_idx: np.ndarray,
) -> np.ndarray:
    """On-the-fly 4-factor decompression for an arbitrary batch of (post, pre) indices."""
    a_i = scaffold_meta["area_id"][post_idx]
    a_j = scaffold_meta["area_id"][pre_idx]
    l_i = scaffold_meta["layer_id"][post_idx]
    l_j = scaffold_meta["layer_id"][pre_idx]
    t_i = scaffold_meta["type_id"][post_idx]
    t_j = scaffold_meta["type_id"][pre_idx]
    r_i = scaffold_meta["coord_r"][post_idx]
    r_j = scaffold_meta["coord_r"][pre_idx]
    s_j = scaffold_meta["dale_sign"][pre_idx]

    O = np.asarray(genome.affinity_O, dtype=np.float32)
    motif = _sigmoid(O[t_i, t_j])  # Factor 1 magnitude >= 0; s_j enforces Dale sign

    # Factor 2: fractal block weight * exponential distance decay
    same_area = a_i == a_j
    area_dist = np.abs(a_i - a_j).astype(np.float32)
    k_fractal = np.where(same_area, 1.0, genome.fractal_rho ** np.maximum(0.0, area_dist - 1.0))
    k_edr = np.exp(-genome.edr_lambda * np.abs(r_i - r_j))
    k_d = (k_fractal * k_edr).astype(np.float32)

    # Factor 3: macroscopic sensory->association + Predictive Routing polarity
    # Feedforward: a_i > a_j (low -> high area), strongest from superficial L2/3 (layer 1)
    # Feedback:    a_i < a_j (high -> low area), strongest from deep L5/6 (layers 3..5) to L1/L2/3 SST/VIP
    is_ff = (a_i > a_j) & (a_i - a_j == 1)
    is_fb = (a_i < a_j) & (a_j - a_i == 1)
    is_ff_e_to_pv = is_ff & (t_j == 0) & (t_i == 1)
    is_ff_e_to_e = is_ff & (t_j == 0) & (t_i == 0) & (l_j <= 2)
    is_fb_e_to_inh = is_fb & (t_j == 0) & (l_j >= 3) & ((t_i == 2) | (t_i == 3))
    is_fb_e_to_e = is_fb & (t_j == 0) & (l_j >= 3) & (t_i == 0) & (l_i <= 1)

    g_grad = np.ones_like(motif)
    g_grad = np.where(is_ff_e_to_e, genome.ff_gain, g_grad)
    g_grad = np.where(is_ff_e_to_pv, genome.ff_pv_gain, g_grad)
    g_grad = np.where(is_fb_e_to_inh, genome.fb_gain, g_grad)
    g_grad = np.where(is_fb_e_to_e, 0.35 * genome.fb_gain, g_grad)
    g_grad = np.where(area_dist > 1.0, 0.0, g_grad)
    g_grad = np.where(same_area, 1.0, g_grad)

    # Factor 4: deterministic hash-based sparse mask
    key = (
        np.uint32(genome.seed)
        ^ (post_idx.astype(np.uint32) * np.uint32(0x9E3779B1))
        ^ (pre_idx.astype(np.uint32) * np.uint32(0x85EBCA77))
    )
    u = (_mix32(key).astype(np.float64) / float(2**32)).astype(np.float32)
    p = np.where(
        same_area,
        genome.intra_density,
        np.where(is_ff, genome.inter_ff_density, np.where(is_fb, genome.inter_fb_density, 0.0)),
    ).astype(np.float32)
    mask = (u < p).astype(np.float32)
    # Remove self-loops
    mask = np.where(post_idx == pre_idx, 0.0, mask)

    w = genome.w_scale * s_j * motif * k_d * g_grad * mask
    return w.astype(np.float32)


def decompress_scaffold(
    genome: JDNAGenome,
    *,
    materialize_dense: bool = False,
) -> DecompressedScaffold:
    """Decompress JDNA(A, L, N) into population tensors and optional dense W_base."""
    n = genome.n_neurons
    a = genome.n_areas
    l_cnt = genome.n_layers
    area_id, layer_id, type_id = _assign_populations(a, l_cnt, n)
    dale_sign = np.asarray([DALE_SIGN[CELL_CLASSES[int(t)]] for t in type_id], dtype=np.float32)
    hierarchy_rank = (
        np.zeros(n, dtype=np.float32)
        if a <= 1
        else (area_id.astype(np.float32) / float(a - 1))
    )
    # Sensory (Area 1, rank 0) -> Associative (Area A, rank 1) smooth timescale gradient.
    tau_mem_ms = (
        genome.tau_min_ms + (genome.tau_max_ms - genome.tau_min_ms) * hierarchy_rank
    ).astype(np.float32)
    coord_r = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)

    mem = expected_memory_accounting(genome)
    w_dense: np.ndarray | None = None
    if materialize_dense:
        if n > 2048:
            raise ValueError(
                f"Refusing to materialize dense ({n}x{n}) matrix; use materialize_dense=False."
            )
        meta = {
            "area_id": area_id,
            "layer_id": layer_id,
            "type_id": type_id,
            "coord_r": coord_r,
            "dale_sign": dale_sign,
        }
        post_grid, pre_grid = np.meshgrid(
            np.arange(n, dtype=np.int32), np.arange(n, dtype=np.int32), indexing="ij"
        )
        w_dense = evaluate_edge_block(meta, genome, post_grid.ravel(), pre_grid.ravel()).reshape(n, n)

    return DecompressedScaffold(
        genome=genome,
        area_id=area_id,
        layer_id=layer_id,
        type_id=type_id,
        dale_sign=dale_sign,
        hierarchy_rank=hierarchy_rank,
        tau_mem_ms=tau_mem_ms,
        coord_r=coord_r,
        w_dense=w_dense,
        expected_edges=int(mem["estimated_edges"]),
        genome_bytes=int(mem["genome_bytes"]),
        bytes_per_neuron_h=16,
        bytes_per_neuron_elig=4 * genome.rank_r,
    )
