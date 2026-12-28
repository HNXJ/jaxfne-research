"""Canonical 4-tier laminar AdexEph TFNE builder (native jaxfne==0.5.19).

Architecture (N = 45 neurons/area = 3 layers S/M/D x (12 E + 3 PV), E:PV = 4:1):
  - lite  (3 areas):  V1, V4, PFC                                    -> N = 135
  - mid   (5 areas):  V1, V4, TEO, FEF, PFC                          -> N = 225
  - large (7 areas):  V1, V2, V4, TEO, LIP, FEF, PFC                 -> N = 315
  - extra (10 areas): V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC     -> N = 450

Within each layer:
  - 12 E neurons partitioned into 4 cardinal channels (0:+x, 1:-x, 2:+y, 3:-y), 3 E/channel
  - 3 PV interneurons

Ephaptic coupling (native jaxfne.hdp_rules_ephaptic):
  - 3D laminar coordinates in um; areas spaced by 5000 um along x
  - ephaptic_kernel(positions, sigma=100.0, cutoff=300.0, normalize="row")
  - guarantees strictly within-column lateral coupling (0 cross-area edges)
  - v_rest = -65.0 mV; alpha = 0.02 1/ms (ablation: alpha = 0.0 1/ms)
  - injected as C_pF * drive_bias (pA) with uniform 1-step lag via simulate_adex_hdp_registered.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.emitters_adex import AdExParams, adex_step, make_adex_params, simulate_adex, simulate_adex_hdp_registered
from jaxfne.hdp_rules_ephaptic import EPHAPTIC_RULE_NAME, ephaptic_field, ephaptic_kernel, ephaptic_rule_params

LAYERS: tuple[str, ...] = ("S", "M", "D")
LAYER_Z_UM: dict[str, float] = {"S": 200.0, "M": 500.0, "D": 800.0}
CHANNEL_NAMES: tuple[str, ...] = ("+x", "-x", "+y", "-y")
N_CHANNELS: int = 4
N_E_PER_CH: int = 3
N_E_PER_LAYER: int = N_CHANNELS * N_E_PER_CH  # 12
N_PV_PER_LAYER: int = 3
N_PER_LAYER: int = N_E_PER_LAYER + N_PV_PER_LAYER  # 15
N_PER_AREA: int = len(LAYERS) * N_PER_LAYER  # 45

AREA_SPACING_X_UM: float = 5000.0
EPH_SIGMA_UM: float = 100.0
EPH_CUTOFF_UM: float = 300.0
EPH_V_REST_MV: float = -65.0
RECEPTOR_REV_MV: tuple[float, float] = (0.0, -80.0)   # AMPA, GABA_A
RECEPTOR_TAU_MS: tuple[float, float] = (5.0, 10.0)

TIER_AREAS: dict[str, tuple[str, ...]] = {
    "lite": ("V1", "V4", "PFC"),
    "mid": ("V1", "V4", "TEO", "FEF", "PFC"),
    "large": ("V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"),
    "extra": ("V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"),
}

TIER_SEED_RANGES: dict[str, tuple[int, int]] = {
    "lite": (14100, 14899),
    "mid": (15100, 15899),
    "large": (16100, 16899),
    "extra": (17100, 17899),
}

LOCKED_CONFIRMATORY_RANGES: tuple[tuple[int, int], ...] = (
    (14127, 14134),
    (15127, 15134),
    (16127, 16134),
    (17127, 17134),
)


def validate_techtree_seeds(seeds: list[int], tier: str = "lite") -> list[int]:
    """Fail-closed seed guard enforcing tier dev namespace and locking confirmatory seeds."""
    if tier not in TIER_SEED_RANGES:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(TIER_SEED_RANGES)}")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    lo, hi = TIER_SEED_RANGES[tier]
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if not (lo <= sv <= hi):
            raise RuntimeError(
                f"Seed {sv} outside {tier} namespace [{lo}..{hi}]"
            )
        for clo, chi in LOCKED_CONFIRMATORY_RANGES:
            if clo <= sv <= chi:
                raise RuntimeError(
                    f"Seed {sv} overlaps locked confirmatory range [{clo}..{chi}]"
                )
        out.append(sv)
    return out


@dataclass(frozen=True)
class AdexEphNetwork:
    tier: str
    areas: tuple[str, ...]
    n_neurons: int
    labels: tuple[str, ...]
    params: AdExParams
    positions_um: np.ndarray
    area_idx: np.ndarray
    layer_idx: np.ndarray
    channel_idx: np.ndarray  # 0..3 for E, -1 for PV
    is_exc: np.ndarray
    edge_pre: np.ndarray
    edge_post: np.ndarray
    edge_weight_nS: np.ndarray
    edge_receptor: np.ndarray
    edge_delay_ms: np.ndarray
    eph_kernel: dict[str, Any]
    eph_cross_area_edges: int

    def eph_rule_params(self, alpha: float) -> dict[str, Any]:
        return ephaptic_rule_params(self.eph_kernel, alpha=float(alpha), v_rest=EPH_V_REST_MV)

    def delay_steps(self, dt_ms: float) -> np.ndarray:
        return np.maximum(1, np.rint(self.edge_delay_ms / float(dt_ms)).astype(np.int32))

    def pool_mask(self, area: str, layer: str | None = None, *, exc: bool | None = None, channel: int | None = None) -> np.ndarray:
        ai = self.areas.index(area)
        m = self.area_idx == ai
        if layer is not None:
            m = m & (self.layer_idx == LAYERS.index(layer))
        if exc is not None:
            m = m & (self.is_exc == bool(exc))
        if channel is not None:
            m = m & (self.channel_idx == int(channel))
        return m


def build_adexeph_network(tier: str = "lite") -> AdexEphNetwork:
    """Build deterministic multi-area laminar AdexEph TFNE graph for the requested tier."""
    key = tier.strip().lower()
    if key not in TIER_AREAS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(TIER_AREAS)}")
    areas = TIER_AREAS[key]
    n_areas = len(areas)
    n_neurons = n_areas * N_PER_AREA

    labels: list[str] = []
    positions = np.zeros((n_neurons, 3), dtype=np.float64)
    area_idx = np.zeros(n_neurons, dtype=np.int32)
    layer_idx = np.zeros(n_neurons, dtype=np.int32)
    channel_idx = np.full(n_neurons, -1, dtype=np.int32)
    is_exc = np.zeros(n_neurons, dtype=bool)

    idx_map: dict[tuple[int, int, str, int], list[int]] = {}
    cursor = 0
    for ai in range(n_areas):
        x0 = float(ai) * AREA_SPACING_X_UM
        for li, lname in enumerate(LAYERS):
            z0 = LAYER_Z_UM[lname]
            # 12 E neurons (4 channels x 3 neurons)
            for ch in range(N_CHANNELS):
                e_ids: list[int] = []
                for k in range(N_E_PER_CH):
                    nid = cursor
                    cursor += 1
                    labels.append("E")
                    area_idx[nid] = ai
                    layer_idx[nid] = li
                    channel_idx[nid] = ch
                    is_exc[nid] = True
                    y_off = float(ch * 45 + k * 14)
                    x_off = float((k - 1) * 12)
                    positions[nid] = (x0 + x_off, y_off, z0)
                    e_ids.append(nid)
                idx_map[(ai, li, "E", ch)] = e_ids
            # 3 PV interneurons
            pv_ids: list[int] = []
            for k in range(N_PV_PER_LAYER):
                nid = cursor
                cursor += 1
                labels.append("PV")
                area_idx[nid] = ai
                layer_idx[nid] = li
                channel_idx[nid] = -1
                is_exc[nid] = False
                y_off = float(30 + k * 60)
                positions[nid] = (x0 + 25.0, y_off, z0 + 10.0)
                pv_ids.append(nid)
            idx_map[(ai, li, "PV", -1)] = pv_ids

    assert cursor == n_neurons
    params = make_adex_params(labels)

    # Sparse Gaussian lateral voltage coupling kernel (0 cross-area edges)
    kernel = ephaptic_kernel(
        positions, sigma=EPH_SIGMA_UM, cutoff=EPH_CUTOFF_UM, normalize="row"
    )
    cross_area = int(np.sum(area_idx[kernel["src"]] != area_idx[kernel["dst"]]))
    if cross_area != 0:
        raise RuntimeError(f"Expected 0 cross-area ephaptic edges, got {cross_area}")

    # Deterministic laminar E-I + feedforward/feedback edge list
    pre_l: list[int] = []
    post_l: list[int] = []
    w_l: list[float] = []
    rec_l: list[int] = []
    del_l: list[float] = []

    def _add(pre_ids: list[int], post_ids: list[int], w_nS: float, rec: int, delay_ms: float, *, no_self: bool = True) -> None:
        for p in pre_ids:
            for q in post_ids:
                if no_self and p == q:
                    continue
                pre_l.append(p)
                post_l.append(q)
                w_l.append(float(w_nS))
                rec_l.append(int(rec))
                del_l.append(float(delay_ms))

    s_li, m_li, d_li = 0, 1, 2
    for ai in range(n_areas):
        # Within-layer E-I microcircuit
        for li in range(len(LAYERS)):
            all_e_layer = [nid for ch in range(N_CHANNELS) for nid in idx_map[(ai, li, "E", ch)]]
            pv_layer = idx_map[(ai, li, "PV", -1)]
            for ch in range(N_CHANNELS):
                e_ch = idx_map[(ai, li, "E", ch)]
                _add(e_ch, e_ch, w_nS=0.35, rec=0, delay_ms=1.0)
            _add(all_e_layer, pv_layer, w_nS=0.75, rec=0, delay_ms=1.0, no_self=False)
            _add(pv_layer, all_e_layer, w_nS=1.60, rec=1, delay_ms=1.0, no_self=False)
            _add(pv_layer, pv_layer, w_nS=0.60, rec=1, delay_ms=1.0)

        # Within-area canonical laminar loop: M -> S -> D (channel-preserving E)
        for ch in range(N_CHANNELS):
            _add(idx_map[(ai, m_li, "E", ch)], idx_map[(ai, s_li, "E", ch)], w_nS=12.0, rec=0, delay_ms=1.0, no_self=False)
            _add(idx_map[(ai, s_li, "E", ch)], idx_map[(ai, d_li, "E", ch)], w_nS=12.0, rec=0, delay_ms=1.0, no_self=False)
            # Weak S -> M(PV) laminar stabilization
            _add(idx_map[(ai, s_li, "E", ch)], idx_map[(ai, m_li, "PV", -1)], w_nS=0.18, rec=0, delay_ms=1.5, no_self=False)

    # Inter-area feedforward S(E) -> next M(E) and feedback D(E) -> prev D(E)
    for ai in range(n_areas - 1):
        for ch in range(N_CHANNELS):
            _add(idx_map[(ai, s_li, "E", ch)], idx_map[(ai + 1, m_li, "E", ch)], w_nS=12.0, rec=0, delay_ms=4.0, no_self=False)
            _add(idx_map[(ai + 1, d_li, "E", ch)], idx_map[(ai, d_li, "E", ch)], w_nS=0.45, rec=0, delay_ms=4.0, no_self=False)

    return AdexEphNetwork(
        tier=key,
        areas=areas,
        n_neurons=n_neurons,
        labels=tuple(labels),
        params=params,
        positions_um=positions,
        area_idx=area_idx,
        layer_idx=layer_idx,
        channel_idx=channel_idx,
        is_exc=is_exc,
        edge_pre=np.asarray(pre_l, dtype=np.int32),
        edge_post=np.asarray(post_l, dtype=np.int32),
        edge_weight_nS=np.asarray(w_l, dtype=np.float32),
        edge_receptor=np.asarray(rec_l, dtype=np.int32),
        edge_delay_ms=np.asarray(del_l, dtype=np.float64),
        eph_kernel=kernel,
        eph_cross_area_edges=cross_area,
    )


def run_ephaptic_chunk(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    i_ext_pA: np.ndarray,
    ext_lambda: float,
    ext_weight_nS: float = 0.85,
    seed: int = 14101,
    state: dict[str, Any] | None = None,
    record_v: bool = False,
) -> dict[str, Any]:
    """Advance AdexEph network by n_steps using native simulate_adex_hdp_registered."""
    ext_targets = np.arange(net.n_neurons, dtype=np.int32)
    return simulate_adex_hdp_registered(
        net.params,
        n_steps=int(n_steps),
        dt_ms=float(dt_ms),
        edge_pre=net.edge_pre,
        edge_post=net.edge_post,
        edge_weight_nS=net.edge_weight_nS,
        edge_receptor=net.edge_receptor,
        edge_delay_steps=net.delay_steps(dt_ms),
        receptor_reversal_mV=RECEPTOR_REV_MV,
        receptor_tau_ms=RECEPTOR_TAU_MS,
        decay="exp",
        I_ext_pA=jnp.asarray(i_ext_pA, dtype=jnp.float32),
        record_v=bool(record_v),
        ext_targets=ext_targets,
        ext_lambda=float(ext_lambda),
        ext_weight_nS=float(ext_weight_nS),
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.PRNGKey(int(seed)),
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=net.eph_rule_params(alpha),
        seed=int(seed),
        record_w_trace=False,
        state=state,
        return_state=True,
    )


def build_jitted_adexeph_stepper(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    ext_lambda: float,
    ext_weight_nS: float = 0.85,
) -> tuple[Any, Any]:
    """Return ``(init_state_fn, step_fn)`` compiled once with ``jax.jit``.

    Mirrors ``jaxfne.emitters_adex.simulate_adex_hdp_registered`` step-for-step
    (same ``adex_step``, ``ephaptic_field``, ``exp`` decay, ``segment_sum`` delay
    ring, and 1-step post-reset lag) while keeping ``t`` traced so closed-loop
    chunk stepping compiles once per ``(n_steps, dt_ms, alpha)``.
    """
    dtype = jnp.float32
    N = int(net.n_neurons)
    R = len(RECEPTOR_REV_MV)
    lag = net.delay_steps(dt_ms)
    L = int(max(int(np.max(lag)) if lag.size else 1, 1) + 1)

    pre_j = jnp.asarray(net.edge_pre, jnp.int32)
    post_j = jnp.asarray(net.edge_post, jnp.int32)
    rec_j = jnp.asarray(net.edge_receptor, jnp.int32)
    lag_j = jnp.asarray(lag, jnp.int32)
    seg_j = post_j * R + rec_j
    w_j = jnp.asarray(net.edge_weight_nS, dtype)

    tau = np.asarray(RECEPTOR_TAU_MS, dtype=np.float64)
    decay_j = jnp.asarray(np.exp(-float(dt_ms) / tau), dtype)
    rev_j = jnp.asarray(RECEPTOR_REV_MV, dtype)

    targets_j = jnp.arange(N, dtype=jnp.int32)
    w_ext_j = jnp.float32(ext_weight_nS)
    lam_f = float(ext_lambda)

    src_j = jnp.asarray(net.eph_kernel["src"], jnp.int32)
    dst_j = jnp.asarray(net.eph_kernel["dst"], jnp.int32)
    ew_j = jnp.asarray(net.eph_kernel["weight"], dtype)
    alpha_f = float(alpha)
    c_pf = net.params.C_pF.astype(dtype)

    def _init_state(seed: int) -> dict[str, jax.Array]:
        return {
            "V_mV": jnp.asarray(net.params.EL_mV, dtype),
            "w_pA": jnp.zeros((N,), dtype),
            "ref_steps": jnp.zeros((N,), jnp.int32),
            "g_nS": jnp.zeros((N, R), dtype),
            "delay_ring": jnp.zeros((L, N), bool),
            "ext_ring": jnp.zeros((L, N), jnp.int32),
            "step": jnp.int32(0),
            "ext_key": jax.random.PRNGKey(int(seed)),
            "bias": jnp.zeros((N,), dtype),
        }

    def _run_chunk(state: dict[str, jax.Array], i_ext_pA: jax.Array):
        carry0 = (
            state["V_mV"],
            state["w_pA"],
            state["ref_steps"],
            state["g_nS"],
            state["delay_ring"],
            state["ext_ring"],
            state["step"],
            state["ext_key"],
            state["bias"],
        )

        def _body(carry, _):
            V, w, ref, g, ring, ering, t, rkey, bias = carry
            rkey, ks = jax.random.split(rkey)
            arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
            added = jax.ops.segment_sum(w_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
            g = g * decay_j[None, :] + added
            earr = ering[(t - 1) % L]
            g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))
            I_tot = jnp.sum(g * (rev_j[None, :] - V[:, None]), axis=1) + i_ext_pA + c_pf * bias
            (V, w, ref), spk = adex_step((V, w, ref), I_tot, net.params, float(dt_ms), "default")
            phi = ephaptic_field(V, src=src_j, dst=dst_j, weight=ew_j, alpha=alpha_f, v_rest=EPH_V_REST_MV)
            ring = ring.at[t % L].set(spk)
            extc = jax.random.poisson(ks, lam_f, shape=(N,)).astype(jnp.int32)
            ering = ering.at[t % L].set(extc)
            return (V, w, ref, g, ring, ering, t + 1, rkey, phi), spk

        (Vf, wf, reff, gf, ringf, eringf, tf, rkeyf, bf), spikes = jax.lax.scan(
            _body, carry0, None, length=int(n_steps)
        )
        new_state = {
            "V_mV": Vf,
            "w_pA": wf,
            "ref_steps": reff,
            "g_nS": gf,
            "delay_ring": ringf,
            "ext_ring": eringf,
            "step": tf,
            "ext_key": rkeyf,
            "bias": bf,
        }
        return new_state, spikes

    return _init_state, jax.jit(_run_chunk)


def verify_alpha0_bitwise_parity(net: AdexEphNetwork, *, seed: int = 14101, dt_ms: float = 0.1, n_steps: int = 100) -> dict[str, Any]:
    """Verify triple exact CPU bitwise parity:
    1) jitted(alpha=0.0) == simulate_adex_hdp_registered(alpha=0.0) == simulate_adex()
    2) jitted(alpha=0.02) == simulate_adex_hdp_registered(alpha=0.02)
    3) chunked jitted (2 x n_steps//2) == unsegmented jitted (n_steps)
    """
    i_ext = np.full(net.n_neurons, 140.0, dtype=np.float32)
    i_ext_j = jnp.asarray(i_ext, dtype=jnp.float32)
    ext_targets = np.arange(net.n_neurons, dtype=np.int32)
    lam = 0.002 * float(dt_ms)

    ref = simulate_adex(
        net.params,
        n_steps=int(n_steps),
        dt_ms=float(dt_ms),
        edge_pre=net.edge_pre,
        edge_post=net.edge_post,
        edge_weight_nS=net.edge_weight_nS,
        edge_receptor=net.edge_receptor,
        edge_delay_steps=net.delay_steps(dt_ms),
        receptor_reversal_mV=RECEPTOR_REV_MV,
        receptor_tau_ms=RECEPTOR_TAU_MS,
        decay="exp",
        I_ext_pA=i_ext_j,
        record_v=True,
        ext_targets=ext_targets,
        ext_lambda=float(lam),
        ext_weight_nS=0.85,
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.PRNGKey(int(seed)),
    )
    eph0 = run_ephaptic_chunk(
        net, n_steps=n_steps, dt_ms=dt_ms, alpha=0.0, i_ext_pA=i_ext, ext_lambda=lam, seed=seed, record_v=True
    )
    init0, step0 = build_jitted_adexeph_stepper(net, n_steps=n_steps, dt_ms=dt_ms, alpha=0.0, ext_lambda=lam)
    st0, sp0 = step0(init0(seed), i_ext_j)

    # alpha=0.02 parity vs native simulate_adex_hdp_registered
    eph02 = run_ephaptic_chunk(
        net, n_steps=n_steps, dt_ms=dt_ms, alpha=0.02, i_ext_pA=i_ext, ext_lambda=lam, seed=seed, record_v=True
    )
    init02, step02 = build_jitted_adexeph_stepper(net, n_steps=n_steps, dt_ms=dt_ms, alpha=0.02, ext_lambda=lam)
    st02, sp02 = step02(init02(seed), i_ext_j)

    # chunked parity (2 x half)
    half = int(n_steps) // 2
    inith, steph = build_jitted_adexeph_stepper(net, n_steps=half, dt_ms=dt_ms, alpha=0.02, ext_lambda=lam)
    sh1, sph1 = steph(inith(seed), i_ext_j)
    sh2, sph2 = steph(sh1, i_ext_j)
    sp_chunk = np.concatenate([np.asarray(sph1), np.asarray(sph2)], axis=0)

    dv_a0_ref = float(np.max(np.abs(np.asarray(ref["V_mV"]) - np.asarray(eph0["V_mV"]))))
    sp_a0_ref = int(np.sum(np.asarray(ref["spikes"]) != np.asarray(eph0["spikes"])))
    dv_a0_jit = float(np.max(np.abs(np.asarray(eph0["state"]["V_mV"]) - np.asarray(st0["V_mV"]))))
    sp_a0_jit = int(np.sum(np.asarray(eph0["spikes"]) != np.asarray(sp0)))
    dv_a02_jit = float(np.max(np.abs(np.asarray(eph02["state"]["V_mV"]) - np.asarray(st02["V_mV"]))))
    sp_a02_jit = int(np.sum(np.asarray(eph02["spikes"]) != np.asarray(sp02)))
    dv_chunk = float(np.max(np.abs(np.asarray(st02["V_mV"]) - np.asarray(sh2["V_mV"]))))
    sp_chunk_diff = int(np.sum(np.asarray(sp02) != sp_chunk))

    max_dv = max(dv_a0_ref, dv_a0_jit, dv_a02_jit, dv_chunk)
    max_sp = max(sp_a0_ref, sp_a0_jit, sp_a02_jit, sp_chunk_diff)
    passed = bool(max_dv == 0.0 and max_sp == 0 and net.eph_cross_area_edges == 0)
    return {
        "backend": str(jax.default_backend()),
        "seed": int(seed),
        "dt_ms": float(dt_ms),
        "n_steps": int(n_steps),
        "max_abs_delta_V_mV": max_dv,
        "spike_diff_count": max_sp,
        "dv_alpha0_vs_ref": dv_a0_ref,
        "dv_alpha0_jit_vs_native": dv_a0_jit,
        "dv_alpha02_jit_vs_native": dv_a02_jit,
        "dv_chunked_vs_unsegmented": dv_chunk,
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "passed": passed,
    }
