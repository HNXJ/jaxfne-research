"""District 0: 4-modality (SPK + LFP/CSD + EEG + MEG) cortical column atop jaxfne>=0.5.19.

Conserves Kirchhoff axial currents (sum(s_k) = 0), computes Sarvas (1987) MEG and
Frank (1952) EEG sphere leadfields, Parseval-consistent one-sided bandpower, and
balanced 1/sqrt(N) cardinality augmentation invariance.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.fields.head import (
    SphereForward,
    eeg_sphere_leadfield,
    folded_sphere_surface,
    meg_sphere_leadfield,
    sphere_sensor_cap,
)
from jaxfne.multiscale.observation import (
    conserved_dipole_sources,
    laminar_csd_from_dipole,
    onesided_psd_and_bandpower,
)
from jomission.integrated.pharmacology import ReceptorModulation, _jax_float_dtype

INTEGRATED_CITY_DEV_8: list[int] = [7018, 7019, 7020, 7021, 7022, 7023, 7024, 7025]
INTEGRATED_CITY_LOCKED_8: list[int] = [7027, 7028, 7029, 7030, 7031, 7032, 7033, 7034]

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

BANDS_HZ: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}


def validate_integrated_city_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"Seed {sv} forbidden in jaxfne-integrated city (overlaps [{lo}..{hi}])")


@dataclass(frozen=True)
class AugmentationConfig:
    """Controlled cardinality & cortical surface tiling augmentation config."""

    scale_n: float = 1.0
    n_columns: int = 8
    radius_m: float = 0.075
    fold_amplitude_m: float = 0.008
    n_sensors: int = 16
    eeg_radius_m: float = 0.090
    meg_radius_m: float = 0.110
    conductivity_s_per_m: float = 0.33

    def __post_init__(self) -> None:
        if self.scale_n <= 0.0:
            raise ValueError(f"scale_n must be > 0, got {self.scale_n}")
        if self.n_columns < 1 or self.n_sensors < 2:
            raise ValueError("n_columns >= 1 and n_sensors >= 2 required")


@dataclass(frozen=True)
class IntegratedColumnConfig:
    """Conductance-based laminar E/PV/SST/VIP cortical column parameters."""

    n_e: int = 40
    n_pv: int = 10
    n_sst: int = 6
    n_vip: int = 4
    dt_ms: float = 1.0
    duration_ms: float = 1200.0
    warmup_ms: float = 200.0
    tau_ampa_ms: float = 5.0
    tau_nmda_ms: float = 65.0
    tau_gabaa_ms: float = 8.0
    tau_gabab_ms: float = 150.0
    tau_m_ms: float = 100.0
    z_soma_m: float = -0.0005
    z_dend_m: float = 0.0005
    column_area_m2: float = 1.0e-6
    n_csd_bins: int = 9
    idx_soma: int = 2
    idx_dend: int = 6
    i_axial_scale_nA: float = 0.18


def build_tiled_head_forward(aug: AugmentationConfig) -> dict[str, Any]:
    """Construct Sarvas (1987) MEG and Frank (1952) EEG SphereForward operators."""
    col_pos, col_nrm = folded_sphere_surface(
        aug.n_columns,
        radius_m=aug.radius_m,
        fold_amplitude_m=aug.fold_amplitude_m,
    )
    eeg_pos, _ = sphere_sensor_cap(aug.n_sensors, radius_m=aug.eeg_radius_m)
    meg_pos, meg_nrm = sphere_sensor_cap(aug.n_sensors, radius_m=aug.meg_radius_m)
    w_eeg = eeg_sphere_leadfield(
        eeg_pos,
        col_pos,
        col_nrm,
        conductivity_s_per_m=aug.conductivity_s_per_m,
        average_reference=True,
    )
    w_meg = meg_sphere_leadfield(meg_pos, meg_nrm, col_pos, col_nrm)
    fwd_eeg = SphereForward(modality="eeg", W=w_eeg, model="frank1952_sphere", units="V/(A*m)")
    fwd_meg = SphereForward(modality="meg", W=w_meg, model="sarvas1987_sphere", units="T/(A*m)")
    return {
        "col_pos": col_pos,
        "col_nrm": col_nrm,
        "eeg_pos": eeg_pos,
        "meg_pos": meg_pos,
        "meg_nrm": meg_nrm,
        "fwd_eeg": fwd_eeg,
        "fwd_meg": fwd_meg,
    }


def verify_radial_meg_nullity_and_eeg_sensitivity(
    *,
    dipole_radius_m: float = 0.06,
    eeg_radius_m: float = 0.09,
    meg_radius_m: float = 0.11,
    conductivity_s_per_m: float = 0.33,
) -> dict[str, Any]:
    """Falsifiable physics check: a purely radial dipole gives MEG == 0 while EEG != 0."""
    fd = _jax_float_dtype()
    dp_pos = jnp.array([[0.0, 0.0, dipole_radius_m]], dtype=fd)
    dp_radial = jnp.array([[0.0, 0.0, 1.0]], dtype=fd)
    dp_tangential = jnp.array([[1.0, 0.0, 0.0]], dtype=fd)
    eeg_pos, _ = sphere_sensor_cap(16, radius_m=eeg_radius_m)
    meg_pos, meg_nrm = sphere_sensor_cap(16, radius_m=meg_radius_m)
    # Cast to active JAX float dtype (float64 when x64 enabled) for sharp nullity bound
    eeg_pos = eeg_pos.astype(fd)
    meg_pos = meg_pos.astype(fd)
    meg_nrm = meg_nrm.astype(fd)

    w_meg_rad = meg_sphere_leadfield(meg_pos, meg_nrm, dp_pos, dp_radial)
    w_meg_tan = meg_sphere_leadfield(meg_pos, meg_nrm, dp_pos, dp_tangential)
    w_eeg_rad = eeg_sphere_leadfield(
        eeg_pos, dp_pos, dp_radial, conductivity_s_per_m=conductivity_s_per_m, average_reference=True
    )
    max_meg_rad = float(jnp.max(jnp.abs(w_meg_rad)))
    max_meg_tan = float(jnp.max(jnp.abs(w_meg_tan)))
    max_eeg_rad = float(jnp.max(jnp.abs(w_eeg_rad)))
    return {
        "max_abs_meg_radial_T_per_Am": max_meg_rad,
        "max_abs_meg_tangential_T_per_Am": max_meg_tan,
        "max_abs_eeg_radial_V_per_Am": max_eeg_rad,
        "radial_nullity_passed": bool(max_meg_rad < 1e-15),
        "eeg_sensitivity_passed": bool(max_eeg_rad > 1e-3),
        "tangential_meg_sensitivity_passed": bool(max_meg_tan > 1e-8),
        "passed": bool(max_meg_rad < 1e-15 and max_eeg_rad > 1e-3 and max_meg_tan > 1e-8),
    }


def _simulate_single_seed(
    seed_key: jax.Array,
    cfg: IntegratedColumnConfig,
    mod: ReceptorModulation,
    scale_n: float,
) -> dict[str, jax.Array]:
    """Pure-JAX conductance-based laminar E/PV/SST/VIP simulation (exact exponential decay)."""
    n_e = max(8, int(round(cfg.n_e * scale_n)))
    n_pv = max(4, int(round(cfg.n_pv * scale_n)))
    n_sst = max(2, int(round(cfg.n_sst * scale_n)))
    n_vip = max(2, int(round(cfg.n_vip * scale_n)))
    n_steps = int(round(cfg.duration_ms / cfg.dt_ms))
    dt = jnp.float32(cfg.dt_ms)
    inv_sqrt = jnp.float32(1.0 / np.sqrt(scale_n))

    # Effective receptor-modulated parameters
    tau_ampa = cfg.tau_ampa_ms
    tau_nmda = cfg.tau_nmda_ms
    tau_gabaa = cfg.tau_gabaa_ms * mod.tau_gabaa_mult
    tau_gabab = cfg.tau_gabab_ms
    tau_m = cfg.tau_m_ms

    dec_ampa = jnp.float32(np.exp(-cfg.dt_ms / max(0.5, tau_ampa)))
    dec_nmda = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, tau_nmda)))
    dec_gabaa = jnp.float32(np.exp(-cfg.dt_ms / max(0.5, tau_gabaa)))
    dec_gabab = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, tau_gabab)))
    dec_m = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, tau_m)))
    dec_v_e = jnp.float32(np.exp(-cfg.dt_ms / 20.0))
    dec_v_pv = jnp.float32(np.exp(-cfg.dt_ms / 10.0))
    dec_v_sst = jnp.float32(np.exp(-cfg.dt_ms / 20.0))
    dec_v_vip = jnp.float32(np.exp(-cfg.dt_ms / 15.0))

    # Combined modulations (associative across drugs)
    g_gabaa = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult)
    g_nmda_e = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = jnp.float32(mod.g_nmda_pv_mult)
    g_m_adapt = jnp.float32(0.45 * mod.g_m_adapt_mult)
    g_ee_lat = jnp.float32(mod.g_ee_lat_mult)
    g_ff_l4 = jnp.float32(mod.g_ff_l4_mult)
    vip_add = jnp.float32(mod.vip_drive_add)
    d2_gate = jnp.float32(mod.g_da_d2_gate_mult)

    # Balanced mean-field coupling: s_* are driven by mean population spike fractions
    # (O(1) in mean, variance O(1/scale_n)), so per-edge sums scale as 1/N (total conductance O(1))
    # keeping mean firing rates invariant across scale_n in {1, 2, 4}.
    k_ee = jnp.float32(0.55 / np.sqrt(cfg.n_e)) * g_ee_lat
    k_epv = jnp.float32(0.85 / np.sqrt(cfg.n_e))
    k_esst = jnp.float32(0.60 / np.sqrt(cfg.n_e))
    k_pve = jnp.float32(0.95 / np.sqrt(cfg.n_pv))
    k_sste = jnp.float32(0.50 / np.sqrt(cfg.n_sst))
    k_vipsst = jnp.float32(0.45 / np.sqrt(cfg.n_vip))

    init_carry = (
        jnp.full((n_e,), -65.0, dtype=jnp.float32),
        jnp.full((n_pv,), -65.0, dtype=jnp.float32),
        jnp.full((n_sst,), -65.0, dtype=jnp.float32),
        jnp.full((n_vip,), -65.0, dtype=jnp.float32),
        jnp.zeros((n_e,), dtype=jnp.float32),  # w_M adaptation
        jnp.zeros((), dtype=jnp.float32),  # s_ampa_e
        jnp.zeros((), dtype=jnp.float32),  # s_nmda_e
        jnp.zeros((), dtype=jnp.float32),  # s_gabaa_pv
        jnp.zeros((), dtype=jnp.float32),  # s_gabab_sst
        jnp.zeros((), dtype=jnp.float32),  # s_vip
        seed_key,
    )

    def _step(carry, _):
        v_e, v_pv, v_sst, v_vip, w_m, s_a, s_n, s_ga, s_gb, s_vip, key = carry
        key, k1, k2, k3, k4 = jax.random.split(key, 5)

        noise_e = jax.random.normal(k1, (n_e,), dtype=jnp.float32) * 5.2
        noise_pv = jax.random.normal(k2, (n_pv,), dtype=jnp.float32) * 4.2
        noise_sst = jax.random.normal(k3, (n_sst,), dtype=jnp.float32) * 3.8
        noise_vip = jax.random.normal(k4, (n_vip,), dtype=jnp.float32) * 3.5

        # Mg2+ voltage block for NMDA
        mg_e = 1.0 / (1.0 + 0.28 * jnp.exp(-0.062 * v_e))
        mg_pv = 1.0 / (1.0 + 0.28 * jnp.exp(-0.062 * v_pv))

        i_ampa_e = (k_ee * s_a) * (0.0 - v_e)
        i_nmda_e = (k_ee * 0.55 * g_nmda_e * s_n * mg_e) * (0.0 - v_e)
        i_gabaa_e = (k_pve * g_gabaa * s_ga) * (-75.0 - v_e)
        i_gabab_e = (k_sste * s_gb) * (-90.0 - v_e)
        i_ff_e = (14.8 * g_ff_l4 * d2_gate)

        # Dendritic minus somatic axial current (conserved dipole proxy in nA)
        i_ax_mean = jnp.mean(i_ampa_e + i_nmda_e - 0.85 * (i_gabaa_e + i_gabab_e)) * cfg.i_axial_scale_nA * 0.02

        v_e_inf = -65.0 + i_ff_e + 0.35 * (i_ampa_e + i_nmda_e + i_gabaa_e + i_gabab_e) - 0.8 * w_m + noise_e
        v_pv_inf = -65.0 + 13.8 + 0.35 * ((k_epv * (s_a + 0.85 * g_nmda_pv * s_n * mg_pv)) * (0.0 - v_pv)) + noise_pv
        v_sst_inf = -65.0 + 12.2 + 0.28 * ((k_esst * s_a) * (0.0 - v_sst) + (k_vipsst * s_vip) * (-75.0 - v_sst)) + noise_sst
        v_vip_inf = -65.0 + 11.5 + 8.0 * vip_add + noise_vip

        v_e_n = v_e_inf + (v_e - v_e_inf) * dec_v_e
        v_pv_n = v_pv_inf + (v_pv - v_pv_inf) * dec_v_pv
        v_sst_n = v_sst_inf + (v_sst - v_sst_inf) * dec_v_sst
        v_vip_n = v_vip_inf + (v_vip - v_vip_inf) * dec_v_vip

        sp_e = (v_e_n >= -52.0).astype(jnp.float32)
        sp_pv = (v_pv_n >= -52.0).astype(jnp.float32)
        sp_sst = (v_sst_n >= -52.0).astype(jnp.float32)
        sp_vip = (v_vip_n >= -52.0).astype(jnp.float32)

        v_e_n = jnp.where(sp_e > 0.5, -70.0, v_e_n)
        v_pv_n = jnp.where(sp_pv > 0.5, -70.0, v_pv_n)
        v_sst_n = jnp.where(sp_sst > 0.5, -70.0, v_sst_n)
        v_vip_n = jnp.where(sp_vip > 0.5, -70.0, v_vip_n)

        w_m_n = w_m * dec_m + g_m_adapt * sp_e
        re_m = jnp.mean(sp_e)
        rpv_m = jnp.mean(sp_pv)
        rsst_m = jnp.mean(sp_sst)
        rvip_m = jnp.mean(sp_vip)

        s_a_n = s_a * dec_ampa + re_m * 0.65
        s_n_n = jnp.clip(s_n * dec_nmda + re_m * 0.25, 0.0, 2.5)
        s_ga_n = s_ga * dec_gabaa + rpv_m * 0.80
        s_gb_n = jnp.clip(s_gb * dec_gabab + rsst_m * 0.45, 0.0, 2.0)
        s_vip_n = s_vip * dec_gabaa + rvip_m * 0.60

        out = (re_m, rpv_m, rsst_m, rvip_m, i_ax_mean)
        return (v_e_n, v_pv_n, v_sst_n, v_vip_n, w_m_n, s_a_n, s_n_n, s_ga_n, s_gb_n, s_vip_n, key), out

    _, (sp_e_t, sp_pv_t, sp_sst_t, sp_vip_t, i_ax_t) = jax.lax.scan(_step, init_carry, None, length=n_steps)
    return {
        "sp_e_t": sp_e_t,
        "sp_pv_t": sp_pv_t,
        "sp_sst_t": sp_sst_t,
        "sp_vip_t": sp_vip_t,
        "i_axial_nA_t": i_ax_t,
    }


_MOD_NUMERIC_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(ReceptorModulation) if f.name != "label"
)


def _float_key_bits(val: float) -> bytes:
    """Exact IEEE-754 key bytes (distinguishes -0.0 from 0.0, canonicalizes NaN)."""
    f = float(val)
    if math.isnan(f):
        return b"nan"
    return struct.pack("!d", f)


def _unfloat_key_bits(bits: bytes) -> float:
    if bits == b"nan":
        return float("nan")
    return struct.unpack("!d", bits)[0]


def _mod_numeric_key(mod: ReceptorModulation) -> tuple[bytes, ...]:
    """Immutable hashable key for all numeric fields of ``ReceptorModulation`` (excludes label)."""
    return tuple(_float_key_bits(getattr(mod, k)) for k in _MOD_NUMERIC_FIELDS)


def _mod_from_numeric_key(mod_key: tuple[bytes, ...]) -> ReceptorModulation:
    return ReceptorModulation(
        **{
            name: _unfloat_key_bits(bits)
            for name, bits in zip(_MOD_NUMERIC_FIELDS, mod_key, strict=True)
        }
    )


def _freeze_static_value(value: Any) -> Any:
    """Convert configs (including nested dataclasses/dicts/lists) to immutable hashable keys."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", _float_key_bits(value))
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("none", None)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            "dc",
            type(value),
            tuple(
                (f.name, _freeze_static_value(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            ),
        )
    if isinstance(value, Mapping):
        return (
            "map",
            tuple(
                sorted(
                    ((type(k).__qualname__, str(k), _freeze_static_value(k), _freeze_static_value(v)) for k, v in value.items()),
                    key=lambda item: (item[0], item[1]),
                )
            ),
        )
    if isinstance(value, (tuple, list)):
        return ("seq", type(value), tuple(_freeze_static_value(v) for v in value))
    return ("other", value)


def _thaw_static_value(key: Any) -> Any:
    """Reconstruct a config object solely from its ``_freeze_static_value`` key."""
    tag = key[0]
    if tag in ("bool", "int", "str", "none", "other"):
        return key[1]
    if tag == "float":
        return _unfloat_key_bits(key[1])
    if tag == "dc":
        cls, items = key[1], key[2]
        return cls(**{name: _thaw_static_value(val) for name, val in items})
    if tag == "map":
        return {_thaw_static_value(k): _thaw_static_value(v) for _, _, k, v in key[1]}
    if tag == "seq":
        seq_type, items = key[1], key[2]
        return seq_type(_thaw_static_value(v) for v in items)
    raise ValueError(f"Unknown static key tag: {tag!r}")


@functools.lru_cache(maxsize=64)
def _get_compiled_column_batch_sim(
    cfg_key: Any,
    mod_key: tuple[bytes, ...],
    scale_n_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(...))`` callable for ``_simulate_single_seed``.

    Keys on every ``cfg`` field, every numeric ``ReceptorModulation`` field
    (excluding metadata ``label``), ``scale_n``, ``jax_enable_x64``, and backend
    so repeat calls avoid recompiling while preserving exact XLA constant folding.
    """
    _ = (use_x64, backend)
    cfg = _thaw_static_value(cfg_key)
    mod = _mod_from_numeric_key(mod_key)
    scale_n = _unfloat_key_bits(scale_n_bits)
    return jax.jit(jax.vmap(lambda k: _simulate_single_seed(k, cfg, mod, scale_n)))


def simulate_integrated_column_batch(
    seeds: list[int],
    cfg: IntegratedColumnConfig | None = None,
    mod: ReceptorModulation | None = None,
    *,
    scale_n: float = 1.0,
) -> dict[str, np.ndarray]:
    """Vectorized CRN simulation across seeds on CPU/GPU."""
    validate_integrated_city_seeds(seeds)
    cfg = cfg or IntegratedColumnConfig()
    mod = mod or ReceptorModulation.identity()
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    jit_fn = _get_compiled_column_batch_sim(
        _freeze_static_value(cfg),
        _mod_numeric_key(mod),
        _float_key_bits(scale_n),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    raw = jit_fn(keys)
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def compute_four_modality_observables(
    batch: dict[str, np.ndarray],
    cfg: IntegratedColumnConfig,
    aug: AugmentationConfig,
    *,
    scale_n: float = 1.0,
) -> dict[str, Any]:
    """Compute SPK, LFP/CSD, EEG (Frank 1952), MEG (Sarvas 1987) and Parseval bandpower."""
    w0 = int(round(cfg.warmup_ms / cfg.dt_ms))
    dt_s = cfg.dt_ms * 1e-3
    n_e_actual = max(8, int(round(cfg.n_e * scale_n)))
    sp_e = batch["sp_e_t"][:, w0:]
    sp_pv = batch["sp_pv_t"][:, w0:]
    sp_sst = batch["sp_sst_t"][:, w0:]
    sp_vip = batch["sp_vip_t"][:, w0:]
    i_ax = batch["i_axial_nA_t"][:, w0:]  # (S, T)

    # 1. SPK metrics
    rate_e_hz = np.mean(sp_e, axis=1) / dt_s
    rate_pv_hz = np.mean(sp_pv, axis=1) / dt_s
    rate_sst_hz = np.mean(sp_sst, axis=1) / dt_s
    rate_vip_hz = np.mean(sp_vip, axis=1) / dt_s
    # Population Fano factor over 20 ms bins using realized n_e_actual
    bin_w = max(1, int(round(20.0 / cfg.dt_ms)))
    n_bins_t = sp_e.shape[1] // bin_w
    binned = np.sum(sp_e[:, : n_bins_t * bin_w].reshape(sp_e.shape[0], n_bins_t, bin_w), axis=2) * n_e_actual
    fano = np.var(binned, axis=1) / np.maximum(1e-9, np.mean(binned, axis=1))

    # 2. LFP / CSD & Kirchhoff conservation checked across ALL seeds in batch
    fd = _jax_float_dtype()
    kirchhoff_err = 0.0
    for si in range(i_ax.shape[0]):
        dip_s = conserved_dipole_sources(jnp.asarray(i_ax[si], dtype=fd), cfg.z_soma_m, cfg.z_dend_m)
        kirchhoff_err = max(kirchhoff_err, float(jnp.max(jnp.abs(dip_s["net_current_nA"]))))
    i_ax_rep = jnp.asarray(i_ax[0], dtype=fd)
    dz_bin = (cfg.z_dend_m - cfg.z_soma_m) / max(1, cfg.idx_dend - cfg.idx_soma)
    phi_t, _, _ = laminar_csd_from_dipole(
        i_ax_rep,
        dz_bin,
        cfg.n_csd_bins,
        cfg.idx_soma,
        cfg.idx_dend,
        sigma_S_m=aug.conductivity_s_per_m,
        column_area_m2=cfg.column_area_m2,
    )
    lfp_rep = np.asarray(phi_t[:, cfg.idx_dend] - phi_t[:, cfg.idx_soma], dtype=np.float64)

    # 3 & 4. EEG & MEG via SphereForward over tiled columns (using seed realizations)
    head = build_tiled_head_forward(aug)
    n_s = i_ax.shape[0]
    dz = cfg.z_dend_m - cfg.z_soma_m
    col_dips = np.stack([i_ax[m % n_s] * 1e-9 * dz for m in range(aug.n_columns)], axis=1)  # (T, M)
    eeg_t = np.asarray(head["fwd_eeg"].apply(jnp.asarray(col_dips, dtype=jnp.float32)), dtype=np.float64)
    meg_t = np.asarray(head["fwd_meg"].apply(jnp.asarray(col_dips, dtype=jnp.float32)), dtype=np.float64)

    # RMS sensor time-series summary for Parseval bandpower
    eeg_sig = np.mean(eeg_t[:, : max(1, aug.n_sensors // 2)], axis=1) - np.mean(
        eeg_t[:, max(1, aug.n_sensors // 2) :], axis=1
    )
    meg_sig = meg_t[:, int(np.argmax(np.std(meg_t, axis=0)))]

    def _bands(sig: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for bname, (flo, fhi) in BANDS_HZ.items():
            bp = onesided_psd_and_bandpower(jnp.asarray(sig, dtype=fd), dt_s, flo, fhi)
            out[bname] = float(bp["band_power"])
        return out

    # Parseval check on LFP signal
    bp_all = onesided_psd_and_bandpower(jnp.asarray(lfp_rep, dtype=fd), dt_s, 0.0, 0.5 / dt_s)
    var_lfp = float(np.var(lfp_rep))
    parseval_rel = abs(float(bp_all["band_power"]) - var_lfp) / max(1e-30, var_lfp)

    return {
        "spk": {
            "rate_e_hz_mean": float(np.mean(rate_e_hz)),
            "rate_e_hz_per_seed": [float(x) for x in rate_e_hz],
            "rate_pv_hz_mean": float(np.mean(rate_pv_hz)),
            "rate_sst_hz_mean": float(np.mean(rate_sst_hz)),
            "rate_vip_hz_mean": float(np.mean(rate_vip_hz)),
            "fano_e_mean": float(np.mean(fano)),
        },
        "lfp": {
            "rms_V": float(np.sqrt(np.mean(lfp_rep**2))),
            "bands_V2": _bands(lfp_rep),
            "kirchhoff_max_abs_net_nA": kirchhoff_err,
            "parseval_rel_err": float(parseval_rel),
        },
        "eeg": {
            "rms_V": float(np.sqrt(np.mean(eeg_sig**2))),
            "bands_V2": _bands(eeg_sig),
        },
        "meg": {
            "rms_T": float(np.sqrt(np.mean(meg_sig**2))),
            "bands_T2": _bands(meg_sig),
        },
    }
