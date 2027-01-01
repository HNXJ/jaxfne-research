"""Two-compartment (apical + somatic) laminar E/PV/SOM/VIP microcircuit on jaxfne>=0.5.20.

Self-contained module (accepts plain float/dict modulation parameters; does NOT import
``receptors_v2.py``). Computes 4-modality observables:
  - SPK: E, PV, SOM, VIP firing rates
  - LFP/CSD: strictly Kirchhoff-conserved axial dipole via
    ``jaxfne.multiscale.observation.{conserved_dipole_sources, laminar_csd_from_dipole}``
  - EEG & MEG: ``SphereForward`` (Frank 1952 EEG, Sarvas 1987 MEG) + radial MEG nullity check
  - Self vs cross-cell coherence power decomposition in ``float32`` via
    ``jaxfne.analysis.cross_to_self_power_ratio`` (note: uses a simplified
    ``0.35x`` negated proxy between apical and somatic spectra to exercise
    ``cross_to_self_power_ratio`` in ``float32``, rather than the full
    ``laminar_csd_from_dipole`` potential field).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.analysis import cross_to_self_power_ratio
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
)
from jomission.integrated.core import (
    _freeze_static_value,
    _thaw_static_value,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import _jax_float_dtype

BANDS_HZ: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}


@dataclass(frozen=True)
class DendriticLaminarConfig:
    """Biophysical parameters for the 2-compartment laminar microcircuit."""

    n_e: int = 32
    n_pv: int = 8
    n_som: int = 6
    n_vip: int = 4
    dt_ms: float = 0.5
    duration_ms: float = 600.0
    warmup_ms: float = 100.0
    # Axial coupling between apical (L1/L2/3) and somatic (L5) compartments
    g_ax: float = 0.35
    g_leak_s: float = 0.05
    g_leak_d: float = 0.05
    v_rest_mV: float = -65.0
    v_thresh_e_mV: float = -50.0
    v_reset_mV: float = -68.0
    # Synaptic time constants (ms)
    tau_ampa_ms: float = 5.0
    tau_nmda_ms: float = 70.0
    tau_gabaa_ms: float = 8.0
    tau_som_ms: float = 20.0
    tau_vip_ms: float = 15.0
    # Geometry for Kirchhoff dipole & laminar CSD
    z_soma_m: float = -0.0005
    z_dend_m: float = 0.0005
    n_csd_bins: int = 9
    idx_soma: int = 2
    idx_dend: int = 6
    column_area_m2: float = 1.0e-6
    i_axial_scale_nA: float = 0.25


def _parse_modulation(mod: Mapping[str, float] | None) -> dict[str, float]:
    """Normalize plain float/dict modulation parameters."""
    m = dict(mod or {})
    return {
        "g_nmda_mult": float(m.get("g_nmda_mult", 1.0)),
        "ht2a_apical_gain": float(m.get("ht2a_apical_gain", 1.0)),
        "ht2a_apical_depol_mV": float(m.get("ht2a_apical_depol_mV", 0.0)),
        "ht1a_girk_mV": float(m.get("ht1a_girk_mV", 0.0)),
        "g_hcn_mult": float(m.get("g_hcn_mult", 1.0)),
        "som_apical_mult": float(m.get("som_apical_mult", 1.0)),
        "pv_soma_mult": float(m.get("pv_soma_mult", 1.0)),
        "vip_drive_add": float(m.get("vip_drive_add", 0.0)),
        "ff_drive_mult": float(m.get("ff_drive_mult", 1.0)),
        "fb_drive_mult": float(m.get("fb_drive_mult", 1.0)),
    }


def _build_head_forwards() -> tuple[SphereForward, SphereForward]:
    col_pos, col_nrm = folded_sphere_surface(1, radius_m=0.075, fold_amplitude_m=0.008)
    eeg_pos, _ = sphere_sensor_cap(16, radius_m=0.090)
    meg_pos, meg_nrm = sphere_sensor_cap(16, radius_m=0.110)
    w_eeg = eeg_sphere_leadfield(
        eeg_pos, col_pos, col_nrm, conductivity_s_per_m=0.33, average_reference=True
    )
    w_meg = meg_sphere_leadfield(meg_pos, meg_nrm, col_pos, col_nrm)
    return (
        SphereForward(modality="eeg", W=w_eeg, model="frank1952_sphere", units="V/(A*m)"),
        SphereForward(modality="meg", W=w_meg, model="sarvas1987_sphere", units="T/(A*m)"),
    )


def _simulate_single_seed_impl(
    seed_key: jax.Array,
    cfg: DendriticLaminarConfig,
    g_nmda_mult: float,
    ht2a_apical_gain: float,
    ht2a_apical_depol_mV: float,
    ht1a_girk_mV: float,
    g_hcn_mult: float,
    som_apical_mult: float,
    pv_soma_mult: float,
    vip_drive_add: float,
    ff_drive_mult: float,
    fb_drive_mult: float,
) -> dict[str, jax.Array]:
    """JAX-jitted simulation of 2-compartment E (soma + apical) + PV + SOM + VIP microcircuit."""
    n_steps = int(round(cfg.duration_ms / cfg.dt_ms))
    fd = _jax_float_dtype()
    dt = jnp.asarray(cfg.dt_ms, dtype=fd)
    dec_ampa = jnp.exp(-dt / cfg.tau_ampa_ms)
    dec_nmda = jnp.exp(-dt / cfg.tau_nmda_ms)
    dec_gabaa = jnp.exp(-dt / cfg.tau_gabaa_ms)
    dec_som = jnp.exp(-dt / cfg.tau_som_ms)
    dec_vip = jnp.exp(-dt / cfg.tau_vip_ms)
    dec_pv = jnp.exp(-dt / 10.0)
    dec_in = jnp.exp(-dt / 18.0)

    # HCN / I_h apical leak pulls V_d toward E_h (-45 mV) while lowering apical R_in (shunting)
    g_hcn = 0.04 * g_hcn_mult
    e_hcn = -45.0
    g_ax = cfg.g_ax

    init_carry = (
        jnp.full((cfg.n_e,), cfg.v_rest_mV, dtype=fd),  # v_s
        jnp.full((cfg.n_e,), cfg.v_rest_mV + 2.0, dtype=fd),  # v_d
        jnp.full((cfg.n_pv,), cfg.v_rest_mV, dtype=fd),  # v_pv
        jnp.full((cfg.n_som,), cfg.v_rest_mV, dtype=fd),  # v_som
        jnp.full((cfg.n_vip,), cfg.v_rest_mV, dtype=fd),  # v_vip
        jnp.zeros((), dtype=fd),  # s_ampa_ff
        jnp.zeros((), dtype=fd),  # s_nmda_d
        jnp.zeros((), dtype=fd),  # s_pv
        jnp.zeros((), dtype=fd),  # s_som
        jnp.zeros((), dtype=fd),  # s_vip
        seed_key,
    )

    def _step(carry, t_idx):
        v_s, v_d, v_pv, v_som, v_vip, s_ampa, s_nmda, s_pv, s_som, s_vip, key = carry
        key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
        t_s = t_idx * dt * 1e-3

        # Oscillatory feedforward (gamma/beta) + top-down feedback (alpha/theta) drives
        ff_drive = ff_drive_mult * (0.95 + 0.25 * jnp.sin(2.0 * jnp.pi * 18.0 * t_s))
        fb_drive = fb_drive_mult * (1.15 + 0.35 * jnp.sin(2.0 * jnp.pi * 8.0 * t_s))

        n_s = jax.random.normal(k1, (cfg.n_e,), dtype=fd) * 3.8
        n_d = jax.random.normal(k2, (cfg.n_e,), dtype=fd) * 3.2
        n_pv = jax.random.normal(k3, (cfg.n_pv,), dtype=fd) * 3.5
        n_som = jax.random.normal(k4, (cfg.n_som,), dtype=fd) * 3.0
        n_vip = jax.random.normal(k5, (cfg.n_vip,), dtype=fd) * 2.8

        # Voltage-gated Mg2+ block for apical NMDA plateau current
        v_d_clip = jnp.clip(v_d, -90.0, 20.0)
        b_mg = 1.0 / (1.0 + 0.28 * jnp.exp(-0.062 * v_d_clip))

        # Axial current (positive = apical depolarized relative to soma -> inward axial current to soma)
        i_axial = g_ax * (v_d - v_s)

        # Apical L1/L2/3 compartment: feedback AMPA + NMDA plateau + 5-HT2A gain/depol + HCN + SOM inhibition
        i_nmda_d = g_nmda_mult * ht2a_apical_gain * 1.45 * b_mg * (0.65 * fb_drive + s_nmda) * (0.0 - v_d_clip) * 0.06
        i_fb_d = ht2a_apical_gain * 13.5 * fb_drive + ht2a_apical_depol_mV * 1.8
        i_hcn = g_hcn * (e_hcn - v_d) * 3.5
        i_som_inh = som_apical_mult * 10.5 * s_som
        dv_d = dt * (
            -cfg.g_leak_d * (v_d - cfg.v_rest_mV)
            - 0.28 * i_axial
            + 0.09 * (i_fb_d + i_nmda_d + i_hcn - i_som_inh + n_d)
        )
        v_d_new = jnp.clip(v_d + dv_d, -85.0, -15.0)

        # Somatic L5 compartment: axial coupling + FF AMPA + PV perisomatic GABA_A + 5-HT1A GIRK
        i_ff_s = 12.0 * ff_drive + 6.5 * s_ampa
        i_pv_inh = pv_soma_mult * 16.0 * s_pv
        i_girk = -ht1a_girk_mV * 1.2
        dv_s = dt * (
            -cfg.g_leak_s * (v_s - cfg.v_rest_mV)
            + 0.32 * i_axial
            + 0.09 * (i_ff_s - i_pv_inh + i_girk + n_s)
        )
        v_s_pre = v_s + dv_s
        spk_e = (v_s_pre >= cfg.v_thresh_e_mV).astype(fd)
        v_s_new = jnp.where(spk_e > 0.5, cfg.v_reset_mV, jnp.clip(v_s_pre, -85.0, -40.0))

        # Perisomatic PV interneurons
        v_pv_pre = dec_pv * v_pv + (1.0 - dec_pv) * (cfg.v_rest_mV + 10.5 * ff_drive + 18.0 * s_ampa + n_pv)
        spk_pv = (v_pv_pre >= -52.0).astype(fd)
        v_pv_new = jnp.where(spk_pv > 0.5, cfg.v_reset_mV, v_pv_pre)

        # Apical-targeting SOM interneurons (inhibited by VIP; balanced so SOM is active at baseline)
        v_som_pre = dec_in * v_som + (1.0 - dec_in) * (cfg.v_rest_mV + 13.5 * fb_drive + 18.0 * s_ampa - 6.0 * s_vip + n_som)
        spk_som = (v_som_pre >= -52.0).astype(fd)
        v_som_new = jnp.where(spk_som > 0.5, cfg.v_reset_mV, v_som_pre)

        # Disinhibitory VIP interneurons
        v_vip_pre = dec_in * v_vip + (1.0 - dec_in) * (cfg.v_rest_mV + 7.5 + 6.0 * vip_drive_add + 7.0 * fb_drive + n_vip)
        spk_vip = (v_vip_pre >= -52.0).astype(fd)
        v_vip_new = jnp.where(spk_vip > 0.5, cfg.v_reset_mV, v_vip_pre)

        r_e = jnp.mean(spk_e)
        r_pv = jnp.mean(spk_pv)
        r_som = jnp.mean(spk_som)
        r_vip = jnp.mean(spk_vip)

        s_ampa_new = dec_ampa * s_ampa + r_e
        s_nmda_new = dec_nmda * s_nmda + r_e
        s_pv_new = dec_gabaa * s_pv + r_pv
        s_som_new = dec_som * s_som + r_som
        s_vip_new = dec_vip * s_vip + r_vip

        # Per-cell axial current (nA) for conserved dipole and cross-to-self decomposition
        i_ax_cell_nA = cfg.i_axial_scale_nA * (v_d_new - v_s_new)

        new_carry = (
            v_s_new,
            v_d_new,
            v_pv_new,
            v_som_new,
            v_vip_new,
            s_ampa_new,
            s_nmda_new,
            s_pv_new,
            s_som_new,
            s_vip_new,
            key,
        )
        obs = (r_e, r_pv, r_som, r_vip, jnp.mean(v_d_new), jnp.mean(v_s_new), i_ax_cell_nA)
        return new_carry, obs

    _, (r_e_t, r_pv_t, r_som_t, r_vip_t, vd_t, vs_t, i_ax_cell_t) = jax.lax.scan(
        _step, init_carry, jnp.arange(n_steps, dtype=fd)
    )
    return {
        "r_e": r_e_t,
        "r_pv": r_pv_t,
        "r_som": r_som_t,
        "r_vip": r_vip_t,
        "v_d_mV": vd_t,
        "v_s_mV": vs_t,
        "i_ax_cell_nA": i_ax_cell_t,  # (T, n_e)
    }


@functools.lru_cache(maxsize=64)
def _get_compiled_sim(
    cfg_key: Any,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit`` callable for ``_simulate_single_seed_impl``.

    Keys on every ``DendriticLaminarConfig`` field, ``jax_enable_x64``, and
    backend so repeat calls avoid recompiling while preserving exact XLA
    constant folding and bit-identity.
    """
    _ = (use_x64, backend)
    cfg = _thaw_static_value(cfg_key)
    return jax.jit(
        lambda key, *args: _simulate_single_seed_impl(key, cfg, *args)
    )


def _make_jit_sim(cfg: DendriticLaminarConfig):
    return _get_compiled_sim(
        _freeze_static_value(cfg),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )


def simulate_dendritic_laminar_condition(
    mod: Mapping[str, float] | None,
    seeds: list[int],
    *,
    cfg: DendriticLaminarConfig | None = None,
    _jit_sim=None,
) -> dict[str, Any]:
    """Run one condition across seeds and return 4-modality observables + coherence ratio."""
    cfg = cfg or DendriticLaminarConfig()
    if not seeds:
        raise ValueError("seeds must be non-empty")
    pm = _parse_modulation(mod)
    jit_sim = _jit_sim if _jit_sim is not None else _make_jit_sim(cfg)
    fwd_eeg, fwd_meg = _build_head_forwards()

    warmup_steps = int(round(cfg.warmup_ms / cfg.dt_ms))
    dz_bin_m = (cfg.z_dend_m - cfg.z_soma_m) / float(cfg.idx_dend - cfg.idx_soma)
    fs_hz = 1000.0 / cfg.dt_ms

    rates: dict[str, list[float]] = {"E": [], "PV": [], "SOM": [], "VIP": []}
    mean_vd_list: list[float] = []
    mean_vs_list: list[float] = []
    dipole_pow_list: list[float] = []
    kirchhoff_err_max = 0.0
    eeg_rms_list: list[float] = []
    meg_rms_list: list[float] = []
    c2s_m_list: list[np.ndarray] = []
    c2s_self_list: list[np.ndarray] = []
    c2s_cross_list: list[np.ndarray] = []

    for sv in seeds:
        key = jax.random.PRNGKey(int(sv))
        out = jit_sim(
            key,
            pm["g_nmda_mult"],
            pm["ht2a_apical_gain"],
            pm["ht2a_apical_depol_mV"],
            pm["ht1a_girk_mV"],
            pm["g_hcn_mult"],
            pm["som_apical_mult"],
            pm["pv_soma_mult"],
            pm["vip_drive_add"],
            pm["ff_drive_mult"],
            pm["fb_drive_mult"],
        )
        r_e = np.asarray(out["r_e"][warmup_steps:], dtype=np.float64)
        r_pv = np.asarray(out["r_pv"][warmup_steps:], dtype=np.float64)
        r_som = np.asarray(out["r_som"][warmup_steps:], dtype=np.float64)
        r_vip = np.asarray(out["r_vip"][warmup_steps:], dtype=np.float64)
        vd = np.asarray(out["v_d_mV"][warmup_steps:], dtype=np.float64)
        vs = np.asarray(out["v_s_mV"][warmup_steps:], dtype=np.float64)
        i_ax_cells = out["i_ax_cell_nA"][warmup_steps:, :]  # (T_post, n_e)

        rates["E"].append(float(np.mean(r_e) * fs_hz))
        rates["PV"].append(float(np.mean(r_pv) * fs_hz))
        rates["SOM"].append(float(np.mean(r_som) * fs_hz))
        rates["VIP"].append(float(np.mean(r_vip) * fs_hz))
        mean_vd_list.append(float(np.mean(vd)))
        mean_vs_list.append(float(np.mean(vs)))

        # Conserved Kirchhoff dipole & laminar CSD (float64)
        i_ax_sum = jnp.sum(i_ax_cells, axis=1)
        dip = conserved_dipole_sources(i_ax_sum, cfg.z_soma_m, cfg.z_dend_m)
        k_err = float(jnp.max(jnp.abs(dip["net_current_nA"])))
        kirchhoff_err_max = max(kirchhoff_err_max, k_err)

        phi_lfp, _, _ = laminar_csd_from_dipole(
            i_ax_sum,
            dz_bin_m,
            cfg.n_csd_bins,
            cfg.idx_soma,
            cfg.idx_dend,
            sigma_S_m=0.3,
            column_area_m2=cfg.column_area_m2,
        )

        # EEG / MEG forward projection (single dipole column)
        q_am = dip["dipole_Am"][:, None]  # (T, 1)
        eeg_sig = q_am @ fwd_eeg.W.T  # (T, n_sensors)
        meg_sig = q_am @ fwd_meg.W.T
        eeg_rms_list.append(float(np.sqrt(np.mean(np.asarray(eeg_sig, dtype=np.float64) ** 2))))
        meg_rms_list.append(float(np.sqrt(np.mean(np.asarray(meg_sig, dtype=np.float64) ** 2))))
        dipole_pow_list.append(float(np.mean(np.asarray(dip["dipole_Am"], dtype=np.float64) ** 2)))

        # Build float32 phi_contrib[K=1, P=2, M=half_n_e, C=2, F=n_freq, R=1] for cross_to_self_power_ratio
        # Split E cells into 2 sub-populations (P=2), somatic vs apical channel (C=2)
        half = cfg.n_e // 2
        i_cells_np = np.asarray(i_ax_cells, dtype=np.float64)
        spec_cells = np.fft.rfft(i_cells_np, axis=0)  # (F, n_e)
        freqs = np.fft.rfftfreq(i_cells_np.shape[0], d=cfg.dt_ms * 1e-3)
        n_f = int(freqs.size)
        # Convert to LFP-order volts at apical (positive) vs weaker somatic (negative, 0.35x) channel
        lfp_scale = 1.0e-5
        phi_ap = spec_cells.T * lfp_scale  # (n_e, F)
        phi_so = -spec_cells.T * (0.35 * lfp_scale)
        phi_6d = np.zeros((1, 2, half, 2, n_f, 1), dtype=np.complex64)
        phi_6d[0, 0, :, 0, :, 0] = phi_ap[:half, :].astype(np.complex64)
        phi_6d[0, 1, :, 0, :, 0] = phi_ap[half : 2 * half, :].astype(np.complex64)
        phi_6d[0, 0, :, 1, :, 0] = phi_so[:half, :].astype(np.complex64)
        phi_6d[0, 1, :, 1, :, 0] = phi_so[half : 2 * half, :].astype(np.complex64)

        layer_masks = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)  # apical, somatic
        band_masks = jnp.array(
            [
                ((freqs >= lo) & (freqs < hi)).astype(np.float32)
                for lo, hi in BANDS_HZ.values()
            ],
            dtype=jnp.float32,
        )
        c2s = cross_to_self_power_ratio(jnp.asarray(phi_6d), layer_masks, band_masks)
        c2s_m_list.append(np.asarray(c2s["M"], dtype=np.float32))
        c2s_self_list.append(np.asarray(c2s["P_self"], dtype=np.float32))
        c2s_cross_list.append(np.asarray(c2s["P_cross"], dtype=np.float32))

    band_names = list(BANDS_HZ.keys())
    m_mean = np.mean(np.stack(c2s_m_list, axis=0), axis=0)
    self_mean = np.mean(np.stack(c2s_self_list, axis=0), axis=0)
    cross_mean = np.mean(np.stack(c2s_cross_list, axis=0), axis=0)
    c2s_finite = bool(
        np.all(np.isfinite(m_mean))
        and np.all(np.isfinite(self_mean))
        and np.all(np.isfinite(cross_mean))
    )

    return {
        "modulation": pm,
        "rates_hz": {k: float(np.mean(v)) for k, v in rates.items()},
        "mean_v_d_mV": float(np.mean(mean_vd_list)),
        "mean_v_s_mV": float(np.mean(mean_vs_list)),
        "dipole_power_Am2": float(np.mean(dipole_pow_list)),
        "eeg_rms_V": float(np.mean(eeg_rms_list)),
        "meg_rms_T": float(np.mean(meg_rms_list)),
        "kirchhoff_error_max_nA": float(kirchhoff_err_max),
        "cross_to_self_float32": {
            "layers": ["apical", "somatic"],
            "bands": band_names,
            "M": m_mean.tolist(),
            "P_self": self_mean.tolist(),
            "P_cross": cross_mean.tolist(),
            "all_finite": c2s_finite,
        },
        "lfp_last_shape": [int(phi_lfp.shape[0]), int(phi_lfp.shape[1])],
    }


def _test_weak_beside_strong_float32() -> dict[str, Any]:
    """Verify cross_to_self_power_ratio stays finite in float32 for weak channel beside strong channel."""
    rng = np.random.default_rng(10350)
    # Strong channel: 1e-3; weak channel: 1e-22 (|weak|^2 = 1e-44 underflows float32!)
    z_strong = (rng.normal(size=(2, 2, 4, 1, 8, 1)) + 1j * rng.normal(size=(2, 2, 4, 1, 8, 1))) * 1.0e-3
    z_weak = (rng.normal(size=(2, 2, 4, 1, 8, 1)) + 1j * rng.normal(size=(2, 2, 4, 1, 8, 1))) * 1.0e-22
    phi = np.concatenate([z_strong, z_weak], axis=3).astype(np.complex64)
    layer_masks = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    band_masks = jnp.ones((1, 8), dtype=jnp.float32)
    out = cross_to_self_power_ratio(jnp.asarray(phi), layer_masks, band_masks)
    m_arr = np.asarray(out["M"], dtype=np.float32)
    ps_arr = np.asarray(out["P_self"], dtype=np.float32)
    pc_arr = np.asarray(out["P_cross"], dtype=np.float32)
    return {
        "dtype": str(out["M"].dtype),
        "M_strong_weak": m_arr[:, 0].tolist(),
        "P_self_strong_weak": ps_arr[:, 0].tolist(),
        "P_cross_strong_weak": pc_arr[:, 0].tolist(),
        "M_all_finite": bool(np.all(np.isfinite(m_arr))),
        "P_self_all_finite": bool(np.all(np.isfinite(ps_arr))),
        "P_cross_all_finite": bool(np.all(np.isfinite(pc_arr))),
        "passed": bool(
            np.all(np.isfinite(m_arr))
            and np.all(np.isfinite(ps_arr))
            and np.all(np.isfinite(pc_arr))
        ),
    }


def run_dendritic_laminar_validation(
    seeds: list[int] | None = None,
    *,
    cfg: DendriticLaminarConfig | None = None,
) -> dict[str, Any]:
    """Validate Baseline, 5-HT2A_Apical, SOM_Apical_Boost, and NMDA_Block conditions."""
    seeds = list(seeds if seeds is not None else [10351, 10352])
    cfg = cfg or DendriticLaminarConfig()
    jit_sim = _make_jit_sim(cfg)

    conditions_spec: dict[str, dict[str, float]] = {
        "Baseline": {},
        "5-HT2A_Apical": {"ht2a_apical_gain": 1.45, "ht2a_apical_depol_mV": 6.0},
        "SOM_Apical_Boost": {"som_apical_mult": 3.0},
        "NMDA_Block": {"g_nmda_mult": 0.15},
    }
    cond_results: dict[str, Any] = {}
    for cname, mod in conditions_spec.items():
        cond_results[cname] = simulate_dendritic_laminar_condition(
            mod, seeds, cfg=cfg, _jit_sim=jit_sim
        )

    radial_check = verify_radial_meg_nullity_and_eeg_sensitivity()
    weak_strong_check = _test_weak_beside_strong_float32()

    max_kirchhoff_err = max(v["kirchhoff_error_max_nA"] for v in cond_results.values())
    all_c2s_finite = all(v["cross_to_self_float32"]["all_finite"] for v in cond_results.values())

    base = cond_results["Baseline"]
    ht2a = cond_results["5-HT2A_Apical"]
    som = cond_results["SOM_Apical_Boost"]
    nmda = cond_results["NMDA_Block"]

    som_suppresses_vd = bool(som["mean_v_d_mV"] < base["mean_v_d_mV"])
    som_suppresses_dip = bool(som["dipole_power_Am2"] < base["dipole_power_Am2"])
    ht2a_boosts_vd = bool(ht2a["mean_v_d_mV"] > base["mean_v_d_mV"])
    ht2a_boosts_dip = bool(ht2a["dipole_power_Am2"] > base["dipole_power_Am2"])
    nmda_block_reduces_vd = bool(nmda["mean_v_d_mV"] < base["mean_v_d_mV"])

    checks = {
        "kirchhoff_conservation_lt_1e12": bool(max_kirchhoff_err < 1e-12),
        "sarvas_radial_meg_null_lt_1e15": bool(radial_check["max_abs_meg_radial_T_per_Am"] < 1e-15),
        "c2s_float32_all_finite": bool(all_c2s_finite),
        "weak_beside_strong_float32_finite": bool(weak_strong_check["passed"]),
        "som_suppresses_apical_vd": som_suppresses_vd,
        "som_suppresses_dipole_power": som_suppresses_dip,
        "ht2a_boosts_apical_vd": ht2a_boosts_vd,
        "ht2a_boosts_dipole_power": ht2a_boosts_dip,
        "nmda_block_reduces_apical_vd": nmda_block_reduces_vd,
    }
    return {
        "schema": "dendritic_laminar_validation_v1",
        "seeds": seeds,
        "max_kirchhoff_error_nA": float(max_kirchhoff_err),
        "radial_meg_eeg_check": radial_check,
        "weak_beside_strong_float32_test": weak_strong_check,
        "conditions": cond_results,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
    }
