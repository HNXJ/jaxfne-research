"""Physiological Non-Collinear Full-CSD Dendritic Pharmacology v4 on ``jaxfne>=0.5.20`` (originated on 0.5.19).

Extends ``dendritic_pharmacology_v3`` to close the final 1/10 check
(``propofol_suppresses_dipole_power``) while keeping the exact physiological
non-collinear 9-contact full-CSD architecture:
  - ``P0`` L2/3 apical: ``(4, 7)``
  - ``P1`` L5 somatic/basal: ``(2, 5)``
  - ``P2`` L4/perisomatic PV return: ``(2, 4)``
  - 11 conditions on ``receptors_v3`` (zero CB1 double-suppression)
  - Fresh seeds: ``[11101, 11102]``
  - Conductance-based shunting GABA_A inhibition (``E_Cl = -75.0 mV``,
    ``i_som_inh = g_gabaa * g_gabab * 0.90 * s_som * (v_d + 75.0)``,
    ``i_pv_inh = g_gabaa * 0.75 * s_pv * (v_s + 75.0)``, ``i_fb_d = 13.2``)
    so Propofol hyperpolarizes ``v_d`` without 8 Hz current-based oscillation,
    shrinking dipole power strictly below baseline while keeping
    ``E_base in [4, 18] Hz`` and ``PV_base in [8, 35] Hz``.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.analysis import cross_to_self_power_ratio
from jaxfne.multiscale.observation import (
    conserved_dipole_sources,
    laminar_csd_from_dipole,
)
from jomission.integrated.core import verify_radial_meg_nullity_and_eeg_sensitivity
from jomission.integrated.dendritic_laminar_circuit import (
    BANDS_HZ,
    DendriticLaminarConfig,
    _build_head_forwards,
)
from jomission.integrated.pharmacology import _jax_float_dtype
from jomission.integrated.receptors_v3 import (
    ExtendedReceptorModulation,
    benzodiazepine_gabaa_v3,
    endocannabinoid_cb1_v3,
    hcn_ih_blocker_modulation,
    ketamine_v2,
    mglur23_agonist_v3,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
)

DENDRITIC_PHARM_V4_SEEDS: list[int] = [11101, 11102]

_MOD_NUMERIC_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(ExtendedReceptorModulation) if f.name != "label"
)


@functools.lru_cache(maxsize=64)
def _get_compiled_sim_v4(
    cfg: DendriticLaminarConfig,
    mod_key: tuple[float, ...],
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit`` callable for ``_simulate_single_seed_v4``.

    Keys on every ``cfg`` field, every numeric ``ExtendedReceptorModulation`` field
    (excluding metadata ``label``), ``jax_enable_x64``, and backend so repeat calls
    hit zero recompiles while preserving exact XLA constant folding and bit-identity.
    """
    _ = (use_x64, backend)
    mod = ExtendedReceptorModulation(**dict(zip(_MOD_NUMERIC_FIELDS, mod_key)))
    return jax.jit(lambda key: _simulate_single_seed_v4(key, cfg, mod))

# Distinct laminar contact geometries (idx_soma, idx_dend) for the 3 current-source populations
POPULATION_GEOMETRIES: tuple[tuple[str, int, int], ...] = (
    ("P0_L23_apical_nmda_5ht2a", 4, 7),
    ("P1_L5_somatic_basal_ampa_ff", 2, 5),
    ("P2_L4_perisomatic_pv_return", 2, 4),
)
ACTIVE_CONTACTS: tuple[int, ...] = (2, 4, 5, 7)


def _simulate_single_seed_v4(
    seed_key: jax.Array,
    cfg: DendriticLaminarConfig,
    mod: ExtendedReceptorModulation,
) -> dict[str, jax.Array]:
    """Simulate 2-compartment E (apical + soma) + PV + SOM + VIP at physiological baseline rates."""
    n_steps = int(round(cfg.duration_ms / cfg.dt_ms))
    fd = _jax_float_dtype()
    dt = jnp.asarray(cfg.dt_ms, dtype=fd)
    dec_ampa = jnp.exp(-dt / max(0.5, cfg.tau_ampa_ms * mod.tau_ampa_mult))
    dec_nmda = jnp.exp(-dt / cfg.tau_nmda_ms)
    dec_gabaa = jnp.exp(-dt / max(0.5, cfg.tau_gabaa_ms * mod.tau_gabaa_mult))
    dec_som = jnp.exp(-dt / cfg.tau_som_ms)
    dec_vip = jnp.exp(-dt / cfg.tau_vip_ms)
    dec_pv = jnp.exp(-dt / 10.0)
    dec_in = jnp.exp(-dt / 18.0)

    # Receptor parameters mapped directly from ExtendedReceptorModulation (zero CB1 double-suppression)
    g_nmda_e = float(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = float(mod.g_nmda_pv_mult)
    g_ampa = float(mod.g_ampa_mult)
    g_gabaa = float(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult * mod.cb1_pre_inh_mult)
    g_gabab = float(mod.g_gabab_mult)
    g_apical_gain = float(mod.g_apical_gain_mult)
    apical_depol = float(mod.apical_depol_add)
    g_girk_add = float(mod.g_girk_add)
    g_hcn = 0.04 * float(mod.g_hcn_mult)
    g_ff = float(mod.g_ff_l4_mult * mod.ne_snr_gain_mult * mod.g_da_d2_gate_mult)
    g_ee_lat = float(mod.g_ee_lat_mult)
    vip_add = float(mod.vip_drive_add)
    ne_noise = float(mod.ne_stress_noise_mult)
    e_hcn = -45.0
    g_ax = cfg.g_ax

    # Scaled non-collapse 5-HT1A somatic GIRK conductance (identity 0.0 at baseline)
    g_girk_s = 0.10 * g_girk_add

    init_carry = (
        jnp.full((cfg.n_e,), cfg.v_rest_mV, dtype=fd),  # v_s
        jnp.full((cfg.n_e,), cfg.v_rest_mV + 2.0, dtype=fd),  # v_d
        jnp.full((cfg.n_pv,), cfg.v_rest_mV, dtype=fd),  # v_pv
        jnp.full((cfg.n_som,), cfg.v_rest_mV, dtype=fd),  # v_som
        jnp.full((cfg.n_vip,), cfg.v_rest_mV, dtype=fd),  # v_vip
        jnp.zeros((), dtype=fd),  # s_ampa
        jnp.zeros((), dtype=fd),  # s_nmda
        jnp.zeros((), dtype=fd),  # s_pv
        jnp.zeros((), dtype=fd),  # s_som
        jnp.zeros((), dtype=fd),  # s_vip
        seed_key,
    )

    def _step(carry, t_idx):
        v_s, v_d, v_pv, v_som, v_vip, s_ampa, s_nmda, s_pv, s_som, s_vip, key = carry
        key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
        t_s = t_idx * dt * 1e-3

        ff_drive = g_ff * (0.90 + 0.22 * jnp.sin(2.0 * jnp.pi * 18.0 * t_s))
        fb_drive = 1.00 + 0.30 * jnp.sin(2.0 * jnp.pi * 8.0 * t_s)

        n_s = jax.random.normal(k1, (cfg.n_e,), dtype=fd) * (3.6 * ne_noise)
        n_d = jax.random.normal(k2, (cfg.n_e,), dtype=fd) * 3.0
        n_pv = jax.random.normal(k3, (cfg.n_pv,), dtype=fd) * 3.4
        n_som = jax.random.normal(k4, (cfg.n_som,), dtype=fd) * 2.8
        n_vip = jax.random.normal(k5, (cfg.n_vip,), dtype=fd) * 2.6

        v_d_clip = jnp.clip(v_d, -90.0, 20.0)
        b_mg_d = 1.0 / (1.0 + 0.28 * jnp.exp(-0.062 * v_d_clip))
        b_mg_pv = 1.0 / (1.0 + 0.28 * jnp.exp(-0.062 * jnp.clip(v_pv, -90.0, 20.0)))

        i_axial = g_ax * (v_d - v_s)

        # Apical L1/L2/3 compartment (conductance-based shunting SOM GABA_A at E_Cl = -75 mV)
        i_nmda_d = g_nmda_e * g_apical_gain * g_ee_lat * 1.45 * b_mg_d * (0.65 * fb_drive + s_nmda) * (0.0 - v_d_clip) * 0.06
        i_fb_d = g_apical_gain * 13.2 * fb_drive + apical_depol * 4.5
        i_hcn = g_hcn * (e_hcn - v_d) * 3.5
        i_som_inh = g_gabaa * g_gabab * 0.90 * s_som * (v_d - (-75.0))
        dv_d = dt * (
            -cfg.g_leak_d * (v_d - cfg.v_rest_mV)
            - 0.28 * i_axial
            + 0.09 * (i_fb_d + i_nmda_d + i_hcn - i_som_inh + n_d)
        )
        v_d_new = jnp.clip(v_d + dv_d, -85.0, -15.0)

        # Somatic L5 compartment (conductance-based shunting PV GABA_A at E_Cl = -75 mV)
        i_ff_s = g_ampa * (7.2 * ff_drive + 6.0 * g_ee_lat * s_ampa)
        i_pv_inh = g_gabaa * 0.75 * s_pv * (v_s - (-75.0))
        i_girk_s = g_girk_s * (-90.0 - v_s) * 2.5
        dv_s = dt * (
            -cfg.g_leak_s * (v_s - cfg.v_rest_mV)
            + 0.32 * i_axial
            + 0.09 * (i_ff_s - i_pv_inh + i_girk_s + n_s)
        )
        v_s_pre = v_s + dv_s
        spk_e = (v_s_pre >= cfg.v_thresh_e_mV).astype(fd)
        v_s_new = jnp.where(spk_e > 0.5, cfg.v_reset_mV, jnp.clip(v_s_pre, -85.0, -40.0))

        # Perisomatic PV interneurons (calibrated for PV_base in [8, 35] Hz)
        i_pv_nmda = g_nmda_pv * 8.0 * s_nmda * b_mg_pv
        v_pv_pre = dec_pv * v_pv + (1.0 - dec_pv) * (
            cfg.v_rest_mV + 9.2 * ff_drive + 15.0 * g_ampa * s_ampa + i_pv_nmda + n_pv
        )
        spk_pv = (v_pv_pre >= -52.0).astype(fd)
        v_pv_new = jnp.where(spk_pv > 0.5, cfg.v_reset_mV, v_pv_pre)

        # Apical-targeting SOM interneurons
        v_som_pre = dec_in * v_som + (1.0 - dec_in) * (
            cfg.v_rest_mV + 12.0 * fb_drive + 16.0 * g_ampa * s_ampa - 6.0 * s_vip + n_som
        )
        spk_som = (v_som_pre >= -52.0).astype(fd)
        v_som_new = jnp.where(spk_som > 0.5, cfg.v_reset_mV, v_som_pre)

        # Disinhibitory VIP interneurons
        v_vip_pre = dec_in * v_vip + (1.0 - dec_in) * (
            cfg.v_rest_mV + 7.2 + 6.0 * vip_add + 6.5 * fb_drive + n_vip
        )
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

        # Per-cell axial dipole current and 3 genuine current-source populations (nA)
        i_ax_cell_nA = cfg.i_axial_scale_nA * (v_d_new - v_s_new)
        i_p0_cell_nA = cfg.i_axial_scale_nA * 0.08 * (i_nmda_d + i_fb_d + i_hcn)
        i_p1_cell_nA = cfg.i_axial_scale_nA * 0.08 * (i_ff_s + i_girk_s)
        i_p2_cell_nA = -cfg.i_axial_scale_nA * 0.08 * (i_pv_inh + i_som_inh) * jnp.ones_like(v_s_new)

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
        obs = (
            r_e,
            r_pv,
            r_som,
            r_vip,
            jnp.mean(v_d_new),
            jnp.mean(v_s_new),
            i_ax_cell_nA,
            i_p0_cell_nA,
            i_p1_cell_nA,
            i_p2_cell_nA,
        )
        return new_carry, obs

    _, (r_e_t, r_pv_t, r_som_t, r_vip_t, vd_t, vs_t, i_ax_t, i_p0_t, i_p1_t, i_p2_t) = jax.lax.scan(
        _step, init_carry, jnp.arange(n_steps, dtype=fd)
    )
    return {
        "r_e": r_e_t,
        "r_pv": r_pv_t,
        "r_som": r_som_t,
        "r_vip": r_vip_t,
        "v_d_mV": vd_t,
        "v_s_mV": vs_t,
        "i_ax_cell_nA": i_ax_t,
        "i_p0_cell_nA": i_p0_t,
        "i_p1_cell_nA": i_p1_t,
        "i_p2_cell_nA": i_p2_t,
    }


def _build_noncollinear_csd_phi_6d(
    i_p0_cells: jnp.ndarray,
    i_p1_cells: jnp.ndarray,
    i_p2_cells: jnp.ndarray,
    cfg: DendriticLaminarConfig,
    *,
    n_pools: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute genuine 9-contact laminar CSD with distinct ``(idx_soma, idx_dend)`` per population."""
    dz_bin_m = (cfg.z_dend_m - cfg.z_soma_m) / float(cfg.idx_dend - cfg.idx_soma)
    n_t = int(i_p0_cells.shape[0])
    n_e = int(i_p0_cells.shape[1])
    pool_size = max(1, n_e // n_pools)
    freqs = np.fft.rfftfreq(n_t, d=cfg.dt_ms * 1e-3)
    n_f = int(freqs.size)
    n_c = int(cfg.n_csd_bins)

    pops = (
        (i_p0_cells, POPULATION_GEOMETRIES[0][1], POPULATION_GEOMETRIES[0][2]),
        (i_p1_cells, POPULATION_GEOMETRIES[1][1], POPULATION_GEOMETRIES[1][2]),
        (i_p2_cells, POPULATION_GEOMETRIES[2][1], POPULATION_GEOMETRIES[2][2]),
    )
    phi_6d = np.zeros((1, 3, n_pools, n_c, n_f, 1), dtype=np.complex64)
    max_k_err = 0.0

    for p_idx, (pop_cells, p_idx_soma, p_idx_dend) in enumerate(pops):
        for m_idx in range(n_pools):
            lo = m_idx * pool_size
            hi = n_e if m_idx == n_pools - 1 else (m_idx + 1) * pool_size
            i_pool_nA = jnp.sum(pop_cells[:, lo:hi], axis=1)
            dip = conserved_dipole_sources(i_pool_nA, cfg.z_soma_m, cfg.z_dend_m)
            k_err = float(jnp.max(jnp.abs(dip["net_current_nA"])))
            if k_err > max_k_err:
                max_k_err = k_err

            phi_lfp, _i_src, _i_snk = laminar_csd_from_dipole(
                i_pool_nA,
                dz_bin_m,
                n_c,
                p_idx_soma,
                p_idx_dend,
                sigma_S_m=0.3,
                column_area_m2=cfg.column_area_m2,
            )
            phi_np = np.asarray(phi_lfp, dtype=np.float64)
            if phi_np.shape[0] != n_t and phi_np.shape[1] == n_t:
                phi_np = phi_np.T
            spec_c = np.fft.rfft(phi_np, axis=0)  # (F, C=9)
            phi_6d[0, p_idx, m_idx, :, :, 0] = spec_c.T.astype(np.complex64)

    return phi_6d, freqs, float(max_k_err)


def simulate_dendritic_pharm_v4_condition(
    mod: ExtendedReceptorModulation,
    seeds: list[int],
    *,
    cfg: DendriticLaminarConfig | None = None,
) -> dict[str, Any]:
    """Run one ``ExtendedReceptorModulation`` condition with non-collinear 9-contact CSD."""
    cfg = cfg or DendriticLaminarConfig()
    if not seeds:
        raise ValueError("seeds must be non-empty")
    fwd_eeg, fwd_meg = _build_head_forwards()
    mod_key = tuple(float(getattr(mod, k)) for k in _MOD_NUMERIC_FIELDS)
    jit_sim = _get_compiled_sim_v4(
        cfg, mod_key, bool(jax.config.jax_enable_x64), str(jax.default_backend())
    )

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
    csd_shape: list[int] = []

    layer_masks = jnp.eye(cfg.n_csd_bins, dtype=jnp.float32)

    for sv in seeds:
        key = jax.random.PRNGKey(int(sv))
        out = jit_sim(key)
        r_e = np.asarray(out["r_e"][warmup_steps:], dtype=np.float64)
        r_pv = np.asarray(out["r_pv"][warmup_steps:], dtype=np.float64)
        r_som = np.asarray(out["r_som"][warmup_steps:], dtype=np.float64)
        r_vip = np.asarray(out["r_vip"][warmup_steps:], dtype=np.float64)
        vd = np.asarray(out["v_d_mV"][warmup_steps:], dtype=np.float64)
        vs = np.asarray(out["v_s_mV"][warmup_steps:], dtype=np.float64)
        i_ax_cells = out["i_ax_cell_nA"][warmup_steps:, :]

        rates["E"].append(float(np.mean(r_e) * fs_hz))
        rates["PV"].append(float(np.mean(r_pv) * fs_hz))
        rates["SOM"].append(float(np.mean(r_som) * fs_hz))
        rates["VIP"].append(float(np.mean(r_vip) * fs_hz))
        mean_vd_list.append(float(np.mean(vd)))
        mean_vs_list.append(float(np.mean(vs)))

        i_ax_sum = jnp.sum(i_ax_cells, axis=1)
        dip = conserved_dipole_sources(i_ax_sum, cfg.z_soma_m, cfg.z_dend_m)
        kirchhoff_err_max = max(kirchhoff_err_max, float(jnp.max(jnp.abs(dip["net_current_nA"]))))

        phi_total, _, _ = laminar_csd_from_dipole(
            i_ax_sum,
            dz_bin_m,
            cfg.n_csd_bins,
            cfg.idx_soma,
            cfg.idx_dend,
            sigma_S_m=0.3,
            column_area_m2=cfg.column_area_m2,
        )
        csd_shape = [int(phi_total.shape[0]), int(phi_total.shape[1])]

        q_am = dip["dipole_Am"][:, None]
        eeg_sig = q_am @ fwd_eeg.W.T
        meg_sig = q_am @ fwd_meg.W.T
        eeg_rms_list.append(float(np.sqrt(np.mean(np.asarray(eeg_sig, dtype=np.float64) ** 2))))
        meg_rms_list.append(float(np.sqrt(np.mean(np.asarray(meg_sig, dtype=np.float64) ** 2))))
        dipole_pow_list.append(float(np.mean(np.asarray(dip["dipole_Am"], dtype=np.float64) ** 2)))

        phi_6d, freqs, pool_k_err = _build_noncollinear_csd_phi_6d(
            out["i_p0_cell_nA"][warmup_steps:, :],
            out["i_p1_cell_nA"][warmup_steps:, :],
            out["i_p2_cell_nA"][warmup_steps:, :],
            cfg,
            n_pools=8,
        )
        kirchhoff_err_max = max(kirchhoff_err_max, pool_k_err)

        band_masks = jnp.array(
            [((freqs >= lo) & (freqs < hi)).astype(np.float32) for lo, hi in BANDS_HZ.values()],
            dtype=jnp.float32,
        )
        c2s = cross_to_self_power_ratio(jnp.asarray(phi_6d), layer_masks, band_masks)
        c2s_m_list.append(np.asarray(c2s["M"], dtype=np.float32))
        c2s_self_list.append(np.asarray(c2s["P_self"], dtype=np.float32))
        c2s_cross_list.append(np.asarray(c2s["P_cross"], dtype=np.float32))

    m_mean = np.mean(np.stack(c2s_m_list, axis=0), axis=0)
    self_mean = np.mean(np.stack(c2s_self_list, axis=0), axis=0)
    cross_mean = np.mean(np.stack(c2s_cross_list, axis=0), axis=0)
    c2s_finite = bool(
        np.all(np.isfinite(m_mean))
        and np.all(np.isfinite(self_mean))
        and np.all(np.isfinite(cross_mean))
    )
    active_m = m_mean[list(ACTIVE_CONTACTS), :]
    std_per_band = np.std(active_m, axis=0)
    std_active_mean = float(np.mean(std_per_band))
    std_active_min = float(np.min(std_per_band))
    std_active_max = float(np.max(std_per_band))
    band_names = list(BANDS_HZ.keys())

    return {
        "label": mod.label,
        "rates_hz": {k: float(np.mean(v)) for k, v in rates.items()},
        "mean_v_d_mV": float(np.mean(mean_vd_list)),
        "mean_v_s_mV": float(np.mean(mean_vs_list)),
        "dipole_power_Am2": float(np.mean(dipole_pow_list)),
        "eeg_rms_V": float(np.mean(eeg_rms_list)),
        "meg_rms_T": float(np.mean(meg_rms_list)),
        "kirchhoff_error_max_nA": float(kirchhoff_err_max),
        "csd_total_shape": csd_shape,
        "cross_to_self_full_csd_float32": {
            "n_populations": 3,
            "populations": [
                {"name": name, "idx_soma": s, "idx_dend": d}
                for name, s, d in POPULATION_GEOMETRIES
            ],
            "active_contacts": list(ACTIVE_CONTACTS),
            "n_pools_per_population": 8,
            "n_contacts": int(cfg.n_csd_bins),
            "bands": band_names,
            "M_shape": list(m_mean.shape),
            "M": m_mean.tolist(),
            "P_self": self_mean.tolist(),
            "P_cross": cross_mean.tolist(),
            "all_finite": c2s_finite,
            "std_active_contacts_per_band": [float(x) for x in std_per_band],
            "std_active_contacts_mean": std_active_mean,
            "std_active_contacts_min": std_active_min,
            "std_active_contacts_max": std_active_max,
            "non_collinear_gt_1e3": bool(std_active_mean > 1e-3),
        },
    }


def run_dendritic_pharmacology_v4_benchmark(
    seeds: list[int] | None = None,
    *,
    cfg: DendriticLaminarConfig | None = None,
) -> dict[str, Any]:
    """Run physiological non-collinear full-CSD dendritic pharmacology v4 across 11 conditions."""
    seeds = list(seeds if seeds is not None else DENDRITIC_PHARM_V4_SEEDS)
    cfg = cfg or DendriticLaminarConfig()

    mod_5ht2a = serotonin_5ht2a_modulation(1.0, label="5-HT2A")
    mod_5ht1a = serotonin_5ht1a_modulation(1.0, label="5-HT1A")
    mod_ket_sub = ketamine_v2(0.25, label="Ketamine_Subanes")
    mod_mglur23 = mglur23_agonist_v3(2.0, label="mGluR23")

    conditions: dict[str, ExtendedReceptorModulation] = {
        "Baseline": ExtendedReceptorModulation.identity("Baseline"),
        "5-HT2A": mod_5ht2a,
        "5-HT1A": mod_5ht1a,
        "5-HT2A+5-HT1A": mod_5ht2a.compose(mod_5ht1a, label="5-HT2A+5-HT1A"),
        "HCN_Block": hcn_ih_blocker_modulation(5.0, label="HCN_Block"),
        "Ketamine_Subanes": mod_ket_sub,
        "Ketamine_Anes": ketamine_v2(2.5, label="Ketamine_Anes"),
        "Propofol": propofol_v2(5.0, label="Propofol"),
        "Benzodiazepine": benzodiazepine_gabaa_v3(2.0, label="Benzodiazepine"),
        "CB1_DSI": endocannabinoid_cb1_v3(1.0, label="CB1_DSI"),
        "Ketamine_Subanes+mGluR23": mod_ket_sub.compose(mod_mglur23, label="Ketamine_Subanes+mGluR23"),
    }

    cond_results: dict[str, Any] = {}
    for cname, mod in conditions.items():
        cond_results[cname] = simulate_dendritic_pharm_v4_condition(mod, seeds, cfg=cfg)

    radial_check = verify_radial_meg_nullity_and_eeg_sensitivity()
    max_kirchhoff_err = max(v["kirchhoff_error_max_nA"] for v in cond_results.values())
    all_c2s_finite = all(v["cross_to_self_full_csd_float32"]["all_finite"] for v in cond_results.values())
    all_shapes_ok = all(
        v["cross_to_self_full_csd_float32"]["M_shape"] == [cfg.n_csd_bins, 5]
        for v in cond_results.values()
    )
    all_non_collinear = all(
        v["cross_to_self_full_csd_float32"]["std_active_contacts_mean"] > 1e-3
        for v in cond_results.values()
    )

    base = cond_results["Baseline"]
    ht2a = cond_results["5-HT2A"]
    ht1a = cond_results["5-HT1A"]
    prop = cond_results["Propofol"]

    e_base = float(base["rates_hz"]["E"])
    pv_base = float(base["rates_hz"]["PV"])

    checks = {
        "kirchhoff_conservation_lt_1e12": bool(max_kirchhoff_err < 1e-12),
        "sarvas_radial_meg_null_lt_1e15": bool(radial_check["max_abs_meg_radial_T_per_Am"] < 1e-15),
        "c2s_full_csd_float32_all_finite": bool(all_c2s_finite),
        "c2s_shape_9contacts_5bands": bool(all_shapes_ok),
        "physiological_baseline_rates": bool(4.0 <= e_base <= 18.0 and 8.0 <= pv_base <= 35.0),
        "non_collinear_m_across_contacts": bool(all_non_collinear),
        "5ht2a_boosts_apical_vd": bool(ht2a["mean_v_d_mV"] > base["mean_v_d_mV"]),
        "5ht2a_boosts_dipole_power": bool(ht2a["dipole_power_Am2"] > base["dipole_power_Am2"]),
        "5ht1a_suppresses_soma_no_collapse": bool(
            ht1a["rates_hz"]["E"] < base["rates_hz"]["E"]
            and ht1a["rates_hz"]["E"] >= 0.5
            and ht1a["dipole_power_Am2"] < base["dipole_power_Am2"]
        ),
        "propofol_suppresses_dipole_power": bool(prop["dipole_power_Am2"] < base["dipole_power_Am2"]),
    }

    return {
        "schema": "dendritic_pharmacology_v4",
        "empirical_omission_data_accessed": False,
        "seeds": seeds,
        "n_conditions": len(cond_results),
        "n_contacts": int(cfg.n_csd_bins),
        "n_populations": 3,
        "population_geometries": [
            {"name": name, "idx_soma": s, "idx_dend": d}
            for name, s, d in POPULATION_GEOMETRIES
        ],
        "active_contacts": list(ACTIVE_CONTACTS),
        "bands": list(BANDS_HZ.keys()),
        "max_kirchhoff_error_nA": float(max_kirchhoff_err),
        "radial_meg_eeg_check": radial_check,
        "conditions": cond_results,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
    }
