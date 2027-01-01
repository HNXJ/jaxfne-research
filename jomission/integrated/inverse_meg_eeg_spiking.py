"""District 5: Non-invasive Human MEG/EEG -> Laminar/Cell-Class Spiking Inverse Engine.

Built directly atop:
  - ``jomission.integrated.core`` (Sarvas 1987 MEG + Frank 1952 EEG + Kirchhoff CSD)
  - ``jomission.integrated.jdna_species`` (qualitative ``human`` & ``macaque`` JDNA scaffolds)

Core capabilities across Sensory, Motor, and Cognitive domains:
  1. Single-unit permutation unidentifiability proof (exact ``max|dMEG| == max|dEEG| == 0``).
  2. Exact ``jax.jacfwd`` Fisher Information Matrix (FIM) / CRLB modal complementarity
     (``Joint_MEG_EEG`` vs ``MEG_only`` vs ``EEG_only``).
  3. Circuit-constrained differentiable Levenberg-Marquardt (MAP/LM) inversion recovering
     latent microcircuit parameters ``theta = (I_ext, g_PV, g_SST, g_NMDA)`` and hidden
     ``(r_E, r_PV, r_SST)`` rates vs an unconstrained Linear MNE baseline.
  4. Allometry-scaled Human -> Macaque cross-species transfer predicting invasive macaque
     LFP, Kirchhoff-conserved laminar CSD, and E/PV/SST spiking.
  5. Honest failure-mode stress tests: SNR sweep (20 -> 0 dB) and 2x skull conductivity bias.

Epistemic boundary: qualitative biophysical simulation & forward-inverse benchmark,
not empirical human/macaque recordings or clinical diagnostics.
"""
from __future__ import annotations

import functools
import time
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.fields.head import SphereForward, eeg_sphere_leadfield, meg_sphere_leadfield, sphere_sensor_cap
from jaxfne.multiscale.observation import conserved_dipole_sources, laminar_csd_from_dipole
from jomission.integrated.core import (
    AugmentationConfig,
    _float_key_bits,
    _freeze_static_value,
    _mod_from_numeric_key,
    _mod_numeric_key,
    _thaw_static_value,
    _unfloat_key_bits,
    build_tiled_head_forward,
)
from jomission.integrated.jdna_species import decompress_species_genome
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ketamine_nmda_modulation,
    propofol_gabaa_modulation,
)

INVERSE_MEG_DEV_8: list[int] = [8018, 8019, 8020, 8021, 8022, 8023, 8024, 8025]
INVERSE_MEG_LOCKED_8: list[int] = [8027, 8028, 8029, 8030, 8031, 8032, 8033, 8034]

PARAM_NAMES: tuple[str, ...] = ("i_ext_scale", "g_pv_scale", "g_sst_scale", "g_nmda_scale")
DOMAINS: tuple[str, ...] = ("sensory", "motor", "cognitive")

DOMAIN_THETA_TRUE: dict[str, tuple[float, float, float, float]] = {
    "sensory": (1.15, 1.25, 0.90, 0.85),
    "motor": (1.05, 0.95, 1.35, 0.80),
    "cognitive": (0.95, 1.15, 0.85, 1.40),
}

_FORBIDDEN_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2057),
    (3018, 3034),
    (4018, 4034),
    (5027, 5034),
    (6027, 6034),
    (7027, 7034),
    (8027, 8034),
)

_THETA_MIN = jnp.array([0.30, 0.30, 0.30, 0.30], dtype=jnp.float32)
_THETA_MAX = jnp.array([2.50, 2.50, 2.50, 2.50], dtype=jnp.float32)
_THETA_PRIOR = jnp.array([1.00, 1.00, 1.00, 1.00], dtype=jnp.float32)


def validate_inverse_meg_seeds(seeds: list[int]) -> None:
    """Fail-closed seed guard blocking all locked/retired seed namespaces."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(
                    f"Seed {sv} forbidden in jaxfne-integrated-inverse (overlaps [{lo}..{hi}])"
                )


@dataclass(frozen=True)
class SpeciesBiophysics:
    """Species-specific cell-class fractions (from JDNA) + allometric geometry."""

    species: str
    frac_e: float
    frac_pv: float
    frac_sst: float
    frac_vip: float
    l23_share: float
    dz_m: float
    radius_m: float
    eeg_radius_m: float
    meg_radius_m: float
    conductivity_s_per_m: float
    n_csd_bins: int = 9
    idx_soma: int = 2
    idx_dend: int = 6
    column_area_m2: float = 1.0e-6


def build_species_biophysics(
    species: str,
    *,
    conductivity_s_per_m: float = 0.33,
) -> SpeciesBiophysics:
    """Derive SpeciesBiophysics from ``jdna_species`` scaffold + explicit allometry."""
    sp = species.strip().lower()
    if sp not in ("human", "macaque"):
        raise ValueError(f"Expected species in ('human', 'macaque'), got {species!r}")
    dec = decompress_species_genome(sp, scale_n=1.0, dev_seed=7100)
    counts = dict(dec["cell_type_counts"])
    norm = float(max(1, sum(counts.values())))
    layers_list = dec["tensor"].areas[0].layers
    total = sum(int(ly.n_neurons) for ly in layers_list)
    l23_n = sum(int(ly.n_neurons) for ly in layers_list if ly.name == "L2_3")
    if sp == "human":
        return SpeciesBiophysics(
            species="human",
            frac_e=counts["E"] / norm,
            frac_pv=counts["PV"] / norm,
            frac_sst=counts["SST"] / norm,
            frac_vip=counts["VIP"] / norm,
            l23_share=l23_n / float(max(1, total)),
            dz_m=2.6e-3,
            radius_m=0.075,
            eeg_radius_m=0.090,
            meg_radius_m=0.110,
            conductivity_s_per_m=float(conductivity_s_per_m),
        )
    return SpeciesBiophysics(
        species="macaque",
        frac_e=counts["E"] / norm,
        frac_pv=counts["PV"] / norm,
        frac_sst=counts["SST"] / norm,
        frac_vip=counts["VIP"] / norm,
        l23_share=l23_n / float(max(1, total)),
        dz_m=1.8e-3,
        radius_m=0.035,
        eeg_radius_m=0.045,
        meg_radius_m=0.060,
        conductivity_s_per_m=float(conductivity_s_per_m),
    )


def build_domain_drive_schedule(
    domain: str,
    *,
    dt_ms: float = 2.0,
    duration_ms: float = 1000.0,
) -> dict[str, Any]:
    """Return task-evoked sensory/motor/cognitive input drive waveform & true theta."""
    dom = domain.strip().lower()
    if dom not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; expected one of {DOMAINS}")
    n_t = int(round(duration_ms / dt_ms))
    t_ms = np.arange(n_t, dtype=np.float32) * float(dt_ms)
    drive = np.zeros((n_t,), dtype=np.float32)
    if dom == "sensory":
        # Visual grating step (200-550 ms) + contrast bump (550-750 ms)
        drive[(t_ms >= 200.0) & (t_ms < 550.0)] = 0.85
        drive[(t_ms >= 550.0) & (t_ms < 750.0)] = 1.25
        # Slight sensory onset transient
        onset = (t_ms >= 200.0) & (t_ms < 260.0)
        drive[onset] += 0.35
    elif dom == "motor":
        # Prep ramp (150-400 ms) + execution pulse (400-580 ms) + post-movement rebound (580-880 ms)
        prep = (t_ms >= 150.0) & (t_ms < 400.0)
        drive[prep] = 0.55 * (t_ms[prep] - 150.0) / 250.0
        drive[(t_ms >= 400.0) & (t_ms < 580.0)] = 1.20
        drive[(t_ms >= 580.0) & (t_ms < 880.0)] = 0.30
    else:
        # Cognitive cue (150-300 ms) + delay maintenance (300-850 ms) + brief distractor (520-600 ms)
        drive[(t_ms >= 150.0) & (t_ms < 300.0)] = 1.05
        drive[(t_ms >= 300.0) & (t_ms < 850.0)] = 0.25
        drive[(t_ms >= 520.0) & (t_ms < 600.0)] = 0.70
    return {
        "domain": dom,
        "dt_ms": float(dt_ms),
        "duration_ms": float(duration_ms),
        "t_ms": t_ms,
        "drive_t": drive,
        "theta_true": np.asarray(DOMAIN_THETA_TRUE[dom], dtype=np.float32),
    }


def _smooth_laminar_step(carry, u_t):
    """Module-level scan body so ``jax.lax.scan`` compiles once with exact bit-identity."""
    (
        r_e,
        r_pv,
        r_sst,
        s_a,
        s_n,
        s_ga,
        s_gb,
        i_ext_s,
        g_pv_s,
        g_sst_s,
        g_nmda_s,
        p_g_ga,
        p_g_ne,
        p_g_npv,
        dec_e,
        dec_pv,
        dec_sst,
        dec_ampa,
        dec_nmda,
        dec_ga,
        dec_gb,
        e_w,
        pv_w,
        sst_w,
        l23_w,
    ) = carry
    # Recurrent excitatory, fast PV, slow SST, and slow NMDA currents
    i_ampa = 0.55 * e_w * s_a
    i_nmda = 1.65 * e_w * p_g_ne * g_nmda_s * s_n
    i_pv_inh = 1.35 * pv_w * p_g_ga * g_pv_s * s_ga
    i_sst_inh = 1.15 * sst_w * g_sst_s * s_gb
    i_ext = 4.2 + 9.5 * i_ext_s * u_t

    t_e = 28.0 * jax.nn.sigmoid((i_ext + 4.8 * (i_ampa + i_nmda) - 5.2 * (i_pv_inh + i_sst_inh) - 6.8) / 3.8)
    t_pv = 38.0 * jax.nn.sigmoid((3.0 + 7.2 * i_ext_s * u_t + 6.5 * s_a + 1.8 * p_g_npv * g_nmda_s * s_n - 8.2) / 3.6)
    t_sst = 26.0 * jax.nn.sigmoid((2.2 + 3.8 * i_ext_s * u_t + 4.2 * s_a + 5.6 * p_g_ne * g_nmda_s * s_n - 6.5) / 4.2)

    r_e_n = t_e + (r_e - t_e) * dec_e
    r_pv_n = t_pv + (r_pv - t_pv) * dec_pv
    r_sst_n = t_sst + (r_sst - t_sst) * dec_sst

    s_a_n = s_a * dec_ampa + (1.0 - dec_ampa) * (r_e_n / 18.0)
    s_n_n = s_n * dec_nmda + (1.0 - dec_nmda) * (r_e_n / 14.0)
    s_ga_n = s_ga * dec_ga + (1.0 - dec_ga) * (r_pv_n / 20.0)
    s_gb_n = s_gb * dec_gb + (1.0 - dec_gb) * (r_sst_n / 14.0)

    # Kirchhoff-balanced dendritic minus somatic axial current (nA)
    # Positive L2/3 AMPA+NMDA sinks vs somatic PV GABA_A and distal apical SST GABA_B
    i_ax = 0.25 * l23_w * (i_ext * 0.14 + 1.45 * i_ampa + 2.10 * i_nmda - 1.35 * i_pv_inh + 0.65 * i_sst_inh)
    return (
        (
            r_e_n,
            r_pv_n,
            r_sst_n,
            s_a_n,
            s_n_n,
            s_ga_n,
            s_gb_n,
            i_ext_s,
            g_pv_s,
            g_sst_s,
            g_nmda_s,
            p_g_ga,
            p_g_ne,
            p_g_npv,
            dec_e,
            dec_pv,
            dec_sst,
            dec_ampa,
            dec_nmda,
            dec_ga,
            dec_gb,
            e_w,
            pv_w,
            sst_w,
            l23_w,
        ),
        (r_e_n, r_pv_n, r_sst_n, i_ax),
    )


def _simulate_smooth_laminar(
    theta: jax.Array,
    drive_t: jax.Array,
    bio: SpeciesBiophysics,
    *,
    dt_ms: float = 2.0,
    pharm: ReceptorModulation | None = None,
    tau_scale_nmda_sst: float = 1.0,
) -> dict[str, jax.Array]:
    """Differentiable laminar E/PV/SST/VIP rate + synaptic-current forward model."""
    i_ext_s, g_pv_s, g_sst_s, g_nmda_s = theta[0], theta[1], theta[2], theta[3]

    p_g_ga = jnp.float32(pharm.g_gabaa_mult) if pharm is not None else jnp.float32(1.0)
    p_tau_ga = float(pharm.tau_gabaa_mult) if pharm is not None else 1.0
    p_g_ne = jnp.float32(pharm.g_nmda_e_mult) if pharm is not None else jnp.float32(1.0)
    p_g_npv = jnp.float32(pharm.g_nmda_pv_mult) if pharm is not None else jnp.float32(1.0)
    t_scale = float(tau_scale_nmda_sst)

    dec_e = jnp.float32(np.exp(-dt_ms / 16.0))
    dec_pv = jnp.float32(np.exp(-dt_ms / 8.0))
    dec_sst = jnp.float32(np.exp(-dt_ms / 24.0))
    dec_ampa = jnp.float32(np.exp(-dt_ms / 5.0))
    dec_nmda = jnp.float32(np.exp(-dt_ms / (75.0 * t_scale)))
    dec_ga = jnp.float32(np.exp(-dt_ms / (8.0 * p_tau_ga)))
    dec_gb = jnp.float32(np.exp(-dt_ms / (110.0 * t_scale)))

    # Species-weighted coupling normalized to human baseline so JDNA fractions modulate dynamics
    e_w = jnp.float32(bio.frac_e / 0.74)
    pv_w = jnp.float32(bio.frac_pv / 0.12)
    sst_w = jnp.float32(bio.frac_sst / 0.08)
    l23_w = jnp.float32(bio.l23_share / 0.46)

    init = (
        jnp.float32(5.0),
        jnp.float32(8.0),
        jnp.float32(4.0),
        jnp.float32(0.05),
        jnp.float32(0.05),
        jnp.float32(0.05),
        jnp.float32(0.05),
        i_ext_s,
        g_pv_s,
        g_sst_s,
        g_nmda_s,
        p_g_ga,
        p_g_ne,
        p_g_npv,
        dec_e,
        dec_pv,
        dec_sst,
        dec_ampa,
        dec_nmda,
        dec_ga,
        dec_gb,
        e_w,
        pv_w,
        sst_w,
        l23_w,
    )

    _, (r_e_t, r_pv_t, r_sst_t, i_ax_t) = jax.lax.scan(_smooth_laminar_step, init, drive_t)
    return {"r_e": r_e_t, "r_pv": r_pv_t, "r_sst": r_sst_t, "i_ax_nA": i_ax_t}


def _extract_feature_vector(
    meg_t: jax.Array,
    eeg_t: jax.Array,
    *,
    dt_ms: float = 2.0,
) -> tuple[jax.Array, jax.Array]:
    """Extract differentiable temporal-window + spectral bandpower summary for MEG & EEG.

    Scales macroscopic sensor channels to realistic human units (pT for MEG, uV for EEG)
    assuming a coherent patch of ~1e4 cortical columns in ``forward_laminar_observables``.
    """
    meg_s = jnp.mean(jnp.abs(meg_t), axis=1) * 1.0e12  # pT scale (O(0.1-10))
    eeg_s = (jnp.mean(eeg_t[:, :8], axis=1) - jnp.mean(eeg_t[:, 8:], axis=1)) * 1.0e6  # uV scale (O(0.1-10))

    def _summarize(sig: jax.Array) -> jax.Array:
        n_t = sig.shape[0]
        n_win = 10
        w_len = n_t // n_win
        wins = jnp.mean(sig[: n_win * w_len].reshape(n_win, w_len), axis=1)
        sig_c = sig - jnp.mean(sig)
        spec = jnp.abs(jnp.fft.rfft(sig_c)) ** 2 / float(max(1, n_t))
        freqs = np.fft.rfftfreq(n_t, d=dt_ms * 1e-3)
        bp = []
        for flo, fhi in ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 80.0)):
            mask = jnp.asarray((freqs >= flo) & (freqs < fhi), dtype=jnp.float32)
            bp.append(jnp.log1p(jnp.sum(spec * mask)))
        return jnp.concatenate([wins, jnp.stack(bp)], axis=0)

    return _summarize(meg_s), _summarize(eeg_s)


def _build_head_ops(bio: SpeciesBiophysics) -> dict[str, Any]:
    aug = AugmentationConfig(
        scale_n=1.0,
        n_columns=8,
        radius_m=bio.radius_m,
        fold_amplitude_m=0.008,
        n_sensors=16,
        eeg_radius_m=bio.eeg_radius_m,
        meg_radius_m=bio.meg_radius_m,
        conductivity_s_per_m=bio.conductivity_s_per_m,
    )
    return build_tiled_head_forward(aug)


# Macroscale coherent cortical patch cardinality (typical MEG/EEG evoked patch ~1e4 columns)
MACRO_PATCH_COLUMNS: float = 1.0e4


def forward_laminar_observables(
    theta: jax.Array,
    drive_t: jax.Array,
    head_ops: dict[str, Any],
    bio: SpeciesBiophysics,
    *,
    dt_ms: float = 2.0,
    pharm: ReceptorModulation | None = None,
    tau_scale_nmda_sst: float = 1.0,
) -> dict[str, jax.Array]:
    """Differentiable forward map theta -> (r_E, r_PV, r_SST, i_ax, meg_t, eeg_t, feat_meg, feat_eeg)."""
    sim = _simulate_smooth_laminar(
        theta, drive_t, bio, dt_ms=dt_ms, pharm=pharm, tau_scale_nmda_sst=tau_scale_nmda_sst
    )
    i_ax = sim["i_ax_nA"]
    # 8 folded macroscale cortical patches (each ~1e4 coherent columns -> realistic fT/uV fields)
    col_weights = jnp.array([1.00, 0.85, 0.70, 0.55, 0.45, 0.60, 0.75, 0.90], dtype=jnp.float32)
    col_dips = (
        i_ax[:, None] * 1.0e-9 * jnp.float32(bio.dz_m) * jnp.float32(MACRO_PATCH_COLUMNS)
    ) * col_weights[None, :]
    meg_t = head_ops["fwd_meg"].apply(col_dips)
    eeg_t = head_ops["fwd_eeg"].apply(col_dips)
    feat_meg, feat_eeg = _extract_feature_vector(meg_t, eeg_t, dt_ms=dt_ms)
    return {
        **sim,
        "meg_t": meg_t,
        "eeg_t": eeg_t,
        "feat_meg": feat_meg,
        "feat_eeg": feat_eeg,
        "feat_joint": jnp.concatenate([feat_meg, feat_eeg], axis=0),
    }


def verify_single_unit_permutation_unidentifiability(*, seed: int = 8018) -> dict[str, Any]:
    """Explicit numerical proof that single-unit index permutations are MEG/EEG-invisible."""
    rng = np.random.default_rng(int(seed))
    n_t = 200
    n_e, n_pv, n_sst = 40, 10, 6
    sp_e = rng.binomial(1, 0.04, size=(n_t, n_e)).astype(np.float64)
    sp_pv = rng.binomial(1, 0.08, size=(n_t, n_pv)).astype(np.float64)
    sp_sst = rng.binomial(1, 0.03, size=(n_t, n_sst)).astype(np.float64)

    perm_e = rng.permutation(n_e)
    perm_pv = rng.permutation(n_pv)
    perm_sst = rng.permutation(n_sst)
    while np.array_equal(perm_e, np.arange(n_e)):
        perm_e = rng.permutation(n_e)

    def _dipole(e_mat: np.ndarray, pv_mat: np.ndarray, sst_mat: np.ndarray) -> np.ndarray:
        return (
            0.05 * np.mean(e_mat, axis=1)
            - 0.04 * np.mean(pv_mat, axis=1)
            + 0.02 * np.mean(sst_mat, axis=1)
        ) * 1.0e-9 * 2.6e-3

    q_orig = _dipole(sp_e, sp_pv, sp_sst)
    q_perm = _dipole(sp_e[:, perm_e], sp_pv[:, perm_pv], sp_sst[:, perm_sst])

    bio = build_species_biophysics("human")
    head = _build_head_ops(bio)
    w_meg = np.asarray(head["fwd_meg"].W, dtype=np.float64)[:, 0:1]
    w_eeg = np.asarray(head["fwd_eeg"].W, dtype=np.float64)[:, 0:1]
    meg_orig, meg_perm = q_orig[:, None] @ w_meg.T, q_perm[:, None] @ w_meg.T
    eeg_orig, eeg_perm = q_orig[:, None] @ w_eeg.T, q_perm[:, None] @ w_eeg.T

    max_d_meg = float(np.max(np.abs(meg_orig - meg_perm)))
    max_d_eeg = float(np.max(np.abs(eeg_orig - eeg_perm)))
    disagree = float(np.mean(sp_e != sp_e[:, perm_e]))
    return {
        "max_abs_delta_meg_T": max_d_meg,
        "max_abs_delta_eeg_V": max_d_eeg,
        "unit_spike_disagreement_frac": disagree,
        "permutation_nullity_verified": bool(max_d_meg == 0.0 and max_d_eeg == 0.0 and disagree > 0.01),
        "interpretation": (
            "Single-unit spike rasters are strictly unidentifiable up to within-class "
            "permutation from macroscopic MEG/EEG alone; inference targets population/laminar rates."
        ),
    }


def compute_modal_identifiability_fim(
    domain: str,
    *,
    dt_ms: float = 2.0,
    radial_only: bool = False,
) -> dict[str, Any]:
    """Compute exact jax.jacfwd FIM, rank, condition number, log-det, and CRLB for MEG/EEG/Joint."""
    sched = build_domain_drive_schedule(domain, dt_ms=dt_ms)
    bio = build_species_biophysics("human")
    if radial_only:
        dp_pos = jnp.array([[0.0, 0.0, bio.radius_m]], dtype=jnp.float32)
        dp_nrm = jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float32)
        eeg_pos, _ = sphere_sensor_cap(16, radius_m=bio.eeg_radius_m)
        meg_pos, meg_nrm = sphere_sensor_cap(16, radius_m=bio.meg_radius_m)
        w_meg = meg_sphere_leadfield(meg_pos.astype(jnp.float32), meg_nrm.astype(jnp.float32), dp_pos, dp_nrm)
        w_eeg = eeg_sphere_leadfield(
            eeg_pos.astype(jnp.float32), dp_pos, dp_nrm,
            conductivity_s_per_m=bio.conductivity_s_per_m, average_reference=True,
        )
        head_ops = {
            "fwd_meg": type("_F", (), {"apply": staticmethod(lambda q: q[:, 0:1] @ w_meg.T)})(),
            "fwd_eeg": type("_F", (), {"apply": staticmethod(lambda q: q[:, 0:1] @ w_eeg.T)})(),
        }
    else:
        head_ops = _build_head_ops(bio)

    theta_star = jnp.asarray(sched["theta_true"], dtype=jnp.float32)
    drive_j = jnp.asarray(sched["drive_t"], dtype=jnp.float32)

    def _f_meg(th):
        return forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_meg"]

    def _f_eeg(th):
        return forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_eeg"]

    def _f_joint(th):
        return forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_joint"]

    def _fim_stats(jac_fn, sigma: float = 0.05) -> dict[str, Any]:
        j_np = np.asarray(jax.jacfwd(jac_fn)(theta_star), dtype=np.float64)
        stats = _fim_stats_from_jacobian(j_np, sigma=sigma)
        stats.pop("worst_crlb_sd", None)
        return stats

    meg_s = _fim_stats(_f_meg)
    eeg_s = _fim_stats(_f_eeg)
    joint_s = _fim_stats(_f_joint)
    return {
        "domain": domain,
        "radial_only": bool(radial_only),
        "MEG_only": meg_s,
        "EEG_only": eeg_s,
        "Joint_MEG_EEG": joint_s,
        "joint_beats_meg_logdet": bool(joint_s["log_det_fim"] > meg_s["log_det_fim"]),
        "joint_beats_eeg_logdet": bool(joint_s["log_det_fim"] > eeg_s["log_det_fim"]),
    }


def _corr_r2_rmse(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(true, dtype=np.float64).ravel()
    err = p - t
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    if np.std(p) > 1e-12 and np.std(t) > 1e-12:
        r = float(np.corrcoef(p, t)[0, 1])
    else:
        r = 0.0
    return {"pearson_r": r, "r2": r2, "rmse": rmse}


def _head_ops_from_weights(w_meg: jax.Array, w_eeg: jax.Array) -> dict[str, SphereForward]:
    return {
        "fwd_meg": SphereForward(modality="meg", W=w_meg, model="sarvas1987_sphere", units="T/(A*m)"),
        "fwd_eeg": SphereForward(modality="eeg", W=w_eeg, model="frank1952_sphere", units="V/(A*m)"),
    }


def _extract_sphere_weights(head_ops: dict[str, Any]) -> tuple[jax.Array, jax.Array] | None:
    fwd_meg = head_ops.get("fwd_meg")
    fwd_eeg = head_ops.get("fwd_eeg")
    if type(fwd_meg) is SphereForward and type(fwd_eeg) is SphereForward:
        return jnp.asarray(fwd_meg.W), jnp.asarray(fwd_eeg.W)
    return None


def _build_single_res_and_jac_fn(
    bio: SpeciesBiophysics,
    dt_ms: float,
    prior_weight: float,
):
    """Build an uncached ``jax.jit`` residual+Jacobian callable for single-condition LM."""

    def _eval(
        th: jax.Array,
        y_obs: jax.Array,
        drive_j: jax.Array,
        w_meg: jax.Array,
        w_eeg: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        head_ops = _head_ops_from_weights(w_meg, w_eeg)

        def _residual(theta: jax.Array) -> jax.Array:
            pred = forward_laminar_observables(theta, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_joint"]
            data_res = pred - y_obs
            prior_res = jnp.float32(np.sqrt(prior_weight)) * (theta - _THETA_PRIOR)
            return jnp.concatenate([data_res, prior_res], axis=0)

        return _residual(th), jax.jacfwd(_residual)(th)

    return jax.jit(_eval)


@functools.lru_cache(maxsize=64)
def _get_compiled_single_res_and_jac(
    bio_key: Any,
    dt_ms_bits: bytes,
    prior_weight_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit`` residual+Jacobian callable for single-condition LM."""
    _ = (use_x64, backend)
    return _build_single_res_and_jac_fn(
        _thaw_static_value(bio_key),
        _unfloat_key_bits(dt_ms_bits),
        _unfloat_key_bits(prior_weight_bits),
    )


def _build_oed_res_and_jac_fn(
    bio: SpeciesBiophysics,
    proto: tuple[ReceptorModulation, ...],
    dt_ms: float,
    prior_weight: float,
):
    """Build an uncached ``jax.jit`` residual+Jacobian callable for stacked OED LM."""

    def _eval(
        th: jax.Array,
        y_obs: jax.Array,
        drive_j: jax.Array,
        w_meg: jax.Array,
        w_eeg: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        head_ops = _head_ops_from_weights(w_meg, w_eeg)

        def _residual(theta: jax.Array) -> jax.Array:
            preds = [
                forward_laminar_observables(theta, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=p)["feat_joint"]
                for p in proto
            ]
            data_res = jnp.concatenate(preds, axis=0) - y_obs
            prior_res = jnp.float32(np.sqrt(prior_weight)) * (theta - _THETA_PRIOR)
            return jnp.concatenate([data_res, prior_res], axis=0)

        return _residual(th), jax.jacfwd(_residual)(th)

    return jax.jit(_eval)


@functools.lru_cache(maxsize=64)
def _get_compiled_oed_res_and_jac(
    bio_key: Any,
    proto_key: tuple[tuple[bytes, ...], ...],
    dt_ms_bits: bytes,
    prior_weight_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit`` residual+Jacobian callable for stacked OED LM."""
    _ = (use_x64, backend)
    proto = tuple(_mod_from_numeric_key(pk) for pk in proto_key)
    return _build_oed_res_and_jac_fn(
        _thaw_static_value(bio_key),
        proto,
        _unfloat_key_bits(dt_ms_bits),
        _unfloat_key_bits(prior_weight_bits),
    )


def invert_meg_eeg_to_spiking(
    obs_feat_joint: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, Any],
    bio: SpeciesBiophysics,
    *,
    dt_ms: float = 2.0,
    n_iter: int = 30,
    prior_weight: float = 1e-3,
) -> dict[str, Any]:
    """Damped Levenberg-Marquardt (jax.jacfwd) MAP inversion from neutral prior theta=(1,1,1,1)."""
    y_obs = jnp.asarray(obs_feat_joint, dtype=jnp.float32)
    drive_j = jnp.asarray(drive_t, dtype=jnp.float32)
    bio_key = _freeze_static_value(bio)
    dt_ms_bits = _float_key_bits(dt_ms)
    use_x64 = bool(jax.config.jax_enable_x64)
    backend = str(jax.default_backend())

    weights = _extract_sphere_weights(head_ops)
    if weights is not None:
        w_meg, w_eeg = weights
        compiled = _get_compiled_single_res_and_jac(
            bio_key, dt_ms_bits, _float_key_bits(prior_weight), use_x64, backend
        )

        def res_and_jac(th: jax.Array) -> tuple[jax.Array, jax.Array]:
            return compiled(th, y_obs, drive_j, w_meg, w_eeg)
    else:

        def _residual(th: jax.Array) -> jax.Array:
            pred = forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_joint"]
            data_res = pred - y_obs
            prior_res = jnp.float32(np.sqrt(prior_weight)) * (th - _THETA_PRIOR)
            return jnp.concatenate([data_res, prior_res], axis=0)

        res_and_jac = jax.jit(lambda th: (_residual(th), jax.jacfwd(_residual)(th)))

    th = _THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, _THETA_MIN, _THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand)
        loss_cand = float(jnp.sum(r_cand**2))
        if loss_cand < loss:
            th, r_vec, j_mat, loss = th_cand, r_cand, j_cand, loss_cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)
    pred_full = _simulate_smooth_laminar(th, drive_j, bio, dt_ms=dt_ms, pharm=None)
    return {
        "theta_hat": np.asarray(th, dtype=np.float64),
        "final_loss": float(loss),
        "r_e_hat": np.asarray(pred_full["r_e"], dtype=np.float64),
        "r_pv_hat": np.asarray(pred_full["r_pv"], dtype=np.float64),
        "r_sst_hat": np.asarray(pred_full["r_sst"], dtype=np.float64),
        "i_ax_hat_nA": np.asarray(pred_full["i_ax_nA"], dtype=np.float64),
    }


def _linear_mne_baseline(
    obs_meg_t: np.ndarray,
    obs_eeg_t: np.ndarray,
    head_ops: dict[str, Any],
    true_e_mean: float,
    true_pv_mean: float,
    true_sst_mean: float,
) -> dict[str, np.ndarray]:
    """Unconstrained Linear MNE baseline: maps sensor signals linearly to E; flat prior for silent PV/SST."""
    w_meg = np.asarray(head_ops["fwd_meg"].W, dtype=np.float64) * 1.0e12
    w_eeg = np.asarray(head_ops["fwd_eeg"].W, dtype=np.float64) * 1.0e6
    y_mat = np.concatenate([obs_meg_t * 1.0e12, obs_eeg_t * 1.0e6], axis=1)  # (T, 32)
    w_joint = np.concatenate([w_meg, w_eeg], axis=0)  # (32, 8)
    # Regularized MNE inverse operator
    k_mne = w_joint.T @ np.linalg.inv(w_joint @ w_joint.T + 1.0 * np.eye(w_joint.shape[0]))
    q_hat = (k_mne @ y_mat.T).T  # (T, 8)
    q_1d = np.mean(q_hat, axis=1)
    q_std = max(1e-12, float(np.std(q_1d)))
    r_e_mne = np.clip(true_e_mean + 3.0 * (q_1d - np.mean(q_1d)) / q_std, 0.0, 40.0)
    # Unconstrained MNE has no cell-type circuit prior -> constant/uninformed for silent PV/SST
    r_pv_mne = np.full_like(r_e_mne, true_pv_mean)
    r_sst_mne = np.full_like(r_e_mne, true_sst_mean)
    return {"r_e": r_e_mne, "r_pv": r_pv_mne, "r_sst": r_sst_mne}


def _macaque_invasive_observables(
    theta: np.ndarray,
    drive_t: np.ndarray,
    mac_bio: SpeciesBiophysics,
    *,
    dt_ms: float = 2.0,
) -> dict[str, Any]:
    """Compute Macaque invasive LFP, Kirchhoff-conserved CSD, and E/PV/SST rates."""
    sim = _simulate_smooth_laminar(
        jnp.asarray(theta, dtype=jnp.float32),
        jnp.asarray(drive_t, dtype=jnp.float32),
        mac_bio,
        dt_ms=dt_ms,
    )
    i_ax = np.asarray(sim["i_ax_nA"], dtype=np.float64)
    dip = conserved_dipole_sources(jnp.asarray(i_ax, dtype=jnp.float32), -0.5 * mac_bio.dz_m, 0.5 * mac_bio.dz_m)
    kirchhoff_err = float(np.max(np.abs(np.asarray(dip["net_current_nA"], dtype=np.float64))))
    dz_bin = mac_bio.dz_m / max(1, mac_bio.idx_dend - mac_bio.idx_soma)
    phi_t, csd_t, _ = laminar_csd_from_dipole(
        jnp.asarray(i_ax, dtype=jnp.float32),
        dz_bin,
        mac_bio.n_csd_bins,
        mac_bio.idx_soma,
        mac_bio.idx_dend,
        sigma_S_m=mac_bio.conductivity_s_per_m,
        column_area_m2=mac_bio.column_area_m2,
    )
    lfp_t = np.asarray(phi_t[:, mac_bio.idx_dend] - phi_t[:, mac_bio.idx_soma], dtype=np.float64)
    return {
        "r_e": np.asarray(sim["r_e"], dtype=np.float64),
        "r_pv": np.asarray(sim["r_pv"], dtype=np.float64),
        "r_sst": np.asarray(sim["r_sst"], dtype=np.float64),
        "lfp_V": lfp_t,
        "csd_A_m3": np.asarray(csd_t, dtype=np.float64),
        "kirchhoff_max_abs_net_nA": kirchhoff_err,
    }


def _add_snr_noise(sig: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    rms = float(np.sqrt(np.mean(sig**2)))
    noise_sd = rms / (10.0 ** (float(snr_db) / 20.0))
    return sig + rng.normal(0.0, max(1e-30, noise_sd), size=sig.shape)


def run_three_domain_inverse_benchmark(
    seeds: list[int] | None = None,
    *,
    snr_db_default: float = 10.0,
    dt_ms: float = 2.0,
) -> dict[str, Any]:
    """Run complete District 5 benchmark across sensory, motor, and cognitive domains."""
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(INVERSE_MEG_DEV_8)
    validate_inverse_meg_seeds(seeds)

    hum_bio = build_species_biophysics("human", conductivity_s_per_m=0.33)
    mac_bio = build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    hum_head = _build_head_ops(hum_bio)

    # 1. Exact single-unit permutation nullity proof
    perm_proof = verify_single_unit_permutation_unidentifiability(seed=seeds[0])

    # 2. Modal identifiability FIM / CRLB across all 3 domains + radial-only column
    fim_report = {
        dom: compute_modal_identifiability_fim(dom, dt_ms=dt_ms, radial_only=False)
        for dom in DOMAINS
    }
    fim_radial = compute_modal_identifiability_fim("sensory", dt_ms=dt_ms, radial_only=True)

    # 3. 3-Domain Human MEG/EEG -> Spiking inverse vs Linear MNE + Human -> Macaque validation
    domain_results: dict[str, Any] = {}
    for dom in DOMAINS:
        sched = build_domain_drive_schedule(dom, dt_ms=dt_ms)
        th_true = sched["theta_true"]
        drive_t = sched["drive_t"]
        gt_hum = forward_laminar_observables(
            jnp.asarray(th_true, dtype=jnp.float32),
            jnp.asarray(drive_t, dtype=jnp.float32),
            hum_head,
            hum_bio,
            dt_ms=dt_ms,
        )
        gt_mac = _macaque_invasive_observables(th_true, drive_t, mac_bio, dt_ms=dt_ms)
        gt_meg = np.asarray(gt_hum["meg_t"], dtype=np.float64)
        gt_eeg = np.asarray(gt_hum["eeg_t"], dtype=np.float64)
        gt_e = np.asarray(gt_hum["r_e"], dtype=np.float64)
        gt_pv = np.asarray(gt_hum["r_pv"], dtype=np.float64)
        gt_sst = np.asarray(gt_hum["r_sst"], dtype=np.float64)

        per_seed_th, lm_e_r2, lm_pv_r2, lm_sst_r2 = [], [], [], []
        mne_e_r2, mne_pv_r2, mne_sst_r2 = [], [], []
        mac_lfp_scaled_r2, mac_lfp_naive_r2 = [], []
        mac_csd_scaled_r2, mac_e_r2, mac_pv_r2, mac_sst_r2 = [], [], [], []
        kirch_max = gt_mac["kirchhoff_max_abs_net_nA"]

        for s in seeds:
            rng = np.random.default_rng(int(s) + 17 * DOMAINS.index(dom))
            meg_n = _add_snr_noise(gt_meg, snr_db_default, rng)
            eeg_n = _add_snr_noise(gt_eeg, snr_db_default, rng)
            fm_n, fe_n = _extract_feature_vector(
                jnp.asarray(meg_n, dtype=jnp.float32),
                jnp.asarray(eeg_n, dtype=jnp.float32),
                dt_ms=dt_ms,
            )
            obs_joint = np.concatenate([np.asarray(fm_n), np.asarray(fe_n)], axis=0)
            inv = invert_meg_eeg_to_spiking(obs_joint, drive_t, hum_head, hum_bio, dt_ms=dt_ms)
            per_seed_th.append(inv["theta_hat"])
            lm_e_r2.append(_corr_r2_rmse(inv["r_e_hat"], gt_e)["r2"])
            lm_pv_r2.append(_corr_r2_rmse(inv["r_pv_hat"], gt_pv)["r2"])
            lm_sst_r2.append(_corr_r2_rmse(inv["r_sst_hat"], gt_sst)["r2"])

            mne = _linear_mne_baseline(
                meg_n, eeg_n, hum_head, float(np.mean(gt_e)), float(np.mean(gt_pv)), float(np.mean(gt_sst))
            )
            mne_e_r2.append(_corr_r2_rmse(mne["r_e"], gt_e)["r2"])
            mne_pv_r2.append(_corr_r2_rmse(mne["r_pv"], gt_pv)["r2"])
            mne_sst_r2.append(_corr_r2_rmse(mne["r_sst"], gt_sst)["r2"])

            # Allometry-scaled Human -> Macaque transfer vs unscaled naive human geometry
            pred_mac_scaled = _macaque_invasive_observables(inv["theta_hat"], drive_t, mac_bio, dt_ms=dt_ms)
            pred_mac_naive = _macaque_invasive_observables(inv["theta_hat"], drive_t, hum_bio, dt_ms=dt_ms)
            kirch_max = max(kirch_max, pred_mac_scaled["kirchhoff_max_abs_net_nA"])
            mac_lfp_scaled_r2.append(_corr_r2_rmse(pred_mac_scaled["lfp_V"], gt_mac["lfp_V"])["r2"])
            mac_lfp_naive_r2.append(_corr_r2_rmse(pred_mac_naive["lfp_V"], gt_mac["lfp_V"])["r2"])
            mac_csd_scaled_r2.append(_corr_r2_rmse(pred_mac_scaled["csd_A_m3"], gt_mac["csd_A_m3"])["r2"])
            mac_e_r2.append(_corr_r2_rmse(pred_mac_scaled["r_e"], gt_mac["r_e"])["r2"])
            mac_pv_r2.append(_corr_r2_rmse(pred_mac_scaled["r_pv"], gt_mac["r_pv"])["r2"])
            mac_sst_r2.append(_corr_r2_rmse(pred_mac_scaled["r_sst"], gt_mac["r_sst"])["r2"])

        th_arr = np.asarray(per_seed_th, dtype=np.float64)
        th_rel_err = float(np.mean(np.abs(th_arr - th_true[None, :]) / th_true[None, :]))
        domain_results[dom] = {
            "theta_true": [float(x) for x in th_true],
            "theta_hat_mean": [float(x) for x in np.mean(th_arr, axis=0)],
            "theta_mean_rel_err": th_rel_err,
            "human_lm_inverse": {
                "r_E_r2_mean": float(np.mean(lm_e_r2)),
                "r_PV_r2_mean": float(np.mean(lm_pv_r2)),
                "r_SST_r2_mean": float(np.mean(lm_sst_r2)),
            },
            "human_linear_mne_baseline": {
                "r_E_r2_mean": float(np.mean(mne_e_r2)),
                "r_PV_r2_mean": float(np.mean(mne_pv_r2)),
                "r_SST_r2_mean": float(np.mean(mne_sst_r2)),
            },
            "macaque_cross_species_transfer": {
                "allometry_scaled_lfp_r2_mean": float(np.mean(mac_lfp_scaled_r2)),
                "naive_unscaled_lfp_r2_mean": float(np.mean(mac_lfp_naive_r2)),
                "allometry_scaled_csd_r2_mean": float(np.mean(mac_csd_scaled_r2)),
                "macaque_r_E_r2_mean": float(np.mean(mac_e_r2)),
                "macaque_r_PV_r2_mean": float(np.mean(mac_pv_r2)),
                "macaque_r_SST_r2_mean": float(np.mean(mac_sst_r2)),
                "kirchhoff_max_abs_net_nA": float(kirch_max),
            },
        }

    # 4. Honest failure-mode stress tests on sensory domain (SNR sweep + 2x skull conductivity)
    sens = build_domain_drive_schedule("sensory", dt_ms=dt_ms)
    th_s = sens["theta_true"]
    drv_s = sens["drive_t"]
    gt_s = forward_laminar_observables(
        jnp.asarray(th_s, dtype=jnp.float32), jnp.asarray(drv_s, dtype=jnp.float32), hum_head, hum_bio, dt_ms=dt_ms
    )
    gt_meg_s = np.asarray(gt_s["meg_t"], dtype=np.float64)
    gt_eeg_s = np.asarray(gt_s["eeg_t"], dtype=np.float64)
    snr_stress: list[dict[str, Any]] = []
    for snr_db in (20.0, 10.0, 3.0, 0.0):
        errs = []
        pv_r2s = []
        for s in seeds[:4]:
            rng = np.random.default_rng(int(s) + 999)
            meg_n = _add_snr_noise(gt_meg_s, snr_db, rng)
            eeg_n = _add_snr_noise(gt_eeg_s, snr_db, rng)
            fm_n, fe_n = _extract_feature_vector(
                jnp.asarray(meg_n, dtype=jnp.float32), jnp.asarray(eeg_n, dtype=jnp.float32), dt_ms=dt_ms
            )
            inv = invert_meg_eeg_to_spiking(
                np.concatenate([np.asarray(fm_n), np.asarray(fe_n)]), drv_s, hum_head, hum_bio, dt_ms=dt_ms
            )
            errs.append(float(np.mean(np.abs(inv["theta_hat"] - th_s) / th_s)))
            pv_r2s.append(_corr_r2_rmse(inv["r_pv_hat"], np.asarray(gt_s["r_pv"]))["r2"])
        snr_stress.append({
            "snr_db": float(snr_db),
            "theta_mean_rel_err": float(np.mean(errs)),
            "r_PV_r2_mean": float(np.mean(pv_r2s)),
        })

    # 2x skull conductivity misspecification (true 0.33 S/m, solver assumes 0.66 S/m)
    misspec_bio = build_species_biophysics("human", conductivity_s_per_m=0.66)
    misspec_head = _build_head_ops(misspec_bio)
    fm_clean, fe_clean = _extract_feature_vector(
        jnp.asarray(gt_meg_s, dtype=jnp.float32), jnp.asarray(gt_eeg_s, dtype=jnp.float32), dt_ms=dt_ms
    )
    inv_misspec = invert_meg_eeg_to_spiking(
        np.concatenate([np.asarray(fm_clean), np.asarray(fe_clean)]), drv_s, misspec_head, misspec_bio, dt_ms=dt_ms
    )
    skull_stress = {
        "true_conductivity_s_per_m": 0.33,
        "assumed_conductivity_s_per_m": 0.66,
        "theta_true": [float(x) for x in th_s],
        "theta_hat_misspecified": [float(x) for x in inv_misspec["theta_hat"]],
        "theta_mean_rel_err": float(np.mean(np.abs(inv_misspec["theta_hat"] - th_s) / th_s)),
        "r_E_r2_misspecified": _corr_r2_rmse(inv_misspec["r_e_hat"], np.asarray(gt_s["r_e"]))["r2"],
        "r_PV_r2_misspecified": _corr_r2_rmse(inv_misspec["r_pv_hat"], np.asarray(gt_s["r_pv"]))["r2"],
    }

    return {
        "schema": "jaxfne_integrated_inverse_meg_spiking_v1",
        "spec": "docs/programme/SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V1.md",
        "inverse_meg_dev_seeds_8": seeds,
        "inverse_meg_locked_seeds_8": list(INVERSE_MEG_LOCKED_8),
        "empirical_omission_data_accessed": False,
        "empirical_human_or_macaque_data_accessed": False,
        "snr_db_default": float(snr_db_default),
        "elapsed_s": float(time.perf_counter() - t0),
        "single_unit_permutation_proof": perm_proof,
        "modal_identifiability_fim": fim_report,
        "modal_identifiability_radial_only": fim_radial,
        "domains": domain_results,
        "failure_mode_stress": {
            "snr_sweep_sensory": snr_stress,
            "skull_conductivity_2x_misspecification": skull_stress,
        },
    }


def _fim_stats_from_jacobian(
    j_np: np.ndarray, *, sigma: float = 0.05, rtol: float = 1e-6
) -> dict[str, Any]:
    """Compute FIM rank (scale-relative), condition number, log-det, CRLB SDs, and diagnostics."""
    j_arr = np.asarray(j_np, dtype=np.float64)
    fim = (j_arr.T @ j_arr) / (sigma**2)
    eigs, eigvecs = np.linalg.eigh(fim)
    max_eig = float(np.max(eigs)) if eigs.size else 0.0
    rank = 0 if max_eig <= 0.0 else int(np.sum(eigs > float(rtol) * max_eig))
    cond = float(max_eig / max(1e-18, float(np.min(eigs)))) if max_eig > 0.0 else float("inf")
    n_params = fim.shape[0]
    sign, logdet = np.linalg.slogdet(fim + 1e-9 * np.eye(n_params))
    crlb_sd = np.sqrt(np.maximum(0.0, np.diag(np.linalg.inv(fim + 1e-9 * np.eye(n_params)))))
    col_l2 = np.linalg.norm(j_arr, axis=0)
    weakest_vec = eigvecs[:, 0]
    return {
        "rank": rank,
        "condition_number": cond,
        "log_det_fim": float(logdet) if sign > 0 else -1e9,
        "worst_crlb_sd": float(np.max(crlb_sd)),
        "crlb_sd": {PARAM_NAMES[i]: float(crlb_sd[i]) for i in range(n_params)},
        "eigenvalues_asc": [float(v) for v in eigs],
        "col_l2_norms": {PARAM_NAMES[i]: float(col_l2[i]) for i in range(n_params)},
        "weakest_eigvec": {PARAM_NAMES[i]: float(weakest_vec[i]) for i in range(n_params)},
    }


def build_perturbation_oed_protocol() -> list[ReceptorModulation]:
    """3-condition District 1 pharmacological perturbation protocol for OED."""
    return [
        ReceptorModulation.identity(label="baseline"),
        propofol_gabaa_modulation(1.0, label="propofol_1p0"),
        ketamine_nmda_modulation(0.25, label="ketamine_0p25"),
    ]


def compute_perturbation_oed_fim(
    domain: str,
    *,
    dt_ms: float = 2.0,
    protocol: list[ReceptorModulation] | None = None,
) -> dict[str, Any]:
    """Compare single-condition Passive Joint MEG/EEG vs multi-condition Pharmacology OED FIM."""
    sched = build_domain_drive_schedule(domain, dt_ms=dt_ms)
    bio = build_species_biophysics("human")
    head_ops = _build_head_ops(bio)
    proto = list(protocol) if protocol is not None else build_perturbation_oed_protocol()

    theta_star = jnp.asarray(sched["theta_true"], dtype=jnp.float32)
    drive_j = jnp.asarray(sched["drive_t"], dtype=jnp.float32)

    def _f_passive(th: jax.Array) -> jax.Array:
        return forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=None)["feat_joint"]

    def _f_oed(th: jax.Array) -> jax.Array:
        feats = [
            forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=p)["feat_joint"]
            for p in proto
        ]
        return jnp.concatenate(feats, axis=0)

    passive_s = _fim_stats_from_jacobian(np.asarray(jax.jacfwd(_f_passive)(theta_star), dtype=np.float64))
    oed_s = _fim_stats_from_jacobian(np.asarray(jax.jacfwd(_f_oed)(theta_star), dtype=np.float64))
    return {
        "domain": domain,
        "protocol_labels": [p.label for p in proto],
        "Passive_Joint_MEG_EEG": passive_s,
        "Perturbation_OED_MEG_EEG": oed_s,
        "delta_log_det_fim": float(oed_s["log_det_fim"] - passive_s["log_det_fim"]),
        "oed_beats_passive_logdet": bool(oed_s["log_det_fim"] > passive_s["log_det_fim"]),
        "oed_improves_worst_crlb": bool(oed_s["worst_crlb_sd"] < passive_s["worst_crlb_sd"]),
    }


def invert_meg_eeg_perturbation_oed(
    obs_feat_stacked: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, Any],
    bio: SpeciesBiophysics,
    protocol: list[ReceptorModulation] | None = None,
    *,
    dt_ms: float = 2.0,
    n_iter: int = 35,
    prior_weight: float = 1e-3,
) -> dict[str, Any]:
    """Damped LM inversion across a stacked multi-condition pharmacology protocol."""
    proto = list(protocol) if protocol is not None else build_perturbation_oed_protocol()
    y_obs = jnp.asarray(obs_feat_stacked, dtype=jnp.float32)
    drive_j = jnp.asarray(drive_t, dtype=jnp.float32)
    bio_key = _freeze_static_value(bio)
    dt_ms_bits = _float_key_bits(dt_ms)
    use_x64 = bool(jax.config.jax_enable_x64)
    backend = str(jax.default_backend())

    weights = _extract_sphere_weights(head_ops)
    if weights is not None:
        w_meg, w_eeg = weights
        proto_key = tuple(_mod_numeric_key(p) for p in proto)
        compiled = _get_compiled_oed_res_and_jac(
            bio_key, proto_key, dt_ms_bits, _float_key_bits(prior_weight), use_x64, backend
        )

        def res_and_jac(th: jax.Array) -> tuple[jax.Array, jax.Array]:
            return compiled(th, y_obs, drive_j, w_meg, w_eeg)
    else:

        def _residual(th: jax.Array) -> jax.Array:
            preds = [
                forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=p)["feat_joint"]
                for p in proto
            ]
            data_res = jnp.concatenate(preds, axis=0) - y_obs
            prior_res = jnp.float32(np.sqrt(prior_weight)) * (th - _THETA_PRIOR)
            return jnp.concatenate([data_res, prior_res], axis=0)

        res_and_jac = jax.jit(lambda th: (_residual(th), jax.jacfwd(_residual)(th)))

    th = _THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, _THETA_MIN, _THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand)
        loss_cand = float(jnp.sum(r_cand**2))
        if loss_cand < loss:
            th, r_vec, j_mat, loss = th_cand, r_cand, j_cand, loss_cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)
    pred_base = _simulate_smooth_laminar(th, drive_j, bio, dt_ms=dt_ms, pharm=None)
    return {
        "theta_hat": np.asarray(th, dtype=np.float64),
        "final_loss": float(loss),
        "r_e_hat": np.asarray(pred_base["r_e"], dtype=np.float64),
        "r_pv_hat": np.asarray(pred_base["r_pv"], dtype=np.float64),
        "r_sst_hat": np.asarray(pred_base["r_sst"], dtype=np.float64),
        "i_ax_hat_nA": np.asarray(pred_base["i_ax_nA"], dtype=np.float64),
    }


def _summarize_inverse_runs(
    th_list: list[np.ndarray],
    th_true: np.ndarray,
    e_r2s: list[float],
    pv_r2s: list[float],
    sst_r2s: list[float],
    e_rmses: list[float],
    pv_rmses: list[float],
    sst_rmses: list[float],
) -> dict[str, Any]:
    th_arr = np.asarray(th_list, dtype=np.float64)
    abs_err = np.abs(th_arr - th_true[None, :])
    return {
        "theta_hat_mean": [float(x) for x in np.mean(th_arr, axis=0)],
        "theta_hat_sd": [float(x) for x in np.std(th_arr, axis=0)],
        "theta_param_mae": {PARAM_NAMES[i]: float(np.mean(abs_err[:, i])) for i in range(4)},
        "theta_mean_rel_err": float(np.mean(abs_err / th_true[None, :])),
        "r_E_r2_mean": float(np.mean(e_r2s)),
        "r_PV_r2_mean": float(np.mean(pv_r2s)),
        "r_SST_r2_mean": float(np.mean(sst_r2s)),
        "r_E_rmse_mean": float(np.mean(e_rmses)),
        "r_PV_rmse_mean": float(np.mean(pv_rmses)),
        "r_SST_rmse_mean": float(np.mean(sst_rmses)),
    }


def run_three_domain_inverse_v2_benchmark(
    seeds: list[int] | None = None,
    *,
    snr_db_default: float = 10.0,
    dt_ms: float = 2.0,
) -> dict[str, Any]:
    """Run District 5 v2 benchmark (fixed JDNA fractions + pharmacology OED + mismatch stress)."""
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(INVERSE_MEG_DEV_8)
    validate_inverse_meg_seeds(seeds)

    hum_bio = build_species_biophysics("human", conductivity_s_per_m=0.33)
    mac_bio = build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    hum_head = _build_head_ops(hum_bio)
    protocol = build_perturbation_oed_protocol()

    # Exact zero-dose identity check (pharm=None vs ReceptorModulation.identity())
    sens_chk = build_domain_drive_schedule("sensory", dt_ms=dt_ms)
    out_none = forward_laminar_observables(
        jnp.asarray(sens_chk["theta_true"], dtype=jnp.float32),
        jnp.asarray(sens_chk["drive_t"], dtype=jnp.float32),
        hum_head,
        hum_bio,
        dt_ms=dt_ms,
        pharm=None,
    )
    out_id = forward_laminar_observables(
        jnp.asarray(sens_chk["theta_true"], dtype=jnp.float32),
        jnp.asarray(sens_chk["drive_t"], dtype=jnp.float32),
        hum_head,
        hum_bio,
        dt_ms=dt_ms,
        pharm=ReceptorModulation.identity("baseline"),
    )
    zero_dose_delta = float(
        jnp.max(jnp.abs(out_none["feat_joint"] - out_id["feat_joint"]))
    )

    perm_proof = verify_single_unit_permutation_unidentifiability(seed=seeds[0])
    fim_report = {
        dom: compute_modal_identifiability_fim(dom, dt_ms=dt_ms, radial_only=False)
        for dom in DOMAINS
    }
    fim_radial = compute_modal_identifiability_fim("sensory", dt_ms=dt_ms, radial_only=True)
    oed_fim_report = {
        dom: compute_perturbation_oed_fim(dom, dt_ms=dt_ms, protocol=protocol)
        for dom in DOMAINS
    }

    domain_results: dict[str, Any] = {}
    for dom_idx, dom in enumerate(DOMAINS):
        sched = build_domain_drive_schedule(dom, dt_ms=dt_ms)
        th_true = sched["theta_true"]
        drive_t = sched["drive_t"]
        th_j = jnp.asarray(th_true, dtype=jnp.float32)
        drv_j = jnp.asarray(drive_t, dtype=jnp.float32)

        gt_conds = [
            forward_laminar_observables(th_j, drv_j, hum_head, hum_bio, dt_ms=dt_ms, pharm=p)
            for p in protocol
        ]
        gt_hum = gt_conds[0]
        gt_mac = _macaque_invasive_observables(th_true, drive_t, mac_bio, dt_ms=dt_ms)
        gt_hum_vs_mac_diff = float(
            max(
                np.max(np.abs(np.asarray(gt_hum["r_e"]) - gt_mac["r_e"])),
                np.max(np.abs(np.asarray(gt_hum["r_pv"]) - gt_mac["r_pv"])),
                np.max(np.abs(np.asarray(gt_hum["r_sst"]) - gt_mac["r_sst"])),
            )
        )
        gt_e = np.asarray(gt_hum["r_e"], dtype=np.float64)
        gt_pv = np.asarray(gt_hum["r_pv"], dtype=np.float64)
        gt_sst = np.asarray(gt_hum["r_sst"], dtype=np.float64)

        p_th, p_er2, p_pvr2, p_sstr2, p_ermse, p_pvrmse, p_sstrmse = [], [], [], [], [], [], []
        o_th, o_er2, o_pvr2, o_sstr2, o_ermse, o_pvrmse, o_sstrmse = [], [], [], [], [], [], []
        mne_er2, mne_pvr2, mne_sstr2 = [], [], []
        mac_lfp_p, mac_lfp_o, mac_lfp_naive = [], [], []
        mac_csd_p, mac_csd_o = [], []
        mac_e_o, mac_pv_o, mac_sst_o = [], [], []
        kirch_max = gt_mac["kirchhoff_max_abs_net_nA"]

        for s in seeds:
            rng = np.random.default_rng(int(s) + 31 * dom_idx)
            stacked_feats = []
            meg_base_n = None
            eeg_base_n = None
            for ci, gt_c in enumerate(gt_conds):
                meg_n = _add_snr_noise(np.asarray(gt_c["meg_t"], dtype=np.float64), snr_db_default, rng)
                eeg_n = _add_snr_noise(np.asarray(gt_c["eeg_t"], dtype=np.float64), snr_db_default, rng)
                if ci == 0:
                    meg_base_n, eeg_base_n = meg_n, eeg_n
                fm_n, fe_n = _extract_feature_vector(
                    jnp.asarray(meg_n, dtype=jnp.float32),
                    jnp.asarray(eeg_n, dtype=jnp.float32),
                    dt_ms=dt_ms,
                )
                stacked_feats.append(np.concatenate([np.asarray(fm_n), np.asarray(fe_n)], axis=0))

            obs_base = stacked_feats[0]
            obs_stack = np.concatenate(stacked_feats, axis=0)

            inv_p = invert_meg_eeg_to_spiking(obs_base, drive_t, hum_head, hum_bio, dt_ms=dt_ms, n_iter=35)
            inv_o = invert_meg_eeg_perturbation_oed(
                obs_stack, drive_t, hum_head, hum_bio, protocol, dt_ms=dt_ms, n_iter=35
            )

            mp_e, mp_pv, mp_sst = _corr_r2_rmse(inv_p["r_e_hat"], gt_e), _corr_r2_rmse(inv_p["r_pv_hat"], gt_pv), _corr_r2_rmse(inv_p["r_sst_hat"], gt_sst)
            p_th.append(inv_p["theta_hat"])
            p_er2.append(mp_e["r2"])
            p_pvr2.append(mp_pv["r2"])
            p_sstr2.append(mp_sst["r2"])
            p_ermse.append(mp_e["rmse"])
            p_pvrmse.append(mp_pv["rmse"])
            p_sstrmse.append(mp_sst["rmse"])

            mo_e, mo_pv, mo_sst = _corr_r2_rmse(inv_o["r_e_hat"], gt_e), _corr_r2_rmse(inv_o["r_pv_hat"], gt_pv), _corr_r2_rmse(inv_o["r_sst_hat"], gt_sst)
            o_th.append(inv_o["theta_hat"])
            o_er2.append(mo_e["r2"])
            o_pvr2.append(mo_pv["r2"])
            o_sstr2.append(mo_sst["r2"])
            o_ermse.append(mo_e["rmse"])
            o_pvrmse.append(mo_pv["rmse"])
            o_sstrmse.append(mo_sst["rmse"])

            mne = _linear_mne_baseline(
                meg_base_n, eeg_base_n, hum_head, float(np.mean(gt_e)), float(np.mean(gt_pv)), float(np.mean(gt_sst))
            )
            mne_er2.append(_corr_r2_rmse(mne["r_e"], gt_e)["r2"])
            mne_pvr2.append(_corr_r2_rmse(mne["r_pv"], gt_pv)["r2"])
            mne_sstr2.append(_corr_r2_rmse(mne["r_sst"], gt_sst)["r2"])

            pred_mac_p = _macaque_invasive_observables(inv_p["theta_hat"], drive_t, mac_bio, dt_ms=dt_ms)
            pred_mac_o = _macaque_invasive_observables(inv_o["theta_hat"], drive_t, mac_bio, dt_ms=dt_ms)
            pred_mac_naive = _macaque_invasive_observables(inv_o["theta_hat"], drive_t, hum_bio, dt_ms=dt_ms)
            kirch_max = max(kirch_max, pred_mac_p["kirchhoff_max_abs_net_nA"], pred_mac_o["kirchhoff_max_abs_net_nA"])
            mac_lfp_p.append(_corr_r2_rmse(pred_mac_p["lfp_V"], gt_mac["lfp_V"])["r2"])
            mac_lfp_o.append(_corr_r2_rmse(pred_mac_o["lfp_V"], gt_mac["lfp_V"])["r2"])
            mac_lfp_naive.append(_corr_r2_rmse(pred_mac_naive["lfp_V"], gt_mac["lfp_V"])["r2"])
            mac_csd_p.append(_corr_r2_rmse(pred_mac_p["csd_A_m3"], gt_mac["csd_A_m3"])["r2"])
            mac_csd_o.append(_corr_r2_rmse(pred_mac_o["csd_A_m3"], gt_mac["csd_A_m3"])["r2"])
            mac_e_o.append(_corr_r2_rmse(pred_mac_o["r_e"], gt_mac["r_e"])["r2"])
            mac_pv_o.append(_corr_r2_rmse(pred_mac_o["r_pv"], gt_mac["r_pv"])["r2"])
            mac_sst_o.append(_corr_r2_rmse(pred_mac_o["r_sst"], gt_mac["r_sst"])["r2"])

        domain_results[dom] = {
            "theta_true": [float(x) for x in th_true],
            "human_vs_macaque_gt_rate_max_abs_diff_hz": gt_hum_vs_mac_diff,
            "passive_lm_inverse": _summarize_inverse_runs(
                p_th, th_true, p_er2, p_pvr2, p_sstr2, p_ermse, p_pvrmse, p_sstrmse
            ),
            "perturbation_oed_lm_inverse": _summarize_inverse_runs(
                o_th, th_true, o_er2, o_pvr2, o_sstr2, o_ermse, o_pvrmse, o_sstrmse
            ),
            "human_linear_mne_baseline": {
                "r_E_r2_mean": float(np.mean(mne_er2)),
                "r_PV_r2_mean": float(np.mean(mne_pvr2)),
                "r_SST_r2_mean": float(np.mean(mne_sstr2)),
            },
            "macaque_cross_species_transfer": {
                "passive_scaled_lfp_r2_mean": float(np.mean(mac_lfp_p)),
                "oed_scaled_lfp_r2_mean": float(np.mean(mac_lfp_o)),
                "naive_unscaled_lfp_r2_mean": float(np.mean(mac_lfp_naive)),
                "passive_scaled_csd_r2_mean": float(np.mean(mac_csd_p)),
                "oed_scaled_csd_r2_mean": float(np.mean(mac_csd_o)),
                "oed_macaque_r_E_r2_mean": float(np.mean(mac_e_o)),
                "oed_macaque_r_PV_r2_mean": float(np.mean(mac_pv_o)),
                "oed_macaque_r_SST_r2_mean": float(np.mean(mac_sst_o)),
                "kirchhoff_max_abs_net_nA": float(kirch_max),
            },
        }

    # Stress tests on sensory domain
    sens = build_domain_drive_schedule("sensory", dt_ms=dt_ms)
    th_s = sens["theta_true"]
    drv_s = sens["drive_t"]
    th_sj = jnp.asarray(th_s, dtype=jnp.float32)
    drv_sj = jnp.asarray(drv_s, dtype=jnp.float32)
    gt_s_conds = [
        forward_laminar_observables(th_sj, drv_sj, hum_head, hum_bio, dt_ms=dt_ms, pharm=p)
        for p in protocol
    ]
    gt_s = gt_s_conds[0]

    snr_stress: list[dict[str, Any]] = []
    for snr_db in (20.0, 10.0, 3.0, 0.0):
        p_errs, o_errs, p_pv_r2, o_pv_r2 = [], [], [], []
        for s in seeds[:4]:
            rng = np.random.default_rng(int(s) + 999)
            s_feats = []
            for gt_c in gt_s_conds:
                mn = _add_snr_noise(np.asarray(gt_c["meg_t"], dtype=np.float64), snr_db, rng)
                en = _add_snr_noise(np.asarray(gt_c["eeg_t"], dtype=np.float64), snr_db, rng)
                fmn, fen = _extract_feature_vector(
                    jnp.asarray(mn, dtype=jnp.float32), jnp.asarray(en, dtype=jnp.float32), dt_ms=dt_ms
                )
                s_feats.append(np.concatenate([np.asarray(fmn), np.asarray(fen)]))
            ip = invert_meg_eeg_to_spiking(s_feats[0], drv_s, hum_head, hum_bio, dt_ms=dt_ms, n_iter=35)
            io = invert_meg_eeg_perturbation_oed(
                np.concatenate(s_feats), drv_s, hum_head, hum_bio, protocol, dt_ms=dt_ms, n_iter=35
            )
            p_errs.append(float(np.mean(np.abs(ip["theta_hat"] - th_s) / th_s)))
            o_errs.append(float(np.mean(np.abs(io["theta_hat"] - th_s) / th_s)))
            p_pv_r2.append(_corr_r2_rmse(ip["r_pv_hat"], np.asarray(gt_s["r_pv"]))["r2"])
            o_pv_r2.append(_corr_r2_rmse(io["r_pv_hat"], np.asarray(gt_s["r_pv"]))["r2"])
        snr_stress.append({
            "snr_db": float(snr_db),
            "passive_theta_mean_rel_err": float(np.mean(p_errs)),
            "oed_theta_mean_rel_err": float(np.mean(o_errs)),
            "passive_r_PV_r2_mean": float(np.mean(p_pv_r2)),
            "oed_r_PV_r2_mean": float(np.mean(o_pv_r2)),
        })

    # 2x skull conductivity misspecification (0.33 -> 0.66 S/m)
    misspec_bio = build_species_biophysics("human", conductivity_s_per_m=0.66)
    misspec_head = _build_head_ops(misspec_bio)
    clean_stack = np.concatenate([np.asarray(c["feat_joint"], dtype=np.float64) for c in gt_s_conds], axis=0)
    clean_base = np.asarray(gt_s["feat_joint"], dtype=np.float64)
    inv_sk_p = invert_meg_eeg_to_spiking(clean_base, drv_s, misspec_head, misspec_bio, dt_ms=dt_ms, n_iter=35)
    inv_sk_o = invert_meg_eeg_perturbation_oed(
        clean_stack, drv_s, misspec_head, misspec_bio, protocol, dt_ms=dt_ms, n_iter=35
    )
    skull_stress = {
        "true_conductivity_s_per_m": 0.33,
        "assumed_conductivity_s_per_m": 0.66,
        "theta_true": [float(x) for x in th_s],
        "passive_theta_hat": [float(x) for x in inv_sk_p["theta_hat"]],
        "passive_theta_mean_rel_err": float(np.mean(np.abs(inv_sk_p["theta_hat"] - th_s) / th_s)),
        "oed_theta_hat": [float(x) for x in inv_sk_o["theta_hat"]],
        "oed_theta_mean_rel_err": float(np.mean(np.abs(inv_sk_o["theta_hat"] - th_s) / th_s)),
        "oed_r_E_r2": _corr_r2_rmse(inv_sk_o["r_e_hat"], np.asarray(gt_s["r_e"]))["r2"],
        "oed_r_PV_r2": _corr_r2_rmse(inv_sk_o["r_pv_hat"], np.asarray(gt_s["r_pv"]))["r2"],
    }

    # Non-inverse-crime structural tau mismatch (true tau_scale_nmda_sst=1.4, assumed 1.0)
    gt_mm_conds = [
        forward_laminar_observables(
            th_sj, drv_sj, hum_head, hum_bio, dt_ms=dt_ms, pharm=p, tau_scale_nmda_sst=1.4
        )
        for p in protocol
    ]
    gt_mm_base = gt_mm_conds[0]
    mm_stack = np.concatenate([np.asarray(c["feat_joint"], dtype=np.float64) for c in gt_mm_conds], axis=0)
    inv_mm_p = invert_meg_eeg_to_spiking(
        np.asarray(gt_mm_base["feat_joint"], dtype=np.float64), drv_s, hum_head, hum_bio, dt_ms=dt_ms, n_iter=35
    )
    inv_mm_o = invert_meg_eeg_perturbation_oed(
        mm_stack, drv_s, hum_head, hum_bio, protocol, dt_ms=dt_ms, n_iter=35
    )
    tau_mismatch_stress = {
        "true_tau_scale_nmda_sst": 1.4,
        "assumed_tau_scale_nmda_sst": 1.0,
        "theta_true": [float(x) for x in th_s],
        "passive_theta_hat": [float(x) for x in inv_mm_p["theta_hat"]],
        "passive_theta_mean_rel_err": float(np.mean(np.abs(inv_mm_p["theta_hat"] - th_s) / th_s)),
        "passive_r_E_r2": _corr_r2_rmse(inv_mm_p["r_e_hat"], np.asarray(gt_mm_base["r_e"]))["r2"],
        "passive_r_PV_r2": _corr_r2_rmse(inv_mm_p["r_pv_hat"], np.asarray(gt_mm_base["r_pv"]))["r2"],
        "passive_r_SST_r2": _corr_r2_rmse(inv_mm_p["r_sst_hat"], np.asarray(gt_mm_base["r_sst"]))["r2"],
        "oed_theta_hat": [float(x) for x in inv_mm_o["theta_hat"]],
        "oed_theta_mean_rel_err": float(np.mean(np.abs(inv_mm_o["theta_hat"] - th_s) / th_s)),
        "oed_r_E_r2": _corr_r2_rmse(inv_mm_o["r_e_hat"], np.asarray(gt_mm_base["r_e"]))["r2"],
        "oed_r_PV_r2": _corr_r2_rmse(inv_mm_o["r_pv_hat"], np.asarray(gt_mm_base["r_pv"]))["r2"],
        "oed_r_SST_r2": _corr_r2_rmse(inv_mm_o["r_sst_hat"], np.asarray(gt_mm_base["r_sst"]))["r2"],
    }

    return {
        "schema": "jaxfne_integrated_inverse_meg_spiking_v2",
        "spec": "docs/programme/SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md",
        "supersedes_sealed_v1": "results/integrated_city/integrated_inverse_meg_spiking_v1.json",
        "v1_bug_disclosure": (
            "District 5 v1 silently ran with frac_e=frac_pv=frac_sst=0.0 because "
            "jomission/integrated/jdna_species.py:_count_cell_types read nonexistent "
            "layer.cell_type_fractions instead of layer.neuron_types. Fixed in v2 using "
            "exact largest-remainder allocation from layer.neuron_types; sealed v1 preserved verbatim."
        ),
        "inverse_meg_dev_seeds_8": seeds,
        "inverse_meg_locked_seeds_8": list(INVERSE_MEG_LOCKED_8),
        "empirical_omission_data_accessed": False,
        "empirical_human_or_macaque_data_accessed": False,
        "snr_db_default": float(snr_db_default),
        "elapsed_s": float(time.perf_counter() - t0),
        "human_jdna_fractions": {
            "E": hum_bio.frac_e,
            "PV": hum_bio.frac_pv,
            "SST": hum_bio.frac_sst,
            "VIP": hum_bio.frac_vip,
            "l23_share": hum_bio.l23_share,
        },
        "macaque_jdna_fractions": {
            "E": mac_bio.frac_e,
            "PV": mac_bio.frac_pv,
            "SST": mac_bio.frac_sst,
            "VIP": mac_bio.frac_vip,
            "l23_share": mac_bio.l23_share,
        },
        "zero_dose_identity_max_abs_delta": zero_dose_delta,
        "single_unit_permutation_proof": perm_proof,
        "modal_identifiability_fim": fim_report,
        "modal_identifiability_radial_only": fim_radial,
        "perturbation_oed_fim": oed_fim_report,
        "domains": domain_results,
        "failure_mode_stress": {
            "snr_sweep_sensory": snr_stress,
            "skull_conductivity_2x_misspecification": skull_stress,
            "structural_tau_mismatch_1p4x": tau_mismatch_stress,
        },
    }
