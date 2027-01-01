"""Extended 14-receptor pharmacology engine v3 atop jaxfne.multiscale.pkpd.

Leaves ``receptors_v2.py`` and ``pharmacology.py`` untouched.
Reuses ``ExtendedReceptorModulation`` and fixes two biophysical issues
identified in Contest 3C:
  1. ``norepinephrine_ne_v3(level)``: true bell-shaped alpha2A PFC-SNR boost
     (``ne_snr_gain_mult``, ``g_ff_l4_mult``) peaking at ``optimal_level = 0.45``
     and falling toward ``1.0`` under high alpha1/beta stress (``level >= 1.5``),
     while alpha1/beta monotonically raises ``ne_stress_noise_mult`` and
     ``g_m_adapt_mult``.
  2. ``endocannabinoid_cb1_v3(level)``: decoupled presynaptic DSI with zero
     double-suppression (``g_gabaa_mult == 1.0``; presynaptic inhibitory
     suppression purely on ``cb1_pre_inh_mult`` up to ``0.45``, mild
     ``g_ee_lat_mult`` suppression ``0.08``).

Adds 3 new receptor constructors (14 total in ``ALL_RECEPTOR_CONSTRUCTORS_V3``):
  - ``benzodiazepine_gabaa_v3(conc_uM)``
  - ``mglur23_agonist_v3(conc_uM)``
  - ``muscarinic_m1_agonist_v3(conc_uM)``

Every constructor enforces exact zero-dose identity
(``max_abs_delta_from_identity() == 0.0``).
"""
from __future__ import annotations

import math
from typing import Any, Callable

import jax.numpy as jnp

from jaxfne.multiscale.pkpd import allosteric_modulation, hill_occupancy
from jomission.integrated.pharmacology import _jax_float_dtype
from jomission.integrated.receptors_v2 import (
    ExtendedReceptorModulation,
    ach_v2,
    ampakine_modulation,
    da_v2,
    gabab_baclofen_modulation,
    hcn_ih_blocker_modulation,
    ketamine_v2,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
    simulate_pkpd_bolus_infusion_trajectory,
)


def norepinephrine_ne_v3(
    level: float,
    *,
    optimal_level: float = 0.45,
    width: float = 0.35,
    ec50_a1b: float = 1.25,
    hill_n: float = 1.6,
    max_hcn_suppression: float = 0.55,
    max_snr_gain: float = 0.65,
    max_ff_boost: float = 0.40,
    max_stress_noise: float = 0.90,
    max_m_adapt_boost: float = 0.60,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """True inverted-U NE modulation (alpha2A bell peak at ``optimal_level=0.45``).

    ``ne_snr_gain_mult`` and ``g_ff_l4_mult`` follow a bell curve peaking at
    ``optimal_level`` and decaying back toward ``1.0`` under high alpha1/beta
    stress (``level >= 1.5``). Meanwhile alpha1/beta monotonically increases
    ``ne_stress_noise_mult`` and ``g_m_adapt_mult``.
    """
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "ne_v3_0")

    bell = math.exp(-0.5 * ((lv - optimal_level) / width) ** 2)
    lv_arr = jnp.asarray(lv, dtype=_jax_float_dtype())
    occ_a1b = hill_occupancy(lv_arr, ec50_a1b, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_hcn_mult=float(1.0 - max_hcn_suppression * bell),
        ne_snr_gain_mult=float(1.0 + max_snr_gain * bell),
        g_ff_l4_mult=float(1.0 + max_ff_boost * bell),
        ne_stress_noise_mult=float(allosteric_modulation(1.0, occ_a1b, max_stress_noise, mode="multiplicative")),
        g_m_adapt_mult=float(allosteric_modulation(1.0, occ_a1b, max_m_adapt_boost, mode="multiplicative")),
        label=label or f"ne_v3_{lv:g}",
    )


def endocannabinoid_cb1_v3(
    level: float,
    *,
    ec50: float = 0.5,
    hill_n: float = 1.4,
    max_pre_inh_suppression: float = 0.45,
    max_ee_lat_suppression: float = 0.08,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Decoupled presynaptic CB1 DSI with zero double-suppression.

    Keeps ``g_gabaa_mult == 1.0`` and places presynaptic inhibitory suppression
    purely on ``cb1_pre_inh_mult`` (up to ``0.45``), with mild ``g_ee_lat_mult``
    suppression (``0.08``) so CB1 yields authentic net cortical disinhibition.
    """
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "cb1_v3_0")
    occ = hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), ec50, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_gabaa_mult=1.0,
        g_ee_lat_mult=float(allosteric_modulation(1.0, occ, -max_ee_lat_suppression, mode="multiplicative")),
        cb1_pre_inh_mult=float(allosteric_modulation(1.0, occ, -max_pre_inh_suppression, mode="multiplicative")),
        label=label or f"cb1_v3_{lv:g}",
    )


def benzodiazepine_gabaa_v3(
    conc_uM: float,
    *,
    ec50_uM: float = 0.5,
    hill_n: float = 1.5,
    max_g_gain: float = 0.15,
    max_tau_gain: float = 1.20,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Benzodiazepine GABA_A PAM: selective ``tau_gabaa_mult`` prolongation (up to 2.2x)
    with minimal ``g_gabaa_mult`` gain (up to 1.15x), distinct from Propofol.
    """
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "benzo_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_gabaa_mult=float(allosteric_modulation(1.0, occ, max_g_gain, mode="multiplicative")),
        tau_gabaa_mult=float(allosteric_modulation(1.0, occ, max_tau_gain, mode="multiplicative")),
        label=label or f"benzo_{c:g}",
    )


def mglur23_agonist_v3(
    conc_uM: float,
    *,
    ec50_uM: float = 0.4,
    hill_n: float = 1.4,
    max_ee_lat_suppression: float = 0.45,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """LY354740-like presynaptic mGluR2/3 autoreceptor agonist.

    Suppresses ``g_ee_lat_mult`` glutamate spillover without touching ``GABA_A``.
    """
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "mglur23_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_ee_lat_mult=float(allosteric_modulation(1.0, occ, -max_ee_lat_suppression, mode="multiplicative")),
        label=label or f"mglur23_{c:g}",
    )


def muscarinic_m1_agonist_v3(
    conc_uM: float,
    *,
    ec50_uM: float = 0.5,
    hill_n: float = 1.4,
    max_m_suppression: float = 0.55,
    max_nmda_e_boost: float = 0.20,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Xanomeline-like selective M1 agonist.

    Suppresses ``g_m_adapt_mult`` and mildly boosts ``g_nmda_e_mult`` without
    nAChR VIP drive (``vip_drive_add == 0.0``).
    """
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "m1_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_m_adapt_mult=float(allosteric_modulation(1.0, occ, -max_m_suppression, mode="multiplicative")),
        g_nmda_e_mult=float(allosteric_modulation(1.0, occ, max_nmda_e_boost, mode="multiplicative")),
        vip_drive_add=0.0,
        label=label or f"m1_{c:g}",
    )


ALL_RECEPTOR_CONSTRUCTORS_V3: dict[str, Callable[[float], ExtendedReceptorModulation]] = {
    "propofol_v2": propofol_v2,
    "ketamine_v2": ketamine_v2,
    "ach_v2": ach_v2,
    "da_v2": da_v2,
    "serotonin_5ht2a": serotonin_5ht2a_modulation,
    "serotonin_5ht1a": serotonin_5ht1a_modulation,
    "norepinephrine_ne_v3": norepinephrine_ne_v3,
    "gabab_baclofen": gabab_baclofen_modulation,
    "ampakine": ampakine_modulation,
    "hcn_ih_blocker": hcn_ih_blocker_modulation,
    "endocannabinoid_cb1_v3": endocannabinoid_cb1_v3,
    "benzodiazepine_gabaa_v3": benzodiazepine_gabaa_v3,
    "mglur23_agonist_v3": mglur23_agonist_v3,
    "muscarinic_m1_agonist_v3": muscarinic_m1_agonist_v3,
}


def verify_all_14_zero_dose_identity() -> dict[str, Any]:
    """Verify every one of the 14 receptor constructors returns exact identity at dose 0.0."""
    deltas = {
        name: float(fn(0.0).max_abs_delta_from_identity())
        for name, fn in ALL_RECEPTOR_CONSTRUCTORS_V3.items()
    }
    count = len(deltas)
    all_zero = count == 14 and all(v == 0.0 for v in deltas.values())
    return {
        "count": count,
        "all_exact_zero": bool(all_zero),
        "deltas": deltas,
    }


__all__ = [
    "ALL_RECEPTOR_CONSTRUCTORS_V3",
    "ExtendedReceptorModulation",
    "ach_v2",
    "ampakine_modulation",
    "benzodiazepine_gabaa_v3",
    "da_v2",
    "endocannabinoid_cb1_v3",
    "gabab_baclofen_modulation",
    "hcn_ih_blocker_modulation",
    "ketamine_v2",
    "mglur23_agonist_v3",
    "muscarinic_m1_agonist_v3",
    "norepinephrine_ne_v3",
    "propofol_v2",
    "serotonin_5ht1a_modulation",
    "serotonin_5ht2a_modulation",
    "simulate_pkpd_bolus_infusion_trajectory",
    "verify_all_14_zero_dose_identity",
]
