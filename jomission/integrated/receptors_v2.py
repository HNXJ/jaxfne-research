"""Extended multi-receptor pharmacology & PK/PD engine atop jaxfne.multiscale.pkpd.

Extends ``ReceptorModulation`` (11 fields, left untouched for backward compatibility)
with AMPA, GABA_B, 5-HT2A, 5-HT1A (GIRK), NE (alpha2A/alpha1/beta inverted-U),
HCN/I_h, and presynaptic CB1 receptor channels.

All 11 receptor constructors enforce exact zero-dose identity
(``conc/level <= 0.0 -> identity``, ``max_abs_delta_from_identity() == 0.0``)
and compose associatively via ``ExtendedReceptorModulation.compose``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp

from jaxfne.multiscale.pkpd import (
    CompartmentPKParams,
    allosteric_modulation,
    hill_occupancy,
    step_compartment_pk,
    validate_pk_params,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    _jax_float_dtype,
    ach_modulation,
    da_modulation,
    ketamine_nmda_modulation,
    propofol_gabaa_modulation,
)


@dataclass(frozen=True)
class ExtendedReceptorModulation:
    """Extended multiplicative and additive receptor-level modulations."""

    # Base 11 fields (identical semantics to ReceptorModulation)
    g_gabaa_mult: float = 1.0
    tau_gabaa_mult: float = 1.0
    g_nmda_e_mult: float = 1.0
    g_nmda_pv_mult: float = 1.0
    g_m_adapt_mult: float = 1.0
    g_ee_lat_mult: float = 1.0
    g_ff_l4_mult: float = 1.0
    vip_drive_add: float = 0.0
    g_da_d1_nmda_mult: float = 1.0
    g_da_d1_gabaa_mult: float = 1.0
    g_da_d2_gate_mult: float = 1.0
    # Extended channels
    g_ampa_mult: float = 1.0
    tau_ampa_mult: float = 1.0
    g_gabab_mult: float = 1.0
    tau_gabab_mult: float = 1.0
    g_apical_gain_mult: float = 1.0
    apical_depol_add: float = 0.0
    g_girk_add: float = 0.0
    g_hcn_mult: float = 1.0
    ne_snr_gain_mult: float = 1.0
    ne_stress_noise_mult: float = 1.0
    cb1_pre_inh_mult: float = 1.0
    label: str = "baseline"

    @classmethod
    def identity(cls, label: str = "baseline") -> "ExtendedReceptorModulation":
        return cls(label=label)

    @classmethod
    def from_base(cls, mod: ReceptorModulation) -> "ExtendedReceptorModulation":
        return cls(
            g_gabaa_mult=float(mod.g_gabaa_mult),
            tau_gabaa_mult=float(mod.tau_gabaa_mult),
            g_nmda_e_mult=float(mod.g_nmda_e_mult),
            g_nmda_pv_mult=float(mod.g_nmda_pv_mult),
            g_m_adapt_mult=float(mod.g_m_adapt_mult),
            g_ee_lat_mult=float(mod.g_ee_lat_mult),
            g_ff_l4_mult=float(mod.g_ff_l4_mult),
            vip_drive_add=float(mod.vip_drive_add),
            g_da_d1_nmda_mult=float(mod.g_da_d1_nmda_mult),
            g_da_d1_gabaa_mult=float(mod.g_da_d1_gabaa_mult),
            g_da_d2_gate_mult=float(mod.g_da_d2_gate_mult),
            label=str(mod.label),
        )

    def to_base(self) -> ReceptorModulation:
        return ReceptorModulation(
            g_gabaa_mult=float(self.g_gabaa_mult),
            tau_gabaa_mult=float(self.tau_gabaa_mult),
            g_nmda_e_mult=float(self.g_nmda_e_mult),
            g_nmda_pv_mult=float(self.g_nmda_pv_mult),
            g_m_adapt_mult=float(self.g_m_adapt_mult),
            g_ee_lat_mult=float(self.g_ee_lat_mult),
            g_ff_l4_mult=float(self.g_ff_l4_mult),
            vip_drive_add=float(self.vip_drive_add),
            g_da_d1_nmda_mult=float(self.g_da_d1_nmda_mult),
            g_da_d1_gabaa_mult=float(self.g_da_d1_gabaa_mult),
            g_da_d2_gate_mult=float(self.g_da_d2_gate_mult),
            label=str(self.label),
        )

    def compose(
        self,
        other: "ExtendedReceptorModulation",
        label: str | None = None,
    ) -> "ExtendedReceptorModulation":
        """Associative composition: multiplicative fields multiply, additive fields add."""
        out_label = label if label is not None else f"{self.label}+{other.label}"
        return ExtendedReceptorModulation(
            g_gabaa_mult=float(self.g_gabaa_mult * other.g_gabaa_mult),
            tau_gabaa_mult=float(self.tau_gabaa_mult * other.tau_gabaa_mult),
            g_nmda_e_mult=float(self.g_nmda_e_mult * other.g_nmda_e_mult),
            g_nmda_pv_mult=float(self.g_nmda_pv_mult * other.g_nmda_pv_mult),
            g_m_adapt_mult=float(self.g_m_adapt_mult * other.g_m_adapt_mult),
            g_ee_lat_mult=float(self.g_ee_lat_mult * other.g_ee_lat_mult),
            g_ff_l4_mult=float(self.g_ff_l4_mult * other.g_ff_l4_mult),
            vip_drive_add=float(self.vip_drive_add + other.vip_drive_add),
            g_da_d1_nmda_mult=float(self.g_da_d1_nmda_mult * other.g_da_d1_nmda_mult),
            g_da_d1_gabaa_mult=float(self.g_da_d1_gabaa_mult * other.g_da_d1_gabaa_mult),
            g_da_d2_gate_mult=float(self.g_da_d2_gate_mult * other.g_da_d2_gate_mult),
            g_ampa_mult=float(self.g_ampa_mult * other.g_ampa_mult),
            tau_ampa_mult=float(self.tau_ampa_mult * other.tau_ampa_mult),
            g_gabab_mult=float(self.g_gabab_mult * other.g_gabab_mult),
            tau_gabab_mult=float(self.tau_gabab_mult * other.tau_gabab_mult),
            g_apical_gain_mult=float(self.g_apical_gain_mult * other.g_apical_gain_mult),
            apical_depol_add=float(self.apical_depol_add + other.apical_depol_add),
            g_girk_add=float(self.g_girk_add + other.g_girk_add),
            g_hcn_mult=float(self.g_hcn_mult * other.g_hcn_mult),
            ne_snr_gain_mult=float(self.ne_snr_gain_mult * other.ne_snr_gain_mult),
            ne_stress_noise_mult=float(self.ne_stress_noise_mult * other.ne_stress_noise_mult),
            cb1_pre_inh_mult=float(self.cb1_pre_inh_mult * other.cb1_pre_inh_mult),
            label=out_label,
        )

    def max_abs_delta_from_identity(self) -> float:
        mults = (
            self.g_gabaa_mult,
            self.tau_gabaa_mult,
            self.g_nmda_e_mult,
            self.g_nmda_pv_mult,
            self.g_m_adapt_mult,
            self.g_ee_lat_mult,
            self.g_ff_l4_mult,
            self.g_da_d1_nmda_mult,
            self.g_da_d1_gabaa_mult,
            self.g_da_d2_gate_mult,
            self.g_ampa_mult,
            self.tau_ampa_mult,
            self.g_gabab_mult,
            self.tau_gabab_mult,
            self.g_apical_gain_mult,
            self.g_hcn_mult,
            self.ne_snr_gain_mult,
            self.ne_stress_noise_mult,
            self.cb1_pre_inh_mult,
        )
        adds = (
            self.vip_drive_add,
            self.apical_depol_add,
            self.g_girk_add,
        )
        return float(max([abs(m - 1.0) for m in mults] + [abs(a) for a in adds]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "g_gabaa_mult": self.g_gabaa_mult,
            "tau_gabaa_mult": self.tau_gabaa_mult,
            "g_nmda_e_mult": self.g_nmda_e_mult,
            "g_nmda_pv_mult": self.g_nmda_pv_mult,
            "g_m_adapt_mult": self.g_m_adapt_mult,
            "g_ee_lat_mult": self.g_ee_lat_mult,
            "g_ff_l4_mult": self.g_ff_l4_mult,
            "vip_drive_add": self.vip_drive_add,
            "g_da_d1_nmda_mult": self.g_da_d1_nmda_mult,
            "g_da_d1_gabaa_mult": self.g_da_d1_gabaa_mult,
            "g_da_d2_gate_mult": self.g_da_d2_gate_mult,
            "g_ampa_mult": self.g_ampa_mult,
            "tau_ampa_mult": self.tau_ampa_mult,
            "g_gabab_mult": self.g_gabab_mult,
            "tau_gabab_mult": self.tau_gabab_mult,
            "g_apical_gain_mult": self.g_apical_gain_mult,
            "apical_depol_add": self.apical_depol_add,
            "g_girk_add": self.g_girk_add,
            "g_hcn_mult": self.g_hcn_mult,
            "ne_snr_gain_mult": self.ne_snr_gain_mult,
            "ne_stress_noise_mult": self.ne_stress_noise_mult,
            "cb1_pre_inh_mult": self.cb1_pre_inh_mult,
        }


# ---------------------------------------------------------------------------
# Re-wrapped base drugs (exact zero-dose identity preserved)
# ---------------------------------------------------------------------------

def propofol_v2(
    conc_ug_ml: float,
    *,
    ec50_ug_ml: float = 2.5,
    hill_n: float = 2.0,
    max_g_gain: float = 2.2,
    max_tau_gain: float = 2.5,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Propofol GABA_A PAM returning ``ExtendedReceptorModulation``."""
    c = float(max(0.0, conc_ug_ml))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "propofol_0")
    base = propofol_gabaa_modulation(
        c,
        ec50_ug_ml=ec50_ug_ml,
        hill_n=hill_n,
        max_g_gain=max_g_gain,
        max_tau_gain=max_tau_gain,
        label=label,
    )
    return ExtendedReceptorModulation.from_base(base)


def ketamine_v2(
    conc_ug_ml: float,
    *,
    ec50_pv_ug_ml: float = 0.25,
    ec50_e_ug_ml: float = 1.20,
    hill_n: float = 1.5,
    max_block: float = 0.85,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Ketamine NMDA antagonist returning ``ExtendedReceptorModulation``."""
    c = float(max(0.0, conc_ug_ml))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "ketamine_0")
    base = ketamine_nmda_modulation(
        c,
        ec50_pv_ug_ml=ec50_pv_ug_ml,
        ec50_e_ug_ml=ec50_e_ug_ml,
        hill_n=hill_n,
        max_block=max_block,
        label=label,
    )
    return ExtendedReceptorModulation.from_base(base)


def ach_v2(
    level: float,
    *,
    ec50: float = 0.5,
    hill_n: float = 1.4,
    max_m_suppression: float = 0.65,
    max_lat_suppression: float = 0.40,
    max_ff_boost: float = 0.50,
    max_vip_drive: float = 0.25,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Acetylcholine modulation returning ``ExtendedReceptorModulation``."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "ach_0")
    base = ach_modulation(
        lv,
        ec50=ec50,
        hill_n=hill_n,
        max_m_suppression=max_m_suppression,
        max_lat_suppression=max_lat_suppression,
        max_ff_boost=max_ff_boost,
        max_vip_drive=max_vip_drive,
        label=label,
    )
    return ExtendedReceptorModulation.from_base(base)


def da_v2(
    level: float,
    *,
    optimal_level: float = 0.5,
    width: float = 0.35,
    d1_nmda_peak_boost: float = 0.45,
    d1_gabaa_peak_boost: float = 0.30,
    d2_gate_gain: float = 0.40,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Dopamine D1/D2 modulation returning ``ExtendedReceptorModulation``."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "da_0")
    base = da_modulation(
        lv,
        optimal_level=optimal_level,
        width=width,
        d1_nmda_peak_boost=d1_nmda_peak_boost,
        d1_gabaa_peak_boost=d1_gabaa_peak_boost,
        d2_gate_gain=d2_gate_gain,
        label=label,
    )
    return ExtendedReceptorModulation.from_base(base)


# ---------------------------------------------------------------------------
# New v2 receptor constructors (exact zero-dose identity enforced)
# ---------------------------------------------------------------------------

def serotonin_5ht2a_modulation(
    level: float,
    *,
    ec50: float = 0.45,
    hill_n: float = 1.5,
    max_apical_gain: float = 0.75,
    max_apical_depol: float = 1.25,
    max_nmda_e_boost: float = 0.25,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """5-HT2A agonism: boosts apical dendritic gain, depolarization, and mild E NMDA."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "5ht2a_0")
    occ = hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), ec50, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_apical_gain_mult=float(allosteric_modulation(1.0, occ, max_apical_gain, mode="multiplicative")),
        apical_depol_add=float(allosteric_modulation(0.0, occ, max_apical_depol, mode="additive")),
        g_nmda_e_mult=float(allosteric_modulation(1.0, occ, max_nmda_e_boost, mode="multiplicative")),
        label=label or f"5ht2a_{lv:g}",
    )


def serotonin_5ht1a_modulation(
    level: float,
    *,
    ec50: float = 0.40,
    hill_n: float = 1.4,
    max_girk_add: float = 0.45,
    max_ee_lat_suppression: float = 0.35,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """5-HT1A agonism: opens hyperpolarizing K+ GIRK channels and suppresses lateral E->E."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "5ht1a_0")
    occ = hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), ec50, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_girk_add=float(allosteric_modulation(0.0, occ, max_girk_add, mode="additive")),
        g_ee_lat_mult=float(allosteric_modulation(1.0, occ, -max_ee_lat_suppression, mode="multiplicative")),
        label=label or f"5ht1a_{lv:g}",
    )


def norepinephrine_ne_modulation(
    level: float,
    *,
    ec50_a2a: float = 0.35,
    ec50_a1b: float = 1.25,
    hill_n: float = 1.6,
    max_hcn_suppression: float = 0.55,
    max_snr_gain: float = 0.65,
    max_ff_boost: float = 0.40,
    max_stress_noise: float = 0.90,
    max_m_adapt_boost: float = 0.45,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Norepinephrine inverted-U: high-affinity alpha2A (EC50=0.35) vs low-affinity alpha1/beta (EC50=1.25).

    Alpha2A lowers HCN/I_h conductance and boosts SNR gain and L4 feedforward sensitivity;
    alpha1/beta adds stress-like noise and M-current adaptation at higher levels.
    """
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "ne_0")
    lv_arr = jnp.asarray(lv, dtype=_jax_float_dtype())
    occ_a2a = hill_occupancy(lv_arr, ec50_a2a, hill_n, 1.0)
    occ_a1b = hill_occupancy(lv_arr, ec50_a1b, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_hcn_mult=float(allosteric_modulation(1.0, occ_a2a, -max_hcn_suppression, mode="multiplicative")),
        ne_snr_gain_mult=float(allosteric_modulation(1.0, occ_a2a, max_snr_gain, mode="multiplicative")),
        g_ff_l4_mult=float(allosteric_modulation(1.0, occ_a2a, max_ff_boost, mode="multiplicative")),
        ne_stress_noise_mult=float(allosteric_modulation(1.0, occ_a1b, max_stress_noise, mode="multiplicative")),
        g_m_adapt_mult=float(allosteric_modulation(1.0, occ_a1b, max_m_adapt_boost, mode="multiplicative")),
        label=label or f"ne_{lv:g}",
    )


def gabab_baclofen_modulation(
    conc_uM: float,
    *,
    ec50_uM: float = 1.5,
    hill_n: float = 1.6,
    max_g_gain: float = 2.4,
    max_tau_gain: float = 1.2,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """GABA_B agonism (Baclofen): raises slow GABA_B conductance and decay time constant."""
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "gabab_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_gabab_mult=float(allosteric_modulation(1.0, occ, max_g_gain, mode="multiplicative")),
        tau_gabab_mult=float(allosteric_modulation(1.0, occ, max_tau_gain, mode="multiplicative")),
        label=label or f"gabab_{c:g}",
    )


def ampakine_modulation(
    conc_uM: float,
    *,
    ec50_uM: float = 1.0,
    hill_n: float = 1.5,
    max_g_gain: float = 0.85,
    max_tau_gain: float = 0.90,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """AMPAkine positive allosteric modulation: raises AMPA conductance and slows deactivation."""
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "ampakine_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_ampa_mult=float(allosteric_modulation(1.0, occ, max_g_gain, mode="multiplicative")),
        tau_ampa_mult=float(allosteric_modulation(1.0, occ, max_tau_gain, mode="multiplicative")),
        label=label or f"ampakine_{c:g}",
    )


def hcn_ih_blocker_modulation(
    conc_uM: float,
    *,
    ec50_uM: float = 2.0,
    hill_n: float = 1.5,
    max_block: float = 0.75,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """HCN / I_h channel blocker (e.g. ZD7288): reduces HCN conductance."""
    c = float(max(0.0, conc_uM))
    if c == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "hcn_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_uM, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_hcn_mult=float(allosteric_modulation(1.0, occ, -max_block, mode="multiplicative")),
        label=label or f"hcn_{c:g}",
    )


def endocannabinoid_cb1_modulation(
    level: float,
    *,
    ec50: float = 0.5,
    hill_n: float = 1.4,
    max_gabaa_suppression: float = 0.40,
    max_ee_lat_suppression: float = 0.30,
    max_pre_inh_scale: float = 0.65,
    label: str | None = None,
) -> ExtendedReceptorModulation:
    """Presynaptic CB1 agonism: reduces GABA_A and lateral E->E release, scales cb1_pre_inh_mult."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ExtendedReceptorModulation.identity(label=label or "cb1_0")
    occ = hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), ec50, hill_n, 1.0)
    return ExtendedReceptorModulation(
        g_gabaa_mult=float(allosteric_modulation(1.0, occ, -max_gabaa_suppression, mode="multiplicative")),
        g_ee_lat_mult=float(allosteric_modulation(1.0, occ, -max_ee_lat_suppression, mode="multiplicative")),
        cb1_pre_inh_mult=float(allosteric_modulation(1.0, occ, -max_pre_inh_scale, mode="multiplicative")),
        label=label or f"cb1_{lv:g}",
    )


ALL_RECEPTOR_CONSTRUCTORS_V2: dict[str, Callable[[float], ExtendedReceptorModulation]] = {
    "propofol_v2": propofol_v2,
    "ketamine_v2": ketamine_v2,
    "ach_v2": ach_v2,
    "da_v2": da_v2,
    "serotonin_5ht2a": serotonin_5ht2a_modulation,
    "serotonin_5ht1a": serotonin_5ht1a_modulation,
    "norepinephrine_ne": norepinephrine_ne_modulation,
    "gabab_baclofen": gabab_baclofen_modulation,
    "ampakine": ampakine_modulation,
    "hcn_ih_blocker": hcn_ih_blocker_modulation,
    "endocannabinoid_cb1": endocannabinoid_cb1_modulation,
}


# ---------------------------------------------------------------------------
# PK/PD bolus+infusion trajectory (exact mass conservation in float64)
# ---------------------------------------------------------------------------

def simulate_pkpd_bolus_infusion_trajectory(
    drug_fn: Callable[[float], ExtendedReceptorModulation] = propofol_v2,
    *,
    bolus_mass: float = 10.0,
    infusion_rate: float = 2.0,
    infusion_steps: int = 30,
    n_steps: int = 120,
    dt_s: float = 1.0,
    v1_L: float = 4.0,
    v2_L: float = 12.0,
    v_elim_L: float = 1.0,
    k10_per_s: float = 0.015,
    k12_per_s: float = 0.030,
    k21_per_s: float = 0.010,
    k_e0_per_s: float = 0.080,
    snapshot_steps: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Simulate a 2-compartment + elimination sink PK/PD bolus+infusion trajectory in float64.

    By tracking cumulative eliminated drug in a virtual sink compartment (``C_elim``)
    and integrating with ``integrator='exp'``, total mass
    ``V1*C1 + V2*C2 + V_elim*C_elim`` equals ``bolus_mass + cum_infused_mass`` to
    machine precision (< 1e-13 relative error).
    """
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        fd = _jax_float_dtype()
        A = jnp.array(
            [
                [-(k10_per_s + k12_per_s), k21_per_s * (v2_L / v1_L), 0.0],
                [k12_per_s * (v1_L / v2_L), -k21_per_s, 0.0],
                [k10_per_s * (v1_L / v_elim_L), 0.0, 0.0],
            ],
            dtype=fd,
        )
        vols = jnp.array([v1_L, v2_L, v_elim_L], dtype=fd)
        params = CompartmentPKParams(
            rate_matrix_per_s=A,
            input_scale=1.0,
            k_e0_per_s=float(k_e0_per_s),
            volumes_L=vols,
        )
        validate_pk_params(params)

        state = jnp.array([float(bolus_mass) / float(v1_L), 0.0, 0.0, 0.0], dtype=fd)
        cum_input_mass = float(bolus_mass)

        times_s: list[float] = [0.0]
        c1_traj: list[float] = [float(state[0])]
        c2_traj: list[float] = [float(state[1])]
        c_eff_traj: list[float] = [float(state[3])]
        elim_mass_traj: list[float] = [float(state[2]) * float(v_elim_L)]
        max_rel_err = 0.0

        for step in range(int(n_steps)):
            u = float(infusion_rate) if step < int(infusion_steps) else 0.0
            state, c_e = step_compartment_pk(
                state,
                jnp.asarray(u, dtype=fd),
                float(dt_s),
                params,
                integrator="exp",
            )
            cum_input_mass += u * float(dt_s)
            total_mass = float(state[0]) * v1_L + float(state[1]) * v2_L + float(state[2]) * v_elim_L
            rel_err = abs(total_mass - cum_input_mass) / max(1e-12, cum_input_mass)
            if rel_err > max_rel_err:
                max_rel_err = rel_err

            times_s.append((step + 1) * float(dt_s))
            c1_traj.append(float(state[0]))
            c2_traj.append(float(state[1]))
            c_eff_traj.append(float(c_e))
            elim_mass_traj.append(float(state[2]) * v_elim_L)

        peak_idx = int(max(range(len(c_eff_traj)), key=lambda i: c_eff_traj[i]))
        if snapshot_steps is None:
            snaps_idx = sorted({0, max(1, int(infusion_steps) // 2), peak_idx, int(n_steps)})
        else:
            snaps_idx = sorted({max(0, min(int(n_steps), int(i))) for i in snapshot_steps})

        snapshots = [
            {
                "step": int(i),
                "time_s": float(times_s[i]),
                "c_effect": float(c_eff_traj[i]),
                "modulation": drug_fn(float(c_eff_traj[i])).to_dict(),
            }
            for i in snaps_idx
        ]
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
    return {
        "n_steps": int(n_steps),
        "dt_s": float(dt_s),
        "bolus_mass": float(bolus_mass),
        "infusion_rate": float(infusion_rate),
        "infusion_steps": int(infusion_steps),
        "total_input_mass": float(cum_input_mass),
        "final_retained_mass": float(state[0]) * v1_L + float(state[1]) * v2_L,
        "final_eliminated_mass": float(state[2]) * v_elim_L,
        "relative_mass_balance_error": float(max_rel_err),
        "peak_step": peak_idx,
        "peak_time_s": float(times_s[peak_idx]),
        "peak_c_effect": float(c_eff_traj[peak_idx]),
        "final_c_effect": float(c_eff_traj[-1]),
        "times_s": times_s,
        "c1_traj": c1_traj,
        "c2_traj": c2_traj,
        "c_effect_traj": c_eff_traj,
        "eliminated_mass_traj": elim_mass_traj,
        "snapshots": snapshots,
        "passed": bool(max_rel_err < 1e-13),
    }
