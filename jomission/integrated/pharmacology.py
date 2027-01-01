"""District 1: Composable receptor pharmacology & PK/PD engine atop jaxfne.multiscale.pkpd.

Covers:
  - Propofol (GABA_A conductance & decay prolongation)
  - Ketamine (NMDA antagonism with lower EC50 on PV interneurons than E cells)
  - Acetylcholine (mAChR M-current + lateral E->E suppression; nAChR L4 FF + VIP disinhibition)
  - Dopamine (D1 inverted-U NMDA/GABA_A stabilization; D2 flexible gating)

Every constructor satisfies exact zero-dose identity (conc/level == 0 -> all multipliers == 1.0,
all additive drives == 0.0) and composes associatively via ``ReceptorModulation.compose``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.multiscale.pkpd import (
    CompartmentPKParams,
    allosteric_modulation,
    hill_occupancy,
    step_compartment_pk,
    validate_pk_params,
)


def _jax_float_dtype() -> jnp.dtype:
    """Return float64 when jax_enable_x64 is active, else float32."""
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


@dataclass(frozen=True)
class ReceptorModulation:
    """Multiplicative and additive receptor-level modulations applied to a cortical circuit."""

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
    label: str = "baseline"

    @classmethod
    def identity(cls, label: str = "baseline") -> "ReceptorModulation":
        return cls(label=label)

    def compose(self, other: "ReceptorModulation", label: str | None = None) -> "ReceptorModulation":
        """Associative composition of two independent receptor modulations."""
        out_label = label if label is not None else f"{self.label}+{other.label}"
        return ReceptorModulation(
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
        )
        return float(max([abs(m - 1.0) for m in mults] + [abs(self.vip_drive_add)]))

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
        }


def propofol_gabaa_modulation(
    conc_ug_ml: float,
    *,
    ec50_ug_ml: float = 2.5,
    hill_n: float = 2.0,
    max_g_gain: float = 2.2,
    max_tau_gain: float = 2.5,
    label: str | None = None,
) -> ReceptorModulation:
    """Propofol positive allosteric modulation of GABA_A conductance and decay time constant."""
    c = float(max(0.0, conc_ug_ml))
    if c == 0.0:
        return ReceptorModulation.identity(label=label or "propofol_0")
    occ = hill_occupancy(jnp.asarray(c, dtype=_jax_float_dtype()), ec50_ug_ml, hill_n, 1.0)
    g_mult = float(allosteric_modulation(1.0, occ, max_g_gain, mode="multiplicative"))
    tau_mult = float(allosteric_modulation(1.0, occ, max_tau_gain, mode="multiplicative"))
    return ReceptorModulation(
        g_gabaa_mult=g_mult,
        tau_gabaa_mult=tau_mult,
        label=label or f"propofol_{c:g}",
    )


def ketamine_nmda_modulation(
    conc_ug_ml: float,
    *,
    ec50_pv_ug_ml: float = 0.25,
    ec50_e_ug_ml: float = 1.20,
    hill_n: float = 1.5,
    max_block: float = 0.85,
    label: str | None = None,
) -> ReceptorModulation:
    """Ketamine NMDA antagonism with lower EC50 on PV interneurons than E pyramidal cells.

    At subanesthetic concentrations (~0.1-0.4 ug/mL), preferential PV NMDA blockade causes
    net E disinhibition and elevated gamma; at anesthetic concentrations (>= 1.5 ug/mL),
    pyramidal NMDA blockade dominates and suppresses both E activity and gamma.
    """
    c = float(max(0.0, conc_ug_ml))
    if c == 0.0:
        return ReceptorModulation.identity(label=label or "ketamine_0")
    c_arr = jnp.asarray(c, dtype=_jax_float_dtype())
    occ_pv = hill_occupancy(c_arr, ec50_pv_ug_ml, hill_n, 1.0)
    occ_e = hill_occupancy(c_arr, ec50_e_ug_ml, hill_n, 1.0)
    g_pv = float(allosteric_modulation(1.0, occ_pv, -max_block, mode="multiplicative"))
    g_e = float(allosteric_modulation(1.0, occ_e, -max_block, mode="multiplicative"))
    return ReceptorModulation(
        g_nmda_e_mult=max(0.05, g_e),
        g_nmda_pv_mult=max(0.05, g_pv),
        label=label or f"ketamine_{c:g}",
    )


def ach_modulation(
    level: float,
    *,
    ec50: float = 0.5,
    hill_n: float = 1.4,
    max_m_suppression: float = 0.65,
    max_lat_suppression: float = 0.40,
    max_ff_boost: float = 0.50,
    max_vip_drive: float = 0.25,
    label: str | None = None,
) -> ReceptorModulation:
    """Acetylcholine modulation combining mAChR (M-current/lateral suppression) and nAChR (L4 FF/VIP boost)."""
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ReceptorModulation.identity(label=label or "ach_0")
    occ = hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), ec50, hill_n, 1.0)
    return ReceptorModulation(
        g_m_adapt_mult=float(allosteric_modulation(1.0, occ, -max_m_suppression, mode="multiplicative")),
        g_ee_lat_mult=float(allosteric_modulation(1.0, occ, -max_lat_suppression, mode="multiplicative")),
        g_ff_l4_mult=float(allosteric_modulation(1.0, occ, max_ff_boost, mode="multiplicative")),
        vip_drive_add=float(allosteric_modulation(0.0, occ, max_vip_drive, mode="additive")),
        label=label or f"ach_{lv:g}",
    )


def da_modulation(
    level: float,
    *,
    optimal_level: float = 0.5,
    width: float = 0.35,
    d1_nmda_peak_boost: float = 0.45,
    d1_gabaa_peak_boost: float = 0.30,
    d2_gate_gain: float = 0.40,
    label: str | None = None,
) -> ReceptorModulation:
    """Dopamine D1 (inverted-U NMDA/GABA_A stabilization) and D2 (monotonic gating) modulation.

    Exact zero-dose identity at ``level == 0.0``. Near ``optimal_level`` (default 0.5),
    D1 enhances both persistent NMDA excitation and GABA_A sharpening for distractor-resistant
    working memory; excess dopamine (> 1.0) degrades the D1 stabilization boost.
    """
    lv = float(max(0.0, level))
    if lv == 0.0:
        return ReceptorModulation.identity(label=label or "da_0")
    # Smooth inverted-U anchored at 0 when lv == 0
    raw_bell = float(np.exp(-0.5 * ((lv - optimal_level) / max(1e-6, width)) ** 2))
    zero_bell = float(np.exp(-0.5 * ((0.0 - optimal_level) / max(1e-6, width)) ** 2))
    d1_eff = max(0.0, (raw_bell - zero_bell) / max(1e-6, 1.0 - zero_bell))
    d2_occ = float(hill_occupancy(jnp.asarray(lv, dtype=_jax_float_dtype()), 0.75, 1.5, 1.0))
    return ReceptorModulation(
        g_da_d1_nmda_mult=float(1.0 + d1_nmda_peak_boost * d1_eff),
        g_da_d1_gabaa_mult=float(1.0 + d1_gabaa_peak_boost * d1_eff),
        g_da_d2_gate_mult=float(1.0 + d2_gate_gain * d2_occ),
        label=label or f"da_{lv:g}",
    )


def verify_pk_mass_conservation(
    *,
    dt_s: float = 0.5,
    n_steps: int = 120,
    infusion_steps: int = 20,
    infusion_rate: float = 1.0,
) -> dict[str, Any]:
    """Verify exact 2-compartment PK mass balance using ``jaxfne.multiscale.pkpd``."""
    v1, v2 = 4.0, 12.0
    k10 = 0.015
    k12 = 0.030
    k21 = 0.010
    # Rate matrix A for concentrations [C1, C2] with mass balance in V1*C1 + V2*C2
    fd = _jax_float_dtype()
    A = jnp.array(
        [
            [-(k10 + k12), k21 * (v2 / v1)],
            [k12 * (v1 / v2), -k21],
        ],
        dtype=fd,
    )
    params = CompartmentPKParams(
        rate_matrix_per_s=A,
        input_scale=1.0,
        k_e0_per_s=0.05,
        volumes_L=jnp.array([v1, v2], dtype=fd),
    )
    validate_pk_params(params)

    state = jnp.zeros((3,), dtype=fd)
    cum_in = 0.0
    cum_elim = 0.0
    prev_c1 = 0.0
    for step in range(int(n_steps)):
        u = infusion_rate if step < infusion_steps else 0.0
        prev_c1 = float(state[0])
        state, _ = step_compartment_pk(state, jnp.asarray(u, dtype=fd), dt_s, params)
        cum_in += u * dt_s
        cum_elim += 0.5 * (prev_c1 + float(state[0])) * k10 * v1 * dt_s

    total_mass = float(state[0]) * v1 + float(state[1]) * v2
    rel_err = abs((total_mass + cum_elim) - cum_in) / max(1e-12, cum_in)
    return {
        "n_steps": int(n_steps),
        "dt_s": float(dt_s),
        "total_infused_mass": float(cum_in),
        "retained_mass": float(total_mass),
        "eliminated_mass": float(cum_elim),
        "relative_mass_balance_error": float(rel_err),
        "final_c_effect": float(state[2]),
        "passed": bool(rel_err < 1e-3),
    }


def make_closed_pk_mass_balance_check(*, dt_s: float = 0.25, n_steps: int = 80) -> dict[str, Any]:
    """Closed 2-compartment PK (k10 = 0) verifying exact floating-point mass conservation (< 1e-13)."""
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        v1, v2 = 4.0, 12.0
        k12, k21 = 0.030, 0.010
        fd = _jax_float_dtype()
        A = jnp.array(
            [
                [-k12, k21 * (v2 / v1)],
                [k12 * (v1 / v2), -k21],
            ],
            dtype=fd,
        )
        params = CompartmentPKParams(
            rate_matrix_per_s=A,
            input_scale=1.0,
            k_e0_per_s=0.05,
            volumes_L=jnp.array([v1, v2], dtype=fd),
        )
        validate_pk_params(params)
        state = jnp.array([2.5, 0.0, 0.0], dtype=fd)
        init_mass = float(state[0]) * v1 + float(state[1]) * v2
        for _ in range(int(n_steps)):
            state, _ = step_compartment_pk(state, jnp.asarray(0.0, dtype=fd), dt_s, params)
        final_mass = float(state[0]) * v1 + float(state[1]) * v2
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
    rel_err = abs(final_mass - init_mass) / max(1e-12, init_mass)
    return {
        "init_mass": float(init_mass),
        "final_mass": float(final_mass),
        "relative_mass_balance_error": float(rel_err),
        "passed": bool(rel_err < 1e-13),
    }
