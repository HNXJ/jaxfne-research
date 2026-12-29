"""Unit tests for WP-1 zero-DC diffusive vs. unipolar ephaptic coupling."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import numpy as np

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.ephaptic_ablation import build_variant_stepper


def test_diffusive_ephaptic_zero_on_uniform_voltage():
    """Zero-DC diffusive coupling must vanish identically when all neurons share the same V."""
    net = build_adexeph_network("lite")
    init_u, step_u = build_variant_stepper(
        net, n_steps=1, dt_ms=0.1, alpha=0.02, mode="unipolar", ext_lambda=0.0
    )
    init_d, step_d = build_variant_stepper(
        net, n_steps=1, dt_ms=0.1, alpha=0.02, mode="diffusive", ext_lambda=0.0
    )
    st_u = init_u(14151)
    st_d = init_d(14151)
    i_zero = jnp.zeros((net.n_neurons,), dtype=jnp.float32)
    _, _, phi_u = step_u(st_u, i_zero)
    _, _, phi_d = step_d(st_d, i_zero)
    # Uniform EL_mV != v_rest produces nonzero unipolar mean bias, exact zero diffusive bias.
    assert abs(float(phi_d)) < 1e-7
    assert np.isfinite(float(phi_u))
