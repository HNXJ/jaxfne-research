"""Regression tests for import-order float64 preservation in propofol_multiscale."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

_PROBE_SCRIPT = r"""
import json
import sys
import jax
import numpy as np

order = sys.argv[1]
prev_x64 = jax.config.jax_enable_x64
try:
    if order == "after":
        jax.config.update("jax_enable_x64", True)

    import jomission.propofol_multiscale as pm

    if order == "before":
        jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp

    fp = pm.default_heterog_nmm_params()
    h_base = jnp.asarray([-50.0, -51.0, -49.5, -50.5], dtype=jnp.float64)
    ce_arr = jnp.asarray([0.0, 1.5, 4.0], dtype=jnp.float64)
    params_vec = jnp.asarray([2.0, 2.5, 1.2, 0.05, 6.5], dtype=jnp.float64)

    q_mu, sil_frac, q_cv = pm.solve_heterogeneous_cortical_batch(ce_arr, params_vec, h_base, fp)

    cp = pm.default_conductance_nmm_params()
    dhe, dhi, da_slow, q_e, q_i = pm.conductance_nmm_rhs(
        h_base,
        jnp.full((4,), -50.0, dtype=jnp.float64),
        jnp.zeros((4,), dtype=jnp.float64),
        jnp.asarray(0.4, dtype=jnp.float64),
        cp,
        h_base,
        jnp.zeros((4,), dtype=jnp.float64),
    )

    payload = {
        "dtypes": {
            "_W_CORT_J_DEFAULT": str(pm._W_CORT_J_DEFAULT.dtype),
            "_GH_Z_15": str(pm._GH_Z_15.dtype),
            "_GH_P_15": str(pm._GH_P_15.dtype),
            "q_mu": str(q_mu.dtype),
            "sil_frac": str(sil_frac.dtype),
            "q_cv": str(q_cv.dtype),
            "dhe": str(dhe.dtype),
        },
        "arrays": {
            "_W_CORT_J_DEFAULT": np.asarray(pm._W_CORT_J_DEFAULT).tolist(),
            "_GH_Z_15": np.asarray(pm._GH_Z_15).tolist(),
            "_GH_P_15": np.asarray(pm._GH_P_15).tolist(),
            "q_mu": np.asarray(q_mu).tolist(),
            "sil_frac": np.asarray(sil_frac).tolist(),
            "q_cv": np.asarray(q_cv).tolist(),
            "dhe": np.asarray(dhe).tolist(),
            "dhi": np.asarray(dhi).tolist(),
            "da_slow": np.asarray(da_slow).tolist(),
            "q_e": np.asarray(q_e).tolist(),
            "q_i": np.asarray(q_i).tolist(),
        },
    }
    print(json.dumps(payload))
finally:
    jax.config.update("jax_enable_x64", prev_x64)
"""


def _run_probe(order: str) -> dict:
    env = os.environ.copy()
    env["JOMISSION_ENABLE_XLA_CACHE"] = "0"
    env.setdefault("JAX_PLATFORMS", "cpu")
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, order],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_module_constants_not_truncated_when_imported_before_x64() -> None:
    before = _run_probe("before")
    after = _run_probe("after")

    for name in ("_W_CORT_J_DEFAULT", "_GH_Z_15", "_GH_P_15"):
        assert before["dtypes"][name] == "float64", f"{name} truncated to {before['dtypes'][name]}"
        assert after["dtypes"][name] == "float64", f"{name} unexpected dtype {after['dtypes'][name]}"
        np.testing.assert_array_equal(
            np.asarray(before["arrays"][name], dtype=np.float64),
            np.asarray(after["arrays"][name], dtype=np.float64),
        )

    gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
    np.testing.assert_array_equal(
        np.asarray(before["arrays"]["_GH_Z_15"], dtype=np.float64),
        np.sqrt(2.0) * gh_x,
    )
    np.testing.assert_array_equal(
        np.asarray(before["arrays"]["_GH_P_15"], dtype=np.float64),
        gh_w / np.sqrt(np.pi),
    )

    for key in ("q_mu", "sil_frac", "q_cv", "dhe"):
        assert before["dtypes"][key] == "float64", f"{key} dtype {before['dtypes'][key]}"
        assert after["dtypes"][key] == "float64", f"{key} dtype {after['dtypes'][key]}"

    for key in ("q_mu", "sil_frac", "q_cv", "dhe", "dhi", "da_slow", "q_e", "q_i"):
        np.testing.assert_array_equal(
            np.asarray(before["arrays"][key], dtype=np.float64),
            np.asarray(after["arrays"][key], dtype=np.float64),
        )
