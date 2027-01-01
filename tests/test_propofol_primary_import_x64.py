"""Regression tests for import-order float64 preservation in propofol_primary_data."""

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
if order == "after":
    jax.config.update("jax_enable_x64", True)

import jomission.propofol_primary_data as ppd

if order == "before":
    jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

p = ppd.default_macaque_params()
ce_arr = np.array([0.0, 1.5, 4.0], dtype=np.float64)
rq, rt = ppd._eval_rates_and_taus(ce_arr, p)

rq_j, rt_j = ppd._batch_fp_tau_fast(
    jnp.asarray(ce_arr, dtype=jnp.float64),
    jnp.asarray(p["ec50_ug_ml"], dtype=jnp.float64),
    jnp.asarray(p["nmm_lambda_max_add"], dtype=jnp.float64),
    jnp.asarray(p["tau_slow_gain"], dtype=jnp.float64),
    jnp.asarray(p["hill_n"], dtype=jnp.float64),
    jnp.asarray(p["tc_to_cort_gain"], dtype=jnp.float64),
    jnp.asarray(p.get("tc_mean_s", 0.15), dtype=jnp.float64),
    jnp.asarray(p["q_max_e"], dtype=jnp.float64),
    jnp.asarray(p["q_max_i"], dtype=jnp.float64),
    jnp.asarray(p["sig_slope_e"], dtype=jnp.float64),
    jnp.asarray(p["sig_slope_i"], dtype=jnp.float64),
    jnp.asarray(p["v0_e"], dtype=jnp.float64),
    jnp.asarray(p["v0_i"], dtype=jnp.float64),
    jnp.asarray(p["w_ee"], dtype=jnp.float64),
    jnp.asarray(p["w_ei"], dtype=jnp.float64),
    jnp.asarray(p["w_ie"], dtype=jnp.float64),
    jnp.asarray(p["w_ii"], dtype=jnp.float64),
    jnp.asarray(p["w_cort_gain"], dtype=jnp.float64),
    jnp.asarray(p["i_drive_cort"], dtype=jnp.float64),
    jnp.asarray(p["tau_e0_ms"], dtype=jnp.float64),
    jnp.asarray(p["tau_i0_ms"], dtype=jnp.float64),
)

payload = {
    "dtypes": {
        "_W_CORT_J": str(ppd._W_CORT_J.dtype),
        "rq_j": str(rq_j.dtype),
        "rt_j": str(rt_j.dtype),
        "rq": str(rq.dtype),
        "rt": str(rt.dtype),
    },
    "arrays": {
        "_W_CORT_J": np.asarray(ppd._W_CORT_J).tolist(),
        "W_CORT_BASE": np.asarray(ppd.W_CORT_BASE).tolist(),
        "rq": rq.tolist(),
        "rt": rt.tolist(),
    },
}
print(json.dumps(payload))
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


def test_propofol_primary_constants_not_truncated_before_x64() -> None:
    before = _run_probe("before")
    after = _run_probe("after")

    assert before["dtypes"]["_W_CORT_J"] == "float64", (
        f"_W_CORT_J truncated to {before['dtypes']['_W_CORT_J']}"
    )
    assert after["dtypes"]["_W_CORT_J"] == "float64", (
        f"_W_CORT_J unexpected dtype {after['dtypes']['_W_CORT_J']}"
    )
    np.testing.assert_array_equal(
        np.asarray(before["arrays"]["_W_CORT_J"], dtype=np.float64),
        np.asarray(after["arrays"]["_W_CORT_J"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        np.asarray(before["arrays"]["_W_CORT_J"], dtype=np.float64),
        np.asarray(before["arrays"]["W_CORT_BASE"], dtype=np.float64),
    )

    for key in ("rq_j", "rt_j", "rq", "rt"):
        assert before["dtypes"][key] == "float64", f"{key} dtype {before['dtypes'][key]}"
        assert after["dtypes"][key] == "float64", f"{key} dtype {after['dtypes'][key]}"

    for key in ("rq", "rt"):
        np.testing.assert_array_equal(
            np.asarray(before["arrays"][key], dtype=np.float64),
            np.asarray(after["arrays"][key], dtype=np.float64),
        )
