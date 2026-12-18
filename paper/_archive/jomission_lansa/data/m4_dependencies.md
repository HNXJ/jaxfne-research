# M4 dependency specification (LANSA manuscript)

Facts read from the repository at the candidate commit. Items marked UNKNOWN are not recorded anywhere in the repo.

## Declared dependencies (`pyproject.toml`, package `jomission` 0.1.0)

- requires-python >= 3.11
- jax >= 0.4.25, < 0.11; jaxlib >= 0.4.25, < 0.11
- numpy >= 1.24; scipy >= 1.10
- jaxfne == 0.5.8 (pinned)
- dev extras: pytest, pytest-cov, ruff 0.16.2, matplotlib >= 3.8, plotly >= 5

## JaxFNE versions

- The manuscript states that each run record names JaxFNE 0.5.8 or 0.5.9 (`refs.bib`: tags v0.5.8 at 11957afa and
  v0.5.9 at e0160dfc; concept DOI 10.5281/zenodo.21448155), and 0.5.10 (`41beee6`, GPU precision `highest`) for the EPH-1 runs behind D25.
- `pyproject.toml` pins 0.5.8. Runs recorded as 0.5.9 therefore do not match the declared pin. This is a mismatch to
  resolve in the statement, not a fact to reconcile here.

## Run environment

- UNKNOWN for the LANSA runs. `manifests/environment.json` is marked superseded: it records a macOS run dated
  2026-08-23 with JaxFNE 0.4.17, jax 0.10.1, python 3.14.4. It is not the environment of the LANSA runs.
- Float32 matmul precision used by the runs: UNKNOWN from the records; not stated in the manuscript.

## What the archive must carry

- The `pyproject.toml` and `manifests/environment.json` as found, unmodified.
- The JaxFNE version per run record (from each `results/laminar_e2/*.json`), listed in the archive manifest.
