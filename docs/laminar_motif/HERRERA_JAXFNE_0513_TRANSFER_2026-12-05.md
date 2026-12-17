# Herrera et al. (2026) Full-Scale Scientific Experiment Transfer (`jaxfne 0.5.13 -> jomission`)

Status: **Transferred to `jomission` per Hamm `2026-12-05` `Herrera: A` ruling** (preserving reproducibility, configuration, dependencies, and acceptance criteria).

---

## 1. Configuration & Provenance

- **Circuit specification:** `docs/laminar_motif/ALLEN_V1_REPLICA_SPEC.md` & `docs/laminar_motif/data/allen_v1_blocks.json` (19 Allen V1 core populations, `N_full = 66,552`, `~23.4M–24.0M` edges, `p_eff = pmax * g[ei]`, `W1` conductance normalization, wiring `H` `353` active blocks with within-layer `PV->SST` & `SST->SST` zeroed vs `A0` `361` blocks; `allow_self_connections=False`).
- **Simulation horizon & recording:** `T = 20.0 s` (`200,000` steps at `dt = 0.1 ms`), chunked `simulate_adex_hdp_registered(..., state=state, return_state=True, record_v=False)` (`-80%` output size vs `record_v=True`, bitwise identical spikes), layer-specific LGN/background drive via `jaxfne 0.5.13` `Simulation(poisson_drive=...)` `target_layers`.

---

## 2. Dependencies & Verified Performance Baselines (`jaxfne 0.5.13`)

- **Package & runtime:** `jaxfne >= 0.5.13` (unpinned from `0.5.8` once `jomission` integrates), `jax[cuda12] >= 0.10.2`, NVIDIA RTX A4000 (`16 GiB`), `JAX_PLATFORMS=cuda`, `JAX_DEFAULT_MATMUL_PRECISION=highest`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **Verified `jaxfne 0.5.13` enabler receipts:**
  - `C01`/`C02` (`gdss_c01_c02_large_n_receipt.json`): `N=66,552` (`23,419,727` edges) driven CUDA `3.81 s` at `1,204 MiB` VRAM (`4,209 MiB` RSS; `-41.67%` edge memory via `int32`/`float32` + `float64` `delay_ms`).
  - `B02` (`b02_herrera_scaled_column_receipt.json`, `scale=0.1`, `N=6,656`, `2,386,493` edges): `353` blocks `z_max = 3.1475` (`0` failed), CUDA `warm_exec_s_500ms = 3.1261 s` (`14.58x` vs CPU `45.5763 s`, `690.0 MiB` VRAM), `pv_silenced_spikes = 0`, `L4_Exc (64.569 Hz) > L6_Exc (46.522 Hz)`, `record_v=False` bitwise spike parity, finite 1 ms rfft PSD (`10.0 Hz` peak).

---

## 3. Acceptance Criteria for Full-Scale `jomission` Execution

1. **`C1` (Connectivity & Edge Check):** All `353` active `H` blocks (or `361` `A0` blocks) satisfy `|z| <= 5.0` using `m = npre * (npre - 1)` on diagonal blocks (`pre == post`) and `0` self-connections (`allen_v1_replica.py:244-263`).
2. **`C2` (PV Silencing):** `SILENCE = {"VT_mV": 500.0, "Vpeak_mV": 1000.0}` produces `0` PV spikes across the full `20 s` run.
3. **`C3` (Laminar Rates & Spectrum):** Layer-specific LGN drive (`L4 > L2/3 > L5_ET > L6`) and `H` vs `A0` gamma/alpha-beta PSD contrasts match `ALLEN_V1_REPLICA_SPEC.md` across `>= 5` seeds.
4. **`C4` (Reproducibility & Resource Hygiene):** Pinned `allen_v1_blocks.json` SHA-256s, recorded `jaxfne` SHA + seed, finite outputs, and clean GPU memory reclamation (`nvidia-smi` free of lingering processes) after every run.

---

## 4. LANSA Program Reconciliation & Simulation Hold Boundary

- **`jaxfne v0.5.13` published (`2026-12-06` UTC):** `RC_SHA = 64531e431037413531bc7a63cb2da4b482c87b4a`, `RC_TREE = 100790a85e92df83d63a1c7f47cfea51564e179c`, tag `v0.5.13` (`3ecdf83f`), `main` (`688268b6`, PR `#141`), PyPI `jaxfne==0.5.13` (`publish.yml #47605799002`, `release_ci.yml #47595404057`), providing the verified `C01`/`C02`/`B02`/`A02` enablers.
- **LANSA coverage:** This transfer enters the LANSA reconstruction and mechanistic coverage assessment.
- **Simulation hold preserved:** This transfer does not lift the active `jomission` simulation hold or independently authorize full-scale `N=66,552, 20 s` execution; execution remains gated by `jomission` authority.
- **Preserved `jaxfne` `P-056` boundary:** `P-056` remains `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK` in `jaxfne` (deep low-frequency power without a demonstrated rhythmic peak does not imply deep rhythmic generation is impossible).
