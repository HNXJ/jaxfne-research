# Handoff: JaxFNE `v0.5.13` Capabilities, `P-056` Bounded Findings & Herrera Transfer to LANSA (`2026-12-06`)

> **Preservation & Authority Boundary:**
> - **No automatic migration:** Preserve all existing `jomission` scientific seals (`E0_SEAL.md`, `E1_SEAL.md`, `E1B_SEAL.md`, `SEAL_LANSA_H03.md`, `SEAL_LANSA_H05A.md`, `SEAL_HERRERA_SPIKE_COMPARE.md`) and pinned engine-version dependencies. Qualify any new `jaxfne==0.5.13` lineage separately.
> - **Simulation hold preserved:** This handoff does **not** lift the active `jomission` simulation hold or authorize new simulations (`manifests/` on `jomission` `dev` `b34caa5f` remains authoritative).
> - **Preserved `jaxfne` limitations:** `67` CPU skips in `broad`, bounded GPU qualification scope, unresolved `P-056` rhythmic generation, and pending full-scale Herrera execution.

---

## 1. Published `JaxFNE v0.5.13` Receipts & Capabilities

- **Publication provenance:** `RC_SHA = 64531e431037413531bc7a63cb2da4b482c87b4a` (`RC_TREE = 100790a85e92df83d63a1c7f47cfea51564e179c`), `main` `688268b6` (PR `#141`), annotated tag `v0.5.13` (`3ecdf83f`), PyPI `jaxfne==0.5.13` (`publish.yml #47605799002`, `release_ci.yml #47595404057` artifact `15966707943`, `.whl` `dfa7d9f9...`, `.tar.gz` `f8417681...`). Release cycle stopped after `v0.5.13` closure (`2026-12-06`).
- **Four-class AdEx (`VIP`) + explicit `L1`:** `ADEX_CELL_TYPE_DEFAULTS["VIP"]` (`jaxfne/emitters_adex.py`) grounded in Prönneke et al. (2015) *Cereb. Cortex* 25(12):4854–4868 (`doi:10.1093/cercor/bhv202`, Table 1 L2/3 VIP: `C_pF=52.9, gL_nS=2.47, EL_mV=Vreset_mV=-66.3, VT_mV=-38.2`), preserving `"E"`, `"PV"`, `"SOM"` bit-identically. Supports disinhibitory `VIP->SOM` and anatomically explicit `L1` laminar reconstruction.
- **Layer-targeted `poisson_drive`:** Optional `target_layers` on AdEx `Simulation(poisson_drive=...)` (`jaxfne/_construct_adex.py`, `inputs.py`, `_model_simulate.py`).
- **Qualified CUDA & large-`N` execution:** Vectorized `*_arrays` connectivity + `int32`/`float32` (`float64` `delay_ms`) `static["adex"]` (`-41.67%` edge memory; `N=66,552` driven CUDA `3.81 s` at `1,204 MiB` VRAM); `124` live CUDA tests (`0` skipped) + `132/132` `Regime HI` B05 cells.
- **NWB compatibility:** `pynwb_compat.py` emits `DeprecationWarning` (`0.5.13 -> 0.6.0`, migrating to `jaxfne.jnwb_view`), preserving `0.5.x` behavior.

---

## 2. `P-056` Bounded Findings (`BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`)

- **5-seed `N=4,000, T=12.0 s` (`dt=0.1 ms`) Billeh/Hagen column on RTX A4000 (`jaxfne 0.5.13`):**
  - Explicit apical dipole placement (`min |K| > 1e-7`): `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214`.
  - Matched-control decomposition (`n=5`, Holm–Bonferroni): cellular `VIP->SOM` perturbation significantly shifts `R_L6` (`3.231 -> 3.847`, `p_holm = 0.0418`), whereas `C_connectivity_istdp_off` and `C_connectivity_fixed_grown` are non-significant (`p_holm = 0.227–0.527`).
  - `8–25 Hz` peak prominence (`1.676 / 1.582`) remains below the 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`, `0/5` seeds exceed).
- **LANSA interpretation:** Deep low-frequency power does not necessarily imply a distinct deep oscillatory generator. This complements LANSA Stage 2's separation of **spectral generation**, **laminar segregation**, and **dynamical stability** (`docs/laminar_motif/LANSA_SCIENTIFIC_PROGRAM_AND_COVERAGE_2026-12-05.md` on `dev@b34caa5f`), without implying that deep rhythmic generation is impossible.

---

## 3. Herrera Architectural Reference for $N_\star$ (`4dd1d101`)

- **Transfer packet:** `docs/laminar_motif/HERRERA_JAXFNE_0513_TRANSFER_2026-12-05.md` (`_temp_herrera_transfer_20261205`, `4dd1d101`).
- **Role in LANSA:** Enter Herrera et al. (2026) (`N=66,552`, `20 s`, `C1–C4` criteria) into the LANSA reconstruction ($N_\star$) and 10-mechanism coverage assessment as an **alternative architectural reference** to test which spectrolaminar mechanisms generalize across cortical architectures versus those specific to the existing LANSA reference ($N_0$), alongside `FORWARD_LFP_REPLAY_FEASIBILITY_2026-12-05.md` (`dev@b34caa5f`).
