---
name: jaxfne-series-lifecycle
description: Single-home research series lifecycle and Frontend/Midend/Backend architecture for jaxfne-research: SPEC -> V0/V1 -> RUN/RECEIPT -> V2/V3 -> CRITIC -> SYNTHESIS -> dashboard card. Use when opening, advancing, closing, or auditing a scientific series.
---

# JaxFNE Series Lifecycle

Every scientific lineage follows one ordered, single-home lifecycle with strict separation between the three repository layers.

## Three-Layer Architecture (Evidence flows Backend -> Midend -> Frontend)
- **Backend** (`scripts/`, `results/`, `tests/`, `manifests/sealed_artifacts.json`, `manifests/test_tiers.json`): execution drivers, raw JSON/NPZ receipts, validation tests, sealed immutability.
- **Midend** (`jomission/`, `docs/` specs & syntheses, `manifests/todo.json`, `manifests/current_state.json`, `manifests/series_catalog.json`, `docs/OPEN.md`): maintained scientific code, pre-execution specs, synthesis records, control stacks.
- **Frontend** (`paper/`, `works/`, GitHub Pages dashboard, public docs): human-facing scientific narrative and figures organized around biological questions, free of internal chronology, rung IDs, or harness jargon.

## Seven-Step Single-Home Lifecycle

1. **SPEC (Midend, commit before execution)**
   - Write one pre-execution spec under `docs/programme/SPEC_<SERIES>.md` naming hypothesis, frozen parameters, seeds, endpoints, multiple-comparison family, stop states, and firewall status.
   - Commit the spec strictly before any result commit so ancestry checks pass.

2. **V0 / V1 (Backend, before interpretation)**
   - Render `V0` network schematic (`jaxfne_network_hspice.png`) from the constructed model.
   - Render `V1` initial `1 s` raster (`raster_initial_1000ms.png`) before tuning or interpreting scalars.
   - Only pure non-model lineages may declare `NOT_A_MODEL_LINEAGE` with `driver_provenance.path` starting with `none`.

3. **RUN / RECEIPT (Backend, isolated & bounded)**
   - Execute the declared runs inside an isolated worktree using `suite_lock.py` and `jomission.harness.compile_cache`.
   - Save an immutable JSON receipt under `results/` with engine version, backend, precision, seed list, wall time, repeat diff, and `empirical_omission_data_accessed`.
   - Guard unsealed overwrites via `jomission.harness.seals.check_unsealed_overwrite`; never edit sealed files.

4. **V2 / V3 (Backend, after execution)**
   - Render `V2` final raster (`raster_final.png`) with the same ordering and window as `V1`.
   - Build `V3` suite atlas and record all four paths in the lineage's `visualization` block.

5. **CRITIC (Non-writer independent review)**
   - Run read-only scientific review (`mechanistic-oracle-critic`) and provenance/seal audit (`provenance-seal-auditor`).
   - Reconcile arithmetic (`H3`), verify serialization roundtrips (`H4`), and preserve all negative or null findings verbatim.

6. **SYNTHESIS (Midend, single home)**
   - Write one canonical synthesis under `docs/programme/SYNTHESIS_<SERIES>.md` linking the spec, receipt, critic verdict, and exact observed numbers.
   - Keep `docs/OPEN.md` concise by moving verbose closed history to `docs/archive/`.

7. **Dashboard Card (Frontend)**
   - Update `manifests/series_catalog.json` (keeper) and rebuild the dashboard (`scripts/build_dash.py` / `scripts/build_dashboard.py`) so each series has one concise card backed by its synthesis and receipt.
   - Enforce the omission firewall on every public output.

## Hard Stops
- Failed mandatory gate -> STOP and record verdict; never retune under the same lineage.
- Conflicting sources or missing authority -> STOP and show both sides.
- Locked confirmation seeds and empirical omission unblinding require explicit owner authorization.
