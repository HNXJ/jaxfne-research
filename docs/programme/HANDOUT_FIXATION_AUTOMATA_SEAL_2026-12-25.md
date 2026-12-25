# Handout: Fixation Automata Rounds 1–6 Normal Seal (2026-12-25)

**Seal Type:** Normal Seal on `dev` (unilateral `perfect seal` blocked by owner-reserved `main` push and 2 active unmerged peer `_temp_*` branches — see §5).  
**Verified `origin/dev` Baseline:** `f61c502916ce09fd694d21642a0547ed4f48e9fe` (`dashboards: rebuild with the round 3 receipt already on dev`)  
**Current `origin/main`:** `40b8d7a7e1b08016f4a8c37fb124b974ee3e565c` (unchanged; awaits explicit per-SHA `HN` approval)  
**Engine Authority:** `jaxfne==0.5.19` (`results/jaxfne_0519_migration.json`, running sources match `488a5900ba04`)  
**Open PRs / Issues:** `0` open PRs, `0` open issues  
**Hosted CI Status:** `pages` workflow on `dev` is green (`f61c5029`, `47de5ef8`, `492945c9`, `4eeb11c0`).

## 1. Fixation Automata Rounds 1–6 Summary (All Integrated on `origin/dev`)

| Round | Commit | Seal Receipt / Artifact | Key Verified Outcomes |
| --- | --- | --- | --- |
| R2 | `ab5e2956` | `FixationV2Theorems.lean`, `results/fixation_fourglo/fixation_fourglo_v2.json`, `results/fixation_dms/fixation_dms_v2.json`, `results/fixation_oglo/fixation_oglo_7area_stage6c_v1.json`, `results/fixation_boat/fixation_unified_parity_v1.json` | `40/40` Lean 4 theorems; initial unified parity v1 baseline |
| R3 | `09646d3a` | `FixationV3Theorems.lean`, `results/fixation_fourglo/fixation_fourglo_v3.json`, `results/fixation_oglo/fixation_oglo_7area_stage6d_v1.json`, `results/fixation_dms/fixation_dms_v3.json`, `results/fixation_boat/fixation_unified_parity_v2.json` | `42/42` Lean 4; **`FourGLO v3` PASS** (`all_m4_holm_lt_0p05 = true`, `SSA = -2.330`, `GO_rep = +1.815`, `GO_nov = +1.657 Hz`); `OGLO 6d` (`A2 = +2.62`, `A3 = +2.81`, `A4 = -2.37 Hz`) |
| R4 | `9de4355a` | `FixationV4Theorems.lean`, `results/fixation_dms/fixation_dms_v4.json`, `results/fixation_oglo/fixation_oglo_7area_stage6e_v1.json`, `results/fixation_boat/fixation_unified_parity_v3.json` | `45/45` Lean 4; dynamic gate restored clean WM (`0.949 / AUC 0.996`) and diagnosed cascaded STF attractor lock-in |
| R5 | `67cce95d` | `FixationV5Theorems.lean`, `results/fixation_oglo/fixation_oglo_7area_stage6f_v1.json`, `results/fixation_dms/fixation_dms_v5.json`, `results/fixation_boat/fixation_unified_parity_v4.json` | `48/48` Lean 4; **`OGLO Stage 6f` FULL DIRECTIONAL PASS** (`all_m4_positive_and_holm_lt_0p05 = true`, `A2 = +2.60`, `A3 = +2.82`, `A4 = +3.80 Hz`, `Aug2x = 0.0 s`, `dt = 0.0025 s`); `DMS v5` clean `1.000 / 1.000` |
| R6 | `69224ee6` (seal `4eeb11c0`) | `FixationV6Theorems.lean`, `results/fixation_dms/fixation_dms_v6.json`, `results/fixation_boat/fixation_unified_parity_v5.json`, `docs/programme/SYNTHESIS_FIXATION_AUTOMATA_V6.md` | **`50/50` Lean 4 theorems**; **`DMS v6` FULL DIRECTIONAL PASS** (`all_m4_positive_and_holm_lt_0p05 = true`, all 4 `p_Holm = 0.03125`, `A1 clean = 1.000/1.000`, `A3 DA=0.5 = 1.000/1.000`, `A2 DA=0.0 = 0.000`, `A4 DA=1.5 = 0.000`, `A6 Aug2x = 1.000`); **`Unified Parity v5` COMPLETE 4-TASK SWEEP** on one frozen 7-area model |

### Complete 4-Task Unified Parity v5 (`results/fixation_boat/fixation_unified_parity_v5.json`)
- `GLO_7area`: `V1 S−M = +0.936 Hz`, `PFC_GO = +2.207 Hz`
- `FourGLO`: `SSA = -3.421 Hz`, `GO_rep = +1.815 Hz`, `GO_nov = +1.657 Hz`
- `DMS`: `clean_acc = 1.000 / clean_AUC = 1.000`, `dist_acc = 1.000 / dist_AUC = 1.000`
- `OGLO_7area`: `T_hat = 1.195 s`, `sel = +0.520`, `O_del = +1.74 Hz`, `O_id = +2.82 Hz`

## 2. Preserved Negative & Diagnostic Results
- `DMS v3` (`results/fixation_dms/fixation_dms_v3.json`): negative result preserved.
- `DMS v4` (`DA = 0.5`): `0.277` (cascaded `FEF->PFC` STF attractor lock-in; resolved in R5/R6).
- `OGLO Stage 6e`: `O_ident = -10.81 Hz` (`SOA 1200`) / `-9.90 Hz` (`SOA 1500`); directional safeguard `all_m4_positive_and_holm_lt_0p05` added in R5–R6.
- `DMS v5`: distractor `A2..A4 = 0.000 / AUC = 0.734` (`m_act - 0.10` dead-zone floor; resolved in R6 via `use_subcritical_gate_v6`).
- `DMS v6` epistemic caveat: sharp `0.000 -> 1.000 -> 0.000` inverted-U reflects a deterministic threshold crossing in the reduced-rate 7-area model, not a claim of graded biological accuracy without spiking/empirical validation.

## 3. Verification Receipts at `origin/dev @ f61c5029`
- **Targeted Fixation + Harness + Dashboard pytest:** `47 passed in 28.06s`, `0` failed (`test_harness_guards.py`, `test_harness_state.py`, `test_dashboard_build.py`, `test_build_dash.py`, `test_fixation_seed1377_and_guards.py`, `test_fixation_automata_v2..v6.py`).
- **Full Tier-0 pytest (detached worktree):** `419 passed, 1 skipped, 1 failed` in `102.64s`. The sole failure is `tests/test_environment_provenance.py::test_jomission_import_resolves_to_this_checkout` (`ENV-STALE-EDITABLE`), expected because the venv editable install points to `/mnt/d/repos/_jomission_clone_2` rather than the temporary detached worktree.
- **`scripts/project_check.py --offline` (detached worktree):** `[ok]` on workspace, clean tree, scientific head ancestry (`be0db96`), `jaxfne` reference (`488a5900ba04`), `jaxfne` identity (`0.5.19`), `todo`, `current_state`, `sealed artifacts`, `lineage registry`, `skills`, and `sealed-write guard`. Only venv binding / editable install path checks flagged the detached worktree path.
- **Lean 4.28.0 (`formal/fixation_glo_lean`):** `lake build` succeeded (`3110 jobs`); `AxiomCheck.lean` verified `50/50` theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, `0` `sorry`, `0` custom axioms.
- **Unpushed Fixation work check:** Verified read-only that zero Fixation files modified/untracked in `/mnt/d/repos/_jomission_clone_2` (excluding unrelated untracked `results/laminar_e2/t8*`) are missing from `origin/dev @ f61c5029`.

## 4. Preserved Scientific Holds & Firewalls
- Zero oracle flags: `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets.
- Frozen manuscript directory untouched: `paper/jomission_fixation_glo_v2_wx/` (frozen at `2f8b1ac9`).
- Locked seeds untouched: `OGLO5_CONF_SEEDS_8`, `DMS_LOCKED_SEEDS_8`, `FOURGLO_LOCKED_SEEDS_8`, retired `CONF_SEEDS_8` (`2027..2034`), `PRED_CONF_SEEDS_8` (`2035..2042`), and seed `2026`.
- Empirical omission data firewall intact (`/mnt/f/nwb-omission` not accessed).
- 5-area OGLO model kept as-is (`OGLO5_CONF_SEEDS_8` remains locked).

## 5. Remaining Blockers to `perfect seal`
Only two conditions prevent converting this Normal Seal into a `perfect seal`:
1. **Owner-reserved `main` push:** `origin/main` (`40b8d7a7`) is behind `origin/dev` (this seal commit). Fast-forwarding `main` requires explicit per-SHA approval from `HN`.
2. **Two active unmerged peer remote branches (not touched):**
   - `origin/_temp_lansa_biorxiv_omission_settings` (`2a816547`)
   - `origin/_temp_pb_stack_transfer_20261201` (`84ae3144`)

## 6. Resumption Check
```bash
python scripts/project_check.py
```
No further Fixation Automata R1–R6 work remains; next action is `HN`'s decision on per-SHA `main` fast-forward (immediately or after the 2 peer `_temp_*` branches integrate).
