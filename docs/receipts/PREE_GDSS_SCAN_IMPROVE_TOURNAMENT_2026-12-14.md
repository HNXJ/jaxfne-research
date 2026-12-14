# PREE+GDSS Scan-and-Improve Tournament Receipt (2026-12-14)

- **Repository / Branch / Base SHA:** `/mnt/d/repos/_jomission_clone_2`, `dev @ 8ed4488`
- **Authoritative Execution Venv:** `/home/hamm/.venvs/jomission058/bin/python` (`jaxfne==0.5.8`)
- **Independent Diagnostic & Evaluation Agent:** Claude Opus 5.5 CLI (`claude -p --model opus --permission-mode plan`)
- **Invariants Preserved:** `manifests/sealed_artifacts.json` entries unmodified; frozen manuscripts (`paper/jomission_lansa/`, `paper/jomission_lansa_v2*`, `paper/jomission_fixation_v*`) unmodified (`git diff 0c695ad..HEAD` empty); `seed 2026` locked; `G-FIXATION-OGLO` locked with zero omissions; `pyproject.toml` `jaxfne==0.5.8` pin unchanged.

## Phase 7 Manuscript Citation & Test Verification
- `pdftotext paper/jomission_lansa_v3_herrera/main.pdf - | grep -F -c '[?]'` -> `0` (clean `.log`)
- `pdftotext paper/jomission_fixation_glo_v1/main.pdf - | grep -F -c '[?]'` -> `0` (clean `.log`)
- `pytest -q tests/test_lansa_herrera_phase7.py tests/test_fixation_glo_phase7.py` -> `6 passed`

## Round-by-Round Summary

| Round | Scope | Opus 5.5 Verdict | Key Verified Fixes |
|---|---|---|---|
| **1** | Root entrypoints & policy (`README.md`, `AGENTS.md`, `MEMORY.md`, `pyproject.toml`, `.gitignore`, `checklist-score.md`) | `7 passed` (`jomission058` venv; full `jomission/` tree added per nit) | Updated `README.md` (`0.5.8`, full `jomission/` tree, `pip install -e .[dev]`, `project_check.py`), `AGENTS.md:11` (`.claude/skills/jomission-pree-gdss/SKILL.md`), `.gitignore` (`paper/**/*.aux` etc.) |
| **2** | Manifests, dashboards, handoff, Open Stack, Pages (`manifests/`, `dashboards/`, `docs/HANDOFF_CURRENT.md`, `docs/OPEN.md`, `site-src/`) | `ROUND 2 VERDICT: PASS` | Rebuilt stale `dashboards/jomission/index.html` (`404/404` Tier-0 `PROJECT_CHECK_PASS`), added `G-LANSA`/`G-FIXATION-GLO` `progress`, registered 16 Phase 1–7 tests in `test_tiers.json`, fixed `current_state.json:253` & `site-src/pages/glo.html:2`, added `OPEN-88` |
| **3** | Active midend docs (`PROGRAMME_COVERAGE_MATRIX.md`, `LANSA_SCIENTIFIC_SYNTHESIS_AND_FRONTEND_PLAN.md`, `HANDOFF_CURRENT.md`) | Receipt blocker + SE nit resolved | Reordered matrix `1.1..1.6` & `2.1..2.6`, converted 22 `file:///` links to relative paths, aligned H2 receipt citations, tightened `d'` (`±1.5` combined SE) & raw-vs-normalized `D/S` qualifications |
| **4** | Active manuscripts (`paper/jomission_lansa_v3_herrera/`, `paper/jomission_fixation_glo_v1/`) | `L1–L9` & `F1–F11` verified (`L8` confirmed `GOOD` in Round 5) | Added `Limitations` sections to both papers; fixed γ band separation (`50–80` spiking / `40–100` LFP), `1.8× w_dd` & `τ_SST=12/τ_VIP=8 ms` (`15/10 ms` surrogate note), signed/below-chance `d'` & Table 3 accuracies, all 5 Fixation plant regimes & Table 1 headers, `8×200` consolidation framing, describing-function `0.5–4.0 Hz` & `A=1.5/0.5 Hz` residual bias, `p_4` units/levels, `Hz²` units, static `p_sf`, and removed mis-citations |
| **5** | Active non-sealed code, scripts & tests (`jomission/`, `scripts/`, `tests/`) | Safe hygiene applied & verified | Fixed stale `"0.4.17"` fallback in `jomission/visualization/model_summary.py:132` -> `"unknown"`, `e1_verdict.py:117-119`, dead branch in `run_lansa_herrera_phase6_kinetics_and_joint_lfp.py:750`, and `# noqa: E402` in `run_fixation_glo_phase7_fable_p0_controls.py:44` |

## Owner-Decision Register (Deferred to Hamm)
1. **`OPEN-43` (`manifests/current_state.json`):** `next_authorized_task = SCI-LANSA-GEOM-R2` and historical `current_program` preserved untouched.
2. **`OPEN-88` (Phase 7 Release & Qualification):** `G-LANSA` & `G-FIXATION-GLO` manuscript release/Pages publication; `G-FIXATION-GLO` 100/100 qualification & `seed 2026` / `G-FIXATION-OGLO` unlock.
3. **`OPEN-78` (`pyproject.toml:18`):** `jaxfne==0.5.8` pin preserved.
4. **Phase 7 `part2_ephaptic_utility_n50` Diagnostic:** Held-out orientation `d'` is negative/below chance (`-0.701` to `-1.221`, `acc = 0.283–0.400`, baseline `alpha=0` `-1.126 ± 0.278`); flagged for owner diagnostic review of the held-out decoder sign/split.
5. **Phase 7 Table 2 AMPA Surrogate Arms (`τ_SST=15 ms, τ_VIP=10 ms`):** Currently qualified transparently in `paper/jomission_lansa_v3_herrera/main.tex`; owner decides whether to authorize re-running those two surrogate arms at `12/8 ms` under a new sealed spec.
6. **`scripts/run_fixation_glo_phase3_demand_and_hierarchy.py` Part A `NameError`:** `_import_part_a()` imports locally while module-level helpers read globals (`DT_S`, `JitLifRunner`, etc.); sealed `results/fixation_boat/fixation_glo_phase3_2025_v1.json` untouched. Owner decides between an additive provenance note alone or an authorized reproduction lineage.
7. **Manuscript Bibliography Checks (`O1`, `L10`):** Whether to add a short-term depression citation (e.g., Tsodyks & Markram 1997) in Fixation-GLO, and verify `Herrera2026` bioRxiv DOI prefix `10.64898`.
8. **`checklist-score.md` & `OPEN-87`:** Historical v4 checklist (69/100) and archival cleanup remain owner-gated.
