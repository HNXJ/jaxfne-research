# JaxFNE-Research (formerly Jomission) — Agent Reliability Policy

Scope: Generalized execution policy for agents operating on this repository (`HNXJ/jaxfne-research`, internal Python package `jomission`) and its project artifacts. Applies to review, implementation, testing, analysis, scientific work, documentation, repository operations, and handoffs unless a more specific authoritative instruction overrides it.

Authority: Project-level harness policy. Scientific claims remain governed by project truth, evidence, and frozen specifications.

---

## Project Rules (read first)
- Start: `python scripts/project_check.py` must end `PROJECT_CHECK_PASS` (full pass needs network plus tier-0; the quick contract is `--offline --no-tests`); read `manifests/current_state.json`, the next item in `manifests/todo.json`, and only the artifacts it names; then follow `.claude/skills/jomission-gate-runner`. Reconstruct history only when a contradiction appears.
- Default workflow (strongly recommended for all goal-directed work here and in subprojects): PREE+GDSS blocks per `.claude/skills/jomission-pree-gdss/SKILL.md`. Close each block with a non-writer reviewer check, a keeper's block receipt and an orchestrator's choice of the next formation. Gates, seals and owner-reserved acts are unchanged.
- Authority over actions, highest first: current explicit owner order > current explicit reviewer order > sealed results and pre-execution specs > `manifests/` (state, TODO, gates, registries) > `docs/project-sources/` > handoff > sessions and prose. Conflict at any level → STOP and surface both.
- Scope: execute only `next_authorized_task` in `manifests/todo.json` or a task the reviewer names. One principal delta per lineage edge; everything else frozen and listed.
- Seal before running: brackets, rules, criteria, and stop states are committed and pushed before the execution that uses them.
- Do not retune after results: sealed negatives stay negative; a changed criterion or parameter is a new lineage.
- STOP at the first failed gate, at a declared stop state, or when proceeding needs an unrecorded decision. A STOP reports and waits.
- Evidence class (`OBSERVED`/`DERIVED`/`INFERRED`/`ASSUMED`/`UNKNOWN`) and status (`PASS`/`FAIL`/...) are separate fields; a status comes from the result's `verdict`, never from a green test run.
- Provenance: work only in the canonical checkout named by `$JAXFNE_RESEARCH_CHECKOUT` (legacy `$JOMISSION_CHECKOUT`; conflicting values fail explicitly); internal package `jomission` must import from this checkout and JaxFNE must equal the execution authority.
- Omission firewall: no omission outcome informs substrate construction or appears in Pages before blind omission.
- Artifacts: files in `manifests/sealed_artifacts.json` never change; corrections are additive records. Gate thresholds come from `jomission.harness.gates`, except frozen executed batteries listed in the gate file. Stage exact paths; push to origin (the check reports divergence only).
- Tests: lowest covering tier in `manifests/test_tiers.json`; tier 3 runs only inside an authorizing TODO.
- CI (Hamm 2026-11-19): the CI prohibition for the PyPI package repositories (jnwb, jaxfne) does not apply to jomission, which is an explicit exception. `project-check` (GitHub Actions) keeps its current state and is not disabled or edited to enforce that prohibition. No other workflow is enabled and no CI coverage is added without a separate ruling. On 2026-11-19 GitHub reported `pages` as `disabled_manually`. Separate ruling (Hamm 2026-12-03, "Restore GitHub Pages"): `pages` is re-enabled, building on `main` and `dev` and deploying from `main` only; it publishes the atlas and the tabbed dashboard (`scripts/build_dash.py`, omission firewall).
- Visualization contract (`manifests/visualization_contract.json`): every non-grandfathered model lineage runs construct → V0 schematic → V1 initial 1 s raster → scientific work → V2 final raster → V3 atlas. V0 and V1 come before any interpretation or tuning; V2 and V3 before the lineage is declared complete. The record's `visualization` block names all four paths and the acceptance report repeats them. A lineage that builds no model declares the manifest's exemption with a reason. Reason: a scalar gate can be blind to structure the trajectories plainly show — WS-PROP-1's rate-count observable read exactly 0.000000 at the directly stimulated area while 12 of its groups differed at g=0 (11 at g=0.5).

<!-- stack-roles -->
| role | file |
|---|---|
| todo_stack | manifests/todo.json |
| open_stack | docs/OPEN.md |
| state | manifests/current_state.json |
| memory | manifests/harness/lessons.json |
<!-- /stack-roles -->

## Jarness Alignment

General agent operating rules (authority hierarchy, truth classification, autonomy, PRGS/stop discipline, code/git hygiene, and output format) are governed by canonical Jarness (`~/.claude/CLAUDE.md` and `rules/rules.md`) and are not duplicated here. This file states only Jomission-specific rules, stack mappings, architecture, and evidence rules (`H1–H4`).

## Frontend, Midend, and Backend Architecture

- **Frontend** (`paper/`, GitHub Pages dashboard, public documentation): public documentation, outward-facing scientific narrative, and figures organized around biological questions in cortical neurophysiology vocabulary, without internal lab chronology, rung labels, or verification jargon. Frozen historical manuscript versions (`paper/_archive/jomission_lansa/` through `paper/_archive/jomission_lansa_v2_9/` and `paper/_archive/jomission_fixation_v1/`) remain unmodified.
- **Midend** (`jomission/`, `docs/` canonical specifications and synthesis, `manifests/todo.json`, `manifests/current_state.json`): maintained scientific code, canonical specifications, control stacks, and reusable methods (e.g., `docs/laminar_motif/LANSA_SCIENTIFIC_SYNTHESIS_AND_FRONTEND_PLAN.md`, `docs/OPEN.md`).
- **Backend** (`scripts/`, `results/`, `tests/`, `manifests/sealed_artifacts.json`, `manifests/test_tiers.json`): experimental execution, intermediate results, sealed receipts, and validation machinery.

## Project Evidence Rules (H1–H4)

- **H1 External review is hypothesis generation, not authority.** Findings from another model, reviewer, benchmark, static analyzer, or prior session are hypotheses until independently reproduced against the current authoritative state. Preserve the finding and its provenance; do not mutate solely from the finding.
- **H2 Hard-gate claims require receipts.** Never infer READY, PASS, 100/100, release readiness, or scientific validation from partial or focused tests. A hard-gate claim requires the exact declared gate to have completed successfully on the state being sealed.
- **H3 Reconcile arithmetic before Seal.** Before Seal, mechanically reconcile test counts, score sums, file counts, hashes, and other arithmetic appearing in the report. Contradictory receipts invalidate the corresponding claim until resolved.
- **H4 Serialization is an epistemic boundary.** For state/provenance/identity claims, test in-memory behavior and serialization roundtrip separately. Do not infer persistence from in-memory presence.
