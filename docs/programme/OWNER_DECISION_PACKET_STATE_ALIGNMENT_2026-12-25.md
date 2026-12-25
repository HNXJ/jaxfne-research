# Owner Decision Packet — State Alignment & Active Portfolio (2026-12-25)

**Prepared for:** HN (owner-only rulings; no execution, `main` push, release, or unblinding is authorized by this document)  
**Baseline:** `dev@e2df53a0` / `main@76734053` · **Execution authority:** `jaxfne >= 0.5.19` (`results/jaxfne_0519_migration.json`)  
**Firewall:** `empirical_omission_data_accessed = false` (`/mnt/f/nwb-omission` strictly firewalled)

Four owner-only rulings remain between the active `0.5.19` 8-series portfolio (`manifests/series_catalog.json`) and stale canonical state/register metadata. Each item lists ranked options with the recommended default first.

---

## Decision 1 — Canonical State Alignment (`OPEN-43` / `OPEN-88(3)`)

**Current state (stale):** `manifests/current_state.json` still carries:
- `current_program`: `"Closeout program (owner 2026-09-19)..."` (predates the 2026-12-07 ratified goals `G-1..G-7` and the 8-series portfolio).
- `next_authorized_task`: `"SCI-LANSA-GEOM-R2"` (set 2026-11-26; restored 2026-12-04 after `SCI-LANSA-NULL-POISSON`).

**Options:**
1. **(Recommended)** Refresh `manifests/current_state.json` `current_program` to describe the active `0.5.19` 8-series portfolio (`S1–S8` in `manifests/series_catalog.json`, preserving historical verdicts/closeout text as provenance), and align `next_authorized_task` to the active priority series (or `"OWNER_QUEUE_2026-12-25"` while `SCI-LANSA-GEOM-R2` stays `OPEN` in `manifests/todo.json`).
2. Update `current_program` only; leave `next_authorized_task = "SCI-LANSA-GEOM-R2"` unchanged.
3. Leave `manifests/current_state.json` frozen verbatim as historical state.

**Why it matters:** Any fresh session resuming from `manifests/current_state.json` alone routes to `SCI-LANSA-GEOM-R2` and the 2026-09-19 closeout instead of the active `0.5.19` portfolio.

---

## Decision 2 — Manuscript Releases & `OGLO5_CONF_SEEDS_8` Authorization (`OPEN-88`, `OPEN-81`, `OPEN-83`, `OPEN-89`)

| Manuscript / Gate | Current Status | Owner Ruling Needed |
|---|---|---|
| `LANSA v6` (`paper/jomission_lansa_v6/main.pdf`) | Frozen, pinned in `PUBLICATION_MANIFEST.json` (`b8d9aca7`) | Release/submission go, target venue, author metadata, archive DOI |
| `Fixation-GLO v2_wx` (`paper/jomission_fixation_glo_v2_wx/main.pdf`) | Frozen at `2f8b1ac9`; `seed 2026` retired (no rerun) | 100/100 qualification decision, release/submission go, venue/metadata |
| `Fixation-OGLO` (`paper/jomission_fixation_oglo/main.pdf`) | Blind pre-unblinding draft (8 pp., blank metadata) | Keep pre-unblinding draft held until confirmation; optional `OGLO5_CONF_SEEDS_8` ruling |
| `Multiscale Propofol v8` (`paper/jomission_propofol_multiscale/main.pdf`) | Qualified draft (`v8`); `R1–R4` external data blocked | Release/submission go as non-clinical macaque computational + public empirical draft, or hold for `R1–R4` |
| `OGLO5_CONF_SEEDS_8` (`[4027..4034]`) | Locked; runner fail-closed (`--owner-authorized-single-shot`) | Single-shot authorization under `SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md` (`m=4` Holm) |

**Options for `OGLO5_CONF_SEEDS_8`:**
1. **(Recommended)** Authorize single-shot execution of `scripts/run_fixation_oglo_5area_prospective_confirm_v1.py` on locked `OGLO5_CONF_SEEDS_8` with `FF=2.35` as-is (`m=4` Holm floor `0.03125`), keeping empirical omission data firewalled.
2. Apply the `FF=2.20` trim in a new pre-execution amendment before authorizing single-shot execution.
3. Keep `OGLO5_CONF_SEEDS_8` locked until Fixation Automata R3–R6 follow-up rulings are complete.

**Hard holds unaffected:** `seed 2026` remains retired (no rerun); `seed 1377` remains unused; `/mnt/f/nwb-omission` remains locked pending a separate unblinding ruling.

---

## Decision 3 — Omission Implementation Decisions `D-OM-1/2/3` (`OPEN-86`)

Applies to future spiking omission implementation only; keeps `/mnt/f/nwb-omission` strictly firewalled (`empirical_omission_data_accessed = false`).

| ID | Choice | Option 1 (**Recommended**) | Option 2 | Option 3 |
|---|---|---|---|---|
| `D-OM-1` | Sequence distribution & violation rate | 85% predictable `AAAA`/`AAAB` + 15% omission probes with matched-history `R_3 O` control (matches `G-FIXATION-OGLO`) | 80/20 | 90/10 |
| `D-OM-2` | Sensory cue convention | Decouple visual/sensory cue from mechanical boat force (`k_v = 0.0`, consistent with `G-FIXATION-GLO`/`G-FIXATION-OGLO`) | Mechanical force perturbation only | — |
| `D-OM-3` | Temporal slot grid | Canonical `531 ms` / `500 ms` macaque GLO/OGLO grid (`OPEN-89`) | Scaled boat timescale `T_ISI = 0.60 s` | — |

**Recommendation:** Adopt Option 1 for all three (`85/15`, `k_v = 0.0`, `531 ms / 500 ms`) so `S5` and `S4` share identical protocol geometry.

---

## Decision 4 — `docs/OPEN.md` Blocker Register & `manifests/todo.json` Hygiene

Four legacy Nov 2026 entries are superseded by verified December 2026 state:

1. **Blocker Register row #6** ("Goals not ratified (item 33)"): `artifacts/goal_stack.md` was ratified by HN on 2026-12-07 (`G-1..G-7`). **Action:** retire row #6 as closed.
2. **Blocker Register row #8** ("JaxFNE version conflict: 0.5.8 vs 0.5.9"): superseded by `jaxfne >= 0.5.19` execution authority (`results/jaxfne_0519_migration.json`). Historical `0.5.8`/`0.5.9` receipts stay version-conditioned. **Action:** retire row #8 to archive.
3. **Blocker Register row #13** (`OPEN-44` and `OPEN-45` closed 2026-11-15): explicitly marked `"none; row removed at the next review"`. **Action:** remove row #13.
4. **`manifests/todo.json` row `JAXFNE-058-PROMOTION`** (`BLOCKED` by `OPEN-04`): superseded for current execution by `jaxfne >= 0.5.19`; its only open items are the `OPEN-04` append-only/resealed-field precedent ruling and the pre-existing `v21b_vectors.json` `UnicodeDecodeError` reader fix (`OPEN-77`). **Action:** mark `SUPERSEDED` (preserving `OPEN-04` and `OPEN-77` as standalone rows).

**Options:**
1. **(Recommended)** Retire rows #6, #8, #13 from the active Blocker Register (preserving archive/provenance lines) and mark `JAXFNE-058-PROMOTION` as `SUPERSEDED` (keeping `OPEN-04` and `OPEN-77` open).
2. Retire rows #6 and #13 only; keep row #8 and `JAXFNE-058-PROMOTION` open pending explicit `OPEN-04` ruling.
