# Open stack (blockers, holds, decision queue)

Owner: HN. Active blockers, holds, and firewalls. Verbatim pre-compaction snapshot (`7b540e2`, 109,414 B, incl. closed/ruled `OPEN-07..80`): [`OPEN_ARCHIVE_2026-11.md`](archive/OPEN_ARCHIVE_2026-11.md).

**Permanent Holds & Omission Firewall:**
- Empirical omission unblinding (`nwb-omission`) owner-locked; `empirical_omission_data_accessed = false`.
- `seed 2026` retired (no rerun); `seed 1377` unused until `S1–S8`; `OGLO5_CONF_SEEDS_8` (`4027..4034`) locked (`--owner-authorized-single-shot`).
- `V2_LOCAL_OPERATION` gate stays `FAIL`; never overwrite sealed artifacts.

| id | status | open | evidence | decides | next check |
|---|---|---|---|---|---|
| OPEN-01 | blocked | Tier-3 PV batteries (6 tests) declined (sealed) | `manifests/test_tiers.json` | HN | probe/host |
| OPEN-03 | blocked | `V2_LOCAL_OPERATION` FAIL (science result) | `manifests/current_state.json` | HN | science |
| OPEN-04 | open | Append-only vs 7 `resealed` (`OPEN-13,77`) | `manifests/sealed_artifacts.json` | HN | precedent |
| OPEN-15 | decision | VIP preset/equation mismatch (`OPEN-62`) | `docs/review/VIP_EQUATION_2026-11-14.md` | HN | rule VIP |
| OPEN-17 | open | Compile-cache trust (`~/.cache/jomission-jax`) | `docs/receipts/compile_cache_benchmark.json` | HN | accept/iso |
| OPEN-36 | decision | Laminar seal thresholds & Tahvili (`OPEN-38..40`) | `docs/laminar_motif/ITEM03_SEAL_PROPOSAL.md` | HN | amend spec |
| OPEN-37 | decision | JaxFNE version authority (`OPEN-41,67`) | `manifests/current_state.json` | HN | ratify |
| OPEN-43 | open | `current_state.json` program/task alignment | `manifests/current_state.json` | HN | align |
| OPEN-69 | partial | 7 scripts guarded; sealed EI compare open | `jomission/harness/seals.py` | HN | replace |
| OPEN-81 | open | LANSA `v6.2`: read, authors, AI, DOI, upload (`46,71,72,74,75`) | `works/lansa/info/biorxiv/README.md` | HN | upload |
| OPEN-82 | open | `H_CL1_T4` Paper-2 dipole spec (`OPEN-85`a) | `docs/manuscript_assessment/TWO_MANUSCRIPT_DEEP_ASSESSMENT_2026-12-08.md` | HN | auth spec |
| OPEN-83 | open | `G-FIXATION-GLO` 100/100 (`2026` retired; `85`b `1377`) | `works/fixation-glo/paper/main.pdf` | HN | qualify |
| OPEN-84 | open | Chen 2023 BSDC multi-animal TSV (`n>=2`) | `docs/laminar_motif/data/open38/SOURCE_MANIFEST.md` | HN | download |
| OPEN-86 | decision | Omission `OM-SPK-2B` push-only; `D-OM-2` cued conflict | `docs/subprojects/omission/OM_SPK_2B_RESULT_2026-12-27.md` | HN | rule |
| OPEN-87 | open | P3 archival of `results/viz/` & legacy files | `docs/archive/OPEN_ARCHIVE_2026-11.md` | HN | audit |
| OPEN-88 | decision | Phase 7: GLO Pages, `OGLO5_CONF_SEEDS_8`, unblind, `OPEN-43` | `docs/PROGRAMME_COVERAGE_MATRIX.md` | HN | rulings |
| OPEN-89 | open | Fixation R6 complete (`DMS v6`, `Parity v5`, `50/50` Lean 4); S5 confirm & unblind held. [`V6`](programme/SYNTHESIS_FIXATION_AUTOMATA_V6.md) · [`V5`](programme/SYNTHESIS_FIXATION_AUTOMATA_V5.md) · [`V4`](programme/SYNTHESIS_FIXATION_AUTOMATA_V4.md) · [`V3`](programme/SYNTHESIS_FIXATION_AUTOMATA_V3.md) · [`V2`](programme/SYNTHESIS_FIXATION_AUTOMATA_V2.md) · [`S5`](programme/SYNTHESIS_FIXATION_OGLO_5AREA_STAGE5_V1.md) · [`Spec`](programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md) · [`S6b`](programme/SYNTHESIS_FIXATION_OGLO_7AREA_STAGE6B_V1.md) · [`D5v2`](programme/SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md) · [`WX`](programme/SYNTHESIS_FIXATION_GLO_WX_CORRESP_V1.md) · [`Decomp`](programme/NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md) | `results/fixation_boat/fixation_unified_parity_v5.json` | HN | confirm FF |
| OPEN-90 | parked | Zhang 2025 parked until blind omission test | `docs/subprojects/zhang2025-spatial-predictive/README.md` | HN | post-omit |

Archived active/minor (`OPEN-02,05,06,12,18,20,27,32,34,35,42,47,48,63,66,76,79`) & closed/ruled (`OPEN-07..80`): [`OPEN_ARCHIVE_2026-11.md`](archive/OPEN_ARCHIVE_2026-11.md).
