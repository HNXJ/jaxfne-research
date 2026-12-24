# Handout — 2026-12-23 (`HNXJ/jaxfne-research` & Companion `HNXJ/jaxfne`)

**Seal type:** Normal seal + immediate handout (`main` holds and active peer lanes remain open).  
**Host / Worktrees (scratch; canonical state is on remote):** `vlix` · `/home/hamm/.cache/claude-tmp/_jaxfne_research_math_work` (`dev`) · `/home/hamm/.cache/claude-tmp/_jaxfne_math_work` (`dev`).  
**Branches:** `HNXJ/jaxfne-research` `origin/main` @ `40b8d7a7e1b08016f4a8c37fb124b974ee3e565c` · `origin/dev` @ `7da3f14445d4c1b362b8db3cbb10f38f2bb5148d` (plus this handout commit).

## Done & Verified

1. **Final Propofol collaborator package integrated & promoted (`dev@40b8d7a7`, `main@40b8d7a7`):**
   - Redesigned dedicated page `site-src/pages/propofol.html` with inline SVG architecture diagram (`PK -> PD -> TC-RE & 4-Area NMM -> Observation -> Empirical Fit -> Identifiability & OED`), all 6 strongest figures (`fig1`, `fig6`, `fig9`, `fig12`, `fig16`, `fig17`), removed `loading="lazy"` (`scripts/build_pages.py:626`), fixed dashboard link wrapping (`dashboards/jomission/template.html:255`), de-jargoned `site-src/atlas.js` & figure scripts, updated `tests/test_pages_atlas.py`, and ran Playwright light/dark QA (390/768/1440 px, `issues: []` on 768/1440, 0 console errors).
   - `73 passed in 25.93s`; independent audit `ACCEPT`.
   - Promoted to `main@40b8d7a7`; GitHub Actions `pages` run `51432903837` **`success`**; live curl check verified HTTP 200, `<svg`, `fig1`/`fig17`, `jaxfne.readthedocs.io`, `PENDING_OWNER_MANUSCRIPT_RELEASE`, `fullname_hits=0`.
2. **Propofol polish integrated on `dev` (`dev@7da3f144`):**
   - Clarified `3.111 -> 1.531` / `11.723 -> 7.091` (vs. global `h_base` `2.247 / 9.597`) as the `b = 0.00 -> 0.50` body-weight allometric scaling ablation under causal pre-drug awake anchoring in `paper/jomission_propofol_multiscale/main.tex` and `docs/programme/EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md`.
   - Aligned `supplement.tex` date header to `Working Draft --- December 2026` (matching `main.tex`).
   - Cleaned non-rendered `OCMA Automata` / `Block 4b` comments in `scripts/build_propofol_v7_figure.py`.
   - Recompiled cleanly (`pdflatex` + `bibtex`, `main_undef=0`, `supp_undef=0`, `type3=0`, `fullname=0`, `jargon=0`, `json_prose=0`); `tests/test_pages_atlas.py` (`5 passed in 6.75s`); independent audit `ACCEPT`.
3. **Verified Deliverable PDFs (`HN` initials only):**
   - `HNXJ/jaxfne-research` `paper/jomission_propofol_multiscale/main.pdf` (`dev@7da3f144`): 23 pp., `4,919,866` B, SHA-256 `a582372035ce117374b7271c49ddee2f19b1ed999abc23b6c671aef6a20ebc31`
   - `HNXJ/jaxfne-research` `paper/jomission_propofol_multiscale/supplement.pdf` (`dev@7da3f144`): 3 pp., `225,375` B, SHA-256 `77cc72c6fa3a38365f9a50407f5f307f80cb148ccac72c3c23abca526bc181ad`
   - `HNXJ/jaxfne` `paper/source_to_field/main.pdf` (`main@b065907a`): 22 pp., `1,535,715` B, SHA-256 `558604281b1b5cdb0b4b0e7cecc89766bf2bffebc4cb10919e9d94e170ca5de5`
   - `HNXJ/jaxfne` `paper/source_to_field/supplement.pdf` (`main@b065907a`): 15 pp., `985,039` B, SHA-256 `0995c318ef18a1280972bc2cb2440b2ab9cf2d36a4bb5d64c1315a3de25b97b9`
4. **Live URLs:**
   - https://hnxj.github.io/jaxfne-research/propofol.html
   - https://hnxj.github.io/jaxfne-research/dashboard/#propofol
   - https://jaxfne.readthedocs.io/en/latest/
   - https://github.com/HNXJ/jaxfne-research
   - https://github.com/HNXJ/ocma

## Open / Owner-Held Queue

- Send Propofol collaborator email (`docs/programme/EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md`) with `R1–R4` primary-data request; release `MS-PROPOFOL-V8` (`PENDING_OWNER_MANUSCRIPT_RELEASE`, metadata-only on Pages).
- Authorize or revise Fixation-OGLO Stage 5 unsigned prospective confirmation spec (`OGLO5_CONF_SEEDS_8`, `m=4`).
- Omission empirical firewall (`/mnt/f/nwb-omission`, `D-OM-1..3`).
- Biophysical OED prospective confirmation (`9901–9930`).
- Frozen/qualified manuscript releases: LANSA v6 (`a540020a`), Fixation-GLO (`2f8b1ac9`, `D1–D4`), AGSDR (`4fb2dc60`), LANSA-SCZ (`4fb2dc60` + Mulvey 2025 `media-2.xlsx`).
- Optional `dev -> main` promotion if publishing `7da3f144` polish + peer Stage 5 / WX-Corresp / blind OGLO draft MS (`63bb1519`, `26d19a26`, `e7640f55`).

## Peer-Active Lane Note

- `agy.495d390e` currently holds `jomission/fixation_boat/*`, `jomission/fixation_oglo/*`, `docs/OPEN.md`, `docs/DASHBOARD.html`, and `manifests/{sealed_artifacts,test_tiers}.json` (including the pre-existing `test_results_coverage_registered` item on `results/fixation_boat/fixation_glo_wx_corresp_v1.json`). This handout avoids all files in that lane.

## Next Check on Resume

```bash
git fetch origin && git status -sb
git log --oneline -n 8 origin/dev
python -m pytest -q tests/test_pages_atlas.py tests/test_harness_guards.py
```
