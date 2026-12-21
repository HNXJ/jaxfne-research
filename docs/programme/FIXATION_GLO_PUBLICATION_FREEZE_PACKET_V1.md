# Fixation-GLO — Scientific Freeze, Publication-Readiness Package & Owner Decision Packet (v1)

- **Freeze Baseline SHA:** `02a5072489ca9be520b20111fa1a6f3951ff8b60` (`HNXJ/jaxfne-research@dev`)
- **Programme Status:** **`SCIENTIFIC_CONTENT_FROZEN_PUBLICATION_PREPARATION`** (no further simulation or scientific revision loops)
- **Provenance Manifest (SHA-256 Verified):** `paper/jomission_fixation_glo_v2_wx/FREEZE_PROVENANCE_MANIFEST_V1.json` (`25` locked artifacts)
- **Frozen Manuscript PDF:** `paper/jomission_fixation_glo_v2_wx/main.pdf` (`15` pages, `2,234,475` bytes, `0` unresolved refs/citations, blank `Author`/`Title` PDF metadata)
- **Hard Holds Active:** Omission firewall `LOCKED` · `Fixation-OGLO` `LOCKED` · Author/affiliation metadata `BLANK` · `origin/main` push, publication, and external communication `HOLD`

---

## 1. Final PDF / Source / Receipt Correspondence Verification

Mechanical verification (`pdfinfo`, `pdftotext`, `sha256sum`) passed after the final `main.tex` edit:
- **Zero unresolved citations or cross-references** (`??` / `[?]` absent across all 15 rendered pages).
- **Blank metadata verified** (`\author{}`, `\date{}`, empty PDF `Author` field).
- **Post-edit Discussion sync confirmed verbatim in PDF text:** `predominantly indirect`, `0.0625` (`P-D` unconfirmed), `0.877` / `0.919` (`PRED_CONF_SEEDS_8` within-seed `r`/`ρ`), `2.014` (`oos_rmse_hz`), `7.37` (`U_Joint_Rep3_FastSTD`), `2.053` (`CONF_SEEDS_8` `STD × Context` interaction), and the 4th Intro tier (`Remaining biological and identifiability limitations`).
- **Frozen SHA-256 Ledger:** All 25 source, PDF, figure, receipt, spec, runner, module, and Lean 4.28.0 proof artifacts hashed and mechanically checked in `tests/test_fixation_glo_orig_replication.py`.

### Retired Seed Ledger (Mechanically Locked)
| Seed Set | IDs | Status | Scope |
|---|---|---|---|
| `DEV_SEEDS_8` | `2018..2025` | Development only | Model selection, Blocks 9–11 mediation / surfaces / seed-aware `U-1` |
| `seed 2026` | `2026` | **Permanently retired** | Autonomous spiking control, spectral bridge, `D1` pass, `D2_det M5a` fail |
| `CONF_SEEDS_8` | `2027..2034` | **Permanently retired** | Single-shot GLO replication (`5R/3P/1F/1I`), `2×2` double dissociation & antagonism |
| `PRED_CONF_SEEDS_8` | `2035..2042` | **Permanently retired** | Single-shot Tier 2 predictions (`12/12` admissible, `5/6` confirmed, `P_D` unconfirmed) |

---

## 2. Concise Experimental Prediction Summary (Computational vs. Biological Validation)

*Every prediction below has been evaluated strictly in a 288-neuron conductance-based LIF hierarchy (`B8_A_GainMatched_DualSign`). **Zero** predictions have been tested in vivo yet; biological validation requires independent empirical experiments.*

| Manipulation | Computational Status (`PRED_CONF_SEEDS_8`, `n = 8`) | Predicted Cortical / Empirical Observable | Falsifier in Vivo |
|---|---|---|---|
| **SOA** (`P-A`: `0.5 / 1.0 / 2.0 s`; unseen `0.75 s`) | **`CONFIRMED`** — `V1 LO` decays monotonically (`+3.54 → +1.59 → +0.39 Hz`); `PFC GO` shows **bandpass** (`+1.12 → +2.22 → +0.16 Hz`, `p_Holm = 0.0313`; unseen `0.75 s` = `+3.45 Hz`). | Fast SOA elevates early-visual local oddball responses while blunting higher-order global oddball responses relative to intermediate SOA (`~0.75–1.0 s`). | Monotonic decrease of higher-order GO with SOA, or non-monotonic `V1 LO`. |
| **Repetition Count** (`P-B`: `N_rep = 3 / 4 / 6`) | **`CONFIRMED`** — `PFC GO` drops steeply with longer trains (`+3.53 → +2.22 → +0.73 Hz`, `p_Holm = 0.0156`). | Shorter standard trains (before full cascade saturation) yield larger `P_N` global oddball responses than extended 6-item trains, while `V1 LO` stays flat. | Monotonically increasing or flat `PFC GO` from `N_rep = 3` to `6`. |
| **ITI** (`P-C`: `0.5 / 2.0 / 6.0 s`; unseen `1.0 s`) | **`CONFIRMED`** — Short `ITI` suppresses `PFC GO` (`+1.39` vs `+2.22 Hz`, `p_Holm = 0.0078`); long `ITI` (`+2.37 Hz`) descriptive only (no equivalence claimed). | Compressing intertrial gap below the slow contextual recovery timescale reduces global oddball contrast via cross-trial trace carryover. | Enhanced `PFC GO` at `0.5 s` ITI relative to `2.0 s` ITI. |
| **Synaptic Recovery `τ_STD`** (`P-D`: `0.25 / 0.65 / 1.50 s`) | **`UNCONFIRMED`** — 3/4 contrasts confirmed (`p_Holm = 0.0313`), but `FastSTD − Nom PFC GO` (`+1.013 Hz [−0.428, +2.453]`) reached `p_Holm = 0.0625`. Preserved verbatim. | Pharmacological/genetic acceleration of presynaptic depression recovery reduces `V1 LO` while tending to spare or boost `PFC GO` (opposite-sign sensitivity). | Same-sign suppression or enhancement of both `V1 LO` and `PFC GO`. |
| **Joint Perturbation** (`U_2`: `N_rep = 3, τ_STD = 0.35 s`) | **Directional `CONFIRMED` / linear magnitude failed** — `PFC GO = +7.37 Hz` vs linear prediction `+4.20 Hz` (`oos_rmse = 2.014 Hz` vs `train_rmse = 0.381 Hz`). | Combining short trains with fast adaptation recovery produces **superlinear** amplification of global oddballs beyond the sum of individual effects. | Sub-additive or negated global oddball response under joint perturbation. |

---

## 3. Preserved Limitations & Separate Future Research Opportunity

**Preserved in the frozen manuscript (no blockers to submission):**
- `P-D = UNCONFIRMED` (`p_Holm = 0.0625`), `U-2` quantitative linear OOS failure (`oos_rmse = 2.014 Hz`), `P3 = FAILED` (`V1 S − M = −0.147 Hz`), `P6/P8/P9 = PARTIAL`, `P10 = INCONCLUSIVE`, `D2_det M5a = 0.547`, `H3a M5c = 0.582/0.512`, `3-eq R² = −0.549`, `1-param collapse R² = 0.441/0.383`, weak top-down feedback (`≤ 0.124 Hz`), and `4/6` sloppy Block 11 parameters (`tau_STD` lower-bounded only; `D3` locally D-optimal within the evaluated 9-condition space).

**Separate future research opportunity (non-blocking, unstarted):**
- **`FUTURE-GLO-NONLINEAR-JOINT-AMP`:** Mechanistic characterization of the superlinear joint-perturbation amplification observed in `U_Joint_Rep3_FastSTD` (`+7.367 Hz` observed vs `+4.197 Hz` linear `cos(h_pen, h_fin)` extrapolation), to be launched only as a new pre-registered lineage with fresh seeds.

---

## 4. Consolidated Owner Decision Packet

| ID | Decision Required | Options & Recommendation | Current Hold State |
|---|---|---|---|
| **D1** | **Authorship, affiliations, funding & acknowledgements** | Supply exact `\author{}`, `\date{}`, and acknowledgement text for `main.tex` (currently blank per policy). | **BLANK / HELD** |
| **D2** | **Publication venue & preprint target** | **(Recommended)** bioRxiv preprint using the frozen 15-page PDF once D1 is supplied, followed by journal formatting (e.g., *Nature Communications* / *eLife* / *PLOS Computational Biology* / *Journal of Neuroscience* style). | **NOT AUTHORIZED** |
| **D3** | **`origin/main` promotion** | Explicitly authorize promotion of the exact target commit SHA to `origin/main` (per-SHA rule). | **BLOCKED (dev only)** |
| **D4** | **Next research lineage (optional, post-freeze)** | Choose separately when ready: (a) open `FUTURE-GLO-NONLINEAR-JOINT-AMP` on fresh seeds, (b) address `P3` laminar `V1` enrichment, or (c) unlock `Fixation-OGLO` / empirical omission transfer. | **LOCKED / UNSTARTED** |
