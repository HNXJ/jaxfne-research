# JaxFNE-Research Manuscript Catalog (6 Programmes — 1 Active Folder per Draft)

Top-level `paper/` keeps **one active folder per drafted programme**; all 22 older/frozen lineages are preserved byte-identical under [`paper/_archive/`](./_archive/). Portfolio diagnostic evaluation: [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](../docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md).

## Active Programme Manuscripts

| # | Programme | Active Folder | Current PDF | State, Frozen SHA, Key Limitations & Holds |
|---|---|---|---|---|
| 1 | **LANSA (v6)** | [`paper/jomission_lansa_v6/`](./jomission_lansa_v6/) | [`main.pdf`](./jomission_lansa_v6/main.pdf) | **FROZEN (`a540020a`, verifier `b8d9aca7`)**; `P0–P19` + 28 Lean 4.28.0 theorems (`T1–T14`), blank metadata. Limitations: `P11` local-column theta gap, partial `P16`/`P18` attribution. Holds: owner metadata, venue, `main` push. *(Historical score: `99.25` at `a540020a`, not current quality estimate.)* |
| 2 | **LANSA-SCZ** | [`paper/jomission_scz/`](./jomission_scz/) | [`main.pdf`](./jomission_scz/main.pdf) | **QUALIFIED (`4fb2dc60`, verifier `b8d9aca7`)**; `SCZ-H0–H3`, `M1–M4`, `M3b`, `M3c`, `M2b` (`NULL_OR_INCONCLUSIVE` preserved), Lean `T1–T13`, blank metadata. Blocker: `SCZ-P0–P3` external validation held on `media-2.xlsx`. *(Historical score: `99.25` at `4fb2dc60`, not current quality estimate.)* |
| 3 | **Fixation-GLO** | [`paper/jomission_fixation_glo_v2_wx/`](./jomission_fixation_glo_v2_wx/) | [`main.pdf`](./jomission_fixation_glo_v2_wx/main.pdf) | **FROZEN (`2f8b1ac9`, `25/25` SHA-256 manifest, 15 pp.)**; blind `CONF_SEEDS_8` (`5R/3P/1F/1I`) + `PRED_CONF_SEEDS_8` Tier 2 (`5/6` confirmed, `P-D` unconfirmed, `U-2` `oos_rmse = 2.014 Hz`). Limitations: `P3 = FAILED`, weak top-down feedback (`≤ 0.124 Hz`), `4/6` sloppy FIM directions. Holds: owner decision packet `D1–D4`. *(Unscored post-freeze; stale pre-overhaul: `77.3` at `0eb0d40`.)* |
| 4 | **AGSDR** | [`paper/jomission_agsdr/`](./jomission_agsdr/) | [`main.pdf`](./jomission_agsdr/main.pdf) | **QUALIFIED (`4fb2dc60`, CRN/checkpoint fix `5da126c7`)**; `P0–P5e` (`0/5` Beat-All negative preserved), Lean 4.28.0 theorems. Holds: owner metadata, venue, `main` push. *(Historical score: `99.00` at `4fb2dc60`, not current quality estimate.)* |
| 5 | **Fixation-OGLO** | *(no manuscript yet)* | — | **3-Area Prospective Blind Confirm v1 Complete (`de7dcba5`; `OGLO_CONF_SEEDS_8` permanently retired, `7/7` admissible; `F1–F3` `p_Holm < 0.05`, `F4` 7/7 `8/8` `p_sf = 0.00781`, `q_BH = 0.00833`, discrete Holm floor `7/128 = 0.05469`) · 5-Area Stage 0 Complete (`dba0fbb9`, 480 LIF, `10/10` contrasts `8/8` `p_sf = 0.00781`, `p4 PFC E = 20.31–21.00 Hz` flagged)**. Open: empirical unblinding (`/mnt/f/nwb-omission` locked), 5-area Stage 1 tuning, `D-OM-1..3`, manuscript. |
| 6 | **Multiscale Propofol** | [`paper/jomission_propofol_multiscale/`](./jomission_propofol_multiscale/) | [`main.pdf`](./jomission_propofol_multiscale/main.pdf) | **Exploratory Draft v2 (`eac4e01f`)**; literature-constrained macaque model, non-clinical; `J8`/`J7` empirical unclosed. |

## Archived Historical & Frozen Lineages (`paper/_archive/`)

All 22 older drafts (`jomission_lansa`, `jomission_lansa_v2`..`v2_12`, `jomission_lansa_v3_herrera`, `jomission_lansa_v4_herrera`, frozen `jomission_lansa_v5`, `jomission_fixation_v1`..`v4`, `jomission_fixation_glo_v1`) are preserved intact in [`paper/_archive/`](./_archive/) for provenance and SHA-256 verification.
