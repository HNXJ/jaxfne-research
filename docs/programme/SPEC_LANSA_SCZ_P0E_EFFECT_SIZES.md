# SPEC_LANSA_SCZ_P0E: layer and cell-type pattern from effect sizes

**Status:** SEALED before the first scored run of the script below. New lineage beside `SPEC_LANSA_SCZ_P0_P3.md`, which is unchanged.

**Why a new lineage.** `SCZ-P0` needs group means, SDs and sample sizes. HN states (2026-12-28) that the table supplied is all there is. It gives Hedges' g ± SE per study, area, layer and marker. `SCZ-P0` therefore cannot run on it, and `SCZ-P1`–`P3`, which need density ratios, stay blocked.

**Exploratory.** Pooled values per layer were seen before this plan was written, with a cruder method. Every result is exploratory, whatever its interval, and must be reported so.

## Input

- One workbook, SHA-256 `2732cfcf2b471524467f3844723925997d56fbdbc86635514a25f3ed5f80173c`, sheet `All studies`. Kept outside the repository; neither its values nor results from them are committed until HN allows it. It fits the study cited as `mulvey2025scz` (inferred from content and file metadata, not confirmed as the published supplement).
- Only construct `protein_density` (cells positive for the marker). A lower count of marker-positive cells is not by itself cell death. The mRNA constructs are not used.
- Markers PV, CB and CR. SST has no neocortical density value and is not analysed.
- Areas. Primary: table label PFC. Secondary: PFC, BrA, ACC, PCC, A1, PT, V1, V2. Excluded: EC, Sub, PrS, PaS, CA1–4, DG, Amy, CN, Put, VSt, TRN, IC.
- Layer groups as in the model: superficial L2 and L3, middle L4, deep L5 and L6. L1 is left out. A layer group is the mean of whichever of its layers are reported, over all entries in the analysis areas; L5 and L6 often carry one shared value, which the mean leaves unchanged.

## Combining values

1. **Study.** Values are averaged within a study; the SE of an average is the average of the SEs (full dependence, conservative for that SE). Differences are formed within study and area first, then averaged.
2. **Cohort.** Studies naming the same single collection form one cohort (Stanley, Corsellis, Allegheny, Harvard, New South Wales) and are averaged by the same rule. A study naming several sources, another source or none is its own cohort; this assumes no shared donors and may understate the SE.
3. **Pooling.** DerSimonian–Laird random effects over cohorts with the truncated Hartung–Knapp SE, as in `jomission/lansa_scz.py` (`fit_hierarchical_lrr`). Two-sided p from t with k − 1 df. Intervals shown are unadjusted 95%. Fewer than 3 cohorts: not pooled; an unpooled member counts as p = 1 in Holm.

## Questions

| | Question | Quantity | Rule |
|---|---|---|---|
| Q1 | Is PV cell density lower in each layer group? | pooled g: superficial, middle, deep | lower if g < 0 and Holm-adjusted p < 0.05 over the three; else not settled |
| Q2 | Is the PV reduction larger in superficial than in deep layers? | g(superficial) − g(deep) | larger in superficial than deep if the 95% interval is below 0; else not settled |
| Q3 | Is the reduction larger for PV than for CB and CR? | g(PV) − g(CB) and g(PV) − g(CR), all-layer values | larger for PV if both are < 0 with Holm-adjusted p < 0.05 over the two; else not settled |

Q2 is the main question, because the model lowers PV only in superficial layers. **Similarity across layers is not tested:** from the reported SEs alone, a verdict within ±0.2 cannot be reached at any assumed correlation.

For a difference within a study the correlation of the two values is not reported. The analysis assumes 0.5 and repeats with 0 and 0.8; a verdict that changes is reported as not settled.

## Sensitivity

Leave out one cohort at a time; exclude studies the table rates at high risk of bias before forming cohorts; the secondary areas. Reported beside the main result; they do not replace it. Several of these sit at the floor of 3 cohorts.

## Not allowed

- No conversion of g to a percentage loss of cells, and no use of g to set cell counts or synaptic strength in the model. g is scaled by the spread between people, which the table does not give.
- No fit of the model to these data and no model run. Any later run needs HN's word.

## What each outcome means for LANSA-SCZ

- **Larger in superficial than deep:** with Q1 superficial also lower, consistent in direction with a superficial PV deficit. It does not show that deep layers are unaffected. Marker-positive density does not separate fewer cells from lower marker expression and says nothing about synaptic output.
- **Not settled:** these data do not decide which layers are affected more. The superficial-only perturbation is then a test of mechanism, not a picture of the disease, and the paper must say so.
- A Q1 or Q3 result that does not pass is not evidence of no reduction or no specificity.

## Outcome (added after the run at `b782ee40`; the plan above is unchanged)

All three questions: **not settled**, with the same verdicts in every sensitivity analysis. HN allowed pooled values, not study values, to be public (2026-12-28): `results/lansa_scz/scz_p0e_pooled_v1.json`. The paper states that the superficial-only perturbation is a test of mechanism.

## Output

Script `scripts/run_lansa_scz_p0e.py WORKBOOK OUT.json`, tests in `tests/test_lansa_scz_p0e.py` on made-up values with known answers. The script refuses a workbook with another hash and an output path inside the repository.
