# LANSA P29: thickness of the fluid, and equal cell numbers under a brain surface

Declared 2026-12-30, after P28 and before any scored P29 run. Seeds 1801 to 1808, not used before for LANSA; no others are scored.

P28 found both gradients without a reference when cerebrospinal fluid lies above the pia, in a half-space or in a layer of 1 mm under an insulator (`r_ab` 0.65 and 0.61, line source), and alpha/beta reversed when an insulator lies on the pia
(-0.72). The layer of 1 mm was an assumption, and a thin layer must approach the insulator. P27 found that equal cell numbers in all layers lower gamma to about 0.1 with a pial reference in the uniform medium, but it was not scored with a
brain surface; without a reference it was 0.17 and 0.21. Questions:

1. How thick must the fluid be for the gradients to be present without a reference, and with the shank as reference?
2. Do equal cell numbers lower gamma with a brain surface as well, and is gamma then present?

## Runs

Circuits base and equal_counts of P27, 0.2 ms; simulation, dendrites, probes, electrode models, media and scores as in P28. Views:

| medium | references |
|---|---|
| uniform, csf, layer (1 mm) | none, pia, shank, bipolar, csd |
| fluid of 0.1, 0.2, 0.5 and 2 mm under an insulator | none, shank, bipolar, csd |

`shank` is the mean potential along the probe from the lowest contact to 1 mm above the pia, as in P28; under a fluid of another thickness it ends at the top of the fluid (trapezoidal rule, sampled at the contact spacing or finer).

For every thickness the series has 13 reflections, as in P28.

## Rules

"Present", "with one electrode model", "reversed" and "not shown" as in P28.

| id | question | rule |
|---|---|---|
| U1 | From which thickness on has base each gradient, for none and for shank? | the smallest of 0.1, 0.2, 0.5, 1 and 2 mm at which it is present, given that it is present at every larger one too; "none" if it is not present at 2 mm. The word at every thickness is listed |
| U2 | Do equal counts lower `r_gm40`? | equal_counts minus base, for none, pia and shank in uniform, csf and layer: "lowered" if the 95% interval is below zero with both electrode models and the Holm-corrected p (nine tests, line source) is below 0.05, else "not shown". Read only where gamma is present in base, else "no gradient to lower" |
| U3 | Which gradients does equal_counts have? | the four words, for none, pia and shank in uniform, csf and layer |

Reported without a rule: all other scores, the depth of the highest power, rates and drive.

What the paper will say. By outcome:

- U1: the thickness found, as a condition of every statement that a gradient appears without a reference or with the shank, and the word at each thinner one. If it is 0.1 mm, the paper says that no lower limit was found. If it is "none", or if the words change
  back and forth with thickness, the paper says that the gradient is not stable against the thickness and lists the words.
- U2 and U3 are read together for each view. Lowered, and gamma present with equal counts: unequal cell numbers strengthen gamma there, but are not needed for it. Lowered, and gamma not shown or with one electrode model: gamma was not shown (or depends on the
  electrode model) without unequal cell numbers there. Lowered and reversed: unequal cell numbers are needed for its direction there. U2 "not shown": no effect of cell numbers was shown there, whatever U3 says. "No gradient to lower": not testable there.
  A statement without a named view is made only if all nine views agree.
- U3 for alpha/beta: the word found, by view.
- If base differs in a word from P28 in the same view, both series are reported, and the statement is limited to what both show.
- Groups of cells whose rate differs by more than 10% between the circuits are named, and the effect is then described as that of cell numbers with these rates.

Title and abstract are changed to fit. No seed is repeated, dropped or added after its scores are seen.

Changes before any scored run, after an outside review: the shank and gamma in U1, the pial reference in U2, one wording per outcome, the check of the rates. The unscored trial run (seed 3) used the code before these changes.

Limits: as in P28. A reference at infinity cannot be had in an experiment; the shank stands for what can. The fluid is a flat layer of one thickness; blood vessels, dura and the fluid in a recording chamber are not modelled.
