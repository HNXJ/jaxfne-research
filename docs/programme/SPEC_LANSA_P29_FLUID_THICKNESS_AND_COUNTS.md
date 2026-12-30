# LANSA P29: thickness of the fluid, and equal cell numbers under a brain surface

Declared 2026-12-30, after P28 and before any scored P29 run. Seeds 1801 to 1808, not used before for LANSA; no others are scored.

P28 found both gradients without a reference when cerebrospinal fluid lies above the pia, in a half-space or in a layer of 1 mm under an insulator (`r_ab` 0.65 and 0.61, line source), and alpha/beta reversed when an insulator lies on the pia
(-0.72). The layer of 1 mm was an assumption, and a thin layer must approach the insulator. P27 found that equal cell numbers in all layers lower gamma to about 0.1 with a pial reference in the uniform medium, but it was not scored with a
brain surface; without a reference it was 0.17 and 0.21. Questions:

1. How thick must the fluid be for the alpha/beta gradient to be present without a reference?
2. Do equal cell numbers lower gamma with a brain surface as well, and is gamma then present?

## Runs

Circuits base and equal_counts of P27, 0.2 ms; simulation, dendrites, probes, electrode models, media and scores as in P28. Views:

| medium | references |
|---|---|
| uniform, csf, layer (1 mm) | none, pia, shank, bipolar, csd |
| fluid of 0.1, 0.2, 0.5 and 2 mm under an insulator | none, bipolar, csd |

For every thickness the series has 13 reflections, as in P28.

## Rules

"Present", "with one electrode model", "reversed" and "not shown" as in P28.

| id | question | rule |
|---|---|---|
| U1 | From which thickness on has base alpha/beta without a reference? | the smallest of 0.1, 0.2, 0.5, 1 and 2 mm at which `r_ab` is present, given that it is present at every larger one too; "none" if it is not present at 2 mm |
| U2 | Do equal counts lower `r_gm40`? | equal_counts minus base, for none and shank in uniform, csf and layer: "lowered" if the 95% interval is below zero with both electrode models and the Holm-corrected p (six tests, line source) is below 0.05, else "not shown". Read only where gamma is present in base, else "no gradient to lower" |
| U3 | Which gradients does equal_counts have? | the four words, for none, pia and shank in uniform, csf and layer |

Reported without a rule: all other scores, the depth of the highest power, rates and drive.

What the paper will say: the thickness found in U1, as a condition of the statement that the gradient appears without a reference; below it, the word found there. If gamma is present with equal counts under any of the views of U3, the paper says
that unequal cell numbers strengthen gamma but are not needed for it there. If U2 is "not shown" in a view, the effect of cell numbers is limited to the others. Title and abstract are changed to fit. No seed is repeated, dropped or added
after its scores are seen.

Limits: as in P28. The fluid is a flat layer of one thickness; blood vessels, dura and the fluid in a recording chamber are not modelled.
