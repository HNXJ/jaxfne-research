# LANSA P27: do the two gradients depend on the reference, the scale of power or the number of cells per layer?

Declared 2026-12-30, before any scored P27 run. Seeds 1601 to 1608, not used before for LANSA; no others are scored.

An outside reader of the draft raised two points. (1) The alpha/beta gradient of uncoupled noise depended on the reference, but the network at 1.75 mm was scored only against a reference
above the pia (at -0.70 or -0.80 of the thickness). A gradient could come from the reference. (2) The "uniform density" circuit has the same density at all depths, but the superficial layer
is thicker, so it still has 1.4 times as many superficial as deep cells. It does not test whether the gradients need more superficial cells.

## Runs

| circuit | definition |
|---|---|
| base | unchanged circuit of P22 |
| equal_counts | every cell type has the same number of cells in each layer; its total over layers is kept to rounding; connection probabilities unchanged |
| equal_counts_one_type | as equal_counts, and one inhibitory cell type (P22); scored with the layers' own dendrites and, as `equal_all`, with the same dendrites in all layers |

With equal counts the superficial layer has the lowest density, because it is the thickest. The numbers of recurrent inputs per cell change with the counts, as in the mouse circuit.
Simulation, dendrites, probes and electrode models are those of P25 and P26 at 0.2 ms, in jaxfne 0.5.17 on a processor; the drive is calibrated in every circuit.

## Readouts, from the same currents

| name | potential at each of the 21 contacts |
|---|---|
| pia, guide | minus the potential at -0.70 or -0.80 of the thickness (as before) |
| deep | minus the potential at +0.50 of the thickness, below the cortex |
| none | against a point at infinity |
| mean | minus the mean of the 21 contacts |
| csd | minus the second difference over neighbouring contacts, 19 inner contacts, compared with the same 19 depths of the template |

`r_ab` and `r_gm40` z-score each frequency over depth, so dividing a map by its maximum at each frequency cannot change them; only the mean over probes can. As a separate score, `r_ab_raw` and
`r_gm40_raw` correlate the depth profile of absolute power, averaged over the band, with the template's profile of relative power. The mean over 40 to 100 Hz is dominated by its lower part, so `r_ab_log` and `r_gm40_log` repeat this with the mean of log power, where every frequency has equal weight.

## Rules

A gradient counts as present if the 95% t interval of its score lies above zero with both electrode models, each gradient on its own.

| id | question | rule |
|---|---|---|
| Q1 | Does the network have the gradients with another reference? | present, for `none` and for `mean`, in base |
| Q2 | Does it have them in absolute power? | present in `r_ab_raw` and `r_gm40_raw`, pial reference, in base |
| Q3 | Are they present with equal counts? | present in equal_counts, equal_counts_one_type and equal_all, pial reference |
| Q4 | Do equal counts change them? | equal_counts minus base, `r_ab` and `r_gm40`, pial reference: "changed" if the 95% intervals exclude zero on the same side with both electrode models and the Holm-corrected p (two tests, line source) is below 0.05; "within the limit" if both 90% intervals lie within 0.10; both may hold; else "not settled" |

Reported without a rule: every score for every readout and circuit, for the network and for the same currents without cross-power between cells; the depth of the highest power in each band; the
CSD scores, because the template is a potential and not a CSD; the difference between the network and the same currents without cross-power; the numbers of inputs per E cell; rates that differ by more than 10% from base; the drive.

Whatever is not present is reported as such in the abstract or in the limits, and the title and claims are changed to fit. No seed is repeated, dropped or added after its scores are seen.

Limits: equal counts change the source of the field and the recurrent input together. In `equal_all` the layers still differ in thickness, wiring, rate targets and the site of the excitatory input, and
cables still end at the pia, which shortens superficial ones. The template was made from potentials with the reference of the recordings, so agreement with another
reference shows that the model's gradient does not come from the reference, not that the recordings would look the same.

An outside reviewer read this plan and the code before any scored run; the deep reference, the log-power scores, the added reports, the limits of `equal_all` and two tests follow from that.
