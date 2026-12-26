# LANSA P21: the spiking column with cables that end at the pia and depth in millimetres

Declared 2026-12-26 after P20 Q2 (passive, seed 1) and before any network run. P20 Q2 found that 85% of superficial and
41% of deep cables in the P6 to P19 projection end above the pia, 61% and 23% of them past the pial reference contact,
and that ending them at the pia turns the passive `r_ab` from -0.13 to +0.75. The same cables carry every published
cell-resolved network score, so those scores need the same check.

Seeds 1001 to 1005 (used by P8 to P19; no locked seed), wiring and geometry drawn per seed, drive calibrated with 8
iterations as in P18 `S1_PerSeedWiring_n8`, 5 s simulated, first 1 s dropped, JaxFNE 0.5.17 as in P18.
Host: HN's Mac, on the processor (JAX 0.11.2). The GPU host was named first; a one-arm trial there was cut off by a
restart of the Mac without its output being seen, and the host has been unreachable since. P18 ran on the GPU, so R0
also covers this change of processor.
No parameter is fitted to a spectrum. Nothing earlier is changed; P5 to P19 keep their records.

| arm | circuit | seen through |
|---|---|---|
| A | published, local wiring (0.20 mm) | published cables; cables ended at the pia |
| Au | published, unrestricted wiring | the same two |
| B | depth x 1.75 before wiring (mm, macaque V1), local wiring | cables ended at the pia, published lengths; lengths x 1.75 |
| Bu | as B, unrestricted wiring | the same two |
| A1, A05 | A with time step 0.1 and 0.05 ms, drive from A | as A |

Every arm: line-source (0.03 mm) and softened point (0.10 mm) operators, pial and guide-tube reference. Scores as in
P20, also against the V1 map alone. From the same currents, each with cross-cell terms (`network`) and without
(`self`); and the passive control at the run's own rates (`passive`).

Seven probes observe every run: one at the centre, as published, and six on a ring of 0.30 mm. Added on 2026-12-26 after
P20 Q1 and Q3 had shown that one line-source probe varies widely between places, and before any P21 result was seen.
The recorded maps are averages over many probes, so R1 to R4 use the mean of the seven column-normalised maps of a run.
R0 uses the centre probe, as P18 did; the centre probe is reported for every arm.

| id | question | rule (95% t interval, 5 seeds, pial reference) |
|---|---|---|
| R0 | Does the pipeline reproduce P18? | A, published cables, line source, seeds 1001 to 1003: each score within 0.05 of P18. If not, the difference is reported first and nothing is compared with P18. |
| R1 | Does recurrence improve the map? | `network` minus `self`, `ssim_100`, arm B, published lengths. Improves if the interval is above zero with both operators; worsens if below zero with both; otherwise not determined. |
| R2 | Does the motif survive correct depth? | Arm B, published lengths: intervals of `r_ab` and `r_gm40` both above zero, with both operators. |
| R3 | Is the time step small enough? | A1 and A05 against A: mean rates within 10% per population, and paired score differences below 0.05 in size. |
| R4 | Is superficial theta present? | Arm B: interval of `d_theta` above zero; compared with +0.10 (SD 0.06) across the 11 recorded areas. |

Four rules on one set of five seeds; no correction, so each is read as a description of this model.
The published lengths give deep cells an apical dendrite that stops short of layer 1 in a 1.75 mm cortex; the scaled
lengths keep the published proportions. Both are reported; R1, R2 and R4 use the published lengths.
Initial raster and final raster are those of the unchanged circuit A (P5, Figure 3); arm B adds its own raster.
