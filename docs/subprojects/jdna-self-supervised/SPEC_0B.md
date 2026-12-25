# Stage 0b: a corrected control

Written after stage 0 (seeds 1 to 10) and before its own run on seeds 11 to 20. Stage 0 keeps its verdict, "not confirmed".

**The flaw.** S compares links from A, B, C with the link from E. After permuting, A, B and C are each 1/6 of the first items and E is 1/2, so the backward probabilities differ and S cannot be 0 for the target-gated rule. For the source-gated rule S is 0 on average, but the limit of 0.1 for every single seed ignored sampling noise.

**The test.** For both gated rules, take all 16 links from a first item (A, B, C, E) to a second item (D, F, G, H), in the ordered and in the permuted stream. Average each link over the 10 seeds and divide by c, the mean weight of the ordered links whose own probability is 1. Compare with the probabilities of the design:

| Stream | Backward P(i, given j) | Forward P(j, given i) |
|---|---|---|
| ordered | A, B, C→D 1/3; E→F, G, H 1; others 0 | A, B, C→D 1; E→F, G, H 1/3; others 0 |
| permuted | 1/6 from A, B, C; 1/2 from E | 1/2 to D; 1/6 to F, G, H |

**Limits.** In each stream the largest deviation from the rule's own probability is ≤ 0.1, and the largest deviation from the other probability is > 0.2. The limits of stage 0 on R hold again for every seed in the ordered stream, for all three rules.

**Decision.** All met: derivation confirmed. Otherwise not confirmed. Everything else is as in stage 0. This control was chosen after seeing seeds 1 to 10.
