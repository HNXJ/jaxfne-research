# Gate G2, first run: fail

2026-12-23. Criteria: [G2_SPEC.md](G2_SPEC.md) at commit `d5340d3d`, before any training or test circuit was simulated. Scored once: [g2_result.json](results/g2_result.json). jaxfne `bdbec1f4`.

**Verdict: fail.** The solver names the changed mechanism well, but calls too many unchanged circuits changed.

| | Criterion | Result | |
|---|---|---|---|
| C1 | right answers at size 1.4 at least 0.60 | 256 of 280, 0.91 (0.88 to 0.94) | met |
| C2 | lower bound of every recall above 0.25 | lowest: delay, 26 of 40, bound 0.50 | met |
| C3 | false alarms at most 0.25 | 24 of 80, **0.30** (0.21 to 0.41) | **not met** |
| C4 | shuffled changes below 0.20 | 0.11 | met |
| C5 | nominal label of sham pairs below 0.20 | 0.07 | met |

- In the sham pairs, also unchanged, 101 of 280 (0.36, 0.31 to 0.42) were called changed. The false alarms are no accident of 80 pairs.
- What they were called: "delay" in all 24 test pairs and in 100 of the 101 sham pairs.
- At size 1.2: 222 of 280 right, 0.79 (0.74 to 0.84).
- Brier score 0.27 over all pairs; the best constant answer gives 0.875. For unchanged pairs alone it is 0.45.
- The current steps help: 57 changed pairs were right only with them, 30 only without them (exact McNemar p = 0.005). At size 1.4 there is little left to gain (0.91 against 0.90).
- All 14 errors on the delay at size 1.4 were "no change". My prediction that the delay cannot be found was wrong: 26 of 40 were right. Excitation onto excitatory cells and inhibition onto excitatory cells were mistaken for each other in 8 of 80 pairs.

The design changes before a second run on new circuits, which gets its own criteria.
