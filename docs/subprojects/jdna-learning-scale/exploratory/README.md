# Exploratory scans: depth and memory

Unreviewed work in progress. These runs chose settings; they test nothing. They use the small stand-in network
(5,184 cells carrying the learned input of a deeper network), the last one the full network, and development seeds 1 to 6 only. No limit was fixed
in advance. Tests 10, 11 and 13 ([SPEC_DEPTH.md](../SPEC_DEPTH.md)) asked three of these questions again with new seeds and fixed limits; everything else here still needs such a test before it is reported as a result.

`runs.json` holds every finished run, including the settings that failed. The programs are the ones that ran, with
local paths replaced by the words `RESEARCH`, `JAXFNE`, `SCRATCH` and `VENV`; put your own paths back to run them.

What the scans showed (sd is the swing of the network's rate; B is the extra firing of the partner group):

- With one learned input per level, the network is quiet at 12 levels (sd 0.5 Hz), bursts at first at 14 (sd above
  4 Hz) and bursts throughout at 16 and 20. More, weaker inputs per level (4 or 16) burst sooner.
- At 14 levels, raising the E to PV weight from 0.30 to 0.45 nS, with the PV current lowered to 167 pA, gave sd 0.6 Hz
  and B 2.8 to 3.4 Hz in three of three networks; two unpaired networks were quiet and did not recall. Test 10
  ([SPEC_DEPTH.md](../SPEC_DEPTH.md)) asks this again with new seeds.
- At 16 levels the same setting bursts at first; 0.525 nS with 164 pA was quiet in two networks, with B 1.8 to 2.7 Hz.
  At 20 levels nothing was both quiet and above 2 Hz.
- With 16 inputs per level at 14 levels, one stabiliser alone was not enough. 0.45 nS together with a 15 % spread of the
  PV current gave sd 0.8 Hz and B 2.4 to 2.6 Hz (one seed). With 55 inputs per level it gave sd 0.8 Hz and B 2.0 to
  2.2 Hz (one seed), so B sits at the limit of the tests.
- The last two scans stayed at 14 levels and 55 inputs per level. With 0.45 nS and 167 pA, two or three paired networks per setting:

  | Spread of the PV current | ceiling c | paired: sd (Hz) | paired: B (Hz) | unpaired: sd (Hz) |
  |---|---|---|---|---|
  | 15 % | 5 | 0.76 to 0.93 | 2.0 to 2.5 | 0.97, 1.06 (one network) |
  | 15 % | 5.5 | 1.02 to 1.17 | 2.5 to 3.4 | |
  | 20 % | 5 | 0.65 to 0.69 | 1.7 to 2.4 | 0.70 to 0.77 |
  | 20 % | 5.5 | 0.75 to 0.90 | 2.7 to 3.1 | 0.82 to 1.05 |
  | 25 % | 5.5 | 0.71 to 0.77 | 2.4 to 2.9 | 0.77 to 0.83 |

  Of these rows only the last had an sd below 1 Hz in every network (two paired, two unpaired) and B above 2 Hz in every paired network. It was picked from many settings; test 13 tried it with new seeds and 57 inputs.
  One setting with a weaker weight, 0.375 nS with 170 pA, a spread of 20 % and c = 5, also met both limits in two paired networks (sd 0.81 to 0.87 Hz, B 2.3 to 3.1 Hz); no unpaired network was run.
- The rule of the next point, which needs a trace of 1.0 in the partner cell, did not carry over to 55 inputs per level as it is: with a spread of 20 % and c = 4.5 the A-B byte reached only 1.7 to 1.8 and B 0.9 to 1.0 Hz (two networks).
- Full-speed change only when the partner cell's trace is at least 1.0, fading otherwise at 0.003 per spike, and a
  ceiling of 4: after 400 single cues to A, B, C and D in random order (100 each) the A-B bytes, mean of both
  directions, kept 72 to 73 % (present rule: 20 to 21 %), with sd at most 0.7 Hz. B was then 1.7 to 1.8 Hz, below the
  2 Hz of the tests (present rule: 0.6 to 0.8 Hz). Two seeds, 12 levels. Links between groups never paired rose slowly, to 0.2.
- The same rule at 14 levels with 0.45 nS, a fading rate of 0.001 per spike and a ceiling of 4 kept 86 and 87 % of the A-B bytes, with B 3.3 and 2.8 Hz (two networks). Test 11 uses this setting.

Protecting a pair at 14 levels with 57 inputs per level (`memory4` to `memory7`; 0.45 nS, 167 pA, fading rate 0.001 per spike, 400 single cues as above). No setting is ready for a test:

- With 60 rounds of training and a needed trace of 0.7 or 0.8 instead of 1.0, the A-B bytes stayed at 98 to 103 %, but the C-D bytes, never paired, grew to 1.2 to 1.7 and sd reached 1.0 to 2.0 Hz (six networks).
- With the needed trace of 1.0 and more rounds, a spread of 25 % (two networks per row):

  | c | rounds | sd after training (Hz) | sd after 400 cues (Hz) | A-B kept | C-D after |
  |---|---|---|---|---|---|
  | 3.8 | 240 | 0.76, 0.82 | 0.76, 0.83 | 86 to 87 % | 0.06 |
  | 4 | 150 | 0.74, 0.78 | 0.91, 0.93 | 86 to 87 % | 0.06 |
  | 4 | 240 | 0.98, 1.00 | 0.91, 0.98 | 86 % | 0.06 to 0.07 |
  | 4.5 | 120 | 0.80, 0.88 | 1.20, 1.38 | 86 % | 0.07 |
  | 4.5 | 240 | 1.35, 1.39 | 1.33, 1.47 | 85 to 86 % | 0.08 |

- With c = 4, 240 rounds, a wider spread and 96 instead of 24 cues per readout:

  | Rule, training | spread | networks | sd after 400 cues (Hz) | A-B kept | B after training (Hz) | B after 400 cues (Hz) |
  |---|---|---|---|---|---|---|
  | protecting, paired | 35 % | 6 | 0.77 to 1.01 | 87 % | 2.4 to 2.8 | 1.9 to 2.6 |
  | protecting, paired | 45 % | 3 | 0.77 to 0.91 | 87 to 88 % | 2.3 to 2.4 | 1.95 to 2.45 |
  | present rule, paired | 35 % | 3 | 0.46 to 0.54 | 15 to 16 % | 1.1 to 1.4 | 0.1 |
  | protecting, unpaired | 35 % | 3 | 0.87 to 0.93 | no pair | -0.1 to 0.2 | -0.04 to 0.2 |

  A wider spread lowers sd and B together, so it does not open a gap between the two limits.
- Two runs with 0.55 nS and 163 pA stopped at a check in `many.py`, which accepts only 0.45 nS and 167 pA. That setting was not measured.
- The sd of this small network may say little about the full one, whose cells share far less input (SPEC_DEPTH.md, limits of test 13). One full network has since been measured, in the next point.
- The full network (`full8.py`: all 14 levels, 1.01 billion plastic synapses, seed 4) with c = 4, 240 rounds, a needed trace of 1.0 and a spread of 25 %:

  | | trained | after 100 single cues | after 400 |
  |---|---|---|---|
  | sd (Hz) | 0.05 | 0.06 | 0.06 |
  | B (Hz) | 3.32 | 3.23 | 3.23 |
  | D (Hz) | -0.04 | -0.02 | -0.02 |
  | A-B byte | 3.300 | 3.286 (99.6 %) | 3.249 (98.5 %) |
  | C-D byte | 0.001 | 0.003 | 0.009 |

  It was far quieter than the small network with the same setting (sd 0.91 to 1.00 Hz) and kept more of the link (there 86 %). One network, no control. Test 15 asks this again.
