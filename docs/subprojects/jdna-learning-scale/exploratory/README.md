# Exploratory scans: depth and memory

Unreviewed work in progress. These runs chose settings; they test nothing. They use the small stand-in network
(5,184 cells carrying the learned input of a deeper network) and development seeds 1 to 3 only. No limit was fixed
in advance. A preregistered test with new seeds must follow before any of this is reported as a result.

`runs.json` holds every finished run, including the settings that failed. The programs are the ones that ran, with
local paths replaced by the words `RESEARCH`, `JAXFNE`, `SCRATCH` and `VENV`; put your own paths back to run them.

What the first two scans showed (sd is the swing of the network's rate; B is the extra firing of the partner group):

- With one learned input per level, the network is quiet at 12 levels (sd 0.5 Hz), bursts at first at 14 (sd above
  4 Hz) and bursts throughout at 16 and 20. More, weaker inputs per level (4 or 16) burst sooner.
- At 14 levels, raising the E to PV weight from 0.30 to 0.45 nS, with the PV current lowered to 167 pA, gave sd 0.6 Hz
  and B 2.8 to 3.1 Hz. One seed.
- At 16 inputs per level nothing passed. A 10 % spread of the PV current came closest (sd 1.7 to 1.9 Hz, B above 4 Hz).
- Full-speed change only when the partner cell's trace is at least 1.0, fading otherwise at 0.003 per spike, and a
  ceiling of 4: after 400 cues of A alone the A to B link kept 72 to 73 % of its strength (present rule: 20 to 21 %),
  with sd at most 0.7 Hz. Two seeds, 12 levels. Links between groups never paired rose slowly, to 0.2.
