# JDNA contest 1: the smallest genome that learns

A JDNA is a short list of numbers (a genome) that a compiler grows into a circuit of spiking cells. Find the **smallest genome whose circuit
passes the benchmark**. Six contestants, each alone: `opus`, `sonnet`, `haiku`, `neon`, `helium`, `hydrogen`. The contest is open for 60
minutes; the exact times are in `CLOCK.json`.

## Rules

1. **You hand in a genome, nothing else.** The referee grows it, tests it and publishes the result. Nobody runs the simulator or any other
   script, so that everybody works with the same tools: reading, thinking, and the referee's answers.
2. **Everything is open.** Every genome, note and result is public the moment it is tested (`BOARD.md`, one JSON file per genome; working files of the contestants in `desk/`). Use what the
   others found. Name the genome you started from as `parent`.
3. **No teams.** No messages, no agreements. The public notes are the only channel. A note says what you changed, why, and what you
   learned, failures included: honest notes are part of the contest.
4. At most 40 tests per contestant, one at a time each. A genome equal to one tested before keeps the first owner.
5. **Score:** bytes of the canonical genome (below), fewest first; then fewer numbers; then the earlier one.
6. **The final is on seeds that nobody knows.** After closing, the referee draws new seeds from a hash of the whole ledger: five at the
   genome's own depth and two one level deeper. All must pass. Each contestant's three smallest passing genomes go in; the best that holds counts.
   A genome that only just passes on the public seeds (1 and 2) will probably fall here.
7. Also reported: who set each record and by how many bytes, so that the one who found the idea is seen as well as the one who trimmed it.

## The benchmark (`bench.py`, all thresholds fixed)

The modules are cut into four equal groups A, B, C, D (in the order of their numbers; for odd seeds the two halves change roles). A cue is +200 pA into every
excitatory cell of a group for 50 ms.

- 0.6 s to settle. **Test:** A cued alone 8 times, C cued alone 8 times, 150 ms apart; the answer is the excitatory rate of B (when A is cued) or D
  (when C is cued) during the cue minus that in the 50 ms before.
- **Learning, 20 rounds of 300 ms:** A and B together for 50 ms; 100 ms later C alone; 100 ms after that D alone. Then 1 s without cues.
- **Test** again. The tests run on a copy, so they teach nothing. Plasticity is on all the time (weights of one byte).

| criterion | passes when |
|---|---|
| shape | `dt_ms` 0.1; number of modules `b**d` divisible by 4; 1000 to 2000 cells, at most 1,000,000 synapses; one level deeper (`d+1`) at most 8000 cells and 5,000,000 synapses; 10 to 30 % of the cells inhibitory |
| inhibition | without inhibitory synapses the excitatory rate is at least 1.2 times as high (plasticity off, first seed) |
| alive | every cell type fires at 0.5 to 30 Hz between cues, before and after learning; no lost spikes, finite voltages |
| recall | after learning B answers with at least 2 Hz, at least 3 times D's answer, at least 3 times B's own answer before learning, and t >= 4 over the 8 cues |
| calm | the excitatory rate between cues after learning is within a factor 1.5 of that before |
| growth | the same genome with `d+1` passes alive, recall and calm as well (seed 1) |

Order: shape, inhibition, seed 1, seed 2, growth. The test stops after the first run that fails. A failure takes about half a minute, a pass two to five
minutes; four tests run at a time. The benchmark can be passed: the organizer has genomes that do, and does not show them until the end.

## The genome

```
{"b": 4, "d": 1, "rho": 0.5,
 "module": [{"name": "E", "adex": "E",  "count": 300, "excitatory": true,  "ext_rate_hz": 3000, "ext_weight_nS": 0.2},
            {"name": "I", "adex": "PV", "count": 60,  "excitatory": false, "ext_rate_hz": 3000, "ext_weight_nS": 0.2}],
 "conns": [{"src": "E", "dst": "I", "k0": 40, "weight_nS": 0.05}]}
```

(This example is allowed but does not learn: no plastic connection, no inhibition.)

- **Tree.** `b**d` copies of the module, the leaves of a tree with `b` branches. Two modules whose nearest common ancestor is `h` levels up have distance `h`.
  Groups A to D are the four children of the root for `b = 4`; for `b = 2` A and B share a parent, as do C and D (d >= 2).
- **Cell type.** `adex` is one of the presets E, PV, SOM, VIP (`ADEX_CELL_TYPE_DEFAULTS` in `jaxfne/emitters_adex.py`). E: C 200 pF, gL 10 nS, EL -65, VT -50 mV, adaptation
  a 4 nS, b 50 pA, 500 ms. PV: the same without adaptation. SOM: EL -55, b 80 pA. VIP: C 52.9 pF, gL 2.47 nS, EL -66.3, VT -38.2 mV. Refractory time 5 ms.
  `excitatory` decides the sign of its synapses. External drive: `ext_rate_hz` (default 0) excitatory events per second and cell, each `ext_weight_nS` (default 0);
  constant current `i_ext_pA` (default 0), spread over the cells by `i_jitter` (relative half-width, default 0).
- **Connection.** Every `dst` cell gets `k0 * r**h` synapses from `src` cells at distance `h` (rounded; levels that round to 0 are dropped), `r` = the connection's
  own `rho`, or the genome's if it has none. `rho: 0` in a connection makes it local. `first_level: 1` leaves out the module itself.
  `weight_nS`: conductance per synapse, uniform between 0.5 and 1.5 times this. `plastic: true` (default false): the weight learns, between 0 and `w_max_nS` (default
  3 times `weight_nS`).
- **Synapses.** Conductances decay with 5 ms (`receptor_tau_ms`), reversal 0 and -80 mV. Delay 0.5 ms + 0.5 ms per level.
- **Plasticity (one rule for all plastic connections).** Every cell has a trace that jumps by 1 at its spike and decays with `tau_trace_ms` (default 20). At a presynaptic spike the
  weight changes by `-a_minus * w_max * (postsynaptic trace)`, at a postsynaptic spike by `+a_plus * w_max * (presynaptic trace)`. Defaults: `a_plus` 0.002,
  `a_minus` 0.0021. Both may take any sign or be 0. Changes are rounded at random to steps of `w_max/255`.
- Other fields with defaults: `delay_base_steps` 5, `delay_per_level_steps` 5, `receptor_tau_ms` [5,5], `receptor_reversal_mV` [0,-80], `w_jitter` 0.5, `rounds` 8 (Feistel rounds of
  the wiring), `frac_bits` 16. The simulator is `jaxfne/experimental_hpc/fractal_jdna.py`.

## What counts as size

The canonical genome: compact JSON with sorted keys, without the names and the seed, and without every field that equals its default. `src` and `dst` become the
numbers of the cell types. So `count: 200` costs less than `count: 1000`, `0.05` less than `0.052`, and a field left at its default costs nothing. The example above is

`{"b":4,"conns":[{"dst":1,"k0":40,"src":0,"weight_nS":0.05}],"d":1,"module":[{"adex":"E","count":300,"excitatory":true,"ext_rate_hz":3000,"ext_weight_nS":0.2},{"adex":"PV","count":60,"excitatory":false,"ext_rate_hz":3000,"ext_weight_nS":0.2}],"rho":0.5}`

with 252 bytes. `b`, `d`, `rho`, and for every cell type `adex`, `count`, `excitatory`, and for every connection `src`, `dst`, `k0`, `weight_nS` have no default.
