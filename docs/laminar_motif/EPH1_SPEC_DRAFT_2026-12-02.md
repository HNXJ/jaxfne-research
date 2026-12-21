# EPH-1 physics and protocol: DRAFT, not sealed (2026-12-02)

Lineage SCI-LANSA-EPH-1, parent SCI-LANSA-T8B (reference = t8b_ref layout, seeds 1-3). Hypothesis H06: ephaptic
coupling enhances, stabilizes, disrupts or leaves unchanged the motif. Owner decision 2026-12-02: opt-in coupling in
the JaxFNE AdEx kernel (`EPH1_P0A_CODE_READ_2026-12-02.md`); owner rulings in section 6. Order per RESEARCH_SCOPE R5:
Q -> Phi under declared geometry, conductivity, reference and boundaries, then feedback. No symbol may be chosen by a
LANSA score. Symbol note: the polarization gain is K_eph,c (code `K_E` in `caminos_stack.py` is the E in-degree).
Revision 13 (2026-12-03); revisions 2-13 and their receipts in the revision log at the end.

## 1. Chain (one step, lag 1)

Axis: z positive toward the pia everywhere in this file; z = -depth_rel_L4 x T (depth_rel_L4 is negative superficial).
Apical offsets d > 0, basal d < 0.

1. Source. For each E cell i and receptor r, the signed synaptic current at the actual membrane potential:
   I_ir(t) = g_ir(t) (E_r - V_i(t)) (pA; positive = inward, depolarizing), using the cell's whole conductance on
   that receptor channel, recurrent and external Poisson input alike. I_ir leaves the extracellular space at the
   synaptic planes z_soma + d (weights w, section 4, "Synaptic planes") and returns at the soma plane: a sink of
   w I_ir at each synaptic plane and a source of I_ir at the soma (inhibitory currents, I < 0, swap them with no
   extra sign). Far from the planes this is the dipole p_i = -sum_r sum_planes w d I_ir (p points from sink to
   source). ASSUMED (standard reduction): only E (pyramidal) cells form sources; PV and SOM form none.
2. Field. Homogeneous, isotropic, infinite volume conductor of conductivity [sigma] (S/m); no boundaries; reference
   at infinity. Sources: each plane of module m is a thin uniform disc of radius [R_m] at z_m + d (somata at z_m;
   ASSUMED thin sources) with current density s = Q / (pi R_m^2), s > 0 for a source. On the axis, with
   Delta = z_obs - z_disc:
   Phi(Delta) = (s / 2 sigma)(sqrt(R^2 + Delta^2) - |Delta|),
   E_z(Delta) = -dPhi/dz_obs = (s / 2 sigma)(sgn Delta - Delta / sqrt(R^2 + Delta^2)), discontinuous by s / sigma.
   Observers: cells of module k are spread uniformly over the slab a_k < z < b_k (z in um, pia-positive, thickness
   h_k = b_k - a_k, section 4); the field a cell receives is the slab average, exact for this kernel:
   mean E_z = sum over discs [Phi(a_k - z_disc) - Phi(b_k - z_disc)] / h_k, with Phi(Delta) as above (ASSUMED:
   uniform depth spread, on-axis field for all cells of a module).
3. Membrane. E cell j of module k receives the equivalent current
   I_eph,j(t + lag) = alpha gL_j K_eph,E E_axis,k(t), E_axis = -E_z (the component from the apical dendrite toward
   the soma; a pial-anode field, pointing down, depolarizes the soma, Radman 2009). K_eph,c is the somatic
   polarization per unit uniform field (mV per V/m = mm). In a passive membrane at rest this shifts V by
   alpha K_eph E_axis; with total conductance G_tot by alpha K_eph E_axis gL / G_tot. alpha = 1 is the physical
   coupling; alpha = 0 is off. PV and SOM: K_eph = 0 (section 4).

Far-field limit (valid for |Delta| much larger than d, i.e. between modules only; inside a slab d of about 80 um is
comparable to R_m of 124-198 um). A disc carrying dipole moment P (A m) per pi R^2 at Delta below the observer gives
E_z = P / (2 pi sigma (R^2 + Delta^2)^{3/2}) along p, the single-dipole axial field 2p / (4 pi sigma r^3) as
R -> 0. Its Delta -> 0 value is not the field inside the module: there the planes act separately.

## 2. Engine primitive requested from JaxFNE

JaxFNE owns the implementation of the primitive; jomission owns the geometry (R and C), the intervention and the
interpretation (owner ruling, section 6).

`simulate_adex(..., source_feedback={"R": [M, N, n_r], "C": [N, M], "lag_steps": 1})`, M = source channels, one
per (module, plane): the soma plane and each synaptic plane of each module (3 modules x 4 planes, 12 channels;
section 4).
q(t) = sum_r R[:, :, r] @ I_r(t) (pA, extracellular source current per channel; R dimensionless). For an E cell j
of module m and receptor r, R carries +1 at m's soma plane and -w at each of r's synaptic planes in m (a synaptic
plane at d = 0 is merged into the soma plane, which then carries 1 - w_soma); R is 0 for PV and SOM cells (no
sources) and for other modules. I_fb,j(t + lag) = sum_m C[j, m] q_m(t) - sum_r D[j, r] I_jr(t), with
D[j, r] = sum_m C[j, m] R[m, j, r] (static, O(N n_r) per step), removing the cell's own contribution with the same
I(t) that formed q(t). C[j, m] = alpha gL_j[nS] K_eph,c(j)[mm] e_km[mV/mm per pA], e_km the slab-averaged E_axis in
cell j's module k per unit current on channel m (from sigma, R_m, plane depths z_m + d, slabs), so C is
dimensionless (nS x mm x mV/mm per pA = pA per pA). I_fb (pA) is added to the step current beside I_ext.

Requirements:
- `source_feedback` absent: unchanged code path, bitwise equal to the current engine (bit patterns; guard 0 x inf,
  NaN and -0.0 rather than rely on finite inputs).
- Record-only mode (R present, C absent, i.e. None): q computed and returned, no feedback term in the update,
  bitwise equal to absent in every other array. A traced C of zeros is closed loop at alpha = 0 and need only be
  numerically equal (x + (-0.0) can flip the sign bit of a -0.0 state).
- `q_replay` mode: a supplied q trace [n_steps, M] replaces the computed q in the feedback and the self term D is
  off (open-loop control, section 3), so no [n_steps, N] input is needed.
- Modes, the only accepted combinations: absent; record only (R, C None); closed loop (R, C); replay
  (C, `q_replay`, R absent). Refused: `q_replay` with R, `q_replay` without C, C without R or `q_replay`.
- I_fb = 0 for the first lag_steps steps (no q yet).
- Recorded output: q[n_steps, M] (new Signals field) only; I_fb per cell is not recorded. In replay mode the
  recorded q is the replayed trace, so E_axis for open-loop readouts is the field the cells received.
- Pulses need no engine work: the AdEx Poisson drive takes `rate_schedule_hz` in place of `rate_hz` (1-D
  [n_steps], or 2-D [n_steps, n_targets]). Run at the engine pin 41beee6 (`scripts/eph1_schedule_check.py`, seed 99,
  OBSERVED): the drive targets E and PV of all three modules (13,371 targets), so an S-E-only pulse needs the full
  2-D schedule; a constant 2-D schedule equal to the scalar rate is bitwise equal to the scalar run; a pulse at
  schedule time 500-520 ms first changes the run at step 5037 (arrival at step 5020 after the 2 ms drive delay), S E
  first, every other block from step 5064 on.
- Model-level `Simulation` passes all modes through.
- Analytic source-receiver fixture: sign, units and magnitude for one disc and one observer; a lone cell receives
  zero feedback; lag_steps >= 1 only ("causal").
- Convergence: zero-lag closed-loop limit; two-cell case kept subthreshold, dt 0.1, 0.05, 0.025 ms, norm
  max |V - V_ref| over the run, first order (ratio about 2 per halving).
- No regression on existing AdEx routes; refusal for shape errors; traced C, so the alpha grid does not recompile.

Offline, jomission recomputes each module's field from q: E_axis,k(t) = sum_m e_km q_m(t) (mV/mm; e in mV/mm per
pA, independent of alpha and K_eph, so it is defined at alpha = 0 too). This keeps each cell's own contribution, an
O(1/N_m) difference from what the cell receives, declared. In the local-only arm E_axis,k uses only the m of module
k (the field its cells receive); in the open-loop arm q is the replayed trace.

## 3. Controls (R5)

| control | construction | expected |
|---|---|---|
| off | `source_feedback` absent | bitwise equal to the t8b_ref npz (351f6048), as T8B check 1 |
| record only (= the alpha = 0 arm) | R present, C None | bitwise equal to off in every array; q gives the alpha = 0 field |
| uniform Phi | C-builder unit test: a constant added to every Phi leaves C unchanged (only gradients enter) | no simulation arm |
| open loop | stationary runs only: alpha = 1, `q_replay` (D off) into seed s with the q trace of an alpha = 1 closed-loop donor run at seed s + 10 (donors seeds 11-20, used only as q sources, never scored), so the 10 paired differences share no run | same field statistics, no causal loop: separates feedback from field presence |
| local only | alpha = 1, C with every cross-module entry set to 0 (a cell feels only its own module's planes; its own-module entries unchanged) | no simulation constant changes and nothing is rescaled; separates the inter-laminar field from the local field (a permutation of module rows was rejected in rev 4: it swaps strong local feedback for a cross-module cycle and changes each module's field size) |
| interneuron sensitivity | alpha = 1, K_eph,PV = K_eph,SOM = +0.14 and -0.29 mm (Radman 2009 interneuron range ends), two arms | bounds the K = 0 assumption |

Same-seed replay would reproduce the closed loop (deterministic run), so it is not used.

## 4. Calibration (sources: `EPH1_CALIBRATION_SOURCES_2026-12-02.md`)

| symbol | value at alpha = 1 | basis | status |
|---|---|---|---|
| sigma | 0.3 S/m, isotropic | inside 0.26-0.40 (Anastassiou 2011 resistivity) | cited range; point value a choice |
| K_eph,E | 0.12 mm | owner ruling (section 6); Bikson 2004 mean (rat CA1 slice); alternatives 0.18 (Deans 2007), 0.27 (Radman 2009 L5 example), 0.25-0.32 (Fröhlich 2010, 0.49 +/- 0.12 mV at 2 mV/mm and 1.29 +/- 0.20 mV at 4 mV/mm, ferret slice infragranular neurons, n 11, ratio DERIVED) | ruled |
| K_eph,PV, K_eph,SOM | 0 | Radman interneurons -0.29 to 0.14 mm, FS example -0.02; no class mean | ruled 0 in the principal sweep (second rulings, section 6); the value itself ASSUMED; sensitivity arms in section 3 |
| thickness T | 1750 um (bracket 1500-2000) | macaque V1 in vivo 1.5-2.0 mm (Zhang, Li, Callaway 2024 bioRxiv) | cited range; point value a choice |
| z_m | -depth_rel_L4 x T: S +700, M 0, D -525 um | Mulvey et al. 2024 (bioRxiv 10.1101/2024.03.27.587084v1) Methods 4.7: depth = (cell depth - mid-L4 depth) / total thickness, pia to white matter = 1, negative superficial; the axis -0.6..+0.4 spans 1, so mid-L4 lies at 0.6 of depth and S, M, D at 0.2, 0.6, 0.9 (L2/3, L4, L6) | Methods 4.7 space: the -0.6..0.4 range cannot fit the 4.11 +-0.5 space (DERIVED, the discriminating argument); the LANSA pipeline comment `standardEdges = pub.standard_edges; % laminar bin positions (proportion of depth from mid-L4)` (`/mnt/e/repos/_omission_scratch_731e0f41_20261022/manuscript/lansa/LANSA_Analysis_Pipeline.m:42`, OBSERVED) is consistent with 4.7. The README's "standardized laminar space" and the importer's "uniform space" are labels, not the 4.11 definition. Not checked against data: `laminar_bounds` in the .mat (only copies under `/mnt/c/Quarantine/byod_2026-11-10/`, not opened) |
| slab a_k < z < b_k, h_k | module bins of `scripts/lansa_module_density.py` (bin centers depth_rel_L4 S -0.6..-0.2, M -0.15..0.15, D 0.2..0.4), tiled at the half-bin (+-0.025) and clipped to the cortex -0.6..0.4, then z = -depth_rel_L4 x T: S +306.25 < z < +1050, M -306.25 < z < +306.25, D -700 < z < -306.25 um, h = 744, 612, 394 um (DERIVED, T 1750) | declared before any field value | DERIVED from a sealed declaration; slab centers +678, 0, -503 um differ from z_m by at most 22 um |
| R_m | sqrt(N_m / (pi n_A f_m)): S 198, M 124, D 134 um | n_A 200,000 neurons/mm^2, f 28/45/27% (O'Kusky & Colonnier 1982) | arithmetic DERIVED; equating model cell counts with a real-density patch is a choice |

Synaptic planes (owner ruling: from the cited contact distributions; DERIVED where arithmetic, ASSUMED where marked).
Contact distances are path distances along dendrites; the vertical offset is d = c x path, c the mean vertical
projection (ASSUMED bracket: apical oblique c_ap in [0.5, 1], upward; basal c_b in [0, 0.5], downward).

| receptor | plane | weight w | path (um) | d (um) | source |
|---|---|---|---|---|---|
| ampa (E->E) | basal | 0.70 | 82 +/- 35 | -41 to 0 | Markram 1997: 63% basal, 27% apical oblique (renormalized over the 90% placed) |
| ampa (E->E) | apical oblique | 0.30 | 145 +/- 59 | +73 to +145 | same |
| gaba (PV->E) | soma | 0.10-0.37 | 0 | 0 (cancels the return plane) | basket axo-somatic share 10-37% in rat frontal cortex (Kawaguchi & Kubota 1998, cited in Kubota et al. 2016); 12% of inhibitory contacts in monkey V1 (Beaulieu et al., cited there) |
| gaba (PV->E) | dendritic | 0.63-0.90 | 82.5 +/- 50 | -41 to 0 (ASSUMED basal side; split NOT FOUND) | Kubota et al. 2015 |
| gaba_sst (SOM->E) | tuft, apical, basal | NOT FOUND | NOT FOUND | NOT FOUND | Wang 2004 names targets only |

Net AMPA moment per unit inward current, -sum w d: from +6.95 um (c_b 0.5, c_ap 0.5) to -43.5 um (c_b 0, c_ap 1)
(DERIVED); its sign rests on the projection assumption, while the plane model keeps the planes apart.

Declared point values (owner ruling "accept the proposed geometry provisionally", section 6; each ASSUMED unless
marked, chosen before any field value and never tuned):
- c_b = 0.25, c_ap = 0.75: the midpoints of the declared brackets.
- AMPA: basal w 0.70 at d = -0.25 x 82 = -20.5 um; apical oblique w 0.30 at d = +0.75 x 145 = +108.75 um (DERIVED
  from the c values); net moment -sum w d = -18.3 um.
- PV->E: soma share w_soma 0.12 (monkey V1 figure, the closest species and area of the cited values; rat frontal
  10-37% kept as the range), merged into the soma plane (1 - 0.12 = 0.88); dendritic w 0.88 on the basal side at
  d = -0.25 x 82.5 = -20.625 um (apical/basal split NOT FOUND; basal side assumed).
- SOM->E: no contact-distance source. Split 0.5 apical oblique (+108.75 um) and 0.5 basal (-20.5 um), the AMPA
  plane depths; the Martinotti tuft input (Wang 2004 names tuft targets) is omitted, because the tuft depth depends
  on each module's distance to pia (up to about 1.6 mm for D at T 1750) and no source gives its share. Declared
  limitation: a tuft-dominated SOM dipole would be missed.
- Planes at the same depth share one channel, so each module has 4: soma, -20.625, -20.5, +108.75 um.

Field scale (plane model, slab average, from recorded q of the seed-1 record-only run, `scripts/eph1_record_check.py`,
OBSERVED, receipt `docs/receipts/eph1_engine_parity_2026-12-02.md`, Check 2): alpha = 0 E_axis over 2-8 s, mean, SD,
99th percentile of |E_axis - mean| per module: S -0.281, 0.199, 0.583; M 0.024, 0.434, 1.173; D -0.547, 0.995,
2.318 mV/mm. The earlier far-field values at Delta = 0 are withdrawn. Polarization at the p99 field, DC, before
the frequency transfer below (DERIVED): alpha K_eph,E E = 0.07-0.28 mV at alpha = 1 at rest (G_tot = gL); in the
driven state, I_eph = alpha gL K E = 0.7-2.8 pA at alpha = 1 over G_tot of about 60-120 nS (INFERRED, Neon review)
gives about 0.006-0.046 mV at alpha = 1 and 0.017-0.14 mV at alpha = 3. A null at alpha = 1 and a positive-control
STOP at alpha = 3 are both possible outcomes, declared before the seal.

Checks against physical observables (not fitted; d comes from the contact distributions, so the in vivo check is
independent): per module, the 99th percentile of |E_axis - mean| over 2-8 s of the alpha = 1 seed-1 run (from
recorded q) must lie in [0.236, 23.6] mV/mm, ten times either side of the in vivo median peak 2.36 mV/mm (Fröhlich
2010, ferret slow oscillation; typical under 5 mV/mm, Anastassiou 2011; no gamma-band amplitude found). Outside is a
STOP, not a reason to retune K, sigma or d (`eph1_readouts.field_p99`, `in_vivo_field_ok`,
`scripts/eph1_field_check.py`).

Frequency transfer (DERIVED, ADEX_CELL_TYPE_DEFAULTS at 351f6048: C 200 pF, gL 10 nS, tau_m 20 ms at rest): a
passive point membrane passes 1 / sqrt(1 + (2 pi f tau_m)^2) of the DC polarization, 0.157 at 50 Hz and 0.131 at
60 Hz, against about 0.4 measured (Deans 2007): gamma under-transmitted 2.5-3 times at rest. In the
high-conductance state tau_eff = C / G_tot shortens, which raises the relative gamma transfer, while the absolute
polarization falls, as gL / G_tot at DC and gL / sqrt(G_tot^2 + (2 pi f C)^2) at frequency f (section 1); neither
is computed. Ruled option (a), section 6: declared, never compensated through alpha.

## 5. Readouts and decision rules (stationary and perturbation analysed apart)

Runs: alpha grid 0, 0.25, 0.5, 0.75, 1, 3 plus the section 3 arms; seeds 1..10 paired (n = 10, ruled;
seeds 4-10 need new off runs, since t8b_ref has seeds 1-3 only); open-loop q donors at alpha = 1, seeds 11-20;
pulse calibration at seed 21 (alpha = 0, record only, stationary and pulsed, so each pulsed run has a
record-only twin for `scripts/eph1_twin_check.py`; never scored, never a donor).
Resources (pulse runs, 2-D schedule, OBSERVED at 1 s and 2 s, seed 99): peak RSS 7.68 and 12.61 GB, schedule
1.07 and 2.14 GB (float64); linear extrapolation to 8 s, INFERRED: about 42 GB and 8.6 GB, so at most 3 pulse runs
at once on vlix (184 GB); stationary runs keep the 11-run limit.
Stop-state gates, applied before any alpha arm is scored: a stop state in an off run at any seed 1-10 is a STOP of
the lineage (no paired baseline); a stop state in a donor run (seeds 11-20) makes that open-loop pair missing; a
stop state in the seed-21 stationary alpha = 0 (record only) run is a STOP (no ladder reference). Engine and host as SEAL_T8B "Engine and
host" except the engine: vlix CPU, jomission058 interpreter, JaxFNE 41beee6 (0.5.10) via `JAXFNE_SITE` (the
install's `SOURCE.txt` line is copied into every run record),
`JAXFNE_EDGE_DELIVERY=event`, float32, dt 0.1 ms, 8 s, 2 s discard, at most 11 runs at once, BLAS threads 1; the
off arm bitwise equal to t8b_ref for seeds 1-3. Stop states as SEAL_T8 (SEAL_T1): any unit E rate above 50 Hz or
deep-unit E rate below 0.1 Hz, run means over 2-8 s (`eph1_readouts.is_stop_state`); the run is reported and does not count; a missing seed makes
that arm inconclusive (exception: the alpha = 3 positive control, below). A stop state in the alpha = 1 arm is not
read as "disrupts": H06 is then inconclusive, with the stop count and the stop rates reported. EPH-1 runs go through
`scripts/run_e2_stack.py` (no scoring); no run is scored before its V1 raster exists (below).

Stationary readouts (runs without pulses) per arm vs off, per paired seed: (a) source amplitude a_u
(`scripts/e2_t8a.py` gain_null, a gain against the same seed's off run); (b) spectral composition D_u, G, gain
share phi for r_ab and r_gm (T8B decomposition); (c) coherence change dC; spike phase locking: PLV of all E spikes
of a module pooled, to that module's E_axis filtered 10-30 and 50-150 Hz (4th-order zero-phase Butterworth,
Hilbert phase; scipy `butter(4, band, "bandpass", fs=10000, output="sos")`, as `scripts/e2_t8a.py:139`, applied
to the whole trace, spikes and phases after the discard only); (d) motif, sum_over_cells row, all from `scripts/e2_scorer.py` `verdict` (a run counts only with
n_freq_used == 150): primary r_proto (mean over f of r over the 21 bins against the area-mean map; the "LANSA
composite" of the first ruling, mapped to r_proto by the second ruling, section 6; equal to the `e2_motif_similarity.py` value on t8b_ref seeds
1-3, OBSERVED); secondary r_ab, r_gm (verdict bands 10-30, 50-150 Hz), r_ab_manuscript, r_gm_manuscript (8-30,
31-150 Hz), crossing_2se (from `<TAG>_motif.json`, as the verdict reads it); also mid-depth gamma (`scripts/e2_mid_gamma.py`),
unit E rates (npz `counts` block `<unit>_E`, `scripts/run_e2_stack.py:80, :107`, summed over 2-8 s / (N_E x 6 s),
`jomission.laminar.eph1_readouts.unit_rate_hz`) and band power (`<TAG>_motif.json` sum_over_cells `unit_power_ab`,
`unit_power_gamma`: band means of the unit auto-spectrum, `scripts/e2_motif_figure.py:236-242`). Only r_proto
(primary) and the recovery scalar (secondary) carry decision rules; every other readout here, and the interneuron
arms, are descriptive: reported per arm with paired mean and 95% t interval, no label, no claim. Readouts are
implemented in `jomission/laminar/eph1_readouts.py`.

Perturbation (separate runs; arms: the alpha grid, alpha = 0 (record only) serving as off, local only, interneuron
arms; no open loop): excitatory pulse to
S E cells through a precomputed 2-D `rate_schedule_hz` (section 2): every target keeps the layout's scalar rate
except the S E columns, which carry m x that rate during [onset, onset + L); duration L = 20 ms (provisional, ruled;
every quantity below is written in L). Onset is schedule time; the drive's 2 ms delay is the same in every arm.
Ladder (declared): m = 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0. Disclosed pre-seal probe: m = 3 on one 20 ms
pulse at seed 99 (not an EPH-1 seed) raised S E spikes in [onset, onset + 40 ms) from 108 to 12967 (schedule check,
OBSERVED); the ladder was declared after it and ends at that probed value, which the rule can never choose (the
last step has no next step), so the effective cap is 2.5.
Amplitude, set once on seed 21 at alpha = 0 (record only) and then fixed for every arm and seed: for each ladder
step, z = (mean over the 10 pulses of the S E rate in the L pulse window [onset + 2 ms, onset + 2 ms + L), the
drive window after its delay - mean of the S E rate in the floor(6000 / L) non-overlapping L windows over 2-8 s of
the seed-21 stationary alpha = 0 (record only) run) / SD of those windows (ddof 1); the chosen step is the smallest with z >= 3, no stop
state, fewer than 5 censored pulses, at least 5 of its 10 pulses with an excursion (below) in some band, and a next
step whose mean pulse-window rate is at least 1.05 x its own (not saturated; `eph1_readouts.ladder_choice`); no such
step on the declared ladder, or a stop state in the seed-21 stationary alpha = 0 (record only) run, is a STOP. Onsets
fixed, identical in every arm and seed: 10 pulses at 2.5 s + 0.55 k s (k = 0..9); timing is matched across arms
by construction. Signal x_S: the S column of the RWS proxy `rws` (`scripts/e2_motif_figure.py:60`) at dt 0.1 ms,
not downsampled; rws[i] = |I_ampa(i dt)| - 1.65 |I_gaba((i + d) dt)|, d = 6 ms (`:74`, `:229`), so sample i is
timestamped (i + d) dt, the latest time it uses, which keeps every readout causal (OBSERVED in the code); at
timestamp t = (i + d) dt it reads |I_ampa(t - 6 ms)| - 1.65 |I_gaba(t)|, the form used below and in
`eph1_readouts` (`rws_time_ms`).
Band power envelope per band b (10-30, 50-150 Hz): causal band-pass `sosfilt` with scipy
`butter(4, band, "bandpass", fs=10000, output="sos")` from zero initial state at the first rws sample (6 ms),
squared, causal 50 ms boxcar mean; the 2 s discard is the filter warm-up. Reference per band: mean and SD of the
same envelope over 2-8 s of the same arm and seed's stationary run (SD ddof 1; reported; no pulse can contaminate
it). Excursion per pulse and band: |envelope - mean| > 2 SD at some sample in [onset + 4 ms, offset + 200 ms]
(no earlier sample can carry the pulse, DERIVED: the pulse drives S E only, the proxy is recurrent with a 2 ms
synaptic delay, and rws at timestamp t uses I_gaba(t) and I_ampa(t - 6 ms); synaptic paths give GABA no earlier
than 2 + 2 + 2 = 6 ms (drive, E to PV, PV to E) and AMPA no earlier than 2 + 2 + 6 = 10 ms; in the interneuron
arms the field reaches PV and SOM one step (0.1 ms) after the drive changes q, so GABA can arrive at
2 + 0.1 + 2 = 4.1 ms; one bound for every arm, drive plus one synaptic delay, 4 ms (`eph1_readouts.ARRIVAL_MS`;
OBSERVED at seed 99, 1 s, alpha 1 closed loop: first S PV spike change 5.1 ms, E only, and 4.7 ms,
interneuron +0.14 mm, after onset, so their GABA reaches x_S at 7.1 and 6.7 ms; `docs/receipts/eph1_twin_smoke_2026-12-03/`); rev 10 used 8 ms and rev 11 6 ms, which missed the
interneuron-arm path; the window
covers the filter, boxcar, RWS and synaptic delays, about 60-100 ms at 10-30 Hz, INFERRED); t_peak = the sample of
largest |envelope - mean| in that window. Recovery time per pulse and band: from pulse offset to the start of the
first 30 ms stay inside mean +- 2 SD that begins at or after max(t_peak, offset); no excursion gives 0 ms (the pulse
left the band undisturbed); a stay not complete by 550 - L ms after offset (the next onset, or 8 s for the last
pulse) is censored at 550 - L ms. Per pulse the larger of the two bands (censored if either is); per run the median
over all 10 pulses (primary recovery scalar); a run with 5 or more censored pulses has no recovery scalar, and a seed
without one makes that arm's recovery inconclusive; an off-arm seed without one makes the recovery readout
inconclusive for every arm (delta_rec needs all 10 off scalars). Per-band recovery, censored and no-excursion counts
are reported per run. Pipeline delays are identical in every arm, so the paired difference compares like with like;
the recovery scalar includes them. D_pipe, the delay from a unit impulse in x_S to the envelope peak, is 61.7 ms
(10-30 Hz) and 50.5 ms (50-150 Hz) (`envelope` on a synthetic impulse, OBSERVED); delta_rec = 0.10 x the off mean
is computed on the scalar as defined, D_pipe included, and D_pipe is reported beside it. The estimator is tested on
a synthetic trace with a known injected excursion and recovery (`tests/test_eph1_readouts.py`). The false-excursion
count (the envelope being right-skewed) is `run_recovery` applied to the same arm and seed's stationary run at the
same 10 onsets, counted by `n_pulses_with_excursion`; reported per run and arm.
Onset phase. Phase control is by design: onsets are fixed and identical in every arm and seed, 550 ms apart, and the
alpha-beta phase of x_S keeps little relation to its value tens of ms earlier (INFERRED from t8b_ref seed 1 stationary, 400 pseudo-onsets: resultant
length of phase(onset) - phase(onset - lag) - 2 pi f0 lag 0.34 at 25 ms, 0.24 at 50 ms, 0.083 at 200 ms; zero-phase
edge error of a causal 1 s segment, median 1.53 rad at 0 ms, 0.47 at 50 ms, OBSERVED), so onset phase is not
estimable from samples before onset and is effectively random across pulses. Covariate (first pulse only,
`eph1_readouts.onset_phase`): the 10-30 Hz phase at onset of the same arm and seed's stationary run, which is
bitwise identical to the perturbation run until the pulse arrives, so the covariate is the counterfactual
unperturbed phase (OBSERVED at seed 99, 1 s: alpha 0, schedule check, first difference at step 5037; alpha 1
closed loop, E only and interneuron arms, first difference at the arrival step 5020 in q and later in every
other array, `scripts/eph1_twin_check.py`; checked on every perturbation run against its stationary run before
the covariate is read; a difference before the arrival step is a STOP, and `eph1_readouts.twin_verdict` also
fails a pair without q, without spikes before arrival, or with no difference at all), from `sosfiltfilt` and Hilbert
over the whole run, the onset at least 1 s (`PHASE_EDGE_MS`) from both trace edges; reported per arm (circular histogram over seeds, recovery against phase); not
tested. Rev 9 and 10 read the phase 200 ms before onset, which carries almost no information on the phase at onset. Perturbation runs give recovery only; r_proto comes from stationary runs only.

Decision rule (H06). Primary contrast alpha = 1 vs off on r_proto; the other alpha values give the dose-response,
reported, not tested. Effect = paired mean difference (alpha = 1 minus off) with its 95% t interval: enhances if the
interval lies above +delta, disrupts if below -delta, no change if inside +-delta, inconclusive otherwise; delta = 0.05
(ruled). Recovery (secondary): effect = paired mean of off minus alpha = 1 recovery scalar, same interval rule with
delta_rec = 0.10 x the mean over seeds of the off arm's recovery scalar (ruled; fixed when the off perturbation runs
finish, before any alpha arm is scored; an off-arm mean of 0 ms, i.e. pulses that never left the band, is a STOP like
a ladder failure): "shortens" above +delta_rec, "lengthens" below -delta_rec. Qualifiers, r_proto only, on an enhances or
disrupts outcome, each on the paired difference (alpha = 1 minus control) with its 95% t interval excluding 0 on
the side of the main effect: "feedback-specific" against open loop; "inter-laminar" against local only. Each
qualifier is reported held, not held, or inconclusive (a missing or stop-state seed in its control arm or donor;
`eph1_readouts.qualifier`); with neither held the outcome is "unqualified" (no claim either way). Local only vs
off and open loop vs off are reported beside them (how much of the effect the local field alone carries; whether
the replayed field degrades the run below off), with donor-vs-host E_axis mean, SD and band peak frequency per pair
(`eph1_readouts.band_peak_hz`: Welch PSD over 2-8 s, 1 s Hann segments, 50% overlap, argmax in each band),
since a donor field mismatched to its host could lower open loop and so inflate closed minus open. Zeroing cross-module C
removes the inter-laminar coupling operator; the realized local field still changes with the network state, so
"inter-laminar" names the operator, not a field decomposition.
t8b_ref r_proto per seed 0.332, 0.305, 0.381 (vlix, sum_over_cells, OBSERVED, `results/laminar_e2/t8b_ref_n4000_s{1,2,3}_T8_verdict.json`;
SD 0.0386); taking SD_d = SD x sqrt(2) = 0.055 (baseline seed spread, independent arms, ASSUMED), the half-width
t_{n-1} SD_d / sqrt n is 0.136 at n 3, 0.068 at n 5, 0.046 at n 8 (DERIVED from SD_d 0.0546). Paired intervention
differences measured on the T8B arms (arm minus t8b_ref, same seed, seeds 1-3, sealed scorer r_proto, OBSERVED from
the `_similarity.json` files): SD_d 0.023 (dflat), 0.037 (drev), 0.035 (rflat), 0.041 (rrev), pooled 0.035 (8 df);
half-width with the pooled value 0.087, 0.043, 0.029, 0.025 at n 3, 5, 8, 10 (DERIVED). Those arms are large
interventions (mean d -0.16 to -0.78), so the ephaptic SD_d may differ. n = 10 is fixed by the ruling and is not
changed after any result; the realized half-width is reported. With delta = 0.05 a "no change" outcome needs the
whole interval inside +-0.05: at n = 10 and SD_d 0.035 (half-width 0.025) that holds for |mean d| < 0.025. Positive control (stationary runs,
`eph1_readouts.positive_control`, all 10 seeds required, off stop states already a STOP by the gate above): one
family of four tests at 0.05, Bonferroni 0.0125 each. Stop excess: k seeds with the alpha = 3 run in a stop state
(every pair discordant, since off stops are a STOP), one-sided exact paired sign (McNemar) test p = 0.5^k <= 0.0125,
i.e. k >= 7. Interval, with at least 3 non-stop seeds: for
some module u the paired t interval of log a_u(alpha = 3 vs same-seed off) over the non-stop seeds at level
1 - 0.0125 excludes 0. The control passes by either route; a non-finite log a_u on a non-stop seed, or a stop-state
record missing for any seed in either arm, fails it. The route, acting module(s) and sign are reported, the sign
flagged as confounded when any seed stopped (the interval then covers a truncated set); stop-state seeds are
excluded from every other readout. A fail is a
STOP (the term does not act at the tested scale). A pass licenses "the term acts detectably at alpha = 3"
(broadband source amplitude or stop states), not a material effect: there is no effect floor, and spectral-shape or
PLV effects without an amplitude change are not tested. Declared limitation: removing stopped seeds from the
interval truncates the tail of log a_u. Rev 8 required every seed to exceed the full off-pair range with one shared
module and sign; rev 9 to 11 relax it (Neon F1 on e60e028: that null was too strict at the derived alpha = 3
polarization), before any alpha = 3 run exists; rev 11 tightens the rev 10 stop-excess route from an unpaired
Fisher test (k >= 6) to the paired sign test (k >= 7). T8 stays the uncoupled reference N'; T1
stays FAIL.

In vivo field check (section 4) uses q at dt 0.1 ms and must pass in every module.

Visualization contract (`manifests/visualization_contract.json`, AGENTS.md), `results/viz/eph1/`: V0
`jaxfne_network_hspice.png` (HSPICE-style block schematic of the construction, with the source planes, slabs and
the C coupling drawn as blocks) before any run; V1 `raster_initial_1000ms.png`, the off arm, seed 1, at
41beee6, before any readout; `raster_initial_1000ms_alpha1.png` and `raster_initial_1000ms_alpha3.png` (seed 1)
each before any score of that arm is read; V2 `raster_final.png`, alpha = 1, seed 1, V1 conventions; V3 `atlas/index.html`.

## 6. Owner rulings (Hamm, chat, 2026-12-02)

Proposed in chat as "proposed rulings for owner approval"; asked whether they stand with a positive-control point,
Hamm answered "Yes, add alpha 3". The table is therefore ruled, with the alpha grid 0, 0.25, 0.5, 0.75, 1, 3
(alpha = 3 the supra-physical positive control required by the todo procedure). K_eph,PV and K_eph,SOM were not
ruled in this set; the second set below rules them.

| item | ruling | agent note |
|---|---|---|
| engine | `source_feedback` in JaxFNE AdEx, target 0.5.11+; JaxFNE owns the physics implementation, jomission the geometry, intervention and interpretation | done: shipped in jaxfne 0.5.11 (`41beee6a`, `tests/test_adex_source_feedback.py`) |
| d_r, s_r | published contact distributions | keeps the in vivo field amplitude an independent check |
| K_E (K_eph,E) | 0.12 nominal, subject to dimensional verification | mV per V/m = mm (checked: 1 mV / (1 V/m) = 1e-3 m); 0.12 mm as in Bikson 2004 |
| gamma transfer | option (a): accept and declare the underestimate (0.16/0.40 = 0.40 at 50 Hz); never compensate through alpha; frequency correction is a separate lineage | a null on superficial gamma has limited interpretability, declared in advance |
| z_m | resolve against the original density source (Mulvey et al. 2024), mandatory before sealing | Methods 4.7 read 2026-12-02; one confirmation left (section 4) |
| alpha grid | 0, 0.25, 0.5, 0.75, 1, 3; alpha = 3 is the positive control | |
| perturbation | transient excitatory input to S, 20 ms provisional, amplitude calibrated independently (measurable, nonsaturating), timing matched across arms with the initial oscillation phase controlled; primary LANSA composite; secondary recovery time, band power, rates, crossover; unit = paired seed; decision by effect intervals against prospectively declared meaningful-effect thresholds; stationary and perturbation analyses kept separate | made operational in section 5 |
| engine acceptance | exact legacy behavior when off; sign, dimensions and magnitude against an analytic source-receiver fixture; causal feedback without self-interaction; convergence as dt decreases; independent control of field generation, recording and feedback; no regression on existing AdEx routes | section 2 |
| interpretation | T8 stays the uncoupled reference N'; T1 stays FAIL | |

Second set. Pasted in chat as "Recommended rulings, not owner authorization"; asked whether to adopt them and with
which seed count, Hamm answered "Adopt, n = 10" (chat, 2026-12-02). Ruled:

| item | ruling | agent note |
|---|---|---|
| depth axis | resolve from the `standard_edges` implementation and source coordinates (factual) | implementation read: Methods 4.7 (section 4); the source-coordinate check (`laminar_bounds`) stays open (section 7) |
| primary metric, contrast | r_proto; r_proto(alpha 1) - r_proto(alpha 0) | alpha 0 = record only = off (section 3) |
| delta, n | delta 0.05 absolute on r_proto; n = 10 paired seeds | half-width 0.025 at the measured paired SD_d 0.035 (section 5); seeds 4-10 need new off runs |
| recovery threshold | 10% relative change in recovery latency | operational form adopted with it: delta_rec = 0.10 x mean over seeds of the off arm's recovery scalar, fixed when the off perturbation runs finish and before any alpha arm is scored |
| classification | interval above +delta enhancement, below -delta disruption, inside +-delta negligible, otherwise inconclusive; recovery direction-adjusted; stationary motif and dynamical stabilization kept apart | section 5 |
| phase control | fixed onsets, pre-pulse phase as covariate | section 5 |
| pulse duration | L = 20 ms | |
| sigma, T, R_m | 0.3 S/m nominal homogeneous medium; 1750 um reference geometry; R_m mapping provisional, subject to dimensional and geometric checks | |
| field sources, K_PV, K_SOM | pyramidal cells only (minimal model); K_eph,PV = K_eph,SOM = 0 in the principal sweep, both sensitivity arms kept | |
| synaptic planes | accept the proposed geometry provisionally; anatomical assumptions documented apart from measured quantities | point values declared in section 4 |
| JaxFNE | start `source_feedback` under the 0.5.11+ scope as a generic, independently verified primitive; LANSA planes, populations and C stay in jomission | done: shipped in jaxfne 0.5.11 (`41beee6a`) |
| order | depth and geometry, engine, pulse schedule and ladder, analysis code and synthetic controls, independent review and seal, paired sweep | |
| boundary | EPH-1 tests whether ephaptic coupling contributes to the existing spectrolaminar organization, not computational superiority or evolutionary advantage | |

## 7. Open before sealing (one list)

| item | owner |
|---|---|
| depth source coordinates: check the 4.7 reading against `laminar_bounds` in `LANSA_processed_cyto.mat` (only copies under `/mnt/c/Quarantine/byod_2026-11-10/`, not opened) | Hamm: release a copy or name another source |
| R_m geometry: per-module radii S 198, M 124, D 134 um give unequal disc areas for one column (a single column radius would be about 151 um, DERIVED from the summed N); keep the declared formula and declare the asymmetry (agent recommendation; the alpha = 0 fields are already observed, so a change now is outcome-informed) or rule a single radius | Hamm |
| recovery scalar: keep D_pipe inside the scalar and delta_rec (section 5, as ruled; agent recommendation, it cancels in the paired difference but raises delta_rec by 10% of D_pipe) or subtract it: per pulse and band, recovery minus that band's D_pipe, clamped at 0, before the larger-band and median steps (no-excursion pulses stay 0) | Hamm |
| `manifests/todo.json` SCI-LANSA-EPH-1: `frozen` lists "T8 reference layout, engine and seeds", amend to "engine JaxFNE 41beee6 (source_feedback), off arm bitwise equal to t8b_ref (T8B, vlix); seeds 1..10, donors 11..20"; `acceptance` "UNSET until sealed", set to section 5 decision rule and positive control | agent, with the seal |

Closed in rev 9 (receipts in `docs/laminar_motif/EPH1_SEAL_PACKET_2026-12-02.md`): plane-model field scale
(`scripts/eph1_record_check.py`) and V0 (`results/viz/eph1/jaxfne_network_hspice.png`); pulse ladder; analysis
code with planted-case and mutation-checked tests (`jomission/laminar/eph1_readouts.py`, `jomission/laminar/eph1.py`);
runner extension (`scripts/run_e2_stack.py`: `EPH1_SF` for the coupling arms, `EPH1_PULSE` for the pulse schedule
from `eph1.pulse_schedule`, combinable, rev 10); 2-D `rate_schedule_hz` runtime check
(`scripts/eph1_schedule_check.py`); engine SHA 41beee6 with off and record-only seed-1 bitwise parity against
t8b_ref.

After the seal, before any score is read (not seal blockers), in this order: off and alpha = 0 (record only)
bitwise checks against t8b_ref, seeds 1-3 (`scripts/eph1_record_check.py`); new off and alpha = 0 (record only,
which writes the q the alpha = 0 PLV needs) runs at seeds 4..10 on 41beee6, each record-only run checked bitwise
against its off run with the same script, and the stop-state gate on every off run; V1 (before any readout); the in vivo field check (section 4, `scripts/eph1_field_check.py`); the alpha = 3 positive control (a fail is a STOP); the pulse
amplitude calibration on seed 21 (alpha = 0, record only; section 5); the off-arm perturbation runs at seeds 1-10 and delta_rec, committed
before any alpha-arm perturbation run is scored. Every perturbation run is checked against its stationary run
(`scripts/eph1_twin_check.py`) before any of its readouts; a difference before the arrival step is a STOP.

## Revision log

- Rev 2 (2026-12-02), Gemini Neon review (agy, gemini-4-neon-high) of 9a0402d, 41/100 REVISE; each major finding
  checked by the lead: dipole sign (p from sink to source, so p = -sum w d I; fixed, section 1); z axis (section 1
  pia-positive vs z_m = +depth_rel_L4 x T, positive deep; fixed to z = -depth_rel_L4 x T); rank-M module channels
  cannot express the plane model (fixed: channels per (module, plane), d in C) and the self term needs I(t) at the
  q step (fixed); slab average undefined (fixed: exact Phi difference over declared slabs); same-seed open-loop
  replay is deterministic, hence vacuous (fixed: cross-seed q replay); geometry control undefined (fixed: C row
  permutation); uniform Phi vacuous as a run (moved to a unit test); off and zero gradient duplicated (now absent vs
  record only); readouts, recovery, STOP metric, alpha = 3 criterion and decision rule undefined (section 5);
  K_PV, K_SOM shown as ruled (corrected); the far-field ratios were relative to the invalid Delta = 0 value and
  direction-dependent (withdrawn); K_E collided with the in-degree symbol (renamed K_eph); V0-V3 and runtime freeze
  missing (added).
- Rev 3 (2026-12-02), Gemini Neon review of 1f14232, 65/100 REVISE; findings checked by the lead: slab bounds
  written in depth while z is pia-positive (fixed: slabs in z, a_k < z < b_k, sign of the Phi difference); q units
  and the R entries for soma and synaptic planes unstated (fixed, section 2: q in pA, R +1 soma, -w synapse, 0 for
  PV/SOM per the section 1 assumption, d = 0 merged into the soma plane); open-loop replay had no seed map and mixed perturbation runs
  (fixed: s' = s mod n + 1, stationary only, q_replay turns D off); C row permutation kept each module's self row
  (fixed: module-block derangement); phase-triggered onset not implementable with a static `rate_schedule_hz`
  (fixed: fixed onsets, phase stratified afterwards); recovery estimator, primary alpha, qualifiers, PLV filter,
  positive-control null and runtime freeze left choices open (fixed, section 5); arithmetic: slab spans and
  centers, AMPA moment +6.95 um, half-widths 0.136/0.068/0.046 (SD_d 0.055) recomputed.
- Rev 4 (2026-12-02), Gemini Neon review of 7a7731e, 70/100 REVISE; findings checked by the lead: the module-row
  derangement replaced local feedback by a cross-module cycle and changed each module's field size (fixed: "local
  only" control, cross-module C entries zeroed, qualifier "inter-laminar"); recovery used 50 ms windows (20 Hz
  resolution, below the 10-30 Hz band), zero-phase filtering that leaks the pulse backward, pre-pulse references
  contaminated by slow recovery, empty phase quartiles and no sign convention (fixed: causal band-power envelope on
  x_S, reference from the same arm-seed stationary run, censoring value 530 ms, one primary scalar, phase as a
  covariate with the control trade-off sent to Hamm, "shortens"/"lengthens" signed off minus alpha);
  "feedback-specific" applied to recovery with no perturbation open-loop arm (fixed: qualifiers on r_proto only);
  positive control did not fix the module across seeds and collided with stop states (fixed: one module, per-module
  null, stop state at alpha = 3 counts as acting); scorer citations (fixed: e2_scorer.py, e2_mid_gamma.py); pulse
  saturation tied to the run-mean stop state (fixed: ladder monotonicity); plane count; V1-V3 paths per contract;
  section 7 completeness (PV soma point value, E-only sources, seeds in `frozen`; post-seal items split off). From the
  jaxfne session: mode combinations stated; `rate_schedule_hz` exists at the pin.
- Rev 5 (2026-12-02), Gemini Neon review of 8df3bf9, 78/100 REVISE; findings checked by the lead against the code:
  `rws` mixes AMPA at t and GABA at t + 6 ms (`scripts/e2_motif_figure.py:74`), so x_S is timestamped at the later
  time and kept at dt 0.1 ms; a 30 ms stay could not complete inside the 530 ms censor (fixed: censored unless
  complete by 530 ms); filter order, warm-up and phase edge unstated (fixed: scipy `butter(4, ...)` as
  `e2_t8a.py:139`, zero initial state at t = 0, phase read 50 ms before onset); positive control with only some
  seeds at a stop state (fixed: per-seed rule); r_ab, r_gm cited from the 8-30/31-150 Hz script (fixed: all motif
  values from `e2_scorer.verdict`, r_proto equal in both on t8b_ref, OBSERVED); qualifier sign and "non-specific"
  (fixed: alpha = 1 minus control, "unqualified", local only vs off reported); record-only bitwise equality with a
  traced C = 0 (fixed: record only = C None = the alpha = 0 arm); I_fb before lag_steps; replayed E_axis; amplitude
  calibration seed and statistic; censoring per band; section 7 (pulse duration, `acceptance`, V0 listed once,
  calibration after the seal); the t8b_ref verdict files are tracked, not untracked.
- Rev 6 (2026-12-02), Gemini Neon review of 201b3b6, 85/100 REVISE; findings checked by the lead: recovery could
  return 0 ms before the delayed excursion reached the envelope (fixed: recovery counted after the first exit from
  +-2 SD within offset + 200 ms; no exit = "no excursion"; synthetic test before the seal); the offline field was
  written C @ q, a feedback current in pA and undefined at alpha = 0 (fixed: E_axis = e @ q in mV/mm, local-only and
  open-loop fields stated); the `frozen` amendment named T8 instead of t8b_ref (fixed); calibration windows and
  ladder failure (fixed: 300 non-overlapping windows, ddof 1, STOP); readout sources, filter start at the first rws
  sample, PLV filtering before the discard, off = alpha = 0 in perturbation; section 7: synthetic analysis tests and a
  rate_schedule_hz runtime check before the seal, bitwise and positive-control checks first after it.
- Rev 7 (2026-12-02), Gemini Neon review of 5b11349, 90/100 REVISE (physics 30/30, controls 25/25); findings checked
  by the lead: "leaves" undefined when already outside at onset, and a baseline blip could end recovery before the
  pulse response (fixed: exceedance |env - mean| > 2 SD, stay starts at or after max(t_peak, offset), no 0 clamp);
  dropping no-excursion pulses biased the median upward (fixed: they count as 0 ms in the 10-pulse median); window
  count and censor written for L = 20 ms only (fixed: floor(6000 / L), 550 - L ms); unit E rates and band power
  cited to files that do not hold them (fixed: npz `counts`, `_motif.json` unit power, OBSERVED); V1 after readouts
  in the post-seal order (fixed: V1 first); runner extension and readout tests missing from section 7 (added);
  duplicate bitwise check split into a seed-1 smoke before the seal and seeds 1-3 after it. Reviewer subagent
  (non-writer) on the rev-7 diff: PASS; its three minors fixed (V1 off raster first, alpha rasters before that
  arm's scores; rate formula tagged DERIVED; line citation).
- Rev 8 (2026-12-02), owner rulings: Hamm answered "Adopt, n = 10" to the pasted sealing recommendations; recorded
  as the second rulings table (section 6): n = 10 paired seeds, delta = 0.05, delta_rec = 0.10 x off-arm mean
  recovery, the rest as listed. Section 4 declares the plane point values (c_b, c_ap, AMPA/PV/SOM planes, 4 channels
  per module); section 5 drops the "larger of 0.035 and the seeds 1-3 estimate" n rule (n fixed, realized
  half-width reported); section 7 keeps only agent items, the depth source-coordinate check and the engine SHA.
  Reviewer subagent (non-writer) on cb34a80: PASS, arithmetic recomputed (half-width 0.0250, net moment -18.275 um);
  minors fixed: stale plane count, header revision, open-loop n, r_proto mapping, delta_rec = 0 declared a STOP,
  off perturbation runs and delta_rec added to the post-seal order, K_eph,E dimension check written out. Not changed:
  c_b, c_ap and the PV soma share stay fixed provisional values with no sensitivity arm (no symbol is tuned).
- Rev 9 (2026-12-02), engine 41beee6 delivered; Gemini Neon review (agy, gemini-4-neon-high) of e60e028, REVISE,
  no score; findings checked by the lead: positive-control null was the unpaired 10-seed off range, too strict at
  the derived alpha = 3 polarization (fixed: paired t interval of log a_u per module, Bonferroni 1 - 0.05/3, stop
  states count as acting, `eph1_readouts.positive_control`, mutation-checked); "less in the high-conductance state"
  read as absolute transfer (fixed: relative transfer rises, absolute polarization falls); cyclic open-loop donors
  s mod 10 + 1 made the paired differences dependent (fixed: donors at seeds 11-20); recovery rules for an off seed
  without a scalar, onset vs drive delay, D_pipe (fixed: explicit; D_pipe 61.7 / 50.5 ms measured and reported;
  subtracting it would change the ruled delta_rec, so it is an owner item); interneuron arms and secondary readouts
  descriptive, qualifier "inconclusive", alpha = 1 stop state (fixed, section 5); -20.625 um; runs unscored until V1
  (fixed); code and provenance findings fixed in f5f2559; per-module R_m vs one column radius sent to Hamm (section
  7). Also: 2-D `rate_schedule_hz` mechanism, memory and the ladder declared from the schedule check at 41beee6; the
  m = 3 seed-99 probe disclosed; field scale from recorded q replaces the far-field script (removed); closed items
  moved out of section 7.
- Rev 10 (2026-12-03), Gemini Neon review (agy, gemini-4-neon-high) of bc96149, REVISE 74/100 (physics 24/25,
  controls 16/25, readouts 16/25, seal readiness 18/25), and Sonnet reviewer of e60e028..bc96149, PASS-WITH-MINORS;
  findings checked by the lead against the code: the rev 9 positive control passed vacuously with fewer than 3
  non-stop seeds, never checked off-arm stop states, and discarded 5-7 genuine stops into a small-n interval (fixed:
  off stop state is a lineage STOP, all 10 seeds required, stop-excess Fisher route k >= 6 beside the interval route,
  four tests at 0.0125); the runner had no pulse path although rev 9 listed it closed (fixed: `eph1.pulse_schedule`,
  `EPH1_PULSE`, tests, runtime smoke); `qualifier` returned a bool and raised on a missing seed (fixed: held / not
  held / inconclusive); onset phase and the pulse window were not implemented (fixed: `onset_phase`,
  `pulse_window_rates` on the drive window [onset + 2 ms, + L)); no stop gate on off seeds 4-10 or donors (fixed);
  open loop vs off and donor-host field mismatch unreported (fixed: reported); ladder calibrated on scored seed 1 with
  a strict-increase saturation test and no excursion check (fixed: seed 21, 1.05 margin, >= 5 of 10 pulses with an
  excursion); excursion window opened before the pulse can reach x_S (fixed: onset + 8 ms); K_eph,PV/SOM marked
  "not ruled" although the second rulings set them (fixed); AC transfer phrasing (fixed); the D_pipe subtraction
  option given an operational form. The planted onset-phase test found edge errors up to 0.6 rad at the rev 9 50 ms
  lead (fixed: 200 ms, OBSERVED <= 0.1 rad). Sonnet minors: positive-control change declared a relaxation with what a
  pass licenses; ladder cap wording; runtime estimate scoped to perturbation runs; discussion probe-sentence layout
  mix (manuscript).
- Rev 11 (2026-12-03), Gemini Neon review of 6f8494b, REVISE 83/100 (physics 21/25, controls 21/25, readouts 20/25,
  seal readiness 21/25), and Sonnet reviewer, PASS-WITH-MINORS (fixed in 620c50e); findings checked by the lead: the
  stop-excess route used an unpaired Fisher null on paired seeds (fixed: exact paired sign test, p = 0.5^k, k >= 7,
  a tightening); the onset phase read 200 ms before onset is nearly independent of the phase at onset (confirmed on
  t8b_ref seed 1 stationary: resultant length 0.083 at 200 ms, 0.34 at 25 ms; fixed: phase control by design, first
  pulse covariate from the stationary twin; Neon's causal AR extension rejected, since the coherence time limits any
  forecast); the 8 ms arrival bound was derived wrongly (fixed: 6 ms via the GABA path, test pins it to the delays);
  the ladder had no stop-state, censoring or seed-21 reference gate (fixed); `positive_control` defaulted missing
  stop records to False (fixed: complete records required; sign flagged confounded when seeds stop); stop-state
  predicate, false-excursion count and band peak frequency named in code (`is_stop_state`, `run_recovery` on the
  stationary run, `band_peak_hz`); alpha = 0 runs at seeds 4-10 in record mode; overlapping pulses refused;
  `classify_recovery` length check. 30 of 30 rule mutants killed.
- Rev 12 (2026-12-03), Gemini Neon review of 86f45a4, REVISE 90/100 (physics 23/25, controls 23/25, readouts
  22/25, seal readiness 22/25), and Sonnet reviewer, PASS-WITH-MINORS; findings checked by the lead: the claim
  that a stationary run equals its perturbation run before arrival had no closed-loop evidence (fixed: seed-99
  1 s closed-loop smoke, alpha 1, E only and interneuron +0.14 mm, bitwise equal before arrival step 5020;
  `scripts/eph1_twin_check.py` added to the post-seal order for every perturbation run); the 6 ms arrival bound
  missed the interneuron-arm ephaptic path at 4.1 ms (fixed: 4 ms for every arm; observed first S PV change
  4.7 ms in that arm); the in vivo field check had no code (fixed: `field_p99`, `in_vivo_field_ok`,
  `scripts/eph1_field_check.py`); RWS timestamps moved to `rws_time_ms` with the delay pinned to
  `scripts/e2_motif_figure.py`; D_pipe pinned by a test; `PHASE_EDGE_MS` stated; guards: boolean stop states
  in `positive_control`, all three units in `is_stop_state`, list lengths in `ladder_choice`, dt in `envelope`,
  finite scalars in `classify_recovery`; the mutation check runs on a temporary copy, never on the tracked
  module. 41 of 41 rule mutants killed. Not changed: the packet's seeds 4-10 record runs were already in this
  spec (packet synced).
- Rev 13 (2026-12-03), Gemini Neon review of 04ed980, REVISE 93/100 (physics 24/25, controls 24/25, readouts
  24/25, seal readiness 21/25), and Sonnet reviewer, PASS-WITH-MINORS; findings checked by the lead: the twin
  check read the onset from a config file (the record has no `config` key), skipped q when both files were
  missing, passed a pair with no difference at all, and had no test (fixed: onset from the run record;
  `twin_verdict` requires q for EPH-1 runs, arrival inside the run, spikes before arrival and some
  difference, with a planted test and six mutants); the 4.7 ms value is an S PV spike time, its GABA reaches
  x_S at 6.7 ms (wording fixed; the 4 ms bound stands on the 4.1 ms derivation); `first_diff_step` docstring
  (NaN bit patterns) and zero-row case; `eph1_field_check.py` refuses another dt, local-only runs and a wrong
  q shape; the smoke was rerun at 04ed980 and its twin-check JSONs committed (first-difference steps equal to
  the first run). 47 of 47 rule mutants killed. Neon closure review of 9e0d7c8: PASS-WITH-MINORS 98/100; its
  minors fixed: the seed-21 reference is the alpha = 0 (record only) stationary run, the mode of its pulsed
  twins (the twin check refuses differing arm configs), and the receipt names the twin-check JSON files.
