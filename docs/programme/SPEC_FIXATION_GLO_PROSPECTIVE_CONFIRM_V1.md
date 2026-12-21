# SPEC: Fixation-GLO Fresh Prospective Confirmation Protocol (v1)

- **Status:** PROPOSED — **AWAITING OWNER AUTHORIZATION (DO NOT EXECUTE)**
- **Selected Frozen Architecture:** `B8_A_GainMatched_DualSign` (exact `FROZEN_W` / `FROZEN_R` + smooth 2-stage continuous-time cascade `C3` + gain-normalized dual-sign prediction error `err_pfc_gain = 0.70`, zero `V1` weight edits)
- **Development Baseline:** `HNXJ/jaxfne-research@dev` (`59f3734f` + Block 8 qualification receipt `results/fixation_boat/fixation_glo_block8_qualification_v1.json`)
- **Fresh Held-Out Confirmation Seeds (PROPOSED):** `CONF_SEEDS_8 = [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]` (strictly disjoint from `DEV_SEEDS_8 = [2018..2025]` and permanently retired `seed 2026`)
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`; `Fixation-OGLO` locked)
- **No Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control matching `PMC11741236 Fig. 1b`.

---

## 1. Frozen Model Configuration

Exact configuration (zero retuning permitted before or during confirmation):
- **Connectivity (`build_b5_weights`):** `FROZEN_W` (`ms_lo=0.24, ms_hi=0.36, ms_p=0.50, ss_gain=2.8, ff14_scale=3.2, ff4p_scale=2.8, p_err=0.125, fb_pfc_v4_scale=1.20, fb_v4_v1_scale=0.10, sparse_fb_frac=0.30, laminar_ei=True`).
- **Dynamics (`build_b7_traced_runner`):** `FROZEN_R` with `use_cascade=True` (smooth equal-tau-safe `C3`: `tau1=linspace(1.2, 1.8, 12)`, `tau2=1.2*tau1`, `alpha=0.85`, `beta=0.65`, `theta=linspace(0.05, 0.85, 12)`, `sigma=0.045`, `gate=0.04`), `use_dual_sign_pe=True`, **`err_pfc_gain=0.70`**.
- **Trial protocol:** `N_HAB=120, N_MAIN=100, N_CTRL=80, N_PLO=80, N_RRRR=40`, counterbalanced `AAAB/AAAA` (even seeds) vs `BBBA/BBBB` (odd seeds), paired-plasticity control.

---

## 2. Pre-Registered Primary & Secondary Estimands

### Primary Confirmatory Endpoints (Double Dissociation + Empirical Replication)
1. **`P1` (LO ubiquity & magnitude):** sig. positive cluster-perm LO in all 3 areas (`V1, V4, PFC`), median unit prevalence `≥ 50%`.
2. **`P2` (LO ascending FF latency gradient):** `lat(V1) < lat(V4) < lat(PFC)`, slope `> 0` (`p_sf < 0.05`), `lat(V1) ≤ 150 ms`.
3. **`P4` (LO context-probability independence):** non-universal inverse `p_LO` scaling (not sig. inverse in `V1` and `≤ 1` area total).
4. **`P5` (GO anatomical restriction):** sig. positive `PFC GO` (`raw_hz > 0`, `pop_cluster_perm sig = True`), non-significant `V1 GO`, `|V1 GO| / |PFC GO| < 0.15`.
5. **Calibrated null GO excess (`P6` sparsity check):** `PFC` single-unit GO prevalence significantly exceeds area-specific split-half control null (`excess > 0, p_sf < 0.05`), and `V1` GO prevalence `≤ 2.0%`.
6. **Item 3 genuine `P4` GO generation:** `PFC allE ΔP4 > 0` (`p_sf < 0.05`) and `ΔP4 > ΔP3` (rules out `P3` baseline-subtraction artifact).
7. **2×2 `(STD × Context)` double dissociation at `P1..P4` conductance-matched operating point:**
   - `STD main effect` on `V1 LO` and `V4 LO` `> 0` (`p_sf < 0.05`), `NoSTD` collapses `V1/V4 LO` while keeping `V4 E < 10 Hz, PFC E < 15 Hz`.
   - `Context main effect` on `PFC GO` `> 0` (`p_sf < 0.05`), `StaticW` abolishes `PFC GO`.

### Secondary / Descriptive Endpoints (Pre-Registered Honestly as Open/Partial)
- **`P3` (`V1` L2/3 enrichment):** expected negative/unresolved (`V1 S − M < 0`) in base `V1` architecture; explicitly preserved as a limitation.
- **`P7` (`LO − GO` latency interaction):** report exact slope, interaction, `p_sf`, and `PFC XG − M GO`.
- **`P8` (Granger causality dissociation):** report early/late `ΔGC` and `LO − GO` differential contrast.
- **`P9` (E vs I GO recruitment):** report `PFC E/PV/SST GO` raw Hz, 95% CIs, ratios, and cluster-perm `p_min`. **Never infer equivalence from nonsignificance.**
- **`P10` (Early-vs-late GO adaptation):** descriptive only.

---

## 3. Physiological Admissibility Bounds, Falsifiers & Stopping Rules

- **Admissibility gate:** `V1, V4, PFC` mean `P4` E rates in `[2.0, 20.0] Hz`; `PFC_tgt ΔP4 < 30.0 Hz`; `FSI_V4 > 0.70`; `V1 GO ≤ 2.0%`.
- **Single-shot confirmation:** Execute `CONF_SEEDS_8` **once** after explicit owner sign-off. No retuning, seed replacement, or post-hoc threshold edits. Report all passes, partials, and failures verbatim.
- **Owner-reserved boundaries:** Executing `CONF_SEEDS_8`, pushing `origin/main`, accessing protected empirical datasets, unlocking `Fixation-OGLO`, or publishing requires explicit separate owner authorization.
