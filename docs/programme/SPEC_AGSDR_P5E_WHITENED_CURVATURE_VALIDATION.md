# SPEC_AGSDR_P5E_WHITENED_CURVATURE_VALIDATION — Unconfounded Validation of Curvature-Cancelled, Whitened, Empirical-Bayes, and Orthogonal AGSDR

- **Status:** `EXECUTED (v2) — SINGLE-PASS COMPLETE (2026-12-20); TITLE GATING: FAILED (CURRENT TITLE PRESERVED)`
- **Date:** `2026-12-19`
- **Programme:** `AGSDR` (`HNXJ/jaxfne-research`)
- **Primary Competitive Objective ("Outperform ALL"):** Because AGSDR strictly nests `AdamW`/`SGD` ($\alpha \equiv 1$, `T1`) and `Static-GSDR` ($\alpha \equiv c$, `T2`) as degenerate special cases, the goal of `AGSDR-P5e` is to **outperform ALL baselines simultaneously** (`M0a-WallMatched-AdamW-WD`, `M0c-WallMatched-SGD-Cos`, `M0b-Static-GSDR-0.90`, `M1-Static-GSDR-0.50`, `N1-Legacy-P5d`, and `M5`/`M6` on Track 1) under matched wall-clock budgets while never degrading clean stationary tasks (`B1` non-inferiority). Static GSDR is treated as a nested boundary check, not the primary opponent.
- **Pinned execution environment:** `jaxfne==0.5.17`, `optax==0.2.9` (`/home/hamm/.venvs/jaxfne/bin/python`)
- **Motivation:** Independent post-execution review (`fc52af30`, Gemini Helium High) of closed `AGSDR-P5d` (`2cc7d033`) identified three validation defects (Track 1 MLP cross-loop mismatch, Track 2 zero-centered prior / `weight_decay=0.0` confound, and Holm-masked `B1` safety gate) plus the primary mechanistic bottleneck (`N2-MatchedMean` beat `N1` on `31/36` Track 2 runs due to lagged-EMA curvature inflation, `753x` Euclidean stiffness domination, and unsmoothed $\alpha_t$ jitter). `AGSDR-P5e` repairs all validation defects (**V1–V5**) and tests the newly implemented Rank 1–5 controllers (`jomission/agsdr_optax.py`) prospectively.
- **Hard holds preserved:** Frozen Lean `T1–T27`, `P5b` (`c1ccae5`), `P5c` (`946888ae`), `P5d` (`2cc7d033`), `seed 2026`, `OGLO` firewall, `JaxFNE` `maintenance_only`, and all publication/release/title holds remain untouched.
- **Execution state:** `p5e_executed: true` (`results/agsdr/agsdr_p5e_beat_all_validation_v1.json`, SHA-256 `4e9b06968a7858d8a80b4efb27f13b2319897ac6b3d96bf7bb06141b1d381654`, `wall_clock_s = 1191.7`, `title_gating.passed = false`).

---

## 1. Validation Repairs Incorporated (`V1–V5`)

1. **`V1` — Unified Track 1 MLP parity & truly label-free `R_t`:** Every Track 1 MLP arm shares an identical, hash-verified `(batch_size=32, noise_fn, aux_fn)` loop with JIT warmup excluded from wall-clock timing. Replace supervised `g_r` with a truly label-free consistency/reconstruction auxiliary signal (zero `y` leakage). Include a **Zero-Info `R_t` Null Control** (pure noise `R_t` matched to $\|g_r\|$; adaptive controllers must drive $\bar{\alpha} \to 1.0$ and match `M0a` within TOST margin).
2. **`V2` — Off-center Track 2 ground truth & strong regularized baselines:** Draw $\theta^*_s$ off-center ($\|\mathbb{E}[\theta^*]\|_2 \ge 0.45$, e.g., $\theta^*_s \sim \mathcal{U}([+0.15, +0.95]^6)$) so zero-centered priors cannot provide accidental L2 shrinkage. Add `M0a-WallMatched-AdamW-WD` (matched L2 `weight_decay` + cosine LR decay) and `M0c-WallMatched-SGD-Cos`, plus a **Wrong-Center Prior Falsifier** (`prior` centered at `-0.5` when $\theta^* > 0$; adaptive controllers must reject the biased prior via $\alpha \to 1$).
3. **`V3` — Unmasked non-inferiority `B1` safety gate & symmetric log-ratio stats:** Replace Holm-masked `b1_no_harm` with a **one-sided unadjusted non-inferiority test** (`upper 95% CI of log(err_cand / err_M0a_WD) < log(1.10)` on **both** `theta_err` and `heldout_lfp_rmse`), validated by a **Planted-Harm Check** (`Static-0.05` on `B1` must fail). Report paired symmetric log-ratios `log(err_comp / err_cand)` across all seeds.
4. **`V4` — Clean variance vs. dual-bias separation in `B3`:** Split `B3` into `B3a-PureNoiseBurst` (`d_shift=0`, `n_std=3.40`) and `B3b-DriveMismatch` (`d_shift=2.0`, `n_std=0.85`), evaluated at matched burst-cycle phase (`t = 120, 240`).
5. **`V5` — Global-norm clipping & per-parameter errors:** Replace coordinate-wise `±10` clipping with `optax.clip_by_global_norm(10.0)` and report per-parameter recovery errors alongside aggregate $\|\hat{\theta} - \theta^*\|_2$.

---

## 2. Candidate Controllers & Baselines (`jomission/agsdr_optax.py`)

| Arm | Definition | Causal Class |
| --- | --- | --- |
| `M0a-WallMatched-AdamW-WD` | $\alpha_t \equiv 1.0$, matched L2 `weight_decay` + cosine LR, wall-matched | `ONLINE_CAUSAL` |
| `M0c-WallMatched-SGD-Cos` | $\alpha_t \equiv 1.0$, momentum SGD + cosine LR, wall-matched | `ONLINE_CAUSAL` |
| `M0b-Static-GSDR-0.90` | $\alpha_t \equiv 0.90$ | `ONLINE_CAUSAL` |
| `M1-Static-GSDR-0.50` | $\alpha_t \equiv 0.50$ | `ONLINE_CAUSAL` |
| `N1-Legacy-P5d` | `state_dependent_agsdr_optax_transform` (`P5d` baseline) | `ONLINE_CAUSAL` |
| `N2-MatchedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{E2}}$ (exact DC-isolation control) | `EX_POST_MECHANISTIC_CONTROL` |
| `E1-CurvSafe-RateLim` | `curvature_safe_agsdr_optax_transform` (Ranks 1 + 3) | `ONLINE_CAUSAL` |
| `E2-Whitened-AdamAGSDR` | `whitened_agsdr_optax_transform` (Ranks 1 + 2 + 3) | `ONLINE_CAUSAL` |
| `E3-Whitened-EB-Group` | `curvature_safe_agsdr_optax_transform(..., group_spec=HH_GROUP_SPEC, eb_kappa=4.0)` (Ranks 1 + 3 + 4) | `ONLINE_CAUSAL` |
| `E4-Orthogonal-NullSpace` | `orthogonal_agsdr_optax_transform` (Ranks 1 + 3 + 5) | `ONLINE_CAUSAL` |
| `E5-AGSDR-Envelope` | `envelope_agsdr_optax_transform` (Ranks 1 + 2 + 3 + 5 + 6: whitened + curvature-safe + CUSUM + rate-limited + orthogonal null-space + scale-invariant) | `ONLINE_CAUSAL` |

---

## 3. Frozen Statistical Plan, Resource Budget & Title Gating Rule

- **Seeds:** Single-pass $n = 12$ fresh paired seeds `SEEDS_P5E = [7301..7312]` (`df = 11`), strictly disjoint from `P5b` (`[7001..7008]`), `P5c` (`[7101..7112]`), `P5d` (`[7201..7212]`), and locked `seed 2026`.
- **Resource discipline:** `~/.claude/bin/suite_lock.py --ram-gb 12 --cpus 4` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **Multiplicity & 3-outcome rule:** Per-track Holm–Bonferroni FWER $\alpha = 0.05$ across confirmatory contrasts; strict `SUPERIOR` / `EQUIVALENT_OR_HARMFUL` (90% TOST CI within $\pm \Delta_{\mathrm{eq}}$ or significant harm) / `INCONCLUSIVE`.
- **Explicit Beat-All Title Gating Rule:** Current manuscript title (*Adaptive GSDR Outperforms Static GSDR When Supervision Is Sparse or Nonstationary*) remains verbatim unless an `ONLINE_CAUSAL` candidate (`E1–E5`) passes the unmasked `B1` non-inferiority gate + zero-info/wrong-prior falsifiers **and** achieves Holm–Bonferroni `SUPERIOR` over **all** baselines (`M0a-WallMatched-AdamW-WD`, `M0c-WallMatched-SGD-Cos`, `M0b-Static-GSDR-0.90`, `M1-Static-GSDR-0.50`) on `B2`, `B3a`, or `B3b` (on both `theta_err` and `heldout_lfp_rmse`). If passed, the manuscript title upgrades to a beat-all biophysical title (e.g., *Adaptive GSDR Outperforms Standard Optimizers in Noisy and Nonstationary Biophysical Circuits*), without framing nested static GSDR as a separate rival.

---

## 4. Authorization Sign-Off

- **Owner authorization:** Approved by HN (`2026-12-19`, exact protocol SHA `ffae2443077ed32277689430dba93c0f5bc0ed34`).
- **Execution state:** `p5e_executed: true` (`title_gating.passed = false`; `v3_planted_harm_failed_b1_as_required = true`).
- **Lineage closure:** Concluded without retuning or another Beat-All sweep; informational-utility derivation and distinct mechanism proposal (`ASPB-SCP`) archived in `docs/programme/NOTE_AGSDR_P5E_CLOSURE_AND_INFORMATIONAL_UTILITY.md`.
