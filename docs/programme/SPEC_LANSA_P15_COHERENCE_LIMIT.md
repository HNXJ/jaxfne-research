# SPEC_LANSA_P15_COHERENCE_LIMIT — Analytical Synthesis of `P11–P14` Under Theorem P13-M1

**Status:** ANALYTICAL SYNTHESIS (`dev`, `2026-12-18`, zero GPU cost)  
**Scope:** Synthesizes observed `P11` (`n=3 × 11`), `P12` (`n=3 × 5`), `P13` (`n=3 × 4`), and `P14` (`n=8 × 4`) receipts under Theorem P13-M1 without new spiking runs.

---

## 1. Universal Quantitative Bottleneck Across `P11–P14`

Across all tested local (`P11`) and 2-area (`P12–P14`) realizations on `jaxfne 0.5.8 / 0.5.17`, Theorem P13-M1 ($\Delta_{\theta-\alpha\beta} = \Delta_0 + \Delta_{\mathrm{coh},S} - \Delta_{\mathrm{coh},D}$, max closure error `1.94e-16`) reveals a striking invariant:

| Regime | $\Delta_0$ (Self) | $\Delta_{\mathrm{coh},S}$ (Sup Coh) | $-\Delta_{\mathrm{coh},D}$ (Deep Coh) | Net $\Delta_{\theta-\alpha\beta}$ |
|---|---:|---:|---:|---:|
| `P12 A0_Uncoupled` (`n=3`) | `+0.0361` | `-0.0783` | `+0.0994` | `+0.0571 ± 0.0189` |
| `P12 A3_PhysDelay_Loop` (`n=3`) | `+0.0264` | `-0.1752` | `+0.1421` | `-0.0068 ± 0.0133` |
| `P14 K0_AMPA50_NMDA50` (`n=8`) | `+0.0204` | `-0.1368` | `+0.1330` | `+0.0167 ± 0.0200` |
| `P14 K1_NMDA50` (`n=8`) | `+0.0116` | `-0.1214` | `+0.0669` | `-0.0429 ± 0.0442` |
| `P14 K2_NMDA100` (`n=8`) | `+0.0137` | `-0.1134` | `+0.0603` | `-0.0394 ± 0.0662` |
| `P14 K3_NMDA150` (`n=8`) | `+0.0111` | `-0.1698` | `+0.1386` | `-0.0201 ± 0.0534` |

1. **What already works:** Single-cell self-power ($\Delta_0 > 0$) and deep collective coherence ($-\Delta_{\mathrm{coh},D} > 0$) **consistently favor** $\theta > \alpha\beta$ inversion in every baseline and interareal arm.
2. **What universally opposes inversion:** Superficial cross-cell coherence is **consistently $\alpha/\beta$-biased** ($\Delta_{\mathrm{coh},S} \in [-0.175, -0.078]$).
3. **Why `P14` (`n=8`) overturned `P13` (`n=3`):** Slowing `V4_D_E -> V1_S_SST` feedback to `100% NMDA` (`50–150 ms`) achieved `+11.09 dB` feedback selectivity (`K2 - K0`, $d_z = +7.32$), yet failed to lift $\Delta_{\mathrm{coh},S}$ (`+0.0234 [-0.1394, +0.1863]`) while **significantly degrading favorable deep coherence** (`-0.0728 [-0.1371, -0.0084]`, $d_z = -0.95$).
4. **Why local `P11` interventions also failed:** Local sheet expansion (`T1a/b`, `T2`), uniform/superficial slow NMDA (`T3a/b`), and superficial spike-frequency adaptation (`T3c`, `150 ms`) either left $\Delta_{\theta-\alpha\beta}$ unchanged or worsened it (`-0.33` to `-0.03`).

---

## 2. Falsifiable Mechanistic Hypothesis for Next Spiking Campaign

Because $\Delta_{\mathrm{coh},S} = \log_{10}(M_{S,\theta}/M_{S,\alpha\beta}) < 0$ arises from `10–30 Hz` recurrent `S_E <-> S_PV` / `S_E <-> S_E` loop amplification inside `V1_S`, **future spiking work should target superficial `10–30 Hz` loop damping directly** (e.g., `S_E` subthreshold $I_h$ / HCN resonance at `5–7 Hz` or `S_SST`-mediated **divisive** dendritic inhibition of `S_E` $\alpha/\beta$ synchrony) rather than further `V4 -> V1` receptor-kinetics sweeps. Any such intervention must be preregistered with Theorem P13-M1 decomposition and `n >= 8` paired seeds.
