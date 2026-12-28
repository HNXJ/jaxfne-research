# Synthesis: `WP-1` — Zero-DC Diffusive vs. Unipolar Ephaptic Coupling Ablation (`Lite R1`)

**Date:** `2026-12-28`  
**Author:** `HN`  
**Receipt:** [`works/fixation-oglo/data/techtree_lite_ephaptic_ablation_v1.json`](../../../works/fixation-oglo/data/techtree_lite_ephaptic_ablation_v1.json)  
**Seeds:** `[14151..14160]` (`n = 10`, disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, R3 `[14141..14150]`, and locked confirmatory `[14127..14134]`)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, `cpu`, `elapsed_s = 28.30 s`, `empirical_omission_data_accessed = False`

## Hypothesis & Result

Unipolar ephaptic coupling (`Phi_i = alpha * sum_j M_ij (v_j - v_rest)`) injects a positive common-mode DC current whenever neurons fire above `v_rest = -65 mV`, creating the `alpha = 0.02` tracking-error penalty observed in `Lite R1` and `Lite R3`. Replacing it with zero-DC diffusive coupling (`Phi_i = alpha * sum_j M_ij (v_j - v_i)`) eliminates the common-mode bias:

| Arm | Rule | Completed | Mean Active Error | Mean Exc Rate | Mean `phi` (`mV/ms`) |
|---|---|---:|---:|---:|---:|
| `alpha_0` | `alpha = 0.0` | `10/10` | `0.3900` | `4.17 Hz` | `+0.00000` |
| `unipolar_002` | `alpha * M (v_j - v_rest)` | `10/10` | `0.4955` | `6.29 Hz` | `+0.13620` |
| **`diffusive_002`** | **`alpha * M (v_j - v_i)`** | **`10/10`** | **`0.3024`** | **`3.27 Hz`** | **`-0.00031`** |

### Paired CRN Contrasts (Exact Two-Sided Sign-Flip, `2^10 = 1,024`)
- `unipolar_002 − alpha_0`: **`+0.1055`** `[+0.0472, +0.1638]`, `p_sf = 0.00586` (replicates R1/R3 penalty).
- `diffusive_002 − alpha_0`: **`−0.0876`** `[−0.1410, −0.0343]`, `p_sf = 0.00977` (**beats `alpha = 0` baseline**).
- `diffusive_002 − unipolar_002`: **`−0.1931`** `[−0.2264, −0.1598]`, **`p_sf = 0.00195`** (`10/10` unanimous).

## Caveat
`diffusive_002` is a voltage-difference diffusive coupling (zero uniform DC mode; `mean phi = -0.00031 mV/ms`), which simultaneously lowers mean excitatory rate (`6.29 → 3.27 Hz`, lower adaptation/drive load) and improves tracking error; decoupling rate-lowering from lateral sharpening remains a clean follow-up check (e.g., matching tonic rate via `i_bg_e_pA`) before promoting diffusive coupling into `Lite R4+`.
