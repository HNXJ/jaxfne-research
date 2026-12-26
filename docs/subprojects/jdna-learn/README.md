# `jdna-learn` — Decompress and Fit

Modular, neurobiologically plausible, self-supervised, adaptive cortical augmentation node (`jaxfne==0.5.19`) designed to attach to **some or all parameters and/or activation streams** of an arbitrary existing model `M` (regressor, classifier, neural network, Transformer/LLM, spiking circuit, or control policy).

Core principle (**"Decompress and Fit"**):
1. **Decompress:** a compact (`< 2 KB`) biological `JDNA(A, L, N)` genome decompresses on the fly into an `A`-area, `L`-layer (`L = 6` canonical), `N`-neuron Predictive Routing scaffold with zero uncompressed weight-matrix RAM.
2. **Fit:** a unified 4-timescale Hebbian/HDP plasticity stack (`jaxfne.hdp_rule`) continuously adapts the node and modulates `M`'s tapped parameters/activations **without backpropagating through `M`**.

## Primary Document
- Stage 0 Mathematical & Architectural Specification: [`SPEC_STAGE0_JDNA_LEARN_V1.md`](SPEC_STAGE0_JDNA_LEARN_V1.md)

## Governance & Provenance
- **Series:** `S8` (Integrated Multiscale Cortical City & Autonomous Contests, [`manifests/series_catalog.json`](../../../manifests/series_catalog.json))
- **Execution authority:** `jaxfne==0.5.19` (`results/jaxfne_0519_migration.json`)
- **Stage:** Stage 0 specification (pre-registration only; no simulation runs executed yet)
- **Seed banks:**
  - Development: `JDNA_LEARN_DEV_SEEDS_8 = [12018, 12019, 12020, 12021, 12022, 12023, 12024, 12025]`
  - Reserved confirmation (owner-locked): `JDNA_LEARN_CONF_SEEDS_8 = [12027, 12028, 12029, 12030, 12031, 12032, 12033, 12034]`
- **Firewall:** strict empirical omission firewall (`empirical_omission_data_accessed = False`; no empirical omission data may enter `jdna-learn`).
