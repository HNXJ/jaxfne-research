"""Unit tests for JDNA species compression/decompression (mouse, macaque, human) on jaxfne 0.5.18."""
from __future__ import annotations

import pytest

from jomission.integrated.core import (
    AugmentationConfig,
    compute_four_modality_observables,
    simulate_integrated_column_batch,
)
from jomission.integrated.jdna_species import (
    SPECIES_SCAFFOLDS,
    build_species_pseudogenome,
    decompress_species_genome,
    species_tensor_to_integrated_column_config,
)


def test_all_three_species_validate_and_have_distinct_hashes() -> None:
    hashes = set()
    p_shas = set()
    for sp in ("mouse", "macaque", "human"):
        assert sp in SPECIES_SCAFFOLDS
        pg = build_species_pseudogenome(sp)
        assert pg is not None
        dec = decompress_species_genome(sp, scale_n=1.0, dev_seed=7100)
        assert dec["deterministic_replay_ok"] is True
        assert dec["total_neurons"] == 500
        assert dec["expansion_factor"] > 1.0
        assert dec["qualitative_laminar_scaffold"] is True
        hashes.add(dec["genome_rules_hash"])
        p_shas.add(dec["phenotype_sha256"])
    assert len(hashes) == 3
    assert len(p_shas) == 3


def test_scale_n_augmentation_doubles_neuron_count() -> None:
    d1 = decompress_species_genome("macaque", scale_n=1.0, dev_seed=7101)
    d2 = decompress_species_genome("macaque", scale_n=2.0, dev_seed=7101)
    assert d2["total_neurons"] == 2 * d1["total_neurons"]
    assert d2["expansion_factor"] > d1["expansion_factor"]


def test_species_bridges_to_four_modality_integrated_column() -> None:
    dec = decompress_species_genome("human", scale_n=1.0, dev_seed=7102)
    cfg = species_tensor_to_integrated_column_config(dec, target_column_neurons=40, duration_ms=250.0)
    aug = AugmentationConfig(n_columns=4, n_sensors=8)
    batch = simulate_integrated_column_batch([7018], cfg, scale_n=1.0)
    obs = compute_four_modality_observables(batch, cfg, aug, scale_n=1.0)
    assert obs["lfp"]["kirchhoff_max_abs_net_nA"] < 1e-12
    assert obs["lfp"]["parseval_rel_err"] < 1e-4
    assert obs["eeg"]["rms_V"] > 0.0


def test_unknown_species_raises() -> None:
    with pytest.raises(ValueError, match="Unknown species"):
        build_species_pseudogenome("alien")
