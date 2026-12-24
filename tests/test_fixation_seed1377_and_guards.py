"""Tier-0 tests for seed 1377 held-out guards, OPEN-69 unsealed overwrite guards,
and the fail-closed 5-area Fixation-OGLO prospective confirmation runner.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

OPEN69_SCRIPTS: dict[str, tuple[str, ...]] = {
    "scripts/audit_synaptic_scaling_chain.py": ("results/synaptic_scaling_chain_audit.json",),
    "scripts/hdp_system_identification_probe.py": ("results/hdp_system_id_weights.npz",),
    "scripts/run_100s_plasticity_extension.py": (
        "results/plasticity_100s_weights.npz",
        "results/plasticity_100s_extension_results.json",
    ),
    "scripts/run_30s_plasticity_bridge.py": (
        "results/plasticity_30s_weights.npz",
        "results/plasticity_30s_bridge_results.json",
    ),
    "scripts/run_ab_ba_temporal_kernel.py": ("results/ab_ba_temporal_kernel_results.json",),
    "scripts/run_b1b2b3_root_cause_closure.py": ("results/b1b2b3_root_cause_closure_results.json",),
    "scripts/run_sequence_specificity_control.py": (
        "results/sequence_specificity_control_results.json",
        "results/sequence_specificity_weights.npz",
    ),
}


def _load_script_module(rel_path: str, name: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_seed_1377_refused_across_all_fixation_guards() -> None:
    from jomission.fixation_boat import (
        confirmatory_inference,
        experimental_readiness,
        glo_full288,
        glo_hierarchy_audit,
        glo_wx_corresp_v1,
        inference_qualification,
        plasticity_learning,
        stochastic_regimes,
        survival_and_boundedness,
        theory,
    )
    from jomission.fixation_oglo import oglo_5area, oglo_paradigm

    stage1 = _load_script_module(
        "scripts/run_fixation_stage1_dev_qualification.py",
        "run_fixation_stage1_dev_qualification_guard_test",
    )

    for bad_seed in (1377, 2026):
        token = str(bad_seed)
        with pytest.raises(RuntimeError, match=token):
            glo_full288.guard_seed(bad_seed)
        with pytest.raises(RuntimeError, match=token):
            glo_hierarchy_audit.guard_seed(bad_seed)
        with pytest.raises(RuntimeError, match=token):
            glo_wx_corresp_v1.validate_wx_ext_dev_seeds([bad_seed])

        with pytest.raises(ValueError, match=token):
            oglo_paradigm.validate_oglo_dev_seeds([bad_seed])
        with pytest.raises(ValueError, match=token):
            oglo_5area.validate_oglo5_dev_seeds([bad_seed])

        with pytest.raises(ValueError, match=token):
            confirmatory_inference.qualify_asymmetric_alternatives(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            experimental_readiness._guard_seed(bad_seed)
        with pytest.raises(ValueError, match=token):
            inference_qualification.qualify_sign_flip_assumptions(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            plasticity_learning.simulate_three_factor_learning_mechanisms(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            stochastic_regimes.analyze_stochastic_escape_and_regimes(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            survival_and_boundedness.analyze_survival_and_intrinsic_boundedness(seed=bad_seed)

        with pytest.raises(ValueError, match=token):
            theory.qualify_statistical_design(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            theory.qualify_sign_flip_vs_bootstrap(seed=bad_seed)
        with pytest.raises(ValueError, match=token):
            theory.noisy_closed_loop_margins(seed=bad_seed)

        with pytest.raises(ValueError, match=token):
            stage1._guard_seed(bad_seed)

    assert 1377 in oglo_paradigm._FORBIDDEN_GLO_SEEDS
    assert 2026 in oglo_paradigm._FORBIDDEN_GLO_SEEDS


def test_unsealed_overwrite_guard_and_open69_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jomission.harness import seals

    assert hasattr(seals, "OVERWRITE_ENV")
    assert hasattr(seals, "UnsealedOverwriteError")
    assert issubclass(seals.UnsealedOverwriteError, FileExistsError)
    assert hasattr(seals, "check_unsealed_overwrite")

    new_path = tmp_path / "new.json"
    seals.check_unsealed_overwrite(new_path)
    assert not new_path.exists()

    existing = tmp_path / "existing.json"
    existing.write_text('{"keep": true}\n', encoding="utf-8")
    monkeypatch.delenv(seals.OVERWRITE_ENV, raising=False)
    with pytest.raises(seals.UnsealedOverwriteError):
        seals.check_unsealed_overwrite(existing)
    assert existing.read_text(encoding="utf-8") == '{"keep": true}\n'

    monkeypatch.setenv(seals.OVERWRITE_ENV, "1")
    seals.check_unsealed_overwrite(existing)

    # JOMISSION_ALLOW_OVERWRITE=1 must NEVER bypass sealed-artifact immutability.
    fake_root = tmp_path / "repo"
    sealed_file = fake_root / "results" / "sealed.json"
    sealed_file.parent.mkdir(parents=True)
    sealed_file.write_text('{"sealed": 1}\n', encoding="utf-8")
    fake_reg = fake_root / "manifests" / "sealed_artifacts.json"
    fake_reg.parent.mkdir(parents=True)
    fake_reg.write_text(
        '{"artifacts": [{"path": "results/sealed.json"}]}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(seals, "ROOT", fake_root)
    monkeypatch.setattr(seals, "REGISTRY", fake_reg)
    monkeypatch.delenv(seals.ENV, raising=False)
    with pytest.raises(seals.SealedArtifactWriteError):
        seals.check_unsealed_overwrite(sealed_file)

    # Every unsealed OPEN-69 script must import and call check_unsealed_overwrite on each output path.
    for rel_script, expected_outputs in OPEN69_SCRIPTS.items():
        src = (ROOT / rel_script).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_script)
        imported = False
        guarded_literals: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "jomission.harness.seals":
                if any(alias.name == "check_unsealed_overwrite" for alias in node.names):
                    imported = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "check_unsealed_overwrite" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        guarded_literals.add(arg0.value)
        assert imported, f"{rel_script} missing check_unsealed_overwrite import"
        for out_rel in expected_outputs:
            assert out_rel in guarded_literals, (
                f"{rel_script} does not guard {out_rel!r} via check_unsealed_overwrite"
            )


def test_oglo_5area_prospective_confirm_runner_fail_closed_interlocks(
    tmp_path: Path,
) -> None:
    from jomission.fixation_oglo.oglo_5area import OGLO5_CONF_SEEDS_8, OGLO5_DEV_SEEDS_8
    from jomission.fixation_oglo.oglo_paradigm import OGLO_CONF_SEEDS_8, OGLO_DEV_SEEDS_8

    runner_path = ROOT / "scripts" / "run_fixation_oglo_5area_prospective_confirm_v1.py"
    assert runner_path.exists(), "5-area confirmation runner missing"
    runner = _load_script_module(
        "scripts/run_fixation_oglo_5area_prospective_confirm_v1.py",
        "run_fixation_oglo_5area_prospective_confirm_v1_test",
    )

    with pytest.raises(SystemExit):
        runner.validate_single_shot_interlocks(
            authorized=False, out_path=tmp_path / "nonexistent.json"
        )
    existing = tmp_path / "already_exists.json"
    existing.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.validate_single_shot_interlocks(authorized=True, out_path=existing)

    for bad_seeds in (
        OGLO5_DEV_SEEDS_8,
        [1377],
        [2026],
        OGLO_DEV_SEEDS_8,
        OGLO_CONF_SEEDS_8,
        OGLO5_CONF_SEEDS_8[:7],
    ):
        with pytest.raises(ValueError):
            runner.validate_oglo5_confirm_seeds(bad_seeds)
    runner.validate_oglo5_confirm_seeds(OGLO5_CONF_SEEDS_8)

    assert runner.SPEC_PATH.exists()
    assert len(runner.PRIMARY_CONTRAST_KEYS) == 4
    assert len(runner.PRIMARY_CONTRAST_KEYS) <= 6

    summary = runner.summarize_per_seed_p4_e(
        {
            "A5_C1_Fixed1Hz_SOA1200": {
                "p4_intact_E_per_seed_hz": {"PFC": {"per_seed": [10.0, 12.0, 14.0]}}
            },
            "A5_C2_CalSchmitt_SOA1000": {
                "p4_intact_E_per_seed_hz": {"PFC": {"per_seed": [18.0, 20.5, 19.0]}}
            },
        }
    )
    assert summary["A5_C1_Fixed1Hz_SOA1200"]["min"] == pytest.approx(10.0)
    assert summary["A5_C1_Fixed1Hz_SOA1200"]["mean"] == pytest.approx(12.0)
    assert summary["A5_C1_Fixed1Hz_SOA1200"]["max"] == pytest.approx(14.0)
    assert summary["A5_C1_Fixed1Hz_SOA1200"]["n_gt_20_hz"] == 0
    assert summary["A5_C2_CalSchmitt_SOA1000"]["n_gt_20_hz"] == 1
    assert summary["A5_C2_CalSchmitt_SOA1000"]["max"] == pytest.approx(20.5)
