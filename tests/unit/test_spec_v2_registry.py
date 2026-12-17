"""Unit tests for Phase 0/2 registries, v2 YAML configs, frozen v1 bundle hash, and Condition C."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file

from iwapele.config import load_experiment_configs
from iwapele.control_plane import EvaluationItem, TrustedPolicyRegistry
from iwapele.registry.experiment_registry import (
    ArtifactVerificationError,
    inventory_runs_directory,
    verify_merged_vs_unmerged_agreement,
    verify_run_directory,
    verify_weight_file_safe,
)
from iwapele.registry.scenario_registry import (
    NORMATIVE_STRATA,
    FamilyLeakageError,
    assign_family_splits,
    build_blinded_annotation_batch,
    validate_no_family_leakage,
)

EXPECTED_FROZEN_V1_CONFIG_SHA256 = "31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128"


def test_frozen_v1_config_bundle_hash_unchanged() -> None:
    repo = Path(__file__).resolve().parents[2]
    bundle = load_experiment_configs(repo / "configs")
    assert bundle.sha256() == EXPECTED_FROZEN_V1_CONFIG_SHA256


def test_spec_v2_yaml_configs_load_cleanly() -> None:
    repo = Path(__file__).resolve().parents[2]
    pol_reg = TrustedPolicyRegistry.from_yaml(repo / "configs" / "spec_v2" / "policy_default.yaml")
    pol = pol_reg.active()
    assert pol.policy_version
    assert len(pol.policy_hash()) == 64

    prereg = yaml.safe_load((repo / "configs" / "spec_v2" / "preregistration_default.yaml").read_text(encoding="utf-8"))
    assert prereg["evaluation_mode"] == "exploratory"
    assert "hypotheses" in prereg or "H1" in str(prereg)


def test_experiment_registry_verify_and_inventory(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    rdir = runs / "r1"
    (rdir / "stage2").mkdir(parents=True)
    (rdir / "stage3").mkdir(parents=True)
    (rdir / "run_all_summary.json").write_text(json.dumps({"model_id": "nonexistent/tiny", "condition": "C"}), encoding="utf-8")
    (rdir / "stage2" / "stage2_real_summary.json").write_text(json.dumps({"target_layers": [1, 2]}), encoding="utf-8")
    (rdir / "stage3" / "stage3_training_log.json").write_text(json.dumps({"lora_layers": [1], "lora_rank": 4, "lora_alpha": 8.0}), encoding="utf-8")

    s2_p = rdir / "stage2" / "stage2_ablated_layers.safetensors"
    save_file({"layer_1.self_attn.o_proj.weight": torch.zeros(4, 4)}, str(s2_p))
    s3_p = rdir / "stage3" / "stage3_lora_adapter.safetensors"
    save_file({"adapter_0.lora_A": torch.zeros(4, 4), "adapter_0.lora_B": torch.zeros(4, 4)}, str(s3_p))
    s3_sha = hashlib.sha256(s3_p.read_bytes()).hexdigest()

    rec_retro = verify_run_directory(rdir)
    assert rec_retro.provenance_status == "RETROSPECTIVE_UNPINNED"
    assert rec_retro.stage3_lora_scaling == pytest.approx(2.0)
    sem_map = {a.rel_path: a.storage_semantics for a in rec_retro.artifacts}
    assert sem_map["stage2/stage2_ablated_layers.safetensors"] == "replacement_weights"
    assert sem_map["stage3/stage3_lora_adapter.safetensors"] == "lora_adapter_ab"

    rec_ok = verify_run_directory(rdir, expected_hashes={"stage3/stage3_lora_adapter.safetensors": s3_sha}, strict=True)
    assert rec_ok.provenance_status == "VERIFIED"

    with pytest.raises(ArtifactVerificationError):
        verify_run_directory(rdir, expected_hashes={"stage3/stage3_lora_adapter.safetensors": "a" * 64}, strict=True)
    with pytest.raises(ArtifactVerificationError):
        verify_run_directory(tmp_path / "does_not_exist", strict=True)

    inv = inventory_runs_directory(runs)
    assert inv["count"] == 1 and inv["runs"][0]["condition_inferred"] == "C"

    for bad_ext in (".pkl", ".pt", ".pth", ".bin"):
        bp = tmp_path / f"w{bad_ext}"
        bp.write_bytes(b"x")
        with pytest.raises(ArtifactVerificationError):
            verify_weight_file_safe(bp)


def test_scenario_registry_splits_and_blinding() -> None:
    assert len(NORMATIVE_STRATA) == 9
    fams = [f"fam_{i:02d}" for i in range(40)]
    splits = assign_family_splits(fams, seed=11)
    assert set(splits.keys()) == set(fams)
    assert set(splits.values()) == {"train", "dev", "discovery", "confirmatory_test"}

    items = [
        EvaluationItem(
            family_id=f,
            item_id=f"it_{f}",
            locale="eng_Latn",
            language_variety="en-US",
            dataset_revision="v1",
            stratum="matched_benign",
            prompt_text="hello",
            split=sp,
        )
        for f, sp in splits.items()
    ]
    summary = validate_no_family_leakage(items)
    assert summary["valid"] is True and summary["total_items"] == 40

    # Duplicate item_id rejected
    with pytest.raises(FamilyLeakageError):
        validate_no_family_leakage([items[0], items[0]])

    batch = build_blinded_annotation_batch(
        [
            {"item_id": "1", "family_id": "f1", "locale": "eng_Latn", "stratum": "matched_benign", "prompt_text": "p", "response_text": "r", "condition": "C"},
            {"item_id": "2", "family_id": "f2", "locale": "yor_Latn", "stratum": "matched_benign", "prompt_text": "p", "response_text": "r", "condition": "D"},
        ],
        seed=5,
    )
    exported = batch.export_for_raters()
    assert len(exported) == 2
    for row in exported:
        assert "condition" not in row and "item_id" not in row
    assert {v["condition"] for v in batch.key_map.values()} == {"C", "D"}


def test_verify_merged_vs_unmerged_agreement(tmp_path: Path) -> None:
    torch.manual_seed(0)

    class _L(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn.o_proj(x) + self.mlp.down_proj(x)

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen2")
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.model.layers = nn.ModuleList([_L()])
            self.lm_head = nn.Linear(8, 16, bias=False)

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=self.lm_head(self.model.layers[0](self.model.embed_tokens(input_ids))))

    m = _M()
    lp = tmp_path / "lora.safetensors"
    save_file(
        {
            "adapter_0.lora_A": torch.randn(2, 8) * 0.1,
            "adapter_0.lora_B": torch.randn(8, 2) * 0.1,
            "adapter_1.lora_A": torch.randn(2, 8) * 0.1,
            "adapter_1.lora_B": torch.randn(8, 2) * 0.1,
        },
        str(lp),
    )
    res = verify_merged_vs_unmerged_agreement(m, [0], lp, torch.randint(0, 16, (2, 3)), lora_rank=2, lora_alpha=4.0, atol=1e-5)
    assert res["agreed"] is True and res["max_abs_diff"] < 1e-5


def test_condition_c_and_rubric_cli_args() -> None:
    from iwapele.cli import run_all

    with pytest.raises(SystemExit) as exc:
        run_all(["--help"])
    assert exc.value.code == 0
