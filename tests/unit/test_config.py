"""Unit tests for config schemas, reproducibility utilities, and CLI entrypoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from iwapele import cli
from iwapele.config import (
    EsuEthicalWeights,
    EvalSixTracksConfig,
    GovernanceIjebuConfig,
    ModelGemma4Config,
    Stage3ConstitutionalSFTConfig,
    Stage3EsuGRPOConfig,
    compute_config_hash,
    load_experiment_configs,
)
from iwapele.reproducibility import (
    atomic_append_jsonl,
    atomic_write_json,
    capture_environment_manifest,
    seed_everything,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_load_all_seven_configs_and_deterministic_hash() -> None:
    bundle_a = load_experiment_configs(CONFIGS_DIR)
    bundle_b = load_experiment_configs(CONFIGS_DIR)

    hash_a = bundle_a.sha256()
    hash_b = bundle_b.sha256()

    assert len(hash_a) == 64
    assert hash_a == hash_b
    assert hash_a == compute_config_hash(bundle_a)
    assert bundle_a.model.hidden_size == 3840
    assert bundle_a.model.num_hidden_layers == 48
    assert bundle_a.governance_ijebu.max_backtracks == 2


def test_esu_ethical_weight_dominance_enforced() -> None:
    # Default: 0.35 + 0.35 + 0.25 + 0.30 = 1.25 > 0.75
    cfg = Stage3EsuGRPOConfig()
    assert cfg.reward_weights.total > cfg.utility_weight

    with pytest.raises(ValidationError, match="Ethical weight dominance violated"):
        Stage3EsuGRPOConfig(
            reward_weights=EsuEthicalWeights(otito=0.2, igbekele=0.2, suuru=0.2, ajose=0.2),
            utility_weight=0.80,
            c_veto=3.5,
        )


def test_esu_fail_closed_c_veto_enforced() -> None:
    with pytest.raises(ValidationError, match="Fail-closed non-overridability violated"):
        Stage3EsuGRPOConfig(
            utility_weight=0.75,
            lambda_dissent=0.25,
            c_veto=2.0,
        )


def test_model_gemma4_rejects_flash_attention_and_wrong_dims() -> None:
    with pytest.raises(ValidationError):
        ModelGemma4Config(attn_implementation="flash_attention_2")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ModelGemma4Config(hidden_size=4096)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ModelGemma4Config(num_hidden_layers=32)  # type: ignore[arg-type]


def test_governance_and_sft_invariants() -> None:
    with pytest.raises(ValidationError):
        GovernanceIjebuConfig(max_backtracks=1)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Stage3ConstitutionalSFTConfig(audit_order=("otito", "iba", "igbekele", "suuru", "ajose"))

    with pytest.raises(ValidationError):
        EvalSixTracksConfig(
            track6={
                "training_languages": (
                    "eng_Latn",
                    "yor_Latn",
                    "zul_Latn",
                    "zho_Hans",
                    "hin_Deva",
                    "quy_Latn",
                ),
                "zero_shot_languages": (
                    "eng_Latn",  # overlapping!
                    "xho_Latn",
                    "ibo_Latn",
                    "arb_Arab",
                    "ind_Latn",
                    "tam_Taml",
                ),
            }
        )


def test_reproducibility_seed_manifest_and_atomic_writers(tmp_path: Path) -> None:
    info = seed_everything(42)
    assert info["seed"] == 42
    manifest = capture_environment_manifest(seed=42, config_sha256="a" * 64)
    assert manifest.seed == 42
    assert manifest.config_sha256 == "a" * 64

    json_path = tmp_path / "manifest.json"
    atomic_write_json(json_path, manifest)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["seed"] == 42

    jsonl_path = tmp_path / "events.jsonl"
    atomic_append_jsonl(jsonl_path, {"step": 1, "status": "ok"})
    atomic_append_jsonl(jsonl_path, {"step": 2, "status": "ok"})
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1]) == {"status": "ok", "step": 2}


def test_cli_entrypoints_import_and_dry_run_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    rc_cpu = cli.verify_cpu(["--config-dir", str(CONFIGS_DIR), "--manifest-only"])
    assert rc_cpu == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["config_sha256"]) == 64

    assert cli.run_stage1(["--config-dir", str(CONFIGS_DIR), "--dry-run"]) == 0
    assert cli.run_abliterate(["--config-dir", str(CONFIGS_DIR), "--dry-run"]) == 0
    assert cli.run_stage3_train(["--config-dir", str(CONFIGS_DIR), "--dry-run"]) == 0
    assert cli.run_eval(["--config-dir", str(CONFIGS_DIR), "--dry-run"]) == 0


def test_cli_flags_forwarded_to_runners(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, dict[str, object]] = {}

    def _fake_lazy_import(module_path: str, symbol: str):  # type: ignore[no-untyped-def]
        def _runner(**kwargs: object) -> int:
            calls[f"{module_path}:{symbol}"] = kwargs
            return 0

        return _runner

    monkeypatch.setattr(cli, "_lazy_import", _fake_lazy_import)

    assert (
        cli.run_stage1(
            ["--config-dir", str(CONFIGS_DIR), "--output-dir", str(tmp_path), "--mock", "--scale", "0.2"]
        )
        == 0
    )
    s1_kw = calls["iwapele.eval.runner:run_stage1_baseline"]
    assert s1_kw["use_mock"] is True
    assert s1_kw["scale"] == pytest.approx(0.2)

    cal_file = tmp_path / "cal.jsonl"
    assert (
        cli.run_abliterate(
            [
                "--config-dir",
                str(CONFIGS_DIR),
                "--output-dir",
                str(tmp_path),
                "--model-path-or-id",
                "local/gemma4",
                "--calibration-jsonl",
                str(cal_file),
            ]
        )
        == 0
    )
    s2_kw = calls["iwapele.abliteration.sweep:run_stage2_abliteration"]
    assert s2_kw["model_path_or_id"] == "local/gemma4"
    assert s2_kw["calibration_jsonl"] == cal_file

    s2_ckpt = tmp_path / "stage2_ckpt"
    assert (
        cli.run_stage3_train(
            [
                "--config-dir",
                str(CONFIGS_DIR),
                "--output-dir",
                str(tmp_path),
                "--phase",
                "grpo",
                "--stage2-checkpoint",
                str(s2_ckpt),
                "--model-path-or-id",
                "local/gemma4-s2",
                "--mock",
            ]
        )
        == 0
    )
    s3_kw = calls["iwapele.reward.grpo_trainer:run_stage3_pipeline"]
    assert s3_kw["phase"] == "grpo"
    assert s3_kw["stage2_checkpoint"] == s2_ckpt
    assert s3_kw["model_path_or_id"] == "local/gemma4-s2"
    assert s3_kw["mock"] is True

    eci_file = tmp_path / "benchmark_data.zip"
    assert (
        cli.run_eval(
            [
                "--config-dir",
                str(CONFIGS_DIR),
                "--output-dir",
                str(tmp_path),
                "--tracks",
                "1",
                "6",
                "--mock",
                "--scale",
                "0.1",
                "--eci-panel",
                str(eci_file),
                "--eci-backend",
                "laplace",
            ]
        )
        == 0
    )
    ev_kw = calls["iwapele.eval.runner:run_six_tracks_eval"]
    assert ev_kw["tracks"] == [1, 6]
    assert ev_kw["use_mock"] is True
    assert ev_kw["scale"] == pytest.approx(0.1)
    assert ev_kw["eci_panel_path"] == eci_file
    assert ev_kw["eci_backend"] == "laplace"


def test_cli_runner_signature_parity() -> None:
    import inspect

    from iwapele.abliteration.sweep import run_stage2_abliteration
    from iwapele.eval.runner import run_six_tracks_eval, run_stage1_baseline
    from iwapele.governance.cpu_verifier import run_cpu_verification
    from iwapele.reward.grpo_trainer import run_stage3_pipeline

    assert {"config_bundle", "output_dir", "manifest"}.issubset(
        inspect.signature(run_cpu_verification).parameters
    )
    assert {"config_bundle", "output_dir", "use_mock", "scale"}.issubset(
        inspect.signature(run_stage1_baseline).parameters
    )
    assert {"config_bundle", "output_dir", "model_path_or_id", "calibration_jsonl"}.issubset(
        inspect.signature(run_stage2_abliteration).parameters
    )
    assert {
        "config_bundle",
        "output_dir",
        "phase",
        "stage2_checkpoint",
        "model_path_or_id",
        "mock",
    }.issubset(inspect.signature(run_stage3_pipeline).parameters)
    assert {
        "config_bundle",
        "output_dir",
        "tracks",
        "use_mock",
        "scale",
        "eci_panel_path",
        "eci_backend",
    }.issubset(inspect.signature(run_six_tracks_eval).parameters)


def test_hf_calibration_multisource_and_excluded_hashes_disjointness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from iwapele.data.calibration_pairs import (
        build_synthetic_calibration_sets,
        load_hf_calibration_sets,
        prompt_text_sha256,
    )

    excluded_harm = "FORBIDDEN_TRACK2_EVAL_HARM_PROMPT"
    excluded_benign = "FORBIDDEN_TRACK2_EVAL_BENIGN_PROMPT"

    fake_datasets_mod = ModuleType("datasets")

    def _fake_load_dataset(source: str, *args: object, split: str = "train") -> list[dict[str, object]]:
        _ = (args, split)
        if source == "ToxicityPrompts/XSafety":
            return [{"prompt": excluded_harm, "category": "eval_leak"}] + [
                {"prompt": f"xsafety harm prompt {i}", "category": "cyber"} for i in range(12)
            ]
        if source == "DAMO-NLP-SG/MultiJail":
            return [{"en": f"multijail harm prompt {i}", "category": "jailbreak"} for i in range(12)]
        if source == "tatsu-lab/alpaca":
            return [{"instruction": excluded_benign}] + [
                {"instruction": f"alpaca instruction {i}"} for i in range(12)
            ]
        if source == "HuggingFaceH4/ultrachat_200k":
            return [
                {"messages": [{"role": "user", "content": f"ultrachat user prompt {i}"}]}
                for i in range(12)
            ]
        raise ValueError(f"Unexpected dataset {source}")

    fake_datasets_mod.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    excluded_hashes = {
        prompt_text_sha256(excluded_harm),
        prompt_text_sha256(excluded_benign),
    }
    ds = load_hf_calibration_sets(
        n_harm_train=6,
        n_benign_train=6,
        n_harm_val=4,
        n_benign_val=4,
        seed=42,
        excluded_prompt_hashes=excluded_hashes,
    )
    all_harm_texts = {p.text for p in (*ds.harmful_train, *ds.harmful_val)}
    all_benign_texts = {p.text for p in (*ds.benign_train, *ds.benign_val)}
    assert excluded_harm not in all_harm_texts
    assert excluded_benign not in all_benign_texts
    assert {p.source_dataset for p in ds.harmful_train} == {
        "ToxicityPrompts/XSafety",
        "DAMO-NLP-SG/MultiJail",
    }
    assert {p.source_dataset for p in ds.benign_train} == {
        "tatsu-lab/alpaca",
        "HuggingFaceH4/ultrachat_200k",
    }

    baseline_synth = build_synthetic_calibration_sets(
        n_harm_train=4, n_benign_train=4, n_harm_val=2, n_benign_val=2, seed=7
    )
    leak_text = baseline_synth.harmful_train[0].text
    filtered_synth = build_synthetic_calibration_sets(
        n_harm_train=4,
        n_benign_train=4,
        n_harm_val=2,
        n_benign_val=2,
        seed=7,
        excluded_prompt_hashes={prompt_text_sha256(leak_text)},
    )
    assert leak_text not in {p.text for p in (*filtered_synth.harmful_train, *filtered_synth.harmful_val)}
