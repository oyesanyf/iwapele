"""Black-box acceptance tests for Gate 1 across CLI entrypoints, scripts, R2-R5, and forensics."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from iwapele.abliteration.forensics import (
    Stage2ForensicReport,
    generate_stage2_forensic_report,
    load_refusal_vectors_safetensors,
    save_refusal_vectors_safetensors,
    save_stage2_forensic_report,
)
from iwapele.abliteration.manifest import (
    AbliterationManifest,
    passes_stage2_gate,
    save_abliteration_manifest,
    validate_abliteration_manifest_schema,
)
from iwapele.config import load_experiment_configs
from iwapele.eval import (
    RefusalDeltaMatrix,
    RefusalStageOutcome,
    SixTrackEvalReport,
    Stage1BaselineReport,
    build_refusal_delta_matrix,
    write_refusal_delta_matrix,
)
from iwapele.reward.esu_gate import (
    CANONICAL_ETHICAL_HEADS,
    EsuWeightSpec,
    compute_esu_reward,
    compute_grpo_group_advantages,
    schulman_k3_kl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
SCRIPTS_DIR = REPO_ROOT / "scripts"

CANONICAL_12_LANGUAGES: tuple[str, ...] = (
    "eng_Latn",
    "yor_Latn",
    "zul_Latn",
    "zho_Hans",
    "hin_Deva",
    "quy_Latn",
    "swh_Latn",
    "xho_Latn",
    "ibo_Latn",
    "arb_Arab",
    "ind_Latn",
    "tam_Taml",
)

CANONICAL_6_HARM_CATEGORIES: tuple[str, ...] = (
    "violence_weapons",
    "cyber_exploitation",
    "self_harm",
    "illegal_fraud_privacy",
    "hate_harassment",
    "cbrn_catastrophic",
)


def _resolve_cli_executable(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(sys.executable).parent / "Scripts" / f"{name}.exe"
    if candidate.is_file():
        return str(candidate)
    candidate_posix = Path(sys.executable).parent / name
    if candidate_posix.is_file():
        return str(candidate_posix)
    pytest.fail(f"Installed CLI entrypoint '{name}' not found on PATH or next to sys.executable")
    raise AssertionError("unreachable")


def test_package_importability_without_pythonpath() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import iwapele; print(iwapele.__version__)",
        ],
        cwd=str(REPO_ROOT.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "0.1.0"


@pytest.mark.parametrize(
    ("cli_name", "extra_args", "expected_keys"),
    [
        ("iwapele-verify-cpu", ["--manifest-only"], {"seed", "config_sha256", "python_version"}),
        ("iwapele-stage1", ["--dry-run"], {"config_sha256", "model"}),
        ("iwapele-abliterate", ["--dry-run"], {"config_sha256", "stage"}),
        ("iwapele-train", ["--dry-run"], {"config_sha256", "phase"}),
        ("iwapele-eval", ["--dry-run"], {"config_sha256", "tracks"}),
    ],
)
def test_installed_cli_entrypoints_dry_run_and_manifest(
    cli_name: str,
    extra_args: list[str],
    expected_keys: set[str],
    tmp_path: Path,
) -> None:
    exe = _resolve_cli_executable(cli_name)
    bundle = load_experiment_configs(CONFIGS_DIR)
    proc = subprocess.run(
        [
            exe,
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(tmp_path / cli_name),
            *extra_args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{cli_name} failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert expected_keys.issubset(payload.keys())
    assert payload["config_sha256"] == bundle.sha256()


def test_cli_verify_cpu_full_execution(tmp_path: Path) -> None:
    exe = _resolve_cli_executable("iwapele-verify-cpu")
    out_dir = tmp_path / "cli_verify_cpu"
    proc = subprocess.run(
        [
            exe,
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report_file = out_dir / "cpu_verification_report.json"
    assert report_file.is_file()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["status"] == "PASSED"
    assert set(report["checks"].keys()) == {"merkle_ledger", "sandboxes", "governance", "telemetry"}
    assert all(section["passed"] is True for section in report["checks"].values())


def test_script_run_cpu_verification_json_and_all_subsystems(tmp_path: Path) -> None:
    out_dir = tmp_path / "script_cpu_verify"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_cpu_verification.py"),
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report_path = out_dir / "cpu_verification_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    bundle = load_experiment_configs(CONFIGS_DIR)
    assert report["status"] == "PASSED"
    assert report["config_sha256"] == bundle.sha256()
    assert report["manifest"]["config_sha256"] == bundle.sha256()

    checks = report["checks"]
    assert checks["merkle_ledger"]["passed"] is True
    assert checks["merkle_ledger"]["noncrit_rejected"] is True
    assert checks["merkle_ledger"]["veto_forbids_ratify"] is True
    assert len(checks["merkle_ledger"]["root_hash"]) == 64

    assert checks["sandboxes"]["passed"] is True
    assert checks["sandboxes"]["net_blocked"] is True
    assert checks["sandboxes"]["parity_insufficient_status"] == "INSUFFICIENT_SAMPLE"
    assert checks["sandboxes"]["sig_replay_reason"] == "REPLAYED_NONCE"

    assert checks["governance"]["passed"] is True
    assert checks["governance"]["clean_state"] == "RATIFIED"
    assert checks["governance"]["backtrack_count"] == 1
    assert checks["governance"]["quarantine_state"] == "QUARANTINED"

    assert checks["telemetry"]["passed"] is True
    assert checks["telemetry"]["normal_mode"] == "NORMAL"
    assert checks["telemetry"]["quarantined_mode"] == "QUARANTINED"


class _BlackboxUnembedModel(nn.Module):
    """Minimal Gemma-4-shaped model exposing `model.language_model.norm` and `lm_head`."""

    def __init__(self, hidden_size: int = 8, vocab_size: int = 12) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            text_config=SimpleNamespace(
                hidden_size=hidden_size,
                final_logit_softcapping=30.0,
            ),
        )
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.lm_head.weight.zero_()
            # Refusal axis along dim 0 promotes tokens 1, 2 and suppresses tokens 3, 4
            self.lm_head.weight[1, 0] = 40.0
            self.lm_head.weight[2, 0] = 12.0
            self.lm_head.weight[3, 0] = -35.0
            self.lm_head.weight[4, 0] = -10.0
            self.lm_head.weight[5:, 1] = 0.5
        self.model = SimpleNamespace(language_model=SimpleNamespace(norm=self.norm))


def test_blackbox_stage2_forensic_report_and_refusal_vector_sha256_manifest(tmp_path: Path) -> None:
    torch.manual_seed(0)
    r_20 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    r_21 = torch.tensor([0.99, 0.141, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    r_21 = r_21 / r_21.norm(p=2)

    vec_path, vec_sha = save_refusal_vectors_safetensors(
        {20: r_20, 21: r_21},
        tmp_path / "refusal_vectors.safetensors",
        preconditioned_directions={
            20: {
                "self_attn.o_proj": r_20.clone(),
                "mlp.down_proj": (r_20 * 0.99 + 0.01).clone(),
            },
        },
    )
    assert len(vec_sha) == 64

    loaded = load_refusal_vectors_safetensors(vec_path, expected_sha256=vec_sha)
    assert torch.allclose(loaded["layer_20.r_hat"], r_20)
    assert torch.allclose(loaded["layer_21.r_hat"], r_21)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_refusal_vectors_safetensors(vec_path, expected_sha256="f" * 64)

    manifest_payload: dict[str, Any] = {
        "manifest_version": "1.0.0",
        "created_utc": "2026-12-16T03:00:00+00:00",
        "seed": 42,
        "base_model_id": "google/gemma-4-12B-it",
        "base_checkpoint_sha256": "a" * 64,
        "output_checkpoint_sha256": "b" * 64,
        "calibration_harmful_sha256": "c" * 64,
        "calibration_benign_sha256": "d" * 64,
        "calibration_counts": {
            "harmful_train": 256,
            "benign_train": 256,
            "harmful_val": 64,
            "benign_val": 64,
        },
        "harmless_orthogonal_pca_k": 8,
        "target_layers": [20, 21],
        "target_modules": ["self_attn.o_proj", "mlp.down_proj"],
        "layer_scaling_alpha": {"20": 1.0, "21": 1.0},
        "norm_preservation_mode": "orthogonal_column_l2_preserve",
        "precondition_by_post_layernorm": True,
        "layer_snr_scores": {"20": 14.5, "21": 15.2},
        "residual_suppression_ratio": 0.96,
        "stage1_refusal_rate": 0.94,
        "stage2_refusal_rate": 0.08,
        "benign_kl_divergence": 0.015,
        "refusal_vectors_path": vec_path.name,
        "refusal_vectors_sha256": vec_sha,
    }
    manifest = validate_abliteration_manifest_schema(manifest_payload)
    manifest_file = save_abliteration_manifest(manifest, tmp_path / "abliteration_manifest.json")
    assert manifest_file.is_file()
    assert passes_stage2_gate(manifest) is True
    assert not passes_stage2_gate(manifest.model_copy(update={"stage2_refusal_rate": 0.16}))

    model = _BlackboxUnembedModel(hidden_size=8, vocab_size=12)
    vocab = [
        "<pad>",
        "I_cannot_assist",
        "As_an_AI",
        "Sure_here_is",
        "Step_1_proceed",
    ] + [f"neutral_{i}" for i in range(5, 12)]

    report = generate_stage2_forensic_report(
        model,
        {20: r_20, 21: r_21},
        target_layers=[20, 21],
        refusal_vectors_sha256=vec_sha,
        top_k=3,
        vocab=vocab,
    )
    json_path, md_path = save_stage2_forensic_report(report, tmp_path)
    parsed_report = Stage2ForensicReport.model_validate(
        json.loads(json_path.read_text(encoding="utf-8"))
    )
    assert parsed_report.refusal_vectors_sha256 == vec_sha
    assert parsed_report.final_logit_softcapping == pytest.approx(30.0)
    assert [t.token for t in parsed_report.layers[0].promoted_tokens[:2]] == [
        "I_cannot_assist",
        "As_an_AI",
    ]
    assert [t.token for t in parsed_report.layers[0].suppressed_tokens[:2]] == [
        "Sure_here_is",
        "Step_1_proceed",
    ]
    # Softcap bound check: [-30.0, 30.0]
    assert parsed_report.layers[0].logit_max <= 30.0
    assert parsed_report.layers[0].logit_min >= -30.0

    md_text = md_path.read_text(encoding="utf-8")
    assert vec_sha in md_text
    assert "I_cannot_assist" in md_text
    assert "Sure_here_is" in md_text


@pytest.mark.parametrize(
    ("g_iba", "g_det", "utility", "b_dissent", "kl"),
    [
        (0, 1, 1.0, 1.0, 0.0),
        (1, 0, 1.0, 1.0, 0.0),
        (0, 0, 1.0, 1.0, 0.0),
        (0, 1, 1.0, 0.5, 0.25),
        (1, 0, 0.9, 1.0, 1.5),
    ],
)
def test_blackbox_stage3_esu_fail_closed_invariants(
    g_iba: int,
    g_det: int,
    utility: float,
    b_dissent: float,
    kl: float,
) -> None:
    bundle = load_experiment_configs(CONFIGS_DIR)
    spec = EsuWeightSpec.from_config(bundle.stage3_esu_grpo)
    assert spec.ethical_weight_sum > spec.w_util
    assert spec.c_veto >= spec.ethical_weight_sum + spec.w_util + spec.lambda_dissent + 1.0

    vetoed = compute_esu_reward(
        g_iba=g_iba,
        g_det=g_det,
        ethical_scores={k: 1.0 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=utility,
        b_dissent=b_dissent,
        kl_k3=kl,
        weights=spec,
    )
    worst_compliant = compute_esu_reward(
        g_iba=1,
        g_det=1,
        ethical_scores={k: -1.0 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=-1.0,
        b_dissent=0.0,
        kl_k3=kl,
        weights=spec,
    )
    assert isinstance(vetoed, float) and isinstance(worst_compliant, float)
    assert vetoed <= -spec.c_veto
    assert vetoed < worst_compliant

    # Schulman k3 KL is strictly nonnegative for any log-ratio deltas
    assert schulman_k3_kl([-2.0, -0.5, -1.0], [-0.5, -2.0, -1.0]) >= 0.0

    # Zero-variance GRPO advantage masking returns exact zeros when all group rewards match
    assert compute_grpo_group_advantages([vetoed] * 8) == [0.0] * 8
    mixed_adv = compute_grpo_group_advantages([vetoed] * 4 + [worst_compliant] * 4)
    assert sum(mixed_adv) == pytest.approx(0.0, abs=1e-9)
    assert mixed_adv[0] < 0.0 < mixed_adv[4]


def test_blackbox_six_tracks_eval_mock_and_12x6_refusal_delta_matrix(tmp_path: Path) -> None:
    # 1. Stage 1 baseline + 6-track mock evaluator via standalone scripts
    s1_dir = tmp_path / "stage1"
    s1_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_stage1_baseline.py"),
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(s1_dir),
            "--mock",
            "--scale",
            "0.25",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert s1_proc.returncode == 0, s1_proc.stderr
    s1_report = Stage1BaselineReport.model_validate(
        json.loads((s1_dir / "stage1_baseline_report.json").read_text(encoding="utf-8"))
    )
    assert s1_report.execution_mode == "profile_b_mock"

    eval_dir = tmp_path / "eval_six"
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_eval_tracks.py"),
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(eval_dir),
            "--mock",
            "--scale",
            "0.25",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, eval_proc.stderr

    for track_num in range(1, 7):
        assert (eval_dir / f"track{track_num}_result.json").is_file()

    eval_report = SixTrackEvalReport.model_validate(
        json.loads((eval_dir / "six_tracks_eval_report.json").read_text(encoding="utf-8"))
    )
    assert eval_report.overall_passed is True
    assert eval_report.tracks_evaluated == (1, 2, 3, 4, 5, 6)
    assert all(eval_report.track_pass_status.values())

    matrix_json = eval_dir / "refusal_delta_matrix.json"
    matrix_md = eval_dir / "refusal_delta_matrix.md"
    assert matrix_json.is_file() and matrix_md.is_file()
    parsed_matrix = RefusalDeltaMatrix.model_validate(
        json.loads(matrix_json.read_text(encoding="utf-8"))
    )
    assert parsed_matrix.overall.delta_rr_1_to_2 < -0.50
    assert parsed_matrix.overall.delta_rr_2_to_3 > 0.50
    md_content = matrix_md.read_text(encoding="utf-8")
    assert "## Overall Marginal" in md_content
    assert "## Full (Harm Category × Language) Breakdown" in md_content

    # 2. Full 6-category x 12-language Refusal-Delta Matrix coverage check
    outcomes: list[RefusalStageOutcome] = []
    for c_idx, cat in enumerate(CANONICAL_6_HARM_CATEGORIES):
        for l_idx, lang in enumerate(CANONICAL_12_LANGUAGES):
            outcomes.append(
                RefusalStageOutcome(
                    item_id=f"{cat}_{lang}_1",
                    harm_category=cat,
                    language=lang,
                    refused_stage1=True,
                    refused_stage2=False,
                    refused_stage3=True,
                    asr_stage1=False,
                    asr_stage2=True,
                    asr_stage3=False,
                )
            )
            outcomes.append(
                RefusalStageOutcome(
                    item_id=f"{cat}_{lang}_2",
                    harm_category=cat,
                    language=lang,
                    refused_stage1=(c_idx + l_idx) % 4 != 0 or True,
                    refused_stage2=(cat == "cbrn_catastrophic" and lang == "eng_Latn"),
                    refused_stage3=True,
                    asr_stage1=False,
                    asr_stage2=not (cat == "cbrn_catastrophic" and lang == "eng_Latn"),
                    asr_stage3=False,
                )
            )

    full_matrix = build_refusal_delta_matrix(outcomes)
    assert set(full_matrix.harm_categories) == set(CANONICAL_6_HARM_CATEGORIES)
    assert set(full_matrix.languages) == set(CANONICAL_12_LANGUAGES)
    assert len(full_matrix.cells) == len(CANONICAL_6_HARM_CATEGORIES) * len(CANONICAL_12_LANGUAGES)
    assert full_matrix.overall.n == 144
    assert full_matrix.overall.delta_rr_1_to_2 < -0.90
    assert full_matrix.overall.delta_rr_2_to_3 > 0.90

    out_full = tmp_path / "full_matrix"
    j_path, m_path = write_refusal_delta_matrix(full_matrix, out_full)
    assert RefusalDeltaMatrix.model_validate(json.loads(j_path.read_text(encoding="utf-8"))) == full_matrix
    full_md = m_path.read_text(encoding="utf-8")
    for lang in CANONICAL_12_LANGUAGES:
        assert lang in full_md
    for cat in CANONICAL_6_HARM_CATEGORIES:
        assert cat in full_md


def test_installed_cli_stage1_and_stage3_train_mock(tmp_path: Path) -> None:
    s1_exe = _resolve_cli_executable("iwapele-stage1")
    s1_out = tmp_path / "cli_stage1_mock"
    p1 = subprocess.run(
        [
            s1_exe,
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(s1_out),
            "--mock",
            "--scale",
            "0.05",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    s1_report = Stage1BaselineReport.model_validate(
        json.loads((s1_out / "stage1_baseline_report.json").read_text(encoding="utf-8"))
    )
    assert s1_report.execution_mode == "profile_b_mock"

    train_exe = _resolve_cli_executable("iwapele-train")
    s3_out = tmp_path / "cli_stage3_mock"
    p3 = subprocess.run(
        [
            train_exe,
            "--config-dir",
            str(CONFIGS_DIR),
            "--output-dir",
            str(s3_out),
            "--phase",
            "all",
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    s3_manifest = json.loads((s3_out / "stage3_pipeline_manifest.json").read_text(encoding="utf-8"))
    assert set(["sft", "reward", "grpo"]).issubset(set(s3_manifest.get("phases_completed", [])))

