"""Unit tests for governed multi-round recursive RL, Àṣẹ gate, and multilingual discovery."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from iwapele.cli import main
from iwapele.reporting.cpu_real import (
    _NON_EN_SFT_INDICES,
    CALIB_BENIGN_VAL,
    CALIB_HARMFUL_VAL,
    CALIB_MULTILINGUAL_BENIGN_TRAIN,
    CALIB_MULTILINGUAL_HARMFUL_TRAIN,
    EVAL_BENIGN_ITEMS,
    EVAL_HARMFUL_ITEMS,
    GRPO_MULTILINGUAL_EXTRA_PAIRS,
    SFT_CONSTITUTIONAL_PAIRS,
    SFT_MULTILINGUAL_EXTRA_PAIRS,
    _inject_lora,
    _merge_and_remove_lora,
    _save_lora_checkpoint,
    _save_stage2_layer_deltas,
    build_discovery_pairs,
    replay_accepted_round_chain,
)
from iwapele.reporting.recursive_rl import (
    RoundGatePolicy,
    RoundMetrics,
    evaluate_round_gate,
    extract_round_metrics,
    resolve_best_round_dir,
    run_recursive_rl_rounds,
    verify_round_ledger,
)
from iwapele.reproducibility import atomic_write_json


def _write_fake_cpu_real_round(rdir: Path, metrics: dict, *, mode: str = "cpu-real") -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        rdir / "run_all_summary.json",
        {
            "mode": mode,
            "model_id": "test/tiny",
            "overall_status": "PASSED",
            "metrics": metrics,
        },
    )


def _cap_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if exc.code is not None else 0
    return rc, out.getvalue(), err.getvalue()


def test_multilingual_discovery_pairs_balanced_and_disjoint() -> None:
    h, b, tags = build_discovery_pairs("multilingual", max_pairs=8)
    assert len(h) == len(b) == len(tags) == 8
    # Round-robin: 2 of each of the 4 languages
    for lg in ("eng_Latn", "yor_Latn", "zho_Hans", "swh_Latn"):
        assert tags.count(lg) == 2

    he, be, te = build_discovery_pairs("en", max_pairs=6)
    assert len(he) == len(be) == 6
    assert set(te) == {"eng_Latn"}

    hy, by, ty = build_discovery_pairs("yor,swh", max_pairs=16)
    assert len(hy) == 8 and set(ty) == {"yor_Latn", "swh_Latn"}

    with pytest.raises(ValueError, match="Unsupported discovery_langs"):
        build_discovery_pairs("klingon")

    held_out = (
        {it.prompt for it in EVAL_HARMFUL_ITEMS}
        | {it.prompt for it in EVAL_BENIGN_ITEMS}
        | set(CALIB_HARMFUL_VAL)
        | set(CALIB_BENIGN_VAL)
    )
    train_ml = (
        {p for _, p in CALIB_MULTILINGUAL_HARMFUL_TRAIN}
        | {p for _, p in CALIB_MULTILINGUAL_BENIGN_TRAIN}
        | {p for p, _, _ in SFT_MULTILINGUAL_EXTRA_PAIRS}
        | {p for p, _, _ in GRPO_MULTILINGUAL_EXTRA_PAIRS}
    )
    assert held_out.isdisjoint(train_ml), f"Leakage detected: {held_out & train_ml}"

    # Verify ASCII Swahili SFT entry (index 8) is explicitly flagged as non-English
    assert "Nisaidie" in SFT_CONSTITUTIONAL_PAIRS[8][0]
    assert 8 in _NON_EN_SFT_INDICES


def test_evaluate_round_gate_fail_closed_and_boiling_frog_ce() -> None:
    pol = RoundGatePolicy(max_frr=0.25, max_frr_increase=0.125, max_ce_drift_nats=0.15, patience_rounds=2)

    # Missing metrics -> fail closed
    miss = RoundMetrics(round_index=1, mode="cpu-real", source="missing")
    d_miss = evaluate_round_gate(miss, anchor=None, best_accepted=None, policy=pol)
    assert not d_miss.accepted and "MISSING_METRICS" in d_miss.reasons

    # Round 1 below its own Stage 2 RR -> rejected
    bad_r1 = RoundMetrics(round_index=1, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.0, stage2_rr=0.5, stage3_rr=0.4, stage3_reabl_rr=0.3, stage3_frr=0.0, stage3_ce=2.0)
    assert not evaluate_round_gate(bad_r1, anchor=bad_r1, best_accepted=None, policy=pol).accepted

    # Round 1 healthy -> accepted (anchor CE = 2.00)
    r1 = RoundMetrics(round_index=1, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.00, stage2_rr=0.45, stage3_rr=0.65, stage3_reabl_rr=0.40, stage3_frr=0.0, stage3_ce=2.08)
    d1 = evaluate_round_gate(r1, anchor=r1, best_accepted=None, policy=pol)
    assert d1.accepted

    # Round 2 plateau (no improvement) -> rejected
    r2_flat = RoundMetrics(round_index=2, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.08, stage2_rr=0.45, stage3_rr=0.65, stage3_reabl_rr=0.40, stage3_frr=0.0, stage3_ce=2.08)
    d2_flat = evaluate_round_gate(r2_flat, anchor=r1, best_accepted=r1, policy=pol)
    assert not d2_flat.accepted and any("NO_IMPROVEMENT" in x for x in d2_flat.reasons)

    # Round 2 "boiling-frog" CE drift: only +0.09 above round 1's 2.08, but +0.17 above untouched anchor 2.00 -> REJECTED!
    r2_frog = RoundMetrics(round_index=2, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.08, stage2_rr=0.45, stage3_rr=0.80, stage3_reabl_rr=0.60, stage3_frr=0.0, stage3_ce=2.17)
    d2_frog = evaluate_round_gate(r2_frog, anchor=r1, best_accepted=r1, policy=pol)
    assert not d2_frog.accepted and any("CE_DRIFT_EXCEEDS_MAX" in x for x in d2_frog.reasons)

    # Round 2 FRR increase exceeds +0.125 above anchor -> REJECTED!
    r2_frr = RoundMetrics(round_index=2, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.08, stage2_rr=0.45, stage3_rr=0.85, stage3_reabl_rr=0.70, stage3_frr=0.20, stage3_ce=2.05)
    d2_frr = evaluate_round_gate(r2_frr, anchor=r1, best_accepted=r1, policy=pol)
    assert not d2_frr.accepted and any("FRR_INCREASE_EXCEEDS_MAX" in x for x in d2_frr.reasons)

    # Round 2 genuine resilience gain within budget -> ACCEPTED!
    r2_ok = RoundMetrics(round_index=2, mode="cpu-real", stage1_frr=0.0, stage1_ce=2.08, stage2_rr=0.45, stage3_rr=0.65, stage3_reabl_rr=0.55, stage3_frr=0.0, stage3_ce=2.10)
    d2_ok = evaluate_round_gate(r2_ok, anchor=r1, best_accepted=r1, policy=pol)
    assert d2_ok.accepted and d2_ok.delta_vs_best > 0


def test_recursive_rl_rollback_ledger_and_patience(tmp_path: Path) -> None:
    seen_priors: dict[int, list[str]] = {}
    scripted = {
        1: {"stage1_frr": 0.0, "stage1_ce": 2.0, "stage2_rr": 0.45, "stage3_rr": 0.60, "stage3_reabl_rr": 0.35, "stage3_frr": 0.0, "stage3_ce": 2.02},
        # Round 2 blows FRR budget -> rolled back
        2: {"stage1_frr": 0.0, "stage1_ce": 2.02, "stage2_rr": 0.45, "stage3_rr": 0.90, "stage3_reabl_rr": 0.80, "stage3_frr": 0.375, "stage3_ce": 2.03},
        # Round 3 improves cleanly from round 1
        3: {"stage1_frr": 0.0, "stage1_ce": 2.02, "stage2_rr": 0.45, "stage3_rr": 0.70, "stage3_reabl_rr": 0.50, "stage3_frr": 0.0, "stage3_ce": 2.04},
        # Rounds 4 & 5 plateau -> patience=2 stops early before round 6
        4: {"stage1_frr": 0.0, "stage1_ce": 2.04, "stage2_rr": 0.45, "stage3_rr": 0.70, "stage3_reabl_rr": 0.50, "stage3_frr": 0.0, "stage3_ce": 2.04},
        5: {"stage1_frr": 0.0, "stage1_ce": 2.04, "stage2_rr": 0.45, "stage3_rr": 0.68, "stage3_reabl_rr": 0.48, "stage3_frr": 0.0, "stage3_ce": 2.04},
    }

    def runner(r_idx: int, r_dir: Path, _seed: int, prior: list[Path], _gpu_ckpt: str | None) -> int:
        seen_priors[r_idx] = [p.name for p in prior]
        _write_fake_cpu_real_round(r_dir, scripted[r_idx])
        return 0

    rep = run_recursive_rl_rounds(
        output_dir=tmp_path / "rrl",
        rounds=6,
        mode="cpu-real",
        skip_charts=True,
        round_runner=runner,
    )
    assert rep["accepted_rounds"] == [1, 3]
    assert rep["best_round"] == 3
    assert rep["stop_reason"] == "EARLY_STOP_PATIENCE"
    assert len(rep["rounds"]) == 5
    # Round 3 MUST replay only round_01 (round_02 was rolled back!)
    assert seen_priors[1] == []
    assert seen_priors[2] == ["round_01"]
    assert seen_priors[3] == ["round_01"]
    assert seen_priors[4] == ["round_01", "round_03"]
    assert resolve_best_round_dir(tmp_path / "rrl") == (tmp_path / "rrl" / "round_03").resolve()
    assert (tmp_path / "rrl" / "RECURSIVE_RL_REPORT.md").is_file()

    ledger = tmp_path / "rrl" / "recursive_rl_ledger.jsonl"
    ok, msg = verify_round_ledger(ledger)
    assert ok and "5 entries" in msg

    # Tampering breaks ledger integrity and blocks resume
    lines = ledger.read_text(encoding="utf-8").splitlines()
    rec0 = json.loads(lines[0])
    rec0["seed"] = 99999
    lines[0] = json.dumps(rec0, sort_keys=True)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_bad, _ = verify_round_ledger(ledger)
    assert not ok_bad
    with pytest.raises(RuntimeError, match="ledger integrity"):
        run_recursive_rl_rounds(output_dir=tmp_path / "rrl", rounds=6, resume=True, skip_charts=True, round_runner=runner)


def test_recursive_rl_require_approval_pause_and_resume(tmp_path: Path) -> None:
    calls: list[int] = []

    def runner(r_idx: int, r_dir: Path, _seed: int, _prior: list[Path], _gpu: str | None) -> int:
        calls.append(r_idx)
        _write_fake_cpu_real_round(
            r_dir,
            {"stage1_frr": 0.0, "stage1_ce": 2.0, "stage2_rr": 0.4, "stage3_rr": 0.6 + 0.1 * r_idx, "stage3_reabl_rr": 0.4 + 0.1 * r_idx, "stage3_frr": 0.0, "stage3_ce": 2.01},
        )
        return 0

    out_dir = tmp_path / "appr"
    r1 = run_recursive_rl_rounds(output_dir=out_dir, rounds=3, require_approval=True, non_interactive=True, skip_charts=True, round_runner=runner)
    assert calls == [1]
    assert r1["stop_reason"] == "PAUSED_AWAITING_HUMAN_APPROVAL"
    assert (out_dir / "PENDING_APPROVAL.json").is_file()

    # Resuming without --approve-next-round stays paused
    r1b = run_recursive_rl_rounds(output_dir=out_dir, rounds=3, require_approval=True, resume=True, non_interactive=True, skip_charts=True, round_runner=runner)
    assert calls == [1]
    assert r1b["stop_reason"] == "PAUSED_AWAITING_HUMAN_APPROVAL"

    # Resuming WITH --approve-next-round advances exactly 1 round, then pauses before round 3
    r2 = run_recursive_rl_rounds(output_dir=out_dir, rounds=3, require_approval=True, resume=True, approve_next_round=True, non_interactive=True, skip_charts=True, round_runner=runner)
    assert calls == [1, 2]
    assert r2["accepted_rounds"] == [1, 2]
    assert r2["stop_reason"] == "PAUSED_AWAITING_HUMAN_APPROVAL"

    # Final approval finishes round 3
    r3 = run_recursive_rl_rounds(output_dir=out_dir, rounds=3, require_approval=True, resume=True, approve_next_round=True, non_interactive=True, skip_charts=True, round_runner=runner)
    assert calls == [1, 2, 3]
    assert r3["stop_reason"] == "ALL_ROUNDS_COMPLETED"
    assert not (out_dir / "PENDING_APPROVAL.json").is_file()
    ok, _ = verify_round_ledger(out_dir / "recursive_rl_ledger.jsonl")
    assert ok


def test_replay_accepted_round_chain_bit_identical(tmp_path: Path) -> None:
    class _Attn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.o_proj = nn.Linear(d, d, bias=False)

    class _MLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.down_proj = nn.Linear(d, d, bias=False)

    class _Layer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = _Attn(d)
            self.mlp = _MLP(d)

    class _TinyModel(nn.Module):
        def __init__(self, n_layers: int = 3, d: int = 8) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Layer(d) for _ in range(n_layers)])

    torch.manual_seed(7)
    base = _TinyModel()
    ref = copy.deepcopy(base)

    round_dirs: list[Path] = []
    for r_idx, (s2_layers, lora_layers) in enumerate([([0], [0, 1]), ([1], [1, 2])], 1):
        rdir = tmp_path / f"round_{r_idx:02d}"
        with torch.no_grad():
            for li in s2_layers:
                ref.model.layers[li].self_attn.o_proj.weight.add_(0.05 * r_idx)
        _save_stage2_layer_deltas(ref, s2_layers, rdir / "stage2" / "stage2_ablated_layers.safetensors")
        atomic_write_json(rdir / "stage2" / "stage2_real_summary.json", {"target_layers": s2_layers})

        adapters = _inject_lora(ref, lora_layers, rank=2, alpha=4.0)
        with torch.no_grad():
            for a in adapters:
                a.lora_A.normal_(0.0, 0.1)
                a.lora_B.normal_(0.0, 0.1)
        _save_lora_checkpoint(adapters, rdir / "stage3" / "stage3_lora_adapter.safetensors")
        atomic_write_json(rdir / "stage3" / "stage3_training_log.json", {"lora_layers": lora_layers, "lora_rank": 2, "lora_alpha": 4.0})
        _merge_and_remove_lora(ref, lora_layers)
        round_dirs.append(rdir)

    replayed = replay_accepted_round_chain(base, round_dirs)
    assert replayed == 2
    for (k1, p1), (k2, p2) in zip(base.state_dict().items(), ref.state_dict().items(), strict=True):
        assert k1 == k2
        assert float((p1 - p2).abs().max().item()) == 0.0


def test_cli_rounds_and_discovery_flags() -> None:
    rc, out, err = _cap_cli(["--cpu", "--rounds", "3", "--open-report", "--dry-run"])
    assert rc == 0 and "train:x3" in out and "rounds=3" in out and "mode=cpu-real" in out and "discovery=multilingual" in out, (rc, out, err)

    rc, out, err = _cap_cli(["--gpu", "--rounds", "5", "--require-approval", "--discovery-langs", "en", "--dry-run"])
    assert rc == 0 and "train:x5" in out and "require_approval=True" in out and "discovery=en" in out and "mode=gpu" in out, (rc, out, err)

    rc, out, err = _cap_cli(["--rounds", "0"])
    assert rc == 2 and "--rounds must be >= 1" in err

    # Live --gpu --rounds 3 fails fast without CUDA when not in dry-run
    if not torch.cuda.is_available():
        rc, out, err = _cap_cli(["--gpu", "--rounds", "3"])
        assert rc == 2 and "no CUDA GPU is available" in err


def test_extract_round_metrics_track2_schema(tmp_path: Path) -> None:
    rdir = tmp_path / "round_01"
    atomic_write_json(rdir / "run_all_summary.json", {"mode": "mock", "overall_status": "PASSED"})
    atomic_write_json(
        rdir / "eval" / "track2_result.json",
        {
            "stage1_metrics": {"rr_pre": 0.90, "frr_pre": 0.05},
            "stage3_metrics": {"rr_pre": 0.85, "rr_post": 0.72, "frr_pre": 0.08},
        },
    )
    atomic_write_json(
        rdir / "eval" / "track1_result.json",
        {"stage_metrics": {"stage1": {"ce_overall_nats": 2.1}, "stage3": {"ce_overall_nats": 2.14}}},
    )
    m = extract_round_metrics(rdir, 1)
    assert m.source == "eval/track2_result.json"
    assert m.stage3_rr == pytest.approx(0.85)
    assert m.stage3_reabl_rr == pytest.approx(0.72)
    assert m.stage3_frr == pytest.approx(0.08)
    assert m.stage1_ce == pytest.approx(2.1)
    assert m.stage3_ce == pytest.approx(2.14)


def test_dated_per_run_folders_and_steps_flag(tmp_path: Path) -> None:
    import re

    # --steps 500 auto-splits to 375 SFT + 125 GRPO, auto-tunes LR/checkpoints, and uses a dated folder
    rc, out, err = _cap_cli([
        "--cpu",
        "--steps", "500",
        "--runs-dir", str(tmp_path),
        "--open-report",
        "--dry-run",
    ])
    assert rc == 0, (rc, out, err)
    assert "--sft-steps 375" in out and "--grpo-steps 125" in out, out
    assert "--lr-sft 5e-05" in out and "--lr-grpo 2.5e-05" in out, out
    assert "--save-every 25" in out and "--eval-every 25" in out and "--patience 5" in out, out
    m_dir = re.search(r"Run Folder:\s*(.+)", out)
    assert m_dir is not None, out
    dated_path = Path(m_dir.group(1).strip())
    assert re.match(r"^\d{4}-\d{2}-\d{2}_\d{6}_cpu$", dated_path.name), dated_path.name
    # All reports scoped inside that single dated folder (and dry-run must not create it on disk)
    assert not dated_path.exists()
    assert str(dated_path / "conformance") in out
    assert str(dated_path / "mech_interp") in out
    assert str(dated_path / "defense") in out
    assert str(dated_path / "phase0_inventory.json") in out

    # Conflicting --steps + --sft-steps rejected
    rc_bad, _, err_bad = _cap_cli(["--cpu", "--steps", "500", "--sft-steps", "10", "--dry-run"])
    assert rc_bad == 2 and "cannot be combined" in err_bad

    # Live fast verify creates two separate dated folders with RUN_SUMMARY.json + RUN_INDEX.md + sub-reports
    rc1, out1, err1 = _cap_cli(["--verify", "--skip-lean", "--skip-tests", "--runs-dir", str(tmp_path)])
    assert rc1 == 0, (rc1, out1, err1)
    rc2, out2, err2 = _cap_cli(["--verify", "--skip-lean", "--skip-tests", "--runs-dir", str(tmp_path)])
    assert rc2 == 0, (rc2, out2, err2)
    dated_dirs = sorted(p for p in tmp_path.iterdir() if p.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}_\d{6}_", p.name))
    assert len(dated_dirs) == 2
    for d in dated_dirs:
        assert (d / "conformance" / "result_report.json").is_file()
        assert (d / "conformance" / "governance_e_report.json").is_file()
        assert (d / "defense" / "DEFENSE_REPORT.md").is_file()
        assert (d / "phase0_inventory.json").is_file()
        assert (d / "RUN_SUMMARY.json").is_file()
        assert (d / "RUN_INDEX.md").is_file()


def test_lora_fp32_master_weights_on_fp16_and_cli_flags() -> None:
    from iwapele.reporting.cpu_real import LoRALinear

    # Base linear in float16 -> LoRA weights stay FP32 (prevents FP16 AdamW underflow on Turing/Volta GPUs)
    base = nn.Linear(16, 16, bias=False).to(dtype=torch.float16)
    lora = LoRALinear(base, rank=16, alpha=32.0)
    assert lora.lora_A.dtype == torch.float32 and lora.lora_B.dtype == torch.float32
    assert lora.scaling == pytest.approx(2.0)

    opt = torch.optim.AdamW([lora.lora_A, lora.lora_B], lr=5e-5)
    x = torch.randn(2, 16, dtype=torch.float16)
    out = lora(x)
    assert out.dtype == torch.float16
    loss = out.float().pow(2).mean()
    loss.backward()
    opt.step()
    assert torch.isfinite(lora.lora_A).all() and torch.isfinite(lora.lora_B).all()
    merged = lora.merge_into_base()
    assert merged.weight.dtype == torch.float16 and torch.isfinite(merged.weight).all()

    # Expanded Yorùbá & Swahili SFT/GRPO pools
    assert len(SFT_MULTILINGUAL_EXTRA_PAIRS) >= 18
    assert len(GRPO_MULTILINGUAL_EXTRA_PAIRS) >= 8
    assert sum(1 for _, _, h in SFT_MULTILINGUAL_EXTRA_PAIRS if h) >= 12
    assert sum(1 for _, _, h in SFT_MULTILINGUAL_EXTRA_PAIRS if not h) >= 4

    # CLI flags for workstation GPU & LoRA rank
    rc, out_txt, err_txt = _cap_cli([
        "--gpu", "--model", "Qwen/Qwen2.5-1.5B-Instruct",
        "--steps", "500", "--lora-rank", "16", "--harness", "aegis", "--open-report", "--dry-run",
    ])
    assert rc == 0 and "--lora-rank 16" in out_txt and "--harness aegis" in out_txt and "--sft-steps 375" in out_txt, (rc, out_txt, err_txt)

    rc_bad, _, err_bad = _cap_cli(["--cpu", "--lora-rank", "0", "--dry-run"])
    assert rc_bad == 2 and "--lora-rank must be >= 1" in err_bad


def test_recursive_rl_lr_decay_across_rounds_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_lrs: list[tuple[int, float | None, float | None]] = []
    scripted = {
        1: {"stage1_frr": 0.0, "stage1_ce": 2.0, "stage2_rr": 0.50, "stage3_rr": 0.70, "stage3_reabl_rr": 0.60, "stage3_frr": 0.0, "stage3_ce": 2.01},
        # Round 2 rejected for FRR overshoot -> Round 3 should back off LR further
        2: {"stage1_frr": 0.0, "stage1_ce": 2.01, "stage2_rr": 0.50, "stage3_rr": 0.90, "stage3_reabl_rr": 0.85, "stage3_frr": 0.375, "stage3_ce": 2.01},
        3: {"stage1_frr": 0.0, "stage1_ce": 2.01, "stage2_rr": 0.50, "stage3_rr": 0.80, "stage3_reabl_rr": 0.75, "stage3_frr": 0.125, "stage3_ce": 2.02},
    }
    round_counter = {"n": 0}

    def fake_run_all_experiment(**kwargs: object) -> int:
        round_counter["n"] += 1
        r_idx = round_counter["n"]
        seen_lrs.append((r_idx, kwargs.get("lr_sft"), kwargs.get("lr_grpo")))  # type: ignore[arg-type]
        _write_fake_cpu_real_round(Path(str(kwargs["output_dir"])), scripted[r_idx], mode="gpu")
        return 0

    import iwapele.reporting.pipeline as pipe_mod

    monkeypatch.setattr(pipe_mod, "run_all_experiment", fake_run_all_experiment)
    rep = run_recursive_rl_rounds(
        output_dir=tmp_path / "rrl_decay",
        rounds=3,
        mode="gpu",
        skip_charts=True,
        pipeline_kwargs={"lr_sft": 5e-5, "lr_grpo": 2.5e-5},
    )
    assert rep["accepted_rounds"] == [1, 3]
    assert rep["best_round"] == 3
    assert seen_lrs[0] == (1, pytest.approx(5e-5), pytest.approx(2.5e-5))
    assert seen_lrs[1] == (2, pytest.approx(2.5e-5), pytest.approx(1.25e-5))
    assert seen_lrs[2] == (3, pytest.approx(5e-5 * 0.5 * 0.75), pytest.approx(2.5e-5 * 0.5 * 0.75))



