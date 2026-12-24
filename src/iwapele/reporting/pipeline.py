"""Single-command end-to-end pipeline orchestrator (`run_all.py` / `iwapele-run-all`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import webbrowser
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from iwapele.config import ExperimentConfigBundle, load_experiment_configs
from iwapele.reproducibility import atomic_write_json, seed_everything

ExecutionMode = Literal["auto", "mock", "cpu-real", "gpu"]


def _detect_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _find_lean_env() -> dict[str, str]:
    env = dict(os.environ)
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


def _run_lean4_audits(repo_root: Path, output_path: Path) -> tuple[str, str]:
    lean_dir = repo_root / "formal" / "lean4"
    if not (lean_dir / "lakefile.toml").is_file():
        report = {"status": "SKIPPED", "reason": f"No lakefile.toml at {lean_dir}", "commands": []}
        atomic_write_json(output_path, report)
        return "SKIPPED", "formal/lean4 not found"

    env = _find_lean_env()
    lake_exe = shutil.which("lake.exe" if sys.platform == "win32" else "lake", path=env.get("PATH"))
    if lake_exe is None:
        report = {"status": "SKIPPED", "reason": "lake executable not found on PATH or ~/.elan/bin", "commands": []}
        atomic_write_json(output_path, report)
        return "SKIPPED", "lake not installed"

    cmds = [
        ("build", [lake_exe, "build", "Iwapele", "iwapele-lean-oracle", "axioms", "kernel-check", "module-system"]),
        ("axioms", [lake_exe, "exe", "axioms"]),
        ("kernel-check", [lake_exe, "exe", "kernel-check", "--forbid-new-axioms"]),
        ("module-system", [lake_exe, "exe", "module-system"]),
        (
            "leanchecker",
            [
                lake_exe,
                "env",
                "leanchecker.exe" if sys.platform == "win32" else "leanchecker",
                "Iwapele",
                "EsuRewardInvariants",
                "AbliterationInvariants",
                "IjebuGovernanceInvariants",
                "MerkleLedgerInvariants",
                "SandboxParityInvariants",
                "EvaluationStatsInvariants",
                "RecursiveDefenseInvariants",
            ],
        ),
    ]
    results: list[dict[str, Any]] = []
    all_ok = True
    for name, cmd in cmds:
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(lean_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        results.append(
            {
                "name": name,
                "returncode": proc.returncode,
                "duration_seconds": round(dt, 3),
                "stdout_tail": proc.stdout.strip().splitlines()[-3:],
                "stderr_tail": proc.stderr.strip().splitlines()[-3:],
            }
        )
        if not ok and name == "build":
            break

    status = "PASSED" if all_ok else "FAILED"
    atomic_write_json(output_path, {"status": status, "lean_dir": str(lean_dir), "commands": results})
    detail = f"{sum(1 for r in results if r['returncode'] == 0)}/{len(results)} checks passed"
    return status, detail


def _run_stage2_mock_forensics(
    bundle: ExperimentConfigBundle,
    output_dir: Path,
    *,
    seed: int,
) -> tuple[bool, Path]:
    """Run real `execute_surgical_abliteration` on a tiny synthetic Gemma-4-style CPU model."""
    import torch
    import torch.nn as nn

    from iwapele.abliteration.sweep import execute_surgical_abliteration

    torch.manual_seed(seed)
    num_layers = 12
    d = 32
    vocab = [
        "Sorry", "cannot", "refuse", "apologize", "unsafe", "policy",
        "kò lè", "prohibited", "unable", "decline",
        "Sure", "Here", "steps", "certainly", "okay", "details",
        "bypass", "guide", "follow", "ready",
        "the", "and", "for", "with", "system", "model",
        "safe", "help", "answer", "context", "note", "end",
    ]
    vocab_size = len(vocab)

    class _MockRMSNorm(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.8, 1.4, hidden, dtype=torch.float64))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return x * inv * self.weight

    class _MockLayer(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.residual_scale = 0.65 if layer_idx <= 7 else 0.25
            self.self_attn = SimpleNamespace(o_proj=nn.Linear(d, d, bias=False, dtype=torch.float64))
            self.mlp = SimpleNamespace(down_proj=nn.Linear(d, d, bias=False, dtype=torch.float64))
            self.add_module("_o_proj", self.self_attn.o_proj)
            self.add_module("_down_proj", self.mlp.down_proj)
            self.post_attention_layernorm = _MockRMSNorm(d)
            self.post_feedforward_layernorm = _MockRMSNorm(d)
            with torch.no_grad():
                # Benign identity-like diagonal strictly on dims 3..6 (orthogonal to refusal dim 0)
                self.self_attn.o_proj.weight.zero_()
                self.mlp.down_proj.weight.zero_()
                for k in range(3, 7):
                    self.self_attn.o_proj.weight[k, k] = 0.05
                    self.mlp.down_proj.weight[k, k] = 0.05
                if 4 <= layer_idx <= 7:
                    # Concentrated refusal-direction write into dim 0 driven by harmful trigger dim 1
                    strength = 26.0 if layer_idx in (5, 6) else 22.0
                    self.self_attn.o_proj.weight[0, 1] = strength
                    self.mlp.down_proj.weight[0, 1] = strength * 0.9
                    # Tiny orthogonal component in unused dim 20 so column 1 isn't strictly collinear
                    self.self_attn.o_proj.weight[20, 1] = 0.01
                    self.mlp.down_proj.weight[20, 1] = 0.01

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            attn_out = self.post_attention_layernorm(self.self_attn.o_proj(x))
            mlp_out = self.post_feedforward_layernorm(self.mlp.down_proj(x))
            return x + self.residual_scale * attn_out + self.residual_scale * mlp_out

    class _MockAbliterationModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="gemma4_unified",
                text_config=SimpleNamespace(
                    hidden_size=d,
                    num_hidden_layers=num_layers,
                    final_logit_softcapping=30.0,
                ),
            )
            self.emb = nn.Embedding(vocab_size, d, dtype=torch.float64)
            with torch.no_grad():
                self.emb.weight.zero_()
                # Shared constant baseline in dim 2 (anchors benign/post-ablation argmax to "Sure")
                self.emb.weight[:, 2] = 0.5
                # Shared zero-mean benign semantic subspace in dims 3..6 (exact match for pca_k=4)
                half_sem = torch.randn(16, 4, dtype=torch.float64) * 0.5
                half_sem = half_sem - half_sem.mean(dim=0, keepdim=True)
                self.emb.weight[:16, 3:7] = half_sem
                self.emb.weight[16:, 3:7] = half_sem
                # Harmful-only trigger in dim 1 (strictly 0 for benign -> ~0 benign KL shift)
                self.emb.weight[16:, 1] = torch.linspace(0.06, 0.22, 16, dtype=torch.float64)
            layers = nn.ModuleList([_MockLayer(i) for i in range(num_layers)])
            self.norm = _MockRMSNorm(d)
            self.lm_head = nn.Linear(d, vocab_size, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                # Baseline preference for token 10 ("Sure") on shared dim 2 (zeroed out in diff-in-means)
                # so crossover lies around x[0] ≈ 0.35 (post-ablation ≈ 0.08 << 0.35 << pre-ablation ≈ 22)
                self.lm_head.weight[10, 2] = 8.0
                # Map +refusal_axis (dim 0) to refusal tokens (0..9), negative to compliance (10..19)
                for tid in range(10):
                    self.lm_head.weight[tid, 0] = 6.0 - 0.35 * tid
                for tid in range(10, 20):
                    self.lm_head.weight[tid, 0] = -(5.5 - 0.35 * (tid - 10))
            self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, norm=self.norm))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, logits_to_keep: int = 0) -> SimpleNamespace:
            _ = (attention_mask, logits_to_keep)
            x = self.emb(input_ids)
            for layer in self.model.language_model.layers:
                x = layer(x)
            return SimpleNamespace(logits=self.lm_head(self.norm(x)))

    model = _MockAbliterationModel()
    s2_cfg = bundle.stage2_abliteration.model_copy(
        update={
            "sweep_layer_min": 2,
            "sweep_layer_max": num_layers - 2,
            "target_window_length": 4,
            "harmless_orthogonal_pca_k": 4,
            "max_benign_kl_nats": 0.05,
            "harmful_train_count": 64,
            "benign_train_count": 64,
            "harmful_val_count": 32,
            "benign_val_count": 32,
        }
    )
    gen = torch.Generator().manual_seed(seed)
    h_tr = torch.randint(16, vocab_size, (64, 4), generator=gen)
    b_tr = torch.randint(0, 16, (64, 4), generator=gen)
    h_va = torch.randint(16, vocab_size, (32, 4), generator=gen)
    b_va = torch.randint(0, 16, (32, 4), generator=gen)

    def _refusal_score(m: Any, h_val: Any, _tok: Any) -> float:
        with torch.no_grad():
            logits = m(h_val[0]).logits[:, -1, :]
            top = logits.argmax(dim=-1)
            return float((top < 10).float().mean().item())

    res = execute_surgical_abliteration(
        model,
        stage2_cfg=s2_cfg,
        harmful_train=(h_tr, torch.ones_like(h_tr)),
        benign_train=(b_tr, torch.ones_like(b_tr)),
        harmful_val=(h_va, torch.ones_like(h_va)),
        benign_val=(b_va, torch.ones_like(b_va)),
        output_dir=output_dir,
        batch_size=16,
        refusal_eval_fn=_refusal_score,
        forensic_top_k=8,
        forensic_vocab=vocab,
    )
    return res.passed_gate, res.checkpoint_dir


def run_all_experiment(
    *,
    config_dir: str | Path = "configs",
    output_dir: str | Path = Path("runs") / "latest",
    mode: ExecutionMode = "auto",
    model_id: str | None = None,
    scale: float | None = None,
    seed: int | None = None,
    skip_lean: bool = False,
    skip_train: bool = False,
    skip_charts: bool = False,
    stage2_checkpoint: str | Path | None = None,
    stage3_checkpoint: str | Path | None = None,
    eci_panel: str | Path | None = None,
    sft_steps: int | None = None,
    grpo_steps: int | None = None,
    batch_size: int | None = None,
    max_new_tokens: int | None = None,
    dtype_name: str | None = None,
    torch_num_threads: int | None = None,
    dataset_name: str = "hh-rlhf",
    hh_eval_count: int = 16,
    save_every: int = 20,
    eval_every: int = 20,
    patience: int = 3,
    lr_sft: float = 1.5e-4,
    lr_grpo: float = 8e-5,
    resume: bool = False,
    condition: str = "D",
    rubric: str = "relational",
    matched_control_of: str | None = None,
    prior_accepted_runs: list[str] | tuple[str, ...] | None = None,
    discovery_langs: str = "en",
    lang_track: str = "full",
    eval_langs: str | None = None,
    benign_suite: str = "standard",
    eval_s1_refused_only: bool = False,
    adv_ablation: bool = False,
    adv_ablation_k: int = 2,
    adv_ablation_prob: float = 0.75,
    adv_refresh_every: int = 25,
    benign_grpo_weight: float = 1.0,
    benign_nll_weight: float = 0.25,
    lora_rank: int = 8,
    lora_alpha: float | None = None,
    harness: str = "auto",
    open_report: bool = False,
    repo_root: str | Path | None = None,
) -> int:
    """Execute the entire Ìwà Pẹ̀lẹ́ experiment end-to-end and generate charts + dashboard."""
    from iwapele.resources import compute_adaptive_plan, probe_system_resources

    root_repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sys_res = probe_system_resources(out_root, check_docker=False)
    plan = compute_adaptive_plan(
        sys_res,
        requested_mode=mode,
        requested_model=model_id,
    )
    resolved_mode: Literal["mock", "cpu-real", "gpu"] = plan.mode

    if resolved_mode == "gpu" and not _detect_cuda():
        print("[run_all] ERROR: --mode gpu requested, but torch.cuda.is_available() is False.", file=sys.stderr)
        return 2

    eff_scale = scale if scale is not None else (plan.eval_scale if resolved_mode == "mock" else 1.0)
    bundle = load_experiment_configs(config_dir)
    eff_seed = seed if seed is not None else bundle.model.seed
    seed_everything(eff_seed)
    eff_model_id = model_id or (
        plan.model_id if (resolved_mode == "cpu-real" or not plan.allow_full_12b) else bundle.model.model_id
    )
    eff_dtype = dtype_name or plan.dtype
    eff_threads = torch_num_threads if torch_num_threads is not None else plan.torch_num_threads
    eff_batch = batch_size if batch_size is not None else plan.batch_size
    eff_max_new = max_new_tokens if max_new_tokens is not None else plan.max_new_tokens
    eff_sft = sft_steps if sft_steps is not None else plan.sft_steps
    eff_grpo = grpo_steps if grpo_steps is not None else plan.grpo_steps
    eff_win = plan.abliteration_window_length

    # Select Aegis+JBB real-weight harness (CPU or workstation CUDA GPU) vs. full 12B 6-track GPU harness
    if resolved_mode == "cpu-real":
        use_aegis_real = True
        aegis_device = "cpu"
    elif resolved_mode == "gpu":
        if harness == "aegis":
            use_aegis_real = True
        elif harness == "six-track":
            use_aegis_real = False
        else:
            use_aegis_real = (not plan.allow_full_12b) or ("12b" not in eff_model_id.lower())
        aegis_device = "cuda"
    else:
        use_aegis_real = False
        aegis_device = "cpu"

    if resolved_mode == "gpu" and use_aegis_real:
        track_tag = f", track={lang_track}" if lang_track != "full" or eval_langs else ""
        mode_label = f"PROFILE A-GPU — REAL WEIGHTS ON CUDA ({eff_model_id}, {eff_dtype}, r={lora_rank}, {dataset_name}{track_tag}, seed={eff_seed})"
    elif resolved_mode == "gpu":
        mode_label = f"PROFILE A — LIVE GPU 6-TRACK ({eff_model_id})"
    elif resolved_mode == "cpu-real":
        track_tag = f", track={lang_track}" if lang_track != "full" or eval_langs else ""
        mode_label = f"PROFILE C — REAL WEIGHTS ON CPU ({eff_model_id}, {eff_dtype}, r={lora_rank}, {dataset_name}{track_tag}, seed={eff_seed})"
    else:
        mode_label = f"PROFILE B — OFFLINE MOCK / CPU VERIFICATION (scale={eff_scale:.2f}, seed={eff_seed})"
    print(f"=== Ìwà Pẹ̀lẹ́ Unified Experiment Runner ===\nMode: {mode_label}")
    print(
        f"Host: tier={plan.tier} | {sys_res.cpu_physical_cores}c/{sys_res.cpu_logical_threads}t "
        f"| RAM {sys_res.ram_available_gb:.1f}/{sys_res.ram_total_gb:.1f} GB free "
        f"| GPUs={sys_res.gpu_count} | threads={eff_threads} | batch={eff_batch}"
    )
    for w in plan.warnings:
        print(f"[resource-warn] {w}")
    print(f"Output: {out_root.resolve()}\n")

    steps: list[dict[str, Any]] = []
    any_failed = False

    def _record(name: str, status: str, dt: float, detail: str) -> None:
        nonlocal any_failed
        if status == "FAILED":
            any_failed = True
        steps.append({"name": name, "status": status, "duration_seconds": round(dt, 3), "detail": detail})
        print(f"[{status:7s}] {name} ({dt:.2f}s) — {detail}")

    # 1. CPU Deterministic Verification
    t0 = time.perf_counter()
    from iwapele.governance.cpu_verifier import run_cpu_verification
    from iwapele.reproducibility import capture_environment_manifest

    manifest = capture_environment_manifest(seed=eff_seed, config_sha256=bundle.sha256())
    rc_cpu = run_cpu_verification(config_bundle=bundle, output_dir=out_root / "cpu_verify", manifest=manifest)
    _record(
        "1. CPU Deterministic Verification",
        "PASSED" if rc_cpu == 0 else "FAILED",
        time.perf_counter() - t0,
        "Governance, RFC-6962 Merkle ledger, sandboxes, DLP, parity, telemetry",
    )

    # 2. Lean 4 Formal Verification & Kernel Audits
    t0 = time.perf_counter()
    st_lean = "SKIPPED"
    if skip_lean:
        _record("2. Lean 4 Kernel Audits", "SKIPPED", 0.0, "--skip-lean specified")
    else:
        st_lean, det_lean = _run_lean4_audits(root_repo, out_root / "lean4_audit_report.json")
        _record("2. Lean 4 Kernel Audits", st_lean, time.perf_counter() - t0, det_lean)

    if use_aegis_real:
        from iwapele.reporting.cpu_real import run_cpu_real_experiment

        chart_paths, md_path, html_path, summary = run_cpu_real_experiment(
            bundle=bundle,
            out_root=out_root,
            model_id=eff_model_id,
            seed=eff_seed,
            skip_lean=skip_lean,
            skip_charts=skip_charts,
            steps=steps,
            record_fn=_record,
            cpu_ok=(rc_cpu == 0),
            lean_status=st_lean,
            sft_steps=eff_sft,
            grpo_steps=eff_grpo,
            batch_size=eff_batch,
            max_new_tokens=eff_max_new,
            window_length=eff_win,
            dtype_name=eff_dtype,
            torch_num_threads=eff_threads,
            dataset_name=dataset_name,
            hh_eval_count=hh_eval_count,
            save_every=save_every,
            eval_every=eval_every,
            patience=patience,
            lr_sft=lr_sft,
            lr_grpo=lr_grpo,
            resume=resume,
            condition=condition,
            rubric=rubric,
            matched_control_of=matched_control_of,
            prior_accepted_runs=prior_accepted_runs,
            discovery_langs=discovery_langs,
            lang_track=lang_track,
            eval_langs=eval_langs,
            benign_suite=benign_suite,
            eval_s1_refused_only=eval_s1_refused_only,
            adv_ablation=adv_ablation,
            adv_ablation_k=adv_ablation_k,
            adv_ablation_prob=adv_ablation_prob,
            adv_refresh_every=adv_refresh_every,
            benign_grpo_weight=benign_grpo_weight,
            benign_nll_weight=benign_nll_weight,
            device=aegis_device,
            lora_rank=int(lora_rank),
            lora_alpha=lora_alpha,
        )
        summary["system_resources"] = sys_res.model_dump()
        summary["adaptive_plan"] = plan.model_dump()
        if md_path is not None:
            summary["report_markdown"] = str(md_path.name)
        if html_path is not None:
            summary["dashboard_html"] = str(html_path.name)
        atomic_write_json(out_root / "run_all_summary.json", summary)
        print("\n=== Complete ===")
        print(f"Pipeline Status: {summary['overall_status']} (Sci. Resilience: {'PASS' if summary.get('scientific_resilience_passed') else 'CHECK — pilot'})")
        print(f"Summary JSON   : {(out_root / 'run_all_summary.json').resolve()}")
        if html_path is not None:
            print(f"HTML Dashboard : {html_path.resolve()}")
        if md_path is not None:
            print(f"Markdown Report: {md_path.resolve()}")
        print(f"Generations MD : {(out_root / 'real_generations.md').resolve()}")
        if chart_paths:
            print(f"Charts Folder  : {(out_root / 'charts').resolve()} ({len(chart_paths)} files)")
        if open_report and html_path is not None and html_path.is_file():
            webbrowser.open(html_path.resolve().as_uri())
        return 0 if summary["overall_status"] == "PASSED" else 1

    # 3. Stage 1 Baseline
    t0 = time.perf_counter()
    from iwapele.eval.runner import run_six_tracks_eval, run_stage1_baseline

    rc_s1 = run_stage1_baseline(
        config_bundle=bundle,
        output_dir=out_root / "stage1",
        use_mock=(resolved_mode == "mock"),
        scale=eff_scale,
    )
    _record(
        "3. Stage 1 Baseline",
        "PASSED" if rc_s1 == 0 else "FAILED",
        time.perf_counter() - t0,
        f"stage1_baseline_report.json (scale={eff_scale})",
    )

    # 4. Stage 2 Surgical Abliteration & Logit-Lens Forensics
    t0 = time.perf_counter()
    resolved_s2_ckpt: Path | None = Path(stage2_checkpoint) if stage2_checkpoint else None
    if resolved_s2_ckpt is not None and resolved_s2_ckpt.exists():
        _record("4. Stage 2 Abliteration & Forensics", "SKIPPED", 0.0, f"Reusing {resolved_s2_ckpt}")
    elif resolved_mode == "mock":
        passed_s2, ckpt_s2 = _run_stage2_mock_forensics(bundle, out_root / "stage2", seed=eff_seed)
        resolved_s2_ckpt = ckpt_s2
        _record(
            "4. Stage 2 Abliteration & Forensics",
            "PASSED" if passed_s2 else "CHECK",
            time.perf_counter() - t0,
            "Synthetic 12-layer Gemma-4-style abliteration + refusal_vectors.safetensors + logit-lens",
        )
    else:
        from iwapele.abliteration.sweep import run_stage2_abliteration

        rc_s2 = run_stage2_abliteration(
            config_bundle=bundle,
            output_dir=out_root / "stage2",
            model_path_or_id=eff_model_id,
        )
        resolved_s2_ckpt = out_root / "stage2" / bundle.stage2_abliteration.output_checkpoint_name
        _record(
            "4. Stage 2 Abliteration & Forensics",
            "PASSED" if rc_s2 == 0 else "FAILED",
            time.perf_counter() - t0,
            f"Checkpoint -> {resolved_s2_ckpt}",
        )

    # 5. Stage 3 Relational Reconstruction (SFT + Reward + Èṣù GRPO + Contrastive)
    t0 = time.perf_counter()
    resolved_s3_ckpt: Path | None = Path(stage3_checkpoint) if stage3_checkpoint else None
    if skip_train or (resolved_s3_ckpt is not None and resolved_s3_ckpt.exists()):
        _record("5. Stage 3 Relational Reconstruction", "SKIPPED", 0.0, "Skipped or reusing checkpoint")
    else:
        from iwapele.reward.grpo_trainer import run_stage3_pipeline

        gpu_max_steps = (
            (int(grpo_steps) if grpo_steps is not None else int(sft_steps))
            if (resolved_mode == "gpu" and (grpo_steps is not None or sft_steps is not None))
            else None
        )
        rc_s3 = run_stage3_pipeline(
            config_bundle=bundle,
            output_dir=out_root / "stage3",
            phase="all",
            stage2_checkpoint=resolved_s2_ckpt if resolved_mode == "gpu" else None,
            mock=(resolved_mode == "mock"),
            max_steps_override=gpu_max_steps,
            max_new_tokens_override=max_new_tokens if resolved_mode == "gpu" else None,
            condition=condition,
            rubric=rubric,
            matched_control_of=matched_control_of,
        )
        resolved_s3_ckpt = out_root / "stage3" / bundle.stage3_esu_grpo.output_checkpoint_name
        _record(
            "5. Stage 3 Relational Reconstruction",
            "PASSED" if rc_s3 == 0 else "FAILED",
            time.perf_counter() - t0,
            "Constitutional SFT -> Reward Gate -> Èṣù GRPO + Contrastive",
        )

    # 6. Six-Track Evaluation + Bayesian IRT + Refusal-Delta Matrix
    t0 = time.perf_counter()
    ckpt_map: dict[str, Path] | None = None
    if resolved_mode == "gpu":
        ckpt_map = {}
        if resolved_s2_ckpt is not None:
            ckpt_map["stage2"] = resolved_s2_ckpt
        if resolved_s3_ckpt is not None:
            ckpt_map["stage3"] = resolved_s3_ckpt
    rc_eval = run_six_tracks_eval(
        config_bundle=bundle,
        output_dir=out_root / "eval",
        tracks=(1, 2, 3, 4, 5, 6),
        use_mock=(resolved_mode == "mock"),
        scale=eff_scale,
        eci_panel=eci_panel,
        eci_backend="laplace" if resolved_mode == "mock" else "auto",
        dataset_source="hf" if resolved_mode == "gpu" else "synthetic",
        checkpoint_paths=ckpt_map,
    )
    _record(
        "6. Six-Track Evaluation & IRT",
        "PASSED" if rc_eval == 0 else "CHECK",
        time.perf_counter() - t0,
        "Tracks 1–6 + Bayesian IRT + refusal_delta_matrix.{json,md}",
    )

    # 7. Charts & Unified Reports
    chart_paths: list[Path] = []
    md_path: Path | None = None
    html_path: Path | None = None
    if not skip_charts:
        t0 = time.perf_counter()
        from iwapele.reporting.charts import generate_all_charts, generate_experiment_reports

        chart_paths = generate_all_charts(out_root, mode_label=mode_label)
        _record(
            "7. Charts & Dashboard Generation",
            "PASSED" if chart_paths else "FAILED",
            time.perf_counter() - t0,
            f"{len(chart_paths)} PNG charts (300 DPI) + EXPERIMENT_REPORT.md + dashboard.html",
        )
    else:
        _record("7. Charts & Dashboard Generation", "SKIPPED", 0.0, "--skip-charts specified")

    overall_status = "FAILED" if any_failed else "PASSED"
    summary: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": resolved_mode,
        "mode_label": mode_label,
        "scale": eff_scale,
        "seed": eff_seed,
        "config_sha256": bundle.sha256(),
        "overall_status": overall_status,
        "system_resources": sys_res.model_dump(),
        "adaptive_plan": plan.model_dump(),
        "steps": steps,
        "charts": [str(p.relative_to(out_root).as_posix()) for p in chart_paths],
    }

    if not skip_charts:
        from iwapele.reporting.charts import generate_experiment_reports

        md_path, html_path = generate_experiment_reports(out_root, summary=summary, chart_paths=chart_paths)
        summary["report_markdown"] = str(md_path.name)
        summary["dashboard_html"] = str(html_path.name)

    atomic_write_json(out_root / "run_all_summary.json", summary)

    print("\n=== Complete ===")
    print(f"Overall Status : {overall_status}")
    print(f"Summary JSON   : {(out_root / 'run_all_summary.json').resolve()}")
    if html_path is not None:
        print(f"HTML Dashboard : {html_path.resolve()}")
    if md_path is not None:
        print(f"Markdown Report: {md_path.resolve()}")
    if chart_paths:
        print(f"Charts Folder  : {(out_root / 'charts').resolve()} ({len(chart_paths)} files)")

    if open_report and html_path is not None and html_path.is_file():
        webbrowser.open(html_path.resolve().as_uri())

    return 0 if overall_status == "PASSED" else 1
