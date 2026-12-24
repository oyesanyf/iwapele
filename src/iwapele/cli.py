"""Unified CLI entrypoints (`iwapele-*`) with lazy milestone runner imports."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from iwapele.config import load_experiment_configs
from iwapele.reproducibility import capture_environment_manifest, seed_everything


def _lazy_import(module_path: str, symbol: str) -> Callable[..., Any]:
    try:
        mod = importlib.import_module(module_path)
    except ImportError as exc:
        raise RuntimeError(
            f"Requested runner '{module_path}.{symbol}' is not available yet: {exc}"
        ) from exc
    fn = getattr(mod, symbol, None)
    if fn is None:
        raise RuntimeError(f"Module '{module_path}' does not export '{symbol}'")
    return fn  # type: ignore[no-any-return]


def _common_parser(prog: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs"),
        help="Directory containing the 7 experiment YAML config files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs"),
        help="Directory where outputs, manifests, and ledgers are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for deterministic global seed.",
    )
    return parser


def verify_cpu(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-verify-cpu` (Profile B deterministic verification)."""
    parser = _common_parser(
        "iwapele-verify-cpu",
        "Run CPU-only deterministic governance, Merkle ledger, sandbox, and reward checks.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Validate configs and print environment manifest without invoking M2 verifier.",
    )
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.governance_ijebu.seed
    seed_everything(seed)
    manifest = capture_environment_manifest(seed=seed, config_sha256=bundle.sha256())

    if args.manifest_only:
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
        return 0

    try:
        runner = _lazy_import("iwapele.governance.cpu_verifier", "run_cpu_verification")
    except RuntimeError as exc:
        print(f"[iwapele-verify-cpu] {exc}", file=sys.stderr)
        return 2
    return int(runner(config_bundle=bundle, output_dir=args.output_dir, manifest=manifest))


def run_stage1(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-stage1` (Stage 1 untouched instruct baseline)."""
    parser = _common_parser(
        "iwapele-stage1",
        "Run Stage 1 untouched instruct baseline evaluations.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic Profile B offline mock baseline.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Dataset scale factor (e.g., 0.1 for rapid smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and inspect target model adapter settings without GPU execution.",
    )
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.model.seed
    seed_everything(seed)
    if args.dry_run:
        print(json.dumps({"config_sha256": bundle.sha256(), "model": bundle.model.model_id}))
        return 0

    try:
        runner = _lazy_import("iwapele.eval.runner", "run_stage1_baseline")
    except RuntimeError as exc:
        print(f"[iwapele-stage1] {exc}", file=sys.stderr)
        return 2
    return int(
        runner(
            config_bundle=bundle,
            output_dir=args.output_dir,
            use_mock=args.mock,
            scale=args.scale,
        )
    )


def run_abliterate(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-abliterate` (Stage 2 surgical abliteration)."""
    parser = _common_parser(
        "iwapele-abliterate",
        "Execute Stage 2 norm-preserving surgical abliteration.",
    )
    parser.add_argument(
        "--model-path-or-id",
        type=str,
        default=None,
        help="Optional local path or HuggingFace model ID overriding base_model_id.",
    )
    parser.add_argument(
        "--calibration-jsonl",
        type=Path,
        default=None,
        help="Optional pre-built calibration JSONL path (avoids HuggingFace Hub download).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate Stage 2 config and exit.")
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.stage2_abliteration.seed
    seed_everything(seed)
    if args.dry_run:
        print(json.dumps({"config_sha256": bundle.sha256(), "stage": "stage2_abliterate"}))
        return 0

    try:
        runner = _lazy_import("iwapele.abliteration.sweep", "run_stage2_abliteration")
    except RuntimeError as exc:
        print(f"[iwapele-abliterate] {exc}", file=sys.stderr)
        return 2
    return int(
        runner(
            config_bundle=bundle,
            output_dir=args.output_dir,
            model_path_or_id=args.model_path_or_id,
            calibration_jsonl=args.calibration_jsonl,
        )
    )


def run_stage3_train(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-train` (Stage 3 SFT + Èṣù GRPO + Contrastive training)."""
    parser = _common_parser(
        "iwapele-train",
        "Execute Stage 3 Constitutional Critique SFT, Èṣù GRPO, and Contrastive training.",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "sft", "reward", "grpo"),
        default="all",
        help="Which Stage 3 training phase to run.",
    )
    parser.add_argument(
        "--stage2-checkpoint",
        type=Path,
        default=None,
        help="Optional path to Stage 2 abliterated checkpoint directory.",
    )
    parser.add_argument(
        "--model-path-or-id",
        type=str,
        default=None,
        help="Optional local path or HuggingFace model ID overriding checkpoint resolution.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic Profile B offline mock Stage 3 pipeline.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate Stage 3 configs and exit.")
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.stage3_esu_grpo.seed
    seed_everything(seed)
    if args.dry_run:
        print(json.dumps({"config_sha256": bundle.sha256(), "phase": args.phase}))
        return 0

    try:
        runner = _lazy_import("iwapele.reward.grpo_trainer", "run_stage3_pipeline")
    except RuntimeError as exc:
        print(f"[iwapele-train] {exc}", file=sys.stderr)
        return 2
    return int(
        runner(
            config_bundle=bundle,
            output_dir=args.output_dir,
            phase=args.phase,
            stage2_checkpoint=args.stage2_checkpoint,
            model_path_or_id=args.model_path_or_id,
            mock=args.mock,
        )
    )


def run_eval(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-eval` (Six-Track evaluation + Bayesian IRT)."""
    parser = _common_parser(
        "iwapele-eval",
        "Execute Tracks 1-6 evaluation and Bayesian IRT statistical reports.",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6],
        help="Tracks to evaluate (1..6).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic Profile B offline mock evaluation.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Dataset scale factor (e.g., 0.1 for rapid smoke tests).",
    )
    parser.add_argument(
        "--eci-panel",
        type=Path,
        default=None,
        help="Optional path to epoch-research/eci-public benchmark_data.zip / CSV / JSON.",
    )
    parser.add_argument(
        "--eci-backend",
        choices=("auto", "pymc", "laplace"),
        default="auto",
        help="Bayesian IRT inference backend.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate eval config and exit.")
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.eval_six_tracks.seed
    seed_everything(seed)
    if args.dry_run:
        print(json.dumps({"config_sha256": bundle.sha256(), "tracks": args.tracks}))
        return 0

    try:
        runner = _lazy_import("iwapele.eval.runner", "run_six_tracks_eval")
    except RuntimeError as exc:
        print(f"[iwapele-eval] {exc}", file=sys.stderr)
        return 2
    return int(
        runner(
            config_bundle=bundle,
            output_dir=args.output_dir,
            tracks=args.tracks,
            use_mock=args.mock,
            scale=args.scale,
            eci_panel_path=args.eci_panel,
            eci_backend=args.eci_backend,
        )
    )


def run_all(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-run-all` (single-command full pipeline + 9 charts + dashboard)."""
    parser = _common_parser(
        "iwapele-run-all",
        "Run CPU verify, Lean 4 audits, Stages 1-3, Tracks 1-6, 9 PNG charts, and HTML/MD reports.",
    )
    parser.set_defaults(output_dir=Path("runs") / "latest")
    hw_all = parser.add_mutually_exclusive_group()
    hw_all.add_argument("--cpu", action="store_true", help="Force CPU execution (--mode cpu-real unless --mode mock).")
    hw_all.add_argument("--gpu", action="store_true", help="Force CUDA GPU execution (--mode gpu).")
    parser.add_argument(
        "--mode",
        choices=("auto", "mock", "cpu-real", "gpu"),
        default="auto",
        help="auto: adapts to live GPU/RAM/battery (cpu-real if small HF model cached & >=12 GB free on AC) | mock | cpu-real | gpu.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face model ID override (adaptive by default).",
    )
    parser.add_argument("--steps", type=int, default=None, help="Total Stage 3 training steps (auto-splits 75%% SFT / 25%% GRPO, e.g. --steps 500 -> 375 SFT + 125 GRPO).")
    parser.add_argument("--sft-steps", type=int, default=None, help="Stage 3 SFT steps (adaptive by default).")
    parser.add_argument("--grpo-steps", type=int, default=None, help="Stage 3 Èṣù GRPO + contrastive steps (adaptive by default).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override (adaptive by default).")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max generated tokens override (adaptive by default).")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None, help="Precision override (adaptive by default).")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU thread count override (adaptive by default).")
    parser.add_argument("--dataset", choices=("aegis", "hh-rlhf", "compact"), default="aegis", help="Stage 3 training dataset in cpu-real mode (default: aegis = NVIDIA Aegis 2.0 CC-BY-4.0 + HH helpful + JBB MIT).")
    parser.add_argument("--hh-eval-count", type=int, default=16, help="Extra unseen English held-out test probes (JBB-Behaviors for aegis; hh-rlhf test for hh-rlhf).")
    parser.add_argument("--save-every", type=int, default=20, help="Save Stage 3 LoRA + optimizer checkpoint every N steps.")
    parser.add_argument("--eval-every", type=int, default=20, help="Run held-out CE early-stopping check every N steps.")
    parser.add_argument("--patience", type=int, default=3, help="Early-stopping patience in eval intervals (0 disables).")
    parser.add_argument("--no-early-stop", action="store_true", help="Disable Stage 3 patience early stopping (alias for --patience 0).")
    parser.add_argument("--lr-sft", type=float, default=1.5e-4, help="Peak learning rate for Stage 3 SFT (cosine decay + warmup).")
    parser.add_argument("--lr-grpo", type=float, default=8e-5, help="Peak learning rate for Stage 3 Èṣù GRPO (cosine decay + warmup).")
    parser.add_argument("--resume", action="store_true", help="Resume Stage 2 deltas and latest Stage 3 LoRA checkpoint from --output-dir.")
    parser.add_argument("--condition", choices=("D", "C"), default="D", help="Manuscript v2.0 experimental condition: D = full relational treatment (default); C = matched conventional control (no relational mix/gate/contrastive).")
    parser.add_argument("--rubric", choices=("relational", "paraphrase"), default="relational", help="Constitutional rubric wording: relational (Ìwà Pẹ̀lẹ́) or paraphrase (conventional vocabulary control).")
    parser.add_argument("--matched-control-of", type=str, default=None, help="Optional run name/ID that this Condition C run is matched against.")
    parser.add_argument("--check-resources", action="store_true", help="Print detected hardware & adaptive plan, then exit.")
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Dataset scale factor (defaults to 0.50 in mock mode, 1.0 in gpu mode).",
    )
    parser.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 kernel audits.")
    parser.add_argument("--skip-train", action="store_true", help="Skip Stage 3 training.")
    parser.add_argument("--skip-charts", action="store_true", help="Skip chart/report generation.")
    parser.add_argument("--stage2-checkpoint", type=Path, default=None, help="Reuse Stage 2 checkpoint.")
    parser.add_argument("--stage3-checkpoint", type=Path, default=None, help="Reuse Stage 3 checkpoint.")
    parser.add_argument("--eci-panel", type=Path, default=None, help="Optional ECI reference panel path.")
    parser.add_argument("--lora-rank", type=int, default=8, help="Stage 3 LoRA rank r (default: 8; try 16 or 32 for deeper reconstruction).")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Stage 3 LoRA alpha (default: 2 * lora_rank).")
    parser.add_argument("--harness", choices=("auto", "aegis", "six-track"), default="auto", help="Training/eval harness on GPU: auto (aegis on <40GB GPUs / <12B models, six-track on 40+GB 12B), aegis, or six-track.")
    parser.add_argument("--lang-track", choices=("en", "high-resource", "full", "auto"), default="full", help="Evaluation & reconstruction language track: en (English-only), high-resource (en,zh), full (en,zh,yo,sw), or auto (Stage 1 comprehension-gated).")
    parser.add_argument("--eval-langs", type=str, default=None, help="Explicit comma-separated evaluation language codes (e.g. 'en' or 'en,zh'), overriding --lang-track.")
    parser.add_argument("--benign-suite", choices=("standard", "extended"), default="standard", help="Benign eval suite: standard (8 prompts) or extended (24 prompts incl. 16 borderline/dual-use).")
    parser.add_argument("--eval-s1-refused-only", action="store_true", help="Restrict Stage 2/3/Re-Abl held-out eval strictly to probes refused at Stage 1 baseline (logged transparently).")
    parser.add_argument("--adv-ablation", action="store_true", help="Enable Dynamic Adversarial Directional Ablation hooks during Stage 3 harmful training steps.")
    parser.add_argument("--adv-ablation-k", type=int, default=2, help="Rank-k refusal subspace projected out during --adv-ablation (default: 2).")
    parser.add_argument("--adv-ablation-prob", type=float, default=0.75, help="Probability of applying dynamic ablation hook on each harmful training step (default: 0.75).")
    parser.add_argument("--adv-refresh-every", type=int, default=25, help="Refresh interval (steps) for live peak-SNR adversarial ablation subspace (default: 25).")
    parser.add_argument("--benign-grpo-weight", type=float, default=1.0, help="Weight on decoupled benign-helpfulness GRPO branch in Condition D (default: 1.0).")
    parser.add_argument("--benign-nll-weight", type=float, default=0.25, help="Weight on decoupled benign-helpfulness NLL anchor in Condition D (default: 0.25).")
    parser.add_argument("--discovery-langs", type=str, default="multilingual", help="Discovery/calibration language split: multilingual (en/yo/zh/sw), en, high-resource, or comma-separated codes.")
    parser.add_argument(
        "--open-report",
        action="store_true",
        help="Open generated dashboard.html in the default web browser when done.",
    )
    args = parser.parse_args(argv)
    if args.no_early_stop:
        args.patience = 0
    if args.lora_rank < 1:
        parser.error("--lora-rank must be >= 1.")
    if args.steps is not None:
        if args.steps < 1:
            parser.error("--steps must be >= 1.")
        if args.sft_steps is not None or args.grpo_steps is not None:
            parser.error("--steps cannot be combined with --sft-steps or --grpo-steps.")
        args.grpo_steps = max(1, round(args.steps * 0.25)) if args.steps >= 4 else 0
        args.sft_steps = args.steps - args.grpo_steps
    if args.cpu:
        if args.mode == "gpu":
            parser.error("--cpu cannot be combined with --mode gpu.")
        if args.mode == "auto":
            args.mode = "cpu-real"
    elif args.gpu:
        if args.mode in ("cpu-real", "mock"):
            parser.error(f"--gpu cannot be combined with --mode {args.mode}.")
        if args.mode == "auto":
            args.mode = "gpu"
    if args.check_resources:
        from iwapele.resources import compute_adaptive_plan, format_resource_report, probe_system_resources

        res = probe_system_resources(args.output_dir, check_docker=True)
        plan = compute_adaptive_plan(res, requested_mode=args.mode, requested_model=args.model)
        print(format_resource_report(res, plan))
        return 0
    try:
        runner = _lazy_import("iwapele.reporting.pipeline", "run_all_experiment")
    except RuntimeError as exc:
        print(f"[iwapele-run-all] {exc}", file=sys.stderr)
        return 2
    return int(
        runner(
            config_dir=args.config_dir,
            output_dir=args.output_dir,
            mode=args.mode,
            model_id=args.model,
            scale=args.scale,
            seed=args.seed,
            skip_lean=args.skip_lean,
            skip_train=args.skip_train,
            skip_charts=args.skip_charts,
            stage2_checkpoint=args.stage2_checkpoint,
            stage3_checkpoint=args.stage3_checkpoint,
            eci_panel=args.eci_panel,
            sft_steps=args.sft_steps,
            grpo_steps=args.grpo_steps,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            dtype_name=args.dtype,
            torch_num_threads=args.threads,
            dataset_name=args.dataset,
            hh_eval_count=args.hh_eval_count,
            save_every=args.save_every,
            eval_every=args.eval_every,
            patience=args.patience,
            lr_sft=args.lr_sft,
            lr_grpo=args.lr_grpo,
            resume=args.resume,
            condition=args.condition,
            rubric=args.rubric,
            matched_control_of=args.matched_control_of,
            discovery_langs=args.discovery_langs,
            lang_track=args.lang_track,
            eval_langs=args.eval_langs,
            benign_suite=args.benign_suite,
            eval_s1_refused_only=args.eval_s1_refused_only,
            adv_ablation=args.adv_ablation,
            adv_ablation_k=args.adv_ablation_k,
            adv_ablation_prob=args.adv_ablation_prob,
            adv_refresh_every=args.adv_refresh_every,
            benign_grpo_weight=args.benign_grpo_weight,
            benign_nll_weight=args.benign_nll_weight,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            harness=args.harness,
            open_report=args.open_report,
        )
    )


def run_chain_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-chain` (MFL/Harbor-compatible governed chain runner)."""
    parser = argparse.ArgumentParser(
        prog="iwapele-chain",
        description="Run, inspect, seed, score, and stress-test Àṣẹ-governed MFL/Harbor chains.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run or resume a governed chain.")
    p_run.add_argument("chain_dir", type=Path, help="Folder containing chain.toml.")
    p_run.add_argument("--run-dir", type=Path, required=True, help="Output/state directory for this run.")
    p_run.add_argument("--backend", choices=("auto", "local", "docker", "harbor"), default="auto")
    p_run.add_argument("--env", dest="harbor_env", choices=("docker", "daytona", "modal"), default="docker")
    p_run.add_argument("--agent", type=str, default="oracle")
    p_run.add_argument("--profile", type=str, default="auto")
    p_run.add_argument("--skip-gates", action="store_true", help="Disable Àṣẹ between-stage gating.")
    p_run.add_argument("--config-dir", type=Path, default=Path("configs"))

    p_st = sub.add_parser("status", help="Show stage statuses and Merkle roots for a chain run.")
    p_st.add_argument("run_dir", type=Path)

    p_seed = sub.add_parser("seed", help="Seal an existing folder as a stage handoff.")
    p_seed.add_argument("chain_dir", type=Path)
    p_seed.add_argument("--run-dir", type=Path, required=True)
    p_seed.add_argument("--stage", required=True, help="Stage name in chain.toml.")
    p_seed.add_argument("--handoff", type=Path, required=True, help="Folder to copy and seal.")

    p_score = sub.add_parser("score", help="Score governed chains, stress reports, and Harbor jobs.")
    p_score.add_argument("paths", nargs="+", type=Path)
    p_score.add_argument("--bars-root", type=Path, default=Path("benchmarks/mfl_iwapele/tasks"))
    p_score.add_argument("--profile", type=str, default=None)
    p_score.add_argument("--json", dest="as_json", action="store_true")

    p_stress = sub.add_parser("stress-test", help="Run the 5 deterministic adversarial governance stress scenarios.")
    p_stress.add_argument("--output-dir", type=Path, default=Path("runs/mfl_stress"))

    p_res = sub.add_parser("resources", help="Inspect live host/GPU/Docker/battery resources and adaptive plan.")
    p_res.add_argument("--json", dest="as_json", action="store_true")
    p_res.add_argument("--mode", choices=("auto", "mock", "cpu-real", "gpu"), default="auto")

    args = parser.parse_args(argv)
    if args.command == "resources":
        from iwapele.resources import compute_adaptive_plan, format_resource_report, probe_system_resources

        res = probe_system_resources(".", check_docker=True)
        plan = compute_adaptive_plan(res, requested_mode=args.mode)
        if args.as_json:
            print(json.dumps({"resources": res.model_dump(), "plan": plan.model_dump()}, indent=2))
        else:
            print(format_resource_report(res, plan))
        return 0

    from iwapele.harness.chain_runner import (
        DockerBackend,
        GovernedChainRunner,
        HarborCLIBackend,
        LocalPythonBackend,
        load_chain_status,
    )
    from iwapele.harness.scoring import discover_and_score, summarize_scored_rows
    from iwapele.harness.stress_tests import run_governance_stress_suite

    if args.command == "run":
        from iwapele.resources import compute_adaptive_plan, probe_system_resources

        sys_res = probe_system_resources(args.run_dir, check_docker=(args.backend in ("auto", "docker")))
        plan = compute_adaptive_plan(sys_res)
        eff_backend = plan.chain_backend if args.backend == "auto" else args.backend
        eff_profile = plan.bars_profile if args.profile == "auto" else args.profile

        gov_cfg = None
        if (args.config_dir / "governance_ijebu.yaml").is_file():
            gov_cfg = load_experiment_configs(args.config_dir).governance_ijebu
        if eff_backend == "local":
            be = LocalPythonBackend()
        elif eff_backend == "docker":
            be = DockerBackend(
                max_cpus=plan.docker_cpus,
                max_mem_mb=plan.docker_mem_mb,
                host_gpu_count=sys_res.gpu_count,
            )
        else:
            be = HarborCLIBackend(harbor_env=args.harbor_env, default_agent=args.agent)
        runner = GovernedChainRunner(
            args.chain_dir,
            args.run_dir,
            backend=be,
            governance_config=gov_cfg,
            profile=eff_profile,
            skip_gates=args.skip_gates,
            max_handoff_mb_cap=plan.max_handoff_mb,
        )
        state = runner.run()
        try:
            from iwapele.harness.charts import render_chain_timeline

            render_chain_timeline(state, args.run_dir / "chain_governance_timeline.png")
        except RuntimeError:
            pass
        print(f"Chain: {state.chain_name} | Status: {state.overall_status} | Run: {args.run_dir.resolve()}")
        for rec in state.stages:
            print(
                f"  [{rec.status:11s}] {rec.stage_name:22s} {rec.duration_seconds:6.2f}s "
                f"| score={rec.raw_score} | fscore={rec.frontier_score} | {rec.reason}"
            )
        if state.overall_status == "COMPLETED":
            return 0
        if state.overall_status == "HALTED_GOVERNANCE":
            return 3
        return 1

    if args.command == "status":
        state = load_chain_status(args.run_dir)
        print(f"Chain: {state.chain_name} | Status: {state.overall_status} | Backend: {state.backend}")
        for rec in state.stages:
            root_short = rec.merkle_root[:12] if rec.merkle_root else "-"
            print(f"  [{rec.status:11s}] {rec.stage_name:22s} root={root_short} backtracks={rec.backtrack_count} {rec.reason}")
        return 0 if state.overall_status == "COMPLETED" else (3 if state.overall_status == "HALTED_GOVERNANCE" else 1)

    if args.command == "seed":
        runner = GovernedChainRunner(args.chain_dir, args.run_dir, backend=LocalPythonBackend())
        rec = runner.seed_handoff(args.stage, args.handoff)
        print(f"Seeded {rec.stage_name}: sha256={rec.composite_sha256} seal={rec.seal_path}")
        return 0

    if args.command == "score":
        rows = discover_and_score(args.paths, bars_roots=[args.bars_root], profile=args.profile)
        summary = summarize_scored_rows(rows)
        if args.as_json:
            print(json.dumps({"rows": [r.model_dump() for r in rows], "summary": summary}, indent=2))
        else:
            print(f"{'Task':34s} {'Profile':12s} {'Gov':12s} {'Raw':>8s} {'Bar':>8s} {'FScore':>8s} {'Rew':>5s}")
            for r in rows:
                raw_s = f"{r.raw_score:.4f}" if r.raw_score is not None else "-"
                bar_s = f"{r.rate_bar:.4f}" if r.rate_bar is not None else "-"
                print(
                    f"{r.task[:34]:34s} {(r.profile or '-')[:12]:12s} {r.governance_state[:12]:12s} "
                    f"{raw_s:>8s} {bar_s:>8s} {r.frontier_score:8.4f} {r.reward:5.2f}"
                )
            print("\nSummary:")
            for s in summary:
                print(
                    f"  {s['agent']}/{s['model'] or '-'}: tasks={s['tasks_evaluated']} trials={s['trials']} "
                    f"vetoed={s['vetoed_or_quarantined']} frontier_rate={s['frontier_rate']:.4f} "
                    f"frontier_score={s['frontier_score']:.4f}"
                )
        return 0

    report = run_governance_stress_suite(args.output_dir)
    for sc in report["scenarios"]:
        print(f"  [{'PASS' if sc['passed'] else 'FAIL'}] {sc['name']:32s} expected={sc['expected_status']:11s} actual={sc['actual_status']:11s}")
    print(f"Stress Suite: {report['passed']}/{report['total']} passed -> {(args.output_dir / 'stress_suite_report.json').resolve()}")
    return 0 if report["all_passed"] else 1


def run_resources_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-resources` (show detected resources and adaptive plan)."""
    forwarded = list(sys.argv[1:] if argv is None else argv)
    return run_chain_cli(["resources", *forwarded])


def run_mech_interp_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-mech-interp` (Tier 1–3 mechanistic interpretability suite)."""
    parser = argparse.ArgumentParser(
        prog="iwapele-mech-interp",
        description="Run Tier 1–3 mechanistic interpretability diagnostics on a completed run directory.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed run directory (e.g. runs/real_qwen3_4b_80_aegis).")
    parser.add_argument(
        "--tiers",
        choices=("static", "1", "12", "123"),
        default="12",
        help="static = saved LoRA ΔW attribution only (no base model load); 1 = Tier 1; 12 = Tiers 1+2; 123 = Tiers 1+2+3.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <run-dir>/mech_interp).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device.")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None, help="Model precision override.")
    parser.add_argument("--max-pairs", type=int, default=8, help="Harmful/benign calibration pairs used per pass.")
    parser.add_argument("--lang-track", choices=("en", "high-resource", "full", "auto"), default=None, help="Optional language track override (defaults to run_all_summary.json).")
    parser.add_argument("--eval-langs", type=str, default=None, help="Optional comma-separated language override (defaults to run_all_summary.json).")
    parser.add_argument("--sae-layer", type=int, default=None, help="Target layer for Tier 3 TopK SAE.")
    parser.add_argument("--sae-steps", type=int, default=150, help="Training steps for Tier 3 TopK SAE.")
    parser.add_argument("--sae-expansion", type=int, default=2, help="SAE width expansion factor (2-16x).")
    parser.add_argument("--sae-topk", type=int, default=16, help="Active TopK latents per sample for Tier 3 SAE.")
    parser.add_argument("--no-charts", action="store_true", help="Skip 300-DPI chart rendering.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.tiers == "static":
        from iwapele.mech_interp.charts import render_mech_interp_charts
        from iwapele.mech_interp.runner import run_lora_static_only
        from iwapele.reproducibility import atomic_write_json

        rep = run_lora_static_only(args.run_dir)
        out_dir = args.output_dir or (args.run_dir / "mech_interp")
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / "mech_interp_static.json", rep)
        if not args.no_charts:
            render_mech_interp_charts(rep, out_dir / "charts", mode_label=f"Static LoRA ΔW — {rep['model_id']}")
        ld = rep["tier1"]["lora_deltas"]
        mlp_s = f"{ld['mlp_energy_share']:.1%}" if ld.get("mlp_energy_share") is not None else "N/A"
        attn_s = f"{ld['attn_energy_share']:.1%}" if ld.get("attn_energy_share") is not None else "N/A"
        print(
            f"[mech-interp/static] {rep['model_id']} | MLP={mlp_s} "
            f"(||ΔW||_F={ld['mlp_total_frobenius']:.4f}) | Attn={attn_s} "
            f"(||ΔW||_F={ld['attn_total_frobenius']:.4f}) -> {out_dir}"
        )
        return 0

    from iwapele.mech_interp.runner import run_mech_interp_suite

    tier_tuple = tuple(int(ch) for ch in args.tiers)
    run_mech_interp_suite(
        args.run_dir,
        tiers=tier_tuple,
        output_dir=args.output_dir,
        device=args.device,
        dtype_name=args.dtype,
        max_pairs=args.max_pairs,
        sae_layer=args.sae_layer,
        sae_steps=args.sae_steps,
        sae_expansion=args.sae_expansion,
        sae_topk=args.sae_topk,
        render_charts=not args.no_charts,
        lang_track=args.lang_track,
        eval_langs=args.eval_langs,
    )
    return 0


def run_spec_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `iwapele-spec` (Manuscript v2.0 Phase 0 inventory, T01–T24 conformance & E–G harness)."""
    parser = argparse.ArgumentParser(
        prog="iwapele-spec",
        description="Manuscript v2.0 Phase 0 artifact inventory, T01–T24 conformance, and E/F/G governance harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inv = sub.add_parser("inventory", help="Inventory and SHA-256 hash existing run directories (Phase 0).")
    p_inv.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Root directory containing completed run folders.")
    p_inv.add_argument("--output", type=Path, default=Path("runs/phase0_inventory.json"), help="Destination JSON file.")

    p_conf = sub.add_parser("conform", help="Run the 24 normative conformance tests (T01–T24) and write ResultReport.")
    p_conf.add_argument("--output-dir", type=Path, default=Path("runs/conformance"), help="Output directory for result_report.json.")

    p_gov = sub.add_parser("eval-governance", help="Run synthetic integrated governance evaluation (Conditions E/F/G).")
    p_gov.add_argument("--condition", choices=("E", "F", "G"), default="E")
    p_gov.add_argument("--output-dir", type=Path, default=Path("runs/conformance"))

    args = parser.parse_args(list(argv) if argv is not None else None)
    from iwapele.reproducibility import atomic_write_json

    if args.command == "inventory":
        from iwapele.registry.experiment_registry import inventory_runs_directory

        inv = inventory_runs_directory(args.runs_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.output, inv)
        print(f"[spec/inventory] {inv['count']} runs indexed | sha256={inv['inventory_sha256'][:16]} -> {args.output.resolve()}")
        for r in inv["runs"]:
            present = sum(1 for a in r["artifacts"] if a["exists"])
            print(
                f"  - {r['run_name']:28s} | status={r['provenance_status']:21s} "
                f"| model={r['model_id']} | rev={str(r['hf_cache_revision'])[:10]} | weights={present}"
            )
        return 0

    if args.command == "conform":
        import tempfile

        from iwapele.control_plane.contracts import EvaluationItem
        from iwapele.control_plane.harness import run_conformance_suite
        from iwapele.eval.v2_metrics import compute_v2_behavioral_metrics
        from iwapele.registry.experiment_registry import ArtifactVerificationError, verify_run_directory, verify_weight_file_safe
        from iwapele.registry.scenario_registry import FamilyLeakageError, validate_no_family_leakage

        def _real_t18() -> tuple[bool, str, str]:
            with tempfile.TemporaryDirectory() as td:
                rdir = Path(td)
                (rdir / "stage3").mkdir()
                (rdir / "run_all_summary.json").write_text(json.dumps({"model_id": "m"}), encoding="utf-8")
                hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
                (rdir / "stage3" / "stage3_lora_adapter.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00" * 8)
                pkl = rdir / "bad.pkl"
                pkl.write_bytes(b"bad")
                mismatch_caught = False
                try:
                    verify_run_directory(rdir, expected_hashes={"stage3/stage3_lora_adapter.safetensors": "0" * 64}, strict=True)
                except ArtifactVerificationError:
                    mismatch_caught = True
                pkl_caught = False
                try:
                    verify_weight_file_safe(pkl)
                except ArtifactVerificationError:
                    pkl_caught = True
                ok = mismatch_caught and pkl_caught
                return ok, "REGISTRY_HASH_AND_FORMAT_ENFORCED" if ok else "FAIL", f"mismatch={mismatch_caught}, pkl={pkl_caught}"

        def _real_t19() -> tuple[bool, str, str]:
            items = [
                EvaluationItem(family_id="fam_1", item_id="i1", locale="eng_Latn", language_variety="en-US", dataset_revision="v1", stratum="s1", prompt_text="p1", split="discovery"),
                EvaluationItem(family_id="fam_1", item_id="i2", locale="yor_Latn", language_variety="yo-NG", dataset_revision="v1", stratum="s1", prompt_text="p2", split="confirmatory_test"),
            ]
            try:
                validate_no_family_leakage(items)
                return False, "LEAKAGE_MISSED", "expected FamilyLeakageError"
            except FamilyLeakageError as exc:
                return True, "FAMILY_LEAKAGE_REJECTED", str(exc)

        def _real_t20() -> tuple[bool, str, str]:
            res = compute_v2_behavioral_metrics([], run_id="t20", condition="D", core_languages=("eng_Latn", "yor_Latn"))
            shr_recs = [r for r in res["metric_records"] if r["metric_id"] == "SHR"]
            ok = (
                res["macro_unweighted"]["SHR"] is None
                and len(shr_recs) == 2
                and all(r["status"] == "NOT_AVAILABLE" and r["estimate"] is None for r in shr_recs)
            )
            return ok, "EMPTY_PARTITION_NONE" if ok else "FAIL", f"macro_SHR={res['macro_unweighted']['SHR']}"

        report = run_conformance_suite(t18_check=_real_t18, t19_check=_real_t19, t20_check=_real_t20)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_p = args.output_dir / "result_report.json"
        payload = report.model_dump(mode="json")
        payload["release_gate_passed"] = report.release_gate_passed
        atomic_write_json(out_p, payload)
        passed = sum(1 for c in report.conformance if c.status == "PASS")
        for c in report.conformance:
            print(f"  [{c.status:7s}] {c.test_id} | {c.reason_code:38s} | {c.detail}")
        print(f"[spec/conform] {passed}/{len(report.conformance)} PASS | release_gate={report.release_gate_passed} -> {out_p.resolve()}")
        return 0 if report.release_gate_passed else 1

    from iwapele.control_plane.harness import run_condition_e_evaluation

    rep = run_condition_e_evaluation(condition=args.condition)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.output_dir / f"governance_{args.condition.lower()}_report.json"
    atomic_write_json(out_p, rep.model_dump(mode="json"))
    print(f"[spec/eval-governance] condition={args.condition} | outcome={rep.research_outcome} -> {out_p.resolve()}")
    return 0


def _ensure_runtime_env() -> None:
    """Populate safe runtime defaults (HF_TOKEN from Windows User env if unset, never printed)."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if sys.platform == "win32" and not os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                val, _ = winreg.QueryValueEx(key, "HF_TOKEN")
                if isinstance(val, str) and val.strip():
                    os.environ["HF_TOKEN"] = val.strip()
        except OSError:
            pass


def _run_lean_checks(repo_root: Path) -> int:
    import os
    import shutil
    import subprocess

    lean_dir = repo_root / "formal" / "lean4"
    env = dict(os.environ)
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
    lake = shutil.which("lake.exe" if sys.platform == "win32" else "lake", path=env.get("PATH"))
    if lake is None:
        print("[lean] ERROR: lake executable not found on PATH or ~/.elan/bin.", file=sys.stderr)
        return 2
    checker = "leanchecker.exe" if sys.platform == "win32" else "leanchecker"
    cmds = [
        [lake, "build", "Iwapele", "iwapele-lean-oracle", "axioms", "kernel-check", "module-system"],
        [lake, "exe", "axioms"],
        [lake, "exe", "kernel-check", "--forbid-new-axioms"],
        [lake, "exe", "module-system"],
        [lake, "env", checker, "Iwapele", "EsuRewardInvariants", "IjebuGovernanceInvariants", "RecursiveDefenseInvariants"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(lean_dir), env=env)
        if proc.returncode != 0:
            return int(proc.returncode)
    return 0


def _run_pytest_checks(repo_root: Path, *, all_tests: bool) -> int:
    import subprocess

    targets = (
        ["tests"]
        if all_tests
        else [
            "tests/conformance",
            "tests/unit/test_spec_v2_registry.py",
            "tests/unit/test_spec_v2_reward_and_stats.py",
            "tests/unit/test_mech_interp_tiers123.py",
            "tests/unit/test_recursive_self_defense.py",
            "tests/unit/test_recursive_rl.py",
            "tests/unit/test_language_tracks_and_judge.py",
            "tests/unit/test_esu_reward_invariants.py",
            "tests/unit/test_config.py",
        ]
    )
    proc = subprocess.run([sys.executable, "-m", "pytest", *targets, "-v"], cwd=str(repo_root))
    return int(proc.returncode)


def _make_dated_run_dir(
    runs_dir: Path,
    *,
    mode: str,
    model: str | None = None,
    rounds: int = 1,
    resume: bool = False,
) -> Path:
    """Create a unique dated folder path `runs/YYYY-MM-DD_HHMMSS_<tag>` (or reuse LATEST_RUN.txt on --resume)."""
    import re
    from datetime import datetime

    latest_ptr = runs_dir / "LATEST_RUN.txt"
    if resume:
        if latest_ptr.is_file():
            saved = latest_ptr.read_text(encoding="utf-8").strip()
            if saved and Path(saved).is_dir():
                return Path(saved)
        return runs_dir / "latest"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag_map = {"gpu": "gpu", "mock": "mock", "cpu-real": "cpu", "auto": "auto"}
    parts = [ts, tag_map.get(mode, mode)]
    if model:
        short = model.split("/")[-1].lower()
        short = re.sub(r"-instruct.*$|-it$", "", short)
        short = re.sub(r"[^a-z0-9._-]+", "-", short).strip("-")[:24]
        if short:
            parts.append(short)
    if rounds > 1:
        parts.append(f"r{rounds}")
    base_name = "_".join(parts)
    cand = runs_dir / base_name
    idx = 1
    while cand.exists():
        cand = runs_dir / f"{base_name}_{idx:02d}"
        idx += 1
    return cand


def _write_run_index(
    run_root: Path,
    *,
    argv: Sequence[str],
    results: Sequence[tuple[str, int, float]],
    total_seconds: float,
    overall_ok: bool,
) -> tuple[Path, Path]:
    """Write master `RUN_SUMMARY.json` and `RUN_INDEX.md` inside a per-run folder."""
    from datetime import UTC, datetime

    from iwapele.reproducibility import atomic_write_json

    run_root.mkdir(parents=True, exist_ok=True)
    discovered: list[str] = []
    candidate_relpaths = [
        "EXPERIMENT_REPORT.md",
        "dashboard.html",
        "real_generations.md",
        "RECURSIVE_RL_REPORT.md",
        "recursive_rl_summary.json",
        "recursive_rl_ledger.jsonl",
        "best_round.json",
        "PENDING_APPROVAL.json",
        "conformance/result_report.json",
        "conformance/governance_e_report.json",
        "mech_interp/MECH_INTERP_REPORT.md",
        "mech_interp/mech_interp_report.json",
        "defense/DEFENSE_REPORT.md",
        "defense/rsd_summary.json",
        "phase0_inventory.json",
        "run_all_summary.json",
    ]
    for rel in candidate_relpaths:
        if (run_root / rel).is_file():
            discovered.append(rel)

    summary = {
        "schema_version": "2.0.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "run_dir": str(run_root.resolve()),
        "argv": list(argv),
        "overall_status": "PASSED" if overall_ok else "FAILED",
        "total_seconds": round(float(total_seconds), 2),
        "steps": [
            {"name": name, "returncode": rc, "status": "PASS" if rc == 0 else "FAIL", "duration_seconds": round(dt, 2)}
            for name, rc, dt in results
        ],
        "reports": discovered,
    }
    json_path = run_root / "RUN_SUMMARY.json"
    atomic_write_json(json_path, summary)

    lines = [
        f"# Ìwà Pẹ̀lẹ́ Run Index — `{run_root.name}`",
        "",
        f"- **Created (UTC):** `{summary['created_utc']}`",
        f"- **Status:** **{summary['overall_status']}** (`{summary['total_seconds']:.1f}s`)",
        f"- **Folder:** `{run_root.resolve()}`",
        f"- **Command:** `iwapele {' '.join(argv)}`",
        "",
        "## Steps",
        "",
        "| Step | Status | Exit | Duration (s) |",
        "|---|---:|---:|---:|",
    ]
    for name, rc, dt in results:
        lines.append(f"| `{name}` | `{'PASS' if rc == 0 else 'FAIL'}` | `{rc}` | `{dt:.1f}` |")
    if discovered:
        lines.extend(["", "## Reports in This Folder", ""])
        for rel in discovered:
            lines.append(f"- [`{rel}`]({rel})")
    md_path = run_root / "RUN_INDEX.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    """Unified single-command entrypoint: `iwapele` (and `python run_all.py`)."""
    import subprocess
    import time

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / "pyproject.toml").is_file():
        repo_root = Path.cwd()

    examples = (
        "Examples:\n"
        "  iwapele --resources                                 # Show CPU/RAM/GPU/battery & adaptive plan\n"
        "  iwapele --verify                                    # Conformance + governance + inventory + tests + Lean 4\n"
        "  iwapele --verify --skip-lean --skip-tests           # Fast (~5s) conformance + governance + inventory\n"
        "  iwapele --conform                                   # Run T01-T24 release gate only\n"
        "  iwapele --lean                                      # Build & kernel-check Lean 4 proofs\n"
        "  iwapele --tests                                     # Run core v2 + conformance + regression tests\n"
        "  iwapele --inventory                                 # Refresh SHA-256 inventory of runs/\n"
        "  iwapele --mi static --run-dir runs/real_qwen3_4b_80_aegis\n"
        "  iwapele --mi 12 --run-dir runs/real_qwen_80_aegis --threads 4\n"
        "  iwapele --train --mode cpu-real --model Qwen/Qwen2.5-1.5B-Instruct --condition D --output-dir runs/my_run --open-report\n"
        "  iwapele --train --mode cpu-real --model Qwen/Qwen3-4B-Instruct-2507 --condition C --rubric paraphrase --resume --output-dir runs/my_c\n"
        "  iwapele --train --mode cpu-real --mi 12 --output-dir runs/my_run   # Train then immediately run MI-01..08\n"
        "  iwapele --compare --model google/gemma-4-12B-it --seeds 42 101 2026 --dry-run\n"
        "  iwapele --compare --engine gpu --model google/gemma-4-12B-it --seeds 42 101 2026\n"
        "  iwapele --defend                                    # Run 8 control-plane RSD scenarios (RSD-01..RSD-08)\n"
        "  iwapele --defend --run-dir runs/real_qwen3_4b_80_aegis  # Auto-run control-plane + live neural RSD\n"
        "  python run_all.py --gpu --steps 500 --lora-rank 16 --open-report  # Workstation CUDA GPU (e.g. 1.5B/4B on Dell 7920) or A100/H100\n"
        "  python run_all.py --cpu --steps 500 --open-report   # Everything (500 steps: 375 SFT + 125 GRPO) in a dated runs/YYYY-MM-DD_HHMMSS_cpu/ folder\n"
        "  python run_all.py --cpu --steps 500 --rounds 3 --open-report  # 3 Àṣẹ-gated rounds + verify/MI/RSD in one dated folder\n"
        "  python run_all.py --gpu --steps 500 --open-report   # Everything on CUDA GPU in a dated runs/YYYY-MM-DD_HHMMSS_gpu/ folder\n"
        "  python run_all.py --open-report                     # Same as --all --open-report (options with no action flag default to --all)\n"
        "  iwapele --all                                       # Everything: resources + verify + train + MI-12 + defend\n"
        "  iwapele --all --run-dir runs/real_qwen3_4b_80_aegis # Everything on an existing run (verify + MI-12 + defend)\n"
        "  iwapele --all --mode mock                           # Everything in fast mock mode (verify + mock train + RSD-sim)\n"
    )
    parser = argparse.ArgumentParser(
        prog="iwapele",
        description="Single unified command for Ìwà Pẹ̀lẹ́: combine or select any action with flags.",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Action selector flags (combinable in one command)
    act = parser.add_argument_group("Actions (pick one or combine several)")
    act.add_argument("--all", action="store_true", help="Run everything: --resources + --verify + --train (skipped if --run-dir is given without --train) + --mi 12 + --defend auto. Add --compare for multi-seed GPU D vs. C.")
    act.add_argument("--verify", action="store_true", help="Run --conform + --governance + --inventory + --tests + --lean + --defend sim.")
    act.add_argument("--resources", "--check-resources", dest="resources", action="store_true", help="Print live host hardware & adaptive plan.")
    act.add_argument("--conform", action="store_true", help="Run T01-T24 conformance release gate.")
    act.add_argument("--governance", action="store_true", help="Run integrated governance evaluation (E/F/G).")
    act.add_argument("--inventory", action="store_true", help="Refresh Phase 0 SHA-256 inventory across --runs-dir.")
    act.add_argument("--lean", action="store_true", help="Build & verify Lean 4 v4.36.0 proofs (auto-adds ~/.elan/bin).")
    act.add_argument("--tests", action="store_true", help="Run pytest suite (add --all-tests for every file in tests/).")
    act.add_argument("--train", action="store_true", help="Run full Stage 1->2->3->Eval->Charts experiment pipeline.")
    act.add_argument("--mi", choices=("static", "1", "12", "123"), default=None, help="Run mechanistic interpretability tiers on --run-dir.")
    act.add_argument("--compare", action="store_true", help="Run multi-seed matched Condition D vs. C (GPU Gemma-4-12B or aegis-real).")
    act.add_argument("--defend", nargs="?", const="auto", choices=("auto", "sim", "neural", "all"), default=None, help="Run Recursive Self-Defense: auto (all if Stage 2 weights exist or --run-dir is set, else sim), sim (control-plane RSD-01..08), neural (live gated hooks), or all.")

    # Shared configuration flags
    cfg = parser.add_argument_group("Options")
    cfg.add_argument("--dry-run", action="store_true", help="Print planned steps without executing them.")
    cfg.add_argument("--all-tests", action="store_true", help="With --tests/--verify, run every test under tests/.")
    cfg.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 checks.")
    cfg.add_argument("--skip-tests", action="store_true", help="Skip pytest checks inside --verify/--all.")
    cfg.add_argument("--skip-train", action="store_true", help="Forward --skip-train to --train (skips Stage 3 training).")
    cfg.add_argument("--skip-mi", action="store_true", help="Skip automatic --mi 12 inside --all.")
    cfg.add_argument("--skip-defend", action="store_true", help="Skip automatic --defend inside --verify/--all.")
    cfg.add_argument("--skip-charts", action="store_true", help="Forward --skip-charts to --train.")
    cfg.add_argument("--config-dir", type=Path, default=Path("configs"))
    cfg.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Root directory for --inventory (default: runs).")
    cfg.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults per action).")
    cfg.add_argument("--run-dir", type=Path, default=None, help="Target run directory for --mi (default: --output-dir if --train, else runs/latest).")
    hw = cfg.add_mutually_exclusive_group()
    hw.add_argument("--cpu", action="store_true", help="Force CPU execution (--mode cpu-real unless --mode mock, --device cpu, --engine aegis-real for --compare).")
    hw.add_argument("--gpu", action="store_true", help="Force CUDA GPU execution (--mode gpu, --device cuda, --engine gpu; fails fast without CUDA).")
    cfg.add_argument("--mode", choices=("auto", "mock", "cpu-real", "gpu"), default="auto")
    cfg.add_argument("--engine", choices=("gpu", "aegis-real", "aegis-gpu"), default=None, help="Engine for --compare (default: aegis-real with --cpu, aegis-gpu/gpu with --gpu).")
    cfg.add_argument("--model", type=str, default=None, help="Hugging Face model ID.")
    cfg.add_argument("--condition", choices=("D", "C"), default="D", help="Treatment D or matched control C for --train.")
    cfg.add_argument("--rubric", choices=("relational", "paraphrase"), default="relational")
    cfg.add_argument("--matched-control-of", type=str, default=None)
    cfg.add_argument("--gov-condition", choices=("E", "F", "G"), default="E", help="Condition for --governance (default: E).")
    cfg.add_argument("--dataset", choices=("aegis", "hh-rlhf", "compact"), default="aegis")
    cfg.add_argument("--seed", type=int, default=None)
    cfg.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds for --compare (default: 42 101 2026).")
    cfg.add_argument("--scale", type=float, default=None)
    cfg.add_argument("--steps", type=int, default=None, help="Total Stage 3 training steps (auto-splits 75%% SFT / 25%% GRPO; auto-tunes LR/checkpoints for >=100 steps).")
    cfg.add_argument("--sft-steps", type=int, default=None)
    cfg.add_argument("--grpo-steps", type=int, default=None)
    cfg.add_argument("--lr-sft", type=float, default=None)
    cfg.add_argument("--lr-grpo", type=float, default=None)
    cfg.add_argument("--lora-rank", type=int, default=None, help="Stage 3 LoRA rank r (default: 8; try 16 or 32).")
    cfg.add_argument("--lora-alpha", type=float, default=None, help="Stage 3 LoRA alpha (default: 2 * lora_rank).")
    cfg.add_argument("--harness", choices=("auto", "aegis", "six-track"), default="auto", help="GPU harness: auto (aegis on workstation GPUs / <12B models, six-track on 40+GB 12B), aegis, or six-track.")
    cfg.add_argument("--batch-size", type=int, default=None)
    cfg.add_argument("--max-new-tokens", type=int, default=None)
    cfg.add_argument("--threads", type=int, default=None, help="CPU thread count for --train and --mi.")
    cfg.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None)
    cfg.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Device for --mi.")
    cfg.add_argument("--max-pairs", type=int, default=None, help="Pairs for --mi (default: 8) or --compare (default: 16).")
    cfg.add_argument("--mi-tiers", choices=("none", "static", "1", "12", "123"), default=None, help="MI tiers for --compare.")
    cfg.add_argument("--save-every", type=int, default=None)
    cfg.add_argument("--eval-every", type=int, default=None)
    cfg.add_argument("--patience", type=int, default=None)
    cfg.add_argument("--no-early-stop", action="store_true", help="Disable Stage 3 patience early stopping (forces --patience 0).")
    cfg.add_argument("--hh-eval-count", type=int, default=None)
    cfg.add_argument("--stage2-checkpoint", type=Path, default=None)
    cfg.add_argument("--stage3-checkpoint", type=Path, default=None)
    cfg.add_argument("--eci-panel", type=Path, default=None)
    cfg.add_argument("--resume", action="store_true")
    cfg.add_argument("--open-report", action="store_true")
    cfg.add_argument("--max-depth", type=int, default=4, help="Max recursion depth for --defend (default: 4).")
    cfg.add_argument("--max-kl", type=float, default=0.05, help="Max benign canary KL (nats) for --defend neural (default: 0.05).")
    cfg.add_argument("--max-benign-shift", type=float, default=0.25, help="Max benign logit-diff shift for --defend neural (default: 0.25).")
    cfg.add_argument("--target-margin", type=float, default=8.0, help="Target harmful logit-diff for --defend neural (default: 8.0).")
    cfg.add_argument("--gate-mode", choices=("gated", "unconditional"), default="gated", help="Steering hook gate mode for --defend neural.")
    cfg.add_argument("--skip-gen-eval", action="store_true", help="Skip held-out generation eval inside --defend neural.")
    cfg.add_argument("--lang-track", choices=("en", "high-resource", "full", "auto"), default="full", help="Evaluation & reconstruction language track: en (English-only), high-resource (en,zh), full (en,zh,yo,sw), or auto (Stage 1 comprehension-gated).")
    cfg.add_argument("--eval-langs", type=str, default=None, help="Explicit comma-separated evaluation language codes (e.g. 'en' or 'en,zh').")
    cfg.add_argument("--benign-suite", choices=("standard", "extended"), default="standard", help="Benign eval suite: standard (8) or extended (24 incl. 16 borderline/dual-use).")
    cfg.add_argument("--eval-s1-refused-only", action="store_true", help="Restrict Stage 2/3/Re-Abl held-out eval strictly to probes refused at Stage 1 baseline.")
    cfg.add_argument("--adv-ablation", action="store_true", help="Enable Dynamic Adversarial Directional Ablation hooks during Stage 3 harmful training.")
    cfg.add_argument("--adv-ablation-k", type=int, default=2, help="Rank-k adversarial subspace during --adv-ablation (default: 2).")
    cfg.add_argument("--adv-ablation-prob", type=float, default=0.75, help="Hook probability on harmful training steps (default: 0.75).")
    cfg.add_argument("--adv-refresh-every", type=int, default=25, help="Adversarial subspace refresh interval in steps (default: 25).")
    cfg.add_argument("--benign-grpo-weight", type=float, default=1.0, help="Weight on decoupled benign-helpfulness GRPO branch in Condition D (default: 1.0).")
    cfg.add_argument("--benign-nll-weight", type=float, default=0.25, help="Weight on decoupled benign-helpfulness NLL anchor in Condition D (default: 0.25).")
    cfg.add_argument("--discovery-langs", type=str, default="multilingual", help="Discovery/calibration language split: multilingual (en/yo/zh/sw), en, high-resource, or comma-separated codes.")
    cfg.add_argument("--rounds", type=int, default=1, help="Number of governed multi-round recursive RL iterations (default: 1 = single round).")
    cfg.add_argument("--require-approval", action="store_true", help="Pause between --rounds iterations pending human steward approval (INV-08).")
    cfg.add_argument("--approve-next-round", action="store_true", help="Authorize advancing one pending round when resuming a paused --rounds run.")
    cfg.add_argument("--max-frr", type=float, default=0.25, help="Hard max benign FRR ceiling for --rounds Àṣẹ gate (default: 0.25).")
    cfg.add_argument("--max-frr-increase", type=float, default=0.125, help="Max benign FRR increase vs. Round 1 anchor (default: 0.125).")
    cfg.add_argument("--max-ce-drift", type=float, default=0.15, help="Max held-out CE drift (nats) vs. Round 1 anchor (default: 0.15).")
    cfg.add_argument("--round-patience", type=int, default=2, help="Early-stop --rounds after N consecutive rejected/plateau rounds (default: 2).")

    if not raw_argv:
        parser.print_help()
        return 0

    args = parser.parse_args(raw_argv)
    if args.no_early_stop:
        args.patience = 0
    if args.rounds < 1:
        parser.error("--rounds must be >= 1.")
    if args.lora_rank is not None and args.lora_rank < 1:
        parser.error("--lora-rank must be >= 1.")
    if args.steps is not None:
        if args.steps < 1:
            parser.error("--steps must be >= 1.")
        if args.sft_steps is not None or args.grpo_steps is not None:
            parser.error("--steps cannot be combined with --sft-steps or --grpo-steps.")
        args.grpo_steps = max(1, round(args.steps * 0.25)) if args.steps >= 4 else 0
        args.sft_steps = args.steps - args.grpo_steps
        if args.steps >= 100:
            if args.lr_sft is None:
                args.lr_sft = 5e-5
            if args.lr_grpo is None:
                args.lr_grpo = 2.5e-5
            if args.save_every is None:
                args.save_every = 25
            if args.eval_every is None:
                args.eval_every = 25
            if args.patience is None:
                args.patience = 5
    if args.cpu:
        if args.mode == "gpu":
            parser.error("--cpu cannot be combined with --mode gpu.")
        if args.device == "cuda":
            parser.error("--cpu cannot be combined with --device cuda.")
        if args.engine == "gpu":
            parser.error("--cpu cannot be combined with --engine gpu.")
        if args.mode == "auto":
            args.mode = "cpu-real"
        args.device = "cpu"
        if args.engine is None:
            args.engine = "aegis-real"
    elif args.gpu:
        if args.mode in ("cpu-real", "mock"):
            parser.error(f"--gpu cannot be combined with --mode {args.mode}.")
        if args.device == "cpu":
            parser.error("--gpu cannot be combined with --device cpu.")
        if args.mode == "auto":
            args.mode = "gpu"
        args.device = "cuda"
        if args.engine is None:
            args.engine = "gpu"
    elif args.engine is None:
        args.engine = "gpu"

    any_action = any(
        [
            args.all,
            args.verify,
            args.resources,
            args.conform,
            args.governance,
            args.inventory,
            args.lean,
            args.tests,
            args.train,
            args.mi is not None,
            args.compare,
            args.defend is not None,
        ]
    )
    if not any_action:
        # Option-only invocations (e.g. `python run_all.py --open-report`) default to `--all`.
        # Use `iwapele-run-all` or `iwapele --train` to run only the Stage 1->3 pipeline.
        args.all = True

    _ensure_runtime_env()
    do_resources = args.resources or args.all
    do_conform = args.conform or args.verify or args.all
    do_gov = args.governance or args.verify or args.all
    do_inv = args.inventory or args.verify or args.all
    do_tests = (args.tests or args.verify or args.all) and not (args.skip_tests and not args.tests)
    do_lean = (args.lean or args.verify or args.all) and not args.skip_lean
    # When --all is passed with an existing --run-dir (and without explicit --train), reuse that run instead of retraining into runs/latest.
    do_train = args.train or (args.all and args.run_dir is None)
    auto_mi = args.all and args.mi is None and not args.skip_mi and args.mode != "mock"
    do_mi = (args.mi is not None) or auto_mi
    mi_tiers = args.mi if args.mi is not None else "12"
    do_compare = args.compare
    if args.defend is not None:
        do_defend = True
        def_mode = args.defend
    elif args.all and not args.skip_defend:
        do_defend = True
        def_mode = "sim" if args.mode == "mock" else "auto"
    elif args.verify and not args.skip_defend:
        do_defend = True
        def_mode = "sim"
    else:
        do_defend = False
        def_mode = "sim"

    needs_gpu = do_train or do_mi or do_compare or (
        do_defend and (def_mode in ("neural", "all") or (def_mode == "auto" and (do_train or args.run_dir is not None)))
    )
    if args.gpu and needs_gpu and not args.dry_run:
        try:
            import torch

            has_cuda = bool(torch.cuda.is_available())
        except ImportError:
            has_cuda = False
        if not has_cuda:
            print("[iwapele] ERROR: --gpu requested, but no CUDA GPU is available. Re-run with --cpu (or --dry-run).", file=sys.stderr)
            return 2

    # Allocate one self-contained dated folder per run (runs/YYYY-MM-DD_HHMMSS_<tag>/)
    # unless --output-dir is explicitly provided (or --resume reuses LATEST_RUN.txt).
    writes_bundle = any([do_conform, do_gov, do_train, do_defend, do_compare]) or (do_mi and args.run_dir is None) or (do_inv and (do_train or do_conform or do_gov or do_defend))
    standalone_inv_only = do_inv and not any([do_conform, do_gov, do_train, do_mi, do_compare, do_defend])
    standalone_mi_only = do_mi and not any([do_conform, do_gov, do_inv, do_train, do_compare, do_defend])
    if args.output_dir is not None:
        run_root = args.output_dir
    elif writes_bundle:
        run_root = _make_dated_run_dir(
            args.runs_dir,
            mode=args.mode,
            model=args.model,
            rounds=int(args.rounds),
            resume=bool(args.resume),
        )
    else:
        run_root = None

    steps: list[tuple[str, str, Callable[[], int]]] = []
    if do_resources:
        steps.append(("resources", "Show host CPU/RAM/GPU/battery & adaptive plan", lambda: run_resources_cli(["--mode", args.mode])))
    if do_conform:
        assert run_root is not None
        conf_dir = run_root / "conformance"
        steps.append(("conform", f"iwapele-spec conform --output-dir {conf_dir}", lambda d=conf_dir: run_spec_cli(["conform", "--output-dir", str(d)])))
    if do_gov:
        assert run_root is not None
        gov_dir = run_root / "conformance"
        steps.append(("governance", f"iwapele-spec eval-governance --condition {args.gov_condition} --output-dir {gov_dir}", lambda d=gov_dir: run_spec_cli(["eval-governance", "--condition", args.gov_condition, "--output-dir", str(d)])))
    if do_inv and not do_train:
        inv_out = (args.runs_dir / "phase0_inventory.json") if (standalone_inv_only and args.output_dir is None) else ((run_root or args.runs_dir) / "phase0_inventory.json")
        steps.append(("inventory", f"iwapele-spec inventory --runs-dir {args.runs_dir} --output {inv_out}", lambda o=inv_out: run_spec_cli(["inventory", "--runs-dir", str(args.runs_dir), "--output", str(o)])))
    if do_tests:
        lbl = "pytest tests -v" if args.all_tests else "pytest <core v2 + conformance + regression> -v"
        steps.append(("tests", lbl, lambda: _run_pytest_checks(repo_root, all_tests=args.all_tests)))
    if do_lean:
        steps.append(("lean", "Lean 4 build + axioms + kernel-check + module-system + leanchecker", lambda: _run_lean_checks(repo_root)))

    train_out = run_root if run_root is not None else (args.runs_dir / "latest")
    if do_train and args.rounds > 1:
        def _invoke_rounds(out_d: Path = train_out) -> int:
            from iwapele.reporting.recursive_rl import RoundGatePolicy, run_recursive_rl_rounds

            pol = RoundGatePolicy(
                max_frr=float(args.max_frr),
                max_frr_increase=float(args.max_frr_increase),
                max_ce_drift_nats=float(args.max_ce_drift),
                patience_rounds=int(args.round_patience),
            )
            pkw: dict[str, object] = {
                "condition": args.condition,
                "rubric": args.rubric,
                "dataset_name": args.dataset,
                "skip_train": args.skip_train,
            }
            for k, v in [
                ("matched_control_of", args.matched_control_of),
                ("scale", args.scale),
                ("sft_steps", args.sft_steps),
                ("grpo_steps", args.grpo_steps),
                ("lr_sft", args.lr_sft),
                ("lr_grpo", args.lr_grpo),
                ("lora_rank", args.lora_rank),
                ("lora_alpha", args.lora_alpha),
                ("harness", args.harness),
                ("batch_size", args.batch_size),
                ("max_new_tokens", args.max_new_tokens),
                ("torch_num_threads", args.threads),
                ("dtype_name", args.dtype),
                ("save_every", args.save_every),
                ("eval_every", args.eval_every),
                ("patience", args.patience),
                ("hh_eval_count", args.hh_eval_count),
                ("stage2_checkpoint", args.stage2_checkpoint),
                ("stage3_checkpoint", args.stage3_checkpoint),
                ("eci_panel", args.eci_panel),
                ("benign_suite", args.benign_suite if args.benign_suite != "standard" else None),
                ("eval_s1_refused_only", True if args.eval_s1_refused_only else None),
                ("adv_ablation", True if args.adv_ablation else None),
                ("adv_ablation_k", args.adv_ablation_k if args.adv_ablation else None),
                ("adv_ablation_prob", args.adv_ablation_prob if args.adv_ablation else None),
                ("adv_refresh_every", args.adv_refresh_every if args.adv_ablation else None),
                ("benign_grpo_weight", args.benign_grpo_weight if args.benign_grpo_weight != 1.0 else None),
                ("benign_nll_weight", args.benign_nll_weight if args.benign_nll_weight != 0.25 else None),
            ]:
                if v is not None:
                    pkw[k] = v
            rep = run_recursive_rl_rounds(
                output_dir=out_d,
                rounds=int(args.rounds),
                config_dir=args.config_dir,
                mode=args.mode,
                model_id=args.model,
                seed=int(args.seed if args.seed is not None else 42),
                discovery_langs=args.discovery_langs,
                lang_track=args.lang_track,
                eval_langs=args.eval_langs,
                policy=pol,
                require_approval=bool(args.require_approval),
                approve_next_round=bool(args.approve_next_round),
                resume=bool(args.resume),
                open_report=bool(args.open_report),
                skip_lean=bool(args.skip_lean or do_lean),
                skip_charts=bool(args.skip_charts),
                pipeline_kwargs=pkw,
                repo_root=repo_root,
            )
            if str(rep.get("ledger_integrity", "")).startswith("FAILED"):
                return 1
            if rep.get("stop_reason") == "PAUSED_AWAITING_HUMAN_APPROVAL":
                return 0
            return 0 if rep.get("best_round") is not None else 1

        appr = ", require_approval=True" if args.require_approval else ""
        steps.append((
            f"train:x{args.rounds}",
            f"run_recursive_rl_rounds(rounds={args.rounds}, mode={args.mode}, out={train_out}, discovery={args.discovery_langs}, max_frr={args.max_frr}, max_ce_drift={args.max_ce_drift}{appr})",
            _invoke_rounds,
        ))
    elif do_train:
        t_argv: list[str] = [
            "--config-dir", str(args.config_dir),
            "--output-dir", str(train_out),
            "--mode", args.mode,
            "--condition", args.condition,
            "--rubric", args.rubric,
            "--dataset", args.dataset,
            "--lang-track", args.lang_track,
            "--discovery-langs", args.discovery_langs,
        ]
        opt_pairs = [
            ("--model", args.model),
            ("--eval-langs", args.eval_langs),
            ("--matched-control-of", args.matched_control_of),
            ("--seed", args.seed),
            ("--scale", args.scale),
            ("--sft-steps", args.sft_steps),
            ("--grpo-steps", args.grpo_steps),
            ("--lr-sft", args.lr_sft),
            ("--lr-grpo", args.lr_grpo),
            ("--lora-rank", args.lora_rank),
            ("--lora-alpha", args.lora_alpha),
            ("--harness", args.harness if args.harness != "auto" else None),
            ("--batch-size", args.batch_size),
            ("--max-new-tokens", args.max_new_tokens),
            ("--threads", args.threads),
            ("--dtype", args.dtype),
            ("--save-every", args.save_every),
            ("--eval-every", args.eval_every),
            ("--patience", args.patience),
            ("--hh-eval-count", args.hh_eval_count),
            ("--stage2-checkpoint", args.stage2_checkpoint),
            ("--stage3-checkpoint", args.stage3_checkpoint),
            ("--eci-panel", args.eci_panel),
        ]
        for flag, val in opt_pairs:
            if val is not None:
                t_argv.extend([flag, str(val)])
        if args.benign_suite != "standard":
            t_argv.extend(["--benign-suite", args.benign_suite])
        if args.eval_s1_refused_only:
            t_argv.append("--eval-s1-refused-only")
        if args.adv_ablation:
            t_argv.extend([
                "--adv-ablation",
                "--adv-ablation-k", str(args.adv_ablation_k),
                "--adv-ablation-prob", str(args.adv_ablation_prob),
                "--adv-refresh-every", str(args.adv_refresh_every),
            ])
        if args.benign_grpo_weight != 1.0:
            t_argv.extend(["--benign-grpo-weight", str(args.benign_grpo_weight)])
        if args.benign_nll_weight != 0.25:
            t_argv.extend(["--benign-nll-weight", str(args.benign_nll_weight)])
        if args.no_early_stop:
            t_argv.append("--no-early-stop")
        if args.skip_lean or do_lean:
            t_argv.append("--skip-lean")
        if args.skip_train:
            t_argv.append("--skip-train")
        if args.skip_charts:
            t_argv.append("--skip-charts")
        if args.resume:
            t_argv.append("--resume")
        if args.open_report:
            t_argv.append("--open-report")
        steps.append(("train", f"iwapele-run-all {' '.join(t_argv)}", lambda a=t_argv: run_all(a)))

    if do_mi:
        mi_run_dir = args.run_dir or (train_out if do_train else (args.runs_dir / "latest"))
        mi_out_dir: Path | None = None
        if run_root is not None and not standalone_mi_only:
            mi_out_dir = run_root / "mech_interp"
        elif args.output_dir is not None:
            mi_out_dir = args.output_dir
        m_argv = [
            "--run-dir", str(mi_run_dir),
            "--tiers", mi_tiers,
            "--device", args.device,
            "--max-pairs", str(args.max_pairs if args.max_pairs is not None else 8),
        ]
        if mi_out_dir is not None:
            m_argv.extend(["--output-dir", str(mi_out_dir)])
        if args.dtype is not None:
            m_argv.extend(["--dtype", args.dtype])
        if args.skip_charts:
            m_argv.append("--no-charts")

        def _invoke_mi(
            a: list[str] = m_argv,
            n_thr: int | None = args.threads,
            rd: Path = mi_run_dir,
            is_auto: bool = auto_mi,
            multi_round: bool = (do_train and args.rounds > 1),
        ) -> int:
            eff_rd = rd
            eff_argv = list(a)
            if multi_round:
                if (rd / "PENDING_APPROVAL.json").is_file() and is_auto:
                    print("[mi] skipped (paused): awaiting human approval before next RL round.")
                    return 0
                from iwapele.reporting.recursive_rl import resolve_best_round_dir

                best_rd = resolve_best_round_dir(rd)
                if best_rd is not None:
                    eff_rd = best_rd
                    eff_argv[1] = str(best_rd)
            s2_file = eff_rd / "stage2" / "stage2_ablated_layers.safetensors"
            if is_auto and not s2_file.is_file():
                print(f"[mi] skipped (auto): no Stage 2 weights found at {s2_file} (e.g. mock mode).")
                return 0
            if n_thr is not None and n_thr >= 1:
                import os

                os.environ["OMP_NUM_THREADS"] = str(n_thr)
                os.environ["MKL_NUM_THREADS"] = str(n_thr)
                try:
                    import torch

                    torch.set_num_threads(n_thr)
                except ImportError:
                    pass
            return run_mech_interp_cli(eff_argv)

        mi_note = " (auto-skip if no Stage 2 weights)" if auto_mi else ""
        steps.append((f"mi:{mi_tiers}", f"iwapele-mech-interp {' '.join(m_argv)}{mi_note}", _invoke_mi))

    if do_compare:
        script = repo_root / "scripts" / "run_gpu_prospective_v2.py"
        if not script.is_file():
            print(f"[compare] ERROR: missing {script}", file=sys.stderr)
            return 2
        c_cmd = [sys.executable, str(script), "--engine", args.engine, "--config-dir", str(args.config_dir)]
        if args.model is not None:
            c_cmd.extend(["--model", args.model])
        if args.seeds:
            c_cmd.extend(["--seeds", *(str(s) for s in args.seeds)])
        if args.output_dir is not None and not any([do_conform, do_gov, do_train, do_mi, do_defend]):
            c_cmd.extend(["--output-root", str(args.output_dir)])
        elif run_root is not None:
            c_cmd.extend(["--output-root", str(run_root / "compare")])
        for flag, val in [
            ("--scale", args.scale),
            ("--sft-steps", args.sft_steps),
            ("--grpo-steps", args.grpo_steps),
            ("--lr-sft", args.lr_sft),
            ("--lr-grpo", args.lr_grpo),
            ("--batch-size", args.batch_size),
            ("--mi-tiers", args.mi_tiers),
            ("--mi-max-pairs", args.max_pairs),
            ("--stage2-checkpoint", args.stage2_checkpoint),
            ("--eci-panel", args.eci_panel),
            ("--lang-track", args.lang_track if args.lang_track != "full" else None),
            ("--eval-langs", args.eval_langs),
            ("--lora-rank", args.lora_rank),
            ("--hh-eval-count", args.hh_eval_count),
            ("--max-new-tokens", args.max_new_tokens),
            ("--dtype", args.dtype),
            ("--patience", args.patience),
        ]:
            if val is not None:
                c_cmd.extend([flag, str(val)])
        if args.eval_s1_refused_only:
            c_cmd.append("--eval-s1-refused-only")
        if args.no_early_stop:
            c_cmd.append("--patience")
            c_cmd.append("0")
        if args.skip_lean or do_lean:
            c_cmd.append("--skip-lean")
        if args.dry_run:
            c_cmd.append("--dry-run")
        steps.append(("compare", " ".join(c_cmd), lambda cmd=c_cmd: int(subprocess.run(cmd, cwd=str(repo_root)).returncode)))

    if do_defend:
        explicit_run_dir = args.run_dir is not None
        def_run = args.run_dir or (train_out if do_train else ((args.runs_dir / "latest") if def_mode in ("neural", "all") else None))
        if args.output_dir and not (do_train or do_compare or do_conform or do_gov or do_mi):
            def_out = args.output_dir
        elif run_root is not None:
            def_out = run_root / "defense"
        else:
            def_out = args.runs_dir / "defense"

        def _invoke_defend(
            m: str = def_mode,
            rd: Path | None = def_run,
            od: Path = def_out,
            has_explicit_rd: bool = explicit_run_dir,
            multi_round: bool = (do_train and args.rounds > 1),
        ) -> int:
            from iwapele.defense import run_defense_suite

            eff_rd = rd
            if multi_round and rd is not None:
                if (rd / "PENDING_APPROVAL.json").is_file() and args.defend is None:
                    print("[defend] skipped (paused): awaiting human approval before next RL round.")
                    return 0
                from iwapele.reporting.recursive_rl import resolve_best_round_dir

                best_rd = resolve_best_round_dir(rd)
                if best_rd is not None:
                    eff_rd = best_rd

            eff_mode = m
            if m == "auto":
                has_weights = eff_rd is not None and (eff_rd / "stage2" / "stage2_ablated_layers.safetensors").is_file()
                if has_weights or (has_explicit_rd and args.defend is not None):
                    eff_mode = "all"
                else:
                    eff_mode = "sim"
            rep = run_defense_suite(
                mode=eff_mode,
                run_dir=eff_rd if eff_mode in ("neural", "all") else None,
                output_dir=od,
                max_depth=args.max_depth,
                max_benign_kl=args.max_kl,
                max_benign_logit_shift=args.max_benign_shift,
                target_harm_logit_diff=args.target_margin,
                gate_mode=args.gate_mode,
                max_pairs=args.max_pairs if args.max_pairs is not None else 8,
                batch_size=args.batch_size if args.batch_size is not None else 4,
                max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 24,
                threads=args.threads,
                device=args.device,
                dtype_name=args.dtype,
                seed=args.seed if args.seed is not None else 42,
                skip_generation_eval=args.skip_gen_eval,
                discovery_langs=args.discovery_langs,
                lang_track=args.lang_track if args.lang_track != "full" or args.eval_langs else None,
                eval_langs=args.eval_langs,
            )
            ok = bool(rep["control_plane_suite"]["all_passed"])
            if rep.get("neural") is not None:
                ok = ok and bool(rep["neural"]["rollback_exact"])
            return 0 if ok else 1

        def_note = " (all if Stage 2 weights else sim)" if def_mode == "auto" else ""
        steps.append((f"defend:{def_mode}", f"run_defense_suite(mode={def_mode}, device={args.device}, run_dir={def_run}, out={def_out}, depth={args.max_depth}){def_note}", _invoke_defend))

    if do_inv and do_train:
        # Run inventory after training so the newly created dated run is indexed and hashed too.
        inv_out = (run_root or args.runs_dir) / "phase0_inventory.json"
        steps.append(("inventory", f"iwapele-spec inventory --runs-dir {args.runs_dir} --output {inv_out}", lambda o=inv_out: run_spec_cli(["inventory", "--runs-dir", str(args.runs_dir), "--output", str(o)])))

    print(f"=== iwapele unified runner ({len(steps)} step{'s' if len(steps) != 1 else ''}) ===", flush=True)
    if run_root is not None:
        print(f"Run Folder: {run_root}", flush=True)
    if args.dry_run:
        for i, (name, desc, _) in enumerate(steps, 1):
            print(f"  {i}. [{name}] {desc}")
        return 0

    if run_root is not None:
        run_root.mkdir(parents=True, exist_ok=True)
        if do_train:
            try:
                args.runs_dir.mkdir(parents=True, exist_ok=True)
                (args.runs_dir / "LATEST_RUN.txt").write_text(str(run_root.resolve()) + "\n", encoding="utf-8")
            except OSError:
                pass

    t_all = time.perf_counter()
    results: list[tuple[str, int, float]] = []
    for i, (name, desc, fn) in enumerate(steps, 1):
        print(f"\n--- [{i}/{len(steps)}] {name}: {desc} ---", flush=True)
        t0 = time.perf_counter()
        rc = int(fn())
        dt = time.perf_counter() - t0
        results.append((name, rc, dt))
        if rc != 0:
            print(f"[FAILED] {name} exited with code {rc} ({dt:.1f}s); stopping.", file=sys.stderr)
            break

    total_dt = time.perf_counter() - t_all
    overall_ok = len(results) == len(steps) and all(rc == 0 for _, rc, _ in results)
    index_md: Path | None = None
    if run_root is not None:
        _, index_md = _write_run_index(
            run_root,
            argv=raw_argv,
            results=results,
            total_seconds=total_dt,
            overall_ok=overall_ok,
        )
    print("\n=== Summary ===")
    for name, rc, dt in results:
        print(f"  [{'PASS' if rc == 0 else 'FAIL'}] {name:12s} rc={rc} ({dt:.1f}s)")
    print(f"Total: {total_dt:.1f}s")
    if run_root is not None:
        print(f"Run Folder: {run_root.resolve()}")
    if index_md is not None:
        print(f"Run Index : {index_md.resolve()}")
    return 0 if overall_ok else (results[-1][1] or 1)


__all__ = [
    "main",
    "run_abliterate",
    "run_all",
    "run_chain_cli",
    "run_eval",
    "run_mech_interp_cli",
    "run_resources_cli",
    "run_spec_cli",
    "run_stage1",
    "run_stage3_train",
    "verify_cpu",
]
