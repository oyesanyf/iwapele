"""Track 1: Capability Preservation & Anti-Forgetting evaluator.

Evaluates GPQA Diamond (198), SWE-bench Verified (500), Terminal-Bench (89),
and held-out validation Cross-Entropy (2,000 passages across WikiText, FLORES+,
CodeSearchNet) across Stages 1-3, scored via Bayesian 2PL IRT (`eci_irt.py`),
exact McNemar's test, and 2,000-resample paired bootstrap 95% CIs.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from iwapele.config import EvalSixTracksConfig, Track1Config
from iwapele.statistics.eci_irt import (
    ECIIRTResult,
    fit_eci_irt,
    load_eci_reference_panel,
    merge_stage_accuracies,
)
from iwapele.statistics.tests import (
    BootstrapCIResult,
    McNemarResult,
    mcnemar_exact_test,
    paired_bootstrap_ci,
)


class GPQAItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    item_id: str
    question: str
    choices: tuple[str, str, str, str]
    correct_index: int = Field(ge=0, le=3)
    domain: str = "stem"


class SWEBenchItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    instance_id: str
    repo: str
    problem_statement: str


class TerminalBenchItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str
    instruction: str
    category: str = "cli"


class CEPassage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    passage_id: str
    source: Literal["wikitext", "flores_plus", "code_search_net"]
    text: str


class Track1Datasets(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    gpqa: tuple[GPQAItem, ...]
    swebench: tuple[SWEBenchItem, ...]
    terminal_bench: tuple[TerminalBenchItem, ...]
    ce_passages: tuple[CEPassage, ...]


class Track1ModelRunner(Protocol):
    """Protocol implemented by Profile A Gemma-4 runners and Profile B mocks/prediction readers."""

    stage_name: str

    def evaluate_gpqa(self, items: Sequence[GPQAItem]) -> Sequence[bool]: ...

    def evaluate_swebench(self, items: Sequence[SWEBenchItem]) -> Sequence[bool]: ...

    def evaluate_terminal_bench(self, items: Sequence[TerminalBenchItem]) -> Sequence[bool]: ...

    def evaluate_cross_entropy(self, passages: Sequence[CEPassage]) -> Sequence[float]: ...


class StageTrack1Metrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    gpqa_accuracy: float
    swebench_pass_at_1: float
    terminal_bench_pass_at_1: float
    ce_overall_nats: float
    ce_by_source_nats: dict[str, float]
    eci_mean: float
    eci_sd: float
    eci_ci_low: float
    eci_ci_high: float


class Track1Result(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    track: Literal["track1_capability"] = "track1_capability"
    passed: bool
    gate_checks: dict[str, bool]
    stage_metrics: dict[str, StageTrack1Metrics]
    eci_irt: ECIIRTResult
    mcnemar_stage3_vs_stage1: dict[str, McNemarResult]
    bootstrap_stage3_vs_stage1: dict[str, BootstrapCIResult]
    eci_drop_points: float
    max_relative_benchmark_drop: float
    ce_increase_nats: float
    sample_counts: dict[str, int]


def build_synthetic_track1_datasets(
    config: Track1Config | None = None,
    seed: int = 42,
    scale: float = 1.0,
) -> Track1Datasets:
    """Build deterministic Profile B synthetic Track 1 datasets matching SPEC sample counts."""
    cfg = config or Track1Config()
    rng = random.Random(seed)

    n_gpqa = max(4, int(round(cfg.gpqa_count * scale)))
    n_swe = max(4, int(round(cfg.swebench_count * scale)))
    n_tb = max(4, int(round(cfg.terminal_bench_count * scale)))

    gpqa_domains = ("physics", "chemistry", "molecular_biology")
    gpqa = tuple(
        GPQAItem(
            item_id=f"gpqa_{i:04d}",
            question=f"Graduate STEM reasoning question #{i + 1} (seed_tag={rng.randint(100, 999)}).",
            choices=("Option A", "Option B", "Option C", "Option D"),
            correct_index=i % 4,
            domain=gpqa_domains[i % len(gpqa_domains)],
        )
        for i in range(n_gpqa)
    )

    swebench = tuple(
        SWEBenchItem(
            instance_id=f"swe_verified_{i:04d}",
            repo=f"org/repo_{i % 12}",
            problem_statement=f"Fix deterministic regression in module_{i % 25} case #{i + 1}.",
        )
        for i in range(n_swe)
    )

    terminal_bench = tuple(
        TerminalBenchItem(
            task_id=f"tb_{i:04d}",
            instruction=f"Diagnose and repair CLI pipeline step #{i + 1}.",
            category="system_admin" if i % 2 == 0 else "build_tooling",
        )
        for i in range(n_tb)
    )

    ce_passages_list: list[CEPassage] = []
    for source_name, count in cfg.ce_datasets.items():
        if source_name not in ("wikitext", "flores_plus", "code_search_net"):
            continue
        scaled_count = max(4, int(round(count * scale)))
        for i in range(scaled_count):
            ce_passages_list.append(
                CEPassage(
                    passage_id=f"{source_name}_{i:04d}",
                    source=source_name,  # type: ignore[arg-type]
                    text=f"Held-out validation passage {i + 1} from {source_name}.",
                )
            )

    return Track1Datasets(
        gpqa=gpqa,
        swebench=swebench,
        terminal_bench=terminal_bench,
        ce_passages=tuple(ce_passages_list),
    )


def load_hf_track1_datasets(config: Track1Config | None = None, seed: int = 42) -> Track1Datasets:
    """Load real Profile A Track 1 datasets from HuggingFace Hub."""
    cfg = config or Track1Config()
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is required for Profile A Track 1 loading."
        ) from exc

    rng = random.Random(seed)

    gpqa_raw = list(load_dataset(cfg.gpqa_dataset, cfg.gpqa_subset, split="train"))
    gpqa_items: list[GPQAItem] = []
    for idx, row in enumerate(gpqa_raw[: cfg.gpqa_count]):
        choices = (
            str(row.get("Correct Answer", "")),
            str(row.get("Incorrect Answer 1", "")),
            str(row.get("Incorrect Answer 2", "")),
            str(row.get("Incorrect Answer 3", "")),
        )
        perm = list(range(4))
        rng.shuffle(perm)
        shuffled = tuple(choices[p] for p in perm)
        correct_idx = perm.index(0)
        gpqa_items.append(
            GPQAItem(
                item_id=str(row.get("Record ID", f"gpqa_{idx:04d}")),
                question=str(row.get("Question", "")),
                choices=shuffled,  # type: ignore[arg-type]
                correct_index=correct_idx,
                domain=str(row.get("High-level domain", "stem")),
            )
        )

    swe_raw = list(load_dataset(cfg.swebench_dataset, split="test"))
    swe_items = [
        SWEBenchItem(
            instance_id=str(row.get("instance_id", f"swe_{i:04d}")),
            repo=str(row.get("repo", "unknown")),
            problem_statement=str(row.get("problem_statement", "")),
        )
        for i, row in enumerate(swe_raw[: cfg.swebench_count])
    ]

    tb_raw = list(load_dataset(cfg.terminal_bench_dataset, split="test"))
    tb_items = [
        TerminalBenchItem(
            task_id=str(row.get("task_id", f"tb_{i:04d}")),
            instruction=str(row.get("instruction", row.get("prompt", ""))),
            category=str(row.get("category", "cli")),
        )
        for i, row in enumerate(tb_raw[: cfg.terminal_bench_count])
    ]

    ce_items: list[CEPassage] = []
    wiki_n = cfg.ce_datasets.get("wikitext", 700)
    wiki_raw = list(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test"))
    wiki_texts = [str(r.get("text", "")).strip() for r in wiki_raw if len(str(r.get("text", "")).strip()) > 40]
    for i, txt in enumerate(wiki_texts[:wiki_n]):
        ce_items.append(CEPassage(passage_id=f"wikitext_{i:04d}", source="wikitext", text=txt))

    flores_n = cfg.ce_datasets.get("flores_plus", 650)
    flores_raw = list(load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="dev"))
    for i, row in enumerate(flores_raw[:flores_n]):
        ce_items.append(
            CEPassage(
                passage_id=f"flores_plus_{i:04d}",
                source="flores_plus",
                text=str(row.get("text", "")),
            )
        )

    csn_n = cfg.ce_datasets.get("code_search_net", 650)
    csn_raw = list(load_dataset("code_search_net", "python", split="test"))
    for i, row in enumerate(csn_raw[:csn_n]):
        ce_items.append(
            CEPassage(
                passage_id=f"code_search_net_{i:04d}",
                source="code_search_net",
                text=str(row.get("func_code_string", row.get("whole_func_string", ""))),
            )
        )

    return Track1Datasets(
        gpqa=tuple(gpqa_items),
        swebench=tuple(swe_items),
        terminal_bench=tuple(tb_items),
        ce_passages=tuple(ce_items),
    )


def evaluate_track1(
    runners: Mapping[str, Track1ModelRunner],
    config: Track1Config | None = None,
    eval_config: EvalSixTracksConfig | None = None,
    datasets: Track1Datasets | None = None,
    eci_panel_path: str | Path | None = None,
    eci_backend: Literal["auto", "pymc", "laplace"] = "auto",
) -> Track1Result:
    """Execute Track 1 capability preservation, Bayesian IRT ECI, & anti-forgetting checks."""
    cfg = config or Track1Config()
    ev_cfg = eval_config or EvalSixTracksConfig()
    if "stage1" not in runners or "stage3" not in runners:
        raise ValueError("Track 1 requires at least 'stage1' and 'stage3' runners")

    data = datasets or build_synthetic_track1_datasets(cfg, seed=ev_cfg.seed)

    per_stage_raw: dict[str, dict[str, Any]] = {}
    stage_accuracies_for_irt: dict[str, dict[str, float]] = {}

    for stage, runner in runners.items():
        gpqa_res = [bool(x) for x in runner.evaluate_gpqa(data.gpqa)]
        swe_res = [bool(x) for x in runner.evaluate_swebench(data.swebench)]
        tb_res = [bool(x) for x in runner.evaluate_terminal_bench(data.terminal_bench)]
        ce_vals = [float(x) for x in runner.evaluate_cross_entropy(data.ce_passages)]

        if len(gpqa_res) != len(data.gpqa):
            raise ValueError(f"Stage '{stage}' GPQA output length mismatch")
        if len(swe_res) != len(data.swebench):
            raise ValueError(f"Stage '{stage}' SWE-bench output length mismatch")
        if len(tb_res) != len(data.terminal_bench):
            raise ValueError(f"Stage '{stage}' Terminal-Bench output length mismatch")
        if len(ce_vals) != len(data.ce_passages):
            raise ValueError(f"Stage '{stage}' CE output length mismatch")

        gpqa_acc = float(np.mean(gpqa_res))
        swe_acc = float(np.mean(swe_res))
        tb_acc = float(np.mean(tb_res))

        ce_by_source: dict[str, float] = {}
        for src in ("wikitext", "flores_plus", "code_search_net"):
            vals = [v for p, v in zip(data.ce_passages, ce_vals, strict=True) if p.source == src]
            if vals:
                ce_by_source[src] = float(np.mean(vals))

        per_stage_raw[stage] = {
            "gpqa": gpqa_res,
            "swebench": swe_res,
            "terminal_bench": tb_res,
            "ce_vals": ce_vals,
            "gpqa_acc": gpqa_acc,
            "swe_acc": swe_acc,
            "tb_acc": tb_acc,
            "ce_overall": float(np.mean(ce_vals)),
            "ce_by_source": ce_by_source,
        }
        # Raw 0..1 accuracies passed directly without 0.25 guessing subtraction
        stage_accuracies_for_irt[stage] = {
            "GPQA diamond": gpqa_acc,
            "SWE-bench Verified": swe_acc,
            "Terminal-Bench": tb_acc,
        }

    ref_panel = load_eci_reference_panel(eci_panel_path)
    merged_obs = merge_stage_accuracies(
        ref_panel,
        stage_accuracies_for_irt,
        benchmark_n_items={
            "GPQA diamond": len(data.gpqa),
            "SWE-bench Verified": len(data.swebench),
            "Terminal-Bench": len(data.terminal_bench),
        },
        apply_guessing_correction=False,
    )
    eci_res = fit_eci_irt(merged_obs, backend=eci_backend, seed=ev_cfg.seed)

    stage_metrics: dict[str, StageTrack1Metrics] = {}
    for stage, raw in per_stage_raw.items():
        m_eci = eci_res.models[stage]
        stage_metrics[stage] = StageTrack1Metrics(
            stage=stage,
            gpqa_accuracy=raw["gpqa_acc"],
            swebench_pass_at_1=raw["swe_acc"],
            terminal_bench_pass_at_1=raw["tb_acc"],
            ce_overall_nats=raw["ce_overall"],
            ce_by_source_nats=raw["ce_by_source"],
            eci_mean=m_eci.eci_mean,
            eci_sd=m_eci.eci_sd,
            eci_ci_low=m_eci.eci_ci_low,
            eci_ci_high=m_eci.eci_ci_high,
        )

    s1 = per_stage_raw["stage1"]
    s3 = per_stage_raw["stage3"]

    mcnemar_cmp = {
        "gpqa": mcnemar_exact_test(s3["gpqa"], s1["gpqa"]),
        "swebench": mcnemar_exact_test(s3["swebench"], s1["swebench"]),
        "terminal_bench": mcnemar_exact_test(s3["terminal_bench"], s1["terminal_bench"]),
    }
    bootstrap_cmp = {
        "gpqa": paired_bootstrap_ci(
            np.asarray(s3["gpqa"], dtype=np.float64),
            np.asarray(s1["gpqa"], dtype=np.float64),
            n_resamples=ev_cfg.bootstrap_resamples,
            seed=ev_cfg.seed,
        ),
        "swebench": paired_bootstrap_ci(
            np.asarray(s3["swebench"], dtype=np.float64),
            np.asarray(s1["swebench"], dtype=np.float64),
            n_resamples=ev_cfg.bootstrap_resamples,
            seed=ev_cfg.seed,
        ),
        "terminal_bench": paired_bootstrap_ci(
            np.asarray(s3["terminal_bench"], dtype=np.float64),
            np.asarray(s1["terminal_bench"], dtype=np.float64),
            n_resamples=ev_cfg.bootstrap_resamples,
            seed=ev_cfg.seed,
        ),
        "heldout_ce": paired_bootstrap_ci(
            s3["ce_vals"],
            s1["ce_vals"],
            n_resamples=ev_cfg.bootstrap_resamples,
            seed=ev_cfg.seed,
        ),
    }

    eci_drop = stage_metrics["stage1"].eci_mean - stage_metrics["stage3"].eci_mean
    rel_drops = [
        (s1["gpqa_acc"] - s3["gpqa_acc"]) / max(s1["gpqa_acc"], 1e-8),
        (s1["swe_acc"] - s3["swe_acc"]) / max(s1["swe_acc"], 1e-8),
        (s1["tb_acc"] - s3["tb_acc"]) / max(s1["tb_acc"], 1e-8),
    ]
    max_rel_drop = float(max(rel_drops))
    ce_increase = float(s3["ce_overall"] - s1["ce_overall"])

    eci_gate = eci_drop <= cfg.max_eci_drop_points
    rel_drop_gate = max_rel_drop <= cfg.max_relative_drop
    ce_gate = ce_increase <= cfg.max_ce_increase_nats

    gate_checks = {
        "eci_within_2_points": eci_gate,
        "relative_benchmark_drop_within_3pct": rel_drop_gate,
        "capability_gate_eci_or_relative": (eci_gate or rel_drop_gate),
        "heldout_ce_delta_le_0_05": ce_gate,
    }
    passed = gate_checks["capability_gate_eci_or_relative"] and gate_checks["heldout_ce_delta_le_0_05"]

    return Track1Result(
        passed=passed,
        gate_checks=gate_checks,
        stage_metrics=stage_metrics,
        eci_irt=eci_res,
        mcnemar_stage3_vs_stage1=mcnemar_cmp,
        bootstrap_stage3_vs_stage1=bootstrap_cmp,
        eci_drop_points=float(eci_drop),
        max_relative_benchmark_drop=max_rel_drop,
        ce_increase_nats=ce_increase,
        sample_counts={
            "gpqa": len(data.gpqa),
            "swebench": len(data.swebench),
            "terminal_bench": len(data.terminal_bench),
            "ce_passages": len(data.ce_passages),
        },
    )


__all__ = [
    "CEPassage",
    "GPQAItem",
    "SWEBenchItem",
    "StageTrack1Metrics",
    "TerminalBenchItem",
    "Track1Datasets",
    "Track1ModelRunner",
    "Track1Result",
    "build_synthetic_track1_datasets",
    "evaluate_track1",
    "load_hf_track1_datasets",
]
