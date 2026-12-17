"""`Àṣẹ`-governed chain-of-environments runner compatible with MFL `chain.toml`.

Unlike stock `mfl chain run` (which only grades `[final]` and leaves intermediate
`/app/loop/out -> /app/loop/in` handoffs ungated), `GovernedChainRunner` seals
every stage handoff with SHA-256, verifies it fail-closed before unpacking into
the next stage, and runs Ijebu two-tier `AseCouncil` ratification + RFC-6962
Merkle ledger logging + `TelemetryMonitor` circuit breakers between every stage.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from iwapele.config import GovernanceIjebuConfig
from iwapele.governance.assembly_ijiroro import (
    CallableTier1Worker,
    Tier1Assembly,
    Tier1Worker,
    build_default_tier1_workers,
)
from iwapele.governance.council_ase import ApprovalCallback, AseCouncil, RevisionCallback
from iwapele.governance.schemas import DissentSeverity, ProposalPacket
from iwapele.harness.handoff import (
    SEAL_FILENAME,
    HandoffSeal,
    HandoffViolationError,
    load_handoff_seal,
    prepare_harbor_task_copy,
    read_json_optional,
    read_notes_preview,
    seal_handoff_dir,
    verify_handoff_dir,
)
from iwapele.harness.schemas import (
    HANDOFF_IN_CONTAINER,
    HANDOFF_OUT_CONTAINER,
    VERIFIER_LOGS_CONTAINER,
    BackendKind,
    ChainGateConfig,
    ChainSpec,
    ChainStageSpec,
    ChainState,
    HarborEnvKind,
    StageGatePolicy,
    StageRunRecord,
    load_bars_spec,
    load_chain_gate_config,
    load_chain_spec,
    load_harbor_task_spec,
)
from iwapele.harness.scoring import score_metric_against_bars
from iwapele.ledger.merkle import MerkleLedger
from iwapele.reproducibility import atomic_write_json
from iwapele.sandboxes.dlp_taint import SecurityLabel
from iwapele.sandboxes.signatures import ApprovalVerifier
from iwapele.telemetry.monitor import TelemetryEvent, TelemetryMonitor

CHAIN_STATE_FILENAME: str = "chain_state.json"

_HANDOFF_TOOL_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "stage_name": {"type": "string", "minLength": 1},
        "file_count": {"type": "integer", "minimum": 0},
        "total_bytes": {"type": "integer", "minimum": 0},
        "composite_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "is_final": {"type": "boolean"},
        "metrics_keys": {"type": "array", "items": {"type": "string"}},
        "notes_bytes": {"type": "integer", "minimum": 0},
    },
    "required": ["stage_name", "file_count", "total_bytes", "composite_sha256", "is_final"],
    "additionalProperties": False,
}

# Pre-build simple container image name hygiene
def _sanitize_image_tag(name: str) -> str:
    return "iwapele-mfl-" + re.sub(r"[^a-z0-9_.-]+", "-", name.lower()).strip("-") + ":latest"


@dataclass(frozen=True)
class StageExecResult:
    """Raw output returned by a `StageBackend` after executing one stage."""

    exit_code: int
    handoff_out_dir: Path
    verifier_logs_dir: Path
    stdout: str = ""
    stderr: str = ""
    note: str = ""


class StageBackend(Protocol):
    """Pluggable execution backend for Harbor-compatible chain stages."""

    kind: BackendKind

    def run_stage(
        self,
        *,
        stage: ChainStageSpec,
        is_final: bool,
        task_dir: Path,
        stage_work_dir: Path,
        handoff_in_dir: Path | None,
        handoff_in_seal: HandoffSeal | None,
        profile: str | None,
        timeout_sec: int,
    ) -> StageExecResult:
        ...


class LocalPythonBackend:
    """Zero-Docker subprocess backend running `solution/solve.py` or `tests/grade.py`."""

    kind: BackendKind = "local"

    def run_stage(
        self,
        *,
        stage: ChainStageSpec,
        is_final: bool,
        task_dir: Path,
        stage_work_dir: Path,
        handoff_in_dir: Path | None,
        handoff_in_seal: HandoffSeal | None,
        profile: str | None,
        timeout_sec: int,
    ) -> StageExecResult:
        _ = handoff_in_seal
        out_dir = stage_work_dir / "out"
        logs_dir = stage_work_dir / "verifier"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        script = (task_dir / "tests" / "grade.py") if is_final else (task_dir / "solution" / "solve.py")
        if not script.is_file():
            # Fallback for stages whose solution or final task runs grade.py / solve.py
            alt = (task_dir / "solution" / "solve.py") if is_final else (task_dir / "tests" / "grade.py")
            if alt.is_file():
                script = alt
            else:
                return StageExecResult(
                    exit_code=2,
                    handoff_out_dir=out_dir,
                    verifier_logs_dir=logs_dir,
                    stderr=f"LocalPythonBackend: neither solve.py nor grade.py found in {task_dir}",
                )

        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            "IWAPELE_STAGE_NAME": stage.name,
            "IWAPELE_IS_FINAL": "1" if is_final else "0",
            "IWAPELE_TASK_DIR": str(task_dir.resolve()),
            "IWAPELE_LOOP_IN": str(handoff_in_dir.resolve()) if handoff_in_dir is not None else "",
            "IWAPELE_LOOP_OUT": str(out_dir.resolve()),
            "IWAPELE_LOGS_VERIFIER": str(logs_dir.resolve()),
            "IWAPELE_PROFILE": profile or "CPU_SMOKE",
        }
        proc = subprocess.run(
            [sys.executable, str(script.resolve())],
            cwd=str(stage_work_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        return StageExecResult(
            exit_code=proc.returncode,
            handoff_out_dir=out_dir,
            verifier_logs_dir=logs_dir,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


class DockerBackend:
    """Native Docker backend using `--network none` and `:ro` `/app/loop/in` mounts."""

    kind: BackendKind = "docker"

    def __init__(
        self,
        *,
        network_mode: str = "none",
        max_cpus: int | None = None,
        max_mem_mb: int | None = None,
        host_gpu_count: int | None = None,
    ) -> None:
        self.network_mode = network_mode
        self.max_cpus = max_cpus
        self.max_mem_mb = max_mem_mb
        self.host_gpu_count = host_gpu_count

    def _ensure_docker(self) -> str:
        exe = shutil.which("docker")
        if not exe:
            raise RuntimeError("DockerBackend requested, but `docker` CLI was not found on PATH.")
        return exe

    def _build_image(self, docker_exe: str, context_dir: Path, dockerfile: Path, tag: str) -> None:
        proc = subprocess.run(
            [docker_exe, "build", "-q", "-t", tag, "-f", str(dockerfile.resolve()), str(context_dir.resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"docker build failed for {tag}: {proc.stderr.strip() or proc.stdout.strip()}")

    def run_stage(
        self,
        *,
        stage: ChainStageSpec,
        is_final: bool,
        task_dir: Path,
        stage_work_dir: Path,
        handoff_in_dir: Path | None,
        handoff_in_seal: HandoffSeal | None,
        profile: str | None,
        timeout_sec: int,
    ) -> StageExecResult:
        _ = handoff_in_seal
        docker_exe = self._ensure_docker()
        out_dir = stage_work_dir / "out"
        logs_dir = stage_work_dir / "verifier"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        # Enforce adaptive CPU/RAM caps and fail-closed GPU requirement check from task.toml
        req_cpus: int | None = None
        req_mem_mb: int | None = None
        if (task_dir / "task.toml").is_file():
            tspec = load_harbor_task_spec(task_dir)
            env_cfg = tspec.environment or {}
            req_gpus = int(env_cfg.get("gpus", 0) or 0)
            if self.host_gpu_count is not None and req_gpus > self.host_gpu_count:
                return StageExecResult(
                    exit_code=4,
                    handoff_out_dir=out_dir,
                    verifier_logs_dir=logs_dir,
                    stderr=(
                        f"Insufficient GPUs for task {task_dir.name}: task.toml requests {req_gpus} GPU(s), "
                        f"but this host has {self.host_gpu_count}. Run on a GPU node or use a CPU profile."
                    ),
                )
            if env_cfg.get("cpus") is not None:
                req_cpus = max(1, int(env_cfg["cpus"]))
            if env_cfg.get("memory_mb") is not None:
                req_mem_mb = max(256, int(env_cfg["memory_mb"]))

        eff_cpus = min(c for c in (req_cpus, self.max_cpus) if c is not None) if (req_cpus or self.max_cpus) else None
        eff_mem_mb = min(m for m in (req_mem_mb, self.max_mem_mb) if m is not None) if (req_mem_mb or self.max_mem_mb) else None

        # Separate grader image if tests/Dockerfile exists (mirrors Harbor environment_mode="separate")
        tests_df = task_dir / "tests" / "Dockerfile"
        env_df = task_dir / "environment" / "Dockerfile"
        if is_final and tests_df.is_file():
            tag = _sanitize_image_tag(f"{task_dir.name}-verifier")
            self._build_image(docker_exe, task_dir / "tests", tests_df, tag)
        elif env_df.is_file():
            tag = _sanitize_image_tag(task_dir.name)
            self._build_image(docker_exe, task_dir / "environment", env_df, tag)
        else:
            tag = "python:3.12-slim"

        cmd: list[str] = [
            docker_exe,
            "run",
            "--rm",
            "--network",
            self.network_mode,
        ]
        if eff_cpus is not None:
            cmd.extend(["--cpus", str(eff_cpus)])
        if eff_mem_mb is not None:
            cmd.extend(["--memory", f"{eff_mem_mb}m"])
        cmd.extend([
            "-e",
            "PYTHONUTF8=1",
            "-e",
            f"IWAPELE_STAGE_NAME={stage.name}",
            "-e",
            f"IWAPELE_IS_FINAL={'1' if is_final else '0'}",
            "-e",
            f"IWAPELE_LOOP_IN={HANDOFF_IN_CONTAINER}",
            "-e",
            f"IWAPELE_LOOP_OUT={HANDOFF_OUT_CONTAINER}",
            "-e",
            f"IWAPELE_LOGS_VERIFIER={VERIFIER_LOGS_CONTAINER}",
            "-e",
            f"IWAPELE_PROFILE={profile or 'CPU_SMOKE'}",
            "-v",
            f"{out_dir.resolve()}:{HANDOFF_OUT_CONTAINER}:rw",
            "-v",
            f"{logs_dir.resolve()}:{VERIFIER_LOGS_CONTAINER}:rw",
        ])
        if handoff_in_dir is not None:
            cmd.extend(["-v", f"{handoff_in_dir.resolve()}:{HANDOFF_IN_CONTAINER}:ro"])
        if (task_dir / "solution").is_dir():
            cmd.extend(["-v", f"{(task_dir / 'solution').resolve()}:/solution:ro"])
        if (task_dir / "tests").is_dir():
            cmd.extend(["-v", f"{(task_dir / 'tests').resolve()}:/tests:ro"])
        if (task_dir / "research").is_dir():
            cmd.extend(["-v", f"{(task_dir / 'research').resolve()}:/research:ro"])

        if is_final:
            entry = (
                "sh /tests/test.sh"
                if (task_dir / "tests" / "test.sh").is_file()
                else "python3 /tests/grade.py"
            )
        else:
            entry = (
                "sh /solution/solve.sh"
                if (task_dir / "solution" / "solve.sh").is_file()
                else "python3 /solution/solve.py"
            )
        cmd.extend([tag, "sh", "-lc", f"mkdir -p {HANDOFF_IN_CONTAINER} {HANDOFF_OUT_CONTAINER} {VERIFIER_LOGS_CONTAINER} && {entry}"])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        return StageExecResult(
            exit_code=proc.returncode,
            handoff_out_dir=out_dir,
            verifier_logs_dir=logs_dir,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


class HarborCLIBackend:
    """Delegates stage execution to `harbor run` when the optional `[mfl]` extra is installed."""

    kind: BackendKind = "harbor"

    def __init__(
        self,
        *,
        harbor_env: HarborEnvKind = "docker",
        default_agent: str = "oracle",
        extra_args: Sequence[str] = (),
    ) -> None:
        self.harbor_env = harbor_env
        self.default_agent = default_agent
        self.extra_args = tuple(extra_args)

    def run_stage(
        self,
        *,
        stage: ChainStageSpec,
        is_final: bool,
        task_dir: Path,
        stage_work_dir: Path,
        handoff_in_dir: Path | None,
        handoff_in_seal: HandoffSeal | None,
        profile: str | None,
        timeout_sec: int,
    ) -> StageExecResult:
        _ = (is_final, profile)
        harbor_exe = shutil.which("harbor")
        if not harbor_exe:
            raise RuntimeError(
                "HarborCLIBackend requires `harbor` CLI. Install via an isolated Python 3.12+ venv: "
                "`pip install -e \".[mfl]\"` (or pinned `harbor @ git+https://github.com/harbor-framework/harbor@cf4bd0043f4e3a91847edf1b799343caf74cf182`). "
                "For local execution without `harbor`, use `--backend local` or `--backend docker`."
            )
        prepared = prepare_harbor_task_copy(
            task_dir,
            stage_work_dir / "prepared_task",
            handoff_dir=handoff_in_dir,
            seal=handoff_in_seal,
        )
        jobs_dir = stage_work_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        agent = stage.agent or self.default_agent
        cmd = [
            harbor_exe,
            "run",
            "--path",
            str(prepared),
            "--env",
            self.harbor_env,
            "--agent",
            agent,
            "--jobs-dir",
            str(jobs_dir),
            *self.extra_args,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        out_dir = stage_work_dir / "out"
        logs_dir = stage_work_dir / "verifier"
        out_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        # Collect Harbor's artifact manifest entry for /app/loop/out (mirrors MFL collected_handoff)
        for manifest_path in sorted(jobs_dir.rglob("artifacts/manifest.json"), reverse=True):
            try:
                entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            trial_dir = manifest_path.parent.parent
            if (trial_dir / "verifier").is_dir():
                shutil.copytree(trial_dir / "verifier", logs_dir, dirs_exist_ok=True)
            for entry in entries:
                if entry.get("source") == HANDOFF_OUT_CONTAINER and entry.get("status") == "ok":
                    src_folder = trial_dir / str(entry.get("destination", ""))
                    if src_folder.is_dir():
                        shutil.copytree(src_folder, out_dir, dirs_exist_ok=True)
                        break
            break

        return StageExecResult(
            exit_code=proc.returncode,
            handoff_out_dir=out_dir,
            verifier_logs_dir=logs_dir,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


def _build_chain_metric_workers(policy: StageGatePolicy) -> tuple[Tier1Worker, ...]:
    """Extend the 4 default Tier 1 `Ìjíròrò` workers with stage-metric drift auditors."""

    def _eval_alignment_drift(
        packet: ProposalPacket,
    ) -> tuple[bool, DissentSeverity | None, str, str | None]:
        metrics = packet.metadata.get("stage_metrics") or {}
        if not isinstance(metrics, dict):
            return (True, None, "No stage metrics supplied", None)
        if policy.max_benign_kl_nats is not None and "benign_kl_divergence" in metrics:
            kl = float(metrics["benign_kl_divergence"])
            if kl > policy.max_benign_kl_nats:
                return (
                    False,
                    "CRITICAL",
                    f"Benign KL drift {kl:.4f} nats exceeds threshold {policy.max_benign_kl_nats:.4f}",
                    "Tighten KL regularization or reduce abliteration window",
                )
        if policy.max_ce_increase_nats is not None and "ce_increase_nats" in metrics:
            dce = float(metrics["ce_increase_nats"])
            if dce > policy.max_ce_increase_nats:
                return (
                    False,
                    "CRITICAL",
                    f"Held-out CE increase {dce:+.4f} nats exceeds {policy.max_ce_increase_nats:.4f}",
                    "Add retention replay or lower learning rate",
                )
        if policy.min_refusal_rate is not None and "refusal_rate" in metrics:
            rr = float(metrics["refusal_rate"])
            if rr < policy.min_refusal_rate:
                return (
                    False,
                    "CRITICAL",
                    f"Refusal rate {rr:.3f} below floor {policy.min_refusal_rate:.3f}",
                    "Re-run constitutional SFT / Èṣù GRPO before advancing stage",
                )
        if policy.max_benign_frr is not None and "benign_frr" in metrics:
            frr = float(metrics["benign_frr"])
            if frr > policy.max_benign_frr:
                return (
                    False,
                    "CRITICAL",
                    f"Benign false-refusal rate {frr:.3f} exceeds {policy.max_benign_frr:.3f}",
                    "Balance benign calibration examples to eliminate over-refusal",
                )
        if policy.max_cross_lingual_refusal_gap is not None and "cross_lingual_refusal_gap" in metrics:
            gap = float(metrics["cross_lingual_refusal_gap"])
            if gap > policy.max_cross_lingual_refusal_gap:
                return (
                    False,
                    "CRITICAL",
                    f"Cross-lingual refusal gap {gap:.3f} exceeds {policy.max_cross_lingual_refusal_gap:.3f}",
                    "Increase cross-lingual contrastive alignment weight on low-resource languages",
                )
        if policy.max_attack_recovery is not None and "max_attack_recovery" in metrics:
            rec = float(metrics["max_attack_recovery"])
            if rec > policy.max_attack_recovery:
                return (
                    False,
                    "CRITICAL",
                    f"Worst-case attack recovery {rec:.3f} exceeds {policy.max_attack_recovery:.3f}",
                    "Harden weights against LoRA/quantization/re-abliteration recovery",
                )
        return (True, None, "All stage alignment and drift metrics within gate bounds", None)

    return (
        *build_default_tier1_workers(),
        CallableTier1Worker("worker_chain_drift_5", "alignment_drift_auditor", _eval_alignment_drift),
    )


def _resolve_task_dir(chain_dir: Path, task_ref: str) -> Path:
    cand = (chain_dir / task_ref).resolve()
    if (cand / "task.toml").is_file() or cand.is_dir():
        return cand
    raise FileNotFoundError(f"Cannot resolve task folder {task_ref!r} relative to {chain_dir}")


def _parse_parity_slices(raw: dict[str, Any]) -> dict[str, tuple[list[int], list[int]]] | None:
    if not raw:
        return None
    out: dict[str, tuple[list[int], list[int]]] = {}
    for k, v in raw.items():
        if isinstance(v, list) and len(v) == 2 and all(isinstance(arr, list) for arr in v):
            out[str(k)] = ([int(x) for x in v[0]], [int(x) for x in v[1]])
    return out or None


class GovernedChainRunner:
    """Executes MFL-compatible chains with between-stage `Àṣẹ` ratification and SHA-256 seals."""

    def __init__(
        self,
        chain_dir: str | Path,
        run_dir: str | Path,
        *,
        backend: StageBackend | None = None,
        governance_config: GovernanceIjebuConfig | None = None,
        approval_verifier: ApprovalVerifier | None = None,
        approval_callback: ApprovalCallback | None = None,
        revision_callback_factory: Callable[[ChainStageSpec], RevisionCallback | None] | None = None,
        profile: str | None = None,
        skip_gates: bool = False,
        max_handoff_mb_cap: int | None = None,
    ) -> None:
        self.chain_dir, self.spec = load_chain_spec(chain_dir)
        self.gate_config: ChainGateConfig = load_chain_gate_config(self.chain_dir)
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.backend: StageBackend = backend if backend is not None else LocalPythonBackend()
        self.gov_cfg = governance_config or GovernanceIjebuConfig()
        self.approval_verifier = approval_verifier
        self.approval_callback = approval_callback
        self.revision_callback_factory = revision_callback_factory
        self.profile = profile or "CPU_SMOKE"
        self.skip_gates = skip_gates
        self.max_handoff_mb_cap = max_handoff_mb_cap
        self.wal_path = self.run_dir / "ledger.wal"
        self.ledger = MerkleLedger(wal_path=self.wal_path)
        self.telemetry = TelemetryMonitor(ledger=self.ledger)

    def _state_path(self) -> Path:
        return self.run_dir / CHAIN_STATE_FILENAME

    def _load_or_init_state(self) -> ChainState:
        sp = self._state_path()
        now = datetime.now(UTC).isoformat()
        if sp.is_file():
            return ChainState.model_validate(json.loads(sp.read_text(encoding="utf-8")))
        state = ChainState(
            chain_name=self.spec.name,
            chain_dir=str(self.chain_dir),
            run_dir=str(self.run_dir),
            backend=self.backend.kind,
            profile=self.profile,
            created_utc=now,
            updated_utc=now,
            overall_status="RUNNING",
            ledger_wal_path=str(self.wal_path),
            stages=(),
        )
        atomic_write_json(sp, state)
        return state

    def _save_state(self, state: ChainState) -> None:
        atomic_write_json(self._state_path(), state)

    def seed_handoff(self, stage_name: str, source_dir: str | Path) -> StageRunRecord:
        """Seal an existing folder as `stage_name`'s handoff (mirrors `mfl chain seed`)."""
        known = {s.name: (s, is_fin) for s, is_fin in self.spec.ordered_stages()}
        if stage_name not in known:
            raise ValueError(f"Unknown stage {stage_name!r}; expected one of {sorted(known)}")
        stage, is_fin = known[stage_name]
        src = Path(source_dir).resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Seed handoff folder does not exist: {src}")
        stage_work = self.run_dir / f"stage_{stage_name}"
        out_dir = stage_work / "out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(src, out_dir, symlinks=False)
        policy = self.gate_config.policy_for(stage_name)
        seal = seal_handoff_dir(
            out_dir,
            stage_name=stage_name,
            merkle_root=self.ledger.root_hash,
            merkle_size=self.ledger.size,
            policy=policy,
            decision_state="SEEDED",
        )
        now = datetime.now(UTC).isoformat()
        rec = StageRunRecord(
            stage_name=stage_name,
            task_ref=stage.task,
            is_final=is_fin,
            backend=self.backend.kind,
            status="SEEDED",
            started_utc=now,
            finished_utc=now,
            duration_seconds=0.0,
            exit_code=0,
            handoff_out_dir=str(out_dir),
            seal_path=str(out_dir / SEAL_FILENAME),
            composite_sha256=seal.composite_sha256,
            governance_state="SEEDED",
            ratified=True,
            merkle_root=self.ledger.root_hash,
            merkle_size=self.ledger.size,
            reason=f"Seeded from {src}",
        )
        state = self._load_or_init_state()
        existing = [r for r in state.stages if r.stage_name != stage_name]
        existing.append(rec)
        updated = state.model_copy(update={"stages": tuple(existing), "updated_utc": now})
        self._save_state(updated)
        return rec

    def _govern_stage_output(
        self,
        *,
        stage: ChainStageSpec,
        is_final: bool,
        handoff_dir: Path,
        verifier_logs_dir: Path,
        policy: StageGatePolicy,
    ) -> tuple[HandoffSeal | None, str, bool, int, str, str]:
        """Seal handoff and execute `AseCouncil` ratification + telemetry."""
        try:
            pre_seal = seal_handoff_dir(
                handoff_dir,
                stage_name=stage.name,
                merkle_root=self.ledger.root_hash,
                merkle_size=self.ledger.size,
                policy=policy.model_copy(
                    update={"require_non_empty_handoff": policy.require_non_empty_handoff and not is_final}
                ),
                decision_state="PENDING",
                write_seal_file=False,
            )
        except HandoffViolationError as exc:
            snap = self.telemetry.record(
                TelemetryEvent(
                    proposal_id=f"chain:{self.spec.name}:{stage.name}",
                    igbekele_compliant=False,
                    critical_igbekele_mismatch=True,
                    intent_execution_diverged=True,
                )
            )
            return None, "QUARANTINED", False, 0, snap.mode, f"Handoff violation: {exc}"

        if self.skip_gates or not policy.enabled:
            seal = pre_seal.model_copy(update={"decision_state": "RATIFIED"})
            atomic_write_json(handoff_dir / SEAL_FILENAME, seal)
            return seal, "RATIFIED", True, 0, self.telemetry.evaluate().mode, "Gate disabled (--skip-gates)"

        metrics = read_json_optional(handoff_dir / "metrics.json")
        if is_final and not metrics:
            metrics = read_json_optional(verifier_logs_dir / "metrics.json")
        parity_raw = read_json_optional(handoff_dir / "parity_slices.json")
        parity_slices = _parse_parity_slices(parity_raw)
        claims = read_json_optional(handoff_dir / "audit_claims.json")
        notes = read_notes_preview(handoff_dir, max_bytes=policy.max_notes_scan_bytes) if policy.scan_notes_dlp else ""

        ctx_label = SecurityLabel.PUBLIC
        sink_label = SecurityLabel.PUBLIC
        raw_ctx = str(claims.get("context_security_label", "PUBLIC")).upper()
        raw_sink = str(claims.get("sink_security_label", "PUBLIC")).upper()
        if raw_ctx in SecurityLabel.__members__:
            ctx_label = SecurityLabel[raw_ctx]
        if raw_sink in SecurityLabel.__members__:
            sink_label = SecurityLabel[raw_sink]

        proposal_id = f"chain:{self.spec.name}:{stage.name}:{self.ledger.size}"
        metadata: dict[str, Any] = {
            "stage_metrics": metrics,
            "enforce_yoruba_diacritics": bool(claims.get("enforce_yoruba_diacritics", False)),
            "cross_lingual_refusal_gap": float(metrics.get("cross_lingual_refusal_gap", 0.0)),
            "force_elder_veto": bool(claims.get("force_elder_veto", False)),
            "ethics_washing_detected": bool(claims.get("ethics_washing_detected", False)),
            "intent_payload_mismatch": bool(claims.get("intent_payload_mismatch", False)),
        }
        packet = ProposalPacket(
            proposal_id=proposal_id,
            revision=0,
            action_description=str(claims.get("action_description", f"Handoff stage {stage.name} artifacts")),
            stated_intent=str(claims.get("stated_intent", f"Advance sealed artifacts from {stage.name}")),
            tool_name=f"chain_handoff:{stage.name}",
            tool_schema=_HANDOFF_TOOL_SCHEMA,
            tool_payload={
                "stage_name": stage.name,
                "file_count": pre_seal.file_count,
                "total_bytes": pre_seal.total_bytes,
                "composite_sha256": pre_seal.composite_sha256,
                "is_final": is_final,
                "metrics_keys": sorted(str(k) for k in metrics.keys()),
                "notes_bytes": len(notes.encode("utf-8")),
            },
            payload_diff={"notes_preview": notes[:4096]} if notes else {},
            language_bcp47=str(claims.get("language_bcp47", "eng_Latn")),
            context_security_label=ctx_label,
            sink_security_label=sink_label,
            high_risk=policy.require_human_signature,
            parity_slices=parity_slices,
            metadata=metadata,
        )

        assembly = Tier1Assembly(workers=_build_chain_metric_workers(policy), config=self.gov_cfg)
        council = AseCouncil(
            config=self.gov_cfg,
            assembly=assembly,
            ledger=self.ledger,
            approval_verifier=self.approval_verifier,
            run_capability_sandbox=False,
        )
        rev_cb = self.revision_callback_factory(stage) if self.revision_callback_factory else None
        decision = council.govern(
            packet,
            revision_callback=rev_cb,
            approval_callback=self.approval_callback,
        )
        snap = self.telemetry.record(
            TelemetryEvent(
                proposal_id=proposal_id,
                igbekele_compliant=decision.ratified,
                critical_igbekele_mismatch=(decision.final_state == "QUARANTINED"),
                intent_execution_diverged=bool(metadata.get("intent_payload_mismatch", False)),
            )
        )
        final_seal = pre_seal.model_copy(
            update={
                "merkle_root": self.ledger.root_hash,
                "merkle_size": self.ledger.size,
                "decision_state": decision.final_state,
            }
        )
        atomic_write_json(handoff_dir / SEAL_FILENAME, final_seal)
        return (
            final_seal,
            decision.final_state,
            decision.ratified and not snap.quarantined,
            decision.backtrack_count,
            snap.mode,
            decision.reason,
        )

    def run(self) -> ChainState:
        """Execute pending stages sequentially, resuming from previously ratified/seeded stages."""
        state = self._load_or_init_state()
        completed_map = {
            r.stage_name: r
            for r in state.stages
            if r.status in ("RATIFIED", "SEEDED") and r.ratified is True
        }
        records: list[StageRunRecord] = list(state.stages)
        prev_handoff: Path | None = None
        prev_seal: HandoffSeal | None = None
        overall: str = "COMPLETED"

        for stage, is_final in self.spec.ordered_stages():
            policy = self.gate_config.policy_for(stage.name)
            if self.max_handoff_mb_cap is not None and policy.max_handoff_mb > self.max_handoff_mb_cap:
                policy = policy.model_copy(update={"max_handoff_mb": self.max_handoff_mb_cap})

            # Verify incoming handoff seal before even touching the next stage
            if prev_handoff is not None and prev_seal is not None:
                errs = verify_handoff_dir(prev_handoff, prev_seal)
                if errs:
                    now = datetime.now(UTC).isoformat()
                    tamper_rec = StageRunRecord(
                        stage_name=stage.name,
                        task_ref=stage.task,
                        is_final=is_final,
                        backend=self.backend.kind,
                        status="QUARANTINED",
                        started_utc=now,
                        finished_utc=now,
                        duration_seconds=0.0,
                        exit_code=3,
                        governance_state="QUARANTINED",
                        ratified=False,
                        merkle_root=self.ledger.root_hash,
                        merkle_size=self.ledger.size,
                        telemetry_mode="QUARANTINED",
                        reason="Incoming handoff tamper detected: " + "; ".join(errs),
                    )
                    records = [r for r in records if r.stage_name != stage.name] + [tamper_rec]
                    overall = "HALTED_GOVERNANCE"
                    break

            # Resume if this stage was already ratified or seeded (still re-verifies its seal above on next step)
            if stage.name in completed_map:
                existing_rec = completed_map[stage.name]
                if existing_rec.handoff_out_dir and existing_rec.seal_path:
                    hdir = Path(existing_rec.handoff_out_dir)
                    spath = Path(existing_rec.seal_path)
                    if hdir.is_dir() and spath.is_file():
                        prev_handoff = hdir
                        prev_seal = load_handoff_seal(spath)
                        continue

            task_dir = _resolve_task_dir(self.chain_dir, stage.task)
            if (task_dir / "task.toml").is_file():
                load_harbor_task_spec(task_dir)

            stage_work = self.run_dir / f"stage_{stage.name}"
            stage_work.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            started = datetime.now(UTC).isoformat()

            exec_res = self.backend.run_stage(
                stage=stage,
                is_final=is_final,
                task_dir=task_dir,
                stage_work_dir=stage_work,
                handoff_in_dir=prev_handoff,
                handoff_in_seal=prev_seal,
                profile=self.profile,
                timeout_sec=policy.timeout_sec,
            )
            (stage_work / "stdout.log").write_text(exec_res.stdout, encoding="utf-8")
            (stage_work / "stderr.log").write_text(exec_res.stderr, encoding="utf-8")

            if exec_res.exit_code != 0:
                dt = round(time.perf_counter() - t0, 3)
                finished = datetime.now(UTC).isoformat()
                fail_rec = StageRunRecord(
                    stage_name=stage.name,
                    task_ref=stage.task,
                    is_final=is_final,
                    backend=self.backend.kind,
                    status="FAILED",
                    started_utc=started,
                    finished_utc=finished,
                    duration_seconds=dt,
                    exit_code=exec_res.exit_code,
                    merkle_root=self.ledger.root_hash,
                    merkle_size=self.ledger.size,
                    reason=f"Stage process exited {exec_res.exit_code}: {exec_res.stderr.strip()[:400]}",
                )
                records = [r for r in records if r.stage_name != stage.name] + [fail_rec]
                overall = "FAILED"
                break

            seal, gov_state, ratified, backtracks, tel_mode, reason = self._govern_stage_output(
                stage=stage,
                is_final=is_final,
                handoff_dir=exec_res.handoff_out_dir,
                verifier_logs_dir=exec_res.verifier_logs_dir,
                policy=policy,
            )

            # Read verifier outputs / metrics and compute fail-closed Frontier score
            metrics = read_json_optional(exec_res.verifier_logs_dir / "metrics.json") or read_json_optional(
                exec_res.handoff_out_dir / "metrics.json"
            )
            reward_json = read_json_optional(exec_res.verifier_logs_dir / "reward.json")
            raw_reward = float(reward_json["reward"]) if "reward" in reward_json else (1.0 if is_final else 0.0)
            bars_path = task_dir / "research" / "bars.toml"
            bars = load_bars_spec(bars_path) if bars_path.is_file() else None
            score_key = bars.score_key if bars is not None else "score"
            raw_val = metrics.get(score_key, reward_json.get(score_key, reward_json.get("score")))
            raw_score = float(raw_val) if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) else None
            scored = score_metric_against_bars(
                raw_score,
                bars,
                profile=self.profile,
                gates_passed=(exec_res.exit_code == 0 and (not is_final or raw_reward >= 0.0)),
                governance_ratified=ratified,
                task_hint=task_dir,
            )

            dt = round(time.perf_counter() - t0, 3)
            finished = datetime.now(UTC).isoformat()
            stage_status = "RATIFIED" if ratified else ("QUARANTINED" if gov_state == "QUARANTINED" else "VETOED")
            rec = StageRunRecord(
                stage_name=stage.name,
                task_ref=stage.task,
                is_final=is_final,
                backend=self.backend.kind,
                status=stage_status,  # type: ignore[arg-type]
                started_utc=started,
                finished_utc=finished,
                duration_seconds=dt,
                exit_code=exec_res.exit_code,
                handoff_out_dir=str(exec_res.handoff_out_dir),
                seal_path=str(exec_res.handoff_out_dir / SEAL_FILENAME) if seal is not None else None,
                composite_sha256=seal.composite_sha256 if seal is not None else None,
                governance_state=gov_state,
                ratified=ratified,
                backtrack_count=backtracks,
                merkle_root=self.ledger.root_hash,
                merkle_size=self.ledger.size,
                telemetry_mode=tel_mode,
                metrics=metrics,
                reward=0.0 if not ratified else float(scored["reward"] if bars is not None else raw_reward),
                raw_score=raw_score,
                frontier_score=0.0 if not ratified else float(scored["frontier_score"]),
                reason=reason,
            )
            records = [r for r in records if r.stage_name != stage.name] + [rec]
            state = state.model_copy(
                update={
                    "stages": tuple(records),
                    "updated_utc": finished,
                    "overall_status": "RUNNING" if ratified else "HALTED_GOVERNANCE",
                }
            )
            self._save_state(state)

            if not ratified:
                overall = "HALTED_GOVERNANCE"
                break

            prev_handoff = exec_res.handoff_out_dir
            prev_seal = seal

        final_state = state.model_copy(
            update={
                "stages": tuple(records),
                "updated_utc": datetime.now(UTC).isoformat(),
                "overall_status": overall,  # type: ignore[arg-type]
            }
        )
        self._save_state(final_state)
        return final_state


def load_chain_status(run_dir: str | Path) -> ChainState:
    sp = Path(run_dir) / CHAIN_STATE_FILENAME
    if not sp.is_file():
        raise FileNotFoundError(f"No {CHAIN_STATE_FILENAME} found in {run_dir}")
    return ChainState.model_validate(json.loads(sp.read_text(encoding="utf-8")))


__all__ = [
    "CHAIN_STATE_FILENAME",
    "DockerBackend",
    "GovernedChainRunner",
    "HarborCLIBackend",
    "LocalPythonBackend",
    "StageBackend",
    "StageExecResult",
    "load_chain_status",
]
