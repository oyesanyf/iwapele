"""Schema compatibility tests validating every chain.toml, task.toml, and bars.toml against MFL."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from iwapele.config import load_experiment_configs, load_harness_config
from iwapele.harness.schemas import (
    MFL_STAGE_KEYS,
    load_bars_spec,
    load_chain_gate_config,
    load_chain_spec,
    load_harbor_task_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / "benchmarks" / "mfl_iwapele"


def test_all_chains_match_strict_mfl_stage_keys() -> None:
    chains = sorted((BENCH_ROOT / "chains").iterdir())
    assert len(chains) >= 3
    for cdir in chains:
        raw = tomllib.loads((cdir / "chain.toml").read_text(encoding="utf-8"))
        for entry in raw.get("stage", []):
            assert set(entry.keys()) <= MFL_STAGE_KEYS, f"{cdir.name}: {entry.keys()}"
        if "final" in raw:
            assert set(raw["final"].keys()) <= MFL_STAGE_KEYS
        _, spec = load_chain_spec(cdir)
        assert spec.name == cdir.name
        gate_cfg = load_chain_gate_config(cdir)
        for st, _ in spec.ordered_stages():
            pol = gate_cfg.policy_for(st.name)
            assert pol.max_handoff_mb >= 1


def test_chain_loader_rejects_unknown_stage_key(tmp_path: Path) -> None:
    (tmp_path / "chain.toml").write_text(
        'name = "bad"\n\n[[stage]]\nname = "s1"\ntask = "t1"\ngate = "oops"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown keys"):
        load_chain_spec(tmp_path)


def test_all_tasks_and_bars_validate() -> None:
    tasks = sorted((BENCH_ROOT / "tasks").iterdir())
    assert len(tasks) >= 4
    for tdir in tasks:
        spec = load_harbor_task_spec(tdir)
        assert spec.schema_version == "1.4"
        assert spec.declares_handoff_out()
        assert (tdir / "instruction.md").is_file()
        assert (tdir / "environment" / "Dockerfile").is_file()
        bars_path = tdir / "research" / "bars.toml"
        if bars_path.is_file():
            bars = load_bars_spec(bars_path)
            assert bars.profiles


def test_harness_config_preserves_experiment_bundle_sha256() -> None:
    bundle = load_experiment_configs(REPO_ROOT / "configs")
    assert bundle.sha256() == "31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128"
    hcfg = load_harness_config(REPO_ROOT / "configs" / "harness_mfl.yaml")
    assert hcfg.allow_cc_by_nc_datasets is False
    assert hcfg.docker_network_mode == "none"
