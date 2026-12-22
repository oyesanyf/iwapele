"""Unit tests for live resource probing and deterministic adaptive execution plans."""

from __future__ import annotations

from pathlib import Path

from iwapele.harness.chain_runner import DockerBackend
from iwapele.harness.schemas import ChainStageSpec
from iwapele.resources import (
    SystemResources,
    compute_adaptive_plan,
    format_resource_report,
    probe_system_resources,
)


def _base_res(**overrides: object) -> SystemResources:
    defaults: dict[str, object] = {
        "platform_system": "Windows",
        "platform_machine": "AMD64",
        "hostname": "laptop",
        "cpu_physical_cores": 4,
        "cpu_logical_threads": 8,
        "cpu_load_pct": 25.0,
        "cpu_has_avx2": True,
        "cpu_has_avx512": False,
        "cpu_has_amx_bf16": False,
        "ram_total_gb": 63.9,
        "ram_available_gb": 33.0,
        "disk_free_gb": 1600.0,
        "gpu_count": 0,
        "gpu_names": (),
        "gpu_vram_total_gb": 0.0,
        "gpu_vram_free_gb": 0.0,
        "mps_available": False,
        "docker_available": True,
        "docker_cpus": 8,
        "docker_mem_gb": 31.3,
        "harbor_cli_available": False,
        "lean_available": True,
        "has_battery": True,
        "on_ac_power": True,
        "battery_pct": 100.0,
        "cached_hf_models": ("Qwen/Qwen2.5-1.5B-Instruct",),
    }
    defaults.update(overrides)
    return SystemResources.model_validate(defaults)


def test_laptop_ac_with_cached_model_selects_cpu_real_fp32() -> None:
    res = _base_res()
    plan = compute_adaptive_plan(res)
    assert plan.tier == "cpu_high_ram"
    assert plan.mode == "cpu-real"
    assert plan.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert plan.dtype == "float32"
    assert plan.torch_num_threads == 4
    assert plan.batch_size == 8
    assert plan.sft_steps == 8 and plan.grpo_steps == 4
    assert plan.chain_backend == "docker"
    assert plan.docker_cpus == 4
    assert 4096 <= plan.docker_mem_mb <= 22500
    assert plan.power_throttled is False
    report = format_resource_report(res, plan)
    assert "cpu_high_ram" in report and "Qwen/Qwen2.5-1.5B-Instruct" in report


def test_laptop_on_battery_throttles_and_avoids_heavy_auto_real() -> None:
    res = _base_res(on_ac_power=False, battery_pct=45.0)
    plan = compute_adaptive_plan(res)
    assert plan.power_throttled is True
    assert plan.mode == "mock"
    assert plan.torch_num_threads == 2
    assert plan.batch_size == 4
    assert plan.sft_steps == 4 and plan.grpo_steps == 2
    assert plan.chain_backend == "local"

    # Explicit cpu-real still works on battery, keeping throttled threads/steps
    plan_real = compute_adaptive_plan(res, requested_mode="cpu-real")
    assert plan_real.mode == "cpu-real"
    assert plan_real.torch_num_threads == 2


def test_low_ram_laptop_selects_constrained_mock() -> None:
    res = _base_res(ram_total_gb=8.0, ram_available_gb=4.5, cpu_physical_cores=2, cpu_logical_threads=4, cached_hf_models=())
    plan = compute_adaptive_plan(res)
    assert plan.tier == "cpu_constrained"
    assert plan.mode == "mock"
    assert plan.eval_scale == 0.20
    assert plan.batch_size == 1
    assert any("free" in w.lower() for w in plan.warnings)


def test_oom_guard_falls_back_to_bfloat16_for_12b_on_36gb_ram() -> None:
    res = _base_res(ram_available_gb=36.0)
    plan = compute_adaptive_plan(res, requested_mode="cpu-real", requested_model="google/gemma-4-12B-it")
    assert plan.dtype == "bfloat16"
    assert any("bfloat16" in w for w in plan.warnings)


def test_workstation_rtx4090_and_cloud_2xh100_tiers() -> None:
    ws = _base_res(gpu_count=1, gpu_names=("RTX 4090",), gpu_vram_total_gb=24.0, gpu_vram_free_gb=22.5, has_battery=False)
    p_ws = compute_adaptive_plan(ws)
    assert p_ws.tier == "gpu_workstation_mid"
    assert p_ws.mode == "gpu"
    assert p_ws.model_id == "google/gemma-4-E2B-it"
    assert p_ws.allow_full_12b is False

    cloud = _base_res(gpu_count=2, gpu_names=("H100", "H100"), gpu_vram_total_gb=160.0, gpu_vram_free_gb=155.0, has_battery=False)
    p_cl = compute_adaptive_plan(cloud)
    assert p_cl.tier == "gpu_multi_80gb"
    assert p_cl.mode == "gpu"
    assert p_cl.model_id == "google/gemma-4-12B-it"
    assert p_cl.allow_full_12b is True
    assert p_cl.bars_profile == "GPU_GEMMA4_12B"


def test_docker_backend_rejects_gpu_task_on_cpu_host_fail_closed(tmp_path: Path) -> None:
    tdir = tmp_path / "mfl_gpu_task"
    tdir.mkdir()
    (tdir / "task.toml").write_text(
        'schema_version = "1.4"\n[environment]\ngpus = 8\ncpus = 64\nmemory_mb = 1048576\n',
        encoding="utf-8",
    )
    be = DockerBackend(max_cpus=4, max_mem_mb=8192, host_gpu_count=0)
    res = be.run_stage(
        stage=ChainStageSpec(name="s1", task="."),
        is_final=False,
        task_dir=tdir,
        stage_work_dir=tmp_path / "work",
        handoff_in_dir=None,
        handoff_in_seal=None,
        profile="CPU_SMOKE",
        timeout_sec=30,
    )
    assert res.exit_code == 4
    assert "requests 8 GPU(s)" in res.stderr


def test_live_probe_succeeds() -> None:
    res = probe_system_resources(".", check_docker=False)
    assert res.cpu_physical_cores >= 1
    assert res.ram_total_gb >= 1.0
    assert res.disk_free_gb >= 0.0


def test_entry_gpu_workstation_high_ram_cpu_and_explicit_gpu_fp16() -> None:
    res = _base_res(
        cpu_physical_cores=36,
        cpu_logical_threads=72,
        cpu_has_avx512=True,
        ram_total_gb=223.7,
        ram_available_gb=170.0,
        gpu_count=1,
        gpu_names=("Quadro RTX 4000",),
        gpu_vram_total_gb=8.0,
        gpu_vram_free_gb=6.6,
        has_battery=False,
    )
    auto_plan = compute_adaptive_plan(res)
    assert auto_plan.tier == "gpu_entry"
    assert auto_plan.mode == "cpu-real"
    assert auto_plan.batch_size == 8
    assert auto_plan.torch_num_threads == 36

    gpu_plan = compute_adaptive_plan(res, requested_mode="gpu")
    assert gpu_plan.tier == "gpu_entry"
    assert gpu_plan.mode == "gpu"
    assert gpu_plan.dtype == "float16"
    assert gpu_plan.batch_size == 2
