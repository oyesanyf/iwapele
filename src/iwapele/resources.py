"""Live hardware resource probing and deterministic adaptive execution planning.

Automatically inspects CPU cores/threads/ISA/load, total & currently available RAM,
free disk space, CUDA/MPS GPUs, Docker daemon limits, battery/AC power state, and
locally cached Hugging Face models, then derives safe, OOM-resistant execution
parameters (`mode`, `model_id`, `dtype`, `batch_size`, `torch_num_threads`,
`sft_steps`, `grpo_steps`, `docker_cpus`, `docker_mem_mb`, `bars_profile`).

Zero mandatory third-party dependencies beyond Pydantic (uses `psutil`, `torch`,
and `docker` opportunistically when installed, with stdlib fallbacks).
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ResourceTier = Literal[
    "gpu_multi_80gb",
    "gpu_single_high",
    "gpu_workstation_mid",
    "gpu_entry",
    "cpu_high_ram",
    "cpu_medium_ram",
    "cpu_constrained",
]

ResolvedRunMode = Literal["mock", "cpu-real", "gpu"]
DtypeChoice = Literal["float32", "bfloat16", "float16"]
ChainBackendChoice = Literal["local", "docker"]

# Approximate weight + working-set RAM/VRAM footprints (GB) for known models.
MODEL_FOOTPRINT_GB: dict[str, dict[str, float]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"float32": 3.5, "bfloat16": 2.0, "params_b": 0.5},
    "Qwen/Qwen2.5-1.5B-Instruct": {"float32": 10.5, "bfloat16": 5.5, "params_b": 1.5},
    "google/gemma-4-E2B-it": {"float32": 24.0, "bfloat16": 12.5, "params_b": 5.0},
    "google/gemma-4-12B-it": {"float32": 58.0, "bfloat16": 29.0, "params_b": 12.0},
}

DEFAULT_SMALL_CPU_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "google/gemma-4-E2B-it",
)


class SystemResources(BaseModel):
    """Point-in-time snapshot of local host, GPU, Docker, and power resources."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    platform_system: str
    platform_machine: str
    hostname: str = ""
    cpu_physical_cores: int = Field(ge=1)
    cpu_logical_threads: int = Field(ge=1)
    cpu_load_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    cpu_has_avx2: bool = False
    cpu_has_avx512: bool = False
    cpu_has_amx_bf16: bool = False
    ram_total_gb: float = Field(ge=0.1)
    ram_available_gb: float = Field(ge=0.0)
    disk_free_gb: float = Field(ge=0.0)
    gpu_count: int = Field(default=0, ge=0)
    gpu_names: tuple[str, ...] = Field(default_factory=tuple)
    gpu_vram_total_gb: float = Field(default=0.0, ge=0.0)
    gpu_vram_free_gb: float = Field(default=0.0, ge=0.0)
    mps_available: bool = False
    docker_available: bool = False
    docker_cpus: int | None = Field(default=None, ge=1)
    docker_mem_gb: float | None = Field(default=None, ge=0.1)
    harbor_cli_available: bool = False
    lean_available: bool = False
    has_battery: bool = False
    on_ac_power: bool | None = None
    battery_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    cached_hf_models: tuple[str, ...] = Field(default_factory=tuple)


class AdaptiveExecutionPlan(BaseModel):
    """Concrete, resource-bounded execution parameters derived from `SystemResources`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: ResourceTier
    mode: ResolvedRunMode
    model_id: str
    dtype: DtypeChoice
    torch_num_threads: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    max_new_tokens: int = Field(ge=4)
    sft_steps: int = Field(ge=0)
    grpo_steps: int = Field(ge=0)
    abliteration_window_length: int = Field(ge=1)
    eval_scale: float = Field(gt=0.0, le=1.0)
    bars_profile: str
    chain_backend: ChainBackendChoice
    docker_cpus: int = Field(ge=1)
    docker_mem_mb: int = Field(ge=512)
    max_handoff_mb: int = Field(ge=64)
    power_throttled: bool = False
    allow_full_12b: bool = False
    reasons: tuple[str, ...] = Field(default_factory=tuple)
    warnings: tuple[str, ...] = Field(default_factory=tuple)


def _probe_cpu_isa() -> tuple[bool, bool, bool]:
    """Detect AVX2, AVX-512F, and AMX-BF16 best-effort without external packages."""
    avx2 = False
    avx512 = False
    amx_bf16 = False
    sys_name = platform.system().lower()
    if sys_name == "linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
            avx2 = " avx2" in cpuinfo
            avx512 = " avx512f" in cpuinfo or " avx512_bf16" in cpuinfo
            amx_bf16 = " amx_bf16" in cpuinfo or " avx512_bf16" in cpuinfo
        except OSError:
            pass
    elif sys_name == "windows":
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
            avx2 = bool(k32.IsProcessorFeaturePresent(40))
            avx512 = bool(k32.IsProcessorFeaturePresent(41))
            # Intel AMX-BF16 is only on Sapphire Rapids+ Xeon servers; not exposed via PF_* on Windows 10/11 client
            amx_bf16 = False
        except Exception:
            pass
    return avx2, avx512, amx_bf16


def _probe_memory_gb() -> tuple[float, float]:
    """Return `(total_gb, available_gb)` using `psutil`, Windows API, or `/proc/meminfo`."""
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)
    except Exception:
        pass

    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return round(st.ullTotalPhys / (1024**3), 2), round(st.ullAvailPhys / (1024**3), 2)
        except Exception:
            pass
    elif sys_name == "linux":
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            tot = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if tot > 0:
                return round(tot / (1024**3), 2), round(avail / (1024**3), 2)
        except OSError:
            pass
    return 8.0, 4.0


def _probe_cpu_counts_and_load() -> tuple[int, int, float | None]:
    logical = max(1, os.cpu_count() or 1)
    physical = max(1, logical // 2) if logical >= 2 else 1
    load_pct: float | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        p = psutil.cpu_count(logical=False)
        if p and p >= 1:
            physical = int(p)
        load_pct = round(float(psutil.cpu_percent(interval=0.1)), 1)
    except Exception:
        if hasattr(os, "getloadavg"):
            try:
                la1 = os.getloadavg()[0]
                load_pct = round(min(100.0, max(0.0, (la1 / logical) * 100.0)), 1)
            except OSError:
                pass
    return physical, logical, load_pct


def _probe_battery() -> tuple[bool, bool | None, float | None]:
    try:
        import psutil  # type: ignore[import-not-found]

        bat = psutil.sensors_battery()
        if bat is None:
            return False, None, None
        pct = round(float(max(0.0, min(100.0, bat.percent))), 1)
        return True, (bool(bat.power_plugged) if bat.power_plugged is not None else None), pct
    except Exception:
        return False, None, None


def _probe_gpus() -> tuple[int, tuple[str, ...], float, float, bool]:
    """Probe CUDA GPUs (via `nvidia-smi` first to avoid slow torch import) and Apple MPS."""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                names: list[str] = []
                tot_mb = 0.0
                free_mb = 0.0
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        names.append(parts[0])
                        tot_mb += float(parts[1])
                        free_mb += float(parts[2])
                if names:
                    return len(names), tuple(names), round(tot_mb / 1024.0, 2), round(free_mb / 1024.0, 2), False
        except Exception:
            pass

    if platform.system().lower() == "darwin":
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return 0, ("Apple MPS",), 0.0, 0.0, True
        except Exception:
            pass
    return 0, (), 0.0, 0.0, False


def _probe_docker() -> tuple[bool, int | None, float | None]:
    exe = shutil.which("docker")
    if not exe:
        return False, None, None
    try:
        proc = subprocess.run(
            [exe, "info", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, None, None
        info = json.loads(proc.stdout)
        ncpu = info.get("NCPU")
        mem = info.get("MemTotal")
        cpus_out = int(ncpu) if isinstance(ncpu, int) and ncpu >= 1 else None
        mem_gb = round(float(mem) / (1024**3), 2) if isinstance(mem, (int, float)) and mem > 0 else None
        return True, cpus_out, mem_gb
    except Exception:
        return False, None, None


def _probe_cached_hf_models() -> tuple[str, ...]:
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return ()
    found: list[str] = []
    for entry in sorted(hub_dir.iterdir()):
        if entry.is_dir() and entry.name.startswith("models--"):
            snaps = entry / "snapshots"
            if snaps.is_dir() and any(snaps.iterdir()):
                model_id = entry.name[len("models--") :].replace("--", "/", 1)
                found.append(model_id)
    return tuple(found)


def probe_system_resources(
    output_dir: str | Path = ".",
    *,
    check_docker: bool = True,
) -> SystemResources:
    """Probe live CPU, RAM, disk, GPU, Docker, battery, and HF cache state (`< 1s`)."""
    target = Path(output_dir).resolve()
    while not target.exists() and target.parent != target:
        target = target.parent
    disk_free_gb = round(shutil.disk_usage(target).free / (1024**3), 2)
    phys, logi, load_pct = _probe_cpu_counts_and_load()
    avx2, avx512, amx_bf16 = _probe_cpu_isa()
    ram_tot, ram_avail = _probe_memory_gb()
    gpu_cnt, gpu_names, vram_tot, vram_free, mps = _probe_gpus()
    docker_ok, d_cpus, d_mem = _probe_docker() if check_docker else (False, None, None)
    has_bat, on_ac, bat_pct = _probe_battery()
    elan_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if platform.system().lower() == "windows" else "lake")
    lean_ok = bool(shutil.which("lake") or elan_lake.is_file())

    return SystemResources(
        platform_system=platform.system(),
        platform_machine=platform.machine(),
        hostname=socket.gethostname(),
        cpu_physical_cores=phys,
        cpu_logical_threads=logi,
        cpu_load_pct=load_pct,
        cpu_has_avx2=avx2,
        cpu_has_avx512=avx512,
        cpu_has_amx_bf16=amx_bf16,
        ram_total_gb=ram_tot,
        ram_available_gb=ram_avail,
        disk_free_gb=disk_free_gb,
        gpu_count=gpu_cnt,
        gpu_names=gpu_names,
        gpu_vram_total_gb=vram_tot,
        gpu_vram_free_gb=vram_free,
        mps_available=mps,
        docker_available=docker_ok,
        docker_cpus=d_cpus,
        docker_mem_gb=d_mem,
        harbor_cli_available=bool(shutil.which("harbor")),
        lean_available=lean_ok,
        has_battery=has_bat,
        on_ac_power=on_ac,
        battery_pct=bat_pct,
        cached_hf_models=_probe_cached_hf_models(),
    )


def _pick_cached_small_model(cached: tuple[str, ...]) -> str | None:
    cached_set = set(cached)
    for cand in DEFAULT_SMALL_CPU_MODELS:
        if cand in cached_set:
            return cand
    return None


def estimate_model_footprint_gb(model_id: str, dtype: DtypeChoice) -> float | None:
    entry = MODEL_FOOTPRINT_GB.get(model_id)
    if entry is None:
        return None
    key = "float32" if dtype == "float32" else "bfloat16"
    return entry.get(key)


def compute_adaptive_plan(
    res: SystemResources,
    *,
    requested_mode: str = "auto",
    requested_model: str | None = None,
    prefer_real_cpu: bool = True,
    memory_headroom_frac: float = 0.65,
) -> AdaptiveExecutionPlan:
    """Compute a deterministic, OOM-safe execution plan for `res`."""
    reasons: list[str] = []
    warnings: list[str] = []

    on_battery = res.has_battery and (res.on_ac_power is False)
    high_cpu_load = res.cpu_load_pct is not None and res.cpu_load_pct >= 65.0
    power_throttled = on_battery or high_cpu_load

    if on_battery:
        reasons.append(f"Laptop on battery ({res.battery_pct}%): throttling threads, batch size, and steps.")
    elif high_cpu_load:
        reasons.append(f"Host CPU load is {res.cpu_load_pct:.0f}%: reserving cores for responsiveness.")

    # Safe Docker budget: never exceed 65% of currently free host RAM or Docker daemon's own allocation.
    usable_ram_gb = max(0.5, res.ram_available_gb * memory_headroom_frac)
    if res.docker_mem_gb is not None:
        docker_mem_gb = min(res.docker_mem_gb * 0.85, usable_ram_gb)
    else:
        docker_mem_gb = usable_ram_gb
    docker_mem_mb = max(512, min(32768, int(docker_mem_gb * 1024)))
    docker_cpus = max(1, min(res.docker_cpus or res.cpu_logical_threads, res.cpu_physical_cores))
    if power_throttled and docker_cpus > 2:
        docker_cpus = max(2, docker_cpus - 1)

    max_handoff_mb = max(64, min(8192, int(res.disk_free_gb * 1024 * 0.25)))
    if res.disk_free_gb < 10.0:
        warnings.append(f"Low free disk space ({res.disk_free_gb:.1f} GB): capping max_handoff_mb={max_handoff_mb}.")

    # Optimal CPU dtype: AVX2-only Intel CPUs emulate bfloat16 (~7x slower than float32).
    cpu_dtype: DtypeChoice = "bfloat16" if res.cpu_has_amx_bf16 else "float32"
    if not res.cpu_has_amx_bf16 and res.gpu_count == 0:
        reasons.append("CPU lacks AMX/AVX512-BF16: selecting float32 (avoids slow emulated bfloat16).")

    # Effective thread count (leave 1 core free when laptop is busy, halve on battery).
    if on_battery:
        torch_threads = max(1, res.cpu_physical_cores // 2)
    elif high_cpu_load and res.cpu_physical_cores >= 4:
        torch_threads = max(1, res.cpu_physical_cores - 1)
    else:
        torch_threads = max(1, res.cpu_physical_cores)

    # Tier classification
    if res.gpu_count >= 2 and res.gpu_vram_free_gb >= 120.0:
        tier: ResourceTier = "gpu_multi_80gb"
        auto_mode: ResolvedRunMode = "gpu"
        model_id = requested_model or "google/gemma-4-12B-it"
        dtype: DtypeChoice = "bfloat16"
        batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 8, 48, 200, 100, 12
        eval_scale, bars_profile, allow_12b = 1.0, "GPU_GEMMA4_12B", True
    elif res.gpu_count >= 1 and res.gpu_vram_free_gb >= 40.0:
        tier = "gpu_single_high"
        auto_mode = "gpu"
        model_id = requested_model or "google/gemma-4-12B-it"
        dtype = "bfloat16"
        batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 4, 48, 120, 60, 12
        eval_scale, bars_profile, allow_12b = 1.0, "GPU_WORKSTATION", True
    elif res.gpu_count >= 1 and res.gpu_vram_free_gb >= 12.0:
        tier = "gpu_workstation_mid"
        auto_mode = "gpu"
        model_id = requested_model or (
            "google/gemma-4-E2B-it" if res.gpu_vram_free_gb >= 18.0 else "Qwen/Qwen2.5-1.5B-Instruct"
        )
        dtype = "bfloat16"
        batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 2, 32, 32, 16, 8
        eval_scale, bars_profile, allow_12b = 0.50, "GPU_WORKSTATION", False
    elif res.gpu_count >= 1 and res.gpu_vram_free_gb >= 4.0:
        tier = "gpu_entry"
        auto_mode = "cpu-real" if res.ram_available_gb >= 14.0 else "mock"
        model_id = requested_model or "Qwen/Qwen2.5-1.5B-Instruct"
        if requested_mode == "gpu":
            dtype = "float16"
            batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 2, 24, 32, 16, 8
            eval_scale, bars_profile, allow_12b = 0.50, "GPU_WORKSTATION", False
            reasons.append(
                f"Entry workstation GPU ({res.gpu_vram_free_gb:.1f} GB free VRAM): selecting float16 (FP32 LoRA masters)."
            )
        elif res.ram_available_gb >= 20.0 and res.cpu_physical_cores >= 4 and not power_throttled:
            dtype = cpu_dtype
            batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 8, 20, 8, 4, 8
            eval_scale, bars_profile, allow_12b = 0.50, "CPU_REAL_QWEN_1_5B", False
            warnings.append(
                f"GPU has {res.gpu_vram_free_gb:.1f} GB free VRAM (below 12 GB); "
                f"defaulting to high-RAM CPU-real ({res.cpu_physical_cores}c, {res.ram_available_gb:.0f} GB free). "
                "Pass --gpu --dtype float16 to train 1.5B on CUDA."
            )
        else:
            dtype = cpu_dtype
            batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 2, 20, 6, 3, 6
            eval_scale, bars_profile, allow_12b = 0.25, "CPU_REAL_QWEN_1_5B", False
            warnings.append(
                f"GPU has only {res.gpu_vram_free_gb:.1f} GB free VRAM (below 12 GB); using compact CPU-real/mock profile."
            )
    elif res.ram_available_gb >= 20.0 and res.cpu_physical_cores >= 4:
        tier = "cpu_high_ram"
        cached_small = _pick_cached_small_model(res.cached_hf_models)
        can_auto_real = prefer_real_cpu and (cached_small is not None) and (not on_battery)
        auto_mode = "cpu-real" if can_auto_real else "mock"
        model_id = requested_model or cached_small or "Qwen/Qwen2.5-1.5B-Instruct"
        dtype = cpu_dtype
        if power_throttled:
            batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 4, 16, 4, 2, 6
        else:
            batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 8, 20, 8, 4, 8
        eval_scale = 0.50
        bars_profile = "CPU_REAL_QWEN_1_5B" if (auto_mode == "cpu-real" and "1.5B" in model_id) else "CPU_SMOKE"
        allow_12b = False
        if can_auto_real:
            reasons.append(f"No CUDA GPU, {res.ram_available_gb:.1f} GB free RAM, and cached `{cached_small}`: auto-selecting cpu-real.")
        elif cached_small is None:
            reasons.append("No CUDA GPU and no cached compact HF model: auto-selecting fast mock (pass --mode cpu-real to download).")
    elif res.ram_available_gb >= 12.0:
        tier = "cpu_medium_ram"
        cached_small = _pick_cached_small_model(res.cached_hf_models)
        auto_mode = "cpu-real" if (prefer_real_cpu and cached_small is not None and not on_battery) else "mock"
        model_id = requested_model or cached_small or "Qwen/Qwen2.5-1.5B-Instruct"
        dtype = cpu_dtype
        batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 2, 16, 4, 2, 6
        eval_scale = 0.30
        bars_profile = "CPU_SMOKE"
        allow_12b = False
    else:
        tier = "cpu_constrained"
        auto_mode = "mock"
        model_id = requested_model or "Qwen/Qwen2.5-0.5B-Instruct"
        dtype = cpu_dtype
        batch_size, max_new_tokens, sft_steps, grpo_steps, win_len = 1, 12, 2, 1, 4
        eval_scale = 0.20
        bars_profile = "CPU_SMOKE"
        allow_12b = False
        warnings.append(f"Only {res.ram_available_gb:.1f} GB RAM free: selecting lightweight mock mode (scale=0.20).")

    # Honor explicit user mode override with safety checks
    if requested_mode in ("mock", "cpu-real", "gpu"):
        mode: ResolvedRunMode = requested_mode  # type: ignore[assignment]
        if mode == "cpu-real" and res.ram_available_gb < 12.0:
            warnings.append(
                f"Explicit --mode cpu-real requested with only {res.ram_available_gb:.1f} GB free RAM; "
                "using batch_size=1 and minimal steps to avoid OOM."
            )
    else:
        mode = auto_mode

    # Check requested model footprint vs free RAM/VRAM
    if mode == "cpu-real":
        est = estimate_model_footprint_gb(model_id, dtype)
        if est is not None and est > res.ram_available_gb * 0.85:
            # Try switching to bfloat16 if it avoids OOM (slower on AVX2, but safer than crashing)
            est_bf16 = estimate_model_footprint_gb(model_id, "bfloat16")
            if dtype == "float32" and est_bf16 is not None and est_bf16 <= res.ram_available_gb * 0.85:
                dtype = "bfloat16"
                warnings.append(
                    f"{model_id} in float32 needs ~{est:.0f} GB (only {res.ram_available_gb:.1f} GB free); "
                    "falling back to bfloat16 to prevent OOM (slower on CPU)."
                )
            else:
                warnings.append(
                    f"{model_id} ({dtype}) needs ~{est:.0f} GB RAM, exceeding 85% of free RAM ({res.ram_available_gb:.1f} GB)."
                )
    elif mode == "gpu" and res.gpu_count > 0:
        est = estimate_model_footprint_gb(model_id, dtype)
        if est is not None and est > res.gpu_vram_free_gb * 0.90:
            warnings.append(
                f"{model_id} ({dtype}) needs ~{est:.0f} GB VRAM, exceeding free VRAM ({res.gpu_vram_free_gb:.1f} GB)."
            )

    chain_backend: ChainBackendChoice = "docker" if (res.docker_available and docker_mem_mb >= 2048 and not on_battery) else "local"

    return AdaptiveExecutionPlan(
        tier=tier,
        mode=mode,
        model_id=model_id,
        dtype=dtype,
        torch_num_threads=torch_threads,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        sft_steps=sft_steps,
        grpo_steps=grpo_steps,
        abliteration_window_length=win_len,
        eval_scale=eval_scale,
        bars_profile=bars_profile,
        chain_backend=chain_backend,
        docker_cpus=docker_cpus,
        docker_mem_mb=docker_mem_mb,
        max_handoff_mb=max_handoff_mb,
        power_throttled=power_throttled,
        allow_full_12b=allow_12b,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )


def format_resource_report(res: SystemResources, plan: AdaptiveExecutionPlan) -> str:
    """Human-readable diagnostic table of probed resources and adaptive plan."""
    gpu_str = (
        f"{res.gpu_count}x {', '.join(res.gpu_names)} ({res.gpu_vram_free_gb:.1f}/{res.gpu_vram_total_gb:.1f} GB free)"
        if res.gpu_count > 0
        else ("Apple MPS" if res.mps_available else "None (CPU-only)")
    )
    pwr_str = (
        f"{'AC' if res.on_ac_power else 'Battery'} ({res.battery_pct:.0f}%)"
        if res.has_battery and res.battery_pct is not None
        else "Desktop / AC"
    )
    docker_str = (
        f"Yes ({res.docker_cpus or '?'} CPUs, {res.docker_mem_gb or '?'} GB)"
        if res.docker_available
        else "No"
    )
    isa = [k for k, ok in (("AVX2", res.cpu_has_avx2), ("AVX-512", res.cpu_has_avx512), ("AMX-BF16", res.cpu_has_amx_bf16)) if ok]
    lines = [
        "=== Ìwà Pẹ̀lẹ́ Adaptive System Resources ===",
        f"  OS / Host   : {res.platform_system} {res.platform_machine} ({res.hostname})",
        f"  CPU         : {res.cpu_physical_cores} cores / {res.cpu_logical_threads} threads | load={res.cpu_load_pct}% | ISA={','.join(isa) or 'unknown'}",
        f"  RAM         : {res.ram_available_gb:.1f} GB free / {res.ram_total_gb:.1f} GB total",
        f"  Disk Free   : {res.disk_free_gb:.1f} GB",
        f"  GPU         : {gpu_str}",
        f"  Power       : {pwr_str}",
        f"  Docker      : {docker_str} | Harbor CLI: {'Yes' if res.harbor_cli_available else 'No'} | Lean 4: {'Yes' if res.lean_available else 'No'}",
        f"  HF Cached   : {', '.join(res.cached_hf_models) if res.cached_hf_models else 'none'}",
        "--- Selected Adaptive Plan ---",
        f"  Tier / Mode : {plan.tier} -> mode={plan.mode} | model={plan.model_id} | dtype={plan.dtype}",
        f"  CPU / Batch : torch_threads={plan.torch_num_threads} | batch_size={plan.batch_size} | max_new_tokens={plan.max_new_tokens}",
        f"  Stage 3     : sft_steps={plan.sft_steps} | grpo_steps={plan.grpo_steps} | abl_window={plan.abliteration_window_length} | mock_scale={plan.eval_scale}",
        f"  Chain       : backend={plan.chain_backend} | profile={plan.bars_profile} | docker_cap={plan.docker_cpus} CPU / {plan.docker_mem_mb} MB | max_handoff={plan.max_handoff_mb} MB",
    ]
    for r in plan.reasons:
        lines.append(f"  [info] {r}")
    for w in plan.warnings:
        lines.append(f"  [warn] {w}")
    return "\n".join(lines)


__all__ = [
    "AdaptiveExecutionPlan",
    "ChainBackendChoice",
    "DEFAULT_SMALL_CPU_MODELS",
    "DtypeChoice",
    "MODEL_FOOTPRINT_GB",
    "ResolvedRunMode",
    "ResourceTier",
    "SystemResources",
    "compute_adaptive_plan",
    "estimate_model_footprint_gb",
    "format_resource_report",
    "probe_system_resources",
]
