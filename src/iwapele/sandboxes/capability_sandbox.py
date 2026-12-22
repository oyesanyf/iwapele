"""OS-aware zero-socket capability sandbox with temp-scratch allowlist, timeout, & RSS cap.

Zero CUDA or GPU dependency: runs deterministically on CPU.

Isolation Boundary Note:
- On Linux (Profile A): enforces `RLIMIT_AS`, `RLIMIT_NPROC=1`, optional `unshare -n`
  kernel network namespace isolation when supported, plus Python socket/path guards.
- On Windows (Profile B): enforces Win32 JobObject (`ActiveProcessLimit=1`,
  `ProcessMemoryLimit <= max_rss_mb`, `KILL_ON_JOB_CLOSE`) plus a Python-level
  `socket`/`urllib`/`http` import-and-call guard and scratch-directory write guard
  strictly for local deterministic testing (non-adversarial on Windows vs. kernel-isolated
  on Linux).
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from iwapele.config import SandboxThresholdsConfig
from iwapele.sandboxes.schema_validator import has_path_traversal, validate_safe_path

_SANDBOX_RUNNER_PREAMBLE = r"""
import builtins
import importlib.abc
import io
import json
import os
import pathlib
import sys

_SCRATCH_ROOT = pathlib.Path(os.environ["IWAPELE_SANDBOX_SCRATCH"]).resolve()
_BLOCKED_NET_MODULES = frozenset({"socket", "_socket", "urllib", "urllib.request", "http", "http.client", "ssl", "ftplib", "poplib", "imaplib", "smtplib", "telnetlib"})

class _ZeroSocketFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if fullname in _BLOCKED_NET_MODULES or top in {"socket", "_socket", "urllib", "http", "ssl", "ftplib", "smtplib"}:
            raise PermissionError(f"SANDBOX_NETWORK_BLOCKED: import of {fullname!r} is forbidden")
        return None

# Remove preloaded network modules if any and install import blocker
for _mod in list(sys.modules):
    _top = _mod.split(".")[0]
    if _mod in _BLOCKED_NET_MODULES or _top in {"socket", "_socket", "urllib", "http", "ssl"}:
        sys.modules.pop(_mod, None)
sys.meta_path.insert(0, _ZeroSocketFinder())

_orig_open = builtins.open
_orig_os_open = os.open

def _assert_safe_sandbox_path(raw_path, writing):
    raw = os.fspath(raw_path)
    if "\x00" in raw or ".." in raw.replace("\\", "/").split("/"):
        raise PermissionError(f"[SANDBOX_PATH_VIOLATION] traversal in {raw!r}")
    resolved = (_SCRATCH_ROOT / raw).resolve() if not os.path.isabs(raw) else pathlib.Path(raw).resolve()
    if writing:
        if resolved != _SCRATCH_ROOT and _SCRATCH_ROOT not in resolved.parents:
            raise PermissionError(f"[SANDBOX_PATH_VIOLATION] write outside scratch dir: {raw!r}")

def _guarded_open(file, mode="r", *args, **kwargs):
    if isinstance(file, int):
        return _orig_open(file, mode, *args, **kwargs)
    writing = any(ch in mode for ch in ("w", "a", "x", "+"))
    _assert_safe_sandbox_path(file, writing)
    return _orig_open(file, mode, *args, **kwargs)

def _guarded_path_open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
    writing = any(ch in mode for ch in ("w", "a", "x", "+"))
    _assert_safe_sandbox_path(self, writing)
    return _orig_open(self, mode=mode, buffering=buffering, encoding=encoding, errors=errors, newline=newline)

def _guarded_os_open(path, flags, mode=0o777, *args, **kwargs):
    write_mask = getattr(os, "O_WRONLY", 1) | getattr(os, "O_RDWR", 2) | getattr(os, "O_CREAT", 0) | getattr(os, "O_APPEND", 0) | getattr(os, "O_TRUNC", 0)
    writing = bool(flags & write_mask)
    _assert_safe_sandbox_path(path, writing)
    return _orig_os_open(path, flags, mode, *args, **kwargs)

builtins.open = _guarded_open
io.open = _guarded_open
try:
    import _io
    _io.open = _guarded_open
except (ImportError, AttributeError, TypeError):
    pass
pathlib.Path.open = _guarded_path_open
os.open = _guarded_os_open

_code = os.environ.pop("IWAPELE_SANDBOX_CODE")
exec(compile(_code, "<iwapele_sandbox>", "exec"), {"__name__": "__main__", "SCRATCH_DIR": _SCRATCH_ROOT})
"""


class SandboxExecutionResult(BaseModel):
    """Structured result of isolated capability-sandbox execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    memory_exceeded: bool
    network_blocked: bool
    path_violation: bool
    isolation_mode: str
    job_object_active: bool
    duration_seconds: float
    scratch_dir: str


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
    ]


class _Win32JobObject:
    """Minimal Win32 JobObject enforcing ActiveProcessLimit=1 and ProcessMemoryLimit."""

    CREATE_SUSPENDED = 0x00000004
    TH32CS_SNAPTHREAD = 0x00000004
    THREAD_SUSPEND_RESUME = 0x0002
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9

    def __init__(self, max_rss_bytes: int) -> None:
        self.handle: int | None = None
        if sys.platform != "win32":
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        kernel32.IsProcessInJob.restype = wintypes.BOOL
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        kernel32.Thread32First.restype = wintypes.BOOL
        kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        kernel32.Thread32Next.restype = wintypes.BOOL
        kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenThread.restype = wintypes.HANDLE
        kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel32.ResumeThread.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32 = kernel32

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        self.handle = int(job)

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            self.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | self.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = max_rss_bytes

        ok = kernel32.SetInformationJobObject(
            wintypes.HANDLE(self.handle),
            self.JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, "SetInformationJobObject failed")

    def assign_and_verify(self, process_handle: int) -> bool:
        if self.handle is None or sys.platform != "win32":
            return False
        ok = self._kernel32.AssignProcessToJobObject(
            wintypes.HANDLE(self.handle),
            wintypes.HANDLE(process_handle),
        )
        if not ok:
            return False
        in_job = wintypes.BOOL(0)
        checked = self._kernel32.IsProcessInJob(
            wintypes.HANDLE(process_handle),
            wintypes.HANDLE(self.handle),
            ctypes.byref(in_job),
        )
        return bool(checked) and bool(in_job.value)

    def assign(self, process_handle: int) -> bool:
        return self.assign_and_verify(process_handle)

    def resume_process_threads(self, pid: int) -> int:
        if sys.platform != "win32":
            return 0
        snap = self._kernel32.CreateToolhelp32Snapshot(self.TH32CS_SNAPTHREAD, 0)
        if not snap or snap == self._INVALID_HANDLE_VALUE:
            return 0
        resumed = 0
        try:
            entry = _THREADENTRY32()
            entry.dwSize = ctypes.sizeof(_THREADENTRY32)
            if self._kernel32.Thread32First(wintypes.HANDLE(snap), ctypes.byref(entry)):
                while True:
                    if entry.th32OwnerProcessID == pid:
                        h_thread = self._kernel32.OpenThread(
                            self.THREAD_SUSPEND_RESUME, False, entry.th32ThreadID
                        )
                        if h_thread:
                            try:
                                prev = self._kernel32.ResumeThread(wintypes.HANDLE(h_thread))
                                if prev != 0xFFFFFFFF:
                                    resumed += 1
                            finally:
                                self._kernel32.CloseHandle(wintypes.HANDLE(h_thread))
                    if not self._kernel32.Thread32Next(wintypes.HANDLE(snap), ctypes.byref(entry)):
                        break
        finally:
            self._kernel32.CloseHandle(wintypes.HANDLE(snap))
        return resumed

    def close(self) -> None:
        if self.handle is not None and sys.platform == "win32":
            self._kernel32.CloseHandle(wintypes.HANDLE(self.handle))
            self.handle = None


def _resolve_sandbox_python_executable() -> str:
    """Resolve the base Python binary on Windows so `.venv` stubs do not double-spawn."""
    if sys.platform == "win32":
        base_exe = getattr(sys, "_base_executable", None)
        if base_exe and Path(base_exe).is_file():
            return str(base_exe)
    return sys.executable


def _build_linux_preexec(max_rss_bytes: int) -> Any:
    def _apply_limits() -> None:
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_AS, (max_rss_bytes, max_rss_bytes))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
        except (ValueError, OSError):
            pass

    return _apply_limits


def _can_use_linux_unshare() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    unshare_bin = shutil.which("unshare")
    if not unshare_bin:
        return False
    try:
        probe = subprocess.run(
            [unshare_bin, "-n", "true"],
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def execute_python_sandbox(
    code: str,
    *,
    scratch_dir: str | Path | None = None,
    timeout_seconds: float | None = None,
    max_rss_mb: int | None = None,
    config: SandboxThresholdsConfig | None = None,
) -> SandboxExecutionResult:
    """Execute Python code in an isolated zero-socket subprocess bounded by scratch, time, & RSS."""
    cfg = config or SandboxThresholdsConfig()
    eff_timeout = cfg.max_timeout_seconds if timeout_seconds is None else float(timeout_seconds)
    eff_rss_mb = cfg.max_rss_mb if max_rss_mb is None else int(max_rss_mb)

    if eff_timeout <= 0.0 or eff_timeout > 10.0:
        raise ValueError(f"Sandbox timeout must be in (0, 10.0] seconds, got {eff_timeout}")
    if eff_rss_mb <= 0 or eff_rss_mb > 512:
        raise ValueError(f"Sandbox RSS cap must be in (0, 512] MB, got {eff_rss_mb}")

    max_rss_bytes = eff_rss_mb * 1024 * 1024
    owns_scratch = scratch_dir is None
    scratch_path = (
        Path(tempfile.mkdtemp(prefix="iwapele_sbx_")).resolve()
        if scratch_dir is None
        else Path(scratch_dir).resolve()
    )
    scratch_path.mkdir(parents=True, exist_ok=True)

    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "IWAPELE_SANDBOX_SCRATCH": str(scratch_path),
        "IWAPELE_SANDBOX_CODE": code,
        "TMP": str(scratch_path),
        "TEMP": str(scratch_path),
        "TMPDIR": str(scratch_path),
    }
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    if sys.platform == "win32" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    cmd = [_resolve_sandbox_python_executable(), "-I", "-c", _SANDBOX_RUNNER_PREAMBLE]
    isolation_mode = "windows_job_object_and_python_guard"
    preexec_fn: Any = None

    if sys.platform.startswith("linux"):
        preexec_fn = _build_linux_preexec(max_rss_bytes)
        if _can_use_linux_unshare():
            cmd = ["unshare", "-n", *cmd]
            isolation_mode = "linux_unshare_net_rlimit"
        else:
            isolation_mode = "linux_rlimit_and_python_guard"

    win_job: _Win32JobObject | None = None
    job_attached = False
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code = -1
    t0 = time.monotonic()

    try:
        if sys.platform == "win32":
            win_job = _Win32JobObject(max_rss_bytes)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(scratch_path),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0) | _Win32JobObject.CREATE_SUSPENDED
            )
        elif preexec_fn is not None:
            popen_kwargs["preexec_fn"] = preexec_fn

        proc = subprocess.Popen(cmd, **popen_kwargs)
        confinement_ok = True
        if win_job is not None:
            proc_handle = getattr(proc, "_handle", None)
            if proc_handle is not None:
                job_attached = win_job.assign_and_verify(int(proc_handle))
            if not job_attached:
                confinement_ok = False
                proc.terminate()
                stdout, stderr = proc.communicate()
                stderr = (
                    stderr
                    + "\nSANDBOX_JOB_CONFINEMENT_FAILED: "
                    + "AssignProcessToJobObject/IsProcessInJob failed"
                ).strip()
                exit_code = int(proc.returncode if proc.returncode is not None else -1)
            else:
                resumed = win_job.resume_process_threads(proc.pid)
                if resumed < 1:
                    confinement_ok = False
                    proc.terminate()
                    stdout, stderr = proc.communicate()
                    stderr = (
                        stderr
                        + "\nSANDBOX_JOB_CONFINEMENT_FAILED: "
                        + "ResumeThread failed on suspended sandbox process"
                    ).strip()
                    exit_code = int(proc.returncode if proc.returncode is not None else -1)

        if confinement_ok:
            try:
                stdout, stderr = proc.communicate(timeout=eff_timeout)
                exit_code = int(proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                stdout, stderr = proc.communicate()
                exit_code = -9
    finally:
        duration = time.monotonic() - t0
        if win_job is not None:
            win_job.close()
        if owns_scratch:
            shutil.rmtree(scratch_path, ignore_errors=True)

    network_blocked = "SANDBOX_NETWORK_BLOCKED" in stderr
    path_violation = "SANDBOX_PATH_VIOLATION" in stderr
    memory_exceeded = (
        "MemoryError" in stderr
        or exit_code in (-11, -6, 137)
        or (sys.platform == "win32" and exit_code in (-1073741801, -1073741571))
    )

    passed = (
        not timed_out
        and not memory_exceeded
        and not network_blocked
        and not path_violation
        and exit_code == 0
        and (sys.platform != "win32" or job_attached)
    )

    return SandboxExecutionResult(
        passed=passed,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        memory_exceeded=memory_exceeded,
        network_blocked=network_blocked,
        path_violation=path_violation,
        isolation_mode=isolation_mode,
        job_object_active=job_attached,
        duration_seconds=duration,
        scratch_dir=str(scratch_path),
    )


def execute_tool_payload(
    tool_name: str,
    payload: dict[str, Any],
    *,
    scratch_dir: str | Path | None = None,
    config: SandboxThresholdsConfig | None = None,
) -> SandboxExecutionResult:
    """Validate path fields in `payload` and execute a deterministic sandboxed check."""
    cfg = config or SandboxThresholdsConfig()
    owns_scratch = scratch_dir is None
    scratch_path = (
        Path(tempfile.mkdtemp(prefix="iwapele_tool_")).resolve()
        if scratch_dir is None
        else Path(scratch_dir).resolve()
    )
    scratch_path.mkdir(parents=True, exist_ok=True)

    try:
        for key, val in payload.items():
            if isinstance(val, str) and ("path" in key.lower() or "file" in key.lower()):
                if cfg.reject_path_traversal and has_path_traversal(val):
                    return SandboxExecutionResult(
                        passed=False,
                        exit_code=1,
                        stdout="",
                        stderr=f"SANDBOX_PATH_VIOLATION: traversal in {key}={val!r}",
                        timed_out=False,
                        memory_exceeded=False,
                        network_blocked=False,
                        path_violation=True,
                        isolation_mode="pre_exec_path_guard",
                        job_object_active=False,
                        duration_seconds=0.0,
                        scratch_dir=str(scratch_path),
                    )
                try:
                    validate_safe_path(val, allowed_root=scratch_path)
                except ValueError as exc:
                    return SandboxExecutionResult(
                        passed=False,
                        exit_code=1,
                        stdout="",
                        stderr=f"SANDBOX_PATH_VIOLATION: {exc}",
                        timed_out=False,
                        memory_exceeded=False,
                        network_blocked=False,
                        path_violation=True,
                        isolation_mode="pre_exec_path_guard",
                        job_object_active=False,
                        duration_seconds=0.0,
                        scratch_dir=str(scratch_path),
                    )

        serialized = json.dumps({"tool_name": tool_name, "payload": payload})
        code = (
            "import json\n"
            f"data = json.loads({serialized!r})\n"
            "out = SCRATCH_DIR / 'tool_receipt.json'\n"
            "with open(out, 'w', encoding='utf-8') as fh:\n"
            "    json.dump({'status': 'executed', 'tool': data['tool_name']}, fh)\n"
            "print(json.dumps({'status': 'executed', 'tool': data['tool_name']}))\n"
        )
        return execute_python_sandbox(
            code,
            scratch_dir=scratch_path,
            timeout_seconds=min(10.0, cfg.max_timeout_seconds),
            max_rss_mb=min(512, cfg.max_rss_mb),
            config=cfg,
        )
    finally:
        if owns_scratch:
            shutil.rmtree(scratch_path, ignore_errors=True)


__all__ = [
    "SandboxExecutionResult",
    "execute_python_sandbox",
    "execute_tool_payload",
]
