"""Reporting and measurements shared by the standalone PR #51878 checkers."""

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], stderr=subprocess.STDOUT
    ).decode()


def metadata():
    import sglang
    import torch

    root = Path(sglang.__file__).resolve().parents[2]
    diff = git(root, "diff", "HEAD", "--", "python")
    try:
        torch_npu_version = importlib.metadata.version("torch-npu")
    except importlib.metadata.PackageNotFoundError:
        torch_npu_version = None
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_npu": torch_npu_version,
        "checkout": str(root),
        "sha": git(root, "rev-parse", "HEAD").strip(),
        "branch": git(root, "branch", "--show-current").strip(),
        "git_status": git(root, "status", "--short"),
        "python_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
                "SGLANG_HICACHE_HOST_MEM_BACKEND",
                "ASCEND_RT_VISIBLE_DEVICES",
                "ASCEND_VISIBLE_DEVICES",
                "ASCEND_HOME_PATH",
            )
        },
    }


def init_npu(device):
    import torch
    import torch_npu

    require(torch.npu.is_available(), "An Ascend NPU and torch_npu are required")
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    info = metadata()
    info.update(
        torch_npu=torch_npu.__version__, device=torch.npu.get_device_name(device)
    )
    try:
        info["npu_smi"] = subprocess.check_output(
            ["npu-smi", "info"], stderr=subprocess.STDOUT, timeout=30
        ).decode()
    except (OSError, subprocess.SubprocessError) as exc:
        info["npu_smi_unavailable"] = str(exc)
    return info


@contextlib.contextmanager
def report(path, kind, args):
    result = {"checker": kind, "arguments": vars(args), "status": "running"}
    try:
        yield result
        result.setdefault("status", "passed")
        if result["status"] == "running":
            result["status"] = "passed"
    except BaseException as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"{result['status']}: {target}", flush=True)


def storage_bytes(tensors):
    # Count allocations once even when several tensor views share storage.
    return sum(
        dict(
            (
                (t.device.type, t.untyped_storage().data_ptr()),
                t.untyped_storage().nbytes(),
            )
            for t in tensors
        ).values()
    )


def host_snapshot():
    import torch

    metrics = {}
    for path, fields in (
        ("/proc/self/smaps_rollup", {"Rss"}),
        ("/proc/self/status", {"VmLck", "VmPin"}),
    ):
        for line in Path(path).read_text().splitlines():
            name, _, value = line.partition(":")
            if name in fields:
                metrics[name] = int(value.split()[0]) * 1024
    stats = getattr(torch.npu.memory, "host_memory_stats", None)
    if stats is not None:
        try:
            counters = stats()
            for name in ("allocated_bytes.current", "active_bytes.current"):
                if name in counters:
                    metrics[name] = counters[name]
        except (AttributeError, RuntimeError) as exc:
            metrics["allocator_counter_error"] = str(exc)
    return metrics


def delta(before, after):
    return {
        name: value - before[name]
        for name, value in after.items()
        if isinstance(value, (int, float))
        and isinstance(before.get(name), (int, float))
    }
