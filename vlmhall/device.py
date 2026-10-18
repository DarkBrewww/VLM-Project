"""Device and dtype selection, fp16 finiteness probe, timing gate, environment logging, VRAM guard.

Ported from smoke_test/smoke_test.py (resolve_device, check_dtype, check_versions and the env dict
in main). SPEC H6 and §0 S1: auto-select CUDA/MPS/CPU, probe fp16 for NaN/inf logits with a
fallback, warn when a CUDA image forward takes more than 1 s, and log the GPU name and VRAM.
PLAN "Backup runner": log torch.cuda.mem_get_info() at start and abort if < 9 GB is free. During a run
(P1-9), MemoryGuard warns once when reserved memory grows > 1 GiB above the post-warm-up level and stops the
run cleanly (between questions) when less than 0.5 GiB of VRAM is free.

VRAM sizes are in GiB (2**30 bytes), the unit nvidia-smi shows as MiB / 1024.
"""

from __future__ import annotations

import logging
import math
import os

# PyTorch reads this when it initializes, so it must be set before the first `import torch`
# (smoke_test.py does the same). It has no effect if torch was already imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import platform
import statistics
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from typing import Any

import numpy as np
import torch

log = logging.getLogger(__name__)

DTYPES: dict[str, torch.dtype] = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
DEVICES = ("auto", "cuda", "mps", "cpu")
TIMING_KINDS = ("image", "text")
SLOW_IMAGE_FORWARD_S = 1.0  # SPEC H6 / S1
MIN_FREE_VRAM_GB = 9.0  # PLAN "Backup runner"
RESERVED_GROWTH_WARN_GIB = 1.0  # MemoryGuard: warn once when reserved grows this far above the post-warm-up level
MIN_FREE_VRAM_RUN_GIB = 0.5  # MemoryGuard: stop the run cleanly below this much free VRAM (sysmem spill, S1)
_GIB = float(2**30)


# --------------------------------------------------------------------------- device and dtype

def resolve_device(name: str = "auto") -> str:
    """Return "cuda", "mps" or "cpu". "auto" picks CUDA, then MPS, then CPU."""
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; choose one of {DEVICES}")
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but torch.cuda.is_available() is False (torch {torch.__version__}, "
                           f"built for CUDA {torch.version.cuda}); a CPU-only wheel or a driver problem?")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available (needs Apple silicon, macOS 12.3+, and an arm64 Python)")
    if name == "cpu":
        log.warning("running on CPU; fine for testing, far too slow for a real run")
    return name


def resolve_dtype(name: str, device: str) -> str:
    """Return a key of DTYPES. "auto" = float16 on cuda/mps, bfloat16 on cpu (CPU fp16 kernels are very slow)."""
    if name == "auto":
        return "bfloat16" if _device_type(device) == "cpu" else "float16"
    if name not in DTYPES:
        raise ValueError(f"unknown dtype {name!r}; choose 'auto' or one of {list(DTYPES)}")
    return name


def _device_type(device: str | torch.device) -> str:
    return str(device).split(":", 1)[0]


def synchronize(device: str | torch.device) -> None:
    """Wait for queued kernels so wall-clock timings are real (no-op on CPU)."""
    kind = _device_type(device)
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


# --------------------------------------------------------------------------- finiteness probe

def _finite_leaves(x: Any) -> Iterator[bool]:
    # bool before numbers: a bool is a finiteness flag (e.g. score["finite"]), not a logit.
    if isinstance(x, bool | np.bool_):
        yield bool(x)
    elif isinstance(x, torch.Tensor):
        if x.numel():
            yield bool(torch.isfinite(x).all())
    elif isinstance(x, np.ndarray):
        if x.size:
            yield bool(np.isfinite(x).all())
    elif isinstance(x, int | float | np.number):
        yield math.isfinite(float(x))
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from _finite_leaves(v)
    elif isinstance(x, list | tuple):
        for v in x:
            yield from _finite_leaves(v)
    else:
        raise TypeError(f"finite_probe: cannot check values of type {type(x).__name__}")


def all_finite(x: Any) -> bool:
    """True if every logit in x is finite. x: tensor, array, number, bool flag, or a list/tuple/dict of them."""
    leaves = list(_finite_leaves(x))
    if not leaves:
        raise ValueError("finite_probe: the probe returned no logits")
    return all(leaves)


def finite_probe(fn: Callable[[str], Any], dtypes: Sequence[str]) -> str:
    """Return the first dtype in `dtypes` for which fn(dtype) gives finite logits.

    fn(dtype_name) runs the warm-up/probe forwards in that dtype (loading or reloading the model as
    needed) and returns their logits. Raises RuntimeError if every dtype gives NaN/inf, which then is
    not a precision issue.
    """
    dtypes = list(dtypes)
    if not dtypes:
        raise ValueError("finite_probe needs at least one dtype")
    unknown = [d for d in dtypes if d not in DTYPES]
    if unknown:
        raise ValueError(f"unknown dtype(s) {unknown}; choose from {list(DTYPES)}")
    for i, name in enumerate(dtypes):
        if all_finite(fn(name)):
            log.info("dtype %s gives finite logits on the probe", name)
            return name
        if i + 1 < len(dtypes):
            log.warning("%s gave NaN/inf logits on the probe: FALLING BACK TO %s", name, dtypes[i + 1])
    raise RuntimeError(f"non-finite logits in every dtype tried {dtypes}; not a precision issue")


# --------------------------------------------------------------------------- timing gate

class TimingGate:
    """Per-forward wall-clock seconds by kind ("image" or "text").

    Logs a WARNING for every CUDA image forward slower than `threshold_s` (SPEC H6, S1: the smoke run
    took 6.5 s per image forward because GPU memory spilled into system RAM).
    """

    def __init__(self, device: str | torch.device, threshold_s: float = SLOW_IMAGE_FORWARD_S) -> None:
        self.device = _device_type(device)
        self.threshold_s = float(threshold_s)
        self.times: dict[str, list[float]] = {k: [] for k in TIMING_KINDS}
        self.n_slow = 0

    def record(self, kind: str, seconds: float) -> bool:
        """Store one forward's time; return True if it tripped the slow-image-forward warning."""
        if kind not in self.times:
            raise ValueError(f"unknown timing kind {kind!r}; choose one of {TIMING_KINDS}")
        seconds = float(seconds)
        self.times[kind].append(seconds)
        slow = self.device == "cuda" and kind == "image" and seconds > self.threshold_s
        if slow:
            self.n_slow += 1
            log.warning("SLOW CUDA image forward: %.3f s > %.1f s (S1: likely GPU memory spilling into system RAM; "
                        "set 'CUDA - Sysmem Fallback Policy' to 'Prefer No Sysmem Fallback' and free VRAM)",
                        seconds, self.threshold_s)
        return slow

    @contextmanager
    def measure(self, kind: str) -> Iterator[None]:
        """Time the enclosed forward, synchronizing the device before and after."""
        synchronize(self.device)
        t0 = time.perf_counter()
        yield
        synchronize(self.device)
        self.record(kind, time.perf_counter() - t0)

    def summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for kind, ts in self.times.items():
            if ts:
                out[kind] = {"n": len(ts), "mean_s": statistics.fmean(ts), "median_s": statistics.median(ts),
                             "max_s": max(ts)}
        out["gate"] = {"device": self.device, "threshold_s": self.threshold_s, "n_slow_image": self.n_slow}
        return out

    def log_summary(self) -> None:
        for kind in TIMING_KINDS:
            ts = self.times[kind]
            if ts:
                log.info("%s forwards on %s: n=%d, mean %.3f s, median %.3f s, max %.3f s", kind, self.device,
                         len(ts), statistics.fmean(ts), statistics.median(ts), max(ts))
        if self.n_slow:
            log.warning("%d CUDA image forward(s) exceeded %.1f s", self.n_slow, self.threshold_s)


# --------------------------------------------------------------------------- environment

def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_versions() -> None:
    """Stop before any download if transformers is older than 5.x (needs from_pretrained(dtype=...))."""
    version = _pkg_version("transformers")
    if version is None or int(version.split(".")[0]) < 5:
        raise RuntimeError(f"transformers {version} is too old for this harness, which needs 5.x "
                           "(from_pretrained(dtype=...), logits_to_keep). Install requirements.txt into .venv.")


def env_info(device: str | None = None, device_index: int = 0) -> dict[str, Any]:
    """Python, platform, torch, CUDA, transformers versions, plus GPU name and VRAM when CUDA is in use.

    GPU fields are filled when device is None or "cuda" and CUDA is available, otherwise None.
    """
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "transformers": _pkg_version("transformers"),
        "datasets": _pkg_version("datasets"),
        "device": device,
        "gpu_name": None,
        "vram_total_gib": None,
        "vram_free_gib": None,
        "max_memory_allocated_gib": None,
        "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }
    if info["cuda_available"] and (device is None or _device_type(device) == "cuda"):
        free, total = torch.cuda.mem_get_info(device_index)
        info.update({
            "gpu_name": torch.cuda.get_device_name(device_index),
            "vram_total_gib": total / _GIB,
            "vram_free_gib": free / _GIB,
            "max_memory_allocated_gib": torch.cuda.max_memory_allocated(device_index) / _GIB,
        })
    return info


def cuda_memory(device_index: int = 0) -> dict[str, float] | None:
    """CUDA memory in GiB on one GPU (None without CUDA).

    allocated_gib / reserved_gib / max_allocated_gib: this process's caching allocator (live tensors, memory it
    holds, the peak since the last reset); free_gib / total_gib: torch.cuda.mem_get_info, device-wide (other
    processes, the display and the CUDA context count too).
    """
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(device_index)
    return {"allocated_gib": torch.cuda.memory_allocated(device_index) / _GIB,
            "reserved_gib": torch.cuda.memory_reserved(device_index) / _GIB,
            "max_allocated_gib": torch.cuda.max_memory_allocated(device_index) / _GIB,
            "free_gib": free / _GIB, "total_gib": total / _GIB}


def format_memory(mem: Mapping[str, float] | None) -> str:
    """One log fragment for a cuda_memory() snapshot ("" for None)."""
    if mem is None:
        return ""
    return (f"alloc {mem['allocated_gib']:.2f} GiB, reserved {mem['reserved_gib']:.2f} GiB, "
            f"peak {mem['max_allocated_gib']:.2f} GiB, free {mem['free_gib']:.2f} of {mem['total_gib']:.2f} GiB")


class VRAMExhausted(RuntimeError):
    """Free VRAM fell below the run minimum (MemoryGuard): stop between questions; written rows are kept."""


MemoryReader = Callable[[int], dict[str, float] | None]


class MemoryGuard:
    """Watches CUDA memory between questions of a run (P1-9; SPEC S1, PLAN "Backup runner").

    ``set_baseline()`` after the warm-up records each GPU's reserved memory. ``check()`` (after every question)
    logs a WARNING once per run when reserved grows more than `growth_warn_gib` above that baseline (a leak or
    allocator fragmentation), and raises VRAMExhausted when a GPU's free VRAM (mem_get_info, device-wide) is
    below `min_free_gib`: past that point Windows spills GPU memory into system RAM and every forward slows
    down (S1). Off CUDA the guard does nothing. `read(device_index)` returns a cuda_memory()-style dict.
    """

    def __init__(self, device: str | torch.device, device_indices: Sequence[int] = (0,), *,
                 growth_warn_gib: float = RESERVED_GROWTH_WARN_GIB, min_free_gib: float = MIN_FREE_VRAM_RUN_GIB,
                 read: MemoryReader | None = None) -> None:
        self.enabled = _device_type(device) == "cuda"
        self.device_indices = [int(i) for i in device_indices]
        self.growth_warn_gib = float(growth_warn_gib)
        self.min_free_gib = float(min_free_gib)
        self.read: MemoryReader = read if read is not None else cuda_memory
        self.baseline: dict[int, float] = {}  # reserved GiB after the warm-up
        self.last: dict[int, dict[str, float]] = {}
        self.max_growth: dict[int, float] = {}
        self.warned_growth = False
        self.n_checks = 0
        self.aborted: str | None = None

    def snapshot(self) -> dict[int, dict[str, float]]:
        """cuda_memory() of every watched GPU ({} when disabled or without CUDA); kept as `last`."""
        if not self.enabled:
            return {}
        snap = {i: m for i in self.device_indices if (m := self.read(i)) is not None}
        self.last = snap
        return snap

    def set_baseline(self) -> dict[int, dict[str, float]]:
        """Record each GPU's reserved memory now (call after the warm-up forwards) and log it."""
        snap = self.snapshot()
        self.baseline = {i: m["reserved_gib"] for i, m in snap.items()}
        for i, m in snap.items():
            log.info("GPU %d memory after warm-up (guard baseline): %s", i, format_memory(m))
        return snap

    def check(self, where: str = "") -> dict[int, dict[str, float]]:
        """Snapshot every watched GPU; warn once on reserved growth; raise VRAMExhausted on low free VRAM."""
        snap = self.snapshot()
        if not snap:
            return snap
        self.n_checks += 1
        at = f" after {where}" if where else ""
        for i, m in snap.items():
            base = self.baseline.setdefault(i, m["reserved_gib"])
            growth = m["reserved_gib"] - base
            self.max_growth[i] = max(self.max_growth.get(i, 0.0), growth)
            if growth > self.growth_warn_gib and not self.warned_growth:
                self.warned_growth = True
                log.warning("GPU MEMORY GROWTH on GPU %d%s: reserved %.2f GiB is %.2f GiB above the post-warm-up "
                            "%.2f GiB (warn above %.1f GiB; a leak or allocator fragmentation; warned once per run). "
                            "%s", i, at, m["reserved_gib"], growth, base, self.growth_warn_gib, format_memory(m))
            if m["free_gib"] < self.min_free_gib:
                self.aborted = (f"only {m['free_gib']:.2f} GiB VRAM free on GPU {i}{at} (minimum "
                                f"{self.min_free_gib:.2f} GiB; {format_memory(m)}): the model no longer fits and "
                                "Windows spills GPU memory into system RAM, so every forward slows down (S1). "
                                "Stopping cleanly; the rows written so far are kept. Free VRAM (close apps that use "
                                "the GPU) and rerun the same command to resume.")
                raise VRAMExhausted(self.aborted)
        return snap

    def summary(self) -> dict[str, Any]:
        """Guard settings and readings for a run's meta.json (GPU indices as string keys)."""
        return {"enabled": self.enabled, "device_indices": list(self.device_indices),
                "growth_warn_gib": self.growth_warn_gib, "min_free_gib": self.min_free_gib,
                "baseline_reserved_gib": {str(i): v for i, v in self.baseline.items()},
                "max_reserved_growth_gib": {str(i): v for i, v in self.max_growth.items()},
                "last": {str(i): dict(m) for i, m in self.last.items()}, "warned_growth": self.warned_growth,
                "n_checks": self.n_checks, "aborted": self.aborted}


def check_free_vram(min_gb: float = MIN_FREE_VRAM_GB, device_index: int = 0) -> float:
    """Log torch.cuda.mem_get_info() and return the free GiB; raise if less than min_gb GiB is free."""
    if not torch.cuda.is_available():
        raise RuntimeError("check_free_vram: CUDA is not available")
    free, total = torch.cuda.mem_get_info(device_index)
    free_gb, total_gb = free / _GIB, total / _GIB
    name = torch.cuda.get_device_name(device_index)
    log.info("GPU %s: %.2f GiB free of %.2f GiB", name, free_gb, total_gb)
    if free_gb < min_gb:
        raise RuntimeError(
            f"only {free_gb:.2f} GiB of {total_gb:.2f} GiB VRAM free on {name}; this run needs >= {min_gb:.2f} GiB. "
            "Close Chrome, games and video players (the GPU also drives the display), or move the run to "
            "another machine (docs/PLAN.md 'Backup runner').")
    return free_gb
