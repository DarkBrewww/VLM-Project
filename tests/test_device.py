"""vlmhall.device: device/dtype selection, finiteness probe, timing gate, env info, VRAM guard (SPEC H6, S1).

No GPU is touched: CUDA/MPS availability and memory queries are monkeypatched.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from vlmhall import device as dev

GIB = 2**30


@pytest.fixture
def no_accel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch):
    """Pretend a CUDA GPU exists; returns a dict whose 'free' entry (bytes) a test can change."""
    state = {"free": 10 * GIB, "total": 12 * GIB}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index=0: (state["free"], state["total"]))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "Fake RTX 5070 Ti Laptop")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda index=0: 3 * GIB)
    return state


# --------------------------------------------------------------------------- resolve_device / resolve_dtype

def test_auto_falls_back_to_cpu(no_accel: None, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="vlmhall.device")
    assert dev.resolve_device("auto") == "cpu"
    assert any("CPU" in r.getMessage() for r in caplog.records)


def test_auto_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert dev.resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert dev.resolve_device("auto") == "mps"


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_explicit_unavailable_device_raises(no_accel: None, name: str) -> None:
    with pytest.raises(RuntimeError, match=name.upper()):
        dev.resolve_device(name)


def test_unknown_device_raises() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        dev.resolve_device("tpu")


@pytest.mark.parametrize(("device", "expected"), [("cuda", "float16"), ("cuda:0", "float16"), ("mps", "float16"),
                                                  ("cpu", "bfloat16")])
def test_resolve_dtype_auto(device: str, expected: str) -> None:
    assert dev.resolve_dtype("auto", device) == expected
    assert expected in dev.DTYPES


def test_resolve_dtype_explicit_and_unknown() -> None:
    assert dev.resolve_dtype("float32", "cuda") == "float32"
    assert dev.DTYPES["bfloat16"] is torch.bfloat16
    with pytest.raises(ValueError, match="unknown dtype"):
        dev.resolve_dtype("int8", "cuda")


# --------------------------------------------------------------------------- finite_probe

def test_finite_probe_keeps_fp16_when_finite() -> None:
    calls: list[str] = []

    def fn(dtype: str) -> torch.Tensor:
        calls.append(dtype)
        return torch.tensor([1.0, -2.0, 3.0], dtype=dev.DTYPES[dtype])

    assert dev.finite_probe(fn, ["float16", "float32"]) == "float16"
    assert calls == ["float16"]


def test_finite_probe_falls_back_on_nan(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="vlmhall.device")
    calls: list[str] = []

    def fn(dtype: str) -> list[torch.Tensor]:  # two probe forwards; fp16 overflows on the second
        calls.append(dtype)
        bad = float("nan") if dtype == "float16" else 0.5
        return [torch.zeros(4), torch.tensor([1.0, bad])]

    assert dev.finite_probe(fn, ["float16", "bfloat16", "float32"]) == "bfloat16"
    assert calls == ["float16", "bfloat16"]
    assert any("FALLING BACK TO bfloat16" in r.getMessage() for r in caplog.records)


def test_finite_probe_raises_when_no_dtype_is_finite() -> None:
    with pytest.raises(RuntimeError, match="not a precision issue"):
        dev.finite_probe(lambda d: np.array([np.inf, 0.0]), ["float16", "float32"])


def test_finite_probe_input_validation() -> None:
    with pytest.raises(ValueError):
        dev.finite_probe(lambda d: 0.0, [])
    with pytest.raises(ValueError, match="unknown dtype"):
        dev.finite_probe(lambda d: 0.0, ["fp8"])
    with pytest.raises(ValueError, match="no logits"):
        dev.finite_probe(lambda d: torch.empty(0), ["float16"])
    with pytest.raises(TypeError):
        dev.finite_probe(lambda d: "nan", ["float16"])


def test_all_finite_leaf_types() -> None:
    assert dev.all_finite({"yes_logit": 1.5, "no_logit": -0.5, "logits": np.ones(3, dtype=np.float16)})
    assert not dev.all_finite((1.0, float("-inf")))
    assert dev.all_finite(True) and not dev.all_finite(False)  # a bool is a finiteness flag, not a logit
    assert not dev.all_finite([{"finite": True}, {"finite": np.bool_(False)}])
    assert not dev.all_finite(torch.tensor([65504.0]).half() * 2)  # fp16 overflow -> inf


# --------------------------------------------------------------------------- TimingGate

@pytest.mark.parametrize(("device", "kind", "seconds", "warns"), [
    ("cuda", "image", 1.5, True),
    ("cuda:0", "image", 6.5, True),
    ("cuda", "image", 1.0, False),  # strictly greater than 1 s
    ("cuda", "image", 0.3, False),
    ("cuda", "text", 3.0, False),
    ("cpu", "image", 5.0, False),
    ("mps", "image", 5.0, False),
])
def test_timing_gate_warns_only_for_slow_cuda_image(caplog: pytest.LogCaptureFixture, device: str, kind: str,
                                                    seconds: float, warns: bool) -> None:
    caplog.set_level(logging.WARNING, logger="vlmhall.device")
    gate = dev.TimingGate(device)
    assert gate.record(kind, seconds) is warns
    slow_logs = [r for r in caplog.records if r.levelno == logging.WARNING and "SLOW CUDA image" in r.getMessage()]
    assert len(slow_logs) == int(warns)
    assert gate.n_slow == int(warns)
    assert gate.times[kind] == [seconds]


def test_timing_gate_summary_and_measure() -> None:
    gate = dev.TimingGate("cuda")
    for s in (0.2, 0.4, 2.0):
        gate.record("image", s)
    gate.record("text", 0.1)
    summ = gate.summary()
    assert summ["image"]["n"] == 3 and summ["image"]["max_s"] == 2.0
    assert summ["image"]["median_s"] == 0.4
    assert summ["image"]["mean_s"] == pytest.approx((0.2 + 0.4 + 2.0) / 3)
    assert summ["text"]["n"] == 1
    assert summ["gate"] == {"device": "cuda", "threshold_s": 1.0, "n_slow_image": 1}
    with pytest.raises(ValueError, match="unknown timing kind"):
        gate.record("Image", 0.1)

    cpu_gate = dev.TimingGate("cpu")
    with cpu_gate.measure("text"):
        sum(range(1000))
    assert len(cpu_gate.times["text"]) == 1 and cpu_gate.times["text"][0] >= 0.0
    assert "image" not in cpu_gate.summary()


# --------------------------------------------------------------------------- env_info / check_free_vram

ENV_KEYS = {"python", "platform", "torch", "cuda", "cuda_available", "transformers", "gpu_name", "vram_total_gib",
            "vram_free_gib", "max_memory_allocated_gib"}


def test_env_info_without_gpu(no_accel: None) -> None:
    info = dev.env_info("cpu")
    assert ENV_KEYS <= set(info)
    assert info["torch"] == torch.__version__
    assert info["cuda_available"] is False and info["gpu_name"] is None and info["vram_free_gib"] is None
    assert info["transformers"] is not None


def test_env_info_with_fake_gpu(fake_cuda: dict) -> None:
    info = dev.env_info("cuda")
    assert info["gpu_name"] == "Fake RTX 5070 Ti Laptop"
    assert info["vram_total_gib"] == 12.0 and info["vram_free_gib"] == 10.0
    assert info["max_memory_allocated_gib"] == 3.0
    assert dev.env_info("cpu")["gpu_name"] is None  # GPU fields only for CUDA runs


def test_check_free_vram_raises_below_threshold(fake_cuda: dict) -> None:
    fake_cuda["free"] = 8 * GIB
    with pytest.raises(RuntimeError, match=r"only 8\.00 GiB of 12\.00 GiB VRAM free .*>= 9\.00 GiB"):
        dev.check_free_vram(9.0)


def test_check_free_vram_passes_at_or_above_threshold(fake_cuda: dict) -> None:
    assert dev.check_free_vram(9.0) == 10.0
    fake_cuda["free"] = 9 * GIB
    assert dev.check_free_vram(9.0) == 9.0


def test_check_free_vram_needs_cuda(no_accel: None) -> None:
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        dev.check_free_vram(9.0)


# --------------------------------------------------------------------------- cuda_memory / MemoryGuard (P1-9)

def mem(reserved: float, free: float, allocated: float = 7.0) -> dict[str, float]:
    return {"allocated_gib": allocated, "reserved_gib": reserved, "max_allocated_gib": allocated + 0.05,
            "free_gib": free, "total_gib": 11.94}


class Readings:
    """A fake cuda_memory(): per GPU, a list of snapshots consumed one per call (the last one repeats)."""

    def __init__(self, per_gpu: dict[int, list[dict[str, float]]]) -> None:
        self.per_gpu = {i: list(v) for i, v in per_gpu.items()}
        self.calls: list[int] = []

    def __call__(self, index: int = 0) -> dict[str, float] | None:
        self.calls.append(index)
        seq = self.per_gpu[index]
        return seq.pop(0) if len(seq) > 1 else seq[0]


def test_cuda_memory_and_format(fake_cuda: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index=0: 7 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=0: 7.5 * GIB)
    m = dev.cuda_memory(0)
    assert m == {"allocated_gib": 7.0, "reserved_gib": 7.5, "max_allocated_gib": 3.0, "free_gib": 10.0,
                 "total_gib": 12.0}
    assert dev.format_memory(m) == ("alloc 7.00 GiB, reserved 7.50 GiB, peak 3.00 GiB, free 10.00 of "
                                    "12.00 GiB")
    assert dev.format_memory(None) == ""


def test_cuda_memory_none_without_cuda(no_accel: None) -> None:
    assert dev.cuda_memory() is None


def test_memory_guard_does_nothing_off_cuda() -> None:
    read = Readings({0: [mem(7.0, 0.0)]})  # would abort if it were read
    for device in ("cpu", "mps"):
        guard = dev.MemoryGuard(device, read=read)
        assert guard.set_baseline() == {} and guard.check("q1") == {}
        assert guard.summary()["enabled"] is False and guard.summary()["n_checks"] == 0
    assert read.calls == []


def test_memory_guard_flat_memory_is_quiet(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vlmhall.device")
    guard = dev.MemoryGuard("cuda", read=Readings({0: [mem(7.10, 3.6)]}))
    guard.set_baseline()
    for q in range(50):
        assert guard.check(f"q{q}") == {0: mem(7.10, 3.6)}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    s = guard.summary()
    assert s["baseline_reserved_gib"] == {"0": 7.10} and s["max_reserved_growth_gib"] == {"0": 0.0}
    assert (s["n_checks"], s["warned_growth"], s["aborted"]) == (50, False, None)
    assert s["last"] == {"0": mem(7.10, 3.6)}
    assert any("guard baseline" in r.getMessage() for r in caplog.records)


def test_memory_guard_warns_once_on_reserved_growth(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="vlmhall.device")
    seq = [mem(7.10, 3.6), mem(8.10, 2.6), mem(8.20, 2.5), mem(9.5, 1.2), mem(10.0, 0.9)]
    guard = dev.MemoryGuard("cuda", read=Readings({0: seq}))
    guard.set_baseline()  # 7.10
    guard.check("q1")  # +1.00: not above the 1 GiB line
    assert not caplog.records
    for q in ("q2", "q3", "q4"):  # +1.10, +2.40, +2.90: one warning only
        guard.check(q)
    warns = [r for r in caplog.records if "GPU MEMORY GROWTH" in r.getMessage()]
    assert len(warns) == 1 and "after q2" in warns[0].getMessage() and "1.10 GiB above" in warns[0].getMessage()
    s = guard.summary()
    assert s["warned_growth"] is True and s["max_reserved_growth_gib"]["0"] == pytest.approx(2.9)
    assert s["aborted"] is None  # 0.9 GiB free is still above 0.5


def test_memory_guard_aborts_below_min_free() -> None:
    guard = dev.MemoryGuard("cuda", read=Readings({0: [mem(7.1, 3.6), mem(7.1, 0.5), mem(14.15, 0.0)]}))
    guard.set_baseline()
    guard.check("adversarial q1657")  # exactly 0.5 GiB free: fine
    with pytest.raises(dev.VRAMExhausted, match=r"only 0\.00 GiB VRAM free on GPU 0 after adversarial q1658") as e:
        guard.check("adversarial q1658")
    assert isinstance(e.value, RuntimeError)
    assert "rerun the same command to resume" in str(e.value) and "system RAM" in str(e.value)
    assert guard.summary()["aborted"] == str(e.value) and guard.warned_growth is True  # 14.15 - 7.1 > 1


def test_memory_guard_watches_every_gpu_and_custom_limits() -> None:
    read = Readings({0: [mem(4.0, 10.0)], 1: [mem(4.0, 10.0), mem(4.0, 10.0), mem(4.0, 1.5)]})
    guard = dev.MemoryGuard("cuda:0", [0, 1], growth_warn_gib=2.0, min_free_gib=2.0, read=read)
    guard.set_baseline()
    assert set(guard.check("q1")) == {0, 1}
    with pytest.raises(dev.VRAMExhausted, match="on GPU 1"):
        guard.check("q2")
    assert read.calls == [0, 1, 0, 1, 0, 1]
    s = guard.summary()
    assert s["device_indices"] == [0, 1] and (s["growth_warn_gib"], s["min_free_gib"]) == (2.0, 2.0)
    assert set(s["baseline_reserved_gib"]) == {"0", "1"}
    # without a baseline the first check sets it (no spurious growth warning)
    lazy = dev.MemoryGuard("cuda", read=Readings({0: [mem(9.0, 2.0)]}))
    lazy.check("q1")
    assert lazy.baseline == {0: 9.0} and lazy.warned_growth is False
    assert (dev.RESERVED_GROWTH_WARN_GIB, dev.MIN_FREE_VRAM_RUN_GIB) == (1.0, 0.5)


def test_check_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev, "_pkg_version", lambda name: "5.17.0")
    dev.check_versions()
    monkeypatch.setattr(dev, "_pkg_version", lambda name: "4.57.1")
    with pytest.raises(RuntimeError, match="too old"):
        dev.check_versions()
