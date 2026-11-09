"""What this machine can hold, and where tensors should live."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass

import psutil
import torch


@dataclass(frozen=True)
class Hardware:
    """A snapshot of the compute device and the memory around it.

    On Apple Silicon, CPU and GPU share one pool, so ``vram_free`` is a
    portion of system RAM and ``ram_free`` is left at zero for the planner.
    Counting both would pin the same bytes twice.
    """

    backend: str
    device: str
    name: str
    vram_total: int | None
    vram_free: int | None
    ram_total: int
    ram_free: int
    processor: str

    def describe(self) -> str:
        parts = [self.processor or platform.processor() or self.backend]
        parts.append(_fmt(self.ram_total) + " RAM")
        if self.backend == "cuda" and self.vram_total:
            parts.append(f"{self.name}, {_fmt(self.vram_total)} VRAM")
        elif self.backend == "mps":
            parts.append("Apple Silicon (unified memory)")
        else:
            parts.append("CPU only")
        return " · ".join(parts)


def detect(device: str | None = None) -> Hardware:
    """Pick CUDA, then MPS, then CPU, unless ``device`` forces one."""
    ram = psutil.virtual_memory()
    processor = _processor_name()
    choice = device or _auto_device()
    backend, torch_device, name, vram_total, vram_free = _device_info(choice)

    ram_total = int(ram.total)
    ram_free = int(ram.available)
    if backend == "mps":
        # One physical pool. The planner spends it as "vram" and does not
        # also fill a RAM cache from the same bytes.
        vram_total = ram_total
        vram_free = ram_free
        ram_free = 0

    return Hardware(
        backend=backend,
        device=torch_device,
        name=name,
        vram_total=vram_total,
        vram_free=vram_free,
        ram_total=ram_total,
        ram_free=ram_free,
        processor=processor,
    )


def default_compute_dtype(hardware: Hardware, requested: str | None = None) -> torch.dtype:
    """Dtype used for matmuls.

    CPU defaults to float16: the weights are half the size, and on the
    machines this was developed on the float16 GEMM was the faster kernel.
    Pass ``float32`` when you want the reference numerics.
    """
    if requested:
        return parse_dtype(requested)
    if hardware.backend == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if hardware.backend == "mps":
        return torch.float16
    return torch.float16


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = name.lower().strip()
    if key not in table:
        known = ", ".join(sorted(table))
        raise ValueError(f"Unknown dtype {name!r}. Use one of: {known}.")
    return table[key]


def dtype_name(dtype: torch.dtype) -> str:
    return {
        torch.float32: "float32",
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }.get(dtype, str(dtype).replace("torch.", ""))


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _device_info(choice: str):
    choice = choice.lower()
    if choice.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
        index = 0
        if ":" in choice:
            index = int(choice.split(":", 1)[1])
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        return "cuda", f"cuda:{index}", props.name, int(total), int(free)
    if choice == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested, but this Mac build of torch cannot use it.")
        return "mps", "mps", "Apple GPU", None, None
    if choice == "cpu":
        return "cpu", "cpu", "CPU", None, None
    raise ValueError(f"Unknown device {choice!r}. Use cuda, mps, or cpu.")


def _processor_name() -> str:
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _fmt(n: int | None) -> str:
    if n is None:
        return "—"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"
