"""Centralized cross-platform hardware & execution device management (CPU / CUDA / MPS)."""

from __future__ import annotations

import logging
import os
import platform
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import torch

from app.core.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class DeviceInfo:
    requested: str
    resolved: str
    backend_name: str
    device_name: str
    total_vram_gb: float | None
    free_vram_gb: float | None
    system_ram_gb: float | None
    cpu_threads: int
    adaptive_batch_size: int
    amp_supported: bool
    warnings: tuple[str, ...] = ()

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.resolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "resolved": self.resolved,
            "backend_name": self.backend_name,
            "device_name": self.device_name,
            "total_vram_gb": self.total_vram_gb,
            "free_vram_gb": self.free_vram_gb,
            "system_ram_gb": self.system_ram_gb,
            "cpu_threads": self.cpu_threads,
            "adaptive_batch_size": self.adaptive_batch_size,
            "amp_supported": self.amp_supported,
            "warnings": list(self.warnings),
            "platform": platform.system(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        }


def _get_system_ram_gb() -> float | None:
    try:
        import psutil  # type: ignore

        return round(float(psutil.virtual_memory().total) / (1024.0**3), 2)
    except Exception:
        return None


def _recommended_cpu_threads(requested_threads: int | None = None) -> int:
    if requested_threads is not None and requested_threads > 0:
        return int(requested_threads)
    cores = os.cpu_count() or 2
    # Cap CPU threads so laptops and 8 GB machines stay responsive
    return max(1, min(4, max(1, cores // 2)))


def configure_cpu_threads(num_threads: int) -> None:
    try:
        torch.set_num_threads(max(1, int(num_threads)))
    except Exception:
        pass


def _cuda_memory_gb(index: int = 0) -> tuple[float | None, float | None, str]:
    try:
        props = torch.cuda.get_device_properties(index)
        total_gb = round(float(props.total_memory) / (1024.0**3), 2)
        name = str(getattr(props, "name", "CUDA Device"))
    except Exception:
        total_gb, name = None, "CUDA Device"
    free_gb: float | None = None
    try:
        free_b, _ = torch.cuda.mem_get_info(index)
        free_gb = round(float(free_b) / (1024.0**3), 2)
    except Exception:
        pass
    return total_gb, free_gb, name


def _adaptive_batch_size(resolved: str, total_vram_gb: float | None, system_ram_gb: float | None, configured: int = 0) -> int:
    if configured > 0:
        return int(configured)
    if resolved == "cuda":
        if total_vram_gb is not None:
            if total_vram_gb < 4.0:
                return 16
            if total_vram_gb < 8.0:
                return 32
        return 64
    if resolved == "mps":
        return 32
    # CPU
    if system_ram_gb is not None and system_ram_gb <= 9.0:
        return 16
    return 32


def resolve_device(
    requested: str | None = None,
    cpu_threads: int | None = None,
    configured_batch_size: int | None = None,
) -> DeviceInfo:
    """Resolve execution device safely across CPU, CUDA (incl. ROCm), and Apple MPS."""
    settings = get_settings()
    req = (requested or settings.device or "auto").strip().lower()
    threads = _recommended_cpu_threads(
        settings.cpu_threads if cpu_threads is None else cpu_threads
    )
    batch_cfg = settings.inference_batch_size if configured_batch_size is None else configured_batch_size
    ram_gb = _get_system_ram_gb()
    warnings: list[str] = []

    cuda_avail = bool(torch.cuda.is_available())
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    resolved = "cpu"
    if req == "cpu":
        resolved = "cpu"
    elif req == "cuda":
        if cuda_avail:
            resolved = "cuda"
        else:
            warnings.append("DEVICE=cuda requested, but CUDA is unavailable in this PyTorch environment; falling back to CPU.")
            resolved = "cpu"
    elif req == "mps":
        if mps_avail:
            resolved = "mps"
        else:
            warnings.append("DEVICE=mps requested, but Apple MPS is unavailable; falling back to CPU.")
            resolved = "cpu"
    elif req == "auto":
        if cuda_avail:
            resolved = "cuda"
        elif mps_avail:
            resolved = "mps"
        else:
            resolved = "cpu"
    else:
        warnings.append(f"Unsupported DEVICE='{req}'; falling back to CPU.")
        resolved = "cpu"

    if resolved == "cpu":
        configure_cpu_threads(threads)
        return DeviceInfo(
            requested=req,
            resolved="cpu",
            backend_name="cpu",
            device_name=platform.processor() or "CPU",
            total_vram_gb=None,
            free_vram_gb=None,
            system_ram_gb=ram_gb,
            cpu_threads=threads,
            adaptive_batch_size=_adaptive_batch_size("cpu", None, ram_gb, batch_cfg),
            amp_supported=False,
            warnings=tuple(warnings),
        )

    if resolved == "cuda":
        total_vram, free_vram, dev_name = _cuda_memory_gb(0)
        is_rocm = bool(getattr(torch.version, "hip", None))
        return DeviceInfo(
            requested=req,
            resolved="cuda",
            backend_name="rocm" if is_rocm else "cuda",
            device_name=dev_name,
            total_vram_gb=total_vram,
            free_vram_gb=free_vram,
            system_ram_gb=ram_gb,
            cpu_threads=threads,
            adaptive_batch_size=_adaptive_batch_size("cuda", total_vram, ram_gb, batch_cfg),
            amp_supported=True,
            warnings=tuple(warnings),
        )

    # Apple MPS
    return DeviceInfo(
        requested=req,
        resolved="mps",
        backend_name="mps",
        device_name="Apple Silicon MPS",
        total_vram_gb=None,
        free_vram_gb=None,
        system_ram_gb=ram_gb,
        cpu_threads=threads,
        adaptive_batch_size=_adaptive_batch_size("mps", None, ram_gb, batch_cfg),
        amp_supported=False,
        warnings=tuple(warnings),
    )


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def clear_accelerator_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    elif device.type == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def run_with_adaptive_batches(
    items: list[T],
    fn: Callable[[list[T], torch.device], list[Any]],
    device_info: DeviceInfo,
) -> tuple[list[Any], str]:
    """Execute batched inference with adaptive chunking, OOM backoff, and CPU fallback."""
    if not items:
        return [], device_info.resolved

    batch_size = max(1, min(device_info.adaptive_batch_size, len(items)))
    active_device = device_info.torch_device

    while True:
        try:
            outputs: list[Any] = []
            for start in range(0, len(items), batch_size):
                outputs.extend(fn(items[start : start + batch_size], active_device))
            return outputs, active_device.type
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            clear_accelerator_cache(active_device)
            if batch_size > 1:
                batch_size = max(1, batch_size // 2)
                logger.warning("Accelerator OOM; retrying with smaller batch_size=%d", batch_size)
                continue
            if active_device.type != "cpu":
                logger.warning("Accelerator OOM at batch_size=1 on %s; falling back to CPU.", active_device.type)
                active_device = torch.device("cpu")
                configure_cpu_threads(device_info.cpu_threads)
                continue
            raise


def get_hardware_summary() -> dict[str, Any]:
    return resolve_device().to_dict()
