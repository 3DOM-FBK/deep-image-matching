"""Single out-of-memory guard shared by extraction, matching and reconstruction."""

import gc
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import torch

logger = logging.getLogger("dim")

OnOom = Literal["skip", "raise"]

_OOM_MESSAGES = (
    "out of memory",  # CUDA, MPS, OpenCV (cv2.error: ... Insufficient memory / out of memory)
    "insufficient memory",
    "failed to allocate",
    "can't allocate memory",
)

_SUGGESTIONS = {
    "extraction": "lower `quality`, reduce `max_keypoints`, or use tiling.",
    "matching": "lower `quality`, reduce `max_keypoints`, or use a smaller `tile_size`.",
    "tile_matching": "use a smaller `tile_size` (more tiles) or lower `quality`.",
    "reconstruction": "reduce the number of images/pairs or the image resolution.",
}


def is_oom(exc: BaseException) -> bool:
    """Return True if `exc` is an out-of-memory error (CUDA/MPS, OpenCV, host RAM)."""
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return True
    return any(m in str(exc).lower() for m in _OOM_MESSAGES)


def free_memory() -> None:
    """Release cached host and accelerator memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@dataclass
class OomFailure:
    step: str
    item: str
    params: dict
    error: str


@dataclass
class OomReport:
    """Items that failed with an out-of-memory error, saved as JSON."""

    failures: list[OomFailure] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps([vars(f) for f in self.failures], indent=2, default=str)
        )


class RetryPolicy(Protocol):
    """Hook for automatic retry (interface only, not used yet).

    Given a failed item and its parameters, return new parameters to retry with
    (e.g. a lower quality) or None to give up.
    """

    def next_params(self, step: str, item: str, params: dict) -> dict | None: ...


@contextmanager
def oom_guard(
    step: str,
    item: str,
    params: dict | None = None,
    on_oom: OnOom = "skip",
    report: OomReport | None = None,
) -> Iterator[None]:
    """Handle out-of-memory errors raised in the block.

    Non-OOM errors propagate unchanged. On OOM the memory is freed and the step, item and
    parameters are logged with suggestions and added to `report`; then the item is skipped
    (the block is abandoned) or the error re-raised, according to `on_oom`.
    """
    params = params or {}
    try:
        yield
    except Exception as e:
        if not is_oom(e):
            raise
        free_memory()
        logger.error(
            f"Out of memory in {step} for {item} (params: {params}). "
            f"Suggestion: {_SUGGESTIONS.get(step, 'reduce the problem size')}"
        )
        if report is not None:
            report.failures.append(OomFailure(step, item, params, str(e)))
        if on_oom == "raise":
            raise
