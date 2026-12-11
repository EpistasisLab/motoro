"""Public options for reading and contributing to memory during a run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, get_args

RunMemoryPreset = Literal["short_summary", "summary"]
SharedMemoryProvider = Callable[[], Awaitable[str | None]]


@dataclass(frozen=True)
class MemoryContributionMetadata:
    """Provider-reported details for the completion that produced a saved contribution."""

    output_tokens: int | None
    finish_reason: str | None


@dataclass(frozen=True, kw_only=True)
class RunMemoryConfig:
    """Read and contribute to caller-owned memory during an execution.

    Return None or empty text from the callback when nothing is visible.
    """

    preset: RunMemoryPreset
    shared_context: SharedMemoryProvider | None = None
    generate_contribution: bool = False

    def __post_init__(self) -> None:
        if self.preset not in get_args(RunMemoryPreset):
            raise ValueError(f"Unknown memory preset: {self.preset!r}")
