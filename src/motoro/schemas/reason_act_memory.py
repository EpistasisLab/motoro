"""Per-run memory options for the Reason + Act execution pattern."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, get_args

ReasonActMemoryPreset = Literal["short_summary", "summary"]
SharedMemoryProvider = Callable[[], Awaitable[str | None]]


@dataclass(frozen=True)
class MemoryContributionMetadata:
    """Provider-reported details for the completion that produced a saved contribution."""

    output_tokens: int | None
    finish_reason: str | None


@dataclass(frozen=True, kw_only=True)
class ReasonActMemoryConfig:
    """Enable rolling summaries and optionally contribute to caller-owned memory.

    The optional callback supplies the latest shared snapshot before each
    main ReAct completion. Return None or empty text when nothing is visible.
    """

    preset: ReasonActMemoryPreset
    shared_context: SharedMemoryProvider | None = None
    generate_contribution: bool = False

    def __post_init__(self) -> None:
        if self.preset not in get_args(ReasonActMemoryPreset):
            raise ValueError(f"Unknown Reason + Act memory preset: {self.preset!r}")
