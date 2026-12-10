"""Per-run memory options for the Reason + Act execution pattern."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

ReasonActMemoryPreset = Literal["short_summary", "summary"]
SharedMemoryProvider = Callable[[], Awaitable[str | None]]

_OUTPUT_TOKENS: dict[ReasonActMemoryPreset, int] = {"short_summary": 256, "summary": 1024}


@dataclass(frozen=True, kw_only=True)
class ReasonActMemoryConfig:
    """Enable rolling summaries and optionally contribute to caller-owned memory.

    The optional callback supplies the latest already-bounded snapshot before each
    main ReAct completion. Return None or empty text when nothing is visible.
    """

    preset: ReasonActMemoryPreset
    shared_context: SharedMemoryProvider | None = None
    generate_contribution: bool = False

    def __post_init__(self) -> None:
        if self.preset not in _OUTPUT_TOKENS:
            raise ValueError(f"Unknown Reason + Act memory preset: {self.preset!r}")

    @property
    def max_output_tokens(self) -> int:
        """Output cap for each rolling summary and contribution completion."""
        return _OUTPUT_TOKENS[self.preset]
