"""ReAct rolling summaries and compatibility exports for the original memory interface."""

from dataclasses import dataclass

from motoro.schemas.run_memory import (
    MemoryContributionMetadata as MemoryContributionMetadata,
)
from motoro.schemas.run_memory import (
    RunMemoryConfig,
    RunMemoryPreset,
)
from motoro.schemas.run_memory import (
    SharedMemoryProvider as SharedMemoryProvider,
)

ReasonActMemoryPreset = RunMemoryPreset


@dataclass(frozen=True, kw_only=True)
class ReasonActMemoryConfig(RunMemoryConfig):
    """Enable rolling summaries. Read/write fields also support legacy callers."""
