"""Deleting an agent removes its whole history, and nothing else's.

Skipped unless ``MOTORO_TEST_DATABASE_URL`` is set.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest
from pydantic_settings import SettingsConfigDict

from motoro import CoreSettings

DB_URL = os.environ.get("MOTORO_TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(not DB_URL, reason="MOTORO_TEST_DATABASE_URL is not set")


class _Settings(CoreSettings):
    model_config = SettingsConfigDict(env_prefix="MOTORO_TEST_", extra="ignore")


@pytest.fixture(scope="module", autouse=True)
def _configure() -> None:
    from motoro.config import configure, reset_for_testing

    reset_for_testing()
    configure(_Settings(database_url=DB_URL))


@pytest.fixture(autouse=True)
async def _schema() -> Any:
    from motoro.models.database import dispose_engine
    from motoro.runner import init_schema

    await init_schema(drop_first=True)
    yield
    await dispose_engine()


async def _agent_with_history(name: str, owner_id: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    from motoro.models.database import system_session
    from motoro.models.memory import MemoryEntry, MemoryType
    from motoro.models.run import RunStep, StepPhase
    from motoro.runner import create_agent, create_run

    agent = await create_agent(name=name, goal="x", owner_id=owner_id)
    run = await create_run(agent_id=agent.id, user_input="hello", owner_id=owner_id)
    async with system_session(reason="test: seed history") as db:
        db.add(RunStep(run_id=run.id, sequence=1, phase=StepPhase.SENSE))
        db.add(MemoryEntry(agent_id=agent.id, run_id=run.id, type=MemoryType.SEMANTIC, content="note"))
    return agent.id, run.id


async def test_delete_agent_removes_its_history_only() -> None:
    from sqlalchemy import func, select

    from motoro.models.database import system_session
    from motoro.models.memory import MemoryEntry
    from motoro.models.run import AgentRun, RunStep
    from motoro.runner import create_agent, delete_agent, get_agent, get_run

    owner = uuid.uuid4()
    doomed, doomed_run = await _agent_with_history("doomed", owner)
    kept, kept_run = await _agent_with_history("kept", owner)

    assert await delete_agent(doomed) is True
    assert await get_agent(doomed) is None
    assert await get_run(doomed_run) is None
    assert await get_agent(kept) is not None
    assert await get_run(kept_run) is not None
    async with system_session(reason="test: count history") as db:
        for model in (AgentRun, RunStep, MemoryEntry):
            assert await db.scalar(select(func.count()).select_from(model)) == 1, model.__name__

    # Retrying is harmless, and the name is free again.
    assert await delete_agent(doomed) is False
    assert (await create_agent(name="doomed", goal="x", owner_id=owner)).id != doomed


async def test_list_agents_by_literal_name_prefix() -> None:
    from motoro.runner import create_agent, list_agents

    owner = uuid.uuid4()
    for name in ("job_1-a", "Job_1-b", "jobX1-c", "other-job_1-d"):
        await create_agent(name=name, goal="x", owner_id=owner)
    await create_agent(name="job_1-a", goal="x", owner_id=uuid.uuid4())

    found = await list_agents(owner_id=owner, name_prefix="job_1-")
    assert {agent.name for agent in found} == {"job_1-a", "Job_1-b"}
