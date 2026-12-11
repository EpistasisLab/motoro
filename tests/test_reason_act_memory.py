"""Exercise Memory through execute_run and the actual ReAct prompt."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from motoro import runner
from motoro.engine.ports import AgentReply
from motoro.engine.runtime import AgentRuntime
from motoro.models.agent import Agent
from motoro.models.run import AgentRun, RunStatus
from motoro.runner import ReasonActMemoryConfig, ReasonActMemoryPreset, RunMemoryConfig
from motoro.schemas.agent import ModelConfig
from motoro.schemas.llm import LLMCallRecord, LLMToolCall, PlanOutput, ToolCompletion
from motoro.schemas.reason_act_memory import MemoryContributionMetadata
from motoro.services import llm_service
from tests.stub_llm import StubLLM, call_record

PEERS = [{"agent_id": str(uuid.uuid4()), "name": "Reviewer", "description": "Checks the findings."}]
TASK = "Find the release caveats."
INSTRUCTIONS = "Report qualifications and cite evidence."


@pytest.fixture
def run_row(monkeypatch: pytest.MonkeyPatch) -> AgentRun:
    agent = Agent(
        id=uuid.uuid4(),
        name="agent",
        goal="Review the release",
        description="",
        system_prompt=INSTRUCTIONS,
        model_config_data={
            "provider": "openai",
            "model": "gpt-4o",
            "max_tokens": 2048,
            "fallback_models": [{"provider": "openai", "model": "gpt-4o-mini", "max_tokens": 4096}],
        },
        pattern_config={"execution_pattern": "reason_act", "pattern_params": {"reason_act": {"scratchpad_window": 1}}},
    )
    run = AgentRun(id=uuid.uuid4(), agent=agent, input=TASK, status=RunStatus.PENDING, run_metadata={})
    db = MagicMock()
    db.execute = AsyncMock(return_value=MagicMock(scalar_one=lambda: run, scalar_one_or_none=lambda: run))
    db.commit = AsyncMock()
    db.flush = AsyncMock()

    @asynccontextmanager
    async def session(_reason: str) -> Any:
        yield db

    monkeypatch.setattr(runner, "_session", session)
    monkeypatch.setattr(AgentRuntime, "_create_working_memory", AsyncMock(return_value=None))
    return run


class Peer:
    snapshot: str | None = None
    calls: int = 0

    async def send(self, **_request: Any) -> AgentReply:
        self.calls += 1
        self.snapshot = f'snapshot {self.calls} "quoted"'
        return AgentReply(state="completed", parts=[{"kind": "text", "text": f"finding {self.calls}"}])

    async def shared_context(self) -> str | None:
        return self.snapshot


class MemoryLLM(StubLLM):
    def __init__(self, *, tool_turns: int = 0) -> None:
        super().__init__()
        self.tool_turns = tool_turns
        self.main_prompts: list[list[dict[str, Any]]] = []
        self.memory_prompts: list[dict[str, Any]] = []
        self.memory_configs: list[ModelConfig] = []
        self.memory_instructions: list[str] = []

    async def complete_with_tools(
        self, *, config: ModelConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ToolCompletion:
        assert config.max_tokens == 2048
        assert config.fallback_models[0].max_tokens == 4096
        self.main_prompts.append(deepcopy(messages))
        turn = len(self.main_prompts)
        calls = []
        if turn <= self.tool_turns:
            calls = [
                LLMToolCall(id=f"peer-{turn}", name=tools[0]["function"]["name"], arguments={"question": str(turn)})
            ]
        else:
            calls = [LLMToolCall(id="done", name="final_answer", arguments={"answer": "Proceed with caveats."})]
        return ToolCompletion(text=f"turn {turn}", tool_calls=calls, record=call_record())

    async def complete_text(
        self, config: ModelConfig, messages: list[dict[str, str]], **_kwargs: Any
    ) -> tuple[str, LLMCallRecord]:
        self.memory_configs.append(config)
        self.memory_prompts.append(json.loads(messages[-1]["content"]))
        self.memory_instructions.append(messages[0]["content"])
        return (
            f"memory {len(self.memory_prompts)}",
            call_record().model_copy(
                update={"prompt_tokens": 20, "completion_tokens": 8, "cost_estimate": 0.02, "finish_reason": "length"}
            ),
        )


class BaselineMemoryLLM(MemoryLLM):
    async def complete(self, *, config: ModelConfig, messages: list[dict[str, Any]], response_model: type):
        self.main_prompts.append(deepcopy(messages))
        output, record = await super().complete(config=config, messages=messages, response_model=response_model)
        if isinstance(output, PlanOutput):
            output.is_complete = False
        return output, record

    async def complete_text(
        self, config: ModelConfig, messages: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[str, LLMCallRecord]:
        if "Always write a standalone memory note" in messages[0]["content"]:
            return await super().complete_text(config, messages, **kwargs)
        self.main_prompts.append(deepcopy(messages))
        return "Baseline tool-free response.", call_record()


@pytest.mark.parametrize("patterns", [("single_agent_baseline", "reason_act"), ("reason_act", "single_agent_baseline")])
async def test_shared_memory_passes_between_patterns(run_row: AgentRun, patterns: tuple[str, str]) -> None:
    published: list[str] = []

    async def visible_notes() -> str | None:
        return "\n".join(published) or None

    for index, pattern in enumerate(patterns):
        run_row.id = uuid.uuid4()
        run_row.status = RunStatus.PENDING
        run_row.run_metadata = {}
        run_row.config_snapshot = None
        run_row.agent.pattern_config = {
            "execution_pattern": pattern,
            "pattern_params": {"reason_act": {"include_scratchpad": False}} if pattern == "reason_act" else {},
        }
        model = BaselineMemoryLLM() if pattern == "single_agent_baseline" else MemoryLLM()
        result = await runner.execute_run(
            run_id=run_row.id,
            llm_service=model,
            run_memory=RunMemoryConfig(
                preset="short_summary",
                shared_context=visible_notes,
                generate_contribution=True,
            ),
        )
        assert result.status == "completed", result.error
        assert result.memory_contribution == "memory 1"
        assert model.main_prompts
        for prompt in model.main_prompts:
            blocks = [part for message in prompt if (part := message.get("content")) and '"shared_memory"' in part]
            if index:
                assert json.loads(blocks[0].split("\n", 1)[1]) == {"shared_memory": "memory 1"}
            else:
                assert not blocks
        if pattern == "single_agent_baseline":
            assert len(model.main_prompts) == 3
            assert model.memory_prompts[0]["last_action"]["final_response"] == "Baseline tool-free response."
        published.append(result.memory_contribution)


async def test_baseline_can_save_memory_without_tool_calling(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_service, "model_supports_tool_calling", lambda _config: False)
    run_row.agent.pattern_config = {"execution_pattern": "single_agent_baseline"}
    model = BaselineMemoryLLM()

    result = await runner.execute_run(
        run_id=run_row.id, llm_service=model,
        run_memory=RunMemoryConfig(preset="short_summary", generate_contribution=True),
    )

    assert result.status == "completed", result.error
    assert result.memory_contribution == "memory 1"
    assert len(model.main_prompts) == 3


@pytest.mark.parametrize(
    "preset,expected_guidance",
    [
        ("short_summary", "up to one concise paragraph"),
        ("summary", "up to four concise paragraphs"),
    ],
)
async def test_memory_windows_refresh_and_account_for_calls(
    run_row: AgentRun, preset: ReasonActMemoryPreset, expected_guidance: str
) -> None:
    model = MemoryLLM(tool_turns=3)
    peer = Peer()
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        available_agents=PEERS,
        agent_messenger=peer,
        reason_act_memory=ReasonActMemoryConfig(
            preset=preset, shared_context=peer.shared_context, generate_contribution=True
        ),
    )
    assert result.status == "completed", result.error
    assert peer.calls == 3
    prefix, *rest = model.main_prompts
    assert prefix[-1] == {"role": "user", "content": TASK}
    assert {"role": "system", "content": f"Agent instructions: {INSTRUCTIONS}"} in prefix
    for turn, prompt in enumerate(rest, 1):
        assert prompt[: len(prefix)] == prefix
        memory, assistant, observation = prompt[len(prefix) :]
        assert memory["role"] == "user"
        data = json.loads(memory["content"].split("\n", 1)[1])
        expected = {"shared_memory": f'snapshot {turn} "quoted"'}
        if turn > 1:
            expected["rolling_summary"] = f"memory {turn - 1}"
        assert data == expected
        assert assistant["role"] == "assistant"
        assert assistant["tool_calls"][0]["id"] == observation["tool_call_id"] == f"peer-{turn}"
        assert observation["role"] == "tool"
        assert f"finding {turn}" in observation["content"]

    first, second, contribution = model.memory_prompts
    assert first == {"previous_summary": "", "newly_evicted_turns": rest[0][-2:]}
    assert second == {"previous_summary": "memory 1", "newly_evicted_turns": rest[1][-2:]}
    assert contribution["rolling_summary"] == "memory 2"
    assert contribution["remaining_turns"][:2] == rest[2][-2:]
    assert contribution["final_output"] == "Proceed with caveats."
    assert result.memory_contribution == "memory 3"
    assert result.memory_contribution_metadata == MemoryContributionMetadata(output_tokens=8, finish_reason="length")
    assert [(config.model, config.max_tokens) for config in model.memory_configs] == [("gpt-4o", 2048)] * 3
    assert [config.fallback_models[0].max_tokens for config in model.memory_configs] == [4096] * 3
    assert len(model.memory_instructions) == 3
    for instructions in model.memory_instructions:
        assert expected_guidance in instructions
        assert "Avoid padding and repetition." in instructions
        assert "Report tool outcomes only when supported by a tool response." in instructions
    assert (result.total_prompt_tokens, result.total_completion_tokens, result.total_cost) == (100, 44, 0.06)
    assert run_row.token_usage == {"prompt_tokens": 100, "completion_tokens": 44}
    assert run_row.cost_estimate == 0.06


async def test_memory_off_preserves_the_existing_prompt(run_row: AgentRun) -> None:
    model = MemoryLLM(tool_turns=2)
    result = await runner.execute_run(
        run_id=run_row.id, llm_service=model, available_agents=PEERS, agent_messenger=Peer()
    )
    assert result.status == "completed", result.error
    assert result.memory_contribution is None
    assert not model.memory_prompts
    prefix, second, third = model.main_prompts
    assert [message["role"] for message in prefix] == ["system", "system", "system", "user"]
    for turn, prompt in enumerate((second, third), 1):
        assert prompt[:-2] == prefix
        assert [message["role"] for message in prompt[-2:]] == ["assistant", "tool"]
        assert prompt[-1]["tool_call_id"] == f"peer-{turn}"


@pytest.mark.parametrize("preset", ["short_summary", "summary"])
async def test_one_turn_run_can_save_a_single_sentence(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch, preset: ReasonActMemoryPreset
) -> None:
    model = MemoryLLM()
    complete_text = model.complete_text

    async def summarize_in_one_sentence(*args: Any, **kwargs: Any) -> tuple[str, LLMCallRecord]:
        _, record = await complete_text(*args, **kwargs)
        return "Proceed with caveats.", record

    monkeypatch.setattr(model, "complete_text", summarize_in_one_sentence)
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        reason_act_memory=ReasonActMemoryConfig(preset=preset, generate_contribution=True),
    )
    assert result.status == "completed", result.error
    assert result.memory_contribution == "Proceed with caveats."
    (contribution,) = model.memory_prompts
    assert contribution["rolling_summary"] == ""
    assert contribution["final_output"] == "Proceed with caveats."
    assert contribution["termination"] == "final_answer"
    assert "Always write a standalone memory note" in model.memory_instructions[0]
    assert "NO_MEMORY" not in model.memory_instructions[0]


@pytest.mark.parametrize("stage,tool_turns", [("rolling summary", 2), ("contribution", 0)])
async def test_summary_failure_is_observable(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch, stage: str, tool_turns: int
) -> None:
    model = MemoryLLM(tool_turns=tool_turns)
    monkeypatch.setattr(model, "complete_text", AsyncMock(side_effect=RuntimeError("provider unavailable")))
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        available_agents=PEERS,
        agent_messenger=Peer(),
        reason_act_memory=ReasonActMemoryConfig(preset="short_summary", generate_contribution=True),
    )
    assert result.status == run_row.status == RunStatus.FAILED
    assert f"memory {stage} failed: provider unavailable" in result.error
    assert result.memory_contribution is None
    assert len(model.main_prompts) == (2 if tool_turns else 1)


@pytest.mark.parametrize("text", ["NO_MEMORY", "", " \n "])
async def test_empty_contribution_records_the_final_answer(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    model = MemoryLLM()
    monkeypatch.setattr(model, "complete_text", AsyncMock(return_value=(text, call_record())))
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        reason_act_memory=ReasonActMemoryConfig(preset="short_summary", generate_contribution=True),
    )
    assert result.status == "completed", result.error
    assert json.loads(result.output)["result"] == "Proceed with caveats."
    assert result.memory_contribution == "Proceed with caveats."
    assert result.memory_contribution_metadata is None
    assert result.total_completion_tokens == 10


async def test_blank_rolling_summary_fails_and_keeps_usage(
    run_row: AgentRun,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = MemoryLLM(tool_turns=2)
    monkeypatch.setattr(model, "complete_text", AsyncMock(return_value=("", call_record())))
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        available_agents=PEERS,
        agent_messenger=Peer(),
        reason_act_memory=ReasonActMemoryConfig(preset="short_summary", generate_contribution=True),
    )
    assert result.status == "failed"
    assert "memory rolling summary failed: Model returned no summary text" in result.error
    assert result.memory_contribution is None
    assert result.total_completion_tokens == 15


async def test_cancellation_during_contribution_counts_usage_but_discards_it(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = asyncio.Event()
    model = MemoryLLM()
    complete = model.complete_text

    async def cancel(*args: Any, **kwargs: Any) -> tuple[str, LLMCallRecord]:
        result = await complete(*args, **kwargs)
        event.set()
        return result

    monkeypatch.setattr(model, "complete_text", cancel)
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        cancel_event=event,
        reason_act_memory=ReasonActMemoryConfig(preset="short_summary", generate_contribution=True),
    )
    assert result.status == run_row.status == RunStatus.CANCELLED
    assert result.error is None
    assert result.memory_contribution is None
    assert result.total_cost == 0.02


@pytest.mark.parametrize("limit,expected_calls", [(15, 0), (20, 1)])
async def test_contribution_respects_the_existing_resource_checker(
    run_row: AgentRun, monkeypatch: pytest.MonkeyPatch, limit: int, expected_calls: int
) -> None:
    model = MemoryLLM()
    seen = []

    async def check(_db: Any, _agent_id: uuid.UUID, *, token_usage: int, tool_calls: int) -> dict[str, bool]:
        seen.append(token_usage)
        return {"exceeded": token_usage >= limit, "tokens": token_usage >= limit}

    monkeypatch.setattr("motoro.engine.ports._resource_limit_checker", check)
    result = await runner.execute_run(
        run_id=run_row.id,
        llm_service=model,
        reason_act_memory=ReasonActMemoryConfig(preset="summary", generate_contribution=True),
    )
    assert result.status == "failed"
    assert "Resource limits exceeded: tokens" in result.error
    assert result.memory_contribution is None
    assert len(model.memory_prompts) == expected_calls
    assert seen == ([15, 43] if expected_calls else [15])


@pytest.mark.parametrize(
    "pattern,error",
    [
        ({"execution_pattern": "single_agent_baseline"}, "requires the reason_act execution pattern"),
        ({"pattern_params": {"reason_act": {"include_scratchpad": False}}}, "requires reason_act include_scratchpad"),
    ],
)
async def test_unsupported_patterns_are_explicit(run_row: AgentRun, pattern: dict[str, Any], error: str) -> None:
    run_row.agent.pattern_config = {"execution_pattern": "reason_act", **pattern}
    model = MemoryLLM()
    with pytest.raises(ValueError, match=error):
        await runner.execute_run(
            run_id=run_row.id, llm_service=model, reason_act_memory=ReasonActMemoryConfig(preset="short_summary")
        )
    assert not model.main_prompts
    assert not model.memory_prompts
