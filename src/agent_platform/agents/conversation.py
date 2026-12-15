from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from uuid import UUID, uuid4

from agent_platform.agents.agent import Agent
from agent_platform.agents.context import ContextStrategy, TurnCountStrategy
from agent_platform.agents.errors import ConversationSaveError, ToolApprovalRequired
from agent_platform.agents.executor import AgentExecutor
from agent_platform.agents.tools.approval import ApprovalDecision, pending_tool_calls
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.cost import CostEstimator
from agent_platform.core.interfaces.llm.base import BaseLLMProvider
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.persistence import Checkpointer
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    UserMessage,
)
from agent_platform.core.schemas.usage import Usage
from agent_platform.core.token_usage import TokenUsageAggregator
from agent_platform.core.usage import (
    UsageLimitExceeded,
    UsageLimits,
    UsageTally,
    track_usage,
)

_logger = logging.getLogger(__name__)

_NEW_MESSAGE_DENIAL = "the user sent a new message instead"


class ConversationAgent(Agent):
    def __init__(
        self,
        *,
        name: str,
        llm: BaseLLMProvider,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str | None = None,
        model: str = "",
        generation_config: GenerationConfig | None = None,
        max_iterations: int = 10,
        max_history_turns: int | None = None,
        context_strategy: ContextStrategy | None = None,
        checkpointer: Checkpointer[ConversationRecord] | None = None,
        conversation_id: UUID | None = None,
        token_usage_aggregator: TokenUsageAggregator | None = None,
        cost_estimator: CostEstimator | None = None,
        usage_limits: UsageLimits | None = None,
        conversation_usage_limits: UsageLimits | None = None,
    ) -> None:
        """`usage_limits` caps each turn's run; `conversation_usage_limits` caps
        the conversation's whole lifetime, saved usage included (see
        `core/usage.py`). Neither is saved: rebuild the agent to change them."""
        if context_strategy is not None and max_history_turns is not None:
            raise ValueError(
                "pass either max_history_turns or context_strategy, not both"
            )
        conversation_id = conversation_id or uuid4()
        super().__init__(
            name=name,
            llm=llm,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
            model=model,
            generation_config=generation_config,
            token_usage_aggregator=token_usage_aggregator,
            usage_key=str(conversation_id),
            cost_estimator=cost_estimator,
        )
        self._history: list[Message] = []
        self._executor = AgentExecutor(
            self, max_iterations=max_iterations, usage_limits=usage_limits
        )
        self._context_strategy = context_strategy or (
            TurnCountStrategy(max_history_turns)
            if max_history_turns is not None
            else None
        )
        self._checkpointer = checkpointer
        self._conversation_id = conversation_id
        self._turn_lock = asyncio.Lock()
        # The conversation's cumulative usage, the one value saved in its
        # record. Bound for each whole turn, so every model call of the turn
        # counts, summaries and calls made inside tools included.
        self._usage = UsageTally(
            "conversation", conversation_usage_limits, cost_estimator=cost_estimator
        )

    @property
    def usage(self) -> Usage:
        """The conversation's cumulative usage, saved usage included."""
        return self._usage.usage

    @property
    def history(self) -> list[Message]:
        return list(self._history)

    @property
    def conversation_id(self) -> UUID:
        return self._conversation_id

    def clear_history(self) -> None:
        self._history.clear()

    def add_user_message(self, content: str) -> None:
        self._history.append(UserMessage(content=content))

    async def chat(self, user_input: str) -> str:
        """Answer `user_input` and keep the turn in the history.

        When the turn fails, the tool calls that already ran stay in the
        history, with their results, so sending the message again does not
        run them again. A tool call whose results never arrived is dropped,
        since a provider rejects a call without a result. The original error
        still propagates.

        Turns on one agent run one at a time: a second `chat()` waits for the
        first to finish, so neither overwrites the other's history.

        When the turn succeeds but saving it fails, `ConversationSaveError`
        carries the reply in `answer`; the turn is already in the history, so
        the caller must not resend it.

        When the turn pauses on `ToolApprovalRequired`, the history keeps the
        unanswered request and is saved untrimmed; finish the turn with
        `continue_turn`. A `chat()` while calls are pending denies each of them
        ("the user sent a new message instead"), then answers `user_input`.
        """
        async with self._turn_lock:
            with track_usage(self._usage):
                self._deny_pending_calls()
                self.add_user_message(user_input)
                return await self._run_turn()

    async def continue_turn(self, decisions: Mapping[str, ApprovalDecision]) -> str:
        """Finish a turn paused on `ToolApprovalRequired`, with one `Approve`
        or `Deny` per Pending Tool Call (see `AgentExecutor.run_in_place`).

        Waits for a running turn like `chat()` and follows its rules on
        failure and on save. Decisions that do not cover exactly the Pending
        Tool Calls, or a failure before any decided call ran, leave the turn
        paused, so it can be continued again.
        """
        async with self._turn_lock:
            with track_usage(self._usage):
                return await self._run_turn(decisions)

    def _deny_pending_calls(self) -> None:
        registry = self._tool_registry
        for call in pending_tool_calls(self._history):
            self._history.append(registry.refuse(call, _NEW_MESSAGE_DENIAL))

    async def _run_turn(
        self, decisions: Mapping[str, ApprovalDecision] | None = None
    ) -> str:
        working = list(self._history)
        try:
            result = await self._executor.run_in_place(
                working, conversation_id=str(self._conversation_id), decisions=decisions
            )
        except ToolApprovalRequired:
            self._history = working
            await self._persist_after_failure()
            raise
        except asyncio.CancelledError:
            self._history = self._kept_after_failure(working)
            raise
        except Exception:
            self._history = self._kept_after_failure(working)
            await self._persist_after_failure()
            raise

        self._history = working
        await self._truncate_history()
        try:
            await self._save_record()
        except Exception as exc:
            raise ConversationSaveError(
                "The turn completed in memory but was not saved; do not resend "
                "it, the next successful save persists it",
                answer=result,
            ) from exc

        return result

    def _kept_after_failure(self, working: list[Message]) -> list[Message]:
        """The history a failed turn leaves: unchanged when the turn added
        nothing (a paused turn stays paused), else without a trailing request
        whose calls never ran."""
        if len(working) == len(self._history):
            return working
        return _without_dangling_tool_call(working)

    async def _save_record(self) -> None:
        if self._checkpointer is None:
            return
        await self._checkpointer.save(
            str(self._conversation_id),
            ConversationRecord(messages=list(self._history), usage=self._usage.usage),
        )

    async def _persist_after_failure(self) -> None:
        """Trim and save the history of a failed turn; a failure here is logged
        so it never replaces the error the turn failed with."""
        try:
            await self._truncate_history()
            await self._save_record()
        except Exception:
            _logger.exception(
                "Could not save the history of failed conversation '%s'",
                self._conversation_id,
            )

    async def _truncate_history(self) -> None:
        """Trim the history; a trim refused by a usage limit keeps it whole.

        A summarizing strategy calls the model, which a passed limit refuses.
        The turn is already over (answered or failed), so its outcome and its
        save must not depend on the trim: the history is saved untrimmed, and
        the next turn hits the same limit before it calls the model.

        A paused history is never trimmed: a strategy could cut the pending
        request away from its results. It is trimmed once the turn completes.
        """
        if self._context_strategy is None or pending_tool_calls(self._history):
            return
        try:
            self._history = await self._context_strategy.trim(self._history)
        except UsageLimitExceeded:
            _logger.info(
                "History of conversation '%s' kept untrimmed: a usage limit "
                "refused the trim",
                self._conversation_id,
            )

    def with_conversation(self, conversation_id: UUID) -> ConversationAgent:
        """Returns a new agent with this agent's configuration and an empty history.

        The fork shares the LLM, tools and checkpointer but gets its own
        `TokenUsageAggregator` (only when this agent has one), so its
        `token_usage` is that conversation's total and dropping the fork frees it.
        """
        return type(self)(
            name=self.name,
            llm=self._llm,
            tool_registry=self._tool_registry,
            system_prompt=self._system_prompt,
            model=self._model,
            generation_config=self._generation_config,
            max_iterations=self._executor.max_iterations,
            context_strategy=self._context_strategy,
            checkpointer=self._checkpointer,
            conversation_id=conversation_id,
            token_usage_aggregator=(
                TokenUsageAggregator() if self._usage_aggregator is not None else None
            ),
            cost_estimator=self._cost_estimator,
            usage_limits=self._executor.usage_limits,
            conversation_usage_limits=self._usage.limits,
        )

    @classmethod
    async def resume(
        cls,
        *,
        conversation_id: UUID,
        checkpointer: Checkpointer[ConversationRecord],
        name: str,
        llm: BaseLLMProvider,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str | None = None,
        model: str = "",
        generation_config: GenerationConfig | None = None,
        max_iterations: int = 10,
        max_history_turns: int | None = None,
        context_strategy: ContextStrategy | None = None,
        token_usage_aggregator: TokenUsageAggregator | None = None,
        cost_estimator: CostEstimator | None = None,
        usage_limits: UsageLimits | None = None,
        conversation_usage_limits: UsageLimits | None = None,
    ) -> ConversationAgent:
        """Rebuild the agent of a saved conversation: its history, its
        cumulative usage (which `conversation_usage_limits` keep counting from)
        and, under its conversation id in `token_usage_aggregator`, its tokens
        (replacing any total that key already had)."""
        agent = cls(
            name=name,
            llm=llm,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
            model=model,
            generation_config=generation_config,
            max_iterations=max_iterations,
            max_history_turns=max_history_turns,
            context_strategy=context_strategy,
            checkpointer=checkpointer,
            conversation_id=conversation_id,
            token_usage_aggregator=token_usage_aggregator,
            cost_estimator=cost_estimator,
            usage_limits=usage_limits,
            conversation_usage_limits=conversation_usage_limits,
        )
        saved = await checkpointer.load(str(conversation_id))
        if saved is not None:
            agent._history = list(saved.messages)
            agent._usage.add(saved.usage)
            if agent._usage_aggregator is not None:
                agent._usage_aggregator.restore(agent._usage_key, saved.usage.tokens)
        return agent


def _without_dangling_tool_call(messages: list[Message]) -> list[Message]:
    """Return `messages` without a trailing assistant message that asks for
    tool calls: being last, its calls have no results."""
    if messages and isinstance(messages[-1], AssistantMessage):
        if messages[-1].tool_calls:
            return messages[:-1]
    return messages
