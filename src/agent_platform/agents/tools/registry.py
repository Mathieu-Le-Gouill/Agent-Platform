from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from agent_platform.agents.tools.base import Tool, ToolStreamChunk
from agent_platform.agents.tools.call_context import (
    ToolCallContext,
    bind_tool_call,
    idempotency_key_for,
)
from agent_platform.agents.tools.errors import (
    ToolCallValidationError,
    ToolNotFoundError,
    ToolRegistrationError,
    ToolTimeoutError,
)
from agent_platform.core.observability import ToolRun, observe
from agent_platform.core.schemas.message import (
    ToolCall,
    ToolMessage,
    ToolResult,
)
from agent_platform.core.usage import UsageLimitExceeded

logger = logging.getLogger(__name__)

TOOL_CALL_VALIDATION_ERROR_KEY = "tool_call_validation_error"

# Decides, from one call to a gated tool, whether that call needs approval.
ApprovalRule = Callable[[ToolCall], bool]


def is_tool_validation_error(message: ToolMessage) -> bool:
    return (
        message.result.is_error
        and message.metadata.get(TOOL_CALL_VALIDATION_ERROR_KEY) is True
    )


class ToolRegistry:
    _tools: dict[str, Tool]

    def __init__(self, *, max_result_chars: int | None = 20_000) -> None:
        """`max_result_chars` caps the content of a tool message built by
        `call_and_wrap()`; `None` keeps results whole."""
        self._max_result_chars = max_result_chars
        self._tools = {}
        self._timeouts: dict[str, float] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._approval_rules: dict[str, ApprovalRule] = {}

    def register(
        self,
        tool: Tool,
        *,
        timeout: float | None = None,
        max_concurrency: int | None = None,
        requires_approval: bool | ApprovalRule = False,
    ) -> None:
        """Register `tool`, optionally guarding it with a per-call `timeout`
        (seconds, enforced on `run()` only, see `resolve_call`) and/or a
        `max_concurrency` cap on simultaneous in-flight calls (enforced on both
        `run()` and `astream()`), both opt-in and independent of one another.

        `requires_approval` gates the tool's calls behind a decision, see
        `needs_approval`: `True` gates every call, a rule gates the calls it
        returns `True` for.
        """
        if tool.name in self._tools:
            raise ToolRegistrationError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool
        if timeout is not None:
            self._timeouts[tool.name] = timeout
        if max_concurrency is not None:
            self._semaphores[tool.name] = asyncio.Semaphore(max_concurrency)
        if requires_approval is True:
            self._approval_rules[tool.name] = _always
        elif callable(requires_approval):
            self._approval_rules[tool.name] = requires_approval

    def needs_approval(self, call: ToolCall) -> bool:
        """Whether `call` must wait for a decision before it runs.

        A call that would fail anyway without running the tool, because the
        tool is unknown or the arguments are invalid, is never gated: it fails
        as it always has, which lets the corrective retry fix it, and a rule
        only ever sees valid arguments.
        """
        rule = self._approval_rules.get(call.name)
        if rule is None:
            return False
        try:
            self._validate_arguments(self._tools[call.name], call)
        except ToolCallValidationError:
            return False
        return rule(call)

    def discover_entry_points(
        self, *, group: str = "agent_platform.tools"
    ) -> list[Tool]:
        """Register every `Tool` exposed by an installed package as an
        `importlib.metadata` entry point under `group`. Each entry point must
        resolve to a zero-argument callable (a class implementing `Tool`, or a
        factory function) returning a `Tool` instance, so third-party packages
        can ship tools discoverable at startup without this registry knowing
        about them ahead of time. Returns the tools registered, in entry-point
        iteration order.
        """
        discovered: list[Tool] = []
        for entry_point in entry_points(group=group):
            factory = entry_point.load()
            tool = factory()
            self.register(tool)
            discovered.append(tool)
        return discovered

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"Unknown tool: '{name}'")
        return tool

    def all(self) -> dict[str, Tool]:
        return dict(self._tools)

    def remove(self, name: str) -> None:
        if name not in self._tools:
            raise ToolNotFoundError(f"Unknown tool: '{name}'")
        del self._tools[name]
        self._timeouts.pop(name, None)
        self._semaphores.pop(name, None)
        self._approval_rules.pop(name, None)

    async def resolve_call(self, call: ToolCall) -> Any:
        tool = self.get(call.name)
        self._validate_arguments(tool, call)
        timeout = self._timeouts.get(call.name)
        # Bound before `wait_for` starts its task, which copies the context.
        with bind_tool_call(_call_context(call)):
            if timeout is None:
                return await tool.run(**call.arguments)
            try:
                return await asyncio.wait_for(
                    tool.run(**call.arguments), timeout=timeout
                )
            except TimeoutError as exc:
                raise ToolTimeoutError(
                    f"Tool '{call.name}' timed out after {timeout}s"
                ) from exc

    def _validate_arguments(self, tool: Tool, call: ToolCall) -> None:
        if call.arguments_error is not None:
            raise ToolCallValidationError(
                f"Invalid JSON arguments for tool '{call.name}': {call.arguments_error}"
            )
        if tool.input_schema is BaseModel:
            return
        try:
            tool.input_schema(**call.arguments)
        except PydanticValidationError as exc:
            raise ToolCallValidationError(
                f"Invalid arguments for tool '{call.name}': {exc}"
            ) from exc

    def _concurrency_guard(self, name: str) -> contextlib.AbstractAsyncContextManager:
        semaphore = self._semaphores.get(name)
        return semaphore if semaphore is not None else contextlib.nullcontext()

    def _observation(self, call: ToolCall) -> ToolRun:
        # Looked up leniently: an unknown tool still gets a span, and still
        # fails the same way it always has, inside `resolve_call`.
        tool = self._tools.get(call.name)
        return ToolRun(
            tool_name=call.name,
            call_id=call.id,
            kind=tool.tool_kind if tool else None,
            source=tool.tool_source if tool else None,
            description=tool.description if tool else None,
            arguments=call.arguments,
        )

    async def call_and_wrap(self, call: ToolCall) -> ToolMessage:
        async with self._concurrency_guard(call.name):
            with observe(self._observation(call)) as run:
                metadata: dict[str, Any] = {}
                try:
                    raw = await self.resolve_call(call)
                    content = _serialize_result(raw, self._max_result_chars)
                    is_error = False
                except (asyncio.CancelledError, UsageLimitExceeded):
                    # A passed limit stops the run, not just this tool call.
                    raise
                except ToolCallValidationError as exc:
                    logger.info("Tool call '%s' failed argument validation", call.name)
                    content = str(exc)
                    is_error = True
                    metadata = {TOOL_CALL_VALIDATION_ERROR_KEY: True}
                    run.record_error(exc)
                except Exception as exc:
                    logger.exception("Tool call '%s' failed", call.name)
                    content = str(exc)
                    is_error = True
                    run.record_error(exc)

                run.result = content
                run.is_error = is_error

        return ToolMessage(
            result=ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=content,
                is_error=is_error,
            ),
            metadata=metadata,
        )

    def refuse(self, call: ToolCall, reason: str | None = None) -> ToolMessage:
        """Answer `call` with a denial instead of running it, traced as a
        failed tool call. Not a validation error, so no corrective retry."""
        content = f"Tool call '{call.name}' was denied"
        if reason:
            content += f": {reason}"
        with observe(self._observation(call)) as run:
            run.result = content
            run.is_error = True
        return ToolMessage(
            result=ToolResult(
                tool_call_id=call.id, name=call.name, content=content, is_error=True
            )
        )

    async def call_and_stream(self, call: ToolCall) -> AsyncIterator[ToolStreamChunk]:
        tool = self.get(call.name)

        if not tool.supports_streaming:
            message = await self.call_and_wrap(call)
            yield ToolStreamChunk(
                tool_call_id=call.id,
                delta=message.result.content,
                is_final=True,
                is_error=message.result.is_error,
                is_validation_error=is_tool_validation_error(message),
            )
            return

        async with self._concurrency_guard(call.name):
            with observe(self._observation(call)) as run:
                failed = False
                streamed: list[str] = []
                try:
                    self._validate_arguments(tool, call)
                    async for delta in _astream_in_call_context(tool, call):
                        streamed.append(delta)
                        yield ToolStreamChunk(tool_call_id=call.id, delta=delta)
                    yield ToolStreamChunk(tool_call_id=call.id, delta="", is_final=True)
                except (asyncio.CancelledError, UsageLimitExceeded):
                    # A passed limit stops the run, not just this tool call.
                    raise
                except ToolCallValidationError as exc:
                    logger.info("Tool call '%s' failed argument validation", call.name)
                    failed = True
                    run.record_error(exc)
                    yield ToolStreamChunk(
                        tool_call_id=call.id,
                        delta=str(exc),
                        is_final=True,
                        is_error=True,
                        is_validation_error=True,
                    )
                except Exception as exc:
                    logger.exception("Tool stream '%s' failed", call.name)
                    failed = True
                    run.record_error(exc)
                    yield ToolStreamChunk(
                        tool_call_id=call.id,
                        delta=str(exc),
                        is_final=True,
                        is_error=True,
                    )

                run.stream_chunks = len(streamed)
                run.result = "".join(streamed)
                run.is_error = failed

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())


def _jsonable(value: Any) -> Any:
    """Return `value` with pydantic models dumped, containers walked and every
    `bytes` replaced by a `<N bytes>` placeholder, so binary payloads never
    reach the conversation."""
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _serialize_result(raw: Any, max_chars: int | None) -> str:
    """Render a tool result as message content: `""` for `None`, a `str` as is,
    anything else as JSON (`str()` for what JSON cannot encode). Content longer
    than `max_chars` is cut, with a marker naming the original length."""
    if raw is None:
        content = ""
    elif isinstance(raw, str):
        content = raw
    else:
        content = json.dumps(_jsonable(raw), default=str, ensure_ascii=False)
    if max_chars is not None and len(content) > max_chars:
        return (
            f"{content[:max_chars]}\n[truncated: result was {len(content)} characters]"
        )
    return content


def _always(call: ToolCall) -> bool:
    return True


def _call_context(call: ToolCall) -> ToolCallContext:
    return ToolCallContext(
        tool_name=call.name, idempotency_key=idempotency_key_for(call.id)
    )


async def _astream_in_call_context(tool: Tool, call: ToolCall) -> AsyncIterator[str]:
    """Yield the tool's deltas, with the call context bound only while the
    tool's generator advances, so the consumer holding a delta never sees it."""
    stream = aiter(tool.astream(**call.arguments))
    context = _call_context(call)
    while True:
        try:
            with bind_tool_call(context):
                delta = await anext(stream)
        except StopAsyncIteration:
            return
        yield delta
