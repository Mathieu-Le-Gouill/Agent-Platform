# Agents: Single-Agent Composition

The agents layer is single-agent composition: LLM reasoning, tool calls, and conversation state. Running several agents together is `workflows/`, the layer above.

```
Agent = LLM (reasoning) + Tools (capabilities) + Executor (loop control)
```

Each agent skill should be:
- **Self-contained**, clear input/output contract
- **Reusable**, composable into larger workflows
- **Language-driven**, LLM for planning and reasoning
- **Observable**, errors surfaced via `AgentError` hierarchy

## Implemented

### Tool Abstraction (`agents/tools/`)

Each tool lives in its own `tools/<name>/tool.py`, one directory per tool, matching the convention `integrations/<domain>/<provider>/` and `components/<stage>/<name>/component.py` already use (see `components/README.md`'s "Directory Layout" for the rule). Shared plumbing (`base.py`, `registry.py`, `errors.py`, `safe_execution.py`) stays at the `tools/` root since it isn't a single tool.

| Component | File | What It Does |
|---|---|---|
| `Tool` Protocol | `tools/base.py` | `name`, `description`, `input_schema: type[BaseModel]`, `output_schema`, `async run(**kwargs) -> Any`; validates at subclass definition time |
| `ToolRegistry` | `tools/registry.py` | Register/get/remove/iterate; `register(tool, *, timeout=None, max_concurrency=None, requires_approval=False)` optionally guards a tool with a per-call timeout (`run()` only, raises `ToolTimeoutError`) and/or a concurrency cap (`asyncio.Semaphore`, enforced on both `run()` and `astream()`), both opt-in and independent, and can gate its calls behind approval (see Tool Approval); `discover_entry_points(group="agent_platform.tools")` registers every `Tool` an installed package exposes via `importlib.metadata` entry points (a zero-arg factory per entry point); `resolve_call()` validates `call.arguments` against the tool's `input_schema` (raising `ToolCallValidationError`) before dispatching, then calls `tool.run(**call.arguments)` with the original arguments unchanged; a tool that leaves `input_schema` at its `Tool` protocol default (bare `BaseModel`, uninstantiable) opts out of this pre-validation; `call_and_wrap()` returns a `ToolMessage` (captures errors as `is_error=True`); `refuse(call, reason)` answers a denied call without running it; its content is `""` for `None`, a `str` as is, and JSON for anything else (pydantic models dumped, every `bytes` value replaced by `<N bytes>`, `str()` for what JSON cannot encode); `ToolRegistry(max_result_chars=20_000)` cuts longer content and appends a truncation marker, `None` keeps results whole (`workflows/nodes/tool_node.py` does) |
| `TranscribeTool` | `tools/transcribe/tool.py` | Wraps the `SpeechToText` component (over `BaseSpeechToText`), audio → transcript |
| `GenerateImageTool` | `tools/generate_image/tool.py` | Wraps `BaseImageGenerator`, prompt → image |
| `TranslateTool` | `tools/translate/tool.py` | Wraps `BaseTranslator` |
| `ClassifyTool` | `tools/classify/tool.py` | Wraps `BaseClassificationProvider` |
| `SummarizeTool` | `tools/summarize/tool.py` | Runs `summarize_task` (`components/generation/llm_task/`) on a `BaseLLMProvider` |
| `SearchTool` | `tools/search/tool.py` | Embeds query → vector store search → ranked chunks |
| `OCRTool` | `tools/ocr/tool.py` | Wraps the `OCR` component (over `BaseOCR`), image → extracted text. `run()` only reads sources its `OCRSourcePolicy` allows (`allowed_dir` for files, resolved so `..` and symlinks cannot escape; `allowed_hosts` for `http`/`https` URLs); the default policy denies everything and a denied source raises `ToolSourceNotAllowedError` before the backend is called. `to_blocks()` is not checked: the application calls it, not the model |
| `WebSearchTool` | `tools/web_search/tool.py` | Wraps `BaseWebSearchProvider`; `query` + `max_results` (1 to 10) in, one string block out: snippets only, no page fetching. `published_before` is a constructor argument, not a model input, so the agent cannot widen its own time window (a `published_before` the model sends is ignored). It defaults to `None` (unbounded), so a caller that needs a date bound must set it; it must be timezone-aware (`ConfigError` otherwise), and it checks the date the source states, not the content, and a live search reads today's index, so a caller that needs a margin sets it earlier (for example T minus 1 day). The block is `<web_results>` with an untrusted-data notice and one `<result index url title published_at>` per hit, with url, title and snippet stripped of invisible format characters (Unicode category `Cf`: tag characters, bidi and zero-width controls, which can hide text from a trace viewer while the model still reads it) and then escaped by `html.escape` so result text cannot close or forge a tag. **Limit:** delimiting and escaping reduce, never remove, prompt-injection risk; a model can still be swayed by plain text inside a snippet |
| `MCPToolAdapter` / `discover_mcp_tools()` | `tools/mcp/adapter.py`, `tools/mcp/discovery.py` | Wraps one MCP server tool (`core/interfaces/mcp/base.py`'s `BaseMCPClient`) as a `Tool`, building `input_schema` dynamically from the tool's raw JSON Schema; `discover_mcp_tools(client)` lists every tool a connected client's server exposes and returns one adapter per tool, ready for `ToolRegistry.register()`. No MCP-transport code lives here, see `integrations/mcp/` |
| `safe_call()` | `tools/safe_execution.py` | Error-wrapping helper for provider calls inside tools |

### Agent Runtime (`agents/`)

| Component | File | What It Does |
|---|---|---|
| `Agent` | `agent.py` | Holds `system_prompt`, `tool_registry`, `llm`, optional `guardrails: list[Guardrail]` and `response_schema: type[BaseModel]`; `think()` → `AssistantMessage` (runs guardrails around generation, then validates `response_schema` with one corrective retry via `core.retry.retry_once_on_invalid` when there are no tool calls); `think_stream()` → `AsyncIterator[StreamChunk]` (same tool-list/config setup as `think()`, raw: no guardrail/schema wrapping); `think_from_stream()` → `(AssistantMessage, list[str])` (consumes `think_stream()` under the same guardrails and `response_schema` retry as `think()`, and returns the deltas of the accepted attempt, or the final text alone when a guardrail short-circuited or rewrote it); `act()` → `list[ToolMessage]` (runs tool calls concurrently via `asyncio.gather`, order-preserving); `act_stream()` propagates a tool call's validation-error tag onto the `ToolMessage` it reconstructs from stream chunks; `step()` = think + act |
| `AgentExecutor` | `executor.py` | think-act loop with `max_iterations` guard; `run(user_input)` and `run_with_messages(messages)`; each round is wrapped in `core.retry.retry_once_on_invalid` so a `ToolCallValidationError` (tagged via `tools.registry.is_tool_validation_error`) triggers one corrective retry before giving up; `run_streaming(user_input)` calls `Agent.think_from_stream()` (so guardrails and `response_schema` apply as on `run()`) and yields its text deltas interleaved with `act_stream()` tool events; each attempt of the corrective retry buffers its own events and only the kept attempt's are yielded. Fragmented `ToolCallDelta`s are reassembled into `ToolCall`s by `core/interfaces/llm/tool_calls.py::assemble_tool_calls()` |
| `ConversationAgent` | `conversation.py` | Extends `Agent` with persistent `_history`, `chat()`, pluggable `context_strategy: ContextStrategy | None` for history trimming, optional `checkpointer: Checkpointer[ConversationRecord] | None` (saves a `ConversationRecord`, the history plus the conversation's cumulative `Usage`, after every `chat()` turn, failed turns included). The saved usage (`agent.usage`) is the conversation's usage scope, bound for each whole turn, so it counts every model call of the turn: summaries and calls made inside tools included, with or without a `token_usage_aggregator`. `token_usage` (the aggregator's total, which `/chat` returns) still counts only the agent's own calls. `usage_limits` caps each turn's run and `conversation_usage_limits` caps the whole conversation, saved usage included; neither is saved. A trim that a usage limit refuses (a summarizing strategy calls the model) keeps the history untrimmed: the turn keeps its outcome and is still saved. When the save after a successful turn fails, `chat()` raises `ConversationSaveError` chained from the cause, with the reply in `answer`: the turn completed in memory and stays in `history` exactly once, so do not resend it; saves write the whole record, so the next successful save (the next turn's) persists it. A failed save after a failed turn is still only logged. `ConversationAgent.resume(conversation_id, checkpointer, ...)` classmethod rebuilds the history, seeds the conversation's usage with the saved one (so `conversation_usage_limits` keep counting from it), and restores its tokens into `token_usage_aggregator` under the conversation id, replacing any total already there, so nothing is counted twice. `chat()` holds a per-agent `asyncio.Lock` for the whole turn, so a second concurrent `chat()` waits and both turns land in order; two agent instances with the same `conversation_id` do not share it, and since a checkpointer save replaces the whole record (last writer wins, no revision check), keep a single `ConversationAgent` per conversation |
| `ContextStrategy` | `context.py` | Protocol: `trim(history) -> history`. `TurnCountStrategy(max_turns)` is the original built-in implementation, `ConversationAgent(max_history_turns=N)` is sugar for `context_strategy=TurnCountStrategy(N)` (passing both raises `ValueError`). `TokenBudgetStrategy(max_tokens, count_tokens)` drops oldest whole turns until under budget, given an injected token-counting callable (always keeps at least the most recent turn). `SummarizingStrategy(llm, max_turns=...)` behaves like `TurnCountStrategy` but folds dropped turns into a `SystemMessage` summary via the injected `BaseLLMProvider`'s synchronous `generate()` (not `agenerate()`), so `trim()` stays synchronous and the `ContextStrategy` protocol/`ConversationAgent` need no changes. |
| `Guardrail` | `guardrails.py` | `Guardrail = Middleware[GuardrailContext, AssistantMessage]` (the `core/middleware.py` primitive, parameterized over `GuardrailContext(messages)` in and `AssistantMessage` out); `Agent(guardrails=[...])` runs them through a `MiddlewarePipeline` wrapping generation (`before` can short-circuit with a canned `AssistantMessage`, `after` can inspect/reject the real one). `OutputNotEmptyGuardrail` is the shipped example: raises `AgentGuardrailError` if the final answer has no text and no tool calls. Policy is opt-in, not baked in. Guardrails also run on `run_streaming()` (through `think_from_stream()`), so a blocked answer raises before any text is yielded. |
| `retry_once_on_invalid` | `core/retry.py` | Shared "run, check, corrective-retry-once, else give up" helper (`attempt`/`check`/`correct` callables) used by malformed tool-call recovery (`AgentExecutor`), `response_schema` validation (`Agent.think()`) and `core/interfaces/llm/structured.py`; raises `RecoveryExhausted` (`core/errors.py`, carrying the failing `last_result`) if the retried attempt is still invalid. |

`Agent` builds its `response_schema` config, validation and correction message with `schema_config`, `schema_error` and `schema_correction` from `core/interfaces/llm/structured.py`. Its `model` defaults to `""`: the provider's bound model then applies.

### Error Types (`agents/errors.py`)

```
AgentError
├── AgentThinkError        (LLM call failed; carries the provider error's code/retryable/retry_after, or code "llm_error")
├── AgentActError          (tool execution failed at agent level)
├── AgentMaxIterations     (loop exceeded max_iterations; code "agent_max_iterations")
├── AgentRecoveryExhausted (the corrective retry of a tool call or a response schema still failed; code "agent_recovery_exhausted"; `last_message` holds the invalid answer. Not a `core.errors.RecoveryExhausted`, so the executor's own `except RecoveryExhausted` never catches it)
├── AgentGuardrailError    (raised by a concrete Guardrail, e.g. OutputNotEmptyGuardrail)
├── ToolApprovalRequired   (the run paused on tool calls that need approval; code "agent_tool_approval_required"; `pending` holds the held-back calls, `messages` the history at the pause; see Tool Approval)
├── InvalidApprovalDecisions (decisions passed to resume don't match the Pending Tool Calls exactly; code "agent_invalid_approval_decisions"; nothing runs)
└── ConversationSaveError  (a ConversationAgent turn succeeded but its checkpointer save failed; code "conversation_save_failed"; `answer` holds the turn's reply, kept out of `context`; chained `from` the save error)
```

Tool-level errors live in `tools/errors.py`:
```
ToolError
├── ToolNotFoundError
├── ToolRegistrationError
├── ToolCallValidationError  (raised by ToolRegistry.resolve_call on schema mismatch;
│                             tagged onto the resulting ToolMessage's metadata, see
│                             tools.registry.is_tool_validation_error())
├── ToolTimeoutError         (raised by ToolRegistry.resolve_call when a tool's
│                             per-call timeout, set via register(timeout=...), elapses)
└── ToolSourceNotAllowedError (raised by OCRTool when its OCRSourcePolicy denies a source)
```

## Design Decisions

- **Tools wrap a `core/interfaces` ABC or a component over one, never a concrete `integrations/` class** (`GenerateImageTool` wraps `BaseImageGenerator`; `TranscribeTool` wraps the `SpeechToText` component over `BaseSpeechToText`). MCP follows suit: `tools/mcp/` depends only on `BaseMCPClient`, so it imports without the `tools-mcp` extra; only `integrations/mcp/stdio/` imports the `mcp` SDK.
- **MCP wiring is async.** Servers come from `Settings.mcp_stdio_servers` (`{name: [command, *args]}`). Connecting is an async handshake, so `config/container.py::build_agent_async()` sits beside the sync `build_agent()`: `api/app.py`'s lifespan calls it and closes each client on shutdown; other callers (evals, scripts, tests) use `build_agent()` and get no MCP tools.
- **Per-tool `timeout`/`max_concurrency`, not `CircuitBreaker`/`RateLimiter`.** One slow or runaway tool is a per-call failure; those two guard a call site's sustained traffic. Their one call site is the LLM fallback chain (`FallbackLLMProvider`), not tools.
- **LLM fallback is opt-in:** `build_agent` wraps the LLM in `FallbackLLMProvider` (see `core/README.md`) only when `Settings.fallback_llm_models` is non-empty.
- **Token usage:** `ConversationAgent.with_conversation()` gives each fork its own `TokenUsageAggregator` (see `core/README.md`); `/chat` returns the conversation's total as `ChatResponse.usage`.
- **Usage limits** (`core/usage.py`, see `core/README.md`): `AgentExecutor(usage_limits=UsageLimits(...))` caps each run, counting every model call and tool call made inside it, those of components and agents inside tools included. `agent_node`/`handoff_node` pass `usage_limits` through. The run and conversation scopes are priced by the agent's `cost_estimator`, so a `cost_limit` without one raises `ConfigError` when the executor or `ConversationAgent` is built. `Agent.act()`/`act_stream()` refuse a batch of tool calls that would pass `tool_calls_limit` before any of them runs; the streaming loop checks the whole batch first, since it runs one `act_stream` per call. `UsageLimitExceeded` is never wrapped: `Agent` lets it through instead of turning it into `AgentThinkError`, and `ToolRegistry` and `safe_call`/`safe_stream` let it through instead of turning it into a tool error the model would read. The billed response that crossed a limit is kept in `error.last_message`; the turn keeps it only after the agent's output guardrails have passed it (`error.turn_message`, as they returned it), and drops it when one rejects it. An empty response's usage is now recorded before `AgentThinkError` is raised.

## Infrastructure notes

- **Observability**, the agent layer emits three kinds of span, all through
  `core/observability`'s typed observations (no backend name anywhere
  here, and a cheap no-op when no backend is installed):
  - `invoke_agent` (`executor.py`) wraps the whole think-act loop. `_LoopTrace`
    collects what makes a loop pathological rather than merely slow:
    `agent.iterations` against `.max_iterations`, the
    `.exit_reason` (`stop`, `max_iterations`, `recovery_exhausted`,
    `approval_required`, or the exception's type name), whether tool-call recovery fired
    (`.recovery_attempted`, notified by `retry_once_on_invalid`'s `on_retry` callback),
    and how many tool calls the model requested versus how many actually ran.
  - `execute_tool` (`tools/registry.py`), a `ToolRun` recording the tool's
    name, call id, kind and source, which is what makes an MCP tool
    distinguishable from a local one in a trace (the MCP adapter declares
    `ToolKind.REMOTE`/`mcp`, a plain `Tool` defaults to `ToolKind.FUNCTION`).
    Arguments and results contribute their size always, and a short digest
    and their content only under the opt-in content-capture switch (see
    `core/README.md`); streaming tools also report their chunk count.
  - `guardrail` (`guardrails.py`), a `GuardrailCheck` per `before`/`after`
    stage, via `TracedGuardrail`. `Agent` wraps every guardrail it is given, so any
    third-party object satisfying the `Guardrail` protocol gets a span
    without implementing anything extra, and a blocked request stops being an
    action with no trace evidence.

  Cost is attached in `agent.py::_record_usage`: the estimator prices each
  `TokenUsage` and `emit(ModelCost(...))` stamps it onto the current span.
  For a non-streamed call that is the enclosing span (the provider's own
  `chat` span is already closed by then), and when several model calls share
  one `invoke_agent` span the attribute reports the latest. A stream yields
  its usage chunk while its `chat` span is still open, so a streamed call's
  cost lands on that `chat` span.
  A model the estimator has no price for emits nothing, and
  `Agent.estimated_cost` is then `None`.

  `AgentExecutor.run`/`run_with_messages`/`run_in_place`/`run_streaming`/`resume_streaming` take an optional
  `conversation_id` and set it on the `AgentRun` observation;
  `ConversationAgent.chat()` and both API chat routes always pass one, so a
  session's spans correlate without an external join.

## Idempotent Tools and Partial History

A tool that has a side effect (sends an email, writes a record, starts a billed job) must be idempotent on `current_tool_call().idempotency_key`. `ToolRegistry` sets `ToolCallContext(tool_name, idempotency_key)` (`tools/call_context.py`, exported from `agents.tools`) around `tool.run` and around each advance of `tool.astream`; `current_tool_call()` returns it, or `None` outside a registry call.

```python
async def run(self, **kwargs: Any) -> Any:
    ctx = current_tool_call()
    key = ctx.idempotency_key if ctx else None
    return await safe_call(self._backend.send(MyInput(**kwargs), idempotency_key=key))
```

- Inside an agent the key is the model's call id. In the corrective retry the model issues new ids, so: a call re-emitted unchanged (same name, same canonical-JSON arguments) after it failed runs again under the failed call's key, so a tool can recognise a side effect it may have started; a call that succeeded is not run again (see below); a changed or new call gets its own id. Each earlier key is used once. If the provider reuses the failed call's id for another call in the retry, the re-emitted call runs under its own id instead, so no two calls share a key. Across a workflow resume of an `agent_node` keys still change: the model is asked again and issues new call ids.
- Inside a workflow `tool_node` the key is `run_id:node:step[:branch]:n` and survives `resume` (see `workflows/README.md`). `run_id` must be unique per run, or two runs share keys.
- Corrective retry: when a malformed tool call triggers the one corrective retry, a retried call with the same name and canonical-JSON arguments as a call that succeeded (`is_error=False`) in the failed attempt reuses that result under its new call id instead of running again. Each stored result is reused at most once; tool messages keep the assistant message's call order; `run_streaming` emits one final chunk for a reused call.
- Partial history: `AgentExecutor.run_in_place(messages, *, conversation_id=None)` appends the turn's messages to the given list as they happen (`run_with_messages` still works on a copy). When `ConversationAgent.chat` fails, history keeps the completed tool calls and their results, drops a trailing assistant message whose tool calls have no results, saves that history to the checkpointer (a save failure is logged, not raised) and re-raises the original error. On cancellation it only drops the dangling message and re-raises. A caller that resent the same message after a failed `chat` and relied on a clean history now sees the earlier user message and tool results; the next user message follows a tool message.
- `safe_call`/`safe_stream` set `ToolError.retryable` from a `PlatformError` cause, else `False`.

## Tool Approval

`ToolRegistry.register(tool, *, requires_approval=...)` gates a tool's calls behind a decision: `True` gates every call, a synchronous rule `Callable[[ToolCall], bool]` gates the calls it returns `True` for (a payment above a threshold, say). The gate lives on the registry, next to `timeout`/`max_concurrency`, so one tool can be gated differently per deployment. `needs_approval(call)` answers for one call; a call that would fail without running the tool anyway (unknown tool, invalid arguments) is never gated, so it fails as before and the corrective retry can fix it, and a rule only ever sees valid arguments.

When the model asks for a gated call, the executor (`run`, `run_with_messages`, `run_in_place`, `run_streaming`):

- checks every call of the reply first (a rule that raises stops the turn with nothing run);
- runs the calls that need no approval, in order, and appends their results;
- applies the corrective retry as usual: a retried reply replaces the whole attempt, so only the kept attempt can pause;
- raises `ToolApprovalRequired` with `pending` (the held-back `ToolCall`s: id, name, arguments) and `messages` (the history at the pause, ending with the model's request and the results of the ungated calls). `run_streaming` yields the kept attempt's events first, then raises from the iterator.

The history is the whole paused state: nothing else is stored. Only the calls that ran count against a `tool_calls_limit`. The `invoke_agent` span records exit reason `approval_required`, with the held-back calls counted as requested but not executed.

### Resuming with decisions

`run_with_messages(history, decisions=...)` / `run_in_place(history, decisions=...)` resume a paused run. `decisions` maps each Pending Tool Call id to `Approve()` or `Deny(reason=None)` (frozen Pydantic models in `tools/approval.py`, exported from `agents` and `agents.tools`). Before anything runs, the keys must equal the ids of the calls the history's last request left without a result; an extra or missing id, decisions with nothing pending, or pending calls with no `decisions` raise `InvalidApprovalDecisions`, and neither the model nor a tool is called. Then:

- approved calls run through the registry as usual (validation, timeout, concurrency, `execute_tool` span), concurrently, under their own call id as idempotency key;
- each denied call gets `ToolRegistry.refuse(call, reason)`: an error `ToolMessage` "Tool call '<name>' was denied[: <reason>]", traced as a failed `execute_tool` span, never a validation error, so no corrective retry;
- the results are appended in the order of the model's request, and the loop goes on with the next model call (which may pause again).

A resumed run is a new run with its own `invoke_agent` span (approved calls count as executed there). Accepted costs: its `max_iterations` and run-scope `usage_limits` start from zero, while conversation-scope limits and budgets keep counting; and a call that came out of a corrective retry runs under its own id, not the earlier failed call's key, since the retry's key mapping is not part of the history (the paused call never ran, so this cannot duplicate work).

`resume_streaming(history, decisions=...)` is the streaming resume, with the same checks (raised before the first event) and the same rules, except that the decided calls run one after another in the model's order rather than concurrently. It completes `history` in place, like `run_in_place`, and yields each decided call's final `ToolStreamChunk` (a denial as an error chunk) before the loop streams on as `run_streaming` does.

### Paused conversations

When a `ConversationAgent.chat()` turn pauses, the history keeps the unanswered request and the ungated results, is saved to the checkpointer (a failed save is logged; `ToolApprovalRequired` stays the raised error) and `ToolApprovalRequired` propagates. A paused history is never trimmed, since a context strategy could cut the request away from its results; the turn is trimmed when it completes. Then:

- `continue_turn(decisions)` finishes the turn through `run_in_place(history, decisions=...)`, under the same turn lock and usage scope as `chat()`, with the same save rules (`ConversationSaveError` with `answer` when the save after success fails). It may pause again. With nothing pending, or with decisions that do not match, it raises `InvalidApprovalDecisions`. A failure before any decided call ran (the decisions are refused, or a usage limit stops them) leaves the turn paused; a later failure keeps the results like any failed turn.
- `ConversationAgent.resume(...)` reloads a paused record as is, so a new process can call `continue_turn`.
- `chat()` while calls are pending denies each one first (`ToolRegistry.refuse`, reason "the user sent a new message instead", traced as a failed `execute_tool` span outside any `invoke_agent` span), then handles the new message in the same turn.

### Above the agent

`ToolApprovalRequired` crosses every layer unchanged, like `UsageLimitExceeded` (`AGENTS.md` §4):

- **Workflows**: a paused `agent_node` fails its Node like any error: the after-failure Checkpoint names that Node and the error propagates. `resume` runs the Node again from its saved state, so the model asks again and the run pauses again; the gated tool never runs. Pausing and resuming a Node with decisions is not supported yet.
- **Evals**: `EvalRunner` records a paused case as failed, error "paused for approval of tool call(s) <names>; an eval case cannot approve them", and the run goes on.
- **API**: `/chat` and `/chat/stream` answer a pause as 500 `internal_error` (the code is not in `api/errors.py`). No settings key gates a tool yet, so `build_agent()` cannot produce a pause; approval endpoints come with that key.

## Adding a New Tool

1. Create `agents/tools/<name>/tool.py`
2. Define an `input_schema` class (Pydantic `BaseModel`)
3. Implement the `Tool` protocol: set `name`, `description`, `input_schema`; implement `async run(**kwargs) -> Any`
4. Wrap provider calls with `safe_call()` from `safe_execution.py` so errors surface as `ToolError`
5. Register with `ToolRegistry` at construction time
6. If the tool has a side effect, make it idempotent on `current_tool_call().idempotency_key` (see above)

```python
class MyTool:
    name = "my_tool"
    description = "Does something useful."
    input_schema = MyInput

    def __init__(self, backend: BaseMyProvider) -> None:
        self._backend = backend

    async def run(self, **kwargs: Any) -> Any:
        input = MyInput(**kwargs)
        return await safe_call(self._backend.do_thing(input.value))
```
