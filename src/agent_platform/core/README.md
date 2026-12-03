# Core: Library-Independent Foundation

## Design

`core/` is the **near-zero-dependency foundation** of the platform. It defines everything that does not depend on an external library, pure Python ABCs, Pydantic schemas, enums, and error types. That now includes observability: `interfaces/tracing/` declares the `BaseTracer`/`Span` contract plus a working no-op default, while every real backend (Langfuse today) lives in `integrations/tracing/`, so no telemetry SDK is a runtime dependency of this layer. No integration, component, pipeline, or agent ever imports from outside `core/` for its base abstractions.

## Directory Layout

```
core/
├── base.py           # Entity (UUID mixin), Timestamped
├── config.py         # ProviderConfig (base class every interfaces/<domain>/config.py extends), ModelConfig (ProviderConfig subclass adding `model: str`, for model-backed domains), RequestOptions (ProviderConfig subclass adding `timeout`/`max_retries`, mixed in by network-bound domains' configs)
├── errors.py         # PlatformError and its core subclasses (ProviderError, ConfigError, …)
├── retry.py          # retry_async()/retry_sync() per-call retry and the with_retry(translate=) decorator: exponential backoff, honors PlatformError.retryable, translates each failed attempt first when given `translate`; retry_once_on_invalid(): run, check, corrective retry once, else RecoveryExhausted
├── resilience.py     # CircuitBreaker (open/half-open/closed state machine), RateLimiter (token bucket)
├── middleware.py     # Middleware protocol + MiddlewarePipeline: generic pre/post hooks around a typed operation
├── persistence.py    # Checkpointer[StateT] protocol (save/load/delete) + InMemoryCheckpointer
├── clock.py          # Clock protocol (now() -> tz-aware UTC datetime) + SystemClock; injected by the composition root or caller, never instantiated on a feature path below it
├── codec.py          # RecordCodec: versioned JSON envelope for stored records, base64 bytes, upgrade chain
├── token_usage.py    # TokenUsageAggregator: accumulates TokenUsage per string key
├── usage.py          # Usage, UsageLimits, UsageTally, UsageLimitExceeded, UnpricedModelError, usage_budget(): usage scopes and opt-in limits
├── cost.py           # CostEstimator protocol (cost_for -> float | None, None = no price), ModelPricing (with optional cache rates), StaticPricingTable
├── credentials.py    # Credentials (secrets only, e.g. api_key), ClientOptions (base_url/timeout/max_retries)
├── observability/    # What the platform observed, in its own vocabulary (the contract lives in interfaces/tracing/)
│   ├── facts.py      #   Observation base + @Fact-annotated fields, flatten() -> span attributes
│   ├── observations.py #  The vocabulary itself: LLMCall, LLMBatch, ModelCost, ToolRun, AgentRun, GuardrailCheck, WorkflowNode, Handoff, PipelineRun, Retrieval, ComponentRun
│   ├── runtime.py    #   observe(observation) (one span), emit(observation) (facts on the enclosing span), current(kind)
│   ├── tracer.py     #   Tracer registry: set_tracer()/get_tracer()/reset_tracer(), current_span()
│   ├── content.py    #   Opt-in payload capture: capture_content(), payload_facts()
│   └── decorators.py #   @traced(Observation, **facts): wrap any sync or async function in one
├── similarity.py     # Vector similarity math helpers (compute_similarity, similarity_bounds), used by components/ and evals/
├── interfaces/       # ABCs for every capability (the "contract" layer)
│   ├── llm/
│   ├── embeddings/
│   ├── vad/
│   ├── ocr/
│   ├── vector_store/
│   ├── reranking/
│   ├── chunking/
│   ├── speech/
│   ├── translation/
│   ├── clustering/
│   ├── classification/
│   ├── loader/
│   ├── image_generation/
│   ├── dataset/
│   ├── moderation/
│   ├── web_search/   # BaseWebSearchProvider: search()/asearch() are concrete template methods over
│   │                   #   abstract _search()/_asearch(); the base applies the `published_before`
│   │                   #   filter (drops undated results, fail closed) and the `max_results` cut, so
│   │                   #   no provider can skip them. The filter trusts the date the source states,
│   │                   #   not the content (edited or backdated pages pass). Schemas: `schemas/web_search.py`
│   ├── tracing/      # BaseTracer + Span protocol + NoOpTracer default (see below),
│   │                   #   the one domain whose "no provider installed" case is a
│   │                   #   usable implementation rather than an error
│   └── mcp/          # BaseMCPClient: connect()/aclose() + list_tools()/call_tool(),
│                       #   the one domain ABC that owns connection lifecycle (an MCP
│                       #   server is a stateful session, not a stateless per-call provider)
└── schemas/          # Pydantic v2 data structures (shared across all layers)
    ├── document.py
    ├── chunk.py
    ├── embedding.py
    ├── score.py
    ├── token.py
    ├── span.py
    ├── cluster.py
    ├── message.py
    ├── conversation.py
    ├── conversation_record.py  # ConversationRecord: what a ConversationAgent persists (messages + cumulative Usage), format 2
    ├── usage.py      # Usage: tokens, requests, tool calls and embedding tokens of one usage scope
    ├── mcp.py        # MCPToolSpec: one MCP server tool's name/description/raw JSON Schema
    ├── bounding_box.py
    ├── dimensions.py
    ├── vector.py     # SparseVector
    ├── web_search.py # WebSearchQuery (tz-aware `published_before`), WebSearchResult (`published_at` only when the source states it, `retrieved_at` from the injected Clock)
    └── enums.py
```

### `interfaces/`: The Contract Layer

Each subdirectory follows a fixed pattern (example: `interfaces/llm/`):

```
interfaces/<domain>/
├── base.py           # ABC (e.g. BaseLLMProvider) with abstract async methods
├── config.py         # Pydantic config model for the domain
└── response.py       # Pydantic response model(s), only in domains that define their own (llm, embeddings, classification, clustering, moderation)
```

`interfaces/tracing/` has no `config.py` (see below).

`interfaces/llm/` has nine files beyond that fixed pattern: `batch.py` (`BaseBatchLLMProvider`, the async batch submit/poll/fetch mixin), `errors.py` (the `LLMError` subtree), `structured.py`, `tool_spec.py` and `tool_calls.py` (all below), and `fallback.py`'s `FallbackLLMProvider` (+ `FallbackEntry`), a `BaseLLMProvider` implementation that tries an ordered list of other `BaseLLMProvider`s, one `CircuitBreaker` per entry, falling through to the next on every failure except one the caller owns (`UsageLimitExceeded`, `UnpricedModelError`) or a pin violation (`LLMServedModelMismatchError`, so a served-model or Ollama digest mismatch propagates instead of switching to another model), though only a retryable one counts against that entry's circuit (see `resilience.py` below). It belongs here rather than in `integrations/` because it composes the ABC generically and imports no vendor SDK, same rule as everything else in `interfaces/`.

#### Reproducible LLM calls (opt-in)

The Pinned Model, `RecordingLLMProvider` and `ReplayLLMProvider` are opt-in wrappers a caller composes explicitly. Chat, streaming, `ConversationAgent`, `config/container.py::build_agent` and the `api/` routes never wrap a provider in them, and a change must not make them a default. They refuse streaming (`stream`), an alias version such as `latest`, and a served model that differs from the pin (detail below).

`provenance.py`, `recording.py` and `replay.py` make an LLM call auditable, generic over the ABC with no vendor SDK (hence core). `provenance.py` holds `PinnedModel` (exact version, optional `weights_digest`; an alias such as `latest` is rejected; a `pinned` stored by 0.2.0 carries two date fields that are ignored on load), `WeightsDigestConfig` (the runtime-checkable `Protocol` with `expected_digest: str | None` that a config must satisfy to serve a digest pin; `OllamaGenerationConfig` does so structurally), `request_hash`/`response_hash` (hash scheme v1, below), `CallRecord` (carries `hash_scheme`; a record of another scheme fails validation), the `CallRecorder`/`CallRecordSource` protocols, `InMemoryCallRecords` and `resolve_pinned_config` (a config naming another model raises `ConfigError`; under a `weights_digest` pin the config must be a `WeightsDigestConfig` with an equal `expected_digest`, so a missing config, a provider that cannot check weights or another digest raises `ConfigError`, and the digest lands in the hashed request). `RecordingLLMProvider` calls only the pinned model and passes a `CallRecord` to the injected recorder before returning; a recorder failure fails the call, a failed call is not recorded, a response whose `model` (the id the vendor served) differs from the pin raises `LLMServedModelMismatchError` and is not recorded, and `stream` is refused (use `agenerate`). `ReplayLLMProvider` answers from a `CallRecordSource` without any network call and raises `LLMReplayMissError` on a missing, mismatched or tampered record, or one whose served model or `weights_digest` differs from the pin. A pinned local fallback wraps each `FallbackEntry` provider in its own `RecordingLLMProvider`.

Hash scheme v1 is a stored format: callers keep Call Records and replay them. The canonical payload (`canonical_request`) keeps only what the model sees: message and content-block fields minus `id`, `created_at` and `metadata` (and a document's `id`, `metadata` and `source`), tool names, descriptions and `input_schema`, and config fields minus `timeout` and `max_retries`. Model fields set to `None`, `[]` or `{}` are dropped, so a release that adds an optional field leaves existing hashes valid; caller data inside a field (tool arguments, a JSON schema) is never pruned. Every number becomes a string (`str` for integers, `repr` for floats; NaN and infinity raise `ValidationError`), booleans and `null` stay, bytes become URL-safe base64. The payload is serialized as JSON with sorted keys, no whitespace and UTF-8 (`ensure_ascii=False`), and the digest is written `sha256:<hex>`. `tests/core/interfaces/llm/test_provenance.py` pins a golden digest: that test is the detector. Any change that alters the canonical form or the digests (a schema field, a pydantic upgrade that changes `model_json_schema()`) bumps `hash_scheme`; records of an older scheme fail validation and are re-recorded. The golden value is never edited in place.

`interfaces/llm/structured.py` holds `generate_structured(llm, prompt, output_type, config)`: it asks for the JSON schema of a `BaseModel` (or plain text for `str`), validates the answer, and re-asks once through `retry_once_on_invalid`. It returns a `StructuredResult` (`output`, `usage` summed over every attempt, `response` of the accepted attempt) or raises `StructuredOutputError`. `Agent` reuses its `schema_config`, `schema_error` and `schema_correction` functions; `components/generation/llm_task/` builds on it.

`interfaces/llm/tool_calls.py` turns the model's raw tool-call output into `ToolCall`s, the same way for every provider and for streamed and whole responses alike. `tool_call_from_json(call_id, name, raw_arguments)` never raises: arguments that are not a JSON object leave `arguments` empty and set `arguments_error`, so the registry rejects the call and the agent makes a Corrective Retry instead of failing the turn. `assemble_tool_calls(deltas)` joins streamed `ToolCallDelta` fragments by index and parses each call through it. Adapters whose SDK returns arguments as a JSON string call `tool_call_from_json`; `Agent` calls `assemble_tool_calls` on streamed responses.

`interfaces/llm/tool_spec.py` holds `ToolSpec`, the read-only `Protocol` (`name`, `description`, `input_schema`) that the `tools: Sequence[ToolSpec] | None` parameter of `BaseLLMProvider` takes: all an adapter needs to declare a tool to the model. `agents/tools/base.py::Tool` satisfies it structurally, so neither `core/` nor `integrations/` imports `agents/`, not even under `TYPE_CHECKING` (import-linter counts those imports, `exclude_type_checking_imports = false`).

An interface ABC **never imports from any layer above `core/`** (`integrations/` through `evals/`). It may only use `core/schemas/`, `core/config.py`, `core/errors.py`, and `core/credentials.py`. Every domain's `config.py` defines a `<Domain>Config` that extends `core/config.py`'s `ProviderConfig`, the shared base for all provider configs. Domains whose providers are parameterized by a model id (llm, embeddings, reranking, speech, image_generation) extend `ModelConfig` instead, which adds `model: str` on top of `ProviderConfig`; domains without a model concept extend `ProviderConfig` directly (loader, chunking, clustering, vad, classification, dataset) or through `RequestOptions` when they are network-bound (ocr, translation, vector_store, moderation, web_search, mcp). Model-backed domains mix in `RequestOptions` as well.

**Where a field belongs:** put it on the shared `<Domain>Config` only if almost every provider in the domain actually uses it. If just one or two do, it belongs on that provider's own `config.py` instead (e.g. `max_samples` lives on `SileroVadConfig`, not `VADConfig`, since only Silero needs it). Fields no provider uses get deleted, not kept around. One exception: a field a cross-cutting caller sets regardless of backend (`OCRConfig.min_confidence`) can stay on the shared config even if a specific provider ignores it. `GenerationConfig.reasoning_effort` and `parallel_tool_calls` use this exception: callers set them whatever the provider, and a provider without the control warns and skips the field.

**Defaults across providers:** don't hardcode one vendor's default onto the shared config, since other vendors often default differently for the same knob. Use `None` for "unset" and forward the field conditionally (`if config.x is not None`), so an untouched field lets each provider's own default apply (see `GenerationConfig.temperature`).

**Required parameters never live on config:** `config` is always optional (`config: ConfigT | None = None`) on every ABC method, so a caller can always omit it and get provider defaults. That means any value a call cannot proceed without (a path, a query string, the text to classify, the items to embed, …) must be its own positional/keyword parameter on the method, never a `Config` field, even a required one, since a required config field would force every caller to construct a config just to make an otherwise-optional-looking argument work (`BaseDatasetProvider.load(self, record_type, path, config=None)` puts `path` directly on the signature rather than inside `DatasetConfig`, for exactly this reason). Concretely: no `<Domain>Config` field is ever declared without a default; every field has a `None` or concrete default so the config stays fully optional as a whole.

### `schemas/`: Shared Data Structures

What each content type means (Document vs Chunk, the four Documents, Transcript and Utterance) is defined in the root `GLOSSARY.md`; name new schemas with its terms.

All Pydantic v2 models live here. They are the currency passed between layers, a component returns a schema type, a pipeline accepts one, a tool wraps one.

### `errors.py`: Error Hierarchy

```
PlatformError
├── ProviderError
│   └── LLMError                (`interfaces/llm/errors.py`)
│       ├── LLMGenerationError
│       ├── LLMTimeoutError
│       ├── LLMRateLimitError
│       └── LLMContextWindowError
├── ConfigError
├── NotFoundError
├── ValidationError
│   └── RecordFormatError       (stored record unreadable: bad JSON, envelope or payload)
│       └── UnsupportedFormatVersionError  (written by a newer format version)
├── MissingCredentialError
├── RecoveryExhausted          (one corrective retry still failed; carries `last_result`)
│   └── StructuredOutputError  (`interfaces/llm/structured.py`; adds summed `usage`)
├── AgentError                  (`agents/errors.py`)
│   ├── AgentThinkError
│   ├── AgentActError
│   ├── AgentMaxIterations
│   ├── AgentRecoveryExhausted  (not a `RecoveryExhausted`; see `agents/README.md`)
│   └── AgentGuardrailError
└── ToolError                   (`agents/tools/errors.py`)
```

Every error carries `code`, `retryable`, `retry_after` and `context` fields. `retry_after` is the number of seconds the failing service asked callers to wait (from a `Retry-After` header), or `None`; `retry_async`/`retry_sync` wait at least that long, capped at `MAX_RETRY_AFTER_SECONDS` (30 s). `retry.py` holds the retry loop in two per-call functions, `retry_async(attempt_once, max_attempts=...)` and `retry_sync(...)` (exponential backoff with jitter, `retry_on` configurable; the sync one sleeps with `time.sleep`), and the `with_retry()` decorator delegates to the async one. They check this flag: if a caught exception is a `PlatformError` with `retryable=False`, it re-raises immediately instead of burning through retry attempts. `with_retry(translate=fn)` calls `fn(exc)` on every failed attempt and retries on the result, so a `PlatformError(retryable=False)` stops at once: a new error is raised `from` the original, an error `fn` returns unchanged is re-raised as it is, and `asyncio.CancelledError` is never translated. `core` stays vendor-free: the non-LLM `integrations/` call sites pass `integrations/sdk_errors.py::translate_sdk_error` (see `integrations/README.md`), so the flag-check applies there. A `@with_retry()` call site without `translate=` that sits inside an outer `@error_logged(re_raise=ProviderError)` only sees the raw SDK exception, and the flag-check is a no-op. The `llm` providers are the exception: `NativeLLMProvider.generate`/`agenerate` classify each vendor error as temporary or not inside one attempt (`ProviderError(retryable=...)`) and run the attempts through `retry_sync`/`retry_async`, so a bad request fails after one call and `retryable` is honored.

### `interfaces/tracing/`: The Backend Contract

Observability is split like any other domain: `core` owns the contract, `integrations/tracing/` owns the backends.

`interfaces/tracing/` holds the generic layer, with no tracing SDK imported anywhere in it:
- `span.py`: the `Span` protocol (`set_attribute()`, `record_error()`, `trace_id`, `span_id`) and `AttributeValue`, the narrow set of value types an attribute may hold. It is a `Protocol` rather than an ABC because implementations adapt a backend's own span object instead of subclassing ours. `record_error(exc, record_exception=False)` is for call sites that catch and swallow an error (rather than re-raise it) but still need the span tagged as failed, e.g. tool calls in `agents/tools/registry.py`. `trace_id`/`span_id` exist so a caller can correlate a trace with data submitted to a backend out of band, e.g. attaching an eval score or user feedback to a Langfuse/LangSmith trace after the fact.
- `base.py`: `BaseTracer`, a single `start_span(name, attributes)` returning a context manager. The seam is deliberately at the tracer level, not the span-context level: an implementation delegates parent/child nesting and cross-task context propagation to its backend rather than reimplementing them.
- `noop.py`: `NoOpTracer`/`NoOpSpan`, the default. This is what lets every call site use `observe()` unconditionally with no "is tracing enabled" branch and no tracing extra installed.

Backend selection and the Langfuse wiring live in `integrations/tracing/` and `integrations/README.md`.

### `observability/`: Typed Observations

`core` describes **what the platform observed, in the platform's own words**. It never spells a backend's field names: `integrations/tracing/langfuse/mapping.py` is the single place the platform's vocabulary is translated into Langfuse's. That is what lets a backend change its fields without a single call site changing.

The unit is an `Observation`: a mutable dataclass whose fields are annotated with `Fact`.

```python
@dataclass
class ToolRun(Observation):
    operation = "execute_tool"

    tool_name: Annotated[str, Fact("tool.name")]
    call_id: Annotated[str | None, Fact("tool.call.id")] = None
    arguments: Annotated[Any | None, Fact("tool.arguments", payload=True)] = None
```

One object therefore declares everything a backend needs, and `facts.py::flatten()` derives all of it:
- the **span attributes**, from every non-`None` fact;
- the **payload policy**, from the facts marked `payload=True`, which expand into `{key}.size` always and `{key}.digest` and `{key}.content` only when capture is on.

Adding a fact is one annotated field rather than an edit in several places.

`observations.py` holds the vocabulary itself, and is the only file to read to know what the platform reports: `LLMCall`, `LLMBatch`, `ModelCost`, `ToolRun`, `AgentRun`, `GuardrailCheck`, `WorkflowNode`, `Handoff`, `PipelineRun`, `Retrieval`, `ComponentRun`. A layer with a concept `core` has no business knowing about declares its own locally instead, which is what `evals/runner.py` does with `_EvalCaseRun`.

### `observability/runtime.py`: `observe`, `emit`, `current`

`observe(observation)` runs a unit of work: it opens one span named after `observation.operation_name` and tags a failure (raised or swallowed via `record_error`) with `error.type`. Duration is the span's own, so nothing here times the block.

Observations are mutable on purpose, because most of what is worth recording is only known once the work is done. `observe` yields the observation back, records what was known when the span opened, and flushes whatever changed when it closes:

```python
with observe(LLMCall(provider="openai", request_model=model)) as call:
    response = await client.chat(...)
    call.response_model = response.model
    call.input_tokens = response.usage.input_tokens
```

`emit(observation)` is the event counterpart: facts are stamped on whatever span is already open, but there is no duration, because there is nothing to time. It is for a step inside someone else's unit of work: what a retrieval found (`Retrieval`), who a workflow node handed off to (`Handoff`), what a finished model call cost (`ModelCost`, priced only after the call it describes has ended).

`current(ObservationType)` returns the innermost open observation of that type, so code nested under someone else's `observe` can annotate it without that object being threaded through every signature in between.

`tracer.py` is the registry behind both: `set_tracer()` installs the process-wide backend once at startup (`api/app.py`, via `config.container.build_tracer()`) and `reset_tracer()` restores the no-op. Nothing here selects or knows about a backend.

### `observability/content.py`: Opt-In Payload Capture

Prompts, tool arguments and tool results are the most useful thing in a trace and the most likely to contain personal data, so they are **off by default**. What is always exported is the size of a payload, never its content: `payload_facts(value)` returns its serialized size in bytes, which reveals only the payload's length and is enough to spot an oversized argument without a backend ever seeing the text. Its 16-character sha256 digest, which tells two identical calls apart, is exported only with capture on: it is unsalted, so a value from a small space (an email, a yes/no) can be brute-forced from it, and equal values link across users.

`capture_content()` decides whether the content and digest are exported, reading `AGENT_PLATFORM_CAPTURE_CONTENT` per call, so toggling it needs no restart. It is the only switch: a backend never decides capture itself. It also covers errors: without it, a span's error carries the exception type only, never its message or stack trace.

### `observability/decorators.py`: `@traced`

`traced(ObservationType, **facts)` wraps any function, sync or async, in `observe(ObservationType(**facts))`. It exists so that instrumenting a whole unit of work is one line and no indentation change, which is what makes it practical to trace every pipeline entry point (`pipelines/`) and every `Component.arun` (`components/base.py` applies it automatically in `__init_subclass__`). A fresh observation is built per call, since an observation is mutable; anything only known at runtime is set through `current(...)` inside the body. It preserves the wrapped function's identity through `functools.wraps`, so it composes with the rest of the decorator stack.


### `resilience.py`: Circuit Breaker & Rate Limiter

Sits alongside `retry.py` rather than replacing it: `with_retry()` retries a single failing call, `CircuitBreaker` and `RateLimiter` guard a call site's overall traffic. `CircuitBreaker(failure_threshold, reset_timeout)` wraps an async callable via `call(func, *args, **kwargs)`; it tracks consecutive failures, opens (raising `ProviderError(retryable=True)` without invoking `func`) once `failure_threshold` is hit, and moves to half-open after `reset_timeout` seconds elapse, a single success there closes it again, a failure reopens it. A `PlatformError` with `retryable=False` (a bad request, a revoked key) is re-raised without counting as a failure, since it says nothing about the service being down. `RateLimiter(rate, burst=None)` is a token-bucket limiter (`burst` defaults to `rate`, i.e. one second of headroom); it raises `ConfigError` when `rate <= 0` or the capacity (`burst`, else `rate`) is below 1, since a bucket that cannot hold one token would block every `acquire()` forever; `await acquire(tokens=1.0)` blocks until enough tokens have replenished. Both are generic over any async callable, no `agents/tools/` concept involved. `record_success()`/`record_failure()`/`record_error(exc)` on `CircuitBreaker` are public (not just reachable through `call()`; `record_error` applies the non-retryable rule before counting) so a call site that can't route through an awaited wrapper, a sync call, or one step of a streaming response, can still report the outcome; `core/interfaces/llm/fallback.py::FallbackLLMProvider` is the first such consumer. Both are wired into that LLM fallback chain: one `CircuitBreaker` per entry, and an optional `RateLimiter` shared by all entries (`rate_limiter=`), which `config/container.py::build_llm_with_fallback` builds from `Settings.llm_rate_limit`/`llm_rate_limit_burst` when fallback models are configured.

### `middleware.py`: Generic Pre/Post Hooks

`Middleware[CtxT, ResultT]` is a `Protocol` with `async before(ctx: CtxT) -> ResultT | None` and `async after(ctx: CtxT, result: ResultT) -> ResultT`; a non-`None` return from `before` short-circuits the pipeline (the operation and every `after` are skipped, that value becomes the result). `CtxT` and `ResultT` are separate type parameters since the context an operation reads from and the value it produces are often different types (e.g. `agents/guardrails.py`'s `GuardrailContext` in, `AssistantMessage` out); collapsing them into one parameter would make `before`'s short-circuit return type wrong for any such consumer. `MiddlewarePipeline[CtxT, ResultT]` composes a list of them: `run(ctx, operation)` calls each `before` in order, runs `operation(ctx)` if none short-circuited, then calls each `after` in *reverse* order so the first middleware wraps outermost, matching the usual decorator/onion model. `after(ctx, result)` runs those `after` hooks alone, for a result that reached the caller another way (`Agent` checks the reply carried by a `UsageLimitExceeded` with it). No `Agent`/`Tool` concept, reused later for agent guardrails and tool-call approval hooks.

### `persistence.py`: Checkpointing

`Checkpointer[StateT]` is a `Protocol` with `async save(key, state) -> None`, `async load(key) -> StateT | None` and `async delete(key) -> None` (a missing key is a no-op). Each call saves or loads the whole record, and the last writer wins (no revision check), so callers keep a single writer per key: one `ConversationAgent` per conversation, one process per workflow run. `InMemoryCheckpointer[StateT]` is the default implementation, a plain dict keyed by `key` that stores objects as they are, with no serialization. Generic over `StateT`, so it works for a `ConversationAgent` conversation (`Checkpointer[ConversationRecord]`) or a `workflows/` run (`Checkpointer[WorkflowCheckpoint[S]]`) alike. `integrations/persistence/sqlite/` is the reference durable backend; any other store (Redis, Postgres) implements the same three methods and encodes records with `codec.py`.

### `codec.py`: Versioned Record Format

`RecordCodec(record_type)` turns a record into JSON and back through a pydantic `TypeAdapter`, so a generic type decodes through its concrete parametrization (`RecordCodec(WorkflowCheckpoint[MyState])`). `encode`/`decode` use the envelope `{"format_version": <int>, "payload": <JSON>}`; `encode_payload`/`decode_payload(format_version, payload)` handle the payload alone, for a store that keeps the version in its own column.

- **The record type owns its version.** `FORMAT_VERSION: ClassVar[int]` (1 when absent) is what `encode` writes. `FORMAT_UPGRADES: ClassVar[Mapping[int, Callable]]` maps a version `n` to a function that turns a version-`n` payload into a version-`n+1` one. An upgrade receives the payload as stored, plain JSON values still in tagged form: a bytes value is `{"__codec__": "bytes", "value": ...}` and an escaped dict is `{"__codec__": "dict", "value": {...}}` (see Bytes below), and it must return the same form; `decode` chains them up to the current version (tolerant reader). Bump the version and add an upgrade only for a change an old payload cannot validate against (a rename, a new required field); a new field with a default needs neither, unless old code must not read the new payload: older code ignores an unknown field and, if it saves the record back, drops it. `WorkflowCheckpoint` format 2 bumps for that reason: an older release resuming a run would drop its stored `usage` and let a budget undercount, so it refuses the newer checkpoint instead.
- **Errors.** A version newer than `FORMAT_VERSION` raises `UnsupportedFormatVersionError` (its `context` carries both versions): the store was written by a newer release. Invalid JSON, a missing envelope key, a non-integer or negative version, a missing upgrade step, an upgrade that fails on the payload, and a payload that does not validate all raise `RecordFormatError`; so does a record that cannot be encoded. No raw pydantic or `json` error escapes. Messages never quote stored content: a validation failure gives only the count and types of its errors, an upgrade failure only the exception type; the original stays on `__cause__`.
- **Bytes.** Pydantic writes `bytes` into JSON as UTF-8, which fails on image and audio content. The codec writes every bytes value as `{"__codec__": "bytes", "value": "<base64>"}` and turns it back into bytes before validation, so `ImageDocument`/`AudioDocument` content round-trips exactly without changing any model's own `model_dump_json`. `__codec__` is the one reserved key: a dict of the record that itself contains it as a str or bytes key (model output in `ToolCall.arguments`, say) is escaped as `{"__codec__": "dict", "value": {...}}`, so stored data never passes for a tag and every dict round-trips. JSON keys are text, so a bytes dict key comes back as its UTF-8 str. NaN, `inf` and `-inf` (which pydantic would write as `null`, and which standard JSON cannot spell) are stored as `{"__codec__": "float", "value": "nan" | "inf" | "-inf"}` and come back as floats, in typed fields and inside `Any` values alike; the stored JSON stays standard. A tagged value of an unknown kind or shape raises `RecordFormatError`.
- JSON output is ASCII, so a lone surrogate in a string is escaped (`\ud800`) and round-trips; a record nested deeper than the Python recursion limit raises `RecordFormatError` on encode and decode.
- JSON loses Python-only types inside `Any` fields (a `datetime` in `metadata` comes back as a string, a tuple as a list), as with any JSON store.
- The codec dumps the record in python mode and writes the JSON itself, so json-only serializers (`field_serializer(..., when_used="json")`, `PlainSerializer(when_used="json")`) and a model's `ser_json_*` config do not apply: the stored form is the python-mode dump, and a value that only such a serializer can turn into JSON raises `RecordFormatError` on encode.

It uses the standard library's `json` and `base64` beside pydantic, and does no IO.

### `token_usage.py`: Token Accounting

`TokenUsageAggregator` accumulates `TokenUsage` (see `schemas/token.py`) under an arbitrary string key via `record(key, usage)`, using `TokenUsage.__add__`. `total_for(key)` returns that key's running total (`TokenUsage.zero()` if unseen), `restore(key, usage)` replaces it (how `ConversationAgent.resume` brings back a saved conversation's usage), `grand_total()` sums across every key, `keys()` lists recorded keys. No opinion on what the key means, a conversation id, a session id, a workflow-run id all work the same way. Wired into `agents/agent.py::Agent` (optional `token_usage_aggregator`/`usage_key` constructor params, recorded after every `_generate()`/`think_stream()` call) and exposed via `Agent.token_usage`; `ConversationAgent` passes its own `conversation_id` as the key, so `agent.token_usage` is the running total for that conversation. `config/container.py::build_agent` wires one in by default; `api/app.py`'s `/chat` route returns it as `ChatResponse.usage`.

### `usage.py`: Usage Scopes and Limits

A `UsageTally` is a running `Usage` (billed `TokenUsage`, model responses `requests`, `tool_calls`, `embedding_tokens`, and their USD `cost`) with optional `UsageLimits`, named after Pydantic AI's: `request_limit`, `tool_calls_limit`, `input_tokens_limit`, `output_tokens_limit`, `total_tokens_limit`, `per_request_input_tokens_limit` and `cost_limit`. Every limit is `None` (off) by default. A tally counts while it is bound to the current context (`track_usage`). One is bound per scope:

- **run**: `AgentExecutor(usage_limits=...)`, one per `run*` call, priced by the agent's `cost_estimator`;
- **conversation**: `ConversationAgent(conversation_usage_limits=...)`, bound for each whole turn and saved in the `ConversationRecord` (format 2), so the limit spans the conversation's lifetime, restarts included; priced by the agent's `cost_estimator`;
- **budget**: `with usage_budget(limits, cost_estimator=...) as tally:` in host code. Budgets nest, and with no limits a budget only measures (`tally.usage`).

**Cost.** A tally with a `cost_estimator` (`cost.py`) prices each call with the model the call *requested* (`NativeLLMProvider._model_name(config)`, an embedding config's `model`), not the vendor's `response.model`, whose dated ids (`gpt-4o-2024-08-06`) a pricing table rarely lists. A tally without an estimator leaves `cost` at 0. `cost_limit` fails closed: a tally with one and no estimator raises `ConfigError` when it is created (so `AgentExecutor`/`ConversationAgent` raise at construction), and a call to a model the estimator can't price raises `UnpricedModelError` (a `ConfigError`, `code="unpriced_model"`) before it is sent. List every model a call can be made with in the pricing table, fallback and embedding models included, with a zero price for local ones. In a measuring scope an unpriced model adds no cost and logs one warning per model.

Because the binding is a context variable, every model call made inside counts, at any depth: an agent, a component inside a tool, a summarizer, an eval judge. Bind only around code that does not `yield` (see `track_usage`).

LLM providers report through two functions. `check_before_request(model)` runs before each call and refuses the call that would pass `request_limit`, a token count or the cost already at its limit, or an unpriced model under a `cost_limit`. `record_llm_usage(usage, model=..., response=...)` runs after each response: it adds the response to every bound tally, then raises when a token or cost limit is passed. `NativeLLMProvider` calls both. Its retries inside one call count as one request, and a stream raises only after its last chunk has reached the caller. A host-written `BaseLLMProvider` must call them too, passing the requested model, or its calls go uncounted (and, under a `cost_limit`, are refused as unpriced). Batch results are counted by `record_batch_usage(responses)`, which the OpenAI and Anthropic `fetch_batch_results` call: each response at full price (an overestimate of the batch discount) and priced by its `response.model`, since a fetch has no request model. It never raises a limit (the batch is already billed; the next request is refused instead), but under a `cost_limit` an unpriced model raises `UnpricedModelError` before anything is recorded, so a fetch retried after fixing the pricing counts once. Fetching the same batch twice counts it twice. Embedding calls report through `check_before_embedding(model)` and `record_embedding_usage(input_tokens, model=...)`, which `NativeEmbeddingProvider` calls: they add `Usage.embedding_tokens` and its cost, and only `cost_limit` checks them (`tokens` and `requests` stay model-only). A vendor that reports no count (`EmbeddingResponse.input_tokens is None`: Google's Gemini API, Hugging Face) adds nothing, and under a `cost_limit` logs one warning per tally. `charge_tool_calls(n)` (in `Agent.act`/`act_stream`) refuses a batch of calls that would pass `tool_calls_limit`, running none of them.

`UsageLimitExceeded` (`code="usage_limit_exceeded"`, not retryable) carries `scope`, the `tally` that raised it, `limit_name`, `limit` and `usage`, plus `last_response`/`last_message` when a billed response crossed the limit. `turn_message` is set only by the `Agent` whose own model call crossed it, and is the one message the executor keeps in the turn: a reply from another call of the turn (a guardrail's, even another `Agent`'s) is not the agent's answer. It is that reply as the agent's output guardrails return it, or `None` when one rejects it (fail closed); `last_message`/`last_response` stay the raw, unchecked reply, for diagnosis only, never to show a user. `response_schema` is not checked on it, as in Pydantic AI, where a limit stops the run before output validation. It is the one error every layer re-raises unchanged: the agent loop, the tool registry, `safe_call`/`safe_stream` and `FallbackLLMProvider` never wrap it or fall through it. So a host catches one type wherever the limit was hit. `FallbackLLMProvider` does not fall through `UnpricedModelError` either: a missing price is the host's configuration, which the next entry would not fix.

**Known limits** (documented, not fixed):

- **Soft cap.** The response that crosses a token or cost limit is already billed, so set `max_tokens` to bound one call. Concurrent calls under one tally all pass the check before any is recorded, so together they can overshoot.
- **Unreported usage.** A failed vendor call that was billed but reported no usage is not counted; with token limits set, a response reporting no usage logs one warning per tally. An abandoned stream (consumer `break`, client disconnect) records what the vendor reported so far only for Anthropic and Google; OpenAI-compatible, Hugging Face, Mistral and Ollama streams report usage only at the end, so an abandoned one records nothing.
- **Uncovered calls.** A host-written provider that does not call `check_before_request`/`record_llm_usage` is invisible to the limits. Services billed by something other than tokens (reranking, OCR, speech, image generation, translation, moderation) report no usage, and `cost_limit` does not cover them.
- **Pricing.** `StaticPricingTable` matches model ids exactly, so every id a call can name (fallback, embedding, and the dated ids batch results carry) needs an entry under a `cost_limit`. Batch results count at the full price, an overestimate of the batch discount, and fetching the same batch twice counts it twice.
- **Double counting on resume.** A resumed workflow run adds its stored usage to the budgets it runs in, so a budget that already counted it counts it twice (see `workflows/README.md`).
- **Two accounting paths.** `TokenUsageAggregator`/`Agent.token_usage` (what `/chat` returns) counts only the agent's own calls; the conversation tally (`ConversationAgent.usage`) counts every call of the turn. Merging them is follow-up debt.

## How to Extend

### Add a new interface (new capability)

```
core/interfaces/<new_domain>/
├── __init__.py
├── base.py           # class Base<NewDomain>Provider(ABC): …
├── config.py         # class <NewDomain>Config(BaseModel): …
└── response.py       # class <NewDomain>Response(BaseModel): …
```

1. Define the ABC in `base.py` with `@abstractmethod` async methods
2. Define the config model in `config.py`
3. Define response models in `response.py`
4. Export from `core/interfaces/<domain>/__init__.py`
5. If the domain defines a new shared data type, add it to `core/schemas/`

### Add a new schema

1. Add a new file in `core/schemas/` (or extend an existing one)
2. Use `pydantic.BaseModel`
3. Export from `core/schemas/__init__.py`

### Add a new error

1. Add the class in `core/errors.py`
2. Add to `__all__` in the same file
3. Place it in the correct branch of the `PlatformError` hierarchy

### Add a new enum

1. Add to `core/schemas/enums.py`
2. Export from `core/schemas/__init__.py`

## Constraints

- **No imports from `integrations/`, `components/`, `pipelines/`, `agents/`, `workflows/` or `evals/`**
- **No third-party imports beyond `pydantic`** (no langchain, no openai, no opentelemetry, etc.); standard-library helpers such as `json`/`base64` are allowed
- Default timestamps (`Timestamped.created_at`, `BaseMessage.created_at`) are timezone-aware UTC (`datetime.now(UTC)`); compare them only with aware datetimes
- ABCs use `Generic` TypeVars for type safety where appropriate
