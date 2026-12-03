# agent_platform: Codebase Architecture

## Layers

```
  outside the stack            the stack (bottom → top)
┌────────────────────┐   ┌───────────────────────────────────────────────┐
│ config/  api/      │   │ evals/        ← regression testing            │
│ composition root:  │   │                 (EvalRunner, Scorer, cli.py)  │
│ Settings, DI,      │   ├───────────────────────────────────────────────┤
│ FastAPI app        │   │ workflows/    ← multi-agent orchestration     │
│ (imported by no    │   │                 (WorkflowGraph, agent/tool/   │
│ layer)             │   │                 handoff nodes, checkpoints)   │
└────────────────────┘   ├───────────────────────────────────────────────┤
                         │ agents/       ← single-agent composition      │
                         │                 (Agent, Executor, Conversation│
                         │                 Agent, ToolRegistry, tools)   │
                         ├───────────────────────────────────────────────┤
                         │ pipelines/    ← fixed multi-step flows        │
                         │                 (ingestion, speech, rag)      │
                         ├───────────────────────────────────────────────┤
                         │ components/   ← reusable processing units     │
                         ├───────────────────────────────────────────────┤
                         │ integrations/ ← provider adapters             │
                         ├───────────────────────────────────────────────┤
                         │ core/         ← interfaces, schemas, errors   │
                         └───────────────────────────────────────────────┘
  foundation helpers: utils/ (imports nothing), audio/ (core only)
```

A layer imports any layer below it and none above (enforced by `lint-imports`), so each layer works without the ones above it. `config/` and `api/` wire the stack together; `utils/` and `audio/` are usable from any layer that needs them (rules in `AGENTS.md` §6).

## Layer Details

### `core/`: Foundation

Near-zero external dependencies. No third-party package beyond `pydantic`, with no exceptions; standard-library helpers such as `json`/`base64` are allowed. Observability is defined here only as the `BaseTracer`/`Span` contract plus its no-op default, and every real backend (Langfuse today) lives in `integrations/tracing/`.

| Path | Contents |
|---|---|
| `core/base.py` | `Entity` (UUID mixin), `Timestamped` |
| `core/config.py` | `ProviderConfig`, the base class every `core/interfaces/<domain>/config.py` extends; `ModelConfig`, a `ProviderConfig` subclass adding `model: str` for model-backed domains (llm, embeddings, reranking, speech, image_generation); `RequestOptions`, a `ProviderConfig` subclass adding `timeout`/`max_retries`, mixed in by network-bound domains' configs, alongside `ModelConfig` where the domain has one (currently `llm`, `embeddings`, `reranking`, `speech`, `image_generation`, `translation`, `ocr`, `vector_store`, `moderation`, `web_search`, `mcp`) |
| `core/errors.py` | `PlatformError` hierarchy, `ProviderError`, `ConfigError`, `NotFoundError`, `ValidationError` (with `RecordFormatError` and its `UnsupportedFormatVersionError` for unreadable stored records), `MissingCredentialError`, `RecoveryExhausted`; each carries `code`, `retryable`, `retry_after`, `context`. Subtrees live elsewhere: `LLMError` in `interfaces/llm/errors.py`, `AgentError`/`ToolError` in `agents/`. `retry.py`'s `with_retry(translate=)` turns each failed attempt into a `PlatformError` before the retry decision; non-LLM providers pass `integrations/sdk_errors.py::translate_sdk_error` |
| `core/persistence.py`, `core/codec.py` | `Checkpointer[StateT]` protocol (`save`/`load`/`delete` of a whole record) with `InMemoryCheckpointer`; `RecordCodec`, the versioned JSON format (`format_version` envelope, base64 bytes, upgrade chain) durable backends such as `integrations/persistence/sqlite/` store records in |
| `core/credentials.py` | `Credentials` (secrets only, e.g. `api_key`), `ClientOptions` (non-secret construction-time transport settings: `base_url`, `timeout`, `max_retries`) |
| `core/interfaces/tracing/` | Backend-agnostic tracing contract: `BaseTracer`, the `Span` protocol (`set_attribute()`, `record_error()`, `trace_id`, `span_id`), and the `NoOpTracer`/`NoOpSpan` default |
| `core/observability/` | What call sites use: typed `Observation`s describing what the platform observed in its own vocabulary (`observations.py`: `LLMCall`, `ToolRun`, `AgentRun`, `GuardrailCheck`, `WorkflowNode`, `PipelineRun`, ...), the `Fact` annotation and `flatten()` that derive span attributes and payload policy from them (`facts.py`), the `observe()`/`emit()`/`current()` runtime, the tracer registry, opt-in payload capture, and `@traced`. No backend name appears here: `integrations/tracing/langfuse/mapping.py` maps the platform's vocabulary onto Langfuse fields |
| `core/interfaces/<domain>/` | ABCs for every capability (llm, embeddings, vad, ocr, vector_store, reranking, chunking, speech, translation, clustering, classification, loader, image_generation, dataset, moderation, web_search, mcp) |
| `core/schemas/` | Shared Pydantic v2 data models used across all layers |

#### `core/schemas/`: Shared Data Structures

All models are `pydantic.BaseModel`. Frozen where appropriate.

| File | Contents |
|---|---|
| `document.py` | `Document` hierarchy, `TextDocument`, `ImageDocument`, `AudioDocument`, `VideoDocument` |
| `chunk.py` | `Chunk` hierarchy, `TextChunk`, `AudioChunk`, `VideoChunk` |
| `message.py` | Chat messages, `SystemMessage`, `UserMessage`, `AssistantMessage`, `ToolMessage`, `ToolCall`, `ToolResult`, `Prompt` |
| `conversation.py` | `Utterance` (speaker, text, timestamps, confidence), `Transcript` |
| `conversation_record.py` | `ConversationRecord`: the messages and cumulative `Usage` a `ConversationAgent` persists, with its format version (2; format 1 stored only a `TokenUsage` and is upgraded on load) |
| `usage.py` | `Usage`: billed `TokenUsage`, model responses, tool calls and embedding tokens of one usage scope (see `core/usage.py`) |
| `embedding.py` | `Embedding` with vector, norm, dimension helpers |
| `score.py` | `Score` with kind, bounds, normalization |
| `token.py` | `TokenUsage` with addition, total |
| `span.py` | `TimeSpan`, `SampleSpan` |
| `cluster.py` | `Cluster` with label, items, centroid |
| `enums.py` | `MediaType`, `DocumentFormat`, `ImageFormat`, `AudioFormat`, `VideoFormat`, `DataType`, `Language`, `FileFormat` |

### `integrations/`: Service Adapters

One `integrations/<domain>/<provider>/` package per vendor, implementing that domain's `core/interfaces` ABC (or, for `persistence/`, the `core/persistence.py` protocol) and re-exported lazily through the domain's `_PROVIDERS` map. Layout, conventions and how to add a provider or a domain: `integrations/README.md`.

### `components/`: Composable Units

`Component[InputT, OutputT]` ABC with `async def arun(input) -> OutputT`. `generation/llm_task/` holds `LLMTask[T]`, one prompt plus an output type that runs on any LLM provider, with `classify_task` and `summarize_task` as presets. See `components/README.md`.

### `pipelines/`: Orchestration Flows

Multi-step operations that chain components together. See `pipelines/README.md`.

### `audio/`: DSP Utilities

- `io.py`, AudioDocument/Chunk construction, tensor/numpy/base64 conversions
- `dsp.py`, resampling, waveform chunking, full audio processing pipeline

### `config/`: Settings and DI

- `settings.py`, `Settings` (`pydantic-settings`, env prefix `AGENT_PLATFORM_`), `get_settings()` (`lru_cache`'d singleton; a malformed setting raises `ConfigError` naming the field and rule, never the value). Default provider selection for each of the three wired domains is a single `"<provider>:<model>"` string (`default_llm_model`, `default_image_model`, `default_audio_model`), parsed by `model_string.py::parse_model_string`
- `model_string.py`, `parse_model_string(value)`, splits a `"<provider>:<model>"` string into `(provider, model)`; kept separate from `core/config.py`'s `ProviderConfig`/`ModelConfig` pydantic schemas since it's DI-wiring logic specific to `Settings`' model-string convention, not a schema those classes share
- `container.py`, `build_provider(domain_module, provider_name)`, a generic factory that instantiates any `integrations.<domain>` provider. `provider_name` is resolved against that domain module's `PROVIDER_ALIASES` map first (a short slug, e.g. `"openai"` -> `"OpenAILLM"`), falling back to the literal exported class name (`getattr(domain_module, provider_name)()`) so an explicit class name still works; raises `ConfigError` if neither resolves. It reads no separate provider registry, the target domain's own `_PROVIDERS` + `PROVIDER_ALIASES` maps (see `integrations/README.md`) are already the source of truth for valid names
- `container.py`, `build_provider_from_model_string(domain_module, model_string)`, combines `parse_model_string` + `build_provider`, returning `(provider_instance, model)`
- `container.py`, `build_agent(settings)`, builds a `ConversationAgent` whose LLM, `GenerateImageTool`, and `TranscribeTool` (registered on its `ToolRegistry`) are all resolved this way from `settings.default_llm_model`/`default_image_model`/`default_audio_model`

### `api/`: FastAPI Entrypoint

`app.py` builds a template `ConversationAgent` via `config.build_agent_async()` behind `/chat`, `/chat/stream` and `/health`, using `config.Settings`/`get_settings()` for configuration and `config.setup_logging()` + `core.observability.set_tracer(config.build_tracer(settings))` at startup. That agent already carries image-generation and transcription tools (see `config/` above), not chat only. `create_app()` builds the app; there is no module-level `app`, and `main()` (the `agent-platform-api` script) calls it.

- **Auth** (`auth.py`): `/chat` and `/chat/stream` require `Authorization: Bearer <key>` with a key from `AGENT_PLATFORM_API_KEYS` (a JSON list); anything else is 401. `/health` stays open. The app refuses to start (`ConfigError`) with no keys unless `AGENT_PLATFORM_API_AUTH_DISABLED=true`; then every caller is one anonymous owner, with one shared conversation cap, and the `/docs`, `/redoc` and `/openapi.json` routes stay on (they are off when auth is enabled). A caller's key id is the SHA-256 digest of its key; the raw key is never stored or logged.
- **Conversations** (`conversations.py`): `/chat` starts a conversation when `conversation_id` is absent and returns its id in `ChatResponse.conversation_id`; send it back to continue. Each conversation is a `ConversationAgent.with_conversation()` fork of the template, private to the key that created it: another key's id answers 404, the same as an unknown id. Turns on one conversation run one after the other. Each key keeps at most `AGENT_PLATFORM_API_MAX_CONVERSATIONS_PER_KEY` (default 100); one more evicts its least recently used. Storage is in memory: lost on restart and not shared between uvicorn workers.
- **Errors** (`errors.py`): a failure answers `{"error": <code>, "message": <fixed text>}`, never the exception's own text (it can echo the prompt). `llm_rate_limited` is 429 (with `Retry-After` when the provider gave one), `llm_context_window` 422, `llm_timeout` 504, `provider_unavailable` 503, `provider_bad_request` and `agent_recovery_exhausted` 502, `agent_max_iterations` 500. Any other `PlatformError` or exception is 500 `internal_error`. A 5xx logs one traceback, a lower status one warning line. `/chat/stream` has already sent its 200 status, so a failure ends the stream with `data: {"type": "error", "error": <code>, "message": <text>}` and no usage event; a client disconnect sends nothing.
- **`/chat/stream`** is stateless: it ignores `conversation_id` and runs on a throwaway fork, so its usage event covers that turn only.

## Extension Patterns

Recipes for providers, domains, components and tools live in their directory's README (routing table: `AGENTS.md` §5). The one cross-layer recipe is here:

### Wire a new provider domain into `Settings`/DI

Once a domain has real consumers beyond direct constructor injection (the
pattern `agents/tools/*` use today), expose it through `config/` the same way
`llm`/`image_generation`/`speech_to_text` already are: a `PROVIDER_ALIASES`
map on the domain module, plus a `"<provider>:<model>"` `Settings` field:

```python
# integrations/vector_store/__init__.py
PROVIDER_ALIASES: dict[str, str] = {"chroma": "ChromaStore", "qdrant": "QdrantStore"}

# config/settings.py
default_vector_store_model: str = "chroma:default"

# config/container.py
def build_vector_store(settings: Settings) -> BaseVectorStore:
    import agent_platform.integrations.vector_store as vector_store_module
    provider, _model = build_provider_from_model_string(
        vector_store_module, settings.default_vector_store_model
    )
    return provider
```

`build_provider`/`build_provider_from_model_string` already work for any
domain module that follows the `_PROVIDERS: dict[class_name, module_path]` +
`PROVIDER_ALIASES: dict[slug, class_name]` + lazy `__getattr__` convention,
so this is the only code needed, no new registry, no per-domain dict.

## Known Issues

| Issue | Location | Status |
|---|---|---|
| No graph-level parallel edges (one node at a time; concurrency only inside a node via `fan_out`) | `workflows/graph.py` | Tracked in `workflows/README.md` |
| Usage limits are a soft cap; non-token billed services, unreported usage and host-written providers escape them | `core/usage.py` | Known limits in `core/README.md` |
| Two usage accounting paths: `Agent.token_usage` (returned by `/chat`, the agent's own calls) vs `ConversationAgent.usage` (every call of the turn) | `core/token_usage.py`, `core/usage.py` | Follow-up: expose `usage` in the API or merge the aggregator into the scopes |
| `whisperx` 3.4.5 caps `ctranslate2<4.5`; 4.4.0 fails to import on newer glibc (executable stack). The project lock overrides it (`[tool.uv] override-dependencies`), but a pip install of `stt-whisperx` still resolves 4.4.0 | `pyproject.toml`, `integrations/speech_to_text/` | Drop the override once `whisperx` without the cap fits the other pins |
