# Agent Platform

A modular Python platform for building AI-powered conversational systems. Unifies audio, text, and image processing into composable pipelines and agent skills. Async-first, Pydantic v2, built on a strict layered architecture.

## Architecture

```
Evals          (grade agents, workflows or pipelines against datasets)
      ↓ evaluates
Workflows      (typed-state graphs of Agents and Tools, resumable)
      ↓ orchestrates
Agents         (LLM + Tools in a think-act loop; Tools wrap Components or Pipelines)
      ↓ calls
Pipelines      (fixed sequences of Components)
      ↓ composes
Components     (reusable units over one or more Integrations)
      ↓ composes
Integrations   (concrete providers for Core interfaces)
      ↓ implements
Core           (interfaces + schemas, no external deps; no tracing SDK either)
```

Each layer may import any layer below it and none above, so each one also works on its own: a pipeline runs without an agent, and evals can grade a pipeline directly. `config/` and `api/` sit outside the stack and wire it together. See `AGENTS.md` for full rules.

## Directory Layout

```
src/agent_platform/
├── core/              # ABCs, schemas, error hierarchy, registry, tracing contract; zero external deps (the Langfuse backend lives in integrations/tracing)
├── integrations/      # Concrete provider implementations (OpenAI, Anthropic, WhisperX, …)
├── components/        # Reusable processing units composing integrations
├── pipelines/         # Multi-step orchestration flows
├── agents/            # LLM reasoning loop, tool registry, conversation management
├── workflows/         # Multi-agent orchestration: typed-state graph, agent/tool/handoff nodes, checkpointing
├── evals/             # Regression testing: EvalCase, EvalRunner, Scorer, EvalReport, agent-platform-eval CLI
├── audio/             # Audio I/O + DSP utilities
├── utils/             # Shared helpers
├── config/            # Settings (pydantic-settings), logging, DI container (build_agent, build_provider)
└── api/               # FastAPI app, bearer-key auth, per-key /chat conversations, /health
```

## Integrations at a Glance

| Domain | Providers |
|---|---|
| LLM | OpenAI, Anthropic, Mistral, Ollama, HuggingFace, Google |
| Embeddings | OpenAI, Mistral, Ollama, HuggingFace, Google, BM25 (sparse) |
| Vector Store | Chroma, FAISS, Pinecone, Qdrant, Weaviate |
| OCR | Tesseract, Google Vision, AWS Textract, Mistral |
| Speech-to-Text | WhisperX, Faster-Whisper, Deepgram, OpenAI |
| Translation | DeepL, Google Translate, Azure |
| Reranking | Cohere, Jina, HuggingFace, FlashRank, Voyage |
| Chunking | Recursive, Markdown, HTML, LaTeX, PDF |
| VAD | Silero, WebRTC, PVCobra, TEN |
| Clustering | HDBSCAN, KMeans, GMM |
| Loader | Unstructured, PIL, PyAV, SoundFile |
| Image Generation | DALL-E, Stable Diffusion |
| Classification | Transformers (zero-shot) |
| Moderation | OpenAI, Local |
| Web Search | Tavily |
| Dataset | HuggingFace |
| MCP | stdio client |
| Tracing | Langfuse |

## Setup

Provider SDKs are installed via extras, not bundled by default, so you only pull in what you use. Use [`uv`](https://docs.astral.sh/uv/) to create and run against the project's venv, it finds `.venv` automatically (creating it on first use) by walking up to `pyproject.toml`, so no venv path needs to be activated or remembered:

```bash
# Base install (framework only, no provider SDKs) + dev tooling, run any command to trigger it
uv run --extra dev pytest -v

# Add just the providers you need, e.g. OpenAI LLM + Chroma vector store
uv run --extra dev --extra llm-openai --extra vector-store-chroma pytest -v

# Or grab every provider in a domain
uv run --extra dev --extra llm pytest -v

# Or everything (parity with the old monolithic install), as CI runs it
uv run --extra dev --extra all pytest -v
```

Extras are named `<domain>-<provider>` (e.g. `stt-whisperx`, `ocr-tesseract`); see `pyproject.toml` for the full list. Requires Python 3.11 or 3.12. Some providers have system dependencies (Tesseract, CUDA for WhisperX). No `uv` installed? `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"` also works, but ignores `uv.lock` and installs the newest versions `pyproject.toml` allows, so it can differ from CI and the Docker image.

## Stability and versioning

### Versioning

The version follows [Semantic Versioning](https://semver.org/) with the pre-1.0 rule: while the version is `0.x`, a minor bump (`0.3` to `0.4`) may break the public API, and a patch bump (`0.3.0` to `0.3.1`) never does. Pin `agent_platform>=0.3,<0.4`, or an exact version.

- A breaking commit carries `!` in its Conventional Commits subject (see [Commit messages](#commit-messages)).
- No deprecation period is promised before 1.0: a removal or rename lands in a minor release and is marked breaking.
- Releases are git tags `vX.Y.Z` on `main`.

### Public API

The minor and patch rule above applies to:

- Every module or name under `agent_platform` without a leading underscore (the PEP 8 convention). This includes names no `__init__` re-exports, such as `agent_platform.core.interfaces.llm.provenance.PinnedModel`.
- Providers, imported from the domain package (`from agent_platform.integrations.llm import OpenAILLM`, resolved lazily from that package's `_PROVIDERS` map). The nested provider module (`...llm.openai.openai`) is not public even though it has no underscore.
- The `Settings` environment variables (`config/settings.py`).
- The `agent-platform-eval` CLI.
- The HTTP routes of `api/` (`/chat`, `/chat/stream`, `/health`) and their request and response shapes.

Not public: any module or name starting with `_` anywhere in its dotted path, nested provider modules, `tests/` and `tests/helpers/`.

Under `0.x` this broad promise still allows a breaking change in a minor release (see [Versioning](#versioning)).

### Stored formats

A stored format is data a caller persists and reads back with a later release. It changes through its own versioning, never silently and never only through a package version bump:

- **Hash scheme `v1`**: `CallRecord` (its `hash_scheme` field) and the `request_hash`/`response_hash` digests. A change to the canonical form or the digests creates a new scheme (`v2`). A record of another scheme fails validation and must be re-recorded, because hashes cannot be upgraded. The canonical-form rules are in [`core/README.md`](src/agent_platform/core/README.md#reproducible-llm-calls-opt-in).
- **`ConversationRecord`** (format version 2) and **`WorkflowCheckpoint`** (format version 2), both encoded through `core/codec.py`. A change an old payload cannot validate against bumps `FORMAT_VERSION` and adds a `FORMAT_UPGRADES` step, so older payloads still load. A payload written by a newer release raises `UnsupportedFormatVersionError`. See [`codec.py`](src/agent_platform/core/README.md#codecpy-versioned-record-format) in `core/README.md`.

## Development

```bash
# Run tests
uv run pytest -v

# Run a specific test
uv run pytest -v tests/agents/test_executor.py::TestExecutorConstruction::test_default_max_iterations

# Lint
uv run ruff check .
```

### Git hooks

One-time setup after cloning:

```bash
uv run --extra dev pre-commit install --hook-type pre-commit --hook-type pre-push
```

This runs `ruff check`, `ruff format`, `mypy`, and `lint-imports` on every commit, and the full `pytest` suite before every push, the same checks CI runs on `main`. Config lives in `.pre-commit-config.yaml`. To run everything on demand without committing: `uv run pre-commit run --all-files`.

### Evals

Regression testing for agents/pipelines lives in `evals/`, run via the
`agent-platform-eval` CLI (needs a real provider credential, e.g.
`OPENAI_API_KEY`, so it's separate from the mocked `pytest` suite):

```bash
uv run --extra llm-openai --extra evals --extra dev agent-platform-eval \
    src/agent_platform/evals/datasets/conversation_tool_selection.jsonl \
    --provider OpenAILLM --scorer tool-selection --threshold 0.7
```

See `src/agent_platform/evals/README.md` for scorers, targets, and how to add a dataset.

### Configuration

`config/settings.py::Settings` (`pydantic-settings`) reads env vars prefixed
`AGENT_PLATFORM_` (or a `.env` file), e.g. `AGENT_PLATFORM_DEFAULT_LLM_MODEL=anthropic:claude-sonnet-4-5`.
`config/container.py::build_agent()` resolves those `"<provider>:<model>"` strings into
provider instances and wires the `ConversationAgent` the API serves.

### Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>: <summary>`, e.g. `feat: add streaming support to ConversationAgent`, `fix: repair broken CI`, `docs: update README`. Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.
