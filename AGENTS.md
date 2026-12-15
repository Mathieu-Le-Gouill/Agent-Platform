# AGENTS.md

This file is the entry point for any coding agent working in this repository.
Read it fully before making changes. It is intentionally short, it points to
where the real detail lives rather than duplicating it.

## 0. Lookup protocol (read this first, every time)

Before editing anything, follow this order:

1. Read this root `AGENTS.md`.
2. Identify the directory (or directories) you're about to touch.
3. Read `README.md` inside that directory, if one exists. It describes local
   conventions, extension points, and gotchas that override generic defaults.
4. Skim 1-2 sibling files in that directory to confirm the README matches
   current practice (READMEs can drift; code is ground truth if they conflict,
   but flag the mismatch instead of silently picking one).
5. Only then write or edit code.

If a directory has no README, treat the parent directory's README as the
active context and follow its conventions unless told otherwise.

Vocabulary: root `GLOSSARY.md` defines the platform's domain terms
(Document, Chunk, Provider, Component, Tool Call, Corrective Retry, Node,
Checkpoint, ...). Name code, docs and messages with its terms, and check it
when a word could mean two things.

## 1. Project overview

`agent_platform` is an async-first Python library for building LLM agents and
pipelines (RAG, speech translation, ingestion) on pluggable providers (LLMs,
vector stores, embeddings, OCR, speech, …; full list in
`integrations/README.md`). Providers call native vendor SDKs/REST endpoints;
LangChain appears only inside `chunking` (`langchain-text-splitters`).
Everything is `pydantic` v2 typed and layered strictly bottom-up (§6).

## 2. Directory map

Purpose only, enough to know which README to open next.

| Path | Purpose | Has local README? |
|---|---|---|
| `src/agent_platform/core/` | Near-zero-dependency foundation: ABCs, Pydantic schemas, error hierarchy, credentials, the backend-agnostic tracing contract, and the typed observations (`observability/`) every layer records through | yes |
| `src/agent_platform/integrations/` | Provider adapters per domain (llm, embeddings, vector_store, reranking, ocr, speech_to_text, translation, vad, chunking, clustering, loader, image_generation, classification, dataset, moderation, web_search, mcp, tracing, persistence), 19 domains | yes |
| `src/agent_platform/components/` | Reusable processing units wrapping one or more integrations (`Chunker`, `Embedder`, `Reranker`, classifiers) | yes |
| `src/agent_platform/pipelines/` | Multi-step orchestration flows composing components (ingestion, RAG, speech translation) | yes |
| `src/agent_platform/agents/` | Single-agent composition: `Agent`, `AgentExecutor`, `ConversationAgent`, `ToolRegistry`, tools (incl. MCP), guardrails | yes |
| `src/agent_platform/workflows/` | Multi-agent orchestration: in-house typed-state DAG (`WorkflowGraph`/`CompiledWorkflow`), `agent_node`/`tool_node`/`handoff_node`, pluggable checkpointing | yes |
| `src/agent_platform/evals/` | Regression testing for agents/pipelines: `EvalCase`/`EvalRunner`/`Scorer`/`EvalReport`, `agent-platform-eval` CLI | yes |
| `src/agent_platform/audio/` | DSP utilities, resampling, waveform chunking, tensor/numpy/base64 conversion | no |
| `src/agent_platform/utils/` | Shared helpers: async batching, env var parsing, score utilities | no |
| `src/agent_platform/config/` | Logging setup, `Settings` (pydantic-settings), `build_agent()` DI factory, generic `build_provider(domain_module, provider_name)` factory reused by any future domain wiring | no |
| `src/agent_platform/api/` | FastAPI app wiring `build_agent()` behind `/chat`, `/chat/stream` and `/health`; bearer-key auth on the chat routes and in-memory conversations private to each key | no |
| `tests/` | Test suite, one file per source module; provider domains (`integrations/<domain>/<provider>/`) are flattened to `tests/integrations/<domain>/test_<provider>.py` with shared `test_base.py`/`test_config.py`/`test_providers.py` per domain rather than a strict 1:1 path mirror | no |

Read `src/agent_platform/README.md` first for the full layer diagram before
diving into a specific directory's README.

## 3. Testing conventions

Never hardcode or guess a venv path (`.venv`, `.test_venv`, an absolute path,
etc.). Run every command through `uv run`, it resolves the project's `.venv`
by walking up from the current directory to `pyproject.toml`, creating it on
first use if it doesn't exist yet. This works the same on any machine and in
any subdirectory, so there is nothing venv-related to write down beyond this
paragraph.

```bash
uv run --extra dev --extra all pytest -v              # full suite, with every provider extra as in CI (creates/updates .venv on first run)
uv run pytest -v -m unit                               # unit tests only
uv run pytest -v tests/agents/test_executor.py          # single file
uv run mypy src/                                       # type-check
uv run lint-imports                                     # enforce the layered-architecture rules in §6
uv run ruff check .                                     # lint
uv run ruff format --check .                            # formatting
```

Provider SDKs are declared as `pyproject.toml` extras (see `README.md`
Setup); the committed `uv.lock` pins the version each one installs. Local
`uv run`/`uv sync`, CI (`uv sync --locked --extra dev --extra all`) and the
Docker image (`uv sync --locked` with the production extras) all install
from it. `--locked` fails when `pyproject.toml` changed without a re-lock, so
a version change is deliberate: `uv lock --upgrade-package <name>` (or
`uv lock` after editing `pyproject.toml`), committed together with the
`pyproject.toml` change.

- Tests live in `tests/<mirror-of-src-path>`, generally one test file per
  source file (e.g. `agents/executor.py` → `tests/agents/test_executor.py`),
  except provider domains under `integrations/<domain>/<provider>/`, which
  are flattened to `tests/integrations/<domain>/test_<provider>.py` plus
  shared `test_base.py`/`test_config.py`/`test_providers.py`/
  `test_langchain_base.py` per domain, don't force a strict 1:1 split there.
- Async tests run automatically (`asyncio_mode = "auto"` in `pyproject.toml`),
  no `@pytest.mark.asyncio` needed.
- **Coverage gate**: `pyproject.toml [tool.pytest.ini_options] addopts` runs
  every local and CI invocation with `--cov=src/agent_platform
  --cov-fail-under=90`; all coverage config lives in `pyproject.toml
  [tool.coverage.*]`. Known 0%-covered files are tracked in
  `src/agent_platform/README.md` "Known Issues", never excluded via `omit =`.
- **Mocking**: patch with the `mocker` fixture (`pytest-mock`:
  `mocker.patch(...)`/`mocker.patch.object(...)`, auto-unwound at teardown).
  Constructing `MagicMock()`/`AsyncMock()` directly is fine, and so is
  `monkeypatch` for `setattr`/`setenv`/`delenv`.
- **Markers**: `tests/conftest.py` tags every test `unit` unless it carries
  `@pytest.mark.integration`; mark any test that hits a live provider
  `integration`.
- Shared fixtures live in the `conftest.py` at the narrowest scope that
  covers their users (root `tests/conftest.py` for cross-domain fixtures
  like `fake_text_chunk`/`fake_llm`; a domain-level `conftest.py`, e.g.
  `tests/integrations/vector_store/conftest.py`, for fixtures specific to
  that domain's provider tests). Shared test code that isn't a fixture
  (assertion helpers, response builders, fake tools and guardrails, the
  retry-rule harness, `FakeLLMProvider`, the scripted LLM that answers
  through the real `NativeLLMProvider` base) lives in `tests/helpers/`: check it before writing
  a helper, and add a new one there when a second test file needs it.
  A remote provider's retry rule is a case table passed to
  `tests/helpers/retry_rule.py::retry_rule_tests`; assign the result to a
  `Test*` name (`TestRetryRule = retry_rule_tests(CASES)`) so pytest
  collects it.
- **Rule:** any new function/branch/edge case gets a corresponding test in
  the same change. No exceptions for "small" changes, small changes are
  where regressions hide.
- Per-layer expectations:
  - **core**, schema/validation behavior only, no real providers
  - **integrations**, mock/fake the external SDK; no live network calls in
    the default run; mark `@pytest.mark.integration` if a live call is needed
  - **components**, test `arun()` including error propagation
  - **pipelines**, failure-path and retry logic with fake components
  - **agents**, think/act loop termination with mocked tools and LLM
- Prefer extending an existing test file's patterns (fixtures, mocks,
  helpers in `tests/helpers/`) over introducing a new testing style in the
  same module.
- CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`,
  `mypy src/`, `lint-imports`, and the pytest suite (with the coverage gate
  above) on every push/PR to `main`, on Python 3.11 and 3.12. A separate job
  builds the production Docker image and probes `/health` on it. A change that
  fails any of these locally will fail CI the same way.
- **Run the checks locally before committing/pushing, don't rely on CI to
  catch it first.** `pre-commit install` (see `README.md` Git hooks) wires
  ruff, mypy, and lint-imports into `git commit`, and the full `pytest`
  suite into `git push`; if hooks aren't installed, run the equivalent
  commands from this section manually.
- If a change touches shared/public behavior (function signatures, error
  types, schemas, provider interfaces), run the **full** `pytest` suite
  before pushing, not just the tests for the file you touched, breaking
  changes usually surface in a caller's test, not the callee's.
- **Agents run the full suite themselves**, with the first command above and
  no `--ignore`: it runs inside the Claude Code sandbox, which exempts
  `anthropic/lib/credentials/` (SDK code) from its `**/credentials/**` mask.
- **Branches and releases**: features reach `dev` through GitHub PRs, so
  `origin/dev` can hold work your local `dev` lacks. Before a merge, release
  or tag, `git fetch` and compare each branch with its remote. The version
  lives in `pyproject.toml`; bump it with `uv lock` so `uv.lock` follows.

## 4. Error handling conventions

- All platform errors extend `PlatformError` (`core/errors.py`):
  `ProviderError`, `ConfigError`, `NotFoundError`, `ValidationError`,
  `MissingCredentialError`, plus layer-specific subtrees (`LLMError` in
  `core/interfaces/llm/errors.py`, `AgentError`/`ToolError` in `agents/`).
- **Errors must be translated at layer boundaries, never leaked as internal
  types.** Concretely: an integration raises `ProviderError` (or a domain
  subclass); a `Tool` wrapping it must catch and re-raise as `ToolError`
  (use `agents/tools/safe_execution.py::safe_call()`); the agent loop must surface
  failures as `AgentError`.
- **One exception:** `core/usage.py::UsageLimitExceeded` crosses every
  layer unchanged, so a host catches one type wherever a usage limit was hit.
  Any handler that catches broadly (`except Exception`) in a path that can
  run a model call or a tool must re-raise it first, next to
  `asyncio.CancelledError`. Four handlers deliberately stop it, each
  documented at the site: `EvalRunner` records a limit of a case's own
  scopes as a failed case, `ConversationAgent._truncate_history` keeps the
  history untrimmed, `NativeLLMProvider._record_unfinished_stream` logs
  it while the stream's own error or close is already in flight, and
  `Agent._checked_limited_reply` logs a second limit an output guardrail
  hits while checking the reply that crossed the first, which is re-raised.
- **A second one:** `agents/errors.py::ToolApprovalRequired` (a run paused
  on tool calls that need approval) crosses every layer above `agents/`
  unchanged, under the same rule: a broad handler that can see it
  re-raises it. One handler stops it: `EvalRunner` records a paused case
  as failed, since no one can approve inside an eval run.
- New error cases extend the existing local hierarchy for that layer
  (`core/errors.py`, `agents/errors.py`, `agents/tools/errors.py`) rather
  than introducing a new exception type or raising bare/generic exceptions.
- Never swallow errors silently.

## 5. Extension guidance

| Want to add | Start here |
|---|---|
| New LLM / embedding / OCR / vector store / … provider | `integrations/<domain>/<new_provider>/` implementing `core/interfaces/<domain>/base.py` (`persistence/` implements the `core/persistence.py` protocol instead and has no config), steps in `integrations/README.md` "How to Extend" (incl. `_PROVIDERS` and the `pyproject.toml` extra) |
| New processing unit | `components/<stage>/<name>/component.py` subclassing `Component[InputT, OutputT]`, in the stage of the pipeline step it serves (rule in `components/README.md`) |
| New orchestration flow | `pipelines/<name>.py` composing existing components, see `pipelines/README.md` |
| New agent tool | `agents/tools/<name>/tool.py` implementing the `Tool` protocol, wrapped with `safe_call()`, see `agents/README.md` |
| New error type | `core/errors.py` (or the layer-local hierarchy) under the correct `PlatformError` branch |
| New shared data type | `core/schemas/<name>.py` + export from `core/schemas/__init__.py` |

When a change doesn't clearly belong to one directory, prefer the
narrowest-scoped directory and note the ambiguity in your summary of changes
rather than guessing silently.

## 6. General rules

- **Never import upward.** The stack, bottom to top, is `core/` →
  `integrations/` → `components/` → `pipelines/` → `agents/` →
  `workflows/` → `evals/`. A layer may import any layer below it, skipping
  some if it likes (`agents/` tools wrap `components/` directly), and never
  one above it. Direction only constrains imports: every layer runs without
  the ones above it, so a pipeline needs no agent, and `evals/` sits on top
  because it may grade any of them. This is not just convention:
  `[tool.importlinter]` in `pyproject.toml` enforces the layer order and
  that `core/` never imports a sibling layer; run `lint-imports` to check,
  CI fails the same way. Imports under `if TYPE_CHECKING:` count too: when a
  lower layer needs a type from above, declare a `Protocol` for what it uses
  in the lower layer (e.g. `core/interfaces/llm/tool_spec.py::ToolSpec`).
- **Outside the stack** (no import-linter contract covers them):
  `utils/` imports no other package and any layer may use it; `audio/`
  builds on `core/` only and serves `integrations/` and up; `config/` and
  `api/` are the composition root, wiring agents and providers together,
  and no layer imports them.
- **`core/` has no third-party deps** beyond `pydantic`; standard-library
  helpers such as `json`/`base64` are allowed. Observability is no exception: `core` defines
  `BaseTracer`/`Span` with no-op defaults, every backend lives in
  `integrations/tracing/`. `core/` also owns
  no backend's *vocabulary*: it records typed `Observation`s named the
  platform's own way, and `integrations/tracing/langfuse/mapping.py` is the only
  place those names become Langfuse fields.
- **All IO is async.** Use `asyncio.to_thread()` for blocking calls; `run()`
  on `Component` is a sync convenience wrapper around `arun()`, nothing more.
- **Backends are injected**, never instantiated inside a component or tool.
- **Pydantic v2** for all configs, schemas, and credentials (frozen models
  for credentials/configs).
- Import providers from the domain package, not the nested provider module:
  `from agent_platform.integrations.llm import OpenAILLM`, never
  `...llm.openai.openai import OpenAILLM`.
- No docstrings/comments unless the *why* is non-obvious, name things well
  instead.
- **Public first.** In a module, public classes and functions come first and
  private module-level helpers (`_name`) after them, so a reader meets the
  API before its details. A helper evaluated at import time (decorator,
  default argument, base class, class-body or module-level expression)
  stays above its use.
- Don't introduce a new pattern (testing, error handling, folder structure)
  when an existing local convention already covers the case, check the
  directory README first.
- If a directory README and this file conflict, the directory README wins
  for anything scoped to that directory; this file wins for cross-cutting
  concerns (global build/test commands, repo-wide conventions).
- If no convention exists anywhere for what you're doing, pick the simplest
  approach consistent with the rest of the codebase and document it in the
  relevant README as part of your change.
- **Keep the directory README in sync with your change.** If what you did
  makes that directory's `README.md` inaccurate or incomplete, i.e. you
  added/removed/renamed a public component, changed an extension point,
  introduced a new convention, or fixed something the README lists as a
  known issue, update the README in the same change. Skip this for changes
  that don't shift what the README describes (internal refactors, bug fixes
  that don't change behavior described there, test-only changes).
- **Keep `GLOSSARY.md` in sync** when a change introduces, renames or
  redefines a domain concept: one or two sentences on what the term is, plus
  the synonyms to avoid.
