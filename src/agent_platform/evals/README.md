# Evals: Regression Testing for Agents and Pipelines

## Design

`evals/` is the top of the layer stack: `core` → `integrations` →
`components` → `pipelines` → `agents` → `workflows` → `evals`. An
`EvalTarget` is any async callable, so a pipeline or workflow can be graded
without an agent; the shipped target helpers wrap agents. It answers a question none
of the layers below it can: did a prompt, model, or agent-loop change
regress behavior? Nothing here is a new provider surface, scorers inject
existing `core/interfaces` ABCs (`BaseLLMProvider`, `BaseEmbeddingProvider`)
directly, the same way `agents/agent.py` injects `BaseLLMProvider` rather
than going through a component wrapper.

## Directory Layout

```
evals/
├── errors.py     # EvalError, EvalDatasetError, EvalRunError
├── schemas.py    # EvalCase, EvalOutput, EvalResult, EvalReport
├── scorer.py     # Scorer protocol + ExactMatchScorer, EmbeddingSimilarityScorer,
│                 # LLMJudgeScorer, ToolSelectionScorer
├── targets.py    # EvalTarget adapters over AgentExecutor / ConversationAgent
├── runner.py     # EvalRunner: concurrent execution, per-case isolation, tracing
├── cli.py        # `agent-platform-eval` entrypoint (registered in pyproject.toml);
│                 # `_load_dataset()` loads JSONL into `list[EvalCase]` via
│                 # `integrations/dataset/huggingface`'s `HuggingFaceDatasetProvider`
└── datasets/
    └── conversation_tool_selection.jsonl   # worked example, see below
```

There is no `evals/dataset.py`: `EvalRunner.arun()` takes any `Iterable[EvalCase]`,
so loading a dataset is just whatever gets you there, `cli.py::_load_dataset()`
for the CLI, a plain list built by hand in tests, or `integrations/dataset/huggingface`
directly for anything richer (streaming, native/ratio-based train/test/eval splits,
non-JSONL sources), see `integrations/README.md`'s `dataset/` row. `_load_dataset()`
translates the provider's `ProviderError`/pydantic `ValidationError` into
`EvalDatasetError`, which `cli.py::main()` catches to print a clean CLI error
instead of a raw traceback.

## Core Flow

1. Load a dataset into `list[EvalCase]` (`input`, optional `expected`/`reference`,
   `tags`, `threshold`), however the caller prefers, see above. The `evals` extra
   (`agent_platform[evals]`, pulling in `datasets`) is needed for `cli.py`'s
   `HuggingFaceDatasetProvider`-backed JSONL loading.
2. Wrap the system under test as an `EvalTarget`
   (`Callable[[EvalCase], Awaitable[EvalOutput]]`) via `targets.py`.
3. Pick one or more `Scorer`s.
4. `EvalRunner(target, scorers).arun(dataset) -> EvalReport`.

Each case runs in isolation: a scorer/target exception, a
`UsageLimitExceeded` of the case's own scopes included (a run, a
conversation, a budget the target opens), is caught, logged,
and recorded as a failed `EvalResult` (`error` set, `passed=False`) rather
than aborting the run. A case that pauses on `ToolApprovalRequired` fails
the same way, with an error naming the tool calls awaiting approval: no one
can approve inside an eval run. A limit of a scope bound around `arun` is the
exception: wrap `arun` in `usage_budget(UsageLimits(...))` to cap the whole
eval run (target and LLM judges alike), and passing it cancels the running
cases and raises `UsageLimitExceeded`. This follows the same pattern `ToolRegistry.call_and_wrap`
(`agents/tools/registry.py`) already uses for tool calls. Cases run
concurrently, bounded by `EvalRunner(concurrency=...)`, and each is wrapped
in an `_EvalCaseRun` observation (`core/observability`) tagged with
`eval.run_id`/`eval.case_id`, so a failing case is debuggable through the
existing tracing backend. `_EvalCaseRun` is declared here rather than in
`core/observability/observations.py` on purpose: `core` has no eval concept,
and any layer can declare its own `Observation` the same way.

## Adding a Scorer

Implement the `Scorer` protocol: a `name: str` class attribute plus
`async def score(self, case: EvalCase, output: EvalOutput) -> Score`.
Reuse `core/schemas/score.py::Score` for the result, and if the scorer's
value range isn't `[0, 1]` (e.g. cosine similarity is `[-1, 1]`), pass
explicit `low`/`high` bounds, see `EmbeddingSimilarityScorer` for the
pattern (`core/similarity.py::similarity_bounds`).

## Adding an Eval Target

An `EvalTarget` adapter turns whatever's under test into
`Callable[[EvalCase], Awaitable[EvalOutput]]`. `agent_executor_target`
wraps `AgentExecutor.run_with_messages` and captures the tool calls the
agent actually made; `conversation_agent_target` runs each case on its own
fork, `agent.with_conversation(uuid4())`, which starts with an empty history,
and reads the tool calls from the fork's history. Concurrent cases never see
each other's turns, and the original agent's history and token usage stay
unchanged; history already on the agent is not part of a case. A pipeline
target follows the same shape, no new abstraction needed.

## Worked Example: `conversation_tool_selection.jsonl`

Tests whether a `ConversationAgent`/`AgentExecutor` picks the right tool
for a given input, scored by `ToolSelectionScorer` (exact-set match against
`case.reference["expected_tools"]`). Run it via the CLI:

```bash
uv run --extra llm-openai --extra evals --extra dev agent-platform-eval \
    src/agent_platform/evals/datasets/conversation_tool_selection.jsonl \
    --provider OpenAILLM --scorer tool-selection --threshold 0.7
```

This needs a real `OPENAI_API_KEY` (or the relevant provider's credential)
since it exercises an actual LLM's tool-selection behavior, it is not part
of the default `pytest` run. The CLI builds an `Agent` with lightweight
stub tools (`search`/`ocr`/`translate`-shaped: real `name`/`description`/
`input_schema`, canned `run()`), since only tool *selection* is graded
here, not tool execution. It exits non-zero when `EvalReport.pass_rate`
falls below `--threshold`. `.github/workflows/ci.yml`'s `evals` job runs
this, but only on a manual `workflow_dispatch` trigger, never on regular
push/PR CI, since it costs real provider API usage.

## Testing

`tests/evals/` mirrors this layout 1:1, fully mocked (`mocker` fixture, no
live network), per `AGENTS.md §3`. The golden dataset itself is only
exercised for real via the CLI/CI job above, not asserted against with
mocked unit tests, that would make the suite flaky against a live LLM.
