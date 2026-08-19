# AgentOS text provider

The `agentos` model routes ordinary tau2 text LLM calls directly through the
PyO3 `NativeInferenceClient` and the shared `agentos.chat.v1` contract. Tau2
owns prompt policy, conversation validation, response interpretation, external
tool execution, task state and evaluation state.

## Requirements

- Linux with the `agentos-runtime` wheel installed.
- A ready AgentOS backend, as reported by `agentos doctor --json`.

Use a non-default CLI path or timeout when needed:

```bash
export TAU2_AGENTOS_BIN=/usr/bin/agentos
export TAU2_AGENTOS_CONFIG="$HOME/.config/agentos/agentos.toml"
export TAU2_AGENTOS_TIMEOUT_SECONDS=300
```

## Run AgentOS as the evaluated agent

Keep the user simulator and evaluator on independently configured models for a
benchmark result that can be compared with runs using the same methodology:

```bash
uv run tau2 run \
  --domain retail \
  --agent-llm agentos \
  --user-llm gpt-4.1-2025-04-14 \
  --num-tasks 5 \
  --save-to agentos-retail
```

The provider ignores LiteLLM-specific generation arguments such as
`temperature` and `seed`; the AgentOS runtime owns its backend configuration.
AgentOS returns external tool calls without executing them, and tau2 executes
those calls against its task environment.

## Runtime smoke test

For an end-to-end AgentOS runtime test, the same provider can drive the agent,
user simulator, and natural-language assertion judge:

```bash
uv run tau2 run \
  --domain retail \
  --agent-llm agentos \
  --user-llm agentos \
  --nl-assertions-llm agentos \
  --num-tasks 1 \
  --save-to agentos-runtime-smoke
```

This mode tests integration reliability. Its score is not directly comparable
with benchmark runs that use an independent user simulator and judge.
