# AgentOS text provider

The `agentos` model routes evaluated-agent response calls directly through the
PyO3 `NativeInferenceClient` and the shared `agentos.chat.v1` contract. Tau2
owns conversation validation, response interpretation, external tool execution,
task state and evaluation state. AgentOS owns its agent-specific policy.
The shared response policy is domain-neutral and does not encode benchmark
tasks or expected answers.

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

## Integration smoke test

Use one task for a quick integration check. The user simulator and natural-language
assertion judge still use upstream tau2's independently configured models:

```bash
uv run tau2 run \
  --domain retail \
  --agent-llm agentos \
  --user-llm gpt-4.1-2025-04-14 \
  --num-tasks 1 \
  --save-to agentos-runtime-smoke
```

The AgentOS provider rejects user simulator and judge calls, keeping the benchmark
roles separated.
