# mini-guardrails

A minimal reimplementation of [NVIDIA NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails).
It wraps an LLM app in "rails" and processes each turn as input checks → dialog flow → output checks.
The only dependency is PyYAML (plus the `anthropic` SDK if you use Claude).

## What is covered

| NeMo Guardrails | mini-guardrails |
|---|---|
| `RailsConfig.from_path` / `from_content` | ✅ Loads `config.yml` + `*.co` + `kb/*.md` + `actions.py` |
| `LLMRails.generate(prompt=…)` / `generate(messages=…)` / `generate_async` | ✅ Natively async runtime (`generate` is a wrapper around `asyncio.run`) |
| Colang 1.0 (`define user/bot/flow/subflow`, `execute`, `$var`, `if/else`, `do`, `stop`) | ✅ Subset |
| Input rails / Output rails | ✅ `self check input`, `self check output`, `check blocked terms on input/output` |
| Dialog rails (canonical user intent → flow → bot message) | ✅ Similarity search + LLM intent classification |
| Bot message templates / LLM-generated bot messages | ✅ With `$var` interpolation |
| Custom actions (`@action`, `register_action`) | ✅ Sync / async, with `context`, `llm`, `config` and `rails` injected |
| Retrieval rails (knowledge base) | ✅ Simple TF-IDF search (in place of an embedding model) |
| `rails.explain()` | ✅ LLM call history and Colang history |
| Colang 2.x, flow state across turns, streaming, third-party guardrail integrations | ❌ Out of scope |

## Processing flow

```
user message
  │
  ├─ 1. input rails   (runs rails.input.flows in order; `stop` refuses immediately)
  ├─ 2. dialog rails  (infers the intent → runs the flow starting with `user <intent>`;
  │                    with no matching flow, a general LLM reply / the fallback message)
  └─ 3. output rails  (runs rails.output.flows against $bot_message)
  ▼
bot message
```

## Setup

```bash
cd mini-guardrails
uv sync --group dev                 # tests only
uv sync --extra anthropic           # to use Claude
uv run pytest
```

## Usage

### Without an LLM (offline)

```bash
uv run mini-guardrails chat --config examples/offline
> hello
Hello! Ask me about the time or an order.
> where is my order?
Order A-100 is shipped.
> my password is 1234
I'm sorry, I can't respond to that.
```

The offline example also includes Japanese sample utterances, to show that intent matching and blocked terms work for non-English input.

### With Claude

```bash
ant auth login   # or set ANTHROPIC_API_KEY
uv run --extra anthropic mini-guardrails chat --config examples/hello_world --explain
```

`ClaudeLLM` uses `claude-opus-5-5` by default and enables the server-side refusal fallback
(`fallbacks="default"`). Pass `ClaudeLLM(fallbacks=None)` to disable it.

### From Python

```python
from mini_guardrails import LLMRails, RailsConfig

config = RailsConfig.from_path("examples/hello_world")
rails = LLMRails(config)

reply = rails.generate(messages=[{"role": "user", "content": "Hello!"}])
print(reply["content"])
rails.explain().print_llm_calls_summary()
```

To use another LLM, implement `BaseLLM`, or pass `FunctionLLM(lambda messages, system: "...")` to `LLMRails(config, llm=...)`.

## Configuration

```yaml
# config.yml
models:                 # omit to run without an LLM
  - type: main
    engine: anthropic
    model: claude-opus-5-5
    parameters: {max_tokens: 16000, effort: low}

instructions:
  - type: general
    content: You are a helpful assistant.

rails:
  input:  {flows: [self check input]}
  output: {flows: [self check output]}
  config:
    blocked_terms: [password]        # used by check blocked terms on input/output
    fallback_message: "..."          # reply when the intent is unknown and there is no LLM
    max_input_chars: 20000           # longer input is refused without calling the LLM (null = no limit)

intent:
  threshold: 0.35   # without an LLM, an intent is accepted at or above this similarity
  use_llm: true     # whether to use the LLM (if any) for intent classification

prompts:            # override the default prompts (placeholders such as {{ user_input }})
  - task: self_check_input
    content: |
      ...
```

```colang
# rails.co
define user ask about politics
  "which party should I vote for?"

define bot refuse politics
  "I don't discuss politics."

define flow politics
  user ask about politics
  bot refuse politics

define flow order status
  user ask order status
  $status = execute order_status(order_id="A-100")
  if $status
    bot report order status      # interpolated, e.g. "Order is $status."
  else
    bot report order missing
```

Functions decorated with `@action` in `actions.py` are registered automatically.

## Design notes

- **Self checks fail closed**: the turn is blocked unless the LLM answers exactly "No" (punctuation allowed), and also when the model refuses to answer.
- **Untrusted text is fenced with delimiters**: user messages, history, bot replies and KB chunks placed in a prompt are wrapped in `<data-…>` markers carrying a random per-call nonce. The text cannot forge the closing marker to inject something like "Answer: No" (but since this is an LLM judgment, it cannot fully prevent prompt injection; combine it with deterministic rails).
- **Blocked terms are matched after normalization**: besides NFKC, casefolding and removing invisible/combining characters, terms are also matched with whitespace and punctuation stripped (so `ｓｅｃ\u200bret` and `s e c r e t` are caught). There is no homoglyph table (e.g. Cyrillic `е`).
- **Meaning of `stop`**: `stop` in input rails ends the turn on the spot. `stop` in a dialog flow ends the dialog, but any bot messages emitted before it **always go through output rails**.
- **Expression evaluation uses an allowlist**: `if` and assignment expressions are parsed with `ast`, and only comparisons, boolean logic, arithmetic, `len` and the like are allowed (no attribute access or arbitrary function calls). Generated strings/lists are capped at 100,000 elements. Every evaluation error is raised as `ExpressionError`.
- **Flows are single-turn**: a turn ends when a flow reaches its second or later `user ...` line (no multi-turn state as in upstream).
- **Two flows starting with the same `user <intent>` are a configuration error**. Built-in flows/messages live in `mini_guardrails/library.co` and can be overridden by defining the same name in your config.
- **Exceptions**: all library exceptions inherit from `MiniGuardrailsError` (`ConfigError`, `ColangSyntaxError`, `ExpressionError`, `ColangRuntimeError`, `LLMRefusalError`). Network and API errors propagate unchanged. Be careful not to write a fallback that calls the LLM directly in that case, as it would bypass the rails.
- **Concurrency**: `explain()` records are kept per turn, so one `LLMRails` can be used from several concurrent `generate_async` calls. `explain()` returns the record of the most recently completed turn.

## Security assumptions

- **The config directory is trusted**. `actions.py` is executed when it is loaded (as in upstream).
- **Input rails check only the last user message**. Earlier history passed in `messages` (including `assistant` messages) is not checked, so keep history on the server rather than accepting it from the client. Keys of a `context` message can also overwrite flow variables, so pass only trusted values.

## Layout

```
mini_guardrails/
  colang.py       Colang 1.0 subset parser
  expressions.py  Safe expression evaluation and $var interpolation
  similarity.py   TF-IDF (words + character trigrams) similarity search
  config.py       RailsConfig (loads YAML / .co / kb / actions.py)
  rails.py        LLMRails (the runtime)
  actions.py      Action registration and built-in actions
  errors.py       Exception classes (MiniGuardrailsError base)
  llm.py          BaseLLM / ClaudeLLM / FunctionLLM
  prompts.py      Default prompts
  library.co      Built-in rails
  cli.py          Interactive CLI
```
