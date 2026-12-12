# jejak

See what your AI agent actually did.

jejak (Indonesian for "trail" or "footprint") records each run of an agent as a tree of spans: the model calls, the tool calls, the retrieval steps, with their inputs, outputs, errors, token counts and cost. It writes them to a local JSON Lines file, and gives you a CLI and a small web viewer to read them.

- **No dependencies.** The core is the Python standard library. The OpenAI integration is an optional extra.
- **No account, no server to run.** Traces are a file in your project. Delete it whenever you like.
- **Works with any framework, or none.** Decorators and context managers that nest on their own, in sync and async code.
- **Safe by default.** Keys such as `api_key`, `authorization` and `password` are redacted, long strings are cut, and a failing exporter never breaks your program.

```
$ jejak show --io
trace c1d787f72df6  2026-12-12 17:23:13  3.44s  5 spans  2,970 tok  $0.0086
✓ support-agent  agent  3.44s
in:  {"question": "Change my address on A-1102"}
out: done
├─ ✓ plan  llm demo-small  611ms  in 346 / out 36  $0.0001
│  in:  [{"role": "user", "content": "Change my address on A-1102"}]
│  out: call update_order
├─ ✓ retrieve-context  retrieval  232ms
├─ ✓ update_order  tool  440ms
└─ ✓ answer  llm demo-large  2.16s  in 2,309 / out 279  $0.0086
```

## Try it in 30 seconds

```bash
pip install git+https://github.com/ryanputraa/jejak
jejak demo          # writes 20 made-up agent runs to .jejak/traces.jsonl
jejak ls            # list them
jejak show 3 --io   # one run as a tree
jejak stats         # cost, tokens and latency by model and tool
jejak serve         # web viewer at http://127.0.0.1:7070
```

The web viewer has a searchable list of runs, a waterfall of each run's spans, and a panel with the full input, output, error and usage of the span you click. It reloads the file as it grows, so you can leave it open while you work.

## Tracing your own code

```python
import jejak

@jejak.tool
def lookup_order(order_id: str) -> str:
    ...

@jejak.llm
def complete(prompt: str) -> str:
    reply = my_client.generate(prompt)
    # Add what only you know: tokens and the model that answered.
    jejak.current().set_usage(reply.input_tokens, reply.output_tokens, model=reply.model)
    return reply.text

@jejak.agent
def answer(question: str) -> str:
    status = lookup_order("A-1043")
    return complete(f"{question}\nOrder status: {status}")

answer("Where is my order?")
```

Each call to `answer` becomes one trace, and the calls inside it nest under it. The decorators work on `async def` functions too, and spans follow `asyncio` tasks and threads through `contextvars`.

Decorators take options: `@jejak.tool(name="search", capture_input=False)`. The kinds are `agent`, `llm`, `tool`, `retrieval` and `step`.

When a decorator doesn't fit, use a block:

```python
with jejak.trace("nightly-summary", input={"day": day}) as run:
    for doc in docs:
        with jejak.span("summarize", "llm", input=doc.title) as s:
            text, usage = summarize(doc)
            s.set_usage(usage.input, usage.output, model="my-model").set_output(text)
    run.set_attribute("documents", len(docs))
```

An exception inside a span marks it as failed with the error type and message, then carries on up to your code as usual.

### OpenAI-compatible clients

```bash
pip install "jejak[openai]"
```

```python
from openai import OpenAI
from jejak.integrations.openai import instrument

client = instrument(OpenAI())                    # or AsyncOpenAI(), or base_url=... for a local server
client.chat.completions.create(model=..., messages=...)
```

Every `chat.completions.create` call becomes an `llm` span with the messages, the reply (including tool calls), the model and token usage. Streaming works: the span stays open until the stream ends, and the text and tool calls are put back together from the chunks. Calling `instrument` twice on one client records each call once.

[`examples/openai_agent.py`](examples/openai_agent.py) is a complete tool-calling loop. [`examples/offline_agent.py`](examples/offline_agent.py) runs with no key at all.

## Configuration

```python
jejak.configure(
    file="runs/traces.jsonl",        # default: $JEJAK_FILE or .jejak/traces.jsonl
    console=True,                    # also print each finished trace as a tree
    pricing="pricing.toml",          # to fill in cost
)
```

For more control, build a `jejak.Tracer(exporters=[...], pricing=..., redact={...}, max_chars=..., enabled=...)` and use `tracer.span`, `tracer.trace` and `tracer.wrap`. `MemoryExporter` keeps spans in a list, which is handy in tests. Any object with an `export(span)` method is an exporter.

### Cost

jejak ships no prices, because they change. Put the ones you use in a TOML file, in US dollars per million tokens:

```toml
[models.my-model]
input = 2.50
output = 10.00
```

A price applies to every model name that starts with its key, and the longest key wins, so `my-model` also covers `my-model-2026-01-01`. Spans for models with no price simply show no cost.

## The CLI

| Command | What it does |
| --- | --- |
| `jejak ls [-n 20] [--errors]` | Recent runs, newest first, with time, calls, tokens and cost |
| `jejak show [last\|N\|id] [--io]` | One run as a tree; `N` is the number from `ls`, or give an id prefix |
| `jejak stats [--since 24h]` | Totals, p50 and p95 by model and by tool, and error rates |
| `jejak serve [--port 7070] [--no-browser]` | The web viewer; it listens on 127.0.0.1 only unless you pass `--host` |
| `jejak demo [-n 20]` | Made-up runs to try everything with |

Every command takes `-f FILE` to read another trace file.

## The trace file

One JSON object per line, one line per finished span. Children finish before their parents, so a reader groups lines by `trace_id` and links them by `parent_id`. The fields are `trace_id`, `span_id`, `parent_id`, `name`, `kind`, `start`, `end` (Unix seconds), `status`, `input`, `output`, `error`, `attributes`, `model`, `usage` and `cost`. Lines that can't be read are skipped, so a crash mid-write costs one span and not the file.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests need no network: the OpenAI integration is tested against a fake HTTP transport, including streams, tool calls and errors.

## License

MIT
