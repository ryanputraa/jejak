# Lantern

[![ci](https://github.com/ryanputraa/rb-lantern/actions/workflows/ci.yml/badge.svg)](https://github.com/ryanputraa/rb-lantern/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![No dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
[![MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**See what your AI agent actually did.** Local tracing for LLM apps and agents: every model call, tool
call and retrieval step of a run, nested as a tree, with inputs, outputs, errors, tokens and cost. It
writes to a file in your project and comes with a CLI and a small web viewer. Nothing leaves your
machine.

Think of it as a lantern you hold up to a run: the path the agent took, step by step, lit up after
the fact.

![The Lantern web viewer: a list of runs, a waterfall of the selected run's spans, and the failed tool call's details](docs/viewer.svg)

<sub>An illustration of the viewer, drawn from a real `lantern demo` run.</sub>

## Why

When an agent gives a wrong answer, the question is always the same: what did it do? Which tools did it
call, with what arguments, what came back, what did the model see, and where did the time and money go?
`print` statements stop helping after the second tool call, and hosted tracing platforms want an account,
an API key and a copy of your prompts on their servers.

Lantern is the small, local middle ground:

- **No dependencies.** The core is the Python standard library. The OpenAI integration is an optional extra.
- **No account, no server to run.** Traces are a JSON Lines file in your project. Delete it whenever you like.
- **Any framework, or none.** Decorators and context managers that nest on their own, in sync and async
  code, generators included.
- **Private by default.** Keys such as `api_key`, `authorization` and `password` are redacted, API keys and
  bearer tokens are scrubbed from any text, long strings are cut, and a failing exporter never breaks your
  program.
- **Interoperable.** Export any run as OpenTelemetry (OTLP/JSON) when you want it in another tool.

## Install

```bash
pip install rb-lantern
# with the OpenAI-compatible client wrapper:
pip install "rb-lantern[openai]"
```

Python 3.11 or newer. The package is `rb-lantern` on PyPI and `rb_lantern` in Python, and the command it
installs is `lantern`. The examples below import it as `import rb_lantern as lantern`.

## Try it in 30 seconds

`lantern demo` writes 20 made-up runs of a support agent, so you can try every command before wiring up
your own code:

```console
$ lantern demo
Wrote 20 demo runs (100 spans) to .lantern/traces.jsonl. Try: lantern ls, then lantern serve
$ lantern ls -n 5
#  when            name           time   llm  tools  tokens  cost
1  12-16 19:12:58  support-agent  3.87s  2    1      2,970   $0.0086
2  12-16 19:07:44  support-agent  3.71s  2    1      2,833   $0.0067
3  12-16 18:55:04  support-agent  3.09s  2    1      1,340   $0.0003  ✗ TimeoutError
4  12-16 18:47:12  support-agent  2.92s  2    1      2,747   $0.0066
5  12-16 18:45:09  support-agent  3.34s  2    1      1,990   $0.0053
$ lantern show 3 --io
trace a079987df707  2026-12-16 18:55:04  3.09s  5 spans  1,340 tok  $0.0003
✗ support-agent  agent  3.09s  Error: tool failed: shipping_zones
in:  {"question": "Do you ship to Bandung?"}
out: done
├─ ✓ plan  llm demo-small  590ms  in 538 / out 50  $0.0001
│  in:  [{"role": "user", "content": "Do you ship to Bandung?"}]
│  out: call shipping_zones
├─ ✓ retrieve-context  retrieval  67ms
│  in:  {"query": "Do you ship to Bandung?"}
│  out: [{"doc": "faq.md", "score": 0.64}]
├─ ✗ shipping_zones  tool  2.00s  TimeoutError: shipping_zones did not answer within 2s
│  in:  {"question": "Do you ship to Bandung?"}
└─ ✓ apologize  llm demo-small  432ms  in 675 / out 77  $0.0001
   in:  [{"role": "user", "content": "tool failed"}]
   out: Sorry, I can't reach the order system right now.
$ lantern stats
20 traces, 3 with errors, $0.12 total
run time  p50 3.71s  p95 5.77s

models
              calls  in tok  out tok     cost    p50    p95
  demo-large     17  34,201    3,181    $0.12  2.46s  3.48s
  demo-small     23  11,065      979  $0.0022  584ms  792ms

tools
                  calls   errors    p50    p95
  update_order        4  1 (25%)  1.26s  2.00s
  shipping_zones      4  1 (25%)  899ms  2.00s
  lookup_order        4  1 (25%)  690ms  2.00s
  search_docs         4        0  1.15s  2.03s
  refund              4        0  1.04s  1.68s
$ lantern serve
Lantern viewer on http://127.0.0.1:7070/ reading .lantern/traces.jsonl (Ctrl+C to stop)
```

## Tracing your own code

Decorate the functions your agent is made of:

```python
import rb_lantern as lantern


@lantern.tool
def lookup_order(order_id: str) -> str:
    return {"A-1043": "shipped"}.get(order_id, "unknown")


@lantern.llm
def complete(prompt: str) -> str:
    reply = f"Good news: it has {prompt.split()[-1]}"  # call your model here
    # Add what only you know: the model that answered and its token counts.
    lantern.current().set_usage(input_tokens=42, output_tokens=9, model="my-model")
    return reply


@lantern.agent
def answer(question: str) -> str:
    status = lookup_order("A-1043")
    return complete(f"{question} Status: {status}")


answer("Where is A-1043?")
```

```console
$ python agent.py && lantern show --io
trace 70ee25e725e7  2026-12-16 19:35:08  1ms  3 spans  51 tok
✓ answer  agent  1ms
in:  {"question": "Where is A-1043?"}
out: Good news: it has shipped
├─ ✓ lookup_order  tool  0ms
│  in:  {"order_id": "A-1043"}
│  out: shipped
└─ ✓ complete  llm my-model  0ms  in 42 / out 9
   in:  {"prompt": "Where is A-1043? Status: shipped"}
   out: Good news: it has shipped
```

The outermost call becomes a trace (one run), and every traced call inside it nests under it. The
decorators are `@lantern.agent`, `@lantern.llm`, `@lantern.tool`, `@lantern.retrieval` and
`@lantern.step`, used bare or with options: `@lantern.tool(name="search", capture_input=False,
capture_output=False)`. Arguments are recorded by name (`self` and `cls` left out) and the return value
as the output.

An exception inside a span marks it failed with the error type and message, then carries on up to your
code unchanged.

### Blocks

When a decorator doesn't fit, use a `with` (or `async with`) block. `lantern.trace` always starts a new run;
`lantern.span` nests under whatever is open:

```python
docs = ["refund policy", "shipping zones"]
with lantern.trace("nightly-summary", input={"docs": len(docs)}) as run:
    for doc in docs:
        with lantern.span("summarize", "llm", input=doc) as s:
            text = doc.upper()  # your model call
            s.set_usage(120, 30, model="my-model").set_output(text)
    run.set_attribute("documents", len(docs))
```

A handle has `set_input`, `set_output`, `set_attribute`, `set_model`, `set_usage` and `record_error`, and
they chain. `lantern.current()` returns the handle of the innermost open span from anywhere, or `None`.

### Async, generators and threads

Spans live in `contextvars`, so they follow `asyncio` tasks on their own:

```python
@lantern.tool
async def fetch(url: str) -> int: ...


@lantern.agent
async def crawl(urls: list[str]) -> list[int]:
    return await asyncio.gather(*(fetch(u) for u in urls))  # both fetches nest under crawl
```

A decorated generator or async generator gets a span that stays open while it is iterated. Its own code
sees the span as current; the caller between items does not. The output is the generator's return value
if it has one, otherwise the yielded items (the first 200), and the `yielded` attribute counts them:

```python
@lantern.retrieval
def search(query: str):
    for page in range(3):
        yield {"query": query, "page": page}
```

Plain threads start with an empty context, so a span opened in a thread pool would start a run of its own.
Copy the context into each task to keep it in the run:

```python
ids = ["A-1043", "A-0991", "A-1102"]
with lantern.trace("batch"), ThreadPoolExecutor() as pool:
    futures = [pool.submit(contextvars.copy_context().run, lookup_order, i) for i in ids]
```

`asyncio.to_thread` copies the context for you.

## OpenAI-compatible clients

```python
from openai import OpenAI

from rb_lantern.integrations.openai import instrument

client = instrument(OpenAI())  # or AsyncOpenAI(), or OpenAI(base_url=...) for a local server
reply = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}])
```

Every `chat.completions.create` call becomes an `llm` span with the messages, the reply (tool calls
included), the model that answered, token usage, and the request's `temperature`, `max_tokens`, `seed`,
`tool_choice` and tool names. The API key is never recorded. Calling `instrument` twice on one client
records each call once.

Streams pass through unchanged. The span stays open until the stream is used up, closed or dropped,
and the text and tool calls are put back together from the chunks. `for`, `next()`, `with` and `break`
all work, and a stream left before the model finished is marked `incomplete`. Ask for usage in the last
chunk to get token counts and cost for streams:

```python
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hi"}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

[`examples/openai_agent.py`](examples/openai_agent.py) is a complete tool-calling loop.
[`examples/offline_agent.py`](examples/offline_agent.py) runs with no key at all.

## Configuration

```python
lantern.configure(
    file="runs/traces.jsonl",  # default: $LANTERN_FILE, or .lantern/traces.jsonl
    console=True,  # also print each finished run as a tree to stderr
    pricing="prices.toml",  # to fill in cost
)
```

For more control, build a `lantern.Tracer(exporters=[...], pricing=..., redact=..., redact_patterns=...,
max_chars=..., enabled=...)` and use `tracer.span`, `tracer.trace` and `tracer.wrap`. Any object with an
`export(span)` method is an exporter. `enabled=False` keeps your code running and records nothing.

### Cost

Lantern ships no prices, because they change. Put the ones you use in a TOML (or JSON) file, in US dollars
per million tokens:

```toml
[models.my-model]
input = 2.50
output = 10.00

[models."local-*"]
input = 0
output = 0
```

A key prices its exact model name and dated releases of it: `my-model` also covers `my-model-2026-01-15`
and `my-model@20260115`, but not `my-model-mini`, which needs its own price. A key ending in `*` covers
every name that starts with it, and the longest one wins. A router's `provider/` prefix on a model name is
ignored. Spans for models with no price show no cost rather than a wrong one.

### In tests

`MemoryExporter` keeps spans in a list, so a test can assert on what an agent did:

```python
memory = lantern.MemoryExporter()
lantern.configure(exporters=[memory])
answer("Where is A-1043?")
assert [s.name for s in memory.spans] == ["lookup_order", "complete", "answer"]
```

Spans arrive as they finish, so children come before their parents.

## Privacy and redaction

Everything stays on your machine: Lantern makes no network calls, and the viewer listens on 127.0.0.1.
Still, traces hold your prompts and your tools' inputs and outputs, so Lantern limits what it writes:

- **Secret keys.** A value is replaced with `[redacted]` when its key contains one of `api_key`, `apikey`,
  `authorization`, `password`, `passwd`, `secret`, `token`, `access_token`, `private_key` or `cookie` as whole
  words. Case, `-` versus `_` and camelCase don't matter: `OPENAI_API_KEY`, `apiKey`, `X-Auth-Token` and
  `client_secret` are all caught, while `max_tokens` is not. This applies to inputs, outputs and
  attributes, at any depth. Pass `redact={...}` to a `Tracer` to choose your own names.
- **Secret text.** OpenAI-style `sk-...` keys, `Bearer ...` credentials, GitHub tokens and AWS access key
  ids are scrubbed from every string, error messages included. Pass `redact_patterns=[...]` to add your
  own regular expressions (or to replace these).
- **Size.** Strings longer than `max_chars` (10,000 by default) are cut, collections keep their first 200
  items, and nesting stops 8 levels down.
- **Opt out per function.** `capture_input=False` and `capture_output=False` on a decorator.
- **File permissions.** New trace files are created readable by their owner only.

Redaction is a safety net, not a guarantee: a secret in free text that matches no pattern is written as
is. Add `.lantern/` to your `.gitignore`.

## The CLI

| Command | What it does |
| --- | --- |
| `lantern ls [-n 20] [--errors] [--name TEXT] [--json]` | Recent runs, newest first, with time, calls, tokens and cost |
| `lantern show [RUN] [--io]` | One run as a tree, with inputs and outputs if you ask |
| `lantern stats [--since 24h]` | Totals, p50 and p95 by model and by tool, and error rates |
| `lantern export [RUN\|all] [--otel] [-o FILE]` | Runs as JSON, or as OpenTelemetry OTLP/JSON |
| `lantern serve [--port 7070] [--host 127.0.0.1] [--no-browser]` | The web viewer |
| `lantern open [RUN]` | The web viewer, opened on one run |
| `lantern demo [-n 20]` | Made-up runs to try everything with |

`RUN` is `last` (the default), the number `ls` shows, or a prefix of the trace id. Every command takes
`-f FILE` to read another trace file; without it, Lantern reads `$LANTERN_FILE` or `.lantern/traces.jsonl`.
`lantern --help` and `lantern COMMAND --help` say more.

## The web viewer

`lantern serve` starts the viewer and opens it in your browser. On the left is the list of runs with
search and an errors-only filter. On the right is a waterfall of the selected run: one row per span,
indented by depth, coloured by kind (agent, llm, tool, retrieval), with failed spans outlined in red.
Click a span to see its kind, status, model, tokens, cost, error, input, output and attributes.

The viewer polls the file every few seconds and reads only what was appended, so you can leave it open
while your agent runs and watch new runs, and the run you're looking at, fill in. The address of a run is
`http://127.0.0.1:7070/#<trace id>`, which is what `lantern open` opens.

It is built from the standard library's HTTP server and one HTML page with no outside scripts. Recorded
text is always shown as text, never as HTML. It listens on 127.0.0.1 unless you pass `--host`, and while
on a loopback address it refuses requests for any other host name, which stops a web page from reading
your traces through DNS rebinding.

## Exporting to OpenTelemetry

`lantern export last --otel` writes an OTLP/JSON `ExportTraceServiceRequest`. Model and token counts use
the OpenTelemetry GenAI attribute names (`gen_ai.request.model`, `gen_ai.usage.input_tokens`,
`gen_ai.usage.output_tokens`), errors become `exception` events, and inputs, outputs and cost travel as
`lantern.*` attributes. To send runs to a collector:

```bash
lantern export all --otel -o runs.json
curl -X POST -H "Content-Type: application/json" --data @runs.json http://localhost:4318/v1/traces
```

Without `--otel`, `export` writes Lantern's own JSON: the run's totals and its spans in tree order. From
Python, use `from rb_lantern.export import trace_to_dict, traces_to_otlp`.

## The trace file

One JSON object per line, one line per finished span. Children finish before their parents, so a reader
groups lines by `trace_id` and links them by `parent_id`. The fields are `trace_id`, `span_id`,
`parent_id`, `name`, `kind`, `start`, `end` (Unix seconds), `status` (`ok` or `error`), `input`, `output`,
`error` (`type` and `message`), `attributes`, `model`, `usage` (`input_tokens`, `output_tokens`) and
`cost` (US dollars).

Each line is written with a single append, so several threads or processes can share one file. A line
cut short by a crash is skipped when reading and closed off before the next write, so a crash costs one
span, not the file. `from rb_lantern.store import load_traces` reads a file back into `Trace` objects.

## FAQ and limitations

**Does it slow my agent down?** A span costs roughly 10 to 20 microseconds on a laptop, file append
included, which is noise next to a model call. Very large inputs are cut to `max_chars` before they are
written.

**Does it work with LangChain, LlamaIndex or my own framework?** Lantern doesn't hook into frameworks. It
records what you decorate or wrap, and OpenAI-compatible clients through `instrument`. Decorating the
functions that call your framework is usually enough to see what happened.

**Other providers?** Anything that speaks the OpenAI chat completions API (many hosted providers and
local servers do) works through `instrument` with a `base_url`. For other SDKs, use `@lantern.llm` and
`lantern.current().set_usage(...)`.

**What isn't covered yet?**

- The wrapper records `chat.completions.create`; the Responses API, embeddings and
  `with_raw_response` calls are not recorded. Wrap them in a span yourself for now.
- Threads need the context copied in, as shown above.
- The file grows until you delete or rotate it. Reading it is linear in its size (about a second for a
  hundred thousand spans); Lantern is not a database.
- Costs are computed from the price file when the span ends; cached or reasoning tokens aren't priced
  separately.

## How it compares

Platforms such as LangSmith and Langfuse offer team dashboards, evaluations and long-term storage, as a
hosted service or a server you run; Lantern is a zero-setup local tool for seeing what a run did, and it
exports to OpenTelemetry when you outgrow it.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest                       # or: coverage run -m pytest && coverage report
ruff check . && ruff format --check .
mypy
```

The tests need no network: the OpenAI integration is tested against a fake HTTP transport, including
streams, tool calls and errors. See [CHANGELOG.md](CHANGELOG.md) for what changed between versions.

## License

[MIT](LICENSE)
