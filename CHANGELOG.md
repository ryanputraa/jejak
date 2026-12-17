# Changelog

All notable changes to Lantern are listed here. Versions follow [semantic versioning](https://semver.org).

## Unreleased

- Renamed the project from jejak to Lantern. The package is `rb-lantern` on PyPI and `rb_lantern` in
  Python, the command is `lantern`, environment variables use the `LANTERN_` prefix (`LANTERN_FILE`),
  traces go to `.lantern/traces.jsonl` by default, and exported span attributes use the `lantern.`
  prefix. The repository is now github.com/ryanputraa/rb-lantern.
- Values nested deeper than the depth limit are written as `{…}` or `[…]` instead of their repr, which
  showed the values of secret keys such as `api_key` below the cut.
- A streamed completion with `n` > 1 records the first choice, as a call without `stream` does, instead
  of the text of all choices run together.
- `with_raw_response` and `with_streaming_response` calls on an instrumented client pass through
  untouched, as the README says. They used to leave an empty span, and a raw response with `stream=True`
  came back wrapped in Lantern's stream type.
- The viewer refuses foreign Host headers on every loopback address, such as `--host 127.0.1.1`, not only
  on 127.0.0.1, `localhost` and `::1`.
- `lantern export all` writes a JSON list even when the file holds a single run; it used to write that
  run as a bare object.
- The trace file's folder is made again if it is removed while a program runs; spans after that were
  dropped.
- Request parameters passed as openai's `NOT_GIVEN` or `omit` are left out of a span's attributes instead
  of being recorded as `"NOT_GIVEN"` or an object's repr.

## 0.1.0 - 2026-12-16

First release.

- Spans for agent runs: `@lantern.agent`, `@lantern.llm`, `@lantern.tool`, `@lantern.retrieval` and `@lantern.step`
  decorators, and `lantern.trace` / `lantern.span` blocks, for sync and async code. Generators and async
  generators are traced while they are iterated. Spans follow `asyncio` tasks through `contextvars`.
- `lantern.current()` to add usage, the model or attributes from inside a traced function.
- Token usage and cost per span and per run, from a TOML or JSON price file. A price covers its model and
  dated releases of it; `name*` keys match by prefix.
- Redaction by key name (`api_key`, `authorization`, `token`, ... matched as whole words) and of
  key-shaped text such as `sk-...` keys and bearer tokens, including in error messages. Long strings and
  big collections are cut.
- JSON Lines storage, one line per span, written with single appends so threads and processes can share
  a file; files are created readable by their owner only.
- `rb_lantern.integrations.openai.instrument` for OpenAI-compatible clients, sync and async, including
  streams (with `for`, `next()`, `with` and early exit) and tool calls.
- CLI: `demo`, `ls` (with `--errors`, `--name`, `--json`), `show`, `stats --since`, `export` (JSON or
  OpenTelemetry OTLP/JSON), `serve` and `open`.
- Web viewer: run list with search, waterfall, span detail, live updates as the file grows, links to a
  run with `#<trace id>`. Listens on 127.0.0.1 and refuses foreign Host headers.
