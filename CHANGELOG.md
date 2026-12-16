# Changelog

All notable changes to jejak are listed here. Versions follow [semantic versioning](https://semver.org).

## 0.1.0 - 2026-12-16

First release.

- Spans for agent runs: `@jejak.agent`, `@jejak.llm`, `@jejak.tool`, `@jejak.retrieval` and `@jejak.step`
  decorators, and `jejak.trace` / `jejak.span` blocks, for sync and async code. Generators and async
  generators are traced while they are iterated. Spans follow `asyncio` tasks through `contextvars`.
- `jejak.current()` to add usage, the model or attributes from inside a traced function.
- Token usage and cost per span and per run, from a TOML or JSON price file. A price covers its model and
  dated releases of it; `name*` keys match by prefix.
- Redaction by key name (`api_key`, `authorization`, `token`, ... matched as whole words) and of
  key-shaped text such as `sk-...` keys and bearer tokens, including in error messages. Long strings and
  big collections are cut.
- JSON Lines storage, one line per span, written with single appends so threads and processes can share
  a file; files are created readable by their owner only.
- `jejak.integrations.openai.instrument` for OpenAI-compatible clients, sync and async, including
  streams (with `for`, `next()`, `with` and early exit) and tool calls.
- CLI: `demo`, `ls` (with `--errors`, `--name`, `--json`), `show`, `stats --since`, `export` (JSON or
  OpenTelemetry OTLP/JSON), `serve` and `open`.
- Web viewer: run list with search, waterfall, span detail, live updates as the file grows, links to a
  run with `#<trace id>`. Listens on 127.0.0.1 and refuses foreign Host headers.
