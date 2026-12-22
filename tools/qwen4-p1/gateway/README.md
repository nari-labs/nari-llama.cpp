# P1 request handling

The P1 build applies this adapter to an isolated copy of `llama-server` after
the vision changes. It serves the OpenAI and Anthropic endpoints directly.
The launcher supplies `agent.jinja` from the verified build. No Python proxy,
benchmark controller or shared trial state is required.

- Send the full conversation on every call. Ordinary requests use the server's
  prompt-matching scheduler. Each request accepts one prompt and one completion
  (`n=1`). The adapter rejects invalid slot numbers, KV shifting, sequence
  copying and prompts that leave no room for generation.
- To retain affinity across tool calls, send `X-P1-Session` with a random,
  stable identifier per conversation. Use 1 to 96 ASCII letters, digits or
  characters from `._:-`. Alternatively send a zero-based `id_slot` in the
  request body. A value of -1 selects automatic scheduling. A busy slot queues
  its own requests. Idle slots can be reassigned when needed.
- End a request by closing its connection. The server cancels that request
  by task ID. It ignores `X-Conversation-Id` and `X-Baseline-Slot`. Detached
  stream replay is disabled. Session identifiers are hints for cache reuse.
  Run on a trusted local machine and keep the listener on loopback.
- For Claude Code, enable `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`. On
  `/v1/messages`, the `x-claude-code-compaction` values `auto`, `manual` and
  `reactive` select text-only summaries. The server keeps the original history,
  final instruction and output budget, disables reasoning and tool calls for
  that request and prefills the summary tags. The client decides when to
  compact and how to use the result. Ordinary messages keep their settings.

## Local smoke check

Use an idle server started with `serve.py`. The check sends
synthetic requests, including a deliberately oversized token array and a
cancelled stream. It exercises concurrent decoding when two or more slots
are available. It prints generated examples for inspection.

```sh
python3 tools/qwen4-p1/gateway/check_server.py --port 8080 --start
```

## Template provenance

`agent.jinja` adapts the Apache-2.0 [Qwen4 chat template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/chat_template.jinja)
by the Qwen team. The changes normalize line endings, map `max` reasoning
effort to `xhigh`, serialize deferred tool references and handle media markers
as text. The Apache license is reproduced in [LICENSE](LICENSE).
