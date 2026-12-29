# Local LLM Gateway · Chapters 04.2–04.4

Run these commands from the repository root with uv and Python 3.12. The project
requires Python 3.11 or newer for asyncio deadlines. The locked sync creates
.venv and installs the development dependencies. The separate NumPy installation below is needed for full suite collection after sync.

```bash
UV_CACHE_DIR=/tmp/lab-uv uv sync --locked --python 3.12
.venv/bin/python -m pytest -q tests/test_gateway.py
uv pip install --python .venv/bin/python -r applications/codebase-assistant/requirements.txt
.venv/bin/python -m pytest -q tests applications/codebase-assistant agents/coding-agent
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

The gateway tests use HTTPX mock traffic and require no Ollama process or GPU.
Keep this unauthenticated service on loopback. One process owns one inference
slot. Extra workers or servers each get their own slot. Other Ollama clients
and GPU workloads remain independent. The gateway releases the slot on success,
failure, timeout or task cancellation. Closing an upstream connection does
not guarantee the GPU stops immediately.

## Inventory and probes

- GET /health returns 200 with `{"status":"ok"}` without contacting Ollama.
- GET /ready returns 200 when GET /api/tags lists the default model, or 503
  when inventory is unavailable, invalid or missing that tag.
- GET /v1/models returns the configured policies with alias and available.
  Exact tag matches are true, absent tags are false and unverifiable inventory
  gives null. Inventory checks use a five-second deadline and never load models.
  Presence alone cannot establish available VRAM or inference quality.

Policies in api/models.json use tags from benchmarks/configs/model-comparison.json
and benchmarks/configs/deepseek-diagnostic.json. Restart after editing them.
Every alias uses a five-minute keep-alive. No models are pulled.

| Alias | Ollama tag | Context | Default output | Maximum output | Think |
|---|---|---:|---:|---:|---|
| default | qwen3.5:9b | 4096 | 512 | 2048 | false |
| high-precision | qwen3.5:9b-q8_0 | 4096 | 512 | 2048 | false |
| reasoning | deepseek-r1:8b-0528-qwen3-q4_K_M | 8192 | 2048 | 4096 | true |

## POST /v1/chat

Illustrative request body. Sending it can load the model and run inference.

```json
{
  "model": "default",
  "messages": [{"role": "user", "content": "Explain readiness in one sentence."}],
  "temperature": 0,
  "max_tokens": 128,
  "stream": false
}
```

Only messages is required. Supply 1–64 system, user or assistant messages,
each containing up to 32,768 characters of nonblank text. The JSON body is
limited to 64 KiB including encoding and whitespace. Extra fields are rejected.
Temperature ranges from 0 to 2 and defaults to 0. The alias defaults to
`default`. Omit max_tokens or pass null for the policy default. Otherwise use
a positive integer within the alias limit. Stream defaults to false.

These bounds do not measure prompt tokens. Ollama controls context handling,
including possible truncation. The gateway sends a streaming POST to
http://127.0.0.1:11434/api/chat with top-level think and keep_alive, and
num_ctx, num_predict and temperature in options. One shared HTTPX client
ignores environment proxies. GATEWAY_DEADLINE_SECONDS sets a total upstream
chat deadline in (0, 900] seconds, default 300. The connection timeout is
at most five seconds.

With `stream=false`, the client receives one JSON object with request_id (UUID), model (resolved
tag), content, reasoning (text or null), status, finish_reason, usage and
metrics. Native thinking and inline `<think>` spans go to reasoning. An
unmatched opening tag hides the remaining text. The buffered response treats text before a leading
unmatched closing tag as reasoning. Literal thinking delimiters in quoted
text are ambiguous and unmarked reasoning cannot be reliably identified.

| Status | Interpretation |
|---|---|
| completed | Visible text with finish_reason stop |
| incomplete | Partial visible text with finish_reason length |
| no_answer | No non-whitespace answer, even if reasoning consumed the budget |

A final done record is required. An absent finish reason is allowed only for
no_answer and remains null. A completed generation can still be incorrect.

- usage.prompt_tokens and usage.generated_tokens come from prompt_eval_count
  and eval_count. Generated tokens may include reasoning.
- metrics.ttfc_seconds measures time from service entry to the first upstream
  record containing non-whitespace visible text. The gateway retains arrival
  times while separating split delimiters. This is internal timing.
- metrics.latency_seconds covers service entry through reading the full stream
  and separating the answer. It excludes request validation and final
  response delivery. In SSE mode slow readers can delay upstream reads.
- metrics.decode_tokens_per_second uses eval_count × 1,000,000,000 / eval_duration
  (nanoseconds). Missing values and undefined rates stay null.

## Server-sent events

Set `stream=true` on the same POST. The gateway admits the request and opens
Ollama before sending headers. It waits for the first event before committing
HTTP 200. The response uses `text/event-stream`, `Cache-Control: no-store` and
an `X-Request-ID` UUID header. Each event has an `event:` line, a `data:` line
containing one JSON object, and a blank line. Parse frames across network
reads and decode JSON before concatenating text, preserving whitespace.

| Event | JSON data |
|---|---|
| thinking | Incremental reasoning in text. Keep it separate from the answer. |
| delta | Incremental visible content in text. |
| done | request_id, model, status, finish_reason, usage and metrics, with the same meanings as the JSON response. |
| error | Numeric status and detail containing a message and, when known, upstream_status. |

Treat done and error as terminal. A successful HTTP status alone cannot
establish completion. A connection ending without either event is interrupted.
A done event can report incomplete or no_answer. TTFC stays null if the model
produces only reasoning or whitespace. Event counts do not measure tokens.

The shared parser withholds partial tag delimiters across Ollama records and
keeps unfinished tagged reasoning out of deltas. SSE cannot retract already
sent text if the model omits an opening tag and sends a lone closing tag in
a later record. Native thinking and correctly marked inline spans are the
reliable boundaries. Treat both event types as potentially sensitive.

Before headers, failures use the HTTP errors below. After headers, the gateway
sends one error event if the connection remains writable. Unexpected internal
errors use status 500 without exposing exception text. A disconnect or
cancellation closes the upstream stream. The inference slot remains occupied
through upstream cleanup and terminal delivery. The same chat deadline applies
during streaming, including time spent sending incremental events.

### Manual verification and raw capture

Start the updated gateway with the command above. If an older worker occupies
port 8000, restart that worker with the updated code or use a free loopback port
in both the start command and URLs. Run these commands sequentially in Bash
during an exclusive GPU window. They use the configured output budgets.
Create a private capture directory under ignored scratch/ in the repository.

```bash
set -o pipefail
mkdir -p scratch
capture=$(mktemp -d "scratch/sse-$(date +%Y%m%dT%H%M%S%z)-XXXXXX")
printf '%s\n' "$capture"
```

Qwen default

```bash
curl -sS -N --fail-with-body -H 'Content-Type: application/json' \
  -d '{"model":"default","stream":true,"messages":[{"role":"user","content":"Explain readiness in one sentence."}]}' \
  http://127.0.0.1:8000/v1/chat | tee "$capture/default.sse"
```

DeepSeek reasoning

```bash
curl -sS -N --fail-with-body -H 'Content-Type: application/json' \
  -d '{"model":"reasoning","stream":true,"messages":[{"role":"user","content":"What is 17 multiplied by 23? Return the final answer in one sentence."}]}' \
  http://127.0.0.1:8000/v1/chat | tee "$capture/reasoning.sse"
```

Check that visible text arrives incrementally. For DeepSeek, inspect thinking
separately and check whether a visible answer follows. Inspect the last event,
including status, token counts and TTFC. curl reports HTTP failures but cannot
detect an error event inside HTTP 200. Keep failed captures with their outcome.

The `-N` flag disables curl output buffering. tee preserves the unmodified SSE
body and blank lines for later visualization. Keep originals private because
they can contain reasoning. Record the command, timestamp with zone, model
digest, runtime, hardware, generation settings and warm-up state alongside each
capture per AGENTS.md. Derive redacted article examples from copies and record
the rendering steps. Files preserve event order and final metrics, without
per-event arrival timestamps. Do not infer playback timing from line spacing.

## Errors

| HTTP | Meaning |
|---|---|
| 404 | Unknown model alias |
| 413 | Request body exceeds 64 KiB |
| 422 | Invalid JSON, schema or output budget |
| 429 | Inference slot occupied, no queue |
| 502 | Ollama rejected chat, reported a stream error, or returned an invalid or interrupted response |
| 503 | Connection failed or readiness check failed |
| 504 | Chat timed out |

For Ollama chat rejections, detail.upstream_status and detail.message preserve
the HTTP status and up to 512 characters of the upstream JSON error, including
context errors when reported. Treat these messages and reasoning as sensitive.
The gateway does not log request bodies, thinking or authorization headers.

## Chapter 04.4 operator integration check

Use the single-worker gateway above on 127.0.0.1:8000 and an exclusive GPU
window. Run once from the repository root in Bash. This command performs live
inference. It prints the outcome on stderr and captures the private directory
path from stdout. Exit codes are 0 for passed, 1 for failed and 2 for inconclusive.

```bash
run_dir=$(.venv/bin/python -m api.smoke)
printf '%s\n' "$run_dir"
cat "$run_dir/summary.txt"
```

The runner checks health, readiness and all three installed policies, then
expects HTTP 404 for an unknown alias and 422 for a 2,049-token Q8 budget.
Failed prerequisites skip the generation stage. The runner always checks
health again after the attempts. It performs no warm-up, retries or replacement runs.

The expected path admits one high-precision stream at temperature 0 with a
768-token cap. Routing passes on a visible answer and a completed stop from
`qwen3.5:9b-q8_0` as reported by the gateway. This checks the resolved tag.
The gateway does not independently attest the weight digest or GPU placement.

The first nonblank delta schedules one valid request to the same alias with a
one-token cap. Only HTTP 429 observed before stream termination passes. A
stream already finished when the probe would start skips the probe. A late
200 or 429 is inconclusive because the client cannot see server admission
timing. A late 200 can mean a second inference ran. Preserve that observation.
A 200 observed while streaming fails the check.

Each run creates an owner-only directory under scratch/gateway-integration/
with a zoned timestamp and unique suffix. The summaries include expected and
observed outcomes, HTTP codes and skipped checks. Private files include the
fixed request, initial and final health, readiness and model responses, plus
the filtered high-precision SSE and completion metadata when received.
Thinking events and upstream error text are discarded. Keep private files
local. Review both summaries before sharing and preserve failures. Archives can expose local account metadata.
