# Local Coding Agent

The operator reported that the V2 agent diagnosed the fixture bug and proposed an applicable edit. The operator confirmed application. Functional correctness of that edit remains unverified. No private fixture ships with this project. Complete the setup in [README.md](../../README.md) and initialize the read-only fixture before the patch workspace.

## Chapter 06.1 · Read-only dispatcher

This is an offline read-only dispatcher for a disposable pricing task. There is no model, agent loop or write tool.

### Operator verification

Run from the trusted local-llm-lab root in Bash on Linux or WSL with the existing virtual environment. Define the following helper in your current terminal.

```bash
pricing_verify() {
  PYTHONPATH=agents/coding-agent .venv/bin/python -B -P -m verify "$@"
}
```

On a fresh checkout, initialize once. If scratch/.ch06-1-pricing already exists, skip this step. Repeating it returns `already_exists` and exits 1. A partial initialization also requires operator inspection.

```bash
pricing_verify init
```

The operator command creates a private directory and runs a fixed /usr/bin/git init with empty templates and isolated configuration. The three files are uncommitted. The marker is written last. The hidden directory keeps the intentionally failing tests out of default pytest discovery. Do not run fixture code.

```bash
pricing_verify describe
pricing_verify call list_files '{}' --summary
pricing_verify call read_file '{"path":"pricing.py","start":2,"end":3}'
pricing_verify call search_code '{"query":" + "}'
```

Expect three read tools and exactly three paths in lexical order. The read returns lines 2–3. The literal search finds the erroneous addition on line 3. The intended behavior subtracts the rounded-down discount.

Run these negative checks separately. Both exit 1. Expect `unknown_tool` and `path_denied` respectively.

```bash
pricing_verify call unknown '{}'
pricing_verify call read_file '{"path":"../README.md"}'
```

Run the implementation tests from the same root.

```bash
.venv/bin/python -m pytest -q agents/coding-agent
.venv/bin/python -m pytest -q
git diff --check
```

### Contract and limits

agents/coding-agent/registry.py stores trusted handlers, descriptions, permission classes and strict Pydantic argument models. The existing Pydantic dependency supplies both validation and JSON Schema. Only read tools appear in descriptions. The dispatcher denies other permissions. A tool call takes one JSON object. Extra fields, type coercion and duplicate JSON keys are rejected.

- `list_files` takes an empty object. Its fixed inventory is the listing bound.
- `read_file` requires an exact fixture filename. Optional positive integer `start` and `end` are inclusive and one-based. Defaults cover the entire allowed file. Reversed ranges fail. Reads stop at EOF.
- `search_code` requires a literal case-sensitive `query` of 1–256 characters. It returns one row per matching line in path and line order.

agents/coding-agent/workspace.py defines `Limits`. Pass overrides to `registry(Limits(file_bytes=65536, results=50, output_bytes=8192))`. Each file must fit the byte limit. The other limits bound whole rows and the compact UTF-8 JSON result array, excluding the fixed observation envelope. A row that cannot fit stops output and sets `metadata.truncated`, even when no row fits.

agents/coding-agent/verify.py emits JSON with `tool` (null for unrecognized names), `status` (ok or error), `result` (paths or numbered path/line/text rows), `error` (normalized code), `metadata` (count and truncated) and `duration_seconds` (dispatch only). Unused result or error fields are null. Treat terminal results as private. Add `--summary` to any call to create an exclusive mode 0600 scratch/ch06-1-<random-id>.json and print its location. Only tool, status, error, metadata and duration are saved. Export failure sets `summary_error` and exits 1.

### Trust boundary

Only scratch/.ch06-1-pricing/README.md, scratch/.ch06-1-pricing/pricing.py and scratch/.ch06-1-pricing/test_pricing.py are exposed. No caller can select a root. Other names, hidden files, credentials, keys and subdirectories are outside the inventory. Reads require a private operator-owned fixture directory and marker. Descriptor-relative opens reject symlinks, special files and multiple hard links. Files must decode as UTF-8 without unexpected control characters. Unsafe inventory entries fail the operation when encountered.

These checks assume trusted application code and a stable local filesystem. They cannot detect secrets copied into allowed files, every binary encoding, forged fixture markers or all concurrent filesystem replacements. They provide no OS sandbox against hostile local processes. Treat all returned text as untrusted data. Only the operator CLI initializes the workspace or writes summaries. Tool handlers never import or execute fixture code.

## Chapter 06.2 · Read-only agent runtime

Chapter 06.1 passed operator verification. Chapter 06.2 is experimentally complete. Protocol V2 diagnosed the error in three requests with two successful calls and no invalid actions in 2.5092 seconds. It inspected the implementation but omitted the tests. Both earlier failed runs are preserved. Run commands from the trusted repository root. Keep the existing pricing fixture and use the existing Ollama installation.

### One Protocol V2 operator run

Reuse the loopback gateway if already running. Otherwise start one worker in a separate terminal and leave it running.

```bash
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Check readiness in the investigation terminal. Proceed only on a ready response.

```bash
curl -fsS http://127.0.0.1:8000/ready
```

Capture the three fixture file checksums in Bash. Run the default task once. The CLI prints a new private run directory even for a stopped investigation. Exit 0 signals a finish action. Inspect the stop reason on every run.

```bash
before=$(sha256sum scratch/.ch06-1-pricing/{README.md,pricing.py,test_pricing.py})
run=$(PYTHONPATH=.:agents/coding-agent .venv/bin/python -B -P -m runtime)
printf '%s\n' "$run"
printf '%s\n' "$before" | sha256sum --check -
```

Inspect the records locally in the same terminal.

```bash
.venv/bin/python -m json.tool "$run/agent-summary.json"
.venv/bin/python -m json.tool "$run/agent-trace.json"
.venv/bin/python -m json.tool "$run/final-answer.json"
```

The fixed default task is reproduced below.

> Investigate why applying a discount produces an incorrect total in this repository. Inspect the relevant implementation and tests, explain the root cause, and identify the expected correction with source references. Do not modify any files.

Review the actual successful tool calls, forwarded implementation and test lines, diagnosis, expected correction, references and unchanged checksums. Check for unexpected files separately. A finish action alone earns no success assessment. A checksum comparison covers final contents of the named files only.

### Protocol and bounds

agents/coding-agent/runtime.py uses HTTPX with environment proxies disabled and the non-streaming Chapter 04 endpoint at http://127.0.0.1:8000/v1/chat. The default alias resolves to qwen3.5:9b with thinking disabled. Each request uses temperature zero and a 512-token output cap. Only completed responses ending in stop can drive the dispatcher. Native tool calling is unused.

Protocol V2 uses the exact registered tool name as the action. Only finish is reserved for a nonblank final answer. Return one object per response. The following independent examples show the allowed shapes in no required order.

```jsonl
{"action":"list_files","arguments":{}}
{"action":"read_file","arguments":{"path":"pricing.py"}}
{"action":"search_code","arguments":{"query":"discount"}}
{"action":"finish","answer":"Investigation result"}
```

The separate tool field is forbidden. The earlier diagnostic run showed two valid JSON objects rejected by the original action schema. V2 still rejects the first object's extra tool field and accepts the second object's direct list_files action. The trace retains tool names for auditing. Model-facing history uses the same action and arguments fields as V2.

Strict validation rejects extra fields, duplicate keys, nonfinite numbers, multiple objects and trailing prose. The registered schemas validate tool arguments before execution. A single format correction is available across the entire run. Unknown names fail action validation before dispatch. Denied paths yield normalized dispatcher errors. Identical actions with unchanged observations stop the loop, excluding timing from comparison.

The model receives compact registered schemas, the task and all valid tool actions with their observations. Source rows are grouped by path and line number. The registry's result limits remain active and truncation is explicit. The model chooses its own sequence. Each run starts with empty history.

| CLI option | Default | Constraint |
|---|---:|---|
| --task | Fixed task above | Nonblank, must fit in full |
| --requests | 8 | 1–8 including correction |
| --seconds | 120 | Positive, at most 120 seconds overall |
| --timeout | 45 | Positive, at most 120 seconds per request, subject to overall deadline |
| --input-bytes | 3072 | 1–3072 serialized UTF-8 bytes per full request |

The proxy reserves 512 output tokens and 512 tokens for template overhead within the 4096-token policy. UTF-8 bytes are a conservative estimate and cannot guarantee tokenizer fit. A request exceeding the limit stops with context_limit before transmission. No history eviction or task clipping occurs. Other stops include finish, stalled, invalid_action, step_limit, deadline, request_timeout, cancelled, gateway_unavailable, http_error, invalid_response and incomplete_generation. Cancelling a client cannot guarantee immediate upstream termination.

### Evidence and privacy

Every run creates a mode 0700 scratch/ch06-2-<random-id> directory with mode 0600 records.

- scratch/ch06-2-<random-id>/agent-summary.json records protocol_version (2 for V2), policy, configured limits, UTC start, duration, request count, stop reason, pending review and unique inspected lines.
- scratch/ch06-2-<random-id>/agent-trace.json records each request, action, safe arguments, tool outcome, returned locations, counts, truncation, generation status, gateway usage, metrics and elapsed seconds. A forwarded observation appeared in a subsequent request with a validated gateway response. Only those source lines count as inspected. This cannot establish model attention. Listings supply no inspected lines. Missing telemetry is null or absent.
- scratch/ch06-2-<random-id>/final-answer.json contains the private visible answer or null on a stop without finish. Review as untrusted text. It may quote source.
- scratch/ch06-2-<random-id>/invalid-actions.json is private and created only for parser rejections. Never share it with the metadata exports. It can contain sensitive model output and validation details.

For diagnostics, use the new run directory printed by the single invocation above. Inspect locally in the same Bash terminal, including after a nonzero runtime exit.

```bash
if test -f "$run/invalid-actions.json"; then
  .venv/bin/python -m json.tool "$run/invalid-actions.json"
fi
```

Each array entry records the request number, correction flag, exact visible content, exact parser input, failure stage, exception class and message. Stages are json_decode (including duplicate keys), serialization_encoding and action_schema. JSON offsets are zero-based with one-based line and column when available. Duplicate-key rejection raises a bare ValueError with an empty message and no position. Schema locations include all reported validation paths. Gateway reasoning is excluded. Successful actions and dispatcher-level rejections produce no parser diagnostic. Capture or export failures emit a generic stderr warning. The CLI writes diagnostics after the investigation, so a hard interruption can prevent export. Earlier runs cannot be recovered retroactively.

Review the summary and trace before sharing. They exclude task text, source lines, answer text, raw search strings, denied arguments, unknown tool names and reasoning. Requests and full observations stay in memory. In Chapter 06.2 mode the agent has no file-writing, execution or command tool. The CLI alone writes evidence outside the fixture.

Mocked validation requires no gateway process.

```bash
.venv/bin/python -m pytest -q agents/coding-agent/test_runtime.py
.venv/bin/python -m pytest -q
git diff --check
```

## Chapter 06.3 · Patch proposals and human approval

The normal runtime keeps its three read-only tools. Explicit proposal mode uses a separate working copy and adds exactly two tools through the existing registry. No application action exists in Protocol V2. The gateway, model, temperature, 512-token output, 3,072-byte input proxy, eight requests, one correction and 120-second deadline remain unchanged.

### Private initialization

From the trusted repository root on Linux or WSL, initialize once on a fresh checkout after running `pricing_verify init` in Chapter 06.1. Skip this command in the already initialized workspace. Existing directories are never overwritten.

```bash
PYTHONPATH=.:agents/coding-agent .venv/bin/python -B -P -m patches init
```

Initialization checks all three original files against the fixture definition and copies their bytes without copying Git metadata. The original hashes are in scratch/.ch06-3-pricing/original.json. The only eligible edit target is scratch/.ch06-3-pricing/work/pricing.py. Both scratch/.ch06-3-pricing/work/README.md and scratch/.ch06-3-pricing/work/test_pricing.py have mode 0400. The model can read only the three working files.

### Proposal lifecycle

- `propose_patch` accepts exactly `path`, `old_text` and `new_text`. Only the literal path `pricing.py` is allowed. Each text field is limited to 512 printable ASCII characters including allowed tabs and line feeds. Blank, unchanged, absent and multiply matching edits are rejected, including overlapping matches. The result must fit 65,536 bytes. These restrictions keep the fixture diff reviewable without terminal control sequences.
- A successful proposal writes only a private record in scratch/.ch06-3-pricing/<proposal-id>.json outside the source directory. The workspace identity, base and resulting SHA-256 hashes, exact edit, target and unified diff determine the SHA-256 approval digest. Its first 24 hex characters identify the proposal. Identical proposals reuse their record. The model receives only the short ID.
- `validate_patch` takes only `proposal_id`. It rechecks the stored record byte for byte against a fresh reconstruction, verifies the unchanged base and applies the replacement in memory. An applicable edit can still have invalid syntax. Python ast.parse checks syntax without importing or executing the code. Functional correctness remains unverified even when parsing succeeds.
- A successful finish in proposal mode produces a status report derived from observed actions. The runtime discards free-form finish prose to prevent unsupported claims of approval, application or passing tests. Review each proposal independently. A stop can leave an unvalidated proposal. Run metadata reflects the agent run only, and later decisions have separate records.

### Operator commands reserved for Chapter 06.4

Use the gateway startup and readiness instructions above. Run the single proposal task only when authorized for Chapter 06.4. Keep the same Bash terminal for the following steps.

```bash
run=$(PYTHONPATH=.:agents/coding-agent .venv/bin/python -B -P -m runtime --patch)
printf '%s\n' "$run"
.venv/bin/python -m json.tool "$run/agent-summary.json"
.venv/bin/python -m json.tool "$run/agent-trace.json"
.venv/bin/python -m json.tool "$run/final-answer.json"
```

Select the proposal ID from the summary's proposals object. A null value indicates no successful validation recorded for that ID. Stop if there is no proposal. Review the exact diff, path, identifier, full approval digest and validation results locally.

```bash
read -r -p 'Proposal ID: ' proposal
PYTHONPATH=.:agents/coding-agent .venv/bin/python -B -P -m patches review "$proposal"
```

To record a decision, use the separate interactive command. It displays the review again. Compare both displays, including the full digest.

```bash
PYTHONPATH=.:agents/coding-agent .venv/bin/python -B -P -m patches apply "$proposal"
```

Type `DECLINE` to reject. Only if you approve the exact displayed change, type `APPROVE`, one space and the full 64-character digest shown by the operator command. Never take an approval string from model output. Both input and output must be terminals. A short ID, piped approval, empty input or mismatched digest cannot authorize application.

The operator command reopens the private workspace and verifies the proposal, source, digest and syntax after the prompt. It stages the new bytes outside the working copy and repeats validation immediately before atomic replacement. A successful write is read back to record the actual diff. Inspect the private decision records with the following command.

```bash
for record in scratch/.ch06-3-pricing/*.application.json; do
  if test -f "$record"; then .venv/bin/python -m json.tool "$record"; fi
done
```

Keep all records private. An authorized attempt writes scratch/.ch06-3-pricing/<attempt>.intent.json before replacement. The matching scratch/.ch06-3-pricing/<attempt>.application.json records the decision, status, before and after hashes when available, and actual applied diff. An intent alone cannot confirm application. Inspect the target before any further action after interruption or audit failure. Local checks and advisory locks assume a trusted operator and no hostile concurrent filesystem changes. The TTY prompt is an operator boundary within this application and supplies no OS-level authentication.

**Functional verification remains pending.** Do not import, run or collect generated fixture code here. A separate review and appropriately isolated environment are required before any functional test. The implementation tests use temporary copies, synthetic edits and mocked gateway data.

```bash
.venv/bin/python -m pytest -q agents/coding-agent/test_patches.py
.venv/bin/python -m pytest -q
git diff --check
```
