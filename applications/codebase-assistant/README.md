# Chapter 05.1 — Repository scanner and document chunking

Start with [README.md](../../README.md) for locked sync and NumPy installation. Use a Git checkout. The historical corpus differed from this snapshot. All scratch/ paths below are local inputs or outputs you create during the walkthrough.

Historical run. The operator verified 394 candidates, 59 included files, 8,399 lines and 299 chunks. These historical measurements do not constrain subsequent builds.

This Linux/WSL scanner uses Git and the Python standard library. It needs no model, inference server or database. Run the trusted scanner from this project, passing the target working-tree root explicitly. Scanned files are treated as data and never imported or executed.

## Operator verification

Run each block from the local-llm-lab repository root. The subshell keeps your current directory unchanged. The first command prints counts only. Python's `-B` disables bytecode writes.

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m scanner --root ../.. --chunk-size 40 --overlap 10
)
```

For a private export, choose a fresh directory directly under the target repository's ignored scratch/ directory. Both path arguments are relative to the command's working directory. This example uses scratch/ch05-1/ and refuses to overwrite an existing run.

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m scanner --root ../.. --chunk-size 40 --overlap 10 \
    --output-dir ../../scratch/ch05-1
) && cat scratch/ch05-1/scan-summary.json
```

Review and share only scratch/ch05-1/scan-summary.json for an aggregate report. Keep scratch/ch05-1/chunk-metadata.jsonl private because paths and hashes can identify files. The scanner checks Git ignore status and creates the run directory with mode 0700 and files with mode 0600. Use a filesystem that enforces Unix permissions.

Check that included plus excluded equals candidates, that the two runs agree for an unchanged tree and that the JSONL row count matches total_chunks. An empty file contributes to included files but produces no rows. Untracked files, including newly created scanner files until added to Git, are absent from both runs.

```bash
wc -l scratch/ch05-1/chunk-metadata.jsonl
.venv/bin/python -m pytest -q applications/codebase-assistant/test_scanner.py
.venv/bin/python -m pytest -q
git diff --check
```

## Discovery and safety

In applications/codebase-assistant/scanner.py, inventory reads NUL-delimited Git index entries with `git ls-files --stage -z`. scan processes unique repository-relative paths in case-sensitive sorted order. The index provides names and modes. Current working-tree bytes include unstaged edits. Deleted working-tree files count as unreadable. Conflicting entries and submodules are skipped.

- classify applies case-insensitive path and name exclusions before the allowlist. EXTENSIONS and FILENAMES cover Python, JavaScript, TypeScript, Markdown, JSON, YAML, TOML, shell and selected configuration files such as .gitignore, Makefile and Dockerfile.
- Exclusions include environment and credential names, key files, dependency trees, caches, build products, scratch, datasets, benchmark results and model storage. The allowlist also drops common weight, image and archive formats. **Filename filtering cannot guarantee secret detection.** Ordinary source and configuration can contain secrets. Custom data and generated files can pass, and legitimate files with matching names can be skipped. Review the target before use.
- read_text opens components relative to pinned directory descriptors with symlink following disabled. It accepts regular files only, checks sizes before reading, rejects common binary control bytes and requires strict UTF-8. Binary detection is heuristic. Use a trusted local Git installation and repository metadata. The scan is not an atomic snapshot, so avoid concurrent changes.
- Defaults are 512 KiB per file (`--max-file-bytes 524288`) and 16 MiB of included source (`--max-total-bytes 16777216`). Both must be positive. These bounds limit in-memory source and discourage loading large generated files. An over-budget file is skipped whole and smaller later files can still fit. Git inventory, Python objects and exported metadata have separate memory or disk costs.

## Documents and citations

Document exposes path, language, text, line_count and content_hash. SHA-256 hashes use exact UTF-8 bytes. LF, CRLF and CR are preserved, and an unterminated final line counts once. chunks advances by chunk size minus overlap, stopping as soon as a window reaches the last line. Require a positive size and overlap from zero through size minus one. With defaults, 71 lines yield inclusive ranges 1–40, 31–70 and 61–71. A short nonempty document yields one window.

Chunk retains the exact selected text in memory. Fixed windows can split a function or mix unrelated sections. Line counts give no token bound, and large overlaps increase output volume. There is no syntax parsing or retrieval.

## Export schema

- scratch/ch05-1/scan-summary.json contains integer candidate_files, included_files, excluded_files, total_lines (before overlap) and total_chunks. excluded_by_reason and included_by_language map labels to counts. Only the first rejection per candidate is counted. chunk_lines contains min, max and mean (rounded to two decimals), all null when no chunks exist. No paths, hashes or source text are included.
- scratch/ch05-1/chunk-metadata.jsonl contains one JSON object per chunk in path and line order. path is repository-relative. start_line and end_line are 1-based inclusive integers. content_hash is the lowercase hexadecimal SHA-256 of chunk text. chunk_id is the hexadecimal SHA-256 of Python's default JSON serialization of the array [path, start_line, end_line, content_hash] encoded as UTF-8. IDs repeat for identical inputs and change with path, range or content. They are scoped to a repository. Source text is omitted.

# Chapter 05.2 — Embedding and vector retrieval

Historical run. The operator indexed 301 chunks with qwen3-embedding:0.6b at 1,024 dimensions in 30.8013 seconds with no failed or skipped chunks. The fixed query returned relevant locations in api/service.py and api/README.md.

Run the commands below from the local-llm-lab repository root. Use the project's existing HTTPX installation and Python environment. The application-specific NumPy 2.x requirement is in applications/codebase-assistant/requirements.txt. After recreating or syncing the environment, restore this dependency if needed with approval.

```bash
uv pip install --python .venv/bin/python -r applications/codebase-assistant/requirements.txt
```

The operator must provide qwen3-embedding:0.6b manually and run Ollama on 127.0.0.1:11434. The client never installs models. Check that no intensive GPU workload overlaps verification. Review the scanner's filtering limitations before sending working-tree text to local Ollama. Avoid editing files or changing models during these steps.

## A. Build once

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m retrieval build \
    --root ../.. --index ../../scratch/ch05-2-index --batch-size 8
)
```

The build measures the current corpus, including tracked edits. It refuses existing destinations. If construction fails, preserve the failed directory, correct the cause and choose a fresh index name for both commands. A failed batch stops construction. No partial results are accepted and no index is automatically rebuilt.

## B. Retrieve five locations

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m retrieval search \
    --root ../.. --index ../../scratch/ch05-2-index \
    --output-dir ../../scratch/ch05-2-search --top-k 5 \
    --query 'How does the gateway handle concurrent inference requests?'
)
```

Search prints rank, cosine score, path, inclusive line range and chunk ID. Inspect the locations for gateway admission logic, documentation or tests. Scores order results and have no probability interpretation. Reuse a valid index for subsequent questions with a fresh search directory. This command cannot generate an answer.

## Implementation and validity

- applications/codebase-assistant/embeddings.py uses HTTPX with proxy inheritance and redirects disabled, a five-second connect timeout and 120-second read, write and pool timeouts. GET /api/tags must supply a unique matching tag and digest. POST http://127.0.0.1:11434/api/embed sends the model, an input array and truncate=false. The Chapter 04 gateway is never involved.
- Documents use exact scanner text from 40-line windows with 10-line overlap. A long line can exceed model context and fail a batch. Only queries receive the following prefix and question.

```text
Instruct: Given a software engineering question, retrieve relevant source code and documentation that answer the question.
Query: {user_question}
```

- applications/codebase-assistant/retrieval.py checks model identity around embedding. Every vector must have 1,024 finite numeric values and a finite positive norm. Unit normalization precedes float32 storage or search. The dense matrix has one row per chunk in scanner order. NumPy matrix multiplication scores every row. Stable descending order breaks ties by path and then start line. Positive K defaults to five and is capped by row count.
- The private manifest is published last. It includes the scanner limits, input conventions, digest, ordered row metadata, matrix checksum and a SHA-256 fingerprint of the sorted included paths and file hashes, including empty files. Search verifies the summary, matrix integrity, shape, dtype, norms, configuration, model identity and rescanned metadata. It checks the corpus again after query embedding. Changes confined to excluded files do not invalidate rows. These checks detect accidental changes and cannot guarantee a transactional snapshot. Use only trusted local indexes.
- This is an in-memory exhaustive search. Overlapping chunks can occupy multiple ranks. There is no reranking, lexical search or generation. Model runtime settings remain at server defaults. This single verification has no warm-up or repetitions. Generation settings do not apply. Server version, hardware, driver and model quantization are not measured by the client.

## Evidence and privacy

Both destinations must be fresh, private children of the target repository's ignored scratch/ directory. Review paths before sharing because even relative names can disclose project details.

| Artifact | Contents and handling |
|---|---|
| scratch/ch05-2-index/index-summary.json | Shareable after successful build. Actual candidate, included, line and indexed chunk counts, model, dimension, batch size, matrix shape, dtype, payload bytes, completion timestamp and build seconds. Failed and skipped chunks are zero for a complete index. File exclusions happen before chunking. |
| scratch/ch05-2-search/retrieval-summary.json | Shareable after review. Only the exact fixed question produces this summary. It contains the question, ranks, scores, relative paths, line ranges, completion timestamp, search seconds and query embedding seconds. |
| scratch/ch05-2-index/vectors.npy | Private normalized float32 matrix. Pickle is disabled on save and load. |
| scratch/ch05-2-index/manifest.json | Private model and corpus identity, row IDs, paths, line ranges, hashes and build metadata. |
| scratch/ch05-2-search/retrieval-record.json | Private results with chunk IDs, corpus fingerprint and model identity. Custom question text is omitted. Avoid sensitive CLI inputs because shell history can retain them. |

Elapsed seconds use a monotonic clock. Build time includes scanning, model checks, embedding, revalidation, matrix writing and checksum calculation. Search time includes loading, rescans, model checks, query embedding and ranking. Query embedding time covers the instructed HTTP request through normalization. Both totals exclude final JSON reporting. No raw chunk text is persisted.

Run the mocked verification without starting Ollama.

```bash
.venv/bin/python -m pytest -q applications/codebase-assistant/test_retrieval.py
.venv/bin/python -m pytest -q
git diff --check
```

# Chapter 05.3 — Context engineering

Historical run. The operator verified five retrieved chunks, 186 original lines, 176 deduplicated lines and 45 included lines. The request used 2,560 of 2,560 UTF-8 bytes. The highest-ranked source was api/service.py:61-100.

The dry run creates a request compatible with POST /v1/chat and never sends it. Only the local Ollama embedding service is needed. Keep the same working tree and embedding model throughout verification.

## Operator commands

Run both blocks from the local-llm-lab repository root. Explicitly build a new index once using the installed embedding model. Skip this build if you already have an index for the current corpus and use that index path below.

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m retrieval build \
    --root ../.. --index ../../scratch/ch05-3-index --batch-size 8
)
```

Construct the prompt from the five highest-ranked matches, or all matches if fewer exist.

```bash
(
  cd applications/codebase-assistant &&
  ../../.venv/bin/python -B -m context \
    --root ../.. --index ../../scratch/ch05-3-index \
    --output-dir ../../scratch/ch05-3-context \
    --query 'How does the gateway handle concurrent inference requests?'
)
```

Use a fresh ignored scratch/ child for each output. Reuse a current index. A stale or damaged index stops the command. Rebuild explicitly under a fresh name and update the index argument if needed. No index is overwritten.

## Construction and limits

1. applications/codebase-assistant/retrieval.py validates the existing matrix, model and corpus. After ranking, the shared scanner reads the tracked working tree with the Chapter 05.1 boundary checks. It reconstructs the original 40-line windows with 10-line overlap and compares all paths, inclusive ranges, IDs and SHA-256 hashes with the validated rows. The context builder uses those exact source strings. Missing or mismatched evidence cannot be recovered from vectors.
2. applications/codebase-assistant/context.py assigns each (path, line number) to its highest-ranked occurrence before budgeting. Remaining contiguous ranges stay in rank order and then line order within a hit. Identical text in different files survives. An overlap already assigned to a higher rank stays assigned even if that rank is later trimmed.
3. The system message requires grounded answers, range citations and disclosure of insufficient evidence. The user message is JSON with separate evidence and question fields. Every block has a citation and exact text. Quoting separates data from instructions, but cannot guarantee resistance to prompt injection.
4. The builder measures the entire compact UTF-8 JSON request, including roles, question, system instructions, delimiters, escapes, source labels and request fields. It takes the longest complete-line prefix that fits each range. If the first line cannot fit, it skips that range and considers the next. It rejects empty or oversized questions before embedding. With no fitting evidence it saves an empty evidence list and flags has_evidence as false.

| CLI setting | Default | Meaning |
|---|---:|---|
| `--context-tokens` | 4096 | Local planning ceiling, capped at the default gateway context |
| `--output-tokens` | 1024 | Reserved output and explicit max_tokens for alias default, up to the gateway limit of 2048 |
| `--template-tokens` | 512 | Reserved model template allowance |
| `--input-budget-bytes` | 2560 | Maximum serialized request size in UTF-8 bytes |

For conservative planning, the byte ceiling may be at most one byte per remaining token allowance after reservations. Adjust the byte ceiling too if reducing that allowance. Bytes are a proxy. No tokenizer runs and context fit is not guaranteed. These flags leave gateway settings unchanged.

## Verification and evidence

- Keep scratch/ch05-3-context/request.json private. It contains the full question and source text. Review it locally to check the citations against the working tree.
- Review scratch/ch05-3-context/context-summary.json before sharing relative paths. It contains ranks, cosine scores, inclusive ranges, decisions, counts and budget settings. It omits question text, source text, chunk identifiers, hashes and vectors. The CLI prints this summary only.
- Each source entry covers a contiguous range. An included or trimmed entry gives the exact retained citation. Excluded ranges distinguish higher_rank_overlap, input_budget and trimmed_tail. Check that original_lines minus overlap equals deduplicated_lines and that included_lines counts only retained ranges. Verify that input_bytes matches the file size and stays within input_budget_bytes. Relevance and evidence sufficiency require operator review.

```bash
cat scratch/ch05-3-context/context-summary.json
wc -c scratch/ch05-3-context/request.json
.venv/bin/python -m pytest -q applications/codebase-assistant/test_context.py
```

# Chapter 05.4 — Local Codebase Assistant CLI

Historical run. The operator observed a completed response with 505 prompt tokens, 190 generated tokens, 58.4184 tokens/s, 9.8710 seconds of gateway latency and 9.9570 seconds of application latency. Both recognized citations matched supplied ranges. Factual support remains a separate question.

Run these commands from the trusted local-llm-lab project root. The command-scoped PYTHONPATH makes the application modules available alongside api/schemas.py. The target repository is a data source. The CLI never executes model-suggested commands or edits source files.

## Operator smoke test

Use the existing project environment with NumPy, the installed embedding and default gateway models, and local Ollama. Avoid concurrent GPU workloads. Build an index for the current checkout. Reuse a current index if available.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m retrieval build \
  --root . --index scratch/ch05-4-index --batch-size 8
```

Start the gateway manually in a separate terminal if it is not already running.

```bash
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Ask one question and save the evidence in a fresh ignored directory.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m assistant \
  --root . --index scratch/ch05-4-index \
  --query 'How does the gateway handle concurrent inference requests?' \
  --output-dir scratch/ch05-4-answer
```

Review the final status, usage and source checks. Inspect the private answer against the supplied gateway implementation or documentation. A successful transport alone does not establish answer quality.

```bash
cat scratch/ch05-4-answer/answer-summary.json
cat scratch/ch05-4-answer/references.json
```

## Independent questions

Omit --query to enter the question loop. Type exit or send EOF to leave. Each question validates the index again and starts a fresh request. No prior questions, answers or references are sent. Omit --output-dir to avoid writing evidence. With a fresh output directory, interactive questions receive numbered private subdirectories starting at question-0001.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m assistant \
  --root . --index scratch/ch05-4-index
```

Use --no-retrieval in place of --index for the baseline. It bypasses scanning, embeddings and retrieval, omits evidence and asks the model to acknowledge missing repository knowledge. It uses the same question, model, temperature and output limit. This standalone command asks one question.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m assistant \
  --root . --no-retrieval \
  --query 'How does the gateway handle concurrent inference requests?'
```

## Execution and interpretation

- Retrieval uses the Chapter 05.2 Top-5 workflow and Chapter 05.3 source reconstruction, overlap removal and budgeting. Stale or empty indexes stop before generation. Rebuild explicitly into a fresh location. If no complete source lines fit, the CLI warns and sends an empty evidence list with the instruction to acknowledge insufficient evidence.
- Both modes use POST http://127.0.0.1:8000/v1/chat with alias default, stream=true, temperature=0 and max_tokens=1024. The 4,096-token planning window and 512-token template reservation are unchanged. The exact transmitted JSON must fit 2,560 UTF-8 bytes. Streaming fields consume some of that budget and can change the included lines relative to a dry run.
- applications/codebase-assistant/gateway_client.py reads the Chapter 04 two-line SSE frames. Only delta text is displayed, with terminal controls filtered. Thinking events are discarded. A valid done event supplies completed, incomplete or no_answer plus finish reason, usage and metrics. A length-limited answer remains incomplete. HTTP errors, error events, invalid frames, connection failures, timeouts and missing terminal events produce failed status. Raw error bodies are discarded. The client allows five seconds to connect and 310 seconds per read. No automatic retries occur.
- Ctrl+C closes the stream and exits with code 130. A single question exits successfully only for completed status. Incomplete or failed streams can leave partial visible text. Inspect status before using it. Cancellation before generation or a preparation failure can leave an empty output directory.
- The terminal lists supplied prompt ranges separately from recognizable citations in the answer. The checker handles common path:start-end, path:line and path#Lstart-Lend forms and checks every cited line against supplied ranges for that path. Unavailable means absent from the prompt. Unusual filenames, spaces and other citation styles can be missed or misread. Matching ranges do not prove factual grounding.

## Evidence and privacy

Use a fresh direct child of scratch/ for each saved run. The CLI refuses overwrites. Avoid secrets in questions, shell history and terminal logs. Treat generated text as untrusted.

| Single-question file | Handling |
|---|---|
| scratch/ch05-4-answer/request.json | Private exact HTTP request body, including the question and any supplied code |
| scratch/ch05-4-answer/answer.txt | Private visible deltas, possibly partial. Review before sharing because answers can quote repository content. |
| scratch/ch05-4-answer/references.json | Private ranked retrieval results, supplied ranges, recognized answer citations and validation outcomes |
| scratch/ch05-4-answer/answer-summary.json | Shareable status, finish reason, safe error category, counts, settings, usage, metrics and elapsed seconds. No question, answer, source text, paths, raw reasoning or server identifiers. |

usage.prompt_tokens carries the gateway's measured prompt_eval_count when available. usage.generated_tokens carries eval_count. input_bytes is the serialized size proxy. Missing or inapplicable measurements are JSON null and displayed as unavailable. Gateway metrics include time to first visible content, latency and decode rate. Retrieval time includes validation, query embedding, ranking and source revalidation. Context time covers request construction. End-to-end time runs from question processing through citation checks, including streamed display and optional request writing. It excludes operator input and final reporting.

Run the synthetic checks without starting either service.

```bash
.venv/bin/python -m pytest -q applications/codebase-assistant/test_assistant.py
.venv/bin/python -m pytest -q
git diff --check
```

# Chapter 05.5 — Final RAG application evaluation

The operator approved the historical scores in [PROJECT_PLAN.md](../../PROJECT_PLAN.md). This is a five-question paired comparison with ten sequential generation requests. All semantic judgments belong to the operator.

## Fixed protocol

applications/codebase-assistant/evaluate.py fixes the questions and order. Q1, Q3 and Q5 run baseline then RAG. Q2 and Q4 run RAG then baseline. Each request starts independently. There is no warm-up, retry, replacement, tuning or additional generation. Idle model residency and condition order can affect observed latency. Treat times as descriptive and avoid conclusions about general performance from five pairs.

Both conditions send the same question to the default qwen3.5:9b Q4_K_M policy with context 4096, thinking disabled, streaming enabled, temperature 0 and max_tokens 1024. Both ask for a direct answer, acknowledgment of insufficient evidence and avoidance of invented details. The existing baseline instruction makes the absence of repository knowledge explicit and allows clearly identified general guidance. RAG restricts answers to supplied evidence, treats repository data as untrusted and requests citations. This compares the two application modes, including those instruction differences.

Only RAG uses qwen3-embedding:0.6b, Top-5 retrieval, overlap removal and the existing 2,560-byte proxy. The runner loads one validated index into read-only memory and checks the scanned corpus before each turn and after the run. Local inventory requests check the gateway policy and generator identity before and after the schedule. They do not generate text. The CLI checks the returned model on terminal completions. Leave tracked files, the index, gateway configuration and installed models unchanged throughout.

## Operator execution

Use the project root, existing virtual environment, local Ollama and installed models. Avoid overlapping GPU workloads. Build only if there is no current index. If reusing a validated current index, substitute its path in the evaluation command.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m retrieval build \
  --root . --index scratch/ch05-5-index --batch-size 8
```

Reuse the existing local gateway if available. Otherwise start it in a separate terminal.

```bash
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Read applications/codebase-assistant/evaluation-review.txt before execution. This JSON-formatted text file contains the reference facts, source locations and scoring anchors. The scanner excludes this filename by its extension. The runner copies the guide into the private pending review sheet before generation. Neither condition receives the guide or review sheet.

Run the following command **once** with a fresh ignored directory.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m evaluate \
  --root . --index scratch/ch05-5-index --output-dir scratch/ch05-5-evaluation
```

Check generation_attempts, stop_reason and each status. HTTP and stream failures, length limits and empty answers retain their slots. A nonzero exit can accompany ten recorded attempts. Do not rerun failed observations. A stale initial index prevents generation. A corpus change, model mismatch, preparation failure or cancellation can stop the schedule early. Inspect the saved rows and preserve partial runs. A final identity check failure invalidates the comparison. JSON null and CSV unavailable mark missing or inapplicable measurements. UTF-8 sizes are separate from gateway usage counts.

## Operator review and sharing

- scratch/ch05-5-evaluation/evaluation-summary.json and scratch/ch05-5-evaluation/evaluation-results.csv contain the fixed questions, conditions, statuses, range-check counts, measured usage and timing. The summary records the pending review state at generation time.
- scratch/ch05-5-evaluation/run-identity.json contains private corpus and model identifiers. Each question-condition directory preserves the Chapter 05.4 artifacts. For example, scratch/ch05-5-evaluation/Q1-rag/references.json lists retrieved and supplied ranges and individual citation checks. Inspect scratch/ch05-5-evaluation/Q1-rag/request.json privately for the exact supplied evidence. Keep all request payloads and raw source private. Thinking events are discarded.
- Inspect scratch/ch05-5-evaluation/visible-answers.json alongside scratch/ch05-5-evaluation/manual-review.json. Follow the held-out guide for each independent assessment. Check factual support against the cited lines separately from the range check. Leave missing evidence explicit. Set review_status to reviewed or unscorable. Set approved_for_sharing to true only for answers safe to share verbatim. Leave any sensitive answer unapproved. Preserve the original answers and metrics.
- The following offline command copies only the two summaries and approved visible answers into a fresh local directory. It makes no network requests and sends nothing externally. Review that directory before sharing. If no answers are approved, share only the two summaries directly.

```bash
code -r scratch/ch05-5-evaluation/visible-answers.json
code -r scratch/ch05-5-evaluation/manual-review.json
```

After saving the manual review, prepare the local copies.

```bash
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m evaluate \
  --root . --reviewed-run scratch/ch05-5-evaluation --output-dir scratch/ch05-5-share
```

The shareable files are scratch/ch05-5-share/evaluation-summary.json, scratch/ch05-5-share/evaluation-results.csv and scratch/ch05-5-share/reviewed-answers.json. Keep the manual review private unless separately inspected.

## Mock validation

```bash
.venv/bin/python -m pytest -q applications/codebase-assistant/test_evaluate.py
.venv/bin/python -m pytest -q
git diff --check
```
