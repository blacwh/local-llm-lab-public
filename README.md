# Local LLM Lab

How much local inference fits on a 16 GB GPU, and how useful is it for repository work? This personal engineering project connects repeatable Ollama measurements to three applications built around the same workstation.

- **Local LLM Gateway** validates chat requests, selects a model policy and returns JSON or a server-sent event stream.
- **Codebase Assistant** answers repository questions with optional retrieval-augmented generation (RAG). It scans tracked files, ranks chunks with NumPy and supplies bounded excerpts with line references.
- **Local Coding Agent** investigates a disposable pricing bug with restricted tools. It can propose an exact replacement and check Python syntax. The operator controls application.

## Selected results

| Experiment | Observation | Interpretation |
|---|---|---|
| Qwen3.5 9B Q4_K_M output scaling | **60.46 tokens/s** median server decode rate across 25 formal measurements at 4,096 context | Excludes warm-up. End-to-end time also includes prompt processing and other overhead. |
| Context allocation | 15 trials across five capacities up to **32,768 configured tokens** | Short prompts tested allocation. A separate long-input sweep stopped at the WSL memory guard after 12 valid measurements. |
| Matched model comparison | Qwen Q4 and Q8 median decode rates were 67.25 and 41.70 tokens/s respectively | Three prompts per model in a separate workload. DeepSeek exhausted its 4,096-token output budget without a visible answer in the later usability case. |
| Five paired repository questions | Operator-approved scores of **12/30 baseline** and **10/30 with RAG** | Three RAG answers abstained when excerpts lacked evidence. One response per condition per question and different instructions limit conclusions. No overall improvement was demonstrated. |
| Pricing fixture | Both initial runs failed action validation. Protocol V2 diagnosed the bug. A later proposal passed applicability and syntax checks. | The operator confirmed a change from addition to subtraction. Functional correctness remains unverified by independent test execution. |

See [docs/final/README.md](docs/final/README.md) for evidence, verification boundaries and an optional demonstration.

## Architecture

```mermaid
flowchart LR
    C[Chat client] --> G[FastAPI gateway]
    A[Codebase Assistant] -->|generation| G
    R[Agent runtime] -->|generation| G
    G -->|POST /api/chat| O[Local Ollama]
    B[Benchmark scripts] -->|direct inference| O
    A -->|index and query| V[Assistant retrieval]
    V -->|POST /api/embed| O
    V <-->|store and rank vectors| N[Local NumPy index]
    V -->|ranked excerpts| A
    R -->|dispatch validated actions| T[Agent tools]
    T -->|read| F[Disposable fixture]
    T -->|propose and syntax check| P[Private proposal]
    P --> H[Human review]
    H -->|approve digest and run apply CLI| F
```

One gateway worker admits one generation at a time. Competing requests receive HTTP 429. Direct Ollama clients share GPU resources outside that limit. Keep the unauthenticated services on loopback and avoid concurrent GPU workloads.

## Quick start

The recorded environment used Windows, Ubuntu on WSL2, an NVIDIA GeForce RTX 5060 Ti with 16 GB VRAM, 32 GB physical RAM and Ollama 0.40.4 at baseline. The operator raised the WSL limit from 16 to 20 GB before the supplemental context run. See [docs/environment/README.md](docs/environment/README.md).

Use Bash from the repository root with Git, curl, uv and Python 3.12 (project minimum 3.11). Install and start Ollama locally at `127.0.0.1:11434`. **Manually download** `qwen3.5:9b` before starting. Only the default model is needed here. Other generation tags are listed in [api/models.json](api/models.json).

```bash
uv sync --locked --python 3.12
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, check the default model inventory and send one live generation request.

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Explain prefill in one sentence."}],"max_tokens":128}'
```

Readiness checks inventory only. The default policy uses a 4,096-token context with thinking disabled. For RAG, manually obtain `qwen3-embedding:0.6b`, install the assistant requirements after sync and follow the index instructions in [applications/codebase-assistant/README.md](applications/codebase-assistant/README.md). Indexes are private and must match the scanned corpus. Citation range checks cannot establish factual support.

## Reproduce the applications and tests

Use the locked sync above first. NumPy 2.x is separate from uv.lock. Restore it after every sync before running the assistant or the full offline test suite. Stop live workloads before starting a new experiment.

```bash
uv pip install --python .venv/bin/python -r applications/codebase-assistant/requirements.txt
.venv/bin/python -m pytest -q tests applications/codebase-assistant agents/coding-agent
```

- **Retrieval** requires a Git checkout with the intended files tracked. Follow [applications/codebase-assistant/README.md](applications/codebase-assistant/README.md) to build a private index for the current corpus. Baseline mode skips the index.
- **Agent** requires Linux or WSL with /usr/bin/git. Follow [agents/coding-agent/README.md](agents/coding-agent/README.md) to define the helper, run `pricing_verify init` and initialize the separate patch workspace before proposal mode. Keep scratch/ local.
- **Model comparisons** also require operator-provisioned `qwen3.5:9b-q8_0` and `deepseek-r1:8b-0528-qwen3-q4_K_M`. Verify installed identities before a live run. The benchmark commands require Ollama and nvidia-smi on PATH.
- **Evidence** includes original Chapter 02 runs and sanitized Chapter 03 records. See [benchmarks/results/README.md](benchmarks/results/README.md) for omissions and [assets/screenshots/README.md](assets/screenshots/README.md) for redacted captures. The reported application results are operator observations. Private application records are excluded.

## Repository and chapters

| Chapter | Implementation and usage |
|---|---|
| 01 · Local inference | [docs/environment/](docs/environment/) contains dated requests, responses and GPU snapshots. |
| 02 · Benchmarks | [benchmarks/scripts/README.md](benchmarks/scripts/README.md) covers lifecycle, scaling and context runs. [benchmarks/analysis/README.md](benchmarks/analysis/README.md) explains offline replay. |
| 03 · Model selection | [benchmarks/configs/](benchmarks/configs/) and [benchmarks/results/README.md](benchmarks/results/README.md) cover performance, quality and compatibility records. |
| 04 · Gateway | [api/README.md](api/README.md) covers streaming, errors and smoke checks. [tests/](tests/) includes mocked gateway tests and benchmark checks. |
| 05 · Codebase Assistant | [applications/codebase-assistant/README.md](applications/codebase-assistant/README.md) covers indexing, questions and paired evaluation. |
| 06 · Coding Agent | [agents/coding-agent/README.md](agents/coding-agent/README.md) covers fixture setup, tools, the bounded loop and human review. |
| 07 · Consolidation | [docs/final/README.md](docs/final/README.md) and [PROJECT_PLAN.md](PROJECT_PLAN.md) summarize the completed chapters and verification limits. |

This is a single-workstation lab. Treat retrieved text and model actions as untrusted. The fixture restrictions provide limited safeguards. There is no comprehensive OS sandbox. This project is not production-ready.

## License

The [MIT License](LICENSE) covers original project material that Haobin Li has the right to license. Third-party material retains its own terms and notices. See [docs/environment/model-inspection-2026-12-25.txt](docs/environment/model-inspection-2026-12-25.txt), [docs/environment/chapter03-model-inspection.txt](docs/environment/chapter03-model-inspection.txt) and [benchmarks/results/20261228T124026+0900-al3skr8c/model-show.json](benchmarks/results/20261228T124026+0900-al3skr8c/model-show.json) for recorded model notices.

Check the applicable terms before reusing model material, generated responses in the experiment records or screenshots, and external assets. Their inclusion here does not grant MIT rights to them.
