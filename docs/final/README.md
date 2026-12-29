# Final evidence and demonstration

Chapters 01–07 are complete. Paths are repository-relative. Live evidence records actual inference. Offline analysis derives measurements from those records. Mock tests exercise behavior without validating live models. Application results are operator-reported and the underlying private sessions are omitted.

## Evidence manifest

| Chapter | Demonstrated capability | Implementation | Evidence | Verification | Important limit |
|---|---|---|---|---|---|
| 01 | Local chat and GPU residency | docs/environment/api-request-2026-12-25.json | docs/environment/api-response-2026-12-25.json and docs/environment/gpu-snapshots-2026-12-25.txt | Live response and snapshots | Placement sampled at specific times |
| 02 | Cold/warm phases, prefill and decode scaling | benchmarks/scripts/benchmark.py and benchmarks/scripts/analyze_chapter02.py | benchmarks/analysis/chapter02/requests.csv and benchmarks/analysis/chapter02/integrity.json | Live runs and derived analysis, 60.46 decode tokens/s median over 25 output trials | Cache reuse and device-wide readings affect interpretation |
| 02 | Context allocation and utilization | benchmarks/scripts/benchmark.py | benchmarks/results/20261226T150302+0900-j8kddhna/context-summary.json and benchmarks/analysis/chapter02/host-memory.csv | Live, 2,048 through 32,768 configured tokens | Formal utilization hit the 4,096 MiB available RAM guard. Six post-restart measurements are supplemental. |
| 03 | Qwen Q4/Q8 and DeepSeek performance, task collection and thinking controls | benchmarks/scripts/model_comparison.py, benchmarks/scripts/quality_evaluation.py and benchmarks/scripts/deepseek_diagnostic.py | benchmarks/results/20261228T120813+0900-xol52on7/summary.txt, benchmarks/results/20261228T122221+0900-pgt5yey5/summary.txt and benchmarks/results/20261228T124026+0900-al3skr8c/summary.txt | Live runs. Both Qwen structured outputs passed the recorded checks. DeepSeek case B ended at length with no visible answer. | Collection leaves manual and execution scores pending. Reported generated tokens can include reasoning. |
| 04 | Routing, streaming and admission | api/main.py, api/service.py and api/sse.py | tests/test_gateway.py and tests/test_gateway_smoke.py | Mocked tests. Operator reported Q8 streaming, concurrent 429 and health recovery. | One worker, no global GPU scheduling |
| 05 | Scan, embed and rank | applications/codebase-assistant/retrieval.py | applications/codebase-assistant/README.md | Operator reported 301 indexed chunks and a bounded 2,560-byte request in separate steps. | Corpus changes require a fresh index. |
| 05 | Five question pairs | applications/codebase-assistant/evaluate.py | PROJECT_PLAN.md | Operator approved 12/30 baseline and 10/30 RAG. | No overall gain demonstrated. Instructions differ. |
| 06 | Investigate pricing | agents/coding-agent/runtime.py | agents/coding-agent/README.md | Operator reported two V1 validation stops and a successful V2 diagnosis after three requests. | The agent did not inspect fixture tests. |
| 06 | Propose and review | agents/coding-agent/patches.py | agents/coding-agent/test_patches.py | Applicable proposal passed syntax checks. Operator confirmed the change from addition to subtraction. | No independent functional verification of the applied edit. |
| 07 | Consolidate evidence | README.md | PROJECT_PLAN.md | Documentation complete | Demo execution unverified |

The [benchmark inventory](../../benchmarks/results/README.md) explains the sanitized datasets. Private indexes, requests, transcripts, approval records and fixtures are intentionally absent. Follow the application guides to create new local data.

## Reproduction guide

Use the root [README.md](../../README.md) for prerequisites and gateway startup. For Chapter 01 the saved request targets Ollama directly. For Chapters 02–03 use [benchmarks/scripts/README.md](../../benchmarks/scripts/README.md) for the exact pilot, formal and comparison commands and their resource guards. To replay only Chapter 02 analysis, choose an unused output directory.

```bash
python3 benchmarks/scripts/analyze_chapter02.py --output-dir scratch/ch02-replay
```

The [api/README.md](../../api/README.md) integration procedure requires additional installed policies. [applications/codebase-assistant/README.md](../../applications/codebase-assistant/README.md) documents the paired evaluation. [agents/coding-agent/README.md](../../agents/coding-agent/README.md) separates setup, investigation, proposal and operator approval. These are independent workflows.

## Optional demonstration

Run from the repository root only after operator review. Use a complete checkout. Keep private evidence off screen.

1. Show the saved decode and allocation results in benchmarks/analysis/chapter02/requests.csv. Explain the memory stop and the paired scores in PROJECT_PLAN.md.
2. Start one gateway worker and run the readiness and single chat commands in the root Quick start. Check the returned model and visible answer. Stop on readiness or generation failure.
3. Show one assistant question using the existing baseline mode, then explain the historical retrieval comparison. This avoids relying on a stale private index. Install the existing assistant dependency after the locked sync if needed.

```bash
uv pip install --python .venv/bin/python -r applications/codebase-assistant/requirements.txt
PYTHONPATH=applications/codebase-assistant .venv/bin/python -B -m assistant \
  --root . --no-retrieval \
  --query 'How does the gateway handle concurrent inference requests?'
```

4. Show the tool descriptions offline and explain the V1 failures, V2 investigation and separate approval decision using the manifest. No fixture initialization, patch application or generated-code execution is needed. Stop the gateway with Ctrl+C.

```bash
PYTHONPATH=agents/coding-agent .venv/bin/python -B -P -m verify describe
```

Record the actual environment, model identity, settings, timestamps and outcomes per AGENTS.md during the demonstration. Mark missing fields and preserve failures. This procedure is illustrative. No execution is claimed.
