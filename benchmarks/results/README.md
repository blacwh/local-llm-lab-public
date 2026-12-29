# Public benchmark evidence

The 11 Chapter 02 run directories, including their raw streams, support [offline analysis](../analysis/README.md). Preserve incomplete runs and validation failures. The three Chapter 03 results.json files are **sanitized derivatives**. Each publication record identifies the run, original SHA-256 and omitted fields. The retained values come directly from the saved records. These derivatives differ from the original bytes.

| Run | Public evidence and limits |
|---|---|
| 20261228T120813+0900-xol52on7 | Comparison timings, settings and summaries. Four reasoning streams omitted. |
| 20261228T122221+0900-pgt5yey5 | Task definitions, metrics, structured checks and review templates. Four reasoning streams, four additional streams with code, corresponding answer files, extracted code and their candidate inventory omitted. Tasks 1 and 2 cannot be rescored from this copy. |
| 20261228T124026+0900-al3skr8c | Diagnostic controls, visible outcomes and budget exhaustion. Five reasoning streams omitted. The model-show.json excerpt preserves the model notice and identity. |

All archives are excluded. Remaining streams are inert evidence for token, timing and response checks. Chapter 03 raw replay is incomplete. New runs can differ with model digests, runtime and hardware. No new inference is needed to inspect the summaries.

## Layout for newly collected private runs

The remainder describes the full local format before publication filtering.


The benchmark creates a new timestamped directory with a unique suffix for each invocation.

| File within the run directory | Contents |
| --- | --- |
| config.json | Full request body, exact prompt, endpoint, request timeout, sequence and warm-up count. Written after config validation. |
| 01-stream.ndjson | Original response bytes consumed through the cold request's terminal record or the point of failure. |
| 02-stream.ndjson | Original response bytes consumed through the warm request's terminal record or the point of failure. |
| results.json | Machine-readable run status, OS and WSL metadata, timezone-aware timestamps, before and after snapshots, client timings and text, native Ollama final objects, and derived metrics. |
| summary.txt | Human-readable lifecycle labels, key timings and rates, errors, and manual cleanup instructions. |

Stream files appear only for attempted requests. An incomplete stream can leave a partial response and lack final server statistics. A precondition failure can result in zero generation requests. Missing values are represented by JSON `null`. Preserve original observations and review artifacts for private content before tracking or publishing them.

## Controlled cold, warm fresh, and warm cached runs

The controlled experiment uses the same directory layout, with up to 15 stream files named by request order. Each attempted or precondition-blocked entry in `results.json` identifies its trial, phase and prompt, and contains the exact request payload. Cold entries include lifecycle operations and their outcomes. Measured entries include observed cache behavior and the signed device-wide VRAM delta when both GPU snapshots support it.

`phase-summary.json` contains one entry per phase with outcome counts and per-metric valid and missing counts, median, mean, sample standard deviation, minimum and maximum. Unavailable statistics are JSON `null`. The human-readable `summary.txt` also shows per-request input and output token counts. Stream files are created only when measurement begins.

## Scaling runs

Scaling runs add `request-plan.json` with the exact planned payloads, exact prompts, execution order, and request kinds. The warm-up is `00-stream.ndjson`. Subsequent streams belong to calibration in pilot mode or to measurements in formal mode. The expected maximum is six stream files for a pilot and 26 for a formal run, including the warm-up.

`group-summary.json` contains per-level timing and token statistics plus cache, early-stop, headroom, and validation counts. The warm-up is recorded in `results.json` and excluded from these aggregates. Use each request's `observed_axis_tokens` for plots of prefill or decode time.

New controlled lifecycle runs record post-unload samples and verification under `lifecycle.vram_baseline`. Historical results retain their original snapshots and schema.

## Context allocation scaling runs

| File within the run directory | Contents |
| --- | --- |
| config.json | Validated settings, effective stabilization and resource thresholds, model digest and selected contexts. |
| request-plan.json | Planned trials and every exact cold-load, warm-up and measurement request body. |
| <context>-<trial>-<phase>-stream.ndjson | Original stream bytes for each attempted request. |
| results.json | Separate per-phase timings and token metrics, identity and placement checks, host and GPU snapshots, cleanup, VRAM stabilization, and an explicit stop reason if the sweep ends early. |
| gpu-telemetry.jsonl | Timestamped phase samples with request IDs, memory, supported utilization, power, temperature and clocks. Unsupported values are null. |
| context-summary.json | Per-level statistics for cold loading, warm-up and measurement, with loaded-and-idle VRAM, incremental VRAM, free headroom, placement and sampled maxima per trial. |
| summary.txt | Human-readable trial outcomes and manual cleanup command. |

Use the requested capacity as the context-allocation plotting axis and keep the observed capacity and placement as validation fields. Failed or mixed-placement trials remain available in the per-trial data.

## Long context utilization runs

Experiment B uses the context experiment's result layout with one resident trial, including GPU telemetry keyed by request ID. `results.json` records the unloaded baseline and idle snapshots before warm-up and before the sweep. `request-plan.json` preserves the calibrated record count, any headroom adjustment and every exact prompt. The pilot writes up to eight raw streams, and a full formal run up to 20, including the cold load and warm-up.

`group-summary.json` summarizes calibration or measurement results by target input length. `prefill-comparison.json` contains the fixed baseline coefficients and per-request predictions, observed prefill time, errors and extrapolation status. Use the actual input count as the plotted utilization axis. Failed streams and precondition or validation failures retain their status in the structured results.

Experiment C uses the long-context utilization layout with `mode` set to `diagnostic`. Its configuration and results identify the operator-reported Environment B transition and the Experiment B comparison run. Runtime-observed memory totals are under `environment.host_memory.value` in `results.json`. Keep the diagnostic group statistics separate from Experiment B formal results.

## Chapter 03.3 model comparison

Each run directory contains `config.json` with the validated configuration, `results.json` with exact request bodies, model metadata, lifecycle snapshots, and metrics, `summary.csv`, `summary.txt`, and one raw NDJSON stream per attempted request. Failed and rejected warm-ups retain their own records and stream files. A non-streaming HTTP rejection can leave an empty stream and a recorded HTTP status.

The summary gives a median and valid sample count for each model and metric. The missing count is the number of planned observations without a valid value, including requests the run did not reach. Performance metrics have three planned measurements per model. Package and VRAM metrics have one planned observation per model. Package bytes, unloaded VRAM, loaded-idle VRAM, and incremental device-wide VRAM are reported separately. The run commands are in benchmarks/scripts/README.md.

## Chapter 03.4 quality evaluation

Each run includes `config.json`, `results.json`, `summary.csv`, `summary.txt`, raw NDJSON for attempted requests, and separate visible-answer text files. `tasks.json` records exact prompts and reference criteria. `task-1-review.json` is the manual checklist. `task-2-tests.json` and `task-2-candidates.json` describe fixed cases and hashed untrusted text files. A separately approved container evaluation writes an individual outcome JSON for that candidate. `task-3-validation.json` records deterministic checks. The collection summaries reflect the status at collection time. Keep later review artifacts private.

## Chapter 03.5 DeepSeek diagnostic

Each run preserves `config.json`, `model-show.json` when metadata collection succeeds, `request-payloads.json` for the five planned cases, and `results.json` with exact preload payloads, lifecycle checks, token and timing data, and separate thinking and visible text. `summary.csv` and `summary.txt` include cases blocked before inference. Raw stream files preserve the bytes read from each attempted preload and measured request before parsing. A non-success HTTP response is captured up to 64 KiB in the corresponding stream file and identified by HTTP status. An incomplete stream has no completed end-to-end metric, with elapsed time recorded separately. Use `B-visible.txt` and `practical-review.json` for the manual usability assessment.
