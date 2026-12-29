# Chapter 02.1 pilot benchmark

This Python 3.10+ standard-library client sends two sequential requests to Ollama's native streaming endpoint at `http://127.0.0.1:11434/api/generate`. The pilot compares a cold model lifecycle with a warm, potentially prompt-cached lifecycle. It provides one observation per condition with zero warm-up requests.

## Run the pilot manually

Use the WSL shell where the existing Ollama service is running, with `ollama` and `nvidia-smi` on PATH. Schedule a window without Kaggle workloads or other inference clients so they do not compete for GPU resources or change model residency. From the repository root, inspect the local service:

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama ps
```

If `qwen3.5:9b` is loaded and you have confirmed that no other client needs it, unload it manually:

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama stop qwen3.5:9b
```

Run the benchmark:

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/pilot.json
```

The harness checks `ollama ps` immediately before each generation request. It aborts if it cannot verify the required model residency. The second request follows the first as soon as the intervening metadata snapshots finish. Both requests use the exact prompt and settings in benchmarks/configs/pilot.json. `num_predict` caps generation at 128 tokens. Check the actual `eval_count` and `done_reason` in each result.

The model can stay loaded for the configured five-minute keep-alive. If you are finished with it and no other client is using it, run the same manual stop command for cleanup. The client exits with status 0 for two completed requests, 1 for a failed run, or 130 for an operator interruption.

## Interpret measurements

| Field | Meaning |
| --- | --- |
| Request start | Timezone-aware wall-clock timestamp and monotonic reading immediately before sending the POST. |
| TTFC | Time from request start to receipt of the first NDJSON line with non-empty generated response text. Empty response fields and thinking-only records do not set it. TTFC approximates TTFT from the client and includes transport, scheduling, buffering, and any load or prompt work before the first text arrives. Exact model-internal TTFT requires server instrumentation. A streamed record can contain text from a different number of tokens. |
| Stream completion and client end-to-end | Monotonic reading at receipt of the final `done=true` record and elapsed time from request start to that reading. These timings exclude the metadata snapshots. The client assembles the generated text from the `response` fields; failed streams can contain partial text. |
| Server durations | Ollama's total request, model load, prompt evaluation and output evaluation durations, saved in their native nanoseconds and also converted to seconds. |
| Decode throughput | `eval_count / eval_duration_seconds` using the actual output token count and a positive decode duration. |
| Uncached prefill throughput | `(prompt_eval_count - prompt_eval_cached_count) / prompt_eval_duration_seconds` when both counts are valid and duration is positive. A reported cache count of zero gives a rate using all prompt tokens. An absent or invalid count makes the rate unavailable. |
| GPU memory and placement | Device-wide used and total VRAM in MiB from `nvidia-smi`, plus context and processor placement reported by `ollama ps` for the loaded model. |

A cold model lifecycle means Ollama has no loaded instance of the model before generation. Linux or Windows can still cache pages from the model files, so load latency can reflect a warm operating-system cache. A warm model lifecycle means Ollama already has the model loaded. Prompt-cache reuse depends on whether the server retained state for matching prompt tokens. The repeated prompt permits that reuse, which makes this pilot unsuitable for a controlled comparison of uncached prefill throughput.

Device-wide VRAM includes other clients and display or OS allocations. WSL's GPU process table may omit some allocations or report incomplete per-process values. The snapshots show resource use at the recorded times and cannot establish peak VRAM or exact per-process model memory. Lifecycle checks are point-in-time observations, so use an exclusive measurement window. Two samples demonstrate the collection procedure and cannot establish performance variability.

## Read the artifacts

Each invocation creates a unique timestamped directory under benchmarks/results/. See benchmarks/results/README.md for the file inventory. Each metadata probe has a timestamp and an error field, and unavailable or invalid derived measurements are represented by JSON `null`. Probe errors record the failing operation and HTTP status, exit code, or exception type. The client omits unfiltered command stderr and non-success HTTP bodies, which can include host-specific data. Preserve results from failed attempts when diagnosing issues. Use public benchmark prompts because the complete prompt and generated text are saved verbatim.

After the locked setup in [README.md](../../README.md), run `.venv/bin/python -m pytest -q tests` for benchmark and gateway tests.

## Chapter 02.2 controlled experiment

Run the controlled experiment in a dedicated benchmark session with no other Ollama clients or GPU training workloads.

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/cold-warm.json \
  --allow-model-unload
```

The configuration fixes the generation settings and schedules five blocks with three sequential requests each. Odd blocks use prompts A, B, B. Even blocks use B, A, A. The first request starts with the model unloaded. The second uses a different prompt with the model loaded. The third sends the exact second request body again. The prompts are similar in length, and the result records their actual token counts.

The flag authorizes `ollama stop` for the configured baseline tag only, whenever that tag is loaded before a cold request. The runner checks the unloaded state again after a stop and checks residency immediately before both warm requests. A detected alias must be unloaded manually. Without the flag, the runner aborts at the first cold precondition that finds the model loaded. Precondition failures and failed requests stop the run. Failed measurements are recorded without retries or replacement. The final model can remain loaded. Use the manual cleanup command above when the session is finished.

Cache evidence comes from Ollama's reported counts. Cache hit ratio is cached input tokens divided by total input tokens, with a positive total and valid counts required. A cold request is expected to report zero cached tokens, and a warm repeat is expected to report some reuse. Each record indicates whether the observation matches that expectation when the ratio is available. A warm request with a different prompt can still reuse a shared prefix, such as the model's prompt template. The warm repeat also reports its hit-ratio change relative to the preceding same-prompt warm request when both ratios are available. Cache observations remain in the results even when they differ from the expected behavior.

The phase summary includes successful requests with valid values for each metric, including unusual values. Sample standard deviation requires at least two valid observations. The summary reports missing values among successful requests and counts failed, precondition-blocked, and unreached requests separately. The VRAM delta is the signed sum of after-minus-before device-wide used MiB across matching GPU indices. It is unavailable if the device sets or any usage readings are incomplete. It measures the change between snapshots and can include allocations or releases outside Ollama.

A model unload leaves OS file caches in place. Residency checks are point-in-time, and fresh prompts can share cached tokens. Five observations per phase describe this run under the observed conditions.

### VRAM stabilization after a controlled unload

After an authorized stop, the runner verifies model absence, then samples device-wide VRAM about every 500 ms. The default check requires a drop of at least 256 MiB from the pre-stop total and three consecutive complete samples within a 64 MiB range on each device. Sampling waits up to 10 seconds. The final pre-request snapshot confirms that the model is still absent and checks that the reading remains consistent with the stable window.

To override these settings, add a `vram_stabilization` object to a copy of benchmarks/configs/cold-warm.json. Its optional fields are `interval_seconds`, `timeout_seconds`, `stable_samples`, `tolerance_mib`, and `minimum_release_mib`. The run saves the effective settings, samples, elapsed time, and verification outcome. A timeout or rebound leaves the baseline unverified and the cold VRAM delta unavailable; the latency measurement can proceed if the model is still absent. A block that starts with an already-unloaded model uses the ordinary pre-request reading and records that no unload was observed. Device-wide changes can include other allocations or releases.

## Chapter 02.3 scaling benchmark

Run calibration first in the dedicated benchmark session. Each pilot performs one unmeasured warm-up and one calibration request per level.

```bash
python3 benchmarks/scripts/benchmark.py --config benchmarks/configs/input-scaling.json --mode pilot
python3 benchmarks/scripts/benchmark.py --config benchmarks/configs/output-scaling.json --mode pilot
```

Compare observed input token counts with the target levels before launching the formal modes. `records_by_target` controls how many deterministic synthetic telemetry records precede the shared generation instruction. Adjust it in a copy of the configuration and recalibrate as needed. The framework uses conservative size estimates, and the input sweep reserves space for generated output. It flags samples whose reported input count plus output cap leaves less than 256 tokens of context headroom. Ollama's reported count cannot independently rule out truncation before evaluation.

Launch the formal runs explicitly after reviewing calibration. Each formal run performs one unmeasured warm-up followed by five blocks. Each block runs every level once in an order determined by `order_seed`.

```bash
python3 benchmarks/scripts/benchmark.py --config benchmarks/configs/input-scaling.json --mode formal
python3 benchmarks/scripts/benchmark.py --config benchmarks/configs/output-scaling.json --mode formal
```

The warm-up uses its own prompt and a one-token cap. The runner checks the baseline model, 4096-token context and GPU placement after warm-up and before and after each sweep request. Placement must remain consistent with the warm-up snapshot. These checks describe residency at the sample times. The scaling modes never issue unload commands. The summary includes manual cleanup instructions.

The input sweep targets roughly 128, 512, 1024, 2048 and 3072 input tokens with a 128-token output cap. The output sweep targets roughly 512 input tokens with output caps of 32, 64, 128, 256 and 512 tokens. Use `observed_axis_tokens` for plots and fits. It is the actual reported input count for prefill and the actual generated count for decode. Group summaries are indexed by configured level for comparing repetitions.

Each request has a distinct opening and synthetic records generated from `prompt_seed`, experiment and mode. Shared template prefixes can still be cached. The harness flags cache hits strictly above `cache_contamination_threshold`, initially 5% of input tokens. The group counts separately identify contaminated or unknown cache status and verified early output stops. Completed flagged samples and early stops stay in the group statistics. Failed streams and placement-validation failures remain in the records and do not contribute to successful-sample statistics. An output cap limits length, and the raw stop reason and observed token count explain what actually happened.

## Chapter 02.4 Experiment A — Context allocation scaling

Use a dedicated session with no other Ollama clients or GPU workloads. The harness uses the installed Qwen3.5 9B Q4_K_M model and checks its digest against the reviewed Chapter 02.3 model. It stops if another Ollama model is loaded. Windows and WSL workload visibility can be incomplete, so arrange the exclusive window before starting.

Run one independent trial per context in ascending order, up to 32768. Lower `--max-context` to limit the pilot.

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/context-scaling.json \
  --mode pilot --max-context 32768 --allow-model-unload
```

Each trial verifies an unloaded VRAM baseline, sends an empty-prompt load request, runs a separate warm-up capped at 64 generated tokens, and measures inference with a different prompt capped at 128. Both text prompts use 24 calibrated synthetic records, which produced roughly 550 measured input tokens in Chapter 02.3. Each API request explicitly sets the trial's `num_ctx`. Capacity is verified in `ollama ps`; use `prompt_eval_count` for actual prompt length. Loaded-and-idle VRAM is the snapshot after warm-up and before measurement. Cold-load and warm-up timings have their own summary groups. Ollama documents the empty-request model preload. [Ollama FAQ](https://docs.ollama.com/faq)

The unload flag authorizes stopping only the pinned baseline tag before and after trials. An already-unloaded model still requires stable readings. An observed unload requires a verified release using the settings described above. The runner stops if the release cannot be verified, including during cleanup. Without the flag, a trial can start with the model already absent, and the next trial is blocked if the model remains loaded. The output includes a manual cleanup command if needed. An API timeout may leave work on the server, so check `ollama ps` after the run.

The default guards require usable readings from a single NVIDIA GPU, at least 8192 MiB free VRAM before loading, 1536 MiB free VRAM in the loaded state, and 4096 MiB available WSL RAM. The runner also records total and free WSL swap. It stops at the first failed guard, mismatched context, placement other than 100% GPU, inference failure, or unverified cleanup. Observations from the failed context remain in the results. These snapshots cannot guarantee sufficient memory for the next allocation or detect all competing activity. OOM, startup failures and unrelated resource pressure can still occur.

An `nvidia-smi` worker samples at a nominal 300 ms cadence during each cold load, warm-up, and measured request. Each poll is time-bounded, and each phase stops monitoring on exit or at the sampling bound of 1500 samples or 600 seconds. Driver and command overhead can lengthen intervals. WSL can report unavailable utilization, temperature, power or clock values. Peak VRAM is the maximum available sampled reading for the indicated phase or trial. Device-wide deltas include other GPU allocations and can also include driver and runtime overhead. [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/)

Formal execution requires an explicit list of levels that passed the pilot and that the operator approves. It runs three independently loaded trials per selected level. For example, if the pilot established 2048 and 4096 as safe:

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/context-scaling.json \
  --mode formal --levels 2048 4096 --allow-model-unload
```

These runs isolate configured context capacity with a short input. Long-input utilization is a separate experiment.

## Chapter 02.4 Experiment B — Long context utilization

This experiment fixes the allocated context at 32768 while varying the input length. Use the same dedicated benchmark session as Experiment A. The sweep verifies the unloaded baseline, sends one cold load and one warm-up capped at 64 output tokens, and keeps the runner resident for all subsequent requests. With unload authorization it can stop the pinned baseline before loading and during cleanup. Each sweep request checks the pinned model, configured capacity, 100% GPU placement, and resource guards before and after inference. Cold-load and warm-up timings are saved separately.

First run the ascending pilot, which makes one calibration request per input target:

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/long-context-utilization.json \
  --mode pilot --allow-model-unload
```

After reviewing calibration, pass the input targets approved by the pilot. For example, if 512, 2048 and 4096 passed, run:

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/long-context-utilization.json \
  --mode formal --levels 512 2048 4096 --allow-model-unload
```

Formal mode shuffles the approved levels deterministically within each of three blocks and performs at most 18 measured requests. Each keeps a 128-token output cap. The configured request timeout is 300 seconds of socket inactivity. Any inference or resource failure stops the sweep. VRAM and RAM checks are sampled and cannot guarantee prevention of resource exhaustion.

Calibration estimates 71 fixed tokens plus 20 per record from the Chapter 02.3 formal input counts. The planner reserves a default 4096 tokens of headroom using a more conservative budget of 96 fixed tokens plus 22 per record and the full output cap. Request plans retain the original estimated record count, any budget-driven reduction, and the exact generated prompt. A reported input shortfall greater than the larger of 64 tokens or 5% of the adjusted estimate, or insufficient reported headroom, stops progression. These are heuristics. Ollama's input count cannot independently rule out truncation. Early output stops and prompt-cache contamination above 5% are tracked separately and kept in the results.

Use the observed input count for analysis. The fixed Chapter 02.3 model predicts prefill duration from that count using the original coefficients and context capacity of 4096. Values above 3271 are flagged as extrapolations. The signed residual is observed minus predicted seconds, and relative error is absolute error divided by positive observed duration. The capacity differs between experiments, so a residual cannot isolate the effect of sequence length.

GPU memory utilization is the driver-reported activity metric. It does not measure memory bandwidth. Phase peaks are maxima of the sampled observations. Device-wide usage also includes other GPU allocations.

## Chapter 02.4 Experiment C — Environment B diagnostic

Run one fresh resident block at context 32768, with one cold load, one warm-up and one measurement for each of the six Experiment B input targets in reproducibly shuffled order. The mode uses the same 4096 MiB available RAM guard and retains the other lifecycle, memory and placement checks. The operator must reserve a dedicated benchmark session before authorizing the harness to unload the configured baseline.

```bash
python3 benchmarks/scripts/benchmark.py \
  --config benchmarks/configs/long-context-utilization.json \
  --mode diagnostic --allow-model-unload
```

The diagnostic records its Environment B classification and the actual runtime-visible memory and swap totals separately. It produces a new result directory and standalone statistics. The operator-reported WSL limit increased from 16 GB to 20 GB with 4 GB swap, and WSL was restarted. See docs/environment/README.md for the environment record and comparison limitations.

## Chapter 03.3 — Model performance and VRAM comparison

Run in a dedicated WSL2 session with no other Ollama clients or GPU workloads. The comparison verifies the installed digest prefixes and quantizations listed in docs/environment/chapter03-model-inspection.txt. It records the full observed digests and package sizes. Start with other models unloaded. The flag authorizes unloading only the currently selected comparison model, after verifying its identity and checking for other residents. The runner requires authorization before issuing inference because it must unload each model before moving to the next.

```bash
python3 benchmarks/scripts/model_comparison.py \
  --config benchmarks/configs/model-comparison.json --allow-model-unload
```

The runner visits the Qwen Q4, Qwen Q8, and DeepSeek configurations in order. It verifies an unloaded VRAM baseline, warms each model once, then sends the same three prompts in the same order. It verifies a 4096-token context, 100% GPU placement, at least 4096 MiB of available WSL RAM, and at least 1536 MiB of loaded free VRAM. The existing unloaded free VRAM guard is 8192 MiB. A failure stops the comparison and preserves the results collected so far. Authorized cleanup is bounded. Verify model residency manually if the report shows a cleanup error.

The requests explicitly set temperature, seed, top-k, top-p, repeat penalty, and presence penalty. Model templates and stop tokens may still differ. The runner inspects runtime thinking metadata, requests `think=false` unless the reported control values exclude it, and retries a warm-up once if Ollama explicitly rejects that option. That retry omits `think`, preserves the rejected attempt, and carries the supported request form into the measured requests. It never retries a failed measured request. [Ollama thinking controls](https://docs.ollama.com/capabilities/thinking)

The visible TTFC skips the separate `thinking` field and recognized inline `<think>` sections. Plain, unmarked reasoning cannot be identified from the stream. Server decode throughput uses Ollama's reported generated tokens, which may include reasoning. The benchmark preserves native and inline thinking text separately. Actual input token counts can differ by tokenizer or template. Missing cache counts leave uncached prefill throughput unavailable. Early stops remain in the measured data. [Ollama generate API](https://docs.ollama.com/api/generate)

Keep the new run private. Review prompts, generated text, reasoning and machine metadata before sharing any derivative.

## Chapter 03.4 — Practical model quality evaluation

Run in a dedicated WSL2 benchmark session:

```bash
python3 benchmarks/scripts/quality_evaluation.py \
  --config benchmarks/configs/quality-evaluation.json --allow-model-unload
```

The runner uses the same model identities and guards as Chapter 03.3. It uses one short unmeasured warm-up per model. A warm-up rejected for `think=false` can be reissued with the supported setting. Each model then receives the same three task prompts with a 2048-token output cap. The structured-output request uses ordinary generation. Visible answers, reasoning, raw streams and budget-exhaustion outcomes are retained. There are no measured retries.

### Review the three tasks in a new local run

- **Task 1.** Review each visible answer and complete `task-1-review.json`. Award one point per satisfied criterion. Record a note for each decision and the total out of three.
- **Task 2.** Review the visible answer and its extracted `*-untrusted-code.txt` file. Review any departure from the code-only or no-external-libraries requirement. The extraction removes a single enclosing Python fence when present and records that fact. The seven fixed cases and expected values are in `task-2-tests.json` and are kept out of the prompt. The automated check requires a list of integer lists, the expected values, and unchanged input after the call.
- **Task 3.** Read `task-3-validation.json` for separate JSON parsing, exact keys and types, and expected field values. Type checks reject booleans as status integers, and duplicate keys fail the schema. Validation uses the visible answer verbatim, including any surrounding text or Markdown.

The three scoring formats are reported separately.

### Optional Task 2 checks for newly collected local candidates only

The public records omit candidate code and its inventory. Historical execution scores remain unverified.

The collection runner never executes generated code. Leave it pending if a safe runtime is unavailable. Use only an already provisioned, operator-approved local rootless Docker runtime with its normal user socket, built-in seccomp, and systemd cgroup v2. Use a trusted local Python image without credentials or declared volumes. For code you cannot trust after review, use an appropriately isolated external review environment or leave the execution score pending. Containers reduce exposure and share the runtime's kernel. [Docker rootless mode](https://docs.docker.com/engine/security/rootless/) · [Docker container run reference](https://docs.docker.com/reference/cli/docker/container/run/)

Review the exact candidate bytes and copy its SHA-256 from `task-2-candidates.json`. Run the following separately for each approved candidate, replacing the placeholders:

```bash
run_dir='benchmarks/results/REPLACE_WITH_PRINTED_RUN_ID'
python3 benchmarks/scripts/evaluate_quality_code.py \
  --run-dir "$run_dir" \
  --candidate model-1-prompt-2-untrusted-code.txt \
  --approved-sha256 REVIEWED_CANDIDATE_SHA256 \
  --image-id sha256:REVIEWED_LOCAL_IMAGE_ID \
  --approve-isolated-execution
```

The evaluator checks the approved hash and fixed test file before using a fresh bounded container per case. It uses no network or host mounts, a read-only root filesystem, an unprivileged user, cleared interpreter environment, and no image pulls. Only candidate text and the single test input are sent over standard input. Each approved evaluation writes a new JSON file with individual outcomes and the number passed out of seven. A runtime preflight failure leaves execution scoring pending. Do not run or import the extracted code on the host.

Keep the new run private. Review prompts, generated text, reasoning and machine metadata before sharing any derivative.

## Chapter 03.5 — DeepSeek compatibility and usability

Run manually in a dedicated WSL2 session with no other Ollama clients or GPU workloads:

```bash
python3 benchmarks/scripts/deepseek_diagnostic.py \
  --config benchmarks/configs/deepseek-diagnostic.json --allow-model-unload
```

The runner records the local Ollama version, installed model identity, GPU and RAM snapshot, and entire `/api/show` JSON object before inference. The initial resource snapshot identifies the process-visible model and its quantization. `model-show.json` retains the model template, parameters, and any declared thinking controls. Ollama issue #18044 describes this model on 0.33.0 and motivates the endpoint checks. The diagnostic measures the local installation independently. [Ollama issue #18044](https://github.com/ollama/ollama/issues/18044)

Each case starts from a verified unloaded baseline. An empty-prompt preload establishes context and placement without sending the task prompt. The flag authorizes stopping only the pinned DeepSeek model during preparation and cleanup. The runner checks the existing RAM and VRAM guards, 100% GPU placement, and the requested context. It stops on a failed guard or unverified cleanup. Endpoint errors remain in the record and are not retried. Another independent case can proceed if the guard and cleanup checks pass.

| Case | Endpoint | Top-level thinking control | Context | Output cap |
| --- | --- | --- | ---: | ---: |
| A1 | `/api/generate` | `false` | 4096 | 2048 |
| A2 | `/api/chat` | `false` | 4096 | 2048 |
| A3 | `/api/generate` | omitted | 4096 | 2048 |
| A4 | `/api/chat` | `true` | 4096 | 2048 |
| B | `/api/chat` | `true` | 8192 | 4096 |

Experiment A accepts unambiguous arithmetic answers and flags ambiguous visible answers for review. Native thinking and inline reasoning are recorded separately. An absent trace does not establish that thinking computation was disabled. The endpoint payloads use either one user message or one generate prompt. [Ollama chat API](https://docs.ollama.com/api/chat) · [Ollama generate API](https://docs.ollama.com/api/generate)

For Experiment B, review the saved visible answer using the three criteria in `practical-review.json`. Score each satisfied criterion one point and record the total out of three. Code remains inert text. B uses a different context and generation budget for usability validation, so treat its answer and timing separately from Chapter 03.4 results.

Keep the new run private. Review prompts, generated text, reasoning and machine metadata before sharing any derivative.
