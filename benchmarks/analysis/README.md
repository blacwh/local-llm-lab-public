# Chapter 02.5 offline hardware bottleneck analysis

Run from the repository root with Python 3.10+:

```bash
python3 benchmarks/scripts/analyze_chapter02.py --output-dir scratch/ch02-replay
```

The command reads eleven pinned run directories under benchmarks/results/ and by default writes to benchmarks/analysis/chapter02/. The example uses a separate directory. Python 3.10.12 reproduced all 11 saved files byte for byte. Python 3.12.13 showed small floating-point differences in group-statistics.csv and models.json. Use `--output-dir` to replay into a separate directory. The scripts use the standard library and require neither an Ollama service nor a GPU. Analysis files can be regenerated from the saved evidence. The command returns a nonzero exit status if an integrity check or an exact-source model fit fails.

## Source cohorts and eligibility

`integrity.json` records each source run ID and directory, expected and observed counts, source status, lifecycle checks, missing values and integrity results. Its request IDs join to `requests.csv` via `run_id` and `request_id`. Legacy requests without IDs use their stream filename stems. The analyzer checks expected experiments, settings, source counts, source model digest and quantization, runtime residency and placement, raw response text, final objects, and native-duration conversions. The allocated-context fit also requires verified preparation and cleanup and recomputes the VRAM delta from saved snapshots.

The three model fitting sources are the formal runs below. Use the individual observations, including repeated trials.

| Fit | Source directory | Observations |
| --- | --- | ---: |
| Prefill versus actual input tokens | benchmarks/results/20261226T142021+0900-7dx19130/ | 25 |
| Decode versus actual output tokens | benchmarks/results/20261226T142212+0900-rvpnjlkg/ | 25 |
| Incremental device-wide VRAM versus configured context capacity | benchmarks/results/20261226T150302+0900-j8kddhna/ | 15 |

Warm-up, cold-load, pilot, contaminated, validation-failed and supplemental rows remain available with separate classifications and statistics. Cold/warm cache reuse is part of the experiment design and is reported through actual cached-token counts. For the long-context formal run, balance means one eligible observation at each of six levels per block. Only blocks 1 and 2 in benchmarks/results/20261226T152837+0900-mmy_ewl5/ contribute the 12 primary observations. The third-block request `3-8192` retains its timing, stream and telemetry with `validation_failed`. Its post-request available RAM was about 3979.66 MiB, below the 4096 MiB guard. The run records the later cleanup outcome separately.

The six Experiment C observations in benchmarks/results/20261226T155147+0900-k53jj5f_/ are supplemental. The operator increased the configured WSL memory limit from 16 GB to 20 GB and restarted WSL between experiments. The restart also changed runtime, process and cache state, so the comparison cannot isolate the effect of the memory limit. System-level RAM and swap snapshots and device telemetry are available. The reviewed Experiment C artifacts contain no process-level RSS or PSS measurements, so the cause of memory accumulation remains unresolved.

The reviewed slow 16K observation in benchmarks/results/20261226T152331+0900-ux_axkar/ remains a pilot observation. Request `1-16384` reported 11.224217 s prefill at 16,391 actual input tokens. Its 47 saved telemetry rows are exported for investigation. The data do not establish the cause of the outlier.

## Formulas and interpretation

- Group statistics use finite values within each `dataset`, `kind`, `level` and `sample_class`. Sample standard deviation uses the (n-1) denominator. The coefficient of variation is sample standard deviation divided by a positive mean. Missing or undefined results are blank in CSV and null in JSON.
- OLS estimates an intercept and slope. R² for the simple regression with an intercept is the squared Pearson correlation. The analyses use seconds and actual token counts for latency, and MiB and configured context tokens for allocation. TTFC, endpoint latency, and server load, prefill and decode durations have different timing boundaries and should not be stacked as if they were independent.
- Long-context residuals use the immutable Chapter 02.3 predictor `0.07465285 + 0.00032124029 * actual_input_tokens` in seconds. Signed residual is observed minus predicted. Relative signed deviation divides by the positive prediction. Relative absolute error divides absolute residual by positive observed duration. Values above 3271 actual input tokens are extrapolation tests. The original fit used context capacity 4096 and the long-context runs used 32768, so differences cannot be attributed solely to input length.
- MSI specifies 28 Gbps GDDR7, a 128-bit memory bus and 180 W nominal power for the reference RTX 5060 Ti 16GB. The bandwidth calculation is `28 × 128 / 8 = 448 GB/s` using decimal GB. Dividing 448 billion bytes per second by the observed 5,629,109,120-byte primary GGUF gives a simplified 79.59 tokens/s weight-streaming proxy, with the separate multimodal projector excluded. The formal output sweep measured a median 60.46 decode tokens/s. The proxy assumes one GGUF-sized weight read per token and does not establish a strict bound, achieved bandwidth, or the bottleneck. GB is (10^9) bytes, GiB is (2^{30}) bytes, and MiB is (2^{20}) bytes. The file observation is recorded in docs/environment/model-inspection-2026-12-25.txt. [MSI graphics card specifications](https://www.msi.com/Graphics-Card/GeForce-RTX-5060-Ti-16G-GAMING-OC/Specification)
- GPU memory utilization is the driver-reported utilization signal. Empirical Roofline positions require operation counts and memory-traffic measurements, which were not collected. Device-wide VRAM includes allocations beyond the model, and sampled maxima can miss shorter peaks. [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- Energy is estimated from adjacent valid GPU power samples using `(P_left + P_right) / 2 × elapsed_seconds`. Use the saved wall-clock sample timestamps within request start plus monotonic client duration. The estimate omits unsampled boundaries and does not bridge explicit missing power readings. Coverage is the sum of integrated intervals divided by client request duration. A valid pair is required to report energy. Request energy per token divides sampled-window joules by all actual output tokens, so it includes sampled activity outside decode. Cold-load and warm-up requests retain their own rows. GPU power telemetry does not measure whole-system electricity.

## Generated files

All files below are under benchmarks/analysis/chapter02/.

| File | Grain and use |
| --- | --- |
| requests.csv | One row per saved request. Includes cold/warm timings, input/output scaling data, allocation and headroom, eligibility, and the original stream filename. |
| group-statistics.csv | One row per group and metric with count, missing count, median, mean, sample standard deviation, range and coefficient of variation. |
| integrity.json | Source manifest, run and lifecycle results, integrity checks, balanced blocks, and missing-value counts. |
| models.json | The three OLS fits, measured ranges, source request IDs, and the fixed prediction baseline. |
| prefill-residuals.csv | One row per long-context calibration or measured request, with both prediction error denominators and classification. |
| hardware.json | Reference specifications, weight-size conversions, the weight-streaming proxy and the observed decode comparison. |
| host-memory.csv | One row per available request-edge or lifecycle host snapshot for Experiment B formal and Experiment C, keyed by run, phase and timestamp. |
| gpu-telemetry.csv | One row per device sample or failed telemetry observation, with the original request ID and timestamp. |
| request-energy.csv | One row per request with source sample count, valid in-window power count, coverage, estimated joules and joules per output token when valid. |
| anomalous-16k.json | Original pilot timing and provenance for the reviewed slow 16K request. |
| anomalous-16k-telemetry.csv | Its device telemetry, including utilization, clocks and power where available. |
