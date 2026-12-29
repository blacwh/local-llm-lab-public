# docs/environment

These are dated observations from one workstation. The runtime transcript is a sanitized version excerpt. The model inspection records retain third-party attribution, including the Apache notices for Qwen and the DeepSeek MIT notice. The full recorded DeepSeek license is retained in benchmarks/results/20261228T124026+0900-al3skr8c/model-show.json. These terms describe model materials and do not license this project. No weights are included.

## WSL2 memory configuration transition

The operator reports creating `%USERPROFILE%\.wslconfig`, restarting WSL with `wsl --shutdown`, and confirming that the new configuration was active before Chapter 02.4 Experiment C.

| Environment | Configured WSL memory limit | Configured WSL swap |
|---|---:|---:|
| A, previous | 16 GB | 4 GB |
| B, supplemental | 20 GB | 4 GB |

The settings above are operator-reported limits. New runs separately record the actual `MemTotal` and `SwapTotal` observed in `/proc/meminfo` in MiB as `total_ram_mib` and `total_swap_mib`. Context experiments also capture these fields in resource snapshots. The minimum available RAM guard remains 4096 MiB and uses `MemAvailable`.

The WSL restart also changed runtime, process and cache state. Experiment C is a supplemental diagnostic in Environment B. Keep its results separate from the original Experiment B formal sweep in Environment A. Differences between the runs cannot isolate the effect of the memory-limit change.
