# Project plan

Build a reproducible local inference lab that connects hardware measurements to real software design decisions. The objectives are to understand deployment limits, build reusable benchmarks, evaluate model quality, and demonstrate backend engineering, performance analysis and data visualization through applications and English case studies.

## Completed scope

Chapters 01–07 are closed. The recorded workstation had 16 GB VRAM and 32 GB physical RAM. The project covered local inference, controlled benchmarks, model comparison, a gateway, a retrieval assistant, a bounded coding agent and final evidence consolidation. Cloud routing, production hosting and autonomous patch application are outside scope.

See [docs/final/README.md](docs/final/README.md) for chapter evidence and [README.md](README.md) for setup. Chapter 07 consolidated the results and documented an optional demonstration. Completion does not establish that the demonstration was run.

## Chapter 05.5 evaluation outcome

The five paired questions used the same qwen3.5:9b Q4_K_M policy and alternating condition order. The operator-approved scores use the predefined rubric in applications/codebase-assistant/evaluation-review.txt. Each dimension has a maximum of ten points per condition.

| Condition | Correctness | Specificity | Completeness | Total |
|---|---:|---:|---:|---:|
| Baseline | 5 | 3 | 4 | 12/30 |
| RAG | 4 | 4 | 2 | 10/30 |

RAG earned five of six points each on Q1 and Q4, with omissions in both answers. On Q2, Q3 and Q5 the supplied excerpts lacked the requested behavior. RAG acknowledged those gaps and earned zero substantive points on each. These were abstentions. The baseline received partial credit for general guidance and made errors about excessive output budgets and HTTP status changes during streaming. General guidance does not verify repository behavior.

All four recognized citations fell within supplied ranges. Only two directly established gateway behavior. Q1 cited the implementation and an example question. Q3 cited packaging commands instead of the nearby description of recorded checks. Q4 cited documentation that supported its before-and-after distinction.

This small comparison has one response per condition per question. Instructions differ between modes, and the bounded prompt can omit relevant code. The two-point gap does not establish general superiority or isolate the effect of retrieval. Latency is descriptive only.

## Remaining limitations

The host memory guard interrupted long-input testing. The operator confirmed the proposed pricing edit was applied. The syntax check did not independently establish functional correctness. The project provides limited application controls without a comprehensive OS sandbox.
