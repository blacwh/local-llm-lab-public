# Editorial and visual guidelines

Write in English for software, backend and cloud engineers and AI enthusiasts with basic programming and machine learning knowledge. Assume readers may be deploying a local model for the first time.

Perform the chapter experiments before writing the article. Build an objective engineering case study around the question, procedure, observations and limitations. Explain how and why each operation was performed. Define specialized terms on first use and use LaTeX where formulas clarify the analysis. Avoid marketing language, unsupported claims and unnecessary analogies. Never present a hypothetical outcome as a completed experiment.

## Choosing evidence

Use authentic screenshots when they capture evidence a text transcript would lose. Use copyable code blocks for ordinary terminal output. Give screenshots descriptive filenames, redact personal or sensitive details and supply informative captions and accessibility alt text.

Use architecture diagrams for component boundaries and tool or routing workflows. Use data-driven charts for VRAM allocation, context scaling and model comparisons. Interactive visualizations or educational widgets can explain prefill, decode, token generation, numerical precision and agent traces. Include reproducible code where it helps readers check the explanation. Each visual should answer a specific technical question. Video recording is outside scope.

Use actual run data for performance claims. Label theoretical and illustrative visuals explicitly. Preserve units, sample sizes, conditions and limitations. Use consistent scales for comparisons and distinguish load time, prefill, decode and end-to-end latency where appropriate.

## Chapter handoff

1. **Blog Markdown** contains the complete English case study with technical explanations, relevant formulas, verified results, references and named insertion points for visuals and interactive components.
2. **Visual asset manifest** lists asset IDs, required screenshots, diagram and chart specifications, source data, filenames, captions, alt text and intended placement.
3. **Codex integration prompt** directs integration into the separately maintained portfolio website. Specify screenshot and figure placement, chart and widget behavior, reuse of existing components and architecture, responsive layouts and accessible alternatives. Preserve verified text, values and conditions during integration.

Keep the handoff under docs/chapters. Website and frontend initialization belong outside this repository.
