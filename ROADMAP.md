# Model Forge Roadmap

This roadmap is the project delivery contract. A phase is complete only when its acceptance criteria are met and tested. Phase numbers describe dependency order, not promises of calendar dates.

## Phase 0: Research and architecture

**Status: documentation baseline**

- [x] Define product scope and development principles.
- [x] Define Windows-first, small-GPU strategy.
- [x] Define scratch, continued-pretraining and fine-tuning tracks.
- [x] Define dataset, tool-use, evaluation and export architecture.
- [x] Record risks and architecture decisions.
- [ ] Verify exact model candidates, licenses, model cards and export support before choosing the first production base.
- [ ] Verify the actual installed Python/CUDA/PyTorch environment before selecting dependency pins.

**Exit criteria:** decisions and assumptions are documented; unresolved items are explicitly listed rather than silently treated as facts.

## Phase 1: Application foundation

- Establish package layout, configuration, logging and typed domain models.
- [x] Build the initial PySide6 desktop shell with workflow navigation.
- [ ] Refine the guided workflow and visual design.
- Add SQLite metadata storage and migrations.
- [x] Add background job infrastructure with cancellation, progress and structured lifecycle events.
- Add settings for model, dataset, cache, output and temporary directories.
- Add dependency preflight and diagnostic report.

**Acceptance:** app launches on the target Windows environment; UI remains responsive during a simulated job; settings persist; logs identify failures clearly; unit tests pass.

## Phase 2: Hardware and runtime detection

**Progress:** initial dependency-light discovery and a background diagnostics view are implemented. Full backend capability probes and resource estimates remain open.

- Detect CPU, RAM, GPU devices, VRAM and driver/runtime information.
- Detect PyTorch CUDA availability and per-device compute capability.
- Probe optional training backends independently.
- Estimate memory requirements and warn about unsafe configurations.
- Distinguish supported, experimental and unsupported device/backend combinations.

**Acceptance:** detection report is accurate on the GTX 1660 and GTX 980 system; no claim of pooled VRAM; failed optional probes do not prevent the application from opening.

## Phase 3: Dataset Studio

**Progress:** local file inspection/import, streaming Hub ingestion, canonical conversation normalisation, exact deduplication and deterministic train/validation/test splitting are implemented. Semantic near-duplicate detection, quality scoring and configurable filtering remain open.

- [x] Import Hugging Face datasets by repository, configuration and split using streaming.
- [x] Import local JSONL, JSON, CSV and TXT files into a canonical JSONL copy.
- [x] Support Parquet through the optional Datasets dependency.
- [x] Record source path, format, import timestamp, row count and SHA-256 provenance manifest.
- [x] Preview samples and identify schemas.
- [x] Normalise common text, instruction/response and conversational records into canonical messages.
- [x] Preserve tool-call messages and tool responses during normalisation.
- [x] Remove exact canonical duplicates before splitting.
- [x] Create deterministic train/validation/test splits with seed and per-split hashes.
- [x] Report malformed or unsupported rows in a separate invalid-record file.
- [ ] Add semantic near-duplicate detection, quality scoring and configurable filtering.

**Acceptance:** imported data can be inspected, transformed, split and reopened reproducibly; invalid rows are reported; original source data is not silently overwritten.

## Phase 4: Architecture Studio and tokenizer pipeline

**Progress:** validated decoder configuration, GQA/RoPE/RMSNorm/SwiGLU constraints, parameter counting, transparent static memory estimates, JSON config persistence and optional byte-level BPE tokenizer training are implemented. Tokenizer manifest integration is implemented and hash-verified; Transformers round-trip validation remains open.

- [x] Define a constrained decoder-only Transformer configuration.
- [x] Implement byte-level BPE tokenizer training and special-token management.
- [x] Save tokenizer.json, Transformers-compatible tokenizer metadata and a SHA-256 manifest.
- [x] Connect tokenizer manifest to model configuration and synchronise actual vocabulary size.
- [ ] Validate tokenizer round-trip through Transformers.
- [x] Provide parameter-count, context-length and approximate memory estimates.
- [x] Validate model configuration before allocating GPU memory.
- [x] Save architecture configuration as JSON.

**Acceptance:** configuration validation catches incompatible dimensions and invalid settings; tokenizer can be saved, loaded and round-tripped.

## Phase 5: Scratch Training Engine

**Progress:** the PyTorch decoder, resumable training loop, streaming token preparation and a first Training Studio are implemented. Tokenizer manifests are hash-verified and can synchronise model vocabulary size. Token streams are stored as int32 files and memory-mapped for training. Tokenizer SHA-256 fingerprints are bound into architecture configs and checked before training. Training Studio supports training/validation streams, CUDA/CPU/automatic device choice, cancellation and checkpoint resume. The Live Timeline is implemented. Hardware-aware FP16/BF16 policy helpers, opt-in FP16 autocast with GradScaler, and decoder activation checkpointing are now integrated into scratch training. GPU utilisation polling and a first GTX 1660 FP32/FP16 baseline are implemented; the expanded target-GPU workload matrix and deeper operator profiling remain open.

- [x] Implement a small, readable PyTorch decoder-only model.
- [x] Implement causal next-token forward and loss calculation.
- [x] Add deterministic token-window batches and gradient accumulation.
- [x] Add gradient clipping, validation loss and metric recording.
- [x] Add hardware-gated FP16/BF16 selection, FP16 gradient scaling, and opt-in decoder activation checkpointing.
- [x] Add atomic checkpoint save/resume with optimizer and RNG state.
- [x] Add a CPU smoke-training and checkpoint-resume test suite.
- [x] Add a repeatable precision/activation-checkpointing workload-matrix benchmark harness with resumable JSON results and OOM/unsupported-case recording.
- [x] Capture an initial GTX 1660 FP32/FP16 baseline (9.26M parameters, batch 2, sequence 128); FP16 was approximately 7.2% slower with negligible peak-allocation reduction in this small workload.
- [x] Run expanded 9M/25M/50M workload matrices on the target GTX 1660, including 4096-token confirmation runs.
- [x] Add an evidence-based Training Advisor that selects the fastest exact-match measured configuration subject to a live VRAM safety reserve.
- [x] Add a disposable forward/backward/optimizer preflight before scratch training (enabled by default), with measured peak-memory reporting and actionable OOM guidance.
- [ ] Expand advisor evidence across more model shapes, contexts and GPU devices; validate recommendations against longer real-dataset training runs.
- [x] Connect scratch training to Training Studio.
- [x] Connect live training metrics and job events to Live Timeline.
- [x] Guide artifact hand-off from prepared dataset through tokenizer, architecture and both training/validation token streams; require explicit user action to start training.
- [x] Add per-step throughput, elapsed time, ETA, gradient norm and CUDA allocated/peak-memory telemetry to the Live Timeline. GPU utilisation polling is implemented. A benchmark-history reader and Training Advisor distinguish measured configurations from static estimates; scratch runs now perform a disposable runtime preflight by default. Deeper operator profiling remains open.

**Acceptance:** deterministic smoke test overfits a tiny dataset; loss and checkpoints are recorded; interrupted training resumes; CPU test path works; GPU test is optional and hardware-gated.

## Phase 6: Fine-tuning Studio

**Progress:** The Fine-Tuning Studio UI and isolated TRL/PEFT execution path are implemented. The first backend supports text-only conversational SFT with LoRA, a gated bitsandbytes QLoRA path, and an optional Unsloth adapter. Runs pin Hub revisions, fingerprint local base weights, hash train/validation data, record environment and hardware metadata, save adapters separately from the base model, support cancellation, and include a conservative VRAM planning estimate. Tests exercise the execution path with mocked backend modules. A real supported-Windows-GPU smoke run has not yet been completed.

- [x] Integrate Transformers, PEFT and TRL through an isolated backend adapter.
- [x] Support text-only supervised fine-tuning and LoRA.
- [x] Implement a capability-gated QLoRA path; Windows bitsandbytes compatibility still requires a real end-to-end smoke test.
- [ ] Add full fine-tuning only when resource estimates and tested hardware support show it is viable.
- [x] Integrate Unsloth as an optional backend adapter; real runtime compatibility remains to be demonstrated.
- [x] Provide dataset, base-model, GPU, training, adapter and output controls.
- [x] Keep base model and adapter lineage separate, with hashes and run manifests.
- [ ] Add a verified model-load/adapter-reload integration test on a supported GPU.
- [ ] Validate target-module compatibility across the initial supported model families.

**Acceptance remains open:** a small supported base must complete a real short SFT run on a supported Windows GPU; the saved adapter must reload and produce a valid inference result; backend and versions must be recorded; unsupported hardware must be rejected before launch.

## Phase 7: Instruction and tool-use training

**Progress:** The canonical dataset normalizer now preserves tool schemas separately from metadata and includes them in duplicate fingerprints. Tokenizer training includes tool-call and tool-schema text. The SFT path preserves the `tools` column and validates call IDs, tool names, tool responses and schema availability. A registered-tool allowlist, bounded JSON Schema subset validator, normalized function-call parser, per-tool permissions, optional approval gates, cancellation, timeouts, output limits, secret redaction and JSONL audit records are implemented. A bounded conversation loop routes every call through the broker, and an optional Ollama adapter speaks the local `/api/chat` protocol. Mocked tests cover the loop and adapter; real local Ollama and GPU end-to-end smoke tests remain open. There are no bundled shell, filesystem or network tools.

- [x] Define the canonical conversational dataset format and preserve tool schemas.
- [x] Include tool calls and tool schemas in tokenizer training.
- [x] Preserve assistant tool-call messages, call IDs, tool responses and schemas through SFT validation.
- [x] Implement a bounded parser for normalized function-call envelopes.
- [x] Build a separate safe tool runtime broker with schema validation, permissions, approval, cancellation and audit.
- [x] Connect the broker to a bounded inference conversation loop.
- [x] Add an optional local Ollama generation adapter.
- [ ] Add a real local Ollama integration smoke test with a tool-capable model.
- [ ] Add a small, safe initial set of read-only tool adapters and their UI permission controls.
- [ ] Add tool-use evaluation sets and regression tests.

**Acceptance remains open:** a model must be trained and evaluated on a controlled tool-use task; model output alone must never directly execute a tool; the broker must validate schemas and permissions before any adapter runs.

## Phase 8: Evaluation Laboratory

**Progress:** A first reproducible evaluation runner and desktop page are implemented. It loads bounded JSONL suites, hashes the exact source dataset, runs against a local Ollama model, records per-case predictions, aggregates text/JSON/tool-call metrics by category, captures generation/runtime settings, and writes an atomic report. Evaluation tool calls are scored but never executed. Held-out loss/perplexity, human review, model-to-model comparisons, contamination analysis and registry-linked release gates remain open.

- [x] Load and validate bounded held-out JSONL evaluation suites with duplicate-ID, malformed-record and line-size checks.
- [x] Record source dataset SHA-256 and immutable per-run configuration.
- [x] Add normalized text exact-match, token F1 and ROUGE-L metrics.
- [x] Add JSON validity and structural exact-match checks.
- [x] Add tool selection, argument exact-match, schema-availability and bounded JSON Schema argument-validity metrics without executing calls.
- [x] Save per-case predictions and aggregate reports with runtime metadata.
- [x] Provide a background-job Evaluation Lab UI with cancellation and progress.
- [ ] Evaluate held-out loss and perplexity where meaningful.
- [ ] Add human review, task-specific rubrics and regression dashboards.
- [ ] Compare base, adapter and merged model results using identical suites.
- [ ] Add contamination/leakage analysis and release-quality gates.

**Acceptance:** each registered release has a reproducible evaluation report; comparisons use the same test suite and disclose configuration.

## Phase 9: Model Registry and export

**Progress:** A local SQLite registry now records artifact hashes, metadata, parent lineage and completed evaluation references. The Registry UI supports background hashing, browsing and lineage inspection. The Export Centre creates an atomic, portable Model Forge native checkpoint bundle containing the resumable training state, validated architecture config, exact hash-verified tokenizer, file checksums and a limitations-aware model card. A native `forge_decoder_v1` inference service now verifies bundle integrity, loads checkpoints with PyTorch weights-only deserialisation, and supports CPU/CUDA greedy and sampled generation. A Windows CPU integration job covers the loader and generation path. The Inference Studio now provides background bundle loading and generation controls with live response updates and cancellation. KV-cache optimisation, Hugging Face model-class support, GGUF conversion, quantisation and Ollama deployment remain open.

- [x] Add a versioned SQLite artifact/evaluation registry with parent lineage and integrity hashes.
- [x] Add a Registry UI for background artifact registration, lineage inspection and completed evaluation history.
- [x] Package a native training checkpoint with matching config and tokenizer plus SHA-256 manifest; omit absolute local paths from portable metadata and support cancellable copies/hashing.
- [ ] Record source dataset hashes, source model revision, training configuration, software versions and hardware as first-class lineage fields for every artifact.
- [x] Load native Forge bundles for CPU/CUDA text generation with strict architecture checks, full bundle SHA-256 verification and weights-only checkpoint loading.
- [x] Add a dedicated inference UI with prompt input, generation controls, background execution, live response updates and cancellation.
- [ ] Export verified supported architectures as Hugging Face-style model directories.\n- [ ] Convert supported architectures to GGUF using llama.cpp tooling.
- [ ] Quantise selected GGUF variants.
- [ ] Generate Ollama Modelfiles and import instructions.
- [ ] Run post-export smoke tests and target-runtime validation.

**Acceptance:** exported artifact can be loaded by its intended runtime; unsupported architectures fail with actionable explanation; lineage and evaluation report travel with the artifact.

## Phase 10: Advanced model development

- Continued pretraining workflows.
- Preference optimisation such as DPO when justified by data and evaluation.
- Distillation experiments.
- Advanced optimisers and scheduler experiments.
- Ablation studies, hyperparameter sweeps and experiment comparison.
- Better multi-GPU scheduling only after single-GPU reliability.

**Acceptance:** each advanced method is a separately tested capability with reproducible experiment metadata.

## Phase 11: Autonomous Model Laboratory

- Recommend model/data/configuration choices from hardware and task constraints.
- Identify weak evaluation categories and suggest targeted experiments.
- Queue controlled experiments with user-defined budgets.
- Compare checkpoints and detect regressions.
- Recommend a candidate release with evidence.
- Require approval for costly, destructive or externally consequential actions.

**Acceptance:** recommendations are evidence-backed; experiments have limits and can be stopped; no automatic promotion without configured release policy.

## First demonstrator: Forge-001

Forge-001 is a small randomly initialised decoder-only model used to prove the scratch-training pipeline. Target scale is approximately 10M parameters, adjusted after configuration and memory tests. It is not intended to be a competitive general-purpose assistant.

Deliverables:
- tokenizer and model configuration;
- tiny documented training corpus;
- reproducible training command and UI flow;
- training/validation curves;
- checkpoint resume test;
- model card explaining limitations.

## First useful assistant: Forge-Assistant-001

This is a separate track built from a verified small pretrained base. The exact base is selected only after checking license, revision, tokenizer/chat template, tool-use conventions, Windows backend compatibility and memory measurements.

Deliverables:
- curated instruction dataset;
- LoRA/QLoRA fine-tune;
- tool-use examples and broker integration;
- held-out evaluations;
- Hugging Face export;
- GGUF/Ollama export only if architecture support is confirmed.

## Release discipline

A milestone is not complete because a screen exists or a training loop starts. It must have tests, clear failure handling, reproducible metadata and evidence that the resulting artifact works.
