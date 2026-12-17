# Architecture Decision Records

This file records current project-level decisions. Individual records can later move into docs/decisions/ as they grow.

## ADR-001: Standalone Windows-first desktop application

**Status:** Accepted

Model Forge is an independent desktop product, not a feature inside Orion, Survivor or another application. PySide6 is the initial UI framework. The first compatibility target is Windows with NVIDIA CUDA.

**Reason:** The project needs a focused workflow for dataset preparation, training, evaluation and export, and should remain independently usable.

## ADR-002: Two training paths

**Status:** Accepted

Provide a readable native PyTorch scratch-training path and adapter-based integrations for mature pretrained-model training stacks.

**Reason:** Scratch training is valuable for understanding and experimentation, while practical assistant quality on modest hardware depends on pretrained models and established optimised backends.

## ADR-003: Unsloth is optional and first-class

**Status:** Accepted

Integrate Unsloth as a dedicated backend and familiar workflow, but do not make it a mandatory dependency or duplicate its kernel optimisations.

**Reason:** It is already familiar to the user and can offer significant optimisation on supported hardware. Its platform/device requirements must be checked at runtime.

## ADR-004: Single-GPU jobs first

**Status:** Accepted

Each training job targets one explicitly selected GPU. No VRAM pooling and no automatic multi-GPU training in the initial release.

**Reason:** The initial system combines GPUs with different generations and memory capacities. Single-device correctness is more valuable than premature distributed complexity.

## ADR-005: Hugging Face-style canonical model artifacts

**Status:** Accepted with architecture qualification

Use standard Hugging Face conventions as the canonical interchange format where the architecture is supported. Keep adapters separate from base models. GGUF is a deployment conversion, not the canonical training format.

**Reason:** This gives the widest interoperability with training, model-card and conversion tooling.

## ADR-006: Tool execution is brokered

**Status:** Accepted

The model can propose structured tool calls, but a separate broker validates and authorises every execution.

**Reason:** Model output is untrusted input. Training a model to call tools must not grant it unrestricted system access.

## ADR-007: Dataset provenance is mandatory

**Status:** Accepted

Record source, revision, license metadata, transformations, split configuration and hashes for each dataset version.

**Reason:** Reproducibility, data quality and responsible use require traceability.

## ADR-008: No large artifacts in Git

**Status:** Accepted

Model weights, datasets, caches and checkpoints live outside the source repository. Git stores source, documentation, tests and small examples only.

**Reason:** Large generated artifacts make source control unwieldy and are better managed through explicit workspace and registry paths.

## ADR-009: No dependency pins before compatibility testing

**Status:** Accepted

Do not select a full package lock from assumptions. Verify Python, PyTorch, CUDA, Unsloth, quantisation and Windows compatibility as a matrix, then pin known-good combinations.

**Reason:** GPU training dependencies are tightly coupled and unnecessary installs are costly to troubleshoot.

## ADR-010: Small scratch models are demonstrators

**Status:** Accepted

The first scratch model is a small proof of pipeline, not a claim of production assistant quality.

**Reason:** Training a useful general assistant from random initialisation requires far more data and compute than the initial workstation can provide.

## ADR-013: MIT repository license

**Status:** Accepted

The Model Forge repository is licensed under MIT, as declared by `LICENSE` and `pyproject.toml`.

**Reason:** Keep the source repository's redistribution terms explicit and consistent with package metadata.

## Open decisions

- Exact first pretrained base model and immutable revision.
- Initial Python version and backend environment layout.
- First supported QLoRA quantisation backend on Windows.
- Exact export support matrix for the selected model architecture.
- Whether to include a bundled local inference runtime or rely on external Ollama installation.


## ADR-011: First assistant benchmark candidate

**Status:** Provisional

Qwen3-0.6B-Instruct is the first assistant benchmark candidate. SmolLM2-360M-Instruct is the lightweight comparison. Neither is declared the final production base until local evaluation verifies instruction following, tool-call reliability, memory use, speed, and export compatibility.

**Reason:** The Qwen3-0.6B model card documents instruction and agent/tool capabilities and reports Apache-2.0 licensing. The SmolLM2 card specifically associates function-calling support with its 1.7B model, so its 360M model is better treated as a lightweight comparison.

## ADR-012: Windows QLoRA evaluation target

**Status:** Accepted for validation, not yet declared stable

Evaluate bitsandbytes NF4/FP4 and 8-bit optimizer support on the GTX 1660 using an isolated environment. Do not target the GTX 980 for this backend because current documented Windows CUDA builds target sm60 and above, while the GTX 980 is sm52.

**Reason:** Current upstream Windows build guidance includes CUDA 12.4-12.6 targets that cover sm75. Exact package/runtime compatibility still needs an end-to-end smoke test.


## ADR-014: TRL and PEFT as the canonical SFT path

**Status:** Accepted

Use TRL `SFTTrainer` with PEFT LoRA as the default supervised fine-tuning implementation. Keep Transformers, TRL, PEFT and Accelerate behind a lazy-loaded backend adapter. Unsloth is an optional accelerated backend that Model Forge detects and delegates to when compatible. QLoRA through bitsandbytes is a separately gated capability, not a guaranteed Windows feature.

**Reason:** TRL already handles standard and conversational SFT formats, model chat templates, evaluation datasets, checkpointing and PEFT adapter training. Reimplementing these systems would create unnecessary maintenance and compatibility risk. Hardware and runtime support varies, so backend selection must be evidence-based.

**Consequences:**
- Base model and adapter are separate artifacts with independent lineage.
- Hub base models require a recorded immutable revision; local bases require a reproducible fingerprint.
- Train and validation splits may be passed to the trainer; the test split is reserved for evaluation.
- QLoRA and Unsloth availability are runtime-probed. The GTX 1660 meets documented compute-capability thresholds; the GTX 980 does not.
- Full fine-tuning remains disabled until a measured resource preflight demonstrates it is viable.
- Dependency versions are not frozen until a clean Windows environment passes import, load, forward/backward, short SFT, save and reload tests.
