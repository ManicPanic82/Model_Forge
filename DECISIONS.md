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

## Open decisions

- Exact first pretrained base model and immutable revision.
- Initial Python version and backend environment layout.
- License for the Model Forge repository itself.
- First supported QLoRA quantisation backend on Windows.
- Exact export support matrix for the selected model architecture.
- Whether to include a bundled local inference runtime or rely on external Ollama installation.
