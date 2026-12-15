# Architecture

## Architectural goals

Model Forge is a local-first desktop application with separable UI, orchestration, training backends and model artifacts. The GUI must never own the training loop. Long-running work belongs in cancellable workers or subprocesses with structured progress events.

## Proposed stack

| Area | Choice | Reason |
|---|---|---|
| Desktop UI | PySide6 | Native-feeling Windows desktop application |
| Core language | Python | PyTorch and model ecosystem |
| Tensor engine | PyTorch | Scratch model and broad training ecosystem |
| Model interoperability | Hugging Face Transformers conventions | Configurations, tokenizers, weights and ecosystem compatibility |
| Dataset access | Hugging Face Datasets | Hub and local dataset ingestion |
| Fine-tuning | TRL + PEFT | SFT and parameter-efficient adaptation |
| Optimised fine-tuning | Unsloth optional backend | Familiar workflow and optimised kernels where supported |
| Metadata | SQLite | Local registry, jobs and experiment metadata |
| Artifact weights | Safetensors where supported | Safer, interoperable tensor storage |
| Export conversion | llama.cpp tools | GGUF conversion and quantisation |
| Local serving target | Ollama | Familiar local model runtime |
| Tests | pytest | Unit, integration and hardware-gated suites |

These are architectural choices, not permission to install every package into one Python environment. Optional backends must be isolated and preflighted.

## Layer boundaries

### Presentation
PySide6 views, view models/controllers, navigation, charts, notifications and settings. Presentation consumes domain events and requests jobs. It does not import training internals.

### Application orchestration
Use cases such as create project, import dataset, validate run, start/stop training, evaluate, register and export. Orchestration validates inputs and manages job lifecycle.

### Domain
Typed entities and contracts: ModelSpec, DatasetManifest, TrainingConfig, TrainingRun, Checkpoint, EvaluationReport, ModelArtifact, ExportTarget, HardwareProfile and ToolSchema.

### Infrastructure
SQLite repositories, filesystem storage, process management, logging, configuration, cache management and backend adapters.

### Backend adapters
Independent adapters for scratch PyTorch, Transformers Trainer/TRL, PEFT, Unsloth, tokenizer training, llama.cpp and Ollama. Backend-specific objects must not leak into the UI or core domain.

## Proposed package layout

```text
Model_Forge/
├── README.md
├── ROADMAP.md
├── ARCHITECTURE.md
├── RESEARCH.md
├── HARDWARE.md
├── MODEL_STRATEGY.md
├── DATASET_STRATEGY.md
├── TOOL_USE.md
├── EXPORT_STRATEGY.md
├── TESTING_STRATEGY.md
├── DECISIONS.md
├── docs/
│   ├── user-guide/
│   ├── decisions/
│   └── research/
├── src/model_forge/
│   ├── app/
│   ├── core/
│   ├── domain/
│   ├── hardware/
│   ├── architectures/
│   ├── tokenizers/
│   ├── datasets/
│   ├── training/
│   │   ├── scratch/
│   │   ├── pretraining/
│   │   ├── finetuning/
│   │   ├── unsloth/
│   │   └── optimization/
│   ├── tools/
│   ├── evaluation/
│   ├── models/
│   ├── exporters/
│   ├── registry/
│   └── monitoring/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── hardware/
│   ├── training/
│   └── export/
├── scripts/
├── configs/
└── examples/
```

The final package layout may evolve, but the layer boundaries should remain.

## Job execution

A job is a durable state machine: queued, validating, preparing, running, stopping, completed, failed or cancelled. State transitions are persisted. Each job emits timestamped structured events, metrics and resource samples.

The UI subscribes to events and can reconnect after restart. A worker process owns the model and GPU context. This protects the GUI from crashes and allows clean cancellation and log capture.

## Storage boundaries

- Repository: source code, tests, documentation and small configuration examples.
- Workspace: user projects and manifests.
- Dataset cache: downloaded source data and transformed dataset versions.
- Model cache: downloaded base models and tokenizer files.
- Run directory: logs, metrics, checkpoints and configuration snapshots.
- Registry: artifact metadata and paths, not duplicated tensor payloads.
- Export directory: packaged deliverables.

Large weights, datasets, caches and checkpoints must never be committed to Git.

## Configuration and reproducibility

Every run captures:
- model identifier and immutable revision/hash where available;
- tokenizer identity and revision;
- dataset source, split, content hash and transformations;
- full training configuration and random seeds;
- Python, PyTorch, CUDA and backend versions;
- hardware profile and selected device;
- code version and timestamp;
- checkpoint and evaluation references.

Secrets and access tokens must not be written to manifests or logs.

## Dependency policy

Keep a minimal core install. Training, Unsloth, quantisation, export and optional inference dependencies are feature groups or isolated environments. Startup must explain missing optional capabilities without crashing. Version pins are chosen only after a clean Windows compatibility matrix is tested.

## UI structure

- Dashboard
- Model Studio
- Dataset Studio
- Training Studio
- Live Optimisation Timeline
- Evaluation Lab
- Model Registry
- Export Centre
- Settings and Diagnostics

The default flow is simple. Advanced settings are progressively disclosed. The Live Optimisation Timeline should show training phases, loss/learning-rate curves, throughput, memory, module-level events where available, checkpoint events and warnings. It must distinguish measured values from estimates.
