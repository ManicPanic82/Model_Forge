# Model Forge

**Model Forge** is a Windows-first desktop laboratory for creating, training, fine-tuning, evaluating and exporting language models. Its purpose is to make the complete model-development lifecycle understandable and repeatable, from a small transformer built from random initialisation to an instruction-following model that can call tools and run locally.

The project is designed around three principles:

1. **Small-GPU realism.** Workflows must be honest about memory, compute, compatibility and expected results. A 6 GB GPU is a real constraint, not a footnote.
2. **A usable path from experiment to deployment.** A model is not finished when training stops. It must be evaluated, packaged, converted where supported and tested in its target runtime.
3. **Reproducibility and visibility.** Datasets, configurations, checkpoints, metrics, hardware, transformations and exports must be traceable.

## What it will do

- Create small decoder-only transformer models from scratch.
- Continue pretraining compatible existing models.
- Fine-tune models using LoRA, QLoRA and, where hardware permits, full fine-tuning.
- Integrate Unsloth as a first-class fine-tuning backend and familiar workflow.
- Import datasets from Hugging Face Hub and local files.
- Prepare, inspect, clean, split and version datasets.
- Train instruction-following and tool-using behaviours.
- Evaluate general capability, instruction adherence, tool selection, tool arguments and regression.
- Visualise training and optimisation through live metrics and a detailed timeline.
- Maintain a local model registry with lineage and reproducibility metadata.
- Export Hugging Face-style model directories and, for supported architectures, GGUF/Ollama packages.

Fine-Tuning Studio is in its first implementation stage. It supports conversational SFT with LoRA or gated QLoRA, including schema-backed tool-call traces; full fine-tuning is not implemented. Backend detection and mocked execution tests are not a substitute for a real Windows GPU smoke test. The tool runtime now includes a parser, permission-gated broker, bounded conversation loop and optional Ollama adapter. It has no bundled operating-system tools, and a real local Ollama end-to-end smoke test remains open.

## What it will not pretend to do

Model Forge will not claim that a tiny randomly initialised model is equivalent to a pretrained assistant. Scratch training is an educational and research capability first. Useful assistants on modest hardware will generally come from carefully selected pretrained bases, then targeted adaptation and evaluation.

It will not merge the VRAM of different graphics cards, promise that every model architecture can be exported to GGUF, or silently run an incompatible CUDA stack. Hardware and backend limitations will be shown before a job starts.

## Initial target environment

The first supported development environment is Windows 10/11 with NVIDIA CUDA. The initial optimisation target is a single 6 GB NVIDIA GPU, with CPU/RAM-aware fallbacks. Other hardware and operating systems can be added after the core workflow is stable.

## Product workflow

**Choose a model path → prepare data → configure training → run and observe → evaluate → register → export → validate in the target runtime.**

The interface exposes this as a guided workflow with artifact hand-off between studios. Dataset preparation leads into tokenizer training, and Architecture Studio synchronises its vocabulary from the verified tokenizer manifest. Tokenizer Studio trains the tokenizer from the training split only, then prepares both training and validation token streams with that same tokenizer. When a validation split exists, Model Forge directs you to prepare its stream before opening Training Studio. Training still requires an explicit start action; jobs can be cancelled and resumed from checkpoints.

## Documentation

- [Roadmap](ROADMAP.md)
- [Architecture](ARCHITECTURE.md)
- [Research notes](RESEARCH.md)
- [Hardware strategy](HARDWARE.md)
- [Model strategy](MODEL_STRATEGY.md)
- [Dataset strategy](DATASET_STRATEGY.md)
- [Tool-use design](TOOL_USE.md)
- [Export strategy](EXPORT_STRATEGY.md)
- [Exporting from Model Forge](EXPORTING.md)
- [Native inference API](INFERENCE.md)
- [Testing strategy](TESTING_STRATEGY.md)
- [Architecture decisions](DECISIONS.md)

## Quick start

Create a Python 3.12 virtual environment, then install only the desktop application and test tools:

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m model_forge
```

The optional training, dataset and tokenizer dependencies are deliberately not installed by the desktop quick start. After installing from a checkout, verify that Python imports the intended working tree with `python -c "import model_forge; print(model_forge.__file__)"`; if you switch checkouts, run `python -m pip install -e .` from the intended repository directory. Install only the extras needed for a workflow. For scratch model and tokenizer work, use `python -m pip install -e ".[training,tokenizer]"`. The `training` extra installs PyTorch only. Pretrained-model fine-tuning dependencies are separate: `python -m pip install -e ".[finetuning]"`.

## Project status

**Phase 5: Scratch Training Engine in progress.** The PyTorch decoder, deterministic training loop, gradient accumulation, clipping, validation loss, metrics, cancellation and safe atomic checkpoints are implemented. Architecture Studio can sync tokenizer vocabulary and persist the tokenizer SHA-256; packed token streams retain the same fingerprint, and Training Studio refuses mismatched tokenizer/model pairs. Tokenizer Studio creates disk-backed token streams; Training Studio launches runs with optional validation data and checkpoint resume. Live Timeline plots training/validation loss against real optimisation steps and displays measured throughput, elapsed time, ETA, gradient norm and CUDA memory. Scratch training now supports opt-in activation checkpointing and hardware-gated FP16/BF16 autocast; FP16 uses gradient scaling and FP32 remains the default. GPU utilisation polling, target-GPU workload matrices, an evidence-based Training Advisor and default one-step runtime preflight are implemented. Deeper operator profiling and broader hardware validation remain open.

## Guiding rule

Every feature must earn its place by improving model quality, workflow clarity, reproducibility or deployment reliability. Avoid unnecessary dependencies and avoid building a second implementation of an optimisation that a mature backend already provides.

### GPU telemetry and precision benchmarking

On CUDA training runs, Model Forge optionally polls `nvidia-smi` on a background thread (once per second). The Live Optimisation Timeline reports visible GPUs by UUID with utilisation, temperature, power and memory where the driver provides those fields. Telemetry is best-effort and never blocks training; it does not assume that CUDA device indices match NVIDIA-SMI ordering.

For a controlled FP32 versus FP16 comparison on a CUDA device, install the training extra and run:

```powershell
python scripts/benchmark_precision.py --device cuda:0 --steps 30 --warmup 5
```

The benchmark uses the same model configuration, seed, batch and sequence length for both runs and reports throughput, peak allocated VRAM and final loss. Use an FP32 architecture config. It does not automatically change the training default: compare results on the target GPU before choosing a mode.

### Hardware-aware Training Advisor and preflight

The Training Advisor reads the JSON output from `scripts/benchmark_matrix.py` and matches records against the exact GPU name, compute capability, model parameter count, context length and precision. It chooses the fastest completed, finite-loss case that leaves a memory reserve of at least 512 MiB or 10% of physical VRAM, whichever is larger. A benchmark result is evidence for that exact workload, not a universal guarantee.

Unknown combinations are labelled **estimated**. The advisor reports a static training-state memory floor (weights, gradients and Adam state) but explicitly excludes activations, temporary workspaces and allocator overhead. Estimates are not marked safe to launch.

Training Studio runs a disposable synthetic forward/backward/optimizer step by default before the actual scratch-training run. It reports measured peak allocated memory and blocks the real run if no safe fallback passes. It first retries with activation checkpointing enabled and then progressively smaller micro-batches, applying the first configuration that passes. The selected fallback is reported and copied back into Training Studio before the real run starts. The disposable model is discarded and the random seed is reset before actual model initialisation, so the preflight does not alter the run's initial weights or checkpoint lineage.

To use the advisor, open its tab, select the saved architecture JSON and the benchmark matrix JSON, choose the context length and precision, then analyse. The first hardware profile is intentionally exact-device only; results from a different GPU or compute capability are not silently transferred.

### Workload matrix benchmark

For a broader, repeated comparison of model scale, context length, batch size, precision and activation checkpointing, run:

```powershell
python scripts/benchmark_matrix.py --device cuda:0 --output benchmark-matrix.json
```

The default sweep covers the 9M and approximately 25M parameter presets, sequence lengths 128/256/512, batch sizes 1/2, FP32/FP16, and activation checkpointing off/on, with two repetitions per case. Expand it deliberately, for example with `--model-sizes 9m,25m,50m --sequence-lengths 128,256,512,1024 --batch-sizes 1,2,4 --repeats 3`. Larger sweeps can take substantial time. Cases that exceed available memory or are unsupported are recorded as skipped; the JSON report is updated after each case so partial results survive an interruption. It records medians, peak allocated VRAM, loss finiteness and best-effort NVIDIA-SMI utilisation samples.

Initial GTX 1660 baseline (9.26M parameters, batch 2, sequence 128, 30 measured steps after 5 warmups): FP32 4,943 tokens/sec and 204.94 MiB peak allocated; FP16 4,587 tokens/sec and 204.63 MiB. FP16 was about 7.2% slower with negligible memory reduction in this small workload. This is a single short run, not a general conclusion for larger models. Keep FP32 as the default pending the matrix results.
