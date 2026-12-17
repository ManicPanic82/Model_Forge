# Research Notes and Technical Findings

**Research baseline:** 15 December 2026. This is a living document. Recheck upstream documentation and compatibility before pinning versions or selecting a production model.

## 1. Strategy: use the right tool at each layer

Model Forge should own its workflow, domain model, scratch-training implementation, experiment tracking, validation and user experience. It should not reimplement mature kernels, quantisation formats or every trainer.

The project will have two complementary paths:

- **Forge-native path:** readable PyTorch architecture and training loop for learning, controlled experiments and scratch training.
- **Ecosystem path:** Transformers, TRL, PEFT and optional Unsloth backends for adapting useful pretrained models.

This avoids confusing a learning engine with a production-grade training stack.

## 2. Scratch model design

Start with a decoder-only causal Transformer using established components:
- token embeddings and learned or rotary positional treatment;
- causal self-attention;
- grouped-query attention where appropriate;
- RMSNorm;
- SwiGLU feed-forward blocks;
- residual connections;
- next-token cross-entropy objective;
- autoregressive generation and KV cache as a later inference optimisation.

Use a tokenizer trained on a documented corpus. Do not assume a tokenizer trained on a tiny corpus will generalise.

A roughly 10M-parameter first model is a pipeline demonstrator. The model's ability is bounded by parameter count, data quality and training compute. Scaling to 30M or 100M is an experiment, not a promise of assistant quality.

## 3. Pretrained small-model candidates

Candidate families for evaluation include Qwen3 small variants and SmolLM2 small variants. They are candidates, not final selections.

Before choosing one, verify:
- exact repository and revision;
- model card and architecture;
- license and redistribution terms;
- tokenizer and chat template;
- context length and supported features;
- tool-call formatting and any required runtime conventions;
- parameter count and weight format;
- compatibility with Windows training backend;
- actual peak VRAM for load, forward/backward and generation;
- GGUF conversion and Ollama runtime support.

A small parameter count does not guarantee low training memory. Activations, sequence length, optimizer states, temporary buffers and quantisation implementation all matter.

## 4. Fine-tuning

TRL provides supervised fine-tuning workflows and PEFT integration. PEFT supports adapter-based methods such as LoRA. QLoRA can reduce memory by quantising the frozen base and training adapters, but availability depends on the quantisation stack and platform.

Unsloth is a first-class optional backend because it aligns with the user's existing workflow and can optimise supported training workloads. It must be capability-probed rather than assumed available. Unsloth's Windows support and model/feature matrix change over time, so validate the exact version and backend combination before each release.

Do not build a second custom implementation of Unsloth's kernel optimisations. Model Forge should provide job configuration, data preparation, monitoring, evaluation, registry and export around the backend.

## 5. Datasets

Hugging Face Datasets supports loading Hub datasets and common local formats, and can stream large datasets. Streaming can reduce disk pressure but changes which operations are available and complicates deterministic shuffling/splitting. The app should make streaming explicit.

A canonical internal representation is required so the same dataset can feed scratch pretraining, SFT and tool-use tasks without each backend inventing a schema.

## 6. Tool use

Tool calling is a learned structured interaction pattern, not a magic ability granted by a JSON schema. Training examples should include assistant tool-call messages, tool responses and the final assistant response. Evaluation must check both syntax and whether the selected action/arguments actually solve the task.

TRL documentation describes tool-calling data patterns and training support. Berkeley Function Calling Leaderboard (BFCL) is a useful reference for designing evaluations across function selection, arguments and multi-turn cases. It is an evaluation reference, not a guarantee that a model passing a small local suite is safe.

The execution runtime must be separate from the model. A model proposes a call; a broker validates it, checks permissions and policy, then executes only approved tools.

## 7. Export and local deployment

Hugging Face-style directories are the canonical interchange format for supported architectures. GGUF conversion is a separate step, generally through llama.cpp tooling. Quantisation is another distinct step and may trade quality for reduced memory and faster inference.

Ollama can import supported GGUF models and supported Safetensors layouts, but architecture and metadata compatibility must be checked. Do not assume every custom model can be converted or imported.

Every export must be reloaded and tested in its intended runtime. Compare outputs or logits where practical, and run the same small evaluation suite after conversion/quantisation.

## 8. Reference documentation

The following upstream resources informed the initial design. Recheck them at implementation time because software and model support evolves.

- Hugging Face TRL documentation: https://huggingface.co/docs/trl/
- TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT integration: https://huggingface.co/docs/trl/peft_integration
- Hugging Face Datasets loading: https://huggingface.co/docs/datasets/loading
- Hugging Face Datasets streaming: https://huggingface.co/docs/datasets/stream
- Unsloth documentation: https://docs.unsloth.ai/
- Unsloth Windows guide: https://docs.unsloth.ai/get-started/installing-unsloth/windows
- Unsloth Studio: https://docs.unsloth.ai/new/studio
- llama.cpp: https://github.com/ggml-org/llama.cpp
- llama.cpp conversion documentation: https://github.com/ggml-org/llama.cpp/tree/master/convert_hf_to_gguf
- llama.cpp quantisation documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- Ollama import documentation: https://docs.ollama.com/import
- Berkeley Function Calling Leaderboard: https://gorilla.cs.berkeley.edu/leaderboard.html
- PyTorch Windows installation guidance: https://pytorch.org/get-started/locally/

## 9. Open research questions

These must be closed with evidence before the related feature is declared supported:

1. Which exact small base model offers the best combination of license, tool-use behaviour, quality and 6 GB fine-tuning feasibility?
2. Which Unsloth version and Windows installation route work reliably with the target Python/PyTorch/CUDA combination?
3. Which quantisation backend is viable on Windows for the selected QLoRA workflow?
4. Which candidate architectures are supported by the pinned llama.cpp revision and Ollama import path?
5. What are measured peak memory and throughput for the chosen sequence lengths and batch settings?
6. What is the best storage and process-isolation strategy for optional backends on Windows?

No answer should be hard-coded from an old blog post or a model name alone.


## 10. Verified small-model and Windows backend findings

The following findings were checked against current upstream documentation on 15 December 2026.

### Qwen3-0.6B-Instruct

The official model card identifies the model as a 0.6B causal language model and describes instruction-following and agent/tool capabilities. It documents switching between thinking and non-thinking modes and points to Qwen-Agent for tool integration. The model repository reports Apache-2.0 licensing.

This makes Qwen3-0.6B-Instruct the leading **first assistant benchmark candidate**, not an automatic final selection. Its actual tool-call reliability at this parameter scale must be measured locally. Its 28-layer configuration and 151,936-token vocabulary also mean memory estimates must account for more than the nominal parameter count.

- Model: https://huggingface.co/Qwen/Qwen3-0.6B
- Configuration: https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json

### SmolLM2-360M-Instruct

The official model card describes a 360M instruction model and reports function-calling support for the 1.7B variant. Treat the 360M variant as a lightweight general instruction baseline, not the primary tool-calling candidate.

- Model: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct

### bitsandbytes on Windows

Current Hugging Face installation documentation lists Windows x86-64 CUDA builds for CUDA 11.8 and 12.4-12.6 with targets including sm60 and sm75. The documented NVIDIA minimum is compute capability 6.0 for NF4/FP4 and 8-bit optimizer/quantisation features. This includes the GTX 1660 (sm75) but excludes the GTX 980 (sm52).

This is a promising route for QLoRA on the GTX 1660, subject to a clean-environment smoke test with the exact Python, PyTorch and CUDA combination. It is not a reason to install bitsandbytes into the existing workstation environment without testing.

- https://huggingface.co/docs/bitsandbytes/installation

### Unsloth

The current Unsloth project advertises a native Windows desktop application and Windows support. Its Windows installation instructions differ from Linux/WSL and include additional dependency considerations. Model Forge will integrate with the user's existing Unsloth workflow and probe its capabilities rather than assume a particular core installation works on every GPU.

- https://github.com/unslothai/unsloth
- https://docs.unsloth.ai/

### Tool-calling training

TRL SFTTrainer documentation explicitly supports tool-calling datasets containing conversation messages, assistant tool calls, tool responses and a tools column with JSON schemas. This supports the proposed canonical dataset design. The model's actual performance remains an evaluation question.

- https://huggingface.co/docs/trl/sft_trainer

### Export

Qwen's official llama.cpp guide documents conversion from Hugging Face model directories to GGUF. Ollama's import documentation describes GGUF model and adapter import, and stresses that an adapter must be paired with its original base model. Model Forge must still verify architecture support for the exact selected revision before claiming an export route.

- https://qwen.readthedocs.io/
- https://github.com/ggml-org/llama.cpp
- https://docs.ollama.com/import

## 11. Provisional model shortlist

| Role | Candidate | Decision |
|---|---|---|
| First assistant candidate | Qwen3-0.6B-Instruct | Benchmark first; tool-use capability is documented, but local reliability is unproven |
| Lightweight comparison | SmolLM2-360M-Instruct | Benchmark for speed and basic instruction following |
| Larger comparison | Qwen3-1.7B-Instruct | Consider only after measuring 0.6B baseline and memory headroom |
| Scratch demonstrator | Forge-001, ~10M parameters | Build natively; not a production assistant |

The selected base must be pinned to an immutable Hub revision in each project. Benchmark both quality and memory; do not select by parameter count alone.


## 12. Fine-tuning backend research (17 December 2026)

### Canonical SFT backend

Use Hugging Face TRL `SFTTrainer` as the canonical supervised fine-tuning engine, with PEFT for LoRA adapters. The current TRL SFT documentation accepts conversational records with a `messages` list and applies the model chat template automatically. It supports an evaluation dataset, adapter configuration, checkpoint resume and saving through the Trainer interface.

For prompt-completion records, TRL computes loss on completion tokens by default. For conversational records, assistant-only loss is available when the model chat template supports generation markers; this must be probed rather than assumed. Model Forge should expose the selected loss policy and record it in the run manifest.

Current documentation/release references:
- TRL SFT Trainer: https://huggingface.co/docs/trl/sft_trainer
- TRL 1.20.0 release: https://pypi.org/project/trl/1.20.0/
- PEFT: https://huggingface.co/docs/peft/
- Transformers PEFT integration: https://huggingface.co/docs/transformers/peft

### Dependency compatibility snapshot

The current upstream TRL project metadata requires Python 3.11+, Accelerate 1.12+, Transformers 4.56.2+ (with a documented exclusion for a specific broken version), PyTorch 2.6+, and PEFT 0.18+ when the PEFT extra is used. On 17 December 2026, PyPI showed TRL 1.20.0, Transformers 5.27.1, PEFT 0.21.3 and Accelerate 1.16.0 as recent releases.

These are a research snapshot, not an instruction to pin those exact versions. Keep the fine-tuning extra isolated from the desktop and scratch-training dependencies. Select a tested compatibility range only after a clean Windows environment smoke test. Avoid allowing an unrelated optional install to replace the user's working PyTorch/CUDA stack without an explicit environment plan.

- TRL project metadata: https://github.com/huggingface/trl/blob/main/pyproject.toml
- Transformers PyPI: https://pypi.org/project/transformers/
- PEFT PyPI: https://pypi.org/project/peft/
- Accelerate PyPI: https://pypi.org/project/accelerate/

### QLoRA and Windows

The bitsandbytes installation guide currently lists Windows x86-64 CUDA wheels for CUDA 11.8 and 12.4-12.6. Its documented NVIDIA minimum for NF4/FP4 and 8-bit optimizer features is compute capability 6.0. This includes the GTX 1660 (sm75) but excludes the GTX 980 (sm52). The published Windows support matrix and the user's Windows 10 environment still require an end-to-end import, 4-bit quantisation and one-step training test before QLoRA is advertised as stable.

- bitsandbytes installation: https://huggingface.co/docs/bitsandbytes/installation
- bitsandbytes release notes: https://github.com/bitsandbytes-foundation/bitsandbytes/releases

### Unsloth

Unsloth documents native Windows installation and a minimum NVIDIA compute capability of 7.0. The GTX 1660 (sm75) meets that hardware threshold; the GTX 980 (sm52) does not. Unsloth remains an optional accelerated backend. Model Forge should detect it and delegate to its supported model/training implementation instead of recreating Unsloth's optimisations. A capability check must still verify the actual installed Windows/PyTorch/CUDA combination.

- Windows installation: https://unsloth.ai/docs/get-started/install/windows-installation
- Requirements: https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements

### Implementation boundaries

1. Keep the base model reference/revision and adapter artifact as separate lineage objects.
2. Never overwrite or merge the original base model during adapter training.
3. Require an explicit immutable revision for Hub models, or record a local base-model fingerprint for local directories.
4. Keep test splits out of trainer inputs. Training uses train; evaluation uses validation; test remains reserved for the Evaluation Lab.
5. Load optional packages lazily and report missing/incompatible capabilities without preventing the desktop app from launching.
6. Do not enable full fine-tuning or QLoRA solely because the UI offers the option. Preflight actual GPU capability, available VRAM, quantisation backend and estimated workload first.
