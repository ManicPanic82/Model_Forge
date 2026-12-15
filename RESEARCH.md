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
