# Model Strategy

## Three distinct model creation tracks

### 1. From-scratch pretraining

Create a new model with random initialisation, train a tokenizer and learn next-token prediction from a corpus.

This track exists to teach and validate architecture/training fundamentals. Initial scales:
- approximately 10M parameters for Forge-001;
- approximately 30M as a follow-up scaling experiment;
- approximately 100M only after throughput and data pipeline evidence.

These sizes are not expected to produce a competitive general assistant from modest datasets and compute.

### 2. Continued pretraining

Start from a compatible pretrained checkpoint and continue next-token training on a curated corpus. Preserve the base model's tokenizer and architecture unless there is a specific, validated reason not to.

Use held-out general and domain evaluations to detect catastrophic forgetting. Domain adaptation should not accidentally destroy general instruction-following ability.

### 3. Supervised fine-tuning and preference adaptation

Use curated instruction/response conversations to teach desired behaviour. Start with LoRA. Use QLoRA only where the exact backend and Windows environment are validated. Full fine-tuning is an advanced option gated by memory estimates.

Preference optimisation such as DPO is a later phase requiring reliable preference pairs and a baseline evaluation suite. It is not a default checkbox.

## Candidate model selection

Initial candidates include small Qwen3 and SmolLM2 variants. No single candidate is approved yet.

Selection scorecard:
- license and permitted use;
- quality at the smallest viable parameter count;
- instruction following;
- tool-call format and behaviour;
- tokenizer and chat-template maturity;
- context window;
- actual VRAM and speed on target hardware;
- fine-tuning backend compatibility;
- export and inference-runtime compatibility;
- community maintenance and revision stability.

The model card and immutable revision must be recorded in every project. Do not select a model purely because its parameter count looks attractive.

## Training sequence for a useful assistant

1. Establish a base-model evaluation baseline.
2. Prepare and validate instruction data.
3. Fine-tune a small adapter.
4. Evaluate instruction adherence and general regression.
5. Add tool-use examples with explicit schemas and tool responses.
6. Evaluate exact tool selection, argument correctness and multi-turn behaviour.
7. Merge only when the export/runtime requires it and the merge is validated.
8. Export and test in the intended local runtime.
9. Register the release with complete provenance.

## Avoiding capability collapse

- Keep general instruction examples in domain fine-tuning mixtures where appropriate.
- Use held-out data and prevent benchmark leakage.
- Compare before/after behaviour on a fixed regression suite.
- Track data mixture ratios and sampling.
- Do not infer quality from training loss alone.
- Keep retrieval-augmented knowledge separate from parametric knowledge where facts change or require citations.

## Tool-capable model versus tool runtime

The model learns to propose structured tool calls. Model Forge supplies a separate broker that interprets and executes permitted calls. Training the model to emit a tool call does not itself grant it access to the operating system, files or network.
