# Model Export and Deployment Strategy

## Canonical artifact

For supported architectures, the canonical deliverable is a Hugging Face-style model directory containing the required configuration, tokenizer, weights and metadata.

Typical contents may include:
- config.json;
- generation_config.json where applicable;
- model.safetensors or sharded Safetensors weights;
- tokenizer files and special-token configuration;
- chat template;
- model card;
- training and evaluation manifests;
- provenance and license references.

Actual required files depend on architecture and library conventions. Do not generate placeholder metadata that misrepresents the model.

## Artifact types

Keep these distinct in the registry:
- original base model reference;
- training checkpoint;
- adapter (for example LoRA);
- merged model;
- converted model;
- quantised deployment artifact.

An adapter must retain its exact base-model identity and revision. Never treat an adapter as a standalone full model.

## GGUF pipeline

For architectures supported by the pinned llama.cpp conversion tooling:

1. Validate the source model and tokenizer.
2. Convert to GGUF using the matching supported conversion path.
3. Inspect conversion output and metadata.
4. Run a small inference smoke test.
5. Quantise to selected formats.
6. Compare quality and size against the unquantised source.
7. Run the evaluation subset again.
8. Package the GGUF with a clear model card and quantisation label.

Conversion and quantisation are separate stages. Quantisation can reduce memory use but may reduce quality. Report the exact method and parameters.

## Ollama

Generate a Modelfile only for a verified compatible artifact. Import the model into Ollama, load it and test:
- prompt/template behaviour;
- system prompt handling;
- stop tokens;
- context settings;
- structured output;
- tool calls where supported by the model/runtime combination.

Do not claim Ollama tool support solely because the model was trained on tool-call examples. The runtime and calling client must support the required interface.

## Export validation

Every export job records:
- source artifact and hash;
- converter/tool version;
- conversion settings;
- quantisation type and parameters;
- output hash and size;
- load/inference test result;
- evaluation comparison;
- known limitations.

Unsupported architecture, tokenizer or tensor layout must fail clearly. Never silently produce a partially converted model.
