# Exporting from Model Forge

## Current export: native checkpoint bundle

The Export Centre creates a **Model Forge native checkpoint bundle**. It is a portable training artifact that can be loaded by the Model Forge native inference runtime. It is not a self-contained executable or a Hugging Face Transformers model directory.

The bundle contains:

- The resumable PyTorch training checkpoint, copied without loading or executing it.
- The validated Model Forge architecture configuration.
- The exact tokenizer files used by the architecture.
- A model card and a JSON manifest with SHA-256 hashes and file sizes.
- Source filenames and creation metadata. Absolute local paths are omitted to avoid disclosing Windows usernames, drive layouts or workspace locations.

Before export, Model Forge verifies that the configuration vocabulary and tokenizer manifest match, and that the architecture config is bound to the tokenizer's SHA-256. Existing destination bundles are never overwritten. Export runs in the background, supports cancellation during large copies and hashing, and removes temporary output on failure.

### Create a bundle

1. Finish a scratch-training run so its output folder contains latest_checkpoint.pt.
2. Open Export.
3. Confirm the checkpoint, architecture config and tokenizer directory. The page follows new workspace artifacts automatically unless you have manually changed a field.
4. Choose a bundle name and output folder.
5. Select **Create checkpoint bundle**.

The output is a folder named model-name-forge-checkpoint containing checkpoint.pt, config.json, tokenizer/, README.md and bundle.json.

PyTorch checkpoint files are trusted local artifacts. Do not load checkpoints from unknown sources. The export step copies the checkpoint without deserializing it. When the bundle is loaded for inference, Model Forge verifies every recorded file size and SHA-256, checks the tokenizer and architecture bindings, and uses PyTorch's restricted `weights_only=True` deserialiser.

## Not yet supported

The native bundle is loadable by Model Forge's own `forge_decoder_v1` runtime, but it is **not** a Hugging Face Transformers model directory or a self-contained executable. The following remain unsupported:
- Hugging Face `save_pretrained` export.
- GGUF conversion or quantisation.
- An Ollama Modelfile or deployment package.
- Automatic model quality or target-runtime validation.

These are separate roadmap items. Model Forge will only advertise those formats after architecture-specific conversion and load/inference tests are implemented. See [Native inference](INFERENCE.md) for the desktop workflow and Python API.
