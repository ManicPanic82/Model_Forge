# Native Model Forge inference

Model Forge can load its own native checkpoint bundle and run text generation
without converting it to Hugging Face, GGUF or Ollama format.

## Requirements

Install the training and tokenizer extras in the active Model Forge environment:

```powershell
python -m pip install -e ".[training,tokenizer]"
```

## Desktop workflow

Open the **Inference** tab, browse to an exported `*-forge-checkpoint` folder, choose CPU or CUDA, and select **Verify and load bundle**. Once the model is loaded, enter a prompt and adjust maximum new tokens, temperature and top-p. Select **Generate** to run inference in a background job; the response updates as tokens arrive and the job can be cancelled. Changing the bundle path or device invalidates the loaded model so it cannot accidentally run with stale settings.

## Python API

```python
from model_forge.inference import generate, load_forge_bundle

loaded = load_forge_bundle(
    r"C:\Models\My-Model-forge-checkpoint",
    device="cuda",  # or "cpu"
)

result = generate(
    loaded,
    "Explain why the sky appears blue.",
    max_new_tokens=128,
    temperature=0.8,
    top_p=0.9,
)

print(result["text"])
```

The loader verifies the bundle manifest, every recorded file size and SHA-256,
the tokenizer hash, the model/tokenizer vocabulary binding, and the checkpoint
architecture before loading weights. PyTorch deserialisation always uses
`weights_only=True`; there is no unsafe pickle fallback. CPU is the default
device. CUDA must be explicitly requested and available.

Generation supports greedy decoding (`temperature=0`), temperature sampling,
nucleus/top-p sampling, EOS stopping, context-window truncation and cooperative
cancellation. An optional `on_token(token_id, full_text)` callback receives
each generated token and the decoded response so far.

## Current limitations

- Only `model-forge-native-checkpoint` bundles using `forge_decoder_v1` are supported.
- This is a native Forge runtime, not a Hugging Face Transformers loader.
- The initial implementation recomputes the full context for each token. KV-cache
  inference is a future optimisation.
- It does not execute tools. Tool execution remains a separate, permission-gated
  operation through the Model Forge broker.
- Generation quality depends entirely on the trained checkpoint and its data.

Run the CPU integration tests with:

```powershell
python -m pytest tests/test_inference.py
```
