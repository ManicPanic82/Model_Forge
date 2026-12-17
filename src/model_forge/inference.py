"""Safe native inference for Model Forge checkpoint bundles.

Only the versioned Forge bundle format is accepted. Checkpoints are loaded with
PyTorch's restricted weights-only unpickler; no arbitrary pickle fallback exists.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

try:
    import torch
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "Native Forge inference requires PyTorch. Install Model Forge with the "
        'training extra: python -m pip install -e ".[training]".'
    ) from exc

from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_bundle(root: Path) -> dict[str, Any]:
    manifest_path = root / "bundle.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("This directory is not a Model Forge bundle: bundle.json is missing.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read bundle manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported or malformed Model Forge bundle manifest.")
    if manifest.get("format") != "model-forge-native-checkpoint":
        raise ValueError("Unsupported bundle format. Expected a native Model Forge checkpoint.")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Bundle manifest does not contain a file integrity table.")
    for relative, expected in files.items():
        if not isinstance(relative, str) or not isinstance(expected, dict):
            raise ValueError("Bundle manifest contains an invalid file entry.")
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("Bundle manifest contains a path outside the bundle.") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Bundle file is missing: {relative}")
        if candidate.stat().st_size != expected.get("size_bytes"):
            raise ValueError(f"Bundle file size mismatch: {relative}")
        if _sha256(candidate) != expected.get("sha256"):
            raise ValueError(f"Bundle SHA-256 verification failed: {relative}")
    for required in ("checkpoint.pt", "config.json", "tokenizer/tokenizer.json", "tokenizer/manifest.json"):
        if required not in files:
            raise ValueError(f"Bundle integrity table is missing required file: {required}")
    return manifest


def load_forge_bundle(
    bundle_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify and load a native Forge bundle without unsafe pickle deserialisation."""
    root = Path(bundle_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("A Model Forge bundle directory is required.")
    bundle_manifest = _verify_bundle(root)

    config = ModelConfig.load(root / "config.json")
    if bundle_manifest.get("architecture") != config.architecture:
        raise ValueError("Bundle architecture metadata does not match config.json.")
    if bundle_manifest.get("parameter_count") != config.parameter_count():
        raise ValueError("Bundle parameter count does not match config.json.")
    tokenizer_manifest = json.loads(
        (root / "tokenizer" / "manifest.json").read_text(encoding="utf-8")
    )
    if not isinstance(tokenizer_manifest, dict):
        raise ValueError("Tokenizer manifest must be a JSON object.")
    if config.vocab_size != tokenizer_manifest.get("actual_vocab_size"):
        raise ValueError("Model vocabulary does not match the bundled tokenizer.")
    tokenizer_hash = _sha256(root / "tokenizer" / "tokenizer.json")
    if tokenizer_hash != tokenizer_manifest.get("tokenizer_sha256"):
        raise ValueError("Bundled tokenizer SHA-256 does not match its manifest.")
    if config.tokenizer_sha256 != tokenizer_hash:
        raise ValueError("Model configuration is not bound to the bundled tokenizer.")

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested but CUDA is not available.")
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("Native Forge inference currently supports CPU and CUDA devices.")

    try:
        checkpoint = torch.load(
            root / "checkpoint.pt", map_location="cpu", weights_only=True
        )
    except Exception as exc:
        raise ValueError(
            "Checkpoint could not be loaded safely. Only weights-only compatible "
            "Model Forge checkpoints are supported."
        ) from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported or malformed Model Forge checkpoint.")
    if checkpoint.get("model_config") != asdict(config):
        raise ValueError("Checkpoint architecture does not match the bundled config.")
    state = checkpoint.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint does not contain a model state dictionary.")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint model state contains a non-tensor value.")

    model = ForgeDecoderForCausalLM(config)
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Checkpoint weights do not match the Forge architecture: {exc}") from exc
    model.to(device=target)
    model.eval()

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ImportError(
            "Loading a Forge tokenizer requires the optional tokenizer extra. "
            'Install it with: python -m pip install -e ".[tokenizer]".'
        ) from exc
    tokenizer = Tokenizer.from_file(str(root / "tokenizer" / "tokenizer.json"))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Loaded tokenizer vocabulary does not match the model configuration.")
    if tokenizer.token_to_id("<|bos|>") is None or tokenizer.token_to_id("<|eos|>") is None:
        raise ValueError("Native inference requires tokenizer <|bos|> and <|eos|> special tokens.")
    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": config,
        "device": target,
        "bundle_path": root,
        "manifest": bundle_manifest,
        "checkpoint_step": int(checkpoint.get("step", 0)),
    }


def generate(
    loaded: dict[str, Any],
    prompt: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.9,
    cancel_event: Any = None,
    on_token: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Generate text; on_token receives (new token id, complete decoded response)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must contain non-whitespace text.")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be between 1 and 8192.")
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 5:
        raise ValueError("temperature must be between 0 (greedy) and 5.")
    if not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1.")

    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    config = loaded["config"]
    device = loaded["device"]
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = list(encoded.ids)
    if not input_ids:
        raise ValueError("Prompt did not produce any tokens.")
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    if bos_id is not None:
        input_ids.insert(0, bos_id)
    input_ids = input_ids[-config.max_position_embeddings:]
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                if cancel_event is not None and cancel_event.is_set():
                    break
                context = input_ids[-config.max_position_embeddings:]
                tensor = torch.tensor([context], dtype=torch.long, device=device)
                logits = model(tensor).logits[0, -1].float()
                if temperature == 0:
                    next_id = int(torch.argmax(logits).item())
                else:
                    logits = logits / float(temperature)
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    probabilities = torch.softmax(sorted_logits, dim=-1)
                    remove = probabilities.cumsum(dim=-1) - probabilities > float(top_p)
                    sorted_logits[remove] = -float("inf")
                    filtered = torch.full_like(logits, -float("inf"))
                    filtered.scatter_(0, sorted_indices, sorted_logits)
                    next_id = int(torch.multinomial(torch.softmax(filtered, dim=-1), 1).item())
                generated.append(next_id)
                if on_token is not None:
                    on_token(next_id, tokenizer.decode(generated, skip_special_tokens=True))
                if eos_id is not None and next_id == eos_id:
                    break
                input_ids.append(next_id)
    finally:
        model.train(was_training)
    return {
        "status": "cancelled" if cancel_event is not None and cancel_event.is_set() else "completed",
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "token_ids": generated,
        "prompt_tokens": len(encoded.ids),
        "generated_tokens": len(generated),
        "checkpoint_step": loaded.get("checkpoint_step", 0),
    }
