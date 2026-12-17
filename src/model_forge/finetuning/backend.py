"""Lazy TRL/PEFT and Unsloth supervised fine-tuning execution."""

from __future__ import annotations

import gc
import importlib
import json
import math
from pathlib import Path
from typing import Any, Callable

from model_forge.finetuning.capabilities import probe_finetuning_capabilities
from model_forge.finetuning.config import FineTuningConfig
from model_forge.finetuning.manifest import build_finetuning_manifest, save_finetuning_manifest
from model_forge.finetuning.memory import estimate_finetuning_memory
from model_forge.training.precision import resolve_precision


Progress = Callable[[int, str], None]


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Fine-tuning job cancelled.")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def validate_conversation_dataset(dataset: Any, label: str) -> Any:
    """Validate text conversations and preserve TRL-compatible tool-call records."""
    if len(dataset) < 1:
        raise ValueError(f"{label} dataset is empty.")
    columns = set(dataset.column_names)
    if "messages" not in columns:
        raise ValueError(f"{label} dataset must use Model Forge canonical 'messages' records.")
    keep_columns = {"messages"}
    if "tools" in columns:
        keep_columns.add("tools")

    for index, row in enumerate(dataset):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{label} record {index} has no valid messages list.")
        raw_tools = row.get("tools")
        available_tools: dict[str, dict[str, Any]] = {}
        if isinstance(raw_tools, str):
            try:
                raw_tools = json.loads(raw_tools)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} record {index} has invalid tools JSON: {exc}") from exc
        if raw_tools is not None:
            if not isinstance(raw_tools, list):
                raise ValueError(f"{label} record {index} tools must be a list.")
            for definition in raw_tools:
                if not isinstance(definition, dict):
                    raise ValueError(f"{label} record {index} has a malformed tool definition.")
                function = definition.get("function", definition)
                if not isinstance(function, dict):
                    raise ValueError(f"{label} record {index} has a malformed tool function.")
                name = function.get("name")
                parameters = function.get("parameters")
                if not isinstance(name, str) or not name.strip() or not isinstance(parameters, dict):
                    raise ValueError(
                        f"{label} record {index} tool definitions require a name and object parameters schema."
                    )
                if name in available_tools:
                    raise ValueError(f"{label} record {index} has duplicate tool name {name!r}.")
                available_tools[name] = function

        has_assistant = False
        pending_calls: dict[str, str] = {}
        seen_call_ids: set[str] = set()
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"{label} record {index} contains a malformed message.")
            role = message.get("role")
            if role not in {"system", "developer", "user", "assistant", "tool"}:
                raise ValueError(f"{label} record {index} contains unsupported role {role!r}.")
            content = message.get("content")
            calls = message.get("tool_calls", [])
            if role == "assistant":
                has_assistant = True
                if calls:
                    if not isinstance(calls, list):
                        raise ValueError(f"{label} record {index} assistant tool_calls must be a list.")
                    if not available_tools:
                        raise ValueError(
                            f"{label} record {index} contains tool calls but no tools schema column."
                        )
                    from model_forge.tools.calls import ToolCallParseError, parse_tool_call
                    for raw_call in calls:
                        try:
                            call = parse_tool_call(raw_call)
                        except ToolCallParseError as exc:
                            raise ValueError(
                                f"{label} record {index} has an invalid tool call: {exc}"
                            ) from exc
                        if call.id in seen_call_ids:
                            raise ValueError(
                                f"{label} record {index} repeats tool call ID {call.id!r}."
                            )
                        if call.name not in available_tools:
                            raise ValueError(
                                f"{label} record {index} calls unavailable tool {call.name!r}."
                            )
                        seen_call_ids.add(call.id)
                        pending_calls[call.id] = call.name
                    if content is not None and not isinstance(content, str):
                        raise ValueError(
                            f"{label} record {index} assistant tool-call content must be text or null."
                        )
                elif not isinstance(content, str):
                    raise ValueError(
                        f"{label} record {index} assistant message content must be text."
                    )
            elif role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in pending_calls:
                    raise ValueError(
                        f"{label} record {index} contains a tool response without a matching call."
                    )
                name = message.get("name")
                if name is not None and name != pending_calls[call_id]:
                    raise ValueError(
                        f"{label} record {index} tool response name does not match its call."
                    )
                if not isinstance(content, str):
                    raise ValueError(f"{label} record {index} tool response content must be text.")
                del pending_calls[call_id]
            elif not isinstance(content, str):
                raise ValueError(
                    f"{label} record {index} {role} message content must be text."
                )
        if not has_assistant:
            raise ValueError(f"{label} record {index} has no assistant response.")
        if pending_calls:
            raise ValueError(
                f"{label} record {index} has tool calls without matching tool responses."
            )

    removable = [column for column in dataset.column_names if column not in keep_columns]
    return dataset.remove_columns(removable) if removable else dataset


def build_sft_training_args(
    config: FineTuningConfig,
    sft_config_class: Any,
    *,
    has_validation: bool,
    model_init_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Build TRL SFTConfig arguments in one testable location."""
    values: dict[str, Any] = {
        "output_dir": str(Path(config.output_dir).expanduser().resolve()),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "max_steps": config.max_steps,
        "logging_strategy": "steps",
        "logging_steps": config.logging_steps,
        "logging_first_step": True,
        "save_strategy": "steps",
        "save_steps": config.save_steps,
        "save_total_limit": 2,
        "eval_strategy": "steps" if has_validation else "no",
        "eval_steps": config.eval_steps,
        "fp16": config.precision == "fp16",
        "bf16": config.precision == "bf16",
        "gradient_checkpointing": config.gradient_checkpointing,
        "max_length": config.max_seq_length,
        "packing": config.packing,
        "assistant_only_loss": config.assistant_only_loss,
        "dataset_num_proc": 1,
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "save_safetensors": True,
        "load_best_model_at_end": False,
        "optim": "adamw_torch",
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "max_grad_norm": config.max_grad_norm,
        "seed": config.seed,
        "data_seed": config.seed,
        "run_name": Path(config.output_dir).name,
    }
    if model_init_kwargs is not None:
        values["model_init_kwargs"] = model_init_kwargs
    return sft_config_class(**values)


def _load_modules(config: FineTuningConfig) -> dict[str, Any]:
    """Import optional training packages only after the user starts a job."""
    names = ("torch", "datasets", "transformers", "peft", "trl")
    modules = {name: importlib.import_module(name) for name in names}
    if config.method == "qlora":
        importlib.import_module("bitsandbytes")
    if config.backend == "unsloth":
        modules["unsloth"] = importlib.import_module("unsloth")
    return modules



def _jsonl_has_field(path: Path, field: str) -> bool:
    """Detect an optional top-level JSONL column without materialising the dataset."""
    marker = json.dumps(field, ensure_ascii=False)
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if marker not in line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and field in record:
                return True
    return False


def _load_dataset(
    load_dataset: Callable[..., Any],
    path: Path,
    label: str,
    *,
    datasets_module: Any = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    json_feature = getattr(datasets_module, "Json", None)
    list_feature = getattr(datasets_module, "List", None)
    features_type = getattr(datasets_module, "Features", None)
    if json_feature is not None and list_feature is not None and features_type is not None:
        # Message objects and function arguments are heterogeneous JSON values.
        # Json per message avoids Arrow coercing different tool argument shapes.
        features = {"messages": list_feature(json_feature())}
        if _jsonl_has_field(path, "tools"):
            features["tools"] = list_feature(json_feature())
        if _jsonl_has_field(path, "metadata"):
            features["metadata"] = json_feature()
        kwargs["features"] = features_type(features)
    try:
        dataset = load_dataset("json", data_files=str(path), split="train", **kwargs)
    except Exception as exc:
        cause = exc.__cause__ or exc.__context__
        detail = (
            f"{type(cause).__name__}: {cause}"
            if cause is not None else f"{type(exc).__name__}: {exc}"
        )
        raise RuntimeError(
            f"Could not load {label.lower()} JSONL data. {detail}"
        ) from exc
    return validate_conversation_dataset(dataset, label)


def _selected_device(config: FineTuningConfig, torch: Any) -> tuple[tuple[int, int], Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Fine-tuning requires an available CUDA GPU.")
    count = int(torch.cuda.device_count())
    if config.device_index >= count:
        raise ValueError(f"CUDA device {config.device_index} does not exist; {count} device(s) are available.")
    torch.cuda.set_device(config.device_index)
    capability = tuple(int(value) for value in torch.cuda.get_device_capability(config.device_index))
    device = torch.device(f"cuda:{config.device_index}")
    if config.backend == "unsloth" and capability < (7, 0):
        raise ValueError("Unsloth requires NVIDIA compute capability 7.0 or newer.")
    if config.method == "qlora":
        if capability < (6, 0):
            raise ValueError("bitsandbytes NF4/FP4 requires NVIDIA compute capability 6.0 or newer.")
        if config.precision == "fp16":
            # bitsandbytes supports FP16 compute on CC 6.0+, even where the
            # standard full-precision LoRA path uses the stricter CC 7.0 gate.
            return capability, device
    resolve_precision(config.precision, device, compute_capability=capability, torch_module=torch)
    return capability, device


def _model_reference(config: FineTuningConfig) -> str:
    local_path = Path(config.base_model).expanduser()
    return str(local_path.resolve()) if local_path.exists() else config.base_model


def _load_tokenizer(transformers: Any, config: FineTuningConfig, model_reference: str) -> Any:
    kwargs: dict[str, Any] = {"trust_remote_code": False}
    if config.revision and not Path(config.base_model).expanduser().exists():
        kwargs["revision"] = config.revision
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_reference, **kwargs)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The selected base model has no tokenizer chat template for conversational SFT.")
    if getattr(tokenizer, "pad_token", None) is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is None:
            raise ValueError("The tokenizer has neither a padding token nor an EOS token.")
        tokenizer.pad_token = eos_token
    return tokenizer


def _validate_model_context(
    transformers: Any, config: FineTuningConfig, model_reference: str
) -> Any:
    kwargs: dict[str, Any] = {"trust_remote_code": False}
    if config.revision and not Path(config.base_model).expanduser().exists():
        kwargs["revision"] = config.revision
    model_config = transformers.AutoConfig.from_pretrained(model_reference, **kwargs)
    if getattr(model_config, "is_encoder_decoder", False):
        raise ValueError("SFT currently supports decoder-only causal language models.")
    context_limit = getattr(model_config, "max_position_embeddings", None)
    if isinstance(context_limit, int) and config.max_seq_length > context_limit:
        raise ValueError(
            f"Requested sequence length {config.max_seq_length:,} exceeds the model "
            f"context limit of {context_limit:,}."
        )
    return model_config


def run_sft(
    config: FineTuningConfig,
    cancel_event: Any,
    report: Progress,
    *,
    modules_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one LoRA/QLoRA SFT job and save a separate adapter artifact."""
    errors = config.validate()
    if errors:
        raise ValueError("; ".join(errors))
    output_dir = Path(config.output_dir).expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Fine-tuning output path is not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Fine-tuning output directory is not empty: {output_dir}. "
            "Choose a fresh directory for each new run."
        )

    modules: dict[str, Any] = {}
    model_reference = _model_reference(config)
    trainer = tokenizer = manifest = None
    manifest_path = output_dir / "manifest.json"
    torch = None
    try:
        _check_cancel(cancel_event)
        report(0, "Checking selected GPU and optional training backends")
        modules = dict(modules_override) if modules_override is not None else _load_modules(config)
        torch = modules["torch"]
        capability, _device = _selected_device(config, torch)
        _check_cancel(cancel_event)

        report(2, "Checking base-model architecture and context length")
        model_config = _validate_model_context(modules["transformers"], config, model_reference)
        properties = torch.cuda.get_device_properties(config.device_index)
        try:
            free_vram_bytes, total_vram_bytes = torch.cuda.mem_get_info(config.device_index)
        except Exception:
            free_vram_bytes = None
            total_vram_bytes = getattr(properties, "total_memory", None)
        memory_estimate = estimate_finetuning_memory(
            model_config,
            method=config.method,
            precision=config.precision,
            batch_size=config.per_device_train_batch_size,
            sequence_length=config.max_seq_length,
            gradient_checkpointing=config.gradient_checkpointing,
            lora_rank=config.lora_rank,
            free_vram_mib=(
                int(free_vram_bytes / (1024 * 1024))
                if free_vram_bytes is not None else None
            ),
            total_vram_mib=(
                int(total_vram_bytes / (1024 * 1024))
                if total_vram_bytes is not None else None
            ),
        )
        report(
            3,
            "VRAM estimate: "
            + (
                f"about {memory_estimate.estimated_peak_mib:,} MiB "
                f"({memory_estimate.base_weights_mib:,} MiB base weights)"
                if memory_estimate.estimated_peak_mib is not None
                else "unavailable for this model architecture"
            ),
        )
        if memory_estimate.base_weights_fit is False:
            raise RuntimeError(
                "The estimated base-model weights alone exceed available VRAM after "
                "the safety reserve. Choose a smaller model or a compatible quantised backend. "
                "No model weights were loaded."
            )
        if config.backend == "trl":
            tokenizer = _load_tokenizer(modules["transformers"], config, model_reference)
        if config.assistant_only_loss and config.backend == "trl":
            template = str(getattr(tokenizer, "chat_template", ""))
            if (
                "{% generation %}" not in template
                and not str(getattr(model_config, "model_type", "")).lower().startswith("qwen3")
            ):
                raise ValueError(
                    "Assistant-only loss requires a chat template with generation markers. "
                    "Disable assistant-only loss or use a compatible model template."
                )

        report(4, "Loading canonical training dataset")
        train_dataset = _load_dataset(
            modules["datasets"].load_dataset,
            Path(config.train_dataset).expanduser().resolve(),
            "Training",
            datasets_module=modules["datasets"],
        )
        eval_dataset = None
        if config.validation_dataset is not None:
            report(8, "Loading canonical validation dataset")
            eval_dataset = _load_dataset(
                modules["datasets"].load_dataset,
                Path(config.validation_dataset).expanduser().resolve(),
                "Validation",
                datasets_module=modules["datasets"],
            )
        _check_cancel(cancel_event)

        capabilities = probe_finetuning_capabilities(torch_module=torch)
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(config.device_index)
        except Exception:
            free_vram, total_vram = None, getattr(properties, "total_memory", None)
        hardware = {
            "operating_system": capabilities.operating_system,
            "os_release": capabilities.os_release,
            "python_version": capabilities.python_version,
            "torch_version": capabilities.torch_version,
            "cuda_version": capabilities.cuda_version,
            "selected_device_index": config.device_index,
            "selected_gpu": str(getattr(properties, "name", f"CUDA device {config.device_index}")),
            "compute_capability": list(capability),
            "total_vram_mib": int(total_vram / (1024 * 1024)) if total_vram is not None else None,
            "free_vram_mib": int(free_vram / (1024 * 1024)) if free_vram is not None else None,
            "fine_tuning_memory_estimate": memory_estimate.to_dict(),
        }
        manifest = build_finetuning_manifest(
            config,
            package_versions=capabilities.packages,
            hardware=hardware,
            cancel_event=cancel_event,
            progress=lambda percent, message: report(12 + int(percent * 0.1), message),
        )
        manifest.update({"status": "running", "backend": config.backend, "method": config.method})
        output_dir.mkdir(parents=True, exist_ok=True)
        save_finetuning_manifest(manifest, manifest_path)
        config.save(output_dir / "fine_tuning_config.json")
        _check_cancel(cancel_event)

        dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[config.precision]
        peft_config = modules["peft"].LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        quantization_config = None
        model_init_kwargs = None
        model = None

        if config.backend == "unsloth":
            report(24, "Loading model through Unsloth")
            loader = modules["unsloth"].FastLanguageModel
            load_kwargs: dict[str, Any] = {
                "model_name": model_reference,
                "max_seq_length": config.max_seq_length,
                "dtype": dtype,
                "load_in_4bit": config.method == "qlora",
                "device_map": {"": f"cuda:{config.device_index}"},
            }
            if config.revision and not Path(config.base_model).expanduser().exists():
                load_kwargs["revision"] = config.revision
            model, tokenizer = loader.from_pretrained(**load_kwargs)
            if not getattr(tokenizer, "chat_template", None):
                raise ValueError("The Unsloth tokenizer has no chat template for conversational SFT.")
            if (
                config.assistant_only_loss
                and "{% generation %}" not in str(tokenizer.chat_template)
                and not str(getattr(model_config, "model_type", "")).lower().startswith("qwen3")
            ):
                raise ValueError(
                    "Assistant-only loss requires a chat template with generation markers."
                )
            if getattr(tokenizer, "pad_token", None) is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = loader.get_peft_model(
                model,
                r=config.lora_rank,
                target_modules=list(config.target_modules),
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
                random_state=config.seed,
            )
            if hasattr(model, "config"):
                model.config.use_cache = False
        else:
            report(24, "Preparing Transformers model load")
            model_init_kwargs = {
                "dtype": dtype,
                "device_map": {"": f"cuda:{config.device_index}"},
                "trust_remote_code": False,
                "use_cache": False,
            }
            if config.revision and not Path(config.base_model).expanduser().exists():
                model_init_kwargs["revision"] = config.revision
            if config.method == "qlora":
                quantization_config = modules["transformers"].BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
                model_init_kwargs["quantization_config"] = quantization_config
            report(24, "Loading base model onto the selected GPU")
            model = modules["transformers"].AutoModelForCausalLM.from_pretrained(
                model_reference, **model_init_kwargs
            )
            if hasattr(model, "config"):
                model.config.use_cache = False

        training_args = build_sft_training_args(
            config,
            modules["trl"].SFTConfig,
            has_validation=eval_dataset is not None,
        )

        class JobProgressCallback(modules["transformers"].TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if cancel_event is not None and cancel_event.is_set():
                    control.should_training_stop = True
                maximum = max(1, int(getattr(state, "max_steps", 1) or 1))
                current = int(getattr(state, "global_step", 0) or 0)
                report(min(94, 24 + int(70 * min(current / maximum, 1.0))),
                       f"Fine-tuning step {current:,} / {maximum:,}")
                return control

            def on_log(self, args, state, control, logs=None, **kwargs):
                values = logs or {}
                summary = " | ".join(
                    f"{key}={value:.5g}"
                    for key, value in values.items()
                    if isinstance(value, (int, float)) and math.isfinite(float(value))
                )
                if summary:
                    maximum = max(1, int(getattr(state, "max_steps", 1) or 1))
                    current = int(getattr(state, "global_step", 0) or 0)
                    percent = min(94, 24 + int(70 * min(current / maximum, 1.0)))
                    report(percent, summary)
                return control

        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "processing_class": tokenizer,
            "callbacks": [JobProgressCallback()],
        }
        if config.backend == "trl":
            trainer_kwargs["peft_config"] = peft_config

        report(24, "Initialising TRL supervised fine-tuning trainer")
        trainer = modules["trl"].SFTTrainer(**trainer_kwargs)
        _check_cancel(cancel_event)
        report(25, "Starting supervised fine-tuning")
        train_result = trainer.train()

        if cancel_event is not None and cancel_event.is_set():
            interrupted_dir = output_dir / "adapter-interrupted"
            trainer.save_model(str(interrupted_dir))
            tokenizer.save_pretrained(str(interrupted_dir))
            manifest["status"] = "cancelled"
            manifest["artifacts"] = {"partial_adapter": str(interrupted_dir)}
            save_finetuning_manifest(manifest, manifest_path)
            raise InterruptedError(
                f"Fine-tuning cancelled. A partial adapter was saved to {interrupted_dir}."
            )

        adapter_dir = output_dir / "adapter"
        report(96, "Saving separate LoRA adapter and tokenizer")
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        trainer.save_state()
        adapter_weights = list(adapter_dir.glob("adapter_model.*"))
        if not (adapter_dir / "adapter_config.json").is_file() or not adapter_weights:
            raise RuntimeError("The trainer did not produce a PEFT adapter. The base model was not modified.")

        manifest["status"] = "completed"
        manifest["adapter_path"] = str(adapter_dir)
        manifest["global_step"] = int(getattr(trainer.state, "global_step", 0))
        manifest["metrics"] = _json_safe(getattr(train_result, "metrics", {}))
        manifest["log_history"] = _json_safe(getattr(trainer.state, "log_history", [])[-1000:])
        save_finetuning_manifest(manifest, manifest_path)
        report(100, "Fine-tuning complete; adapter and provenance manifest saved")
        return {
            "run_dir": str(output_dir),
            "adapter_dir": str(adapter_dir),
            "manifest_path": str(manifest_path),
            "global_step": manifest["global_step"],
            "metrics": manifest["metrics"],
        }
    except InterruptedError:
        if manifest is not None:
            manifest["status"] = "cancelled"
            save_finetuning_manifest(manifest, manifest_path)
        raise
    except Exception as exc:
        if manifest is not None:
            manifest["status"] = "failed"
            manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
            save_finetuning_manifest(manifest, manifest_path)
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            raise RuntimeError(
                "Fine-tuning ran out of GPU memory. Reduce sequence length or batch size, "
                "increase gradient accumulation, enable gradient checkpointing, or use "
                "a compatible QLoRA backend. The base model remains unchanged."
            ) from exc
        raise
    finally:
        trainer = tokenizer = manifest = model = train_dataset = eval_dataset = None
        training_args = peft_config = quantization_config = model_init_kwargs = None
        trainer_kwargs = train_result = model_config = capabilities = properties = None
        gc.collect()
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
