# Tool-Use Training and Runtime

## Objective

A tool-capable model should reliably decide when a tool is needed, choose the correct tool, construct valid arguments, interpret results and continue the conversation. It should also know when not to call a tool.

## Training representation

Use a structured conversation format that preserves:
- system and user messages;
- assistant reasoning-independent visible content;
- assistant tool-call intent and structured arguments;
- tool name and call identifier;
- tool result;
- assistant response after the result.

Do not flatten tool calls and tool responses into ambiguous prose. Backend serializers must preserve the semantics of the chosen base model's chat template.

## Training curriculum

1. Basic tool selection versus answering directly.
2. Correct function selection among similar tools.
3. Valid arguments conforming to JSON schema.
4. Required-field and type handling.
5. Tool response interpretation.
6. Multi-step and dependent tool calls.
7. Recovering from tool errors and unavailable tools.
8. Refusal or confirmation when permission is missing.
9. Avoiding unnecessary, duplicate or unsafe calls.

Include negative and ambiguous examples so the model learns restraint, not just call frequency.

## Runtime architecture

The model does not execute tools directly.

**Model output → parser → schema validation → policy/permission check → optional user approval → tool adapter → result validation → conversation continuation.**

The broker owns execution and audit records. A malformed or unrecognised call is rejected safely.

## Security controls

- Explicit allowlist of available tools.
- JSON Schema validation for arguments.
- Per-tool permissions and least privilege.
- Timeouts, output-size limits and cancellation.
- Path restrictions for file operations.
- Network restrictions where applicable.
- Secret redaction from tool results and logs.
- Human approval for destructive, costly, privacy-sensitive or externally consequential actions.
- Audit trail of request, decision, execution and result.
- No shell execution merely because model text resembles a command.

The initial tool set should be small and low-risk. Add file, browser, shell or system-control capabilities only after the broker and permission model are tested.

## Evaluation

Measure:
- tool-needed decision precision/recall;
- tool selection accuracy;
- argument exact match and schema validity;
- execution success;
- multi-step task completion;
- recovery after errors;
- unnecessary call rate;
- policy violation rate.

Use a fixed held-out suite and manually inspect failures. BFCL is a useful external reference for function-calling evaluation, but local task-specific evaluation remains essential.


## Implemented runtime foundation

The current core package is `model_forge.tools`. It provides:
- a registry of explicitly registered Python handlers and model-facing function definitions;
- a parser for normalized OpenAI-compatible function-call envelopes;
- bounded validation for object, array, string, numeric, boolean and null JSON Schema types;
- exact permission checks and optional approval callbacks;
- per-call deadlines, cooperative cancellation and bounded result sizes;
- redaction of common secret-bearing keys and token patterns;
- JSONL audit records for decisions and execution outcomes.

This is intentionally a foundation, not a complete agent runtime. No model output is executed directly, no default shell or filesystem tools are registered, and the broker is not yet wired into a generation loop. Tool adapters must be added individually with least-privilege permissions and tests. The schema validator implements a documented safe subset rather than claiming complete JSON Schema compliance.


## Conversation orchestration and local Ollama

`ToolConversationRuntime` provides a bounded orchestration loop around a generation adapter. It:
- exposes only the registered tool definitions;
- parses an entire assistant tool-call batch before executing any call;
- routes each call through the broker with the caller's granted permissions and approval callback;
- returns structured success, denial, timeout or failure results as tool messages;
- rejects reused call IDs and enforces per-response, per-round and total-call limits;
- stops before dispatch when cancellation is signalled.

`OllamaGenerationAdapter` implements the normalized generation interface using Ollama's local `/api/chat` endpoint. Install the optional HTTP client extra with:

```powershell
python -m pip install -e ".[ollama-runtime]"
```

Then construct the adapter with the local endpoint and model name, and pass it to `ToolConversationRuntime`. The adapter checks cancellation before and after the HTTP request; an in-flight synchronous HTTP request is bounded by its configured timeout, not forcibly interrupted. The runtime and adapter are covered by mocked tests. A real Ollama server/model smoke test remains required before this integration is considered production-ready.
