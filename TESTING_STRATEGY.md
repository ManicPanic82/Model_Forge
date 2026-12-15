# Testing Strategy

## Quality gates

Every phase must include automated tests and a demonstrable acceptance result. A UI that opens is not evidence that training, conversion or model quality works.

## Test layers

### Unit tests
- configuration validation;
- parameter and memory estimators;
- tokenizer and dataset normalisation;
- manifest hashing;
- state transitions;
- schema validation;
- registry metadata;
- export configuration validation.

### Integration tests
- SQLite migrations and repositories;
- dataset import from local fixtures;
- Hugging Face adapter with mocked network boundaries;
- job worker lifecycle and cancellation;
- backend adapter contracts;
- checkpoint save/resume;
- registry and export handoff.

### Training tests
- tiny deterministic scratch run;
- tiny SFT run where dependencies permit;
- loss finite and gradients valid;
- checkpoint reload;
- adapter reload;
- regression evaluation.

### Export tests
- artifact structure validation;
- converter invocation with pinned version;
- target-runtime load test;
- prompt/template smoke test;
- output comparison and quantisation regression report.

### Hardware-gated tests
- CUDA detection;
- single-batch forward/backward;
- peak memory sampling;
- backend capability checks;
- device-specific smoke tests.

Hardware tests must skip with a clear reason when the required device/backend is absent. They must not make ordinary CPU CI fail.

## Reproducibility

Capture random seeds and all run inputs. Reproducibility may be affected by nondeterministic kernels, hardware and library versions; reports must state the limits rather than promise bit-identical results universally.

## Performance tests

Measure rather than guess:
- tokens per second;
- examples per second;
- data-loader wait;
- GPU utilisation and memory;
- step time distribution;
- checkpoint duration;
- export duration and artifact size.

Store benchmark hardware and software context with every result. Avoid brittle pass/fail thresholds until a baseline has been measured.

## Failure testing

Test:
- insufficient VRAM;
- unsupported compute capability;
- missing optional backend;
- corrupted dataset row;
- disk full or inaccessible output directory;
- worker crash;
- cancellation during checkpointing;
- interrupted run and resume;
- malformed tool call;
- failed converter and failed runtime import.

Errors should preserve logs and job state and provide actionable recovery guidance.
