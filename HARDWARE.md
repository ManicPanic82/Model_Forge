# Hardware Strategy

## Initial development target

The first target is a Windows workstation with:
- Intel Core i7-6700K;
- 32 GB system RAM;
- NVIDIA GTX 1660 with 6 GB VRAM;
- NVIDIA GTX 980 with 4 GB VRAM;
- CUDA 12.6 toolchain and a tested PyTorch CUDA environment.

This is the initial test machine, not a universal minimum specification.

## GPU roles

### GTX 1660: primary training device

The GTX 1660 has compute capability 7.5 and is the primary target for supported CUDA training experiments. Its 6 GB VRAM makes small-model fine-tuning and carefully configured QLoRA-style workflows the practical focus. Actual feasibility must be measured per model, sequence length, batch size, optimizer and backend.

### GTX 980: experimental secondary device

The GTX 980 has compute capability 5.2 and 4 GB VRAM. It is a legacy device and must be treated separately. Some current training stacks and optimised kernels require newer compute capabilities. In particular, Unsloth's published NVIDIA requirements have specified compute capability 7.0 or newer, which excludes this GPU from its supported path.

The GTX 980 may remain useful for compatible inference or carefully selected low-level experiments, but it is not a supported Unsloth training target.

## VRAM is not pooled

The 6 GB and 4 GB capacities do not become a single 10 GB memory pool. Multi-GPU training requires explicit model/data parallelism and inter-GPU communication, and can increase complexity and overhead. The initial product will use one selected GPU per training job. Multi-GPU scheduling is deferred until single-GPU workflows are robust.

## Hardware preflight

Before a job starts, report:
- GPU name, compute capability, total/free VRAM;
- driver and CUDA runtime information;
- PyTorch version and CUDA availability;
- backend availability and supported compute capability;
- model parameter count and weight dtype/quantisation;
- sequence length, batch size, gradient accumulation and expected activation cost;
- optimizer state and checkpoint overhead where estimable;
- estimated memory with a safety margin.

Memory estimates must be labelled estimates. Where possible, run a small allocation/forward-backward probe and record actual peak allocated and reserved memory.

## Small-GPU optimisation order

1. Select an appropriately small base model.
2. Use LoRA/QLoRA when supported and appropriate.
3. Reduce sequence length before resorting to unsafe memory tricks.
4. Use micro-batches with gradient accumulation.
5. Enable gradient checkpointing when its speed/memory trade-off is worthwhile.
6. Use mixed precision only when supported by the GPU and backend.
7. Use memory-efficient attention only when the exact kernel supports the device.
8. Save checkpoints deliberately and avoid retaining unnecessary copies.
9. Profile data loading, tokenisation and GPU work separately.

Do not promise that offloading or quantisation will make every configuration fit.

## Evidence-based training advice

The Training Advisor imports the JSON report produced by
`scripts/benchmark_matrix.py`. A measured record is eligible only when GPU name,
compute capability, parameter count, context length and precision match exactly.
The fastest eligible case is selected only if its measured peak allocation plus
a reserve (max of 512 MiB or 10% of physical VRAM) fits the currently reported
free memory. This is a guardrail, not a guarantee: PyTorch allocated memory does
not include every CUDA context, driver, desktop or third-party allocation.

For unmeasured configurations, Model Forge reports only a static training-state
floor: weights, gradients and Adam optimiser state. This excludes activations,
temporary workspaces, allocator fragmentation and data staging. Such a result is
labelled estimated and is never marked safe to launch.

Scratch Training Studio runs a disposable synthetic forward/backward/optimizer
step by default before a real run. The preflight measures the requested model,
context, batch, precision and activation-checkpointing path. It does not write
the user's model checkpoint; the random seed is reset before actual model
initialisation. If the requested shape fails, the preflight retries with activation checkpointing
and progressively smaller micro-batches. The first passing fallback is applied to
Training Studio and reported; if none passes, the real run is blocked with
recommendations to reduce context or free GPU memory.

## Device policy

The user explicitly selects or accepts the proposed device. The app must not silently move a job between GPUs mid-run. If automatic selection is enabled, show the chosen device and rationale before starting.

## Compatibility tiers

- **Supported:** exact combination passes automated smoke tests.
- **Experimental:** may work, but not covered by the stable compatibility promise.
- **Unsupported:** preflight blocks the operation and explains why.

A device can be supported for one backend and unsupported for another.


## Updated Windows quantisation finding

Current Hugging Face bitsandbytes documentation lists Windows x86-64 CUDA builds for CUDA 12.4-12.6 with sm60 and sm75 targets. NF4/FP4 and 8-bit optimiser/quantisation features list compute capability 6.0 or newer. This makes the GTX 1660 a plausible QLoRA device and excludes the GTX 980 from that supported path.

This is a documented compatibility target, not proof that every package combination works. Model Forge must test the exact Python, PyTorch, CUDA and bitsandbytes versions in an isolated environment before marking the backend supported.
