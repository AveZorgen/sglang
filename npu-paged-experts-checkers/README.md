# Ascend Paged Experts: standalone validation for PR #51878

This folder is published only on the sibling validation branch. It is not part of
PR #51878. Run with the Python environment and checkout used to serve the model.
The scripts use the rebased PR interfaces, not the RSS branch's removed `host_alloc`
hook.

JSON reports include failures, source SHA, worktree status, runtime Python diff hash,
torch/torch_npu versions, and allocator/visibility settings. Layer and memory reports
also include NPU name and `npu-smi info`. Model reports preserve server commands,
resolved server info, logs, token IDs, logprobs, and paging traces. Results from dirty
source must be identified separately from measurements of the published PR commit.

## Setup on the NPU machine

From this validation branch checkout root:

```bash
git status --short --branch
git rev-parse HEAD
export PYTHONPATH="$PWD/python"
export SGLANG_CACHE_DIR=/tmp/pr51878-validation-cache
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
CHECKERS="$PWD/npu-paged-experts-checkers"
RESULTS=../pr51878-validation-results
mkdir -p "$RESULTS"
```

Select the NPU with the usual Ascend visibility environment before starting Python.
Layer and memory scripts use visible device 0 by default; `--device` changes it.
Model servers run TP=EP=PP=DP=1 on the default visible device.

Keep the allocator setting identical across reference and paged runs. To reproduce
the PR's torch-host-allocator configuration:

```bash
export SGLANG_HICACHE_HOST_MEM_BACKEND=torch
```

Leaving this unset tests the checkout's default, which may be ACL. The scripts record
this choice and do not silently substitute an allocator. Instrumented runs establish
correctness and memory accounting, not serving performance.

## 1. Synthetic correctness

```bash
python "$CHECKERS/check_layer.py" --output "$RESULTS/layer.json"
```

Uses real Ascend MoE kernels with the production `AscendRunnerContract`,
`EagerExecutor`, `HostExpertStore`, and LRU planner. A small adapter supplies the
normal runner weight payload. It does not replace kernels or paging logic and does
not exercise checkpoint loading (the model check covers that).

Fixed BF16 ND experts: E=16, K=4, top-k=2, hidden=256, intermediate=128. The route
sequence asserts initial/repeated hits, cold misses and evictions, reloading evicted
experts, four waves, partial/complete padding, and single-token decode. Initial slots
hold experts 0..3, matching the production LRU policy.

Every step compares paged and unpaged outputs and verifies copied rows plus final
resident rows exactly. Routing weights are nonuniform. The caller applies routed
scaling 2.5 once, matching Ascend's contract. The report includes repeatability,
wave plans, page-ins, transferred bytes, and isolated synchronized page-in time.
That timing includes submission/synchronization overhead and excludes row comparisons;
it is not exposed serving miss latency.

Defaults `atol=0.002, rtol=0.02` are provisional BF16 elementwise bounds, not a
hardware-validated accuracy claim. The checker records unpaged repeatability before
each comparison and never expands its threshold from paged errors. Override with
`--atol`/`--rtol` only with a documented numerical reason. All-padding output must
be exactly zero. Dropping later waves and skipping W2 page-ins must each be detected.

## 2. Memory and allocator accounting

Start small:

```bash
python "$CHECKERS/check_memory.py" --output "$RESULTS/memory-small.json"
```

Starts a fresh worker per K, warms both allocators, then measures production host
stores and BF16 ND slot tables. Touches all host pages, checks pinning, pages every
slot in, and verifies its contents. Counts unique underlying storage: exactly E host
rows and K device rows. Checks constant host storage and linear device storage across
K. Reports RSS, VmLck/VmPin, available pinned-allocator counters, and device
allocated/reserved/peak bytes separately from tensor bytes.

Device snapshots and peaks are captured after page-in, before row-verification
temporaries. Allocation deltas can include rounding and are not forced to equal tensor
bytes. Peaks include the warmed NPU context's current allocations.

For Qwen3.5-35B-A3B expert shapes, print the budget first:

```bash
python "$CHECKERS/check_memory.py" --dry-run \
  --experts 256 --ks 64 128 --layers 40 --hidden 2048 --intermediate 512 \
  --output "$RESULTS/memory-budget.json"
```

This needs **60 GiB of pinned host tensor storage** in each worker, plus allocator
overhead and other process memory. Device expert storage is 15 GiB at K=64 and
30 GiB at K=128. Only run when those resources are available:

```bash
python "$CHECKERS/check_memory.py" \
  --experts 256 --ks 64 128 --layers 40 --hidden 2048 --intermediate 512 \
  --output "$RESULTS/memory-qwen.json"
```

Run the non-power-of-two host allocation probe separately:

```bash
python "$CHECKERS/check_memory.py" \
  --experts 17 --ks 4 8 --hidden 2048 --intermediate 512 \
  --output "$RESULTS/memory-rounding.json"
```

Its host tensors request 68+34=102 MiB. Per-allocation power-of-two rounding would
reserve 128+64=192 MiB. RSS may omit untouched slack; compare allocator counters
when available. VmLck/VmPin are driver-dependent. Missing allocator counters are
explicitly marked as incomplete accounting even when storage checks pass.

These are isolated weight-store measurements, **not whole-model peak HBM or RSS**.
Include an E-slot reference with `--ks 64 128 256` only if it fits.

## 3. Full-model baseline, then paged comparison

Reference mode disables Paged Experts and uses 20 GiB of generic CPU offload by
default. Set `--reference-cpu-offload-gb 0` if the unpaged model fits. Both modes must
receive the same `--model`, shared extra arguments, and prompt/count settings.
The model defaults to Qwen/Qwen3.5-35B-A3B; a local checkpoint path also works.

```bash
python "$CHECKERS/check_model.py" reference \
  --output-dir "$RESULTS/reference"
```

Generates 64 tokens for four short prompts and one long prompt, then repeatedly
scores each fixed reference continuation. Inspect `reference/baseline.json`:
`noise_max_abs` is the maximum logprob variation across repeat scores. Select and
document an absolute logprob tolerance **before** running the paged comparison.
There is deliberately no automatically chosen full-model tolerance.

```bash
LOGPROB_ATOL=0.01  # Example only: replace with your justified tolerance.
python "$CHECKERS/check_model.py" paged \
  --baseline "$RESULTS/reference/baseline.json" \
  --logprob-atol "$LOGPROB_ATOL" --ks 64 128 \
  --output-dir "$RESULTS/paged"
```

If the checkpoint needs explicit attention/MoE backends, pass the same list in both
commands, for example:

```text
--extra-args-json '["--attention-backend", "ascend", "--moe-runner-backend", "ascend"]'
```

The script pins single-NPU/eager settings and rejects attempts to override them
through extra arguments. It compares source SHA/diff hash, torch/torch_npu versions,
allocator/visibility settings, and shared server arguments with the baseline. Use the
same immutable checkpoint and hardware/software stack; weight files are not hashed.

Every comparison scores the **same reference token continuation**, so a greedy
divergence cannot silently compare different subsequent distributions. Greedy token
agreement is reported separately. A pass means fixed-continuation logprobs satisfy
the supplied bound; it does not necessarily mean greedy IDs were identical.

The long prompt must show observed multi-wave prefill, with K<E. External
`hooks/sitecustomize.py` instruments the production executor in spawned workers and
saves JSONL traces. Missing instrumentation or no observed multi-wave prefill fails.
If routes never exceed capacity, use smaller K or change `--long-repeats` identically
in a fresh reference/paged run.

Servers launch sequentially, with logs saved and process groups terminated on exit.
Use fresh output directories for reruns. If CPU offload cannot serve the checkpoint,
preserve the failure and report the reference comparison as blocked; cross-K agreement
does not replace it.

## Existing regressions and checker self-tests

From the checkout, using the intended environment:

```bash
python "$CHECKERS/test_checkers.py"
python test/registered/unit/layers/moe/paged_experts/test_paged_experts.py -f
python test/registered/unit/layers/moe/paged_experts/test_expert_cache.py -f
```

Checker self-tests cover the production LRU schedule, storage deduplication, failed
report persistence, reference-continuation scoring, and external tracing. They do
not execute NPU kernels or launch a full model.

CUDA regressions still need CUDA hardware or approved CI. Existing files include
the unit tests above, `test/registered/kernels/ops/moe/test_paged_experts_kernels.py`,
and `test/registered/e2e/moe/test_paged_experts.py`. NPU results do not replace them.

## PR reporting

| Gate | Evidence |
| --- | --- |
| Synthetic correctness | Layer cases, fixed tolerance, baseline noise, both negative controls detected |
| Host memory | E rows, tensor bytes, pinned status, RSS/allocator deltas; missing counters disclosed |
| Device capacity | Measured slot storage and allocation deltas at each K; K/E comparison |
| Model smoke/parity | Checkpoint, source SHA/diff, common backends, greedy agreement, fixed-continuation error/noise/tolerance, observed multi-wave prefill |
| CPU/CUDA regressions | Commands or CI links and actual pass/skip/failure results |

Scripts and commands are reproducibility material, not proof of a pass until run on
the target hardware.
