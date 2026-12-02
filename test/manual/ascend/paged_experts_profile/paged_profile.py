"""Diagnostic graph counters and a bounded serving NPU trace."""

import json
import os
import time
from pathlib import Path

import torch

_executors = []
_profiler = None
_decode_steps = 0
_directory = None


def instrument_executor(module):
    cls = module.AscendDeviceExecutor
    bind, run = cls.bind, cls.run

    def bind_profile(executor, layer):
        bind(executor, layer)
        r = executor.residency
        # Allocate outside the shared graph pool so every bucket writes the same stable buffer.
        executor._profile_buffer = torch.full(
            (4 + r.slot_expert.numel(),), -1, dtype=torch.int32, device=r.step.device
        )
        executor._profile_layer = getattr(layer, "layer_id", len(_executors))
        executor._profile_row_bytes = sum(
            h[0].nbytes for h in executor.store.host.values()
        )
        _executors.append(executor)

    def run_profile(executor, layer, dispatch_output):
        output = run(executor, layer, dispatch_output)
        r = executor.residency
        ids = dispatch_output.topk_output.topk_ids
        snapshot = executor._profile_buffer
        snapshot[:1].copy_(r.step)
        snapshot[1:2].copy_(r.count)
        snapshot[2].fill_(ids.shape[0])
        snapshot[3].fill_(ids.numel())
        snapshot[4 : 4 + ids.numel()].copy_(ids.flatten())
        return output

    cls.bind, cls.run = bind_profile, run_profile


def start_profile(runner):
    global _profiler, _directory

    import torch_npu

    from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler

    root = Path(os.environ["PAGED_EXPERTS_PROFILE_DIR"])
    _directory = root / f"worker-{os.getpid()}"
    _directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        pid=os.getpid(),
        model=getattr(runner.model_config, "model_path", None),
        device=torch.npu.get_device_name(),
        layers=[
            dict(
                layer=e._profile_layer,
                E=e.residency.expert_slot.numel(),
                K=e.residency.slot_expert.numel(),
                row_bytes=e._profile_row_bytes,
            )
            for e in _executors
        ],
        route_accounting="valid IDs in the captured padded route tensor",
        timing_scope="ModelRunner.forward including device completion; sampling is outside the step span",
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        requests=int(os.getenv("PAGED_EXPERTS_PROFILE_REQUESTS", "0")),
        skip=int(os.getenv("PAGED_EXPERTS_PROFILE_SKIP", "16")),
        steps=int(os.getenv("PAGED_EXPERTS_PROFILE_STEPS", "8")),
        instrumentation="captured post-MoE snapshot per layer; synchronization and counter read after each forward",
        environment={
            k: os.getenv(k)
            for k in (
                "SGLANG_MAMBA_SSM_DTYPE",
                "ASCEND_USE_FIA",
                "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
            )
        },
    )
    (_directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
    _profiler = torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        record_shapes=True,
        on_trace_ready=NPUTraceHandler.get_on_trace_ready(str(_directory)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            export_type=[torch_npu.profiler.ExportType.Text],
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        ),
    )
    _profiler.start()


def counters():
    rows = []
    for executor in _executors:
        stamp, misses, padded_tokens, routes, *ids = (
            executor._profile_buffer.cpu().tolist()
        )
        current_stamp = executor.residency.step.item()
        experts = executor.residency.expert_slot.numel()
        valid = {e for e in ids[:routes] if 0 <= e < experts}
        if (
            stamp != current_stamp
            or not 0 <= routes <= len(ids)
            or not 0 <= padded_tokens <= routes
            or not 0 <= misses <= len(valid)
        ):
            raise RuntimeError(
                f"Paged profile: stale or inconsistent captured counters for layer "
                f"{executor._profile_layer}: snapshot_step={stamp}, current_step={current_stamp}, "
                f"tokens={padded_tokens}, routes={routes}, misses={misses}, unique={len(valid)}"
            )
        rows.append(
            dict(
                layer=executor._profile_layer,
                stamp=stamp,
                padded_tokens=padded_tokens,
                routes=routes,
                unique_experts=len(valid),
                misses=misses,
                transferred_bytes=misses * executor._profile_row_bytes,
            )
        )
    return rows


def instrument_runner(module):
    forward = module.ModelRunner.forward
    skip = int(os.getenv("PAGED_EXPERTS_PROFILE_SKIP", "16"))
    steps = int(os.getenv("PAGED_EXPERTS_PROFILE_STEPS", "8"))
    requests = int(os.getenv("PAGED_EXPERTS_PROFILE_REQUESTS", "0"))
    if skip < 0 or steps < 1 or requests < 0:
        raise ValueError(
            "Paged profile requires skip >= 0, requests >= 0 and steps >= 1"
        )

    def forward_profile(runner, batch, *args, **kwargs):
        global _decode_steps, _profiler

        if not batch.forward_mode.is_decode() or not _executors:
            return forward(runner, batch, *args, **kwargs)
        if requests and batch.input_ids.numel() != requests:
            return forward(runner, batch, *args, **kwargs)
        _decode_steps += 1
        index = _decode_steps - skip - 1
        if not 0 <= index < steps:
            return forward(runner, batch, *args, **kwargs)
        if index == 0:
            torch.npu.synchronize()
            start_profile(runner)
        wall = time.perf_counter()
        with torch.profiler.record_function(f"paged_decode_step_{index}"):
            result = forward(runner, batch, *args, **kwargs)
            torch.npu.synchronize()
        wall_ms = (time.perf_counter() - wall) * 1000
        row = dict(
            step=index,
            live_tokens=batch.input_ids.numel(),
            replay=bool(result.can_run_graph),
            forward_wall_ms=wall_ms,
            layers=counters() if result.can_run_graph else [],
        )
        with (_directory / "steps.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
        if index == steps - 1:
            from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler

            NPUTraceHandler.stop_capture(_profiler, synchronize=True)
            _profiler = None
            (_directory / "capture_complete.json").write_text(
                json.dumps(dict(steps=steps))
            )
            print(f"Paged experts profile captured in {_directory}", flush=True)
        return result

    module.ModelRunner.forward = forward_profile
