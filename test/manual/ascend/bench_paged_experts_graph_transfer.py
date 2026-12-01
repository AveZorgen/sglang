"""Measure demand page-in for the Qwen3.5-35B-A3B BF16 expert row sizes.

PYTHONPATH=python:"$PYTHONPATH" python test/manual/ascend/bench_paged_experts_graph_transfer.py --slots 64

Each mode starts with experts 0..K-1. The same routes alternate between
two working sets. DMA uses the host LRU and the serving store's page_in.
The independent GEMM gives side-stream DMA an opportunity to overlap. The
consumer reads both tables on the compute stream before their slots are reused.
Source CANN set_env.sh before running. Sweep --gemm-size to vary the independent
compute duration, which is a synthetic workload. Compare its reported compute_ms
with transfer_ms when interpreting overlap.
"""

import argparse
import json
import math
import time
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.moe.paged_experts import AscendRunnerContract
from sglang.srt.layers.moe.paged_experts.residency import DeviceResidency, LRUPolicy
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.runtime_context import get_context

ROWS = {"w13": ((1024, 2048), torch.bfloat16), "w2": ((2048, 512), torch.bfloat16)}


def stamp(stream):
    event = torch.npu.Event(enable_timing=True)
    event.record(stream)
    return event


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p / 100 * len(values)) - 1] for p in (50, 95)}


def check_reuse(store, layer, side, slots):
    """Reuse the same slots without a host barrier, then omit w2 as a negative control."""
    main = torch.npu.current_stream()
    snapshots = []
    for step in range(5):
        experts = [s + slots * (step % 2) for s in range(slots)]
        side.wait_stream(main)
        with torch.npu.stream(side):
            for name in ROWS:
                if step == 4 and name == "w2":
                    continue
                # Delay the final table while the consumer is queued on main.
                if name == "w2":
                    getattr(layer, name).zero_()
                for slot, expert in enumerate(experts):
                    getattr(layer, name)[slot].copy_(
                        store.host[name][expert], non_blocking=True
                    )
        main.wait_stream(side)
        snapshots.append({n: getattr(layer, n)[:, 0, 0].clone() for n in ROWS})
    for step, observed in enumerate(snapshots):
        start = (step % 2) * slots
        for name, values in observed.items():
            expected = store.host[name][start : start + slots, 0, 0]
            assert torch.equal(values.cpu(), expected) == (step != 4 or name != "w2")


def bench(mode, misses, store, slots, iterations, size):
    device = torch.device("npu", torch.npu.current_device())
    main, side = torch.npu.current_stream(), torch.npu.Stream()
    layer = SimpleNamespace(**{n: h[:slots].to(device) for n, h in store.host.items()})
    policy = LRUPolicy(slots)
    ids = torch.arange(slots, dtype=torch.int32, device=device)
    weights = torch.ones(slots, device=device)
    alternatives = [ids.clone(), ids.clone()]
    if misses:
        alternatives[1][-misses:] = torch.arange(slots, slots + misses, device=device)
    x = torch.randn((size, size), dtype=torch.bfloat16, device=device)
    work = torch.empty_like(x)
    torch.mm(x, x, out=work)
    graph = None
    samples = []
    try:
        if mode == "graph":
            state = DeviceResidency(2 * slots, slots, device)
            executor = AscendRunnerContract().make_device_executor(
                residency=state, store=store, base_method=None, routed_scaling_factor=1
            )
            executor.bind(layer)
            side.wait_stream(main)
            with torch.npu.stream(side):
                executor.prepare_routes(ids, weights)
            side.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=side, auto_dispatch_capture=True):
                run_ids, _ = executor.prepare_routes(ids, weights)
            main.wait_stream(side)
        torch.npu.synchronize()
        for i in range(iterations + 2):
            # A zero-miss replay immediately after the final replacement.
            repeat = i == iterations + 1
            routes = alternatives[(i if repeat else i + 1) % 2]
            ids.copy_(routes)
            if repeat and graph is not None:
                # A stale count must copy visibly wrong bytes on zero-after-full.
                state.src.copy_((state.slot_expert + slots) % (2 * slots))
                state.dst.copy_(alternatives[0])
            start = stamp(main)
            wall = time.perf_counter()
            copy_stream = side if mode == "side-dma" else main
            if graph is None:
                wave = policy.place(ids.tolist())
                host_plan_ms = (time.perf_counter() - wall) * 1000
                plan_ready = stamp(main)
                if copy_stream is side:
                    side.wait_event(plan_ready)
                with torch.npu.stream(copy_stream):
                    copy_start = stamp(copy_stream)
                    store.page_in(layer, wave.loads)
                    copy_end = stamp(copy_stream)
                indices = torch.tensor(
                    wave.slots, dtype=torch.int32, pin_memory=True
                ).to(device, non_blocking=True)
            else:
                plan_ready = copy_start = start
                graph.replay()
                copy_end = stamp(main)
                indices = run_ids
            compute_start = stamp(main)
            torch.mm(x, x, out=work)
            compute_end = stamp(main)
            if copy_stream is side:
                main.wait_event(copy_end)
            observed = {
                n: getattr(layer, n)[:, 0, 0].index_select(0, indices.long())
                for n in ROWS
            }
            end = stamp(main)
            end.synchronize()
            wall_ms = (time.perf_counter() - wall) * 1000
            count = state.count.item() if graph is not None else len(wave.loads)
            assert count == (0 if repeat else misses)
            source = routes.cpu().long()
            for name, values in observed.items():
                assert torch.equal(values.cpu(), store.host[name][source, 0, 0])
            if i == 0 or repeat:
                # Check all transferred bytes and all untouched slots outside timing.
                residents = (
                    state.slot_expert.tolist()
                    if graph is not None
                    else sorted(policy.resident, key=policy.resident.get)
                )
                for name in ROWS:
                    for slot, expert in enumerate(residents):
                        assert torch.equal(
                            getattr(layer, name)[slot].cpu(), store.host[name][expert]
                        )
                continue
            begin, done = start.elapsed_time(copy_start), start.elapsed_time(copy_end)
            c0, c1 = start.elapsed_time(compute_start), start.elapsed_time(compute_end)
            overlap = max(0.0, min(done, c1) - max(begin, c0))
            sample = dict(
                wall_ms=wall_ms, compute_ms=c1 - c0, exposed_plan_copy_ms=done - overlap
            )
            if graph is None:
                sample.update(
                    host_plan_ms=host_plan_ms,
                    queue_ms=plan_ready.elapsed_time(copy_start),
                    transfer_ms=done - begin,
                )
                if misses and done > begin:
                    sample["overlap_fraction"] = overlap / (done - begin)
            else:
                sample["graph_plan_gather_ms"] = done
            samples.append(sample)
        if mode == "side-dma":
            check_reuse(store, layer, side, slots)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
    return {
        k: percentiles([s[k] for s in samples if k in s]) for k in set().union(*samples)
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--gemm-size",
        type=int,
        default=1024,
        help="Square synthetic GEMM dimension; sweep this to vary overlap opportunity.",
    )
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if min(args.slots, args.iterations, args.gemm_size) < 1:
        parser.error("slots, iterations and gemm-size must be positive")
    import torch_npu
    import triton

    torch.npu.set_device(args.device)
    print(
        json.dumps(
            dict(
                args=vars(args),
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
                triton=triton.__version__,
                device=torch.npu.get_device_name(),
                row_shapes={name: shape for name, (shape, _) in ROWS.items()},
            )
        )
    )
    for backend, modes in (
        ("disabled", ("dma", "side-dma")),
        ("full", ("mapped-dma", "graph")),
    ):
        config = CudaGraphConfig.from_dict(
            {"decode": {"backend": backend}, "prefill": {"backend": "disabled"}}
        )
        with get_context().override_server_args(cuda_graph_config=config):
            store = HostExpertStore(ROWS, 2 * args.slots)
            rng = torch.Generator().manual_seed(0)
            for host in store.host.values():
                host.random_(generator=rng)
                for expert, row in enumerate(host):
                    row[0, 0] = 1 if expert < args.slots else 2
            del host, row
            row_bytes = sum(h[0].nbytes for h in store.host.values())
            for mode in modes:
                for misses in sorted({0, 1, args.slots}):
                    results = bench(
                        mode, misses, store, args.slots, args.iterations, args.gemm_size
                    )
                    print(
                        json.dumps(
                            dict(
                                mode=mode,
                                misses=misses,
                                payload_bytes=misses * row_bytes,
                                host_payload_bytes=2 * args.slots * row_bytes,
                                **results,
                            )
                        ),
                        flush=True,
                    )
            del store


if __name__ == "__main__":
    main()
