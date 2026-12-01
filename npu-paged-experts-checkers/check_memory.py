"""Measure production host-store and ND slot-table storage, one fresh process per K."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from common import delta, host_snapshot, init_npu, report, require, storage_bytes


def sizes(experts, slots, layers, hidden, intermediate):
    row_bytes = 3 * hidden * intermediate * 2  # BF16 gate/up and down weights.
    return layers * experts * row_bytes, layers * slots * row_bytes


def worker(args, result):
    result["environment"] = init_npu(args.device)
    import torch
    from sglang.srt.layers.moe.paged_experts.store import HostExpertStore, pinned_host

    device = f"npu:{args.device}"
    # Initialize both allocators before taking deltas. Release the warmup blocks.
    warm_host = pinned_host((1,), torch.bfloat16)
    warm_device = torch.ones(1, device=device)
    torch.npu.synchronize()
    del warm_host, warm_device
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    host_before = host_snapshot()
    device_before = {
        "allocated": torch.npu.memory_allocated(),
        "reserved": torch.npu.memory_reserved(),
    }
    rows = {
        "w13_weight": ((2 * args.intermediate, args.hidden), torch.bfloat16),
        "w2_weight": ((args.hidden, args.intermediate), torch.bfloat16),
    }
    stores, layers = [], []
    for _ in range(args.layers):
        store = HostExpertStore(rows, args.experts)
        layer = torch.nn.Module()
        for name, (shape, dtype) in rows.items():
            host = store.host[name]
            require(host.shape == (args.experts, *shape), f"Wrong host shape: {name}")
            require(host.is_pinned(), f"Unpinned host tensor: {name}")
            host.fill_(1)  # Fault in every requested page, without a second full copy.
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(args.worker_k, *shape, dtype=dtype, device=device),
                    requires_grad=False,
                ),
            )
        store.bind(layer, device_planned=False)
        store.page_in(layer, [(e, e) for e in range(args.worker_k)])
        stores.append(store)
        layers.append(layer)
    torch.npu.synchronize()
    host_after = host_snapshot()
    device_after = {
        "allocated": torch.npu.memory_allocated(),
        "reserved": torch.npu.memory_reserved(),
    }
    peak_allocated = torch.npu.max_memory_allocated()
    peak_reserved = torch.npu.max_memory_reserved()
    host_tensors = [t for store in stores for t in store.host.values()]
    slot_tensors = [p for layer in layers for p in layer.parameters()]
    expected_host, expected_device = sizes(
        args.experts, args.worker_k, args.layers, args.hidden, args.intermediate
    )
    actual_host, actual_device = (
        storage_bytes(host_tensors),
        storage_bytes(slot_tensors),
    )
    require(actual_host == expected_host, "Host storage does not hold exactly E rows")
    require(
        actual_device == expected_device, "Device storage does not hold exactly K rows"
    )
    for tensor in slot_tensors:
        require(tensor.shape[0] == args.worker_k, "Wrong device slot count")
        for row in tensor:
            require(bool((row == 1).all()), "Page-in did not fill every slot")
    torch.npu.synchronize()
    result.update(
        scope="Isolated production HostExpertStore and BF16 ND slot tables; not whole-model serving memory",
        E=args.experts,
        K=args.worker_k,
        K_over_E=args.worker_k / args.experts,
        host_expected_bytes=expected_host,
        host_storage_bytes=actual_host,
        device_expected_bytes=expected_device,
        device_storage_bytes=actual_device,
        host_before=host_before,
        host_after=host_after,
        host_delta=delta(host_before, host_after),
        device_before=device_before,
        device_after=device_after,
        device_peak_allocated=peak_allocated,
        device_peak_reserved=peak_reserved,
        all_host_tensors_pinned=True,
        pinned_allocator_counters_available="allocated_bytes.current" in host_before
        and "allocated_bytes.current" in host_after,
    )
    result["device_delta"] = delta(device_before, result["device_after"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=128)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", default="memory.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-k", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.experts, args.layers, args.hidden, args.intermediate, *args.ks) < 1:
        parser.error("all dimensions must be positive")
    if any(k > args.experts for k in args.ks) or (
        args.worker_k is not None and not 1 <= args.worker_k <= args.experts
    ):
        parser.error("K must be between 1 and E")
    os.environ["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] = "1"
    with report(args.output, "memory", args) as result:
        if args.dry_run:
            result["status"] = "dry_run"
            result["sizes"] = [
                {
                    "K": k,
                    "host_bytes": sizes(
                        args.experts, k, args.layers, args.hidden, args.intermediate
                    )[0],
                    "device_bytes": sizes(
                        args.experts, k, args.layers, args.hidden, args.intermediate
                    )[1],
                }
                for k in args.ks
            ]
        elif args.worker_k is not None:
            worker(args, result)
        else:
            require(
                len(set(args.ks)) >= 2,
                "Use at least two distinct K values to check scaling",
            )
            records = result["runs"] = []
            for k in dict.fromkeys(args.ks):
                output = (
                    Path(args.output)
                    .resolve()
                    .with_name(f"{Path(args.output).stem}-K{k}.json")
                )
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker-k",
                    str(k),
                    "--experts",
                    str(args.experts),
                    "--layers",
                    str(args.layers),
                    "--hidden",
                    str(args.hidden),
                    "--intermediate",
                    str(args.intermediate),
                    "--device",
                    str(args.device),
                    "--output",
                    str(output),
                ]
                completed = subprocess.run(command, check=False)
                record = (
                    json.loads(output.read_text())
                    if output.exists()
                    else {"status": "failed", "K": k}
                )
                records.append(record)
                require(
                    completed.returncode == 0 and record["status"] == "passed",
                    f"K={k}: worker failed; see {output}",
                )
            first = records[0]
            for row in records:
                require(
                    row["host_storage_bytes"] == first["host_storage_bytes"],
                    "Host storage changed with K",
                )
                require(
                    row["device_storage_bytes"] * first["K"]
                    == first["device_storage_bytes"] * row["K"],
                    "Device storage is not linear in K",
                )
            result["pinned_allocator_accounting"] = (
                "available"
                if all(row["pinned_allocator_counters_available"] for row in records)
                else "incomplete: RSS is not total pinned allocator usage"
            )


if __name__ == "__main__":
    main()
