"""Real Ascend runner versus unpaged execution through production eager paging."""

import argparse
import math
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

from common import init_npu, report, require

CASES = (
    ("initial_hits", [[0, 1], [2, 3]], 0, 1),
    ("repeat_hits", [[0, 1], [2, 3]], 0, 1),
    ("miss_and_evict", [[4, 5], [6, 7]], 4, 1),
    ("reload_evicted", [[0, 1], [2, 3]], 4, 1),
    ("four_waves", [[i, i + 1] for i in range(0, 16, 2)], 12, 4),
    ("mixed_padding", [[-1, -1], [12, -1], [2, 9]], None, 1),
    ("all_padding", [[-1, -1], [-1, -1]], 0, 1),
    ("decode", [[14, 15]], None, 1),
)


def routes(torch, ids, hidden, device, generator):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    return StandardDispatchOutput(
        hidden_states=torch.randn(len(ids), hidden, generator=generator).to(
            device=device, dtype=torch.bfloat16
        ),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_ids=torch.tensor(ids, dtype=torch.int32, device=device),
            topk_weights=(0.2 + 0.6 * torch.rand(len(ids), 2, generator=generator)).to(
                device
            ),
            router_logits=None,
        ),
    )


def errors(torch, actual, expected, atol, rtol):
    a, b = actual.float(), expected.float()
    require(
        bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "Nonfinite output"
    )
    diff = (a - b).abs()
    return {
        "max_abs": diff.max().item(),
        "rms": diff.square().mean().sqrt().item(),
        "max_scaled": (diff / (atol + rtol * b.abs())).max().item(),
        "passed": bool(torch.all(diff <= atol + rtol * b.abs())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=128)
    parser.add_argument("--atol", type=float, default=0.002)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--output", default="layer.json")
    args = parser.parse_args()
    if (
        min(args.hidden, args.intermediate) <= 0
        or not math.isfinite(args.atol)
        or not math.isfinite(args.rtol)
        or args.atol <= 0
        or args.rtol < 0
    ):
        parser.error("dimensions and atol must be positive; rtol must be nonnegative")
    os.environ["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] = "1"
    with report(args.output, "synthetic_ascend", args) as result:
        result["environment"] = init_npu(args.device)
        # Load configuration before the runner's backend registration imports.
        import sglang.srt.configs.model_config  # noqa: F401
        import torch
        from sglang.srt.hardware_backend.npu.moe.paged_experts import (
            AscendRunnerContract,
        )
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.paged_experts import executor as executor_module
        from sglang.srt.layers.moe.paged_experts.executor import EagerExecutor
        from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy
        from sglang.srt.layers.moe.paged_experts.runners import run_on_slots
        from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        device = f"npu:{args.device}"
        gen = torch.Generator().manual_seed(51018)
        rows = {
            "w13_weight": ((2 * args.intermediate, args.hidden), torch.bfloat16),
            "w2_weight": ((args.hidden, args.intermediate), torch.bfloat16),
        }
        store = HostExpertStore(rows, 16)
        full = {}
        for name, (shape, dtype) in rows.items():
            weight = torch.randn(16, *shape, generator=gen) / math.sqrt(shape[-1])
            store.host[name].copy_(weight.to(dtype))
            require(store.host[name].is_pinned(), f"{name} is not pinned")
            full[name] = store.host[name].to(device)

        def layer_with(weights):
            layer = torch.nn.Module()
            for name, weight in weights.items():
                layer.register_parameter(
                    name, torch.nn.Parameter(weight, requires_grad=False)
                )
            layer.num_local_experts = next(iter(weights.values())).shape[0]
            layer.w13_kernel = NPUUnquantMoEMethod()
            layer.w2_kernel = NPUUnquantMoEMethod()
            layer.moe_tp_size = layer.moe_ep_size = 1
            layer.moe_tp_rank = layer.moe_ep_rank = 0
            return layer

        reference = layer_with(full)
        paged = layer_with({name: weight[:4].clone() for name, weight in full.items()})
        store.bind(paged, device_planned=False)
        contract = AscendRunnerContract()
        config = MoeRunnerConfig(
            num_experts=16,
            num_local_experts=16,
            hidden_size=args.hidden,
            intermediate_size_per_partition=args.intermediate,
            top_k=2,
            params_dtype=torch.bfloat16,
            inplace=False,
            layer=reference,
            routed_scaling_factor=2.5,
        )
        ref_runner = MoeRunner(MoeRunnerBackend.ASCEND, config)
        paged_config = contract.runner_config(config, 4)
        paged_config.layer = paged
        page_runner = MoeRunner(MoeRunnerBackend.ASCEND, paged_config)

        def method(runner):
            def apply(layer, dispatch_output):
                quant = AscendQuantInfo(
                    w13_weight=layer.w13_weight, w2_weight=layer.w2_weight
                )
                return runner.run(dispatch_output, quant)

            return SimpleNamespace(apply=apply)

        ref_method, page_method = method(ref_runner), method(page_runner)

        def fresh_executor():
            store.page_in(paged, [(e, e) for e in range(4)])
            return EagerExecutor(
                base_method=page_method,
                store=store,
                policy=LRUPolicy(4),
                contract=contract,
                num_experts=16,
                routed_scaling_factor=2.5,
            )

        def ref_output(dispatch):
            # Match the executor's zero-weight treatment of padding, without paging.
            return (
                run_on_slots(
                    ref_method, reference, dispatch, dispatch.topk_output.topk_ids
                )
                * 2.5
            )

        inputs = [
            (name, routes(torch, ids, args.hidden, device, gen), misses, waves)
            for name, ids, misses, waves in CASES
        ]
        result["scope"] = (
            "Runner + eager executor + host store; checkpoint loading is covered by model checker"
        )
        result["tolerance"] = {
            "atol": args.atol,
            "rtol": args.rtol,
            "policy": "Fixed before comparison; never expanded from paged errors",
        }
        records = result["cases"] = []
        execute = fresh_executor()
        original_plan = executor_module.plan_waves
        original_copy = store.page_in
        with torch.inference_mode():
            for name, dispatch, expected_misses, expected_waves in inputs:
                references = [ref_output(dispatch).clone() for _ in range(3)]
                noise = max(
                    (x.float() - references[0].float()).abs().max().item()
                    for x in references[1:]
                )
                require(
                    noise <= args.atol,
                    f"{name}: baseline noise exceeds atol; calibrate first",
                )
                trace = {}

                def plan(**kwargs):
                    selected = kwargs["distinct"]
                    trace["distinct_experts"] = len(selected)
                    trace["resident_hits"] = sum(
                        e in execute.policy.resident for e in selected
                    )
                    waves = original_plan(**kwargs)
                    trace["waves"] = len(waves)
                    trace["loads"] = [
                        list(pair) for wave in waves for pair in wave.loads
                    ]
                    return waves

                def checked_copy(layer, loads):
                    torch.npu.synchronize()
                    start = time.perf_counter_ns()
                    original_copy(layer, loads)
                    torch.npu.synchronize()
                    trace["synchronized_page_in_ms"] = (
                        trace.get("synchronized_page_in_ms", 0)
                        + (time.perf_counter_ns() - start) / 1e6
                    )
                    for expert, slot in loads:
                        for tensor_name, host in store.host.items():
                            require(
                                torch.equal(
                                    getattr(layer, tensor_name)[slot].cpu(),
                                    host[expert],
                                ),
                                f"{name}: wrong {tensor_name} row for expert {expert}",
                            )

                with (
                    patch.object(executor_module, "plan_waves", side_effect=plan),
                    patch.object(store, "page_in", side_effect=checked_copy),
                ):
                    actual = execute.run(paged, dispatch).hidden_states * 2.5
                measured = errors(torch, actual, references[0], args.atol, args.rtol)
                record = {
                    "case": name,
                    "baseline_noise_max_abs": noise,
                    **trace,
                    **measured,
                }
                record["transferred_bytes"] = len(trace["loads"]) * sum(
                    host[0].numel() * host.element_size()
                    for host in store.host.values()
                )
                records.append(record)
                require(trace["waves"] == expected_waves, f"{name}: wrong wave count")
                if expected_misses is not None:
                    require(
                        len(trace["loads"]) == expected_misses,
                        f"{name}: wrong miss count",
                    )
                require(measured["passed"], f"{name}: paged output differs: {measured}")
                for expert, slot in execute.policy.resident.items():
                    for tensor_name, host in store.host.items():
                        require(
                            torch.equal(
                                getattr(paged, tensor_name)[slot].cpu(), host[expert]
                            ),
                            "Final resident rows differ",
                        )
                if name == "all_padding":
                    require(
                        bool((actual == 0).all()), "All-padding output must be zero"
                    )

            controls = result["negative_controls"] = []
            dispatch = inputs[4][1]
            expected = ref_output(dispatch)
            execute = fresh_executor()
            wave_calls = 0
            original_wave = contract.run_wave

            def drop_wave(**kwargs):
                nonlocal wave_calls
                wave_calls += 1
                partial = original_wave(**kwargs)
                return partial if wave_calls == 1 else torch.zeros_like(partial)

            with patch.object(contract, "run_wave", side_effect=drop_wave):
                broken = execute.run(paged, dispatch).hidden_states * 2.5
            controls.append(
                {
                    "mutation": "drop_later_waves",
                    "detected": not errors(
                        torch, broken, expected, args.atol, args.rtol
                    )["passed"],
                }
            )
            execute = fresh_executor()

            def skip_w2(layer, loads):
                for expert, slot in loads:
                    layer.w13_weight[slot].copy_(
                        store.host["w13_weight"][expert], non_blocking=True
                    )

            with patch.object(store, "page_in", side_effect=skip_w2):
                broken = execute.run(paged, dispatch).hidden_states * 2.5
            controls.append(
                {
                    "mutation": "skip_w2_page_in",
                    "detected": not errors(
                        torch, broken, expected, args.atol, args.rtol
                    )["passed"],
                }
            )
            require(
                all(c["detected"] for c in controls),
                "A negative control escaped detection",
            )


if __name__ == "__main__":
    main()
