"""Check rank-local loading, eager paging and the final reduction with real process groups."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.distributed import (
    destroy_distributed_environment,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.distributed.parallel_state import set_custom_all_reduce
from sglang.srt.layers.moe import MoeRunnerBackend, initialize_moe_config
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe
from sglang.srt.layers.moe.paged_experts import method as paging
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput, standard
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.runtime_context import SpawnRanks, get_context, get_exec, publish
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci

register_cpu_ci(est_time=45, suite="base-a-test-cpu")
register_npu_ci(est_time=90, suite="nightly-test-4-npu-a3", nightly=True)

EXPERTS, HIDDEN = 16, 64


def _expert_outputs(x, ids, gate, up, down):
    gate_values = torch.einsum("th,tkih->tki", x.float(), gate[ids].float())
    up_values = torch.einsum("th,tkih->tki", x.float(), up[ids].float())
    return torch.einsum(
        "tki,tkhi->tkh", F.silu(gate_values) * up_values, down[ids].float()
    )


def _cpu_runner(method, layer, moe_runner_config):
    method.runner = SimpleNamespace(
        config=moe_runner_config, runner_backend=MoeRunnerBackend.ASCEND
    )


def _cpu_apply(method, layer, dispatch_output):
    topk = dispatch_output.topk_output
    assert layer.w13_weight.shape[0] == method.runner.config.num_experts
    gate, up = layer.w13_weight.chunk(2, dim=1)
    entries = _expert_outputs(
        dispatch_output.hidden_states, topk.topk_ids, gate, up, layer.w2_weight
    )
    return StandardCombineInput(
        (entries * topk.topk_weights.unsqueeze(-1))
        .sum(1)
        .to(dispatch_output.hidden_states.dtype)
    )


def _layer(slots, top_k, fused, device):
    with (
        get_exec().moe.override(paged_experts_num_resident=slots),
        torch.device(device),
    ):
        return fused_moe.FusedMoE(
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=HIDDEN,
            layer_id=0,
            top_k=top_k,
            params_dtype=torch.bfloat16,
            reduce_results=True,
            use_weight_loader_fused=fused,
        )


def _check_paging(rank, ep_size, device):
    local_experts = EXPERTS // ep_size
    first = rank * local_experts
    local = slice(first, first + local_experts)
    gen = torch.Generator().manual_seed(7)
    checkpoint = [
        (torch.randn(EXPERTS, HIDDEN, HIDDEN, generator=gen) * 0.125).bfloat16()
        for _ in range(3)
    ]
    # A mapped checkpoint has non-resizable storage and can defer each row.
    gate, up, down = [
        torch.frombuffer(bytearray(w.numel() * 2), dtype=w.dtype).view_as(w).copy_(w)
        for w in checkpoint
    ]
    w13 = torch.cat((gate, up), dim=1)

    case = unittest.TestCase()
    with case.assertRaisesRegex(RuntimeError, "requires an explicit"):
        _layer(None, 2, False, device)
    with get_exec().moe.override(paged_experts_enable_disk=True):
        with case.assertRaisesRegex(
            RuntimeError, "does not support --paged-experts-enable-disk"
        ):
            _layer(2, 2, False, device)
    with get_exec().moe.override(enable_paged_experts=False):
        with case.assertRaisesRegex(ValueError, "not supported on Ascend NPU"):
            _layer(2, 2, False, device)

    for slots, top_k in ((local_experts, 2), (2, 2), (1, 1)):
        fused = slots == local_experts
        layer = _layer(slots, top_k, fused, device)
        method = layer.quant_method
        assert layer.dispatcher.num_experts == EXPERTS
        assert (
            layer.dispatcher.num_local_experts
            == layer.num_local_experts
            == local_experts
        )
        assert (
            method.runner.config.num_experts
            == method.runner.config.num_local_experts
            == slots
        )
        if fused:
            layer.w13_weight.weight_loader(layer.w13_weight, w13, "w13_weight", "w13")
            layer.w2_weight.weight_loader(layer.w2_weight, down, "w2_weight", "w2")
        else:
            for name, shard, weights in (
                ("w13_weight", "w1", gate),
                ("w13_weight", "w3", up),
                ("w2_weight", "w2", down),
            ):
                param = getattr(layer, name)
                for expert_id, weight in enumerate(weights):
                    param.weight_loader(param, weight, name, shard, expert_id=expert_id)
            assert method.loads.waiting
            assert set(method.loads._writes) == set(range(local_experts))

        method.process_weights_after_loading(layer)
        torch.testing.assert_close(method.store.host["w13_weight"], w13[local])
        torch.testing.assert_close(method.store.host["w2_weight"], down[local])
        assert layer.w13_weight.shape[0] == layer.w2_weight.shape[0] == slots

        # All routes on the last rank (other ranks are empty), and uneven
        # waves across ranks. Later steps revisit experts after eviction.
        route_sets = (
            [EXPERTS - 4, EXPERTS - 2, EXPERTS - 3, EXPERTS - 1],
            [0, EXPERTS - 1, 1, 2, 3, -1],
            [2, EXPERTS - 2, 2, 0],
        )
        for route_ids in route_sets:
            ids = torch.tensor(route_ids, dtype=torch.int32).reshape(-1, top_k)
            weights = torch.rand(ids.shape, generator=gen).bfloat16()
            x = torch.randn(ids.shape[0], HIDDEN, generator=gen).bfloat16()
            topk = StandardTopKOutput(weights.to(device), ids.to(device), None)
            out = layer(x.to(device), topk)
            entries = _expert_outputs(x, ids.clamp_min(0), gate, up, down)
            expected = (entries * weights.masked_fill(ids < 0, 0).unsqueeze(-1)).sum(1)
            torch.testing.assert_close(
                out.cpu().float(), expected, rtol=0.025, atol=0.02
            )


def _run(rank, ep_size, rendezvous, npu):
    device = "npu" if npu else "cpu"
    if npu:
        torch.npu.set_device(rank)
    torch.set_num_threads(1)
    with ExitStack() as stack:
        args = stack.enter_context(
            get_context().override_server_args(
                device=device,
                tp_size=ep_size,
                ep_size=ep_size,
                enable_paged_experts=True,
                load_format="safetensors",
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(), decode=PhaseConfig()
                ),
            )
        )
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1",
                    "SGLANG_USE_MESSAGE_QUEUE_BROADCASTER": "0",
                },
            )
        )
        if not npu:
            stack.enter_context(patch.object(fused_moe, "_is_npu", True))
            stack.enter_context(
                patch.object(standard, "get_device", return_value=device)
            )
            stack.enter_context(
                patch.object(paging, "accelerator_type", return_value="npu")
            )
            stack.enter_context(
                patch.object(
                    UnquantizedFusedMoEMethod, "create_moe_runner", _cpu_runner
                )
            )
            stack.enter_context(
                patch.object(UnquantizedFusedMoEMethod, "apply", _cpu_apply)
            )
            stack.enter_context(
                patch.object(UnquantizedFusedMoEMethod, "process_weights_after_loading")
            )
            stack.enter_context(
                patch.object(
                    HostExpertStore,
                    "_alloc",
                    lambda self, shape, dtype: torch.empty(shape, dtype=dtype),
                )
            )
        # Importing the real runner registers this automatically on Ascend.
        from sglang.srt.hardware_backend.npu.moe import paged_experts  # noqa: F401

        initialize_moe_config()
        set_custom_all_reduce(False)
        backend = "hccl" if npu else "gloo"
        init_distributed_environment(
            world_size=ep_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=rendezvous,
            backend=backend,
            timeout=60,
        )
        stack.callback(destroy_distributed_environment)
        initialize_model_parallel(backend=backend)
        _check_paging(rank, ep_size, device)


class TestPagedExpertsEP(unittest.TestCase):
    def test_paged_ep(self):
        npu = is_npu()
        for ep_size in (2, 4):
            with self.subTest(ep_size=ep_size), tempfile.TemporaryDirectory() as tmp:
                torch.multiprocessing.spawn(
                    _run,
                    args=(ep_size, (Path(tmp) / "rdzv").as_uri(), npu),
                    nprocs=ep_size,
                )


if __name__ == "__main__":
    unittest.main()
