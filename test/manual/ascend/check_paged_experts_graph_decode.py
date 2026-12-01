"""Compare model decode from the same paged prefill on one NPU.

Use the same model, K, dtype, GDN and attention environment in fresh processes.
Source your installed CANN set_env.sh first so acl is importable, including
CANN's python/site-packages on PYTHONPATH. Keep that path when adding this checkout.
Set MODEL to the checkpoint and use these settings in both processes:

  export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
  export SGLANG_MAMBA_SSM_DTYPE=bfloat16
  export ASCEND_USE_FIA=1
  PYTHONPATH=python:"$PYTHONPATH" python test/manual/ascend/check_paged_experts_graph_decode.py \
    --model-path "$MODEL" --enable-paged-experts --paged-experts-num-resident 64 \
    --disable-shared-experts-fusion --dtype bfloat16 --disable-decode-cuda-graph \
    --disable-prefill-cuda-graph --write-eager /tmp/eager.json

Repeat with --compare-eager /tmp/eager.json and --cuda-graph-config
'{"decode":{"backend":"full"},"prefill":{"backend":"disabled"}}' in place of
the disable flags. Use --free-greedy on a fresh comparison to find the first
divergent token. Vary --requests for padding and overflow, and use
--prompt-file for the original long-prompt reproduction.
"""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.layers.moe.paged_experts.method import (
    PagedExpertsMoEMethod,
    _router_top_k,
)
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import PortArgs, ServerArgs


def state_digest(value):
    """Fingerprint a retraction snapshot in logical request order."""
    digest = hashlib.sha256()

    def update(part):
        if isinstance(part, torch.Tensor):
            data = part.cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(str((part.dtype, tuple(part.shape))).encode())
            digest.update(data.numpy())
        elif isinstance(part, msgspec.Struct):
            update(msgspec.structs.asdict(part))
        elif isinstance(part, dict):
            for key, child in sorted(part.items()):
                digest.update(key.encode())
                update(child)
        elif isinstance(part, (tuple, list)):
            for child in part:
                update(child)
        elif part is not None:
            raise TypeError(f"Unknown snapshot value {type(part)}")

    update(value)
    return digest.hexdigest()


def prefill(bench, reqs, layers):
    # Capture warmups may have evicted experts. Both runs start from canonical
    # slots, then use the real host planner for the entire prefill.
    with ExitStack() as context:
        for layer, method in layers:
            k = method.num_resident
            method.store.page_in(layer, [(i, i) for i in range(k)])
            method.policy = method.executor.policy = LRUPolicy(k)
            if method.device_executor is not None:
                method.device_executor.residency.store_from(method.policy)
                context.enter_context(patch.object(method, "device_executor", None))
        ids, _, batch = bench.extend(reqs)
    runner = bench.torch_runner
    pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    cache = []
    for req in reqs:
        row = req.kv.req_pool_idx
        tokens = pool.req_to_token[row, : len(req.origin_input_ids)]
        snapshot = allocator.get_cpu_copy(
            tokens, mamba_indices=req.kv.mamba_pool_idx, req_pool_index=row
        )
        mamba = req._mamba_pool_needing_backup(pool, allocator)
        extra = (
            mamba.get_cpu_copy(req.kv.mamba_pool_idx.unsqueeze(0))
            if mamba is not None and req.kv.holds_mamba
            else None
        )
        cache.append(state_digest((snapshot, extra)))
    residency = [
        list(map(list, method.policy.resident.items())) for _, method in layers
    ]
    return ids, batch, dict(cache=cache, residency=residency)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ServerArgs.add_cli_args(parser)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write-eager", type=Path)
    modes.add_argument("--compare-eager", type=Path)
    parser.add_argument("--free-greedy", action="store_true")
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--prompt-file", type=Path)
    args = parser.parse_args()
    if min(args.requests, args.steps) < 1:
        parser.error("requests and steps must be positive")
    if args.write_eager and (args.write_eager.exists() or args.free_greedy):
        parser.error("--write-eager needs a new file and a greedy reference run")
    from sglang.benchmark import one_batch

    server = ServerArgs.from_cli_args(args)
    server.resolve_once()
    one_batch._set_envs_and_config(server)
    ports = PortArgs.init_new(server)
    publish(
        server,
        role="scheduler",
        ranks=SpawnRanks(world_rank=0, gpu_id=server.base_gpu_id),
    )
    if server.tp_size != 1 or not server.enable_paged_experts:
        parser.error("use a single rank and --enable-paged-experts")
    if bool(args.write_eager) != cuda_graph_fully_disabled():
        parser.error(
            "disable both graphs to write the eager baseline, enable full decode to compare"
        )
    one_batch._init_process_global_configs()
    bench, tokenizer = one_batch.load_model(server, ports, server.base_gpu_id, 0)
    runner = bench.torch_runner
    layers = [
        (m, m.quant_method)
        for m in runner.model.modules()
        if isinstance(getattr(m, "quant_method", None), PagedExpertsMoEMethod)
    ]
    assert layers, "no paged layers"
    prompt = (
        args.prompt_file.read_text() if args.prompt_file else "The capital of France is"
    )
    tokens = tokenizer.encode(prompt)
    reqs = one_batch.prepare_synthetic_inputs_for_latency_test(
        args.requests, len(tokens), [tokens] * args.requests, args.steps + 1
    )
    ids, batch, boundary = prefill(bench, reqs, layers)
    inputs = dict(
        model=server.model_path,
        revision=server.revision,
        tokens=tokens,
        requests=args.requests,
        steps=args.steps,
        dtype=server.dtype,
        k=server.paged_experts_num_resident,
        env={
            key: os.getenv(key)
            for key in (
                "SGLANG_MAMBA_SSM_DTYPE",
                "ASCEND_USE_FIA",
                "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
            )
        },
    )
    first = ids.tolist()
    reference = (
        json.loads(args.compare_eager.read_text()) if args.compare_eager else None
    )
    if reference:
        assert inputs == reference["inputs"], "inconsistent model, input or environment"
        assert boundary == reference["boundary"], (
            "prefill KV/GDN or expert residency differs"
        )
        assert first == reference["first"], "prefill greedy tokens differ"
    steps = []
    forward = runner.forward
    max_diff = 0.0
    first_flip = None
    replays = 0
    for i in range(args.steps):
        expected = reference["steps"][i] if reference else None

        def observed(batch, *a, **kw):
            nonlocal replays
            result = forward(batch, *a, **kw)
            replays += int(result.can_run_graph)
            logp = result.logits_output.next_token_logits.float().log_softmax(-1)
            greedy = logp.argmax(-1)
            target = greedy if expected is None else greedy.new_tensor(expected["ids"])
            values = logp.gather(1, target[:, None]).flatten()
            assert values.isfinite().all(), "nonfinite decode logprob"
            steps.append(dict(ids=greedy.tolist(), logprobs=values.tolist()))
            return result

        with patch.object(runner, "forward", side_effect=observed):
            ids, _ = bench.decode(ids, batch)
        if expected is not None:
            if steps[-1]["ids"] != expected["ids"] and first_flip is None:
                first_flip = i + 1
            if not args.free_greedy:
                ids = ids.new_tensor(expected["ids"])
                max_diff = max(
                    max_diff,
                    max(
                        abs(x - y)
                        for x, y in zip(
                            steps[-1]["logprobs"], expected["logprobs"], strict=True
                        )
                    ),
                )
    assert len(steps) == args.steps
    print(
        json.dumps(
            dict(
                decode_steps=args.steps,
                replays=replays,
                first_decode_flip=first_flip,
                max_fixed_logprob_error=None if args.free_greedy else max_diff,
            )
        )
    )
    if args.write_eager:
        assert replays == 0
        with args.write_eager.open("x") as f:
            json.dump(
                dict(inputs=inputs, boundary=boundary, first=first, steps=steps), f
            )
    else:
        cap = min(
            method.num_resident // _router_top_k(layer) for layer, method in layers
        )
        assert replays == (args.steps if args.requests <= cap else 0), (
            "unexpected decode replay count"
        )
        assert first_flip is None and max_diff <= 0.3, "decode parity failed"


if __name__ == "__main__":
    main()
