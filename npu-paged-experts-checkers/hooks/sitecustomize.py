"""Opt-in checker instrumentation inherited by spawned SGLang Python workers."""

import importlib.abc
import importlib.machinery
import json
import os
import sys
import time

TARGET = "sglang.srt.layers.moe.paged_experts.executor"


class TraceLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        original = module.EagerExecutor._run_waves

        def traced(executor, layer, dispatch_output, waves, routed, topk_ids):
            output = original(executor, layer, dispatch_output, waves, routed, topk_ids)
            row = {
                "pid": os.getpid(),
                "time_ns": time.time_ns(),
                "layer": getattr(layer, "layer_id", None),
                "tokens": dispatch_output.hidden_states.shape[0],
                "E": executor.num_experts,
                "K": executor.policy.num_slots,
                "waves": len(waves),
                "loads": sum(len(w.loads) for w in waves),
                "distinct_experts": sum(n > 0 for n in routed[: executor.num_experts]),
            }
            fd = os.open(
                os.environ["PAGED_CHECK_TRACE"],
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                os.write(fd, (json.dumps(row) + "\n").encode())
            finally:
                os.close(fd)
            return output

        module.EagerExecutor._run_waves = traced


class TraceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == TARGET:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = TraceLoader(spec.loader)
            return spec
        return None


if os.environ.get("PAGED_CHECK_TRACE"):
    sys.meta_path.insert(0, TraceFinder())
