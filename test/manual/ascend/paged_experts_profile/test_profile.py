"""CPU checks for graph snapshots, trace attribution and profiler windows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import paged_profile
import torch
from paged_profile import counters, instrument_executor, instrument_runner
from summarize import summarize, union_us


class TestProfile(unittest.TestCase):
    def tearDown(self):
        paged_profile._executors.clear()
        paged_profile._decode_steps = 0
        paged_profile._profiler = None
        paged_profile._directory = None

    def test_stable_buffer_survives_bucket_changes_and_lower_residency_stamp(self):
        class Executor:
            def bind(self, layer):
                pass

            def run(self, layer, dispatch):
                return "output"

        instrument_executor(SimpleNamespace(AscendDeviceExecutor=Executor))
        executor = Executor()
        executor.store = SimpleNamespace(
            host={"w": torch.empty(16, 2, dtype=torch.bfloat16)}
        )
        executor.residency = SimpleNamespace(
            step=torch.tensor([100], dtype=torch.int32),
            count=torch.tensor([1], dtype=torch.int32),
            expert_slot=torch.empty(16),
            slot_expert=torch.empty(8),
        )
        executor.bind(SimpleNamespace(layer_id=3))
        address = executor._profile_buffer.data_ptr()
        for stamp, ids, unique in (
            (100, [[1, 1], [-1, 16], [3, 5], [7, 9]], 5),
            (10, [[2, 2]], 1),
            (11, [[2, 3], [4, 5], [6, 7], [8, 9]], 8),
            (12, [[2, 3], [4, 5]], 4),
        ):
            with self.subTest(stamp=stamp, tokens=len(ids)):
                executor.residency.step.fill_(stamp)
                dispatch = SimpleNamespace(
                    topk_output=SimpleNamespace(topk_ids=torch.tensor(ids))
                )
                self.assertEqual(executor.run(None, dispatch), "output")
                row = counters()[0]
                self.assertEqual(executor._profile_buffer.data_ptr(), address)
                self.assertEqual(row["stamp"], stamp)
                self.assertEqual(row["unique_experts"], unique)
                self.assertEqual(row["routes"], 2 * len(ids))
                self.assertEqual(row["padded_tokens"], len(ids))
                self.assertEqual(row["transferred_bytes"], 4)
        executor.residency.step.fill_(13)
        with self.assertRaisesRegex(
            RuntimeError, "layer 3.*snapshot_step=12, current_step=13"
        ):
            counters()
        executor.residency.step.fill_(12)
        executor._profile_buffer[1] = 9
        with self.assertRaisesRegex(RuntimeError, "misses=9"):
            counters()

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
    )
    def test_shared_graph_pool_and_replay_eager_replay(self):
        class Executor:
            def bind(self, layer):
                pass

            def run(self, layer, dispatch):
                self.residency.step.add_(1)
                self.residency.count.fill_(1)
                return dispatch.topk_output.topk_ids + 1

        from sglang.srt.layers.moe.paged_experts.residency import DeviceResidency

        instrument_executor(SimpleNamespace(AscendDeviceExecutor=Executor))
        executor = Executor()
        executor.residency = DeviceResidency(16, 8, "npu:0")
        executor.store = SimpleNamespace(
            host={"w": torch.empty(16, 2, dtype=torch.bfloat16)}
        )
        executor.bind(SimpleNamespace(layer_id=3))
        pool = torch.npu.graph_pool_handle()
        stream = torch.npu.Stream()
        graphs = {}
        try:
            for bs in (4, 2, 1):
                ids = torch.ones((bs, 2), dtype=torch.int32, device="npu:0")
                dispatch = SimpleNamespace(topk_output=SimpleNamespace(topk_ids=ids))
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    executor.run(None, dispatch)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                graphs[bs] = (graph, ids)
                with torch.npu.graph(
                    graph, pool=pool, stream=stream, auto_dispatch_capture=True
                ):
                    executor.run(None, dispatch)
                torch.npu.current_stream().wait_stream(stream)
            for bs in (4, 1, 2, 4):
                graph, ids = graphs[bs]
                ids.fill_(bs)
                graph.replay()
                torch.npu.synchronize()
                row = counters()[0]
                self.assertEqual(
                    (row["padded_tokens"], row["routes"], row["unique_experts"]),
                    (bs, 2 * bs, 1),
                )
                # Eager work advances residency between replays of different buckets.
                executor.run(
                    None, SimpleNamespace(topk_output=SimpleNamespace(topk_ids=ids))
                )
            torch.npu.synchronize()
        finally:
            torch.npu.synchronize()
            for graph, _ in graphs.values():
                graph.reset()

    def test_only_selected_decode_window_starts_and_stops_profiler(self):
        class Runner:
            def forward(self, batch):
                return SimpleNamespace(can_run_graph=True)

        paged_profile._executors.append(object())
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                {
                    "PAGED_EXPERTS_PROFILE_SKIP": "1",
                    "PAGED_EXPERTS_PROFILE_STEPS": "2",
                    "PAGED_EXPERTS_PROFILE_REQUESTS": "4",
                },
            ),
            patch("paged_profile.start_profile") as start,
            patch("paged_profile.counters", return_value=[dict(layer=1)]),
            patch.object(
                torch, "npu", SimpleNamespace(synchronize=Mock()), create=True
            ),
            patch(
                "sglang.srt.observability.profile_analysis_npu.NPUTraceHandler.stop_capture"
            ) as stop,
        ):
            paged_profile._directory = Path(directory)
            instrument_runner(SimpleNamespace(ModelRunner=Runner))
            runner = Runner()
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: True),
                input_ids=torch.zeros(4),
            )
            prefill = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: False)
            )
            runner.forward(prefill)
            runner.forward(
                SimpleNamespace(
                    forward_mode=batch.forward_mode, input_ids=torch.zeros(1)
                )
            )
            for _ in range(5):
                runner.forward(batch)
            start.assert_called_once()
            stop.assert_called_once()
            rows = [
                json.loads(line)
                for line in (Path(directory) / "steps.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["step"] for r in rows], [0, 1])
            self.assertEqual([r["live_tokens"] for r in rows], [4, 4])
            self.assertTrue((Path(directory) / "capture_complete.json").is_file())

    def test_device_trace_attribution_and_missing_kernel_rejection(self):
        def event(name, start, duration, cat="kernel"):
            return dict(name=name, ts=start, dur=duration, cat=cat, ph="X")

        tasks = [event("paged_decode_step_0", 0, 1000, "user_annotation")]
        for offset in (10, 400):
            tasks.extend(
                [
                    event("plan_residency", offset, 10),
                    event("gather_rows", offset + 10, 20),
                    event("gather_rows", offset + 30, 30),
                    event("GroupedMatmul", offset + 60, 40),
                    event("GroupedMatmul", offset + 100, 50),
                ]
            )
        # A long CPU scope with the same operator name must not count as device time.
        tasks.append(event("GroupedMatmul", 10, 500, "cpu_op"))
        steps = [dict(step=0, replay=True, layers=[dict(layer=2), dict(layer=5)])]
        result = summarize(steps, dict(traceEvents=tasks))[0]
        self.assertEqual([r["layer"] for r in result["layers"]], [2, 5])
        self.assertEqual(summarize(steps, tasks)[0], result)
        self.assertAlmostEqual(result["layers"][1]["between_moe_ms"], 0.24)
        self.assertAlmostEqual(result["layers"][0]["gather_ms"], 0.05)
        self.assertAlmostEqual(result["layers"][1]["gemm_ms"], 0.09)
        self.assertAlmostEqual(result["gaps_between_device_tasks_ms"], 0.24)
        self.assertEqual(union_us([event("a", 0, 5), event("b", 3, 8)]), 11)
        with self.assertRaisesRegex(ValueError, "device planners"):
            summarize(
                steps, dict(traceEvents=[e for i, e in enumerate(tasks) if i != 1])
            )
        without_gemm = [e for e in tasks if "Matmul" not in e["name"]]
        with self.assertRaisesRegex(ValueError, "missing gather"):
            summarize(steps, dict(traceEvents=without_gemm))


if __name__ == "__main__":
    unittest.main()
