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

    def test_snapshots_select_current_bucket_and_detect_stale_replay(self):
        class Executor:
            def bind(self, layer):
                pass

            def run(self, layer, dispatch):
                return "output"

        module = SimpleNamespace(AscendDeviceExecutor=Executor)
        instrument_executor(module)
        executor = Executor()
        executor.store = SimpleNamespace(
            host={"w": torch.empty(8, 2, dtype=torch.bfloat16)}
        )
        executor.residency = SimpleNamespace(
            step=torch.tensor([10], dtype=torch.int32),
            count=torch.tensor([1], dtype=torch.int32),
            expert_slot=torch.empty(8),
        )
        executor.bind(SimpleNamespace(layer_id=3))
        dispatch = SimpleNamespace(
            topk_output=SimpleNamespace(topk_ids=torch.tensor([[1, 1, -1, 8]]))
        )
        with patch.object(
            torch,
            "npu",
            SimpleNamespace(is_current_stream_capturing=lambda: True),
            create=True,
        ):
            self.assertEqual(executor.run(None, dispatch), "output")
        self.assertEqual(counters()[0]["unique_experts"], 1)
        executor.residency.step.fill_(11)
        dispatch.topk_output.topk_ids = torch.tensor([[2, 3]])
        with patch.object(
            torch,
            "npu",
            SimpleNamespace(is_current_stream_capturing=lambda: True),
            create=True,
        ):
            executor.run(None, dispatch)
        row = counters()[0]
        self.assertEqual(
            (
                row["layer"],
                row["unique_experts"],
                row["misses"],
                row["transferred_bytes"],
            ),
            (3, 2, 1, 4),
        )
        self.assertEqual(row["padded_tokens"], 1)
        executor.residency.step.fill_(12)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            counters()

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
