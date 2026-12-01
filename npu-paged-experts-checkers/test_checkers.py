"""CPU self-checks for the checker logic; these do not validate Ascend kernels."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import check_layer
import check_memory
import check_model
from common import delta, report, storage_bytes


class TestCheckers(unittest.TestCase):
    def test_comparison_detects_missing_wave_and_nonfinite_output(self):
        expected = torch.tensor([1.0, -2.0])
        self.assertTrue(
            check_layer.errors(torch, expected, expected, 0.002, 0.02)["passed"]
        )
        self.assertFalse(
            check_layer.errors(torch, expected / 2, expected, 0.002, 0.02)["passed"]
        )
        with self.assertRaisesRegex(AssertionError, "Nonfinite"):
            check_layer.errors(torch, expected * float("nan"), expected, 0.002, 0.02)

    def test_route_schedule_forces_hits_eviction_and_four_waves(self):
        from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy, plan_waves

        policy = LRUPolicy(4)
        for name, ids, expected_misses, expected_waves in check_layer.CASES:
            distinct = sorted({e for pair in ids for e in pair if e >= 0})
            waves = plan_waves(policy, distinct)
            with self.subTest(case=name):
                self.assertEqual(len(waves), expected_waves)
                if expected_misses is not None:
                    self.assertEqual(sum(len(w.loads) for w in waves), expected_misses)

    def test_memory_sizes_and_shared_storage(self):
        host, device = check_memory.sizes(256, 64, 40, 2048, 512)
        self.assertEqual(host, 60 * 1024**3)
        self.assertEqual(device, 15 * 1024**3)
        tensor = torch.zeros(20)
        self.assertEqual(
            storage_bytes([tensor, tensor[:2]]), tensor.untyped_storage().nbytes()
        )
        self.assertEqual(
            delta({"rss": 10, "error": "x"}, {"rss": 25, "error": "y"}), {"rss": 15}
        )

    def test_failed_checks_leave_a_failed_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            with self.assertRaisesRegex(AssertionError, "broken"):
                with report(path, "self_check", SimpleNamespace()) as result:
                    result["intermediate"] = 1
                    raise AssertionError("broken")
            result = json.loads(path.read_text())
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["intermediate"], 1)

    def test_model_scores_the_reference_continuation(self):
        sample = {"prompt_ids": [10, 11], "generated_ids": [12, 13]}
        response = {
            "meta_info": {
                "input_token_logprobs": [
                    [None, 10, ""],
                    [-1, 11, ""],
                    [-2, 12, ""],
                    [-3, 13, ""],
                ]
            }
        }
        with patch.object(check_model, "http", return_value=response) as post:
            self.assertEqual(check_model.score("http://unused", sample), [-2, -3])
        self.assertEqual(post.call_args.args[2]["input_ids"], [10, 11, 12, 13])
        response["meta_info"]["input_token_logprobs"][-1][1] = 99
        with patch.object(check_model, "http", return_value=response):
            with self.assertRaisesRegex(AssertionError, "different continuation"):
                check_model.score("http://unused", sample)

    def test_model_generation_retains_logprobs_and_rejects_nonfinite_values(self):
        response = {
            "text": "answer",
            "meta_info": {
                "prompt_tokens": 2,
                "input_token_logprobs": [[None, 10, ""], [-1, 11, ""]],
                "output_token_logprobs": [[-2, 12, ""], [-3, 13, ""]],
            },
        }
        with patch.object(check_model, "http", return_value=response):
            sample = check_model.generate("http://unused", "prompt", 2)
            self.assertEqual(sample["generated_logprobs"], [-2, -3])
            response["meta_info"]["output_token_logprobs"][0][0] = float("nan")
            with self.assertRaisesRegex(AssertionError, "Nonfinite|nonfinite"):
                check_model.generate("http://unused", "prompt", 2)

    def test_model_rejects_missing_scores_and_controlled_flags(self):
        with self.assertRaises(AssertionError):
            check_model.max_difference([1], [])
        args = SimpleNamespace(
            model="model", port=31018, extra_args_json='["--tp-size=8"]'
        )
        with self.assertRaisesRegex(AssertionError, "controlled"):
            check_model.common_args(args)

    def test_external_hook_runs_real_method_before_recording(self):
        spec = importlib.util.spec_from_file_location(
            "checker_hook", Path(__file__).parent / "hooks/sitecustomize.py"
        )
        hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hook)
        calls = []

        class Executor:
            def _run_waves(self, *args):
                calls.append(args)
                return "real_output"

        class Loader:
            def exec_module(self, module):
                module.EagerExecutor = Executor

        module = SimpleNamespace()
        hook.TraceLoader(Loader()).exec_module(module)
        executor = Executor()
        executor.num_experts = 16
        executor.policy = SimpleNamespace(num_slots=4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            with patch.dict(os.environ, PAGED_CHECK_TRACE=str(path)):
                actual = executor._run_waves(
                    SimpleNamespace(layer_id=0),
                    SimpleNamespace(hidden_states=torch.zeros(8, 4)),
                    [SimpleNamespace(loads=[(4, 0)])] * 4,
                    [1] * 16,
                    None,
                )
            row = json.loads(path.read_text())
        self.assertEqual(actual, "real_output")
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            (row["waves"], row["loads"], row["distinct_experts"]), (4, 4, 16)
        )


if __name__ == "__main__":
    unittest.main()
