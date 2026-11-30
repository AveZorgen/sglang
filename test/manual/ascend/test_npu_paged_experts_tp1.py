"""Compare greedy BF16 decode at K=64 and K=128 on one Ascend NPU."""

import os
import unittest

import requests
import torch

from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

PROMPTS = (
    "The capital of France is",
    "Two plus two equals",
    "def fibonacci(n):",
    "The ocean is blue because",
)
NEW_TOKENS = 64


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.device_count() >= 1, "requires an Ascend NPU"
)
class TestPagedExpertsTP1(unittest.TestCase):
    def generate(self, num_resident):
        process = popen_launch_server(
            os.environ.get("QWEN3_5_35B_A3B_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B"),
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            device="npu",
            env={"SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1"},
            other_args=[
                "--device",
                "npu",
                "--tp-size",
                "1",
                "--ep-size",
                "1",
                "--dtype",
                "bfloat16",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--disable-radix-cache",
                "--max-running-requests",
                "1",
                "--context-length",
                "512",
                "--max-total-tokens",
                "1024",
                "--enable-paged-experts",
                "--paged-experts-num-resident",
                str(num_resident),
            ],
        )
        try:
            results = {}
            for prompt in PROMPTS:
                response = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "text": prompt,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": NEW_TOKENS,
                            "ignore_eos": True,
                        },
                        "return_logprob": True,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                meta = response.json()["meta_info"]
                # Eight experts per token keeps these prompts within one 64-slot wave.
                self.assertLessEqual(meta["prompt_tokens"], 8, prompt)
                tokens = [token for _, token, _ in meta["output_token_logprobs"]]
                self.assertEqual(
                    len(tokens), NEW_TOKENS, f"K={num_resident}, {prompt!r}"
                )
                results[prompt] = tokens
            return results
        finally:
            terminate_and_kill_process_tree(process)

    def test_same_greedy_tokens_at_both_slot_counts(self):
        k64 = self.generate(64)
        k128 = self.generate(128)
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                self.assertEqual(k64[prompt], k128[prompt])


if __name__ == "__main__":
    unittest.main()
