"""Ascend graph paging through real MoE kernels and the eager residency handoff."""

import subprocess
import sys
import unittest
from pathlib import Path

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(is_npu(), "Ascend NPU required")
class TestPagedExpertsGraphNpu(unittest.TestCase):
    def test_replay_and_eager_handoff(self):
        checker = (
            Path(__file__).resolve().parents[4]
            / "manual/ascend/check_paged_experts_graph_moe.py"
        )
        subprocess.run([sys.executable, str(checker)], check=True, timeout=180)


if __name__ == "__main__":
    unittest.main()
