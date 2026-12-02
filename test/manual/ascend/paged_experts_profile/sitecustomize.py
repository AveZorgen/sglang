"""Opt-in serving profile. Add this directory to PYTHONPATH before starting the server.

PAGED_EXPERTS_PROFILE_DIR selects a fresh output directory.
PAGED_EXPERTS_PROFILE_REQUESTS (default 0) selects a live batch size, or any size.
PAGED_EXPERTS_PROFILE_SKIP (default 16) skips initial matching decode forwards.
PAGED_EXPERTS_PROFILE_STEPS (default 8) selects the capture window.
Keep CANN's existing PYTHONPATH. Run the serving benchmark normally.
"""

import importlib.abc
import importlib.machinery
import os
import sys

_TARGETS = {
    "sglang.srt.hardware_backend.npu.moe.paged_experts_graph": "instrument_executor",
    "sglang.srt.model_executor.model_runner": "instrument_runner",
}


class ProfileLoader(importlib.abc.Loader):
    def __init__(self, original, install):
        self.original = original
        self.install = install

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        import paged_profile

        getattr(paged_profile, self.install)(module)


class ProfileFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        install = _TARGETS.get(fullname)
        if install:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = ProfileLoader(spec.loader, install)
            return spec
        return None


if os.environ.get("PAGED_EXPERTS_PROFILE_DIR"):
    sys.meta_path.insert(0, ProfileFinder())
