# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Run the signed R9 installer fixtures on a synthetic CUDA 13 and HIP host."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from maya_app.install.manager import InstallManager  # noqa: E402


def main() -> int:
    suite = unittest.defaultTestLoader.discover(
        str(HERE), pattern="test_v2_phase5_app_hardening_r9.py"
    )
    if suite.countTestCases() < 22:
        raise RuntimeError(f"Incomplete R9 suite: {suite.countTestCases()} tests found")

    # As in R8, supply only device discovery. The installer still resolves,
    # validates and activates the actual packs from each signed fixture.
    with (
        patch.object(InstallManager, "_detect_gpu_vendors", return_value={"cuda", "hip"}),
        patch.object(InstallManager, "_detect_cuda_pack", return_value="cuda13"),
        patch.object(InstallManager, "_linux_rocm_available", return_value=True),
    ):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
