from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from scripts.build_all import command_plan
from scripts.build_base_artifacts import require_private_inputs


class BuildAllTests(unittest.TestCase):
    def test_missing_private_inputs_fail_with_clear_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "calibration.f"):
                require_private_inputs(Path(directory))

    def test_plan_builds_private_artifacts_before_submission(self) -> None:
        output = Path("answer.csv")
        plan = command_plan(device="cpu", batch_size=1, output=output)
        modules = [command[2] for command in plan[:-1]]
        self.assertEqual(
            modules,
            [
                "scripts.build_base_artifacts",
                "scripts.build_extra_dense",
                "scripts.build_user_bge_dense",
                "scripts.build_frida_official_dense",
                "src.run_improved",
            ],
        )
        self.assertEqual(plan[0][0], sys.executable)
        self.assertEqual(plan[0][-2:], ["--device", "cpu"])
        self.assertIn("--batch-size", plan[3])


if __name__ == "__main__":
    unittest.main()
