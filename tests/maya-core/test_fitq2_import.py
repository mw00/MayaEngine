# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/fitq2.md
"""A FITQ 2.0 folder is named as one on import, and its inspect report is read."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "maya-core" / "python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import core_registry
from maya_app.install.manager import ModelImportError, import_model_dir


class Fitq2Import(unittest.TestCase):
    def test_import_says_what_the_folder_is(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(bytes(64))
            with self.assertRaises(ModelImportError) as plain:
                import_model_dir(Path(tmp) / "data", folder)
            self.assertNotIn("FITQ 2.0", str(plain.exception))
            (folder / "fitq_manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ModelImportError, "FITQ 2.0 weights"):
                import_model_dir(Path(tmp) / "data", folder)

    def test_inspect_report_is_read(self) -> None:
        report = {"format": "fitq2", "architecture": "toy", "template_present": False, "tensor_types": {"fq4": 2},
                  "files": [{"path": "model.safetensors", "role": "model", "size": 1, "first_shard": True}],
                  "metadata": {"fitq.version": "2.0"}}
        self.assertEqual(core_registry.parse_inspect_json(json.dumps(report)).format, "fitq2")


if __name__ == "__main__":
    unittest.main()
