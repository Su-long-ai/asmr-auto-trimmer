from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))
import runtime_paths as rp


class M2DRuntimeCheckpointTests(unittest.TestCase):
    def test_falls_back_to_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            full=Path(td)/"checkpoint-30.pth"
            full.write_bytes(b"full")
            with patch.dict(os.environ,{"ASMR_M2D_CHECKPOINT":str(full)},clear=False):
                with patch.dict(os.environ,{"ASMR_M2D_RUNTIME_CHECKPOINT":""},clear=False):
                    self.assertEqual(rp.m2d_runtime_checkpoint(),full)

    def test_prefers_sibling_runtime_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            full=Path(td)/"checkpoint-30.pth"
            slim=Path(td)/"checkpoint-30.runtime-backbone.pth"
            full.write_bytes(b"full"); slim.write_bytes(b"slim")
            with patch.dict(os.environ,{"ASMR_M2D_CHECKPOINT":str(full),"ASMR_M2D_RUNTIME_CHECKPOINT":""},clear=False):
                self.assertEqual(rp.m2d_runtime_checkpoint(),slim)

    def test_explicit_runtime_checkpoint_wins(self):
        with tempfile.TemporaryDirectory() as td:
            full=Path(td)/"checkpoint-30.pth"
            sibling=Path(td)/"checkpoint-30.runtime-backbone.pth"
            explicit=Path(td)/"custom-runtime.pth"
            for p in (full,sibling,explicit): p.write_bytes(b"x")
            with patch.dict(os.environ,{"ASMR_M2D_CHECKPOINT":str(full),"ASMR_M2D_RUNTIME_CHECKPOINT":str(explicit)},clear=False):
                self.assertEqual(rp.m2d_runtime_checkpoint(),explicit)


    def test_torchscript_prefers_sibling_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            full=Path(td)/"checkpoint-30.pth"
            ts=Path(td)/"checkpoint-30.runtime-m2d.ts"
            full.write_bytes(b"full"); ts.write_bytes(b"jit")
            with patch.dict(os.environ,{
                "ASMR_M2D_CHECKPOINT":str(full),"ASMR_M2D_TORCHSCRIPT":""
            },clear=False):
                self.assertEqual(rp.m2d_torchscript(),ts)

    def test_trace_only_model_root_without_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);model=root/"m2d_clap_2025"/"m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025";model.mkdir(parents=True);ts=model/"checkpoint-30.runtime-m2d.ts";ts.write_bytes(b"trace")
            with patch.dict(os.environ,{"ASMR_MODEL_ROOT":str(root),"ASMR_M2D_CHECKPOINT":"","ASMR_M2D_TORCHSCRIPT":""},clear=False):
                self.assertEqual(rp.m2d_torchscript(),ts)
                with self.assertRaises(FileNotFoundError):rp.m2d_checkpoint()

    def test_torchscript_absence_is_none(self):
        with tempfile.TemporaryDirectory() as td:
            full=Path(td)/"checkpoint-30.pth"
            full.write_bytes(b"full")
            with patch.dict(os.environ,{
                "ASMR_M2D_CHECKPOINT":str(full),"ASMR_M2D_TORCHSCRIPT":""
            },clear=False):
                self.assertIsNone(rp.m2d_torchscript())


if __name__=="__main__":
    unittest.main()
