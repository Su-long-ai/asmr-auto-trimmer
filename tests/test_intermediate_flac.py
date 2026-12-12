from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))

import asmr_batch_trim as batch
import asmr_post_audit as post


class IntermediateFlacTests(unittest.TestCase):
    def test_standard_intermediate_flac_enabled_by_default(self):
        self.assertTrue(batch.STANDARD_INTERMEDIATE_FLAC_ENABLED)
        self.assertEqual(batch.INTERMEDIATE_FLAC_COMPRESSION,5)

    def test_post_audit_preserves_flac_container(self):
        tmp,codec=post._render_temp_and_codec(Path("demo.flac"),"audit")
        self.assertEqual(tmp.suffix.lower(),".flac")
        self.assertIn("flac",codec)
        self.assertIn("5",codec)

    def test_post_audit_preserves_legacy_wav_container(self):
        tmp,codec=post._render_temp_and_codec(Path("demo.wav"),"audit")
        self.assertEqual(tmp.suffix.lower(),".wav")
        self.assertIn("pcm_s24le",codec)

if __name__=="__main__":
    unittest.main()
