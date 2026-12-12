from __future__ import annotations
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))
import asmr_post_audit as pa


class FakeModel:
    def __init__(self):
        self.last_audio=None
    def transcribe(self,audio,**kwargs):
        self.last_audio=audio
        return iter([]), SimpleNamespace()


class EmptyBatch:
    def transcribe(self,*args,**kwargs):
        return iter([]), SimpleNamespace()


class MemoryAudioTests(unittest.TestCase):
    def make_auditor(self):
        a=object.__new__(pa.PostAuditor)
        a.log=lambda *args,**kwargs: None
        a.asr_backend="cpu_int8"
        a.model=FakeModel()
        a.verify_model=None
        a.verify_backend=None
        a.verify_batched=None
        a.residual_cpu_model=None
        a._fallback_vad=None
        a._decoded_audio_cache_key=None
        a._decoded_audio_cache=None
        return a

    def test_primary_analyze_accepts_memory_audio(self):
        a=self.make_auditor()
        x=np.zeros(16000,dtype=np.float32)
        z=a.analyze(Path("does-not-exist.flac"),verify_candidates=False,audio_override=x)
        self.assertIs(a.model.last_audio,x)
        self.assertEqual(z["base_candidates"],[])

    def test_secondary_analyze_accepts_memory_audio(self):
        a=self.make_auditor()
        x=np.zeros(16000,dtype=np.float32)
        z=a.analyze_secondary_vad_residual(
            Path("does-not-exist.flac"),verify_candidates=False,
            discovery_backend="cpu_int8",audio_override=x
        )
        self.assertIs(a.model.last_audio,x)
        self.assertEqual(z["base_candidates"],[])


    def test_join_audio_no_cuts_is_noop(self):
        a=self.make_auditor()
        x=np.zeros(16000,dtype=np.float32)
        z=a.converge_joins_audio(x,[])
        self.assertTrue(z["converged"])
        self.assertIs(z["audio"],x)

    def test_join_audio_verifies_without_file_render(self):
        a=self.make_auditor()
        a._get_verify_batched=lambda: EmptyBatch()
        x=np.zeros(int(round(8.35*16000)),dtype=np.float32)
        z=a.converge_joins_audio(
            x,[[2.0,3.0]],source_duration_before=10.0,max_rounds=1
        )
        self.assertTrue(z["converged"])
        self.assertEqual(z["stages"],[])
        self.assertEqual(len(z["audio"]),len(x))

if __name__=="__main__":
    unittest.main()
