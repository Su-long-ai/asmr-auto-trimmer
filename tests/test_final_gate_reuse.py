
import sys, unittest
from pathlib import Path

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\runtime")
sys.path.insert(0,str(ROOT))
import asmr_batch_trim as batch
import clap_target_gate_worker as clapw

class FinalGateReuseTest(unittest.TestCase):
    def test_clap_batch_promoted(self):
        self.assertEqual(clapw.BATCH_WINDOWS,16)

    def test_semantic_vocal_reuse_safe_nonboundary(self):
        semantic={"laion":{"vocal_gate_reuse":{
            "sample_count":24,
            "strong_vocal_ratio":0.3333333333,
            "vocal_median":0.85,
            "mouth_median":0.10,
            "semantic_sample24_reuse":{"status":"EXACT_SHARED_AUDIO_ONLY"},
        }}}
        got=batch._semantic_vocal_gate_reuse(semantic)
        self.assertIsInstance(got,dict)
        self.assertEqual(got["sample_count"],24)

    def test_semantic_vocal_reuse_falls_back_on_dual_boundary(self):
        semantic={"laion":{"vocal_gate_reuse":{
            "sample_count":24,
            "strong_vocal_ratio":0.75,
            "vocal_median":0.80,
            "mouth_median":0.10,
            "semantic_sample24_reuse":{"status":"EXACT_SHARED_AUDIO_ONLY"},
        }}}
        self.assertIsNone(batch._semantic_vocal_gate_reuse(semantic))

    def test_semantic_vocal_reuse_can_keep_exact_old_whole_reject(self):
        semantic={"laion":{"vocal_gate_reuse":{
            "sample_count":24,
            "strong_vocal_ratio":0.96,
            "vocal_median":0.97,
            "mouth_median":0.02,
            "semantic_sample24_reuse":{"status":"EXACT_SHARED_AUDIO_ONLY"},
        }}}
        got=batch._semantic_vocal_gate_reuse(semantic)
        self.assertIsInstance(got,dict)
        self.assertEqual(
            batch._vocal_prominence_reject_reason(got),
            "loud_vocal_dominant_sample_consensus"
        )

if __name__=="__main__":
    unittest.main()
