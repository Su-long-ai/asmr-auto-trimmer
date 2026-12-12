
import sys, unittest
from pathlib import Path

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate")
sys.path.insert(0,str(ROOT/"runtime"))
import asmr_batch_trim as b

def semantic_with(reuse):
    return {"laion":{"vocal_gate_reuse":reuse}}

def reuse_item(ratio,vocal_median=0.50,mouth_median=0.10,n=24):
    return {
        "sample_count":n,
        "strong_vocal_ratio":ratio,
        "vocal_median":vocal_median,
        "mouth_median":mouth_median,
        "semantic_sample24_reuse":{"status":"EXACT_SHARED_AUDIO_ONLY"},
    }

class SemanticVocalReuseTests(unittest.TestCase):
    def test_reuses_below_dual_threshold(self):
        x=reuse_item(0.333)
        self.assertEqual(b._semantic_vocal_gate_reuse(semantic_with(x)),x)

    def test_borderline_dual_still_runs_original_worker(self):
        x=reuse_item(0.625)
        self.assertIsNone(b._semantic_vocal_gate_reuse(semantic_with(x)))

    def test_old_direct_reject_can_reuse_without_dual(self):
        x=reuse_item(0.95,vocal_median=0.97,mouth_median=0.02)
        self.assertEqual(b._semantic_vocal_gate_reuse(semantic_with(x)),x)

    def test_old_cache_without_exact_marker_does_not_reuse(self):
        x=reuse_item(0.333)
        x["semantic_sample24_reuse"]={"status":"OLD_APPROX"}
        self.assertIsNone(b._semantic_vocal_gate_reuse(semantic_with(x)))

if __name__=="__main__":
    unittest.main()
