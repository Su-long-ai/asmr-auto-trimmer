
import sys, unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\runtime")
sys.path.insert(0,str(ROOT))
import v11_preference_guard_worker as v11

class V11ReuseTest(unittest.TestCase):
    def test_reuses_v9_internal_breath_feature_without_rescore(self):
        base={
            "windows":[
                {
                    "span":[0.0,12.0],
                    "v7_keep":True,
                    "incremental_veto":True,
                    "_internal_v11_breath_values":[0.31,0.27,0.24],
                    "decision":"DELETE_V9_INCREMENTAL_VETO",
                }
            ],
            "cuts":[{"start":0.0,"end":12.0,"type":"v9_incremental_preference_veto","detail":{}}],
        }
        with patch.object(v11.v10w,"score_path",return_value=base), \
             patch.object(v11.guard,"score_spans",side_effect=AssertionError("must not rescore")):
            out=v11.score_path(Path("dummy.wav"))
        w=out["windows"][0]
        self.assertTrue(w["v11_guard_eligible"])
        self.assertAlmostEqual(w["v11_guard_score"],0.24,places=8)
        self.assertTrue(w["v11_guard_keep"])
        self.assertNotIn("_internal_v11_breath_values",w)

if __name__=="__main__":
    unittest.main()
