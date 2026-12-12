from __future__ import annotations
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runtime"))
from nextgen_hybrid_shadow import _merge,_subtract,NextgenHybridShadow


class HybridGeometryTests(unittest.TestCase):
    def runner(self):
        x=NextgenHybridShadow.__new__(NextgenHybridShadow)
        x.low=.3;x.high=.6;x.support=.05
        return x

    def test_interval_subtract(self):
        self.assertEqual(
            _subtract([[0,20]],[[5,7],[10,12]]),
            [[0.0,5.0],[7.0,10.0],[12.0,20.0]],
        )

    def test_high_keep_rescue(self):
        r=self.runner()
        plan={"duration_s":30,"source":"x","keep":[[10,12]]}
        legacy={"windows":[
            {"span":[6,18],"v7_p_keep":.9,
             "v12_stereoasym_veto":False,
             "v13_temporal_pair_veto":False}
        ]}
        z=r.combine(plan,legacy)
        self.assertEqual(z["final"]["keep"],[[6.0,18.0]])

    def test_low_delete_wins_overlap(self):
        r=self.runner()
        plan={"duration_s":30,"source":"x","keep":[[10,12]]}
        legacy={"windows":[
            {"span":[6,18],"v7_p_keep":.9,
             "v12_stereoasym_veto":False,
             "v13_temporal_pair_veto":False},
            {"span":[12,24],"v7_p_keep":.1,
             "v12_stereoasym_veto":False,
             "v13_temporal_pair_veto":False},
        ]}
        z=r.combine(plan,legacy)
        self.assertEqual(z["final"]["keep"],[[6.0,12.0]])

    def test_residual_guard_is_final(self):
        r=self.runner()
        plan={"duration_s":30,"source":"x","keep":[[0,30]]}
        legacy={"windows":[
            {"span":[6,18],"v7_p_keep":.9,
             "v12_stereoasym_veto":True,
             "v13_temporal_pair_veto":False},
            {"span":[18,30],"v7_p_keep":.9,
             "v12_stereoasym_veto":False,
             "v13_temporal_pair_veto":True},
        ]}
        z=r.combine(plan,legacy)
        self.assertEqual(z["final"]["keep"],[[0.0,6.0]])

    def test_high_keep_needs_nextgen_support(self):
        r=self.runner()
        plan={"duration_s":30,"source":"x","keep":[[0,2]]}
        legacy={"windows":[
            {"span":[10,22],"v7_p_keep":.99,
             "v12_stereoasym_veto":False,
             "v13_temporal_pair_veto":False}
        ]}
        z=r.combine(plan,legacy)
        self.assertEqual(z["final"]["keep"],[[0.0,2.0]])


if __name__=="__main__":
    unittest.main()
