from __future__ import annotations
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
P2=ROOT/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from selector import SelectorConfig,binary_dp,regularize_mask,select_keep

class SelectorTests(unittest.TestCase):
    def test_dp_prefers_one_continuous_good_run(self):
        u=[-2,-1,3,3,3,-1,-2]
        m=binary_dp(u,transition_cost=1.0)
        self.assertEqual(m.tolist(),[False,False,True,True,True,False,False])

    def test_short_bad_gap_is_bridged(self):
        m=[True,True,False,True,True]
        cfg=SelectorConfig(min_keep_s=1,min_drop_s=1,bridge_drop_s=1.1)
        z=regularize_mask(m,1.0,cfg)
        self.assertTrue(z.all())

    def test_short_keep_is_removed(self):
        m=[False,True,False,False]
        cfg=SelectorConfig(min_keep_s=2,min_drop_s=1,bridge_drop_s=0)
        z=regularize_mask(m,1.0,cfg)
        self.assertFalse(z.any())

    def test_select_keep_outputs_spans(self):
        p=[.05,.1,.9,.95,.9,.1,.05]
        c=np.arange(7,dtype=float)+.5
        cfg=SelectorConfig(transition_cost=.5,min_keep_s=2,bridge_drop_s=0)
        spans,mask,u=select_keep(p,c,7.0,cfg)
        self.assertEqual(len(spans),1)
        self.assertTrue(spans[0][0] <= 2.1 and spans[0][1] >= 4.9)

if __name__=="__main__":unittest.main()
