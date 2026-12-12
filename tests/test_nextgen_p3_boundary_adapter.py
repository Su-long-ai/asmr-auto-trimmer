from __future__ import annotations
import sys,unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P3=ROOT/"research"/"nextgen_p3"
if str(P3) not in sys.path:sys.path.insert(0,str(P3))
import boundary_adapter as b

class BoundaryAdapterTests(unittest.TestCase):
    def test_keep_cut_roundtrip(self):
        keep=[[0,2],[3,5],[7,10]]
        cuts=b.keep_to_cuts(keep,10)
        self.assertEqual(cuts,[[2.0,3.0],[5.0,7.0]])
        self.assertEqual(b.cuts_to_keep(cuts,10),[[0.0,2.0],[3.0,5.0],[7.0,10.0]])

    def test_refinement_never_expands_cut(self):
        old=b._local_refine
        try:
            def fake(a,z,centers,p,direction,cfg):
                if direction=="LEFT_KEEP":
                    return {"action":"SHRINK","proposal":[a+1,z],"rescued_s":1.0}
                return {"action":"SHRINK","proposal":[a,z-1],"rescued_s":1.0}
            b._local_refine=fake
            cuts,details=b.refine_coarse_cuts_from_scores(
                [[10,20]],30,[10,11],[.5,.5]
            )
            self.assertEqual(cuts,[[11.0,19.0]])
            self.assertTrue(details[0]["subset_ok"])
        finally:
            b._local_refine=old

    def test_short_cut_falls_back_conservatively(self):
        old=b._local_refine
        try:
            def fake(a,z,centers,p,direction,cfg):
                if direction=="LEFT_KEEP":
                    return {"action":"SHRINK","proposal":[a+1.8,z],"rescued_s":1.8}
                return {"action":"SHRINK","proposal":[a,z-1.8],"rescued_s":1.8}
            b._local_refine=fake
            cuts,_=b.refine_coarse_cuts_from_scores(
                [[10,13]],30,[10,11],[.5,.5],
                b.BoundaryAdapterConfig(edge_context_s=6,min_delete_s=.75)
            )
            self.assertGreaterEqual(cuts[0][1]-cuts[0][0],.75)
            self.assertGreaterEqual(cuts[0][0],10)
            self.assertLessEqual(cuts[0][1],13)
        finally:
            b._local_refine=old

if __name__=="__main__":unittest.main()
