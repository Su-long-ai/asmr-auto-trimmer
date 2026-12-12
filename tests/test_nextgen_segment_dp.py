from __future__ import annotations
import sys,unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P2=ROOT/"research"/"nextgen_p2"
sys.path.insert(0,str(P2))
from segment_dp import compose_utility,select_segments,objective,Weights

class SegmentDPTests(unittest.TestCase):
    def test_all_good_is_one_segment(self):
        u=np.ones(20)
        self.assertEqual(select_segments(u,frame_s=1,segment_cost=2,min_keep_s=3),[[0.0,20.0]])

    def test_short_bad_gap_is_bridged(self):
        u=np.r_[np.ones(10),[-.5,-.5],np.ones(10)]
        s=select_segments(u,frame_s=1,segment_cost=3,min_keep_s=3)
        self.assertEqual(s,[[0.0,22.0]])

    def test_long_bad_gap_splits(self):
        u=np.r_[np.ones(10),np.full(10,-2.0),np.ones(10)]
        s=select_segments(u,frame_s=1,segment_cost=2,min_keep_s=3)
        self.assertEqual(s,[[0.0,10.0],[20.0,30.0]])

    def test_minimum_keep_rejects_short_island(self):
        u=np.r_[np.full(5,-20.0),np.ones(2)*5,np.full(5,-20.0)]
        s=select_segments(u,frame_s=1,segment_cost=1,min_keep_s=3)
        self.assertEqual(s,[])

    def test_global_objective_beats_fragmented_alternative(self):
        u=np.r_[np.ones(8),[-.4,-.4],np.ones(8)]
        best=select_segments(u,frame_s=1,segment_cost=3,min_keep_s=2)
        fragmented=[[0,8],[10,18]]
        self.assertGreater(objective(u,best,frame_s=1,segment_cost=3),
                           objective(u,fragmented,frame_s=1,segment_cost=3))

    def test_compose_utility_direction(self):
        w=Weights(target=1,preference=1,interference=1,quality=0,continuity=0)
        good=compose_utility(target=[.9],preference=[.9],interference=[.1],weights=w)[0]
        bad=compose_utility(target=[.1],preference=[.1],interference=[.9],weights=w)[0]
        self.assertGreater(good,0)
        self.assertLess(bad,0)

if __name__=="__main__":
    unittest.main()
