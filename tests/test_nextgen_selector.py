from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runtime"))
from nextgen_selector import _rolling_unit,_rolling_units,_select_segments,NextgenSelector

class NextgenSelectorTests(unittest.TestCase):
    def test_shared_rolling_prefix_is_bit_identical(self):
        rng=np.random.default_rng(123)
        F=rng.normal(size=(97,3840)).astype(np.float32)
        c=np.arange(len(F),dtype=np.float64)*1.0+0.5
        a6=_rolling_unit(F,c,6.0)
        a12=_rolling_unit(F,c,12.0)
        b6,b12=_rolling_units(F,c,(6.0,12.0))
        self.assertTrue(np.array_equal(a6,b6))
        self.assertTrue(np.array_equal(a12,b12))

    def test_rolling_unit_shape_norm(self):
        rng=np.random.default_rng(1)
        F=rng.normal(size=(21,8)).astype(np.float32)
        F/=np.linalg.norm(F,axis=1,keepdims=True)
        c=np.arange(21,dtype=float)
        for span in (2.0,6.0,12.0):
            z=_rolling_unit(F,c,span)
            self.assertEqual(z.shape,F.shape)
            self.assertTrue(np.allclose(np.linalg.norm(z,axis=1),1.0,atol=1e-5))

    def test_dp_bridges_short_bad_gap(self):
        u=np.r_[np.ones(10),[-.5,-.5],np.ones(10)]
        self.assertEqual(_select_segments(u,1.0,3.0,3.0),[[0.0,22.0]])

    def test_dp_splits_long_bad_gap(self):
        u=np.r_[np.ones(10),np.full(10,-2.0),np.ones(10)]
        self.assertEqual(_select_segments(u,1.0,2.0,3.0),[[0.0,10.0],[20.0,30.0]])

    def test_frozen_assets_load(self):
        s=NextgenSelector()
        self.assertEqual(s.meta["schema"],"asmr_nextgen_runtime_heads_v1")
        self.assertAlmostEqual(float(s.selector["alpha_local"])+float(s.selector["alpha_interval"]),1.0,places=7)
        self.assertEqual(s.z["interval_components"].shape[0],64)
        self.assertEqual(s.z["local_coef"].shape[0],96)

if __name__=="__main__":
    unittest.main()
