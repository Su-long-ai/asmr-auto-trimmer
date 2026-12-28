import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
from nextgen_selector import _rolling_units,_rolling_units_serial

class SerialRollingContract(unittest.TestCase):
    def test_bitwise_views_for_block_and_edge_cases(self):
        rng=np.random.default_rng(20261228)
        for n in (0,1,2,127,128,129,257,777):
            for width in (3,24,64):
                for stride in (.96774193548,1.0,1.1):
                    F=rng.normal(size=(n,width)).astype(np.float32)
                    if n:F[0]=0.
                    cs=np.arange(n,dtype=np.float64)*stride+0.5
                    expected=_rolling_units(F,cs,(2.,6.,12.,24.))
                    for b in (1,17,128):
                        actual=list(_rolling_units_serial(F,cs,(2.,6.,12.,24.),block_rows=b))
                        self.assertEqual(len(expected),len(actual))
                        for x,y in zip(expected,actual):
                            self.assertEqual(x.dtype,y.dtype)
                            self.assertTrue(np.array_equal(x,y))
    def test_invalid_block_size(self):
        for b in (0,-1,1.2,True):
            with self.assertRaises(ValueError):
                list(_rolling_units_serial(np.zeros((2,3),np.float32),np.arange(2),(6.,),block_rows=b))
if __name__=="__main__":unittest.main()
