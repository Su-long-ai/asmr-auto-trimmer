from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))

from virtual_timeline import (
    apply_cuts_crossfade, apply_keep_crossfade, chained_filter,
    cuts_to_keep, output_duration
)


class VirtualTimelineTests(unittest.TestCase):
    def test_cuts_to_keep(self):
        self.assertEqual(
            cuts_to_keep([[2,3],[5,7]],10),
            [[0.0,2.0],[3.0,5.0],[7.0,10.0]],
        )

    def test_proxy_duration_matches_crossfade_math(self):
        sr=1000
        x=np.arange(10000,dtype=np.float32)
        keep=[[0,2],[3,5],[7,10]]
        y=apply_keep_crossfade(x,keep,sr,xfade=.2)
        self.assertEqual(len(y),6600)
        self.assertAlmostEqual(output_duration(keep,.2),6.6,places=6)

    def test_qsin_proxy_matches_ffmpeg_sample_positions(self):
        sr=1000
        left=np.ones(3000,dtype=np.float32)
        right=np.zeros(3000,dtype=np.float32)
        x=np.concatenate([left,right])
        y=apply_keep_crossfade(x,[[0,3],[3,6]],sr,xfade=1.0)
        fade=y[2000:3000]
        idx=np.arange(1000,dtype=np.float64)
        expected=np.cos((idx+1.0)/1000.0*np.pi/2.0).astype(np.float32)
        self.assertTrue(np.allclose(fade,expected,rtol=0.0,atol=2e-7))

        x=np.concatenate([np.zeros(3000,dtype=np.float32),
                          np.ones(3000,dtype=np.float32)])
        y=apply_keep_crossfade(x,[[0,3],[3,6]],sr,xfade=1.0)
        fade=y[2000:3000]
        expected=np.sin(idx/1000.0*np.pi/2.0).astype(np.float32)
        self.assertTrue(np.allclose(fade,expected,rtol=0.0,atol=2e-7))

    def test_apply_cuts_crossfade_matches_keep_path(self):
        sr=1000
        x=np.arange(10000,dtype=np.float32)
        cuts=[[2,3],[5,7]]
        y,keep,merged=apply_cuts_crossfade(x,cuts,sr,xfade=.2)
        expected=apply_keep_crossfade(x,keep,sr,xfade=.2)
        self.assertEqual(merged,[[2.0,3.0],[5.0,7.0]])
        self.assertTrue(np.array_equal(y,expected))

    def test_chained_filter_is_single_graph(self):
        lines=chained_filter([
            ([[0,2],[3,5]],"s1"),
            ([[0,1],[1.5,3]],"s2"),
        ])
        text=";".join(lines)
        self.assertIn("[0:a]asplit=2",text)
        self.assertIn("[vtstage0]asplit=2",text)
        self.assertTrue(text.endswith("[out]"))


if __name__=="__main__":
    unittest.main()
