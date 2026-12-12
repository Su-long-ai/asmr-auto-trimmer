from __future__ import annotations
import sys
import tempfile
import unittest
import wave
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))

from nextgen_product import render_keep
from virtual_timeline import output_duration


class NextgenProductTests(unittest.TestCase):
    def test_precomputed_plan_bypasses_selector(self):
        import tempfile
        from unittest.mock import patch
        import nextgen_product as product
        plan={
            "keep":[],"cuts":[],"keep_s":0.0,"duration_s":10.0,
            "keep_ratio":0.0,"timeline":{"centers":[],"utility":[],
            "p_local":[],"p_interval":[],"contrast60":[]},
            "score_summary":{},"policy":{},"timing_s":{"selector":0.0},
        }
        with tempfile.TemporaryDirectory() as td:
            with patch.object(product,"get_selector",side_effect=AssertionError("selector called")):
                result=product.run(
                    Path(td)/"missing.wav",Path(td),plan_only=True,
                    precomputed_plan=plan,precomputed_decision_wall_s=1.25,
                )
        self.assertIs(result["plan"],plan)
        self.assertEqual(result["decision_wall_s"],1.25)

    def test_single_render_duration_and_formats(self):
        sr=16000
        tt=np.arange(sr*5,dtype=np.float64)/sr
        left=(.35*np.sin(2*np.pi*220*tt))
        right=(.25*np.sin(2*np.pi*330*tt))
        pcm=np.clip(np.round(np.column_stack([left,right])*32767),-32768,32767).astype('<i2')
        keep=[[0.2,1.4],[2.0,3.5],[4.0,4.8]]
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); src=td/"src.wav"
            with wave.open(str(src),'wb') as w:
                w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes(pcm.tobytes())
            meta=render_keep(src,keep,td/"out.flac",xfade_s=.08,output_format="flac")
            self.assertTrue(Path(meta["output"]).is_file())
            self.assertEqual(meta["keep_segments"],3)
            expected=output_duration(keep,.08)
            self.assertAlmostEqual(meta["predicted_duration_s"],expected,places=6)
            import subprocess,json
            q=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","json",meta["output"]],capture_output=True,text=True,check=True)
            actual=float(json.loads(q.stdout)["format"]["duration"])
            self.assertLess(abs(actual-expected),.002)


if __name__=="__main__":
    unittest.main()
