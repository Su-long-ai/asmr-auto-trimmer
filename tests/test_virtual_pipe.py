from __future__ import annotations
import sys, tempfile, wave
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))
import asmr_batch_trim as ab
from virtual_timeline import apply_keep_crossfade, chained_filter

class VirtualPipeTests(unittest.TestCase):
    def test_filtergraph_pipe_matches_production_flac_semantics(self):
        sr=16000
        tt=np.arange(sr*6,dtype=np.float64)/sr
        x=(0.5*np.sin(2*np.pi*220*tt)+0.2*np.sin(2*np.pi*997*tt))
        left=np.clip(np.round(x*32767),-32768,32767).astype('<i2')
        right=np.clip(np.round(np.roll(x,17)*32767),-32768,32767).astype('<i2')
        stereo=np.column_stack([left,right]).reshape(-1)
        keep=[[0.0,2.0],[2.7,4.4],[5.0,6.0]]
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); src=td/"src.wav"; ref=td/"ref.flac"; fp=td/"ref.filter.txt"
            with wave.open(str(src),'wb') as w:
                w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes(stereo.tobytes())
            lines=chained_filter([(keep,"vp0")])
            got=ab.decode_analysis_filtergraph(src,lines)
            fp.write_text(";\n".join(lines),encoding="utf-8")
            ab.run([
                "ffmpeg","-y","-v","error","-i",str(src),
                "-filter_complex_script",str(fp),"-map","[out]",
                "-ac","1","-ar",str(sr),"-c:a","flac",
                "-compression_level","0",str(ref)
            ])
            expected=ab.decode_analysis(ref)
            self.assertEqual(len(got),len(expected))
            self.assertLess(float(np.max(np.abs(got-expected))),2e-5)


if __name__=="__main__":
    unittest.main()
