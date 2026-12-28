from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
import nextgen_atst_shadow as shadow


class PreciseBoundedDecodeTests(unittest.TestCase):
    def test_order_and_four_worker_bound(self):
        ordered_starts=[11.31,.25,8.15,4.12,0.0,7.0,32.0]
        real_executor=shadow.ThreadPoolExecutor
        with patch.object(shadow.os,"cpu_count",return_value=99), \
             patch.object(shadow,"ThreadPoolExecutor",wraps=real_executor) as pool, \
             patch.object(shadow,"_decode_mono",
                          side_effect=lambda p,start,*,bounded=False: np.array([start,bounded],np.float32)):
            got=shadow._decode_mono_batch(Path("unused"),[{"start_s":s} for s in ordered_starts])
        pool.assert_called_once_with(max_workers=4)
        np.testing.assert_array_equal(got[:,0],np.array(ordered_starts,np.float32))
        np.testing.assert_array_equal(got[:,1],1.)

    def test_single_worker_or_one_window_preserves_previous_flags(self):
        sample=np.zeros(128000,np.float32)
        with patch.object(shadow.os,"cpu_count",return_value=1), \
             patch.object(shadow,"ThreadPoolExecutor") as pool, \
             patch.object(shadow,"_decode_mono",return_value=sample) as decode:
            path=Path("unused")
            self.assertEqual(shadow._decode_mono_batch(path,[{"start_s":s} for s in (0.,6.2)]).shape,(2,128000))
            self.assertEqual(shadow._decode_mono_batch(path,[{"start_s":3.5}]).shape,(1,128000))
        pool.assert_not_called()
        self.assertEqual([call.args for call in decode.call_args_list],[(path,0.),(path,6.2),(path,3.5)])
        self.assertTrue(all(not call.kwargs for call in decode.call_args_list))

    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg required for precise PCM parity")
    def test_exact_seeks_resample_and_eof_parity_on_real_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"source.wav"
            sr=44100
            n=np.arange(10*sr)
            l=np.sin(.03*n)*2600+850*np.sin(.251*n)
            r=np.sin(.021*n)*3300-1400*np.sin(.116*n)
            with wave.open(str(file),"wb") as out:
                out.setnchannels(2);out.setsampwidth(2);out.setframerate(sr)
                out.writeframes(np.stack([l,r],axis=1).astype("<i2").tobytes())
            starts=[1.52841,0.,7.55568,.00084,9.9985]
            expected=np.stack([shadow._decode_mono(file,t) for t in starts])
            with patch.object(shadow.os,"cpu_count",return_value=8):
                parallel=shadow._decode_mono_batch(file,[{"start_s":t} for t in starts])
            self.assertEqual(parallel.dtype,np.float32)
            np.testing.assert_array_equal(parallel,expected)
            self.assertEqual(np.count_nonzero(parallel[-1,100:]),0)
            self.assertNotEqual(np.count_nonzero(parallel[-1,:100]),0)


if __name__=="__main__":
    unittest.main()
