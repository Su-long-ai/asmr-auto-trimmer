from pathlib import Path
import os,sys,subprocess,unittest,types,tempfile
from unittest.mock import patch,MagicMock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/"runtime"
sys.path.insert(0,str(ROOT))
import asmr_batch_trim as trim
import nextgen_atst_shadow as atst
class LazyRuntimeTests(unittest.TestCase):
    def test_module_import_in_fresh_python(self):
        code="import sys;sys.path.insert(0,sys.argv[1]);import asmr_batch_trim; assert not set(('torch','silero_vad','torchaudio')) & sys.modules.keys()"
        q=subprocess.run([sys.executable,"-B","-c",code,str(ROOT)],capture_output=True,text=True,timeout=60)
        self.assertEqual(q.returncode,0,q.stderr)
    def test_aggressive_detect_lazily_keeps_vad_instance_and_settings(self):
        torch=types.ModuleType("torch");torch.from_numpy=MagicMock(side_effect=lambda x:x)
        silero=types.ModuleType("silero_vad");obj=object()
        silero.load_silero_vad=MagicMock(return_value=obj)
        silero.get_speech_timestamps=MagicMock(return_value=[{"start":1,"end":2}])
        with patch.dict(sys.modules,{"torch":torch,"silero_vad":silero}):
            p=trim.Processor(log=lambda _:None);self.assertIsNone(p.vad)
            self.assertEqual(p.detect(np.zeros(16,np.float32)),[{"start":1.0,"end":2.0}])
            self.assertEqual(p.detect(np.zeros(16,np.float32)),[{"start":1.0,"end":2.0}])
        silero.load_silero_vad.assert_called_once_with(onnx=True)
        self.assertEqual(silero.get_speech_timestamps.call_count,2)
        for call in silero.get_speech_timestamps.call_args_list:
            self.assertIs(call.args[1],obj)
            self.assertEqual(call.kwargs,dict(threshold=trim.VAD_THRESHOLD,sampling_rate=trim.SR_ANALYSIS,min_speech_duration_ms=trim.MIN_SPEECH_MS,min_silence_duration_ms=trim.MIN_SILENCE_MS,speech_pad_ms=trim.SPEECH_PAD_MS,return_seconds=True))
    def test_missing_optional_pack_does_not_import_torchaudio(self):
        with tempfile.TemporaryDirectory() as p:
            p=Path(p)
            with patch.object(atst,"HERE",p),patch.dict(os.environ,{"ASMR_ATST_REPO":str(p),"ASMR_ATST_CHECKPOINT":str(p/"missing.pt")}),patch.dict(sys.modules,{"torchaudio":None}):
                z=atst.precise_model_pack_status()
            self.assertFalse(z["ready"]);self.assertFalse(z["checkpoint_ok"]);self.assertFalse(z["torchaudio_checked"])
            self.assertTrue(z["torchaudio_error"].startswith("not checked:"))
if __name__=="__main__":unittest.main()
