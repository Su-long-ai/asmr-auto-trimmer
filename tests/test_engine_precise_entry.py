from pathlib import Path
from unittest.mock import patch
import io,sys,tempfile,types,unittest,os
ROOT=Path(__file__).resolve().parents[1]/"runtime"
sys.path.insert(0,str(ROOT))
import engine
class PreciseEntryTest(unittest.TestCase):
    def run_case(self,mode,flag):
        captured=[]
        stubs=types.ModuleType("asmr_batch_trim")
        def batch(*args,**kw):
            captured.append((args,kw));return 1,0,0
        stubs.batch=batch
        with tempfile.TemporaryDirectory() as p:
            args=["engine.py","--input",p,"--output",p,"--mode",mode,"--format","flac"]
            if flag:args.append("--nextgen-precise")
            with patch.dict(sys.modules,{"asmr_batch_trim":stubs}),patch.object(sys,"argv",args),patch.dict(os.environ,{},clear=False),patch("sys.stdout",new_callable=io.StringIO) as stream:
                engine.main()
            return captured[0][1],stream.getvalue()
    def test_default_and_opt_in_and_mode_mask(self):
        for mode in ("nextgen","standard","aggressive"):
            for flag in (False,True):
                with self.subTest(mode=mode,flag=flag):
                    kw,log=self.run_case(mode,flag)
                    self.assertEqual(kw["mode"],mode)
                    self.assertEqual(kw["nextgen_precise"],bool(flag and mode=="nextgen"))
                    if flag and mode!="nextgen":self.assertIn("ignored outside NextGen",log)
if __name__=="__main__":unittest.main()
