from pathlib import Path
from unittest.mock import patch
import io,sys,tempfile,types,unittest,os
ROOT=Path(__file__).resolve().parents[1]/"runtime"
sys.path.insert(0,str(ROOT))
import engine,asmr_batch_trim as trim
class RetiredPreciseEntryTest(unittest.TestCase):
    def run_case(self,mode,flag):
        captured=[]
        stubs=types.ModuleType("asmr_batch_trim")
        def batch(*args,**kw):captured.append((args,kw));return 1,0,0
        stubs.batch=batch
        with tempfile.TemporaryDirectory() as p:
            args=["engine.py","--input",p,"--output",p,"--mode",mode,"--format","flac"]
            if flag:args.append("--nextgen-precise")
            with patch.dict(sys.modules,{"asmr_batch_trim":stubs}),patch.object(sys,"argv",args),patch.dict(os.environ,{},clear=False),patch("sys.stdout",new_callable=io.StringIO),patch("sys.stderr",new_callable=io.StringIO):
                if flag or mode!="nextgen":
                    with self.assertRaises(SystemExit) as exc:engine.main()
                    self.assertEqual(exc.exception.code,2);self.assertEqual(captured,[])
                else:engine.main();self.assertEqual(captured[0][1]["mode"],mode);self.assertIs(captured[0][1]["nextgen_precise"],False)
    def test_default_and_reject_removed_flag_all_modes(self):
        for mode in ("nextgen","standard","aggressive"):
            for flag in (False,True):
                with self.subTest(mode=mode,flag=flag):self.run_case(mode,flag)
    def test_direct_product_batch_rejects_precise_before_input_scan(self):
        with patch.object(trim,"collect_inputs",side_effect=AssertionError("unexpected scan")):
            with self.assertRaisesRegex(ValueError,"retired"):trim.batch([],mode="nextgen",nextgen_precise=True)
if __name__=="__main__":unittest.main()
