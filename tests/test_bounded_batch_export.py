import concurrent.futures
import csv
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
import asmr_batch_trim as batch
import nextgen_product as product
import nextgen_selector as selector


class BoundedExportTests(unittest.TestCase):
    def scenario(self,names,mode="2",fail=None):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"report"
            pairs=[]
            for i,n in enumerate(names):
                p=root/str(i)/n
                p.parent.mkdir()
                p.touch()
                pairs.append((p,p))
            class Selector:
                def plan_source(self,src,guarded_full_delete_candidate=False,allow_atst_shadow=True):
                    assert guarded_full_delete_candidate is False and allow_atst_shadow is False
                    if fail=="plan" and src.stem=="failure":
                        raise ValueError("synthetic plan rejection")
                    return {"keep":[[0.,2.]],"keep_ratio":1.0,"keep_s":2.0}
            after_quick=threading.Event()
            rendered=[]
            def render(src,outdir,**kw):
                if fail=="render" and src.stem=="failure":
                    raise RuntimeError("synthetic failed render")
                if src.stem=="wait" and not after_quick.wait(3):
                    raise RuntimeError("second export did not proceed independently")
                rendered.append(src.name)
                if src.stem=="quick":
                    after_quick.set()
                return dict(plan=kw["precomputed_plan"],
                            render={"output":str(outdir/src.stem),"render_s":.01},
                            decision_wall_s=.001)
            real=concurrent.futures.ThreadPoolExecutor
            with patch.dict(os.environ,{"ASMR_NEXTGEN_RENDER_WORKERS":mode,
                                        "ASMR_NEXTGEN_BATCH_PIPELINE":"1",
                                        "ASMR_OUTPUT_ROOT":str(out)}), \
                 patch.object(concurrent.futures,"ThreadPoolExecutor",wraps=real) as pool, \
                 patch.object(batch,"collect_inputs",return_value=pairs), \
                 patch.object(selector,"get_selector",return_value=Selector()), \
                 patch.object(product,"run",side_effect=render):
                result=batch.batch([str(src) for src,_ in pairs],mode="nextgen",
                                   nextgen_precise=False,log=lambda s:None)
            with (out/"batch_summary_nextgen.csv").open(encoding="utf-8-sig",newline="") as file:
                report=list(csv.DictReader(file))
            self.assertEqual([Path(row["source"]).name for row in report],names)
            if fail:
                self.assertEqual(report[1]["status"],"ERROR")
            want=(len(names)-bool(fail),0,int(bool(fail)))
            self.assertEqual(result,want)
            return [call.kwargs["max_workers"] for call in pool.call_args_list],rendered

    def test_distinct_targets_can_finish_out_of_order_but_report_stays_sorted(self):
        pools,done=self.scenario(["wait.wav","quick.mp3","later.flac"])
        self.assertIn(2,pools)
        self.assertLess(done.index("quick.mp3"),done.index("wait.wav"))

    def test_same_report_target_remains_serial(self):
        names=["duplicate.wav","duplicate.mp3","other.flac"]
        pools,done=self.scenario(names)
        self.assertNotIn(2,pools)
        self.assertEqual(done,names)

    def test_default_serial_with_distinct_targets(self):
        names=["one.wav","two.mp3","other.flac"]
        pools,done=self.scenario(names,mode="1")
        self.assertNotIn(2,pools)
        self.assertEqual(done,names)

    def test_failure_in_either_stage_does_not_drop_following_file(self):
        for stage in ("plan","render"):
            with self.subTest(stage=stage):
                pools,done=self.scenario(["one.wav","failure.mp3","after.flac"],fail=stage)
                self.assertIn(2,pools)
                self.assertEqual(set(done),{"one.wav","after.flac"})


if __name__=="__main__":
    unittest.main()
