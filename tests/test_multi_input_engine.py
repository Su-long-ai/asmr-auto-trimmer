from pathlib import Path
import csv,io,os,sys,tempfile,types,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
import engine
import asmr_batch_trim as batch
import nextgen_selector as selector
import nextgen_product as product

class MultiInputTests(unittest.TestCase):
    def test_validation_exact_selection_dedup_and_reject_mixed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/"第一条音频.wav";b=root/"第二条音频.mp3";extra=root/"unselected.flac"
            for p in (a,b,extra):p.touch()
            self.assertEqual(engine._validated_inputs([str(b),str(a),str(b)]),[b,a])
            self.assertEqual(engine._validated_inputs([str(root)]),[root])
            for paths in ([str(a),str(root)],[str(root/"missing.wav")],[""],[str(root/"readme.txt")]):
                with self.subTest(paths=paths),self.assertRaises(ValueError):engine._validated_inputs(paths)
    def test_engine_repeated_and_file_list_only_exact_selected_files(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/"A"/"相同.wav";b=root/"B"/"相同.mp3";c=root/"A"/"unselected.flac";out=root/"output"
            for p in (a,b,c):p.parent.mkdir(exist_ok=True);p.touch()
            manifest=root/"input list.txt";manifest.write_text(str(b)+"\n"+str(a)+"\n",encoding="utf-8")
            for cli in (["--input",str(b),"--input",str(a)],["--input-list",str(manifest)]):
                got=[]
                def fake(paths,**kw):got.append((paths,kw));return 2,0,0
                with patch.object(batch,"batch",side_effect=fake),patch.object(sys,"argv",["engine.py",*cli,"--output",str(out)]),patch.dict(os.environ,{}),patch("sys.stdout",new_callable=io.StringIO):engine.main()
                paths,kw=got[0]
                self.assertEqual(paths,[str(b),str(a)])
                self.assertEqual(kw["summary_directory"],out)
                routes=kw["explicit_output_dirs"]
                self.assertEqual(set(routes),{str(a).casefold(),str(b).casefold()})
                self.assertEqual(len(set(routes.values())),2)
                self.assertTrue(all(x.parent==out/"_ASMR_selected" for x in routes.values()))
    def test_real_batch_route_distinct_report_and_exact_order(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/"A"/"same.wav";b=root/"B"/"same.mp3";c=root/"A"/"other.flac";out=root/"output"
            for p in (a,b,c):p.parent.mkdir(exist_ok=True);p.touch()
            inputs=[b,a]
            routes=engine._explicit_output_routes(inputs,out)
            class Selector:
                def plan_source(self,src,**kw):self.last=src;return {"keep":[[0.,1.]],"keep_ratio":1.,"keep_s":1.}
            def fake_render(src,outdir,**kw):
                outdir.mkdir(parents=True,exist_ok=True)
                f=outdir/(src.stem+"_nextgen.flac");f.write_bytes(src.name.encode())
                return {"plan":kw["precomputed_plan"],"render":{"output":str(f),"render_s":.01},"decision_wall_s":.001}
            with patch.dict(os.environ,{"ASMR_OUTPUT_ROOT":str(out),"ASMR_NEXTGEN_RENDER_WORKERS":"2"}),patch.object(selector,"get_selector",return_value=Selector()),patch.object(product,"run",side_effect=fake_render):
                self.assertEqual(batch.batch([str(x) for x in inputs],mode="nextgen",log=lambda s:None,explicit_output_dirs=routes,summary_directory=out),(2,0,0))
            with (out/"batch_summary_nextgen.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
            self.assertEqual([Path(r["source"]) for r in rows],inputs)
            self.assertEqual(len({r["output"] for r in rows}),2)
            self.assertTrue(all(Path(r["output"]).is_file() for r in rows))
            self.assertNotIn(str(c),str(rows))
    def test_selected_merge_order_ignores_stale_unselected_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/"out";out.mkdir()
            a=root/"track01.wav";b=root/"track02.wav";c=root/"track03.wav"
            for p in (a,b,c):p.touch()
            outputs={p:out/(p.stem+"_nextgen.flac") for p in (a,b,c)}
            for f in outputs.values():f.write_bytes(b"fixture")
            with (out/"batch_summary_nextgen.csv").open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=["source","output","status"]);writer.writeheader()
                for p in (a,b,c):writer.writerow({"source":str(p),"output":str(outputs[p]),"status":"OK"})
            ts=[]
            def merge(files,target):ts.append((files,target));target.write_bytes(b"merged");return {"track_count":len(files),"normalized_for_compatibility":False}
            with patch.dict(os.environ,{"ASMR_OUTPUT_ROOT":str(out)}),patch.object(engine,"_concat_flac",side_effect=merge):
                p1=engine._export_album([b,a],out,"nextgen","both")
                self.assertEqual(ts[-1][0],[outputs[b],outputs[a]])
                self.assertTrue(all(p.is_file() for p in outputs.values()))
                p2=engine._export_album([a,c],out,"nextgen","album")
                self.assertNotEqual(p1,p2);self.assertTrue(outputs[b].is_file())
                self.assertFalse(outputs[a].exists());self.assertFalse(outputs[c].exists())
                self.assertTrue(p1.is_file() and p2.is_file())
    def test_folder_scan_does_not_reingest_explicit_collision_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/"x.wav").touch();derived=root/"_ASMR_selected"/"item";derived.mkdir(parents=True);(derived/"generated.wav").touch()
            with patch.dict(os.environ,{"ASMR_OUTPUT_ROOT":str(root)}):
                self.assertEqual([p.name for p,_ in batch.collect_inputs([str(root)])],["x.wav"])

if __name__=="__main__":unittest.main()
