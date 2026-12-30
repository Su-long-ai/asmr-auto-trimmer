from __future__ import annotations
import json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
RUNTIME=Path(__file__).resolve().parents[1]/"runtime"
sys.path.insert(0,str(RUNTIME))
import inference_backend as ib
import nextgen_selector as selector
class DirectMlBackendTests(unittest.TestCase):
    def fixture(self,root):
        graph=root/"probe.onnx"
        with graph.open("wb") as f:f.truncate(100000001)
        rec={"schema":ib.SCHEMA,"source_sha256":ib.SOURCE_SHA256,"source_revision":ib.SOURCE_REVISION,
        "source_bytes":ib.SOURCE_BYTES,"opset":17,"dtype":"float32","input_shape":[1,160000],"output_shape":[1,62,3840],"ort_version":ib.ORTH_VERSION,
        "graph_sha256":ib.digest(graph),"graph_bytes":graph.stat().st_size,"compiler_torch":"2.13.0+cpu","compiler_onnx":"1.22.0","calibration_max_abs":0.0001,
        "calibration_mean_abs":0.000001,"all_profile_nodes_directml":True}
        ib.receipt_path(graph).write_text(json.dumps(rec),encoding="utf-8")
        return graph,rec
    def test_backend_cache_namespace_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);graph,rec=self.fixture(root);source=root/"source.wav";source.write_bytes(b"audio")
            with patch.dict(os.environ,{"ASMR_BACKEND":"directml","ASMR_M2D_ONNX":str(graph)}):
                self.assertEqual(ib.backend(),"directml");self.assertEqual(ib.read_receipt(graph,hash_graph=True),rec)
                dc=ib.cache_path(source,root);self.assertIn(rec["graph_sha256"],str(dc))
                with patch.dict(os.environ,{"ASMR_BACKEND":"cuda"}):
                    cc=ib.cache_path(source,root);self.assertIn("m2d_decision_v1",str(cc));self.assertNotEqual(cc,dc)
                with graph.open("r+b") as f:f.write(b"!")
                with self.assertRaises(ValueError):ib.read_receipt(graph,hash_graph=True)
    def test_receipt_rejects_unverified_or_missing_graph(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);graph,rec=self.fixture(root)
            rec["all_profile_nodes_directml"]=False;ib.receipt_path(graph).write_text(json.dumps(rec))
            with self.assertRaises(ValueError):ib.read_receipt(graph)
            ib.receipt_path(graph).unlink()
            with self.assertRaises(OSError):ib.read_receipt(graph)
    def test_directml_warm_selector_reads_only_its_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/"source.wav";src.write_bytes(b"audio");cp=p/"cache.npz"
            np.savez(cp,features=np.zeros((2,3840),np.float32),centers=np.array([1.,2.]),duration=3.)
            with patch.dict(os.environ,{"ASMR_BACKEND":"directml"}),patch.object(ib,"cache_path",return_value=cp):
                x,c,dur,meta=selector._load_decision_cache(src)
                self.assertEqual(x.shape,(2,3840));self.assertEqual(dur,3.);self.assertTrue(meta["cache_hit"])
    def test_backend_explicit_invalid_rejected(self):
        with patch.dict(os.environ,{"ASMR_BACKEND":"typo"}):
            with self.assertRaises(ValueError):ib.backend()
