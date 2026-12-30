from __future__ import annotations
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime_paths import m2d_torchscript,m2d_checkpoint,m2d_repo
from m2d_trace_receipt import trace_valid,receipt_path,source_valid
from inference_backend import (backend,onnx_path,read_receipt,receipt_path as onnx_receipt,digest,SCHEMA,ORTH_VERSION,SOURCE_BYTES,SOURCE_SHA256,SOURCE_REVISION)

def require(ok,msg):
    if not ok:raise SystemExit("VERIFY_FAIL: "+msg)


def build_onnx_receipt(graph,calibration):
    import numpy as np
    from m2d_dml_runtime import load_dml
    graph=Path(graph);calibration=Path(calibration)
    with np.load(calibration) as z:
        clips=z["clips"];ref=z["reference"];cpu_delta=float(z["cpu_trace_max_abs"])
        require(str(z["source_sha256"])==SOURCE_SHA256 and str(z["source_revision"])==SOURCE_REVISION and str(z["compiler"])=="2.13.0+cpu" and str(z["onnx"])=="1.22.0","unexpected compiler receipt")
    require(clips.shape==(4,160000) and ref.shape==(4,62,3840),"calibration shape")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="asmr_dml_verify_") as td:
        infer,meta,sess=load_dml(graph,True,Path(td)/"profile")
        got=infer(clips)
        profile=Path(sess.end_profiling());events=json.loads(profile.read_text(encoding="utf-8"));providers={r.get("args",{}).get("provider") for r in events if r.get("cat")=="Node" and r.get("args",{}).get("provider")}
        require(providers=={"DmlExecutionProvider"},"GPU execution not exclusively DirectML")
        error=float(np.max(np.abs(ref-got)));mean=float(np.mean(np.abs(ref-got)))
        # Gate above the observed FP32 conversion variation, not a promised global error bound.
        require(np.isfinite(error) and error<=0.001 and mean<=0.00003,"ONNX calibration mismatch")
    rec={"schema":SCHEMA,"source_sha256":SOURCE_SHA256,"source_revision":SOURCE_REVISION,"source_bytes":SOURCE_BYTES,
         "opset":17,"dtype":"float32","input_shape":[1,160000],"output_shape":[1,62,3840],"ort_version":ORTH_VERSION,
         "graph_sha256":digest(graph),"graph_bytes":graph.stat().st_size,"cpu_trace_max_abs":cpu_delta,
         "calibration_max_abs":error,"calibration_mean_abs":mean,"compiler_torch":"2.13.0+cpu","compiler_onnx":"1.22.0",
         "provider":"DmlExecutionProvider","all_profile_nodes_directml":True}
    p=onnx_receipt(graph);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8");tmp.replace(p)
    read_receipt(graph,hash_graph=True)
    print("ONNX_BUILD_VERIFIED",json.dumps(rec),flush=True)

def main():
    if len(sys.argv)==3 and sys.argv[1]=="--check-trace":
        require(trace_valid(Path(sys.argv[2])),"Missing or invalid exact trace receipt");print("TRACE_VERIFIED");return
    if len(sys.argv)==3 and sys.argv[1]=="--check-onnx":
        read_receipt(Path(sys.argv[2]),hash_graph=True);print("ONNX_VERIFIED");return
    if len(sys.argv)==4 and sys.argv[1]=="--verify-onnx-build":
        build_onnx_receipt(sys.argv[2],sys.argv[3]);return
    require(shutil.which("ffmpeg") is not None,"ffmpeg not on PATH")
    require(shutil.which("ffprobe") is not None,"ffprobe not on PATH")
    import numpy as np
    require(np.__version__=="1.26.4",f"unexpected NumPy {np.__version__}")
    import asmr_batch_trim,nextgen_product,nextgen_selector
    ng=nextgen_selector.get_selector()
    require(ng.meta.get("schema")=="asmr_nextgen_runtime_heads_v1","unexpected NextGen head schema")
    require(ng.selector=={"alpha_local":.15,"alpha_interval":.85,"beta_contrast60":.25,"bias":.25,"segment_cost":4.0,"min_keep_s":6.0},"NextGen selector drift")
    manifest=json.loads((ROOT/"release_manifest.json").read_text(encoding="utf-8-sig"))
    require(manifest.get("version")== (ROOT/"VERSION").read_text(encoding="utf-8-sig").strip(),"version mismatch")
    require(manifest.get("candidate_status") in ("PRODUCTION","RELEASE_CANDIDATE"),"invalid release state")
    for name in ("nextgen_runtime_heads_v1.npz","nextgen_runtime_heads_v1.json"):
        path=ROOT/name;record=manifest["artifacts"]["runtime/"+name]
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==record["sha256"],"frozen head mismatch: "+name)
    if backend()=="directml":
        from m2d_dml_runtime import get_dml_infer
        out=get_dml_infer()(np.zeros((1,160000),np.float32))
        require(out.shape==(1,62,3840) and bool(np.isfinite(out).all()),"DirectML output geometry")
        print("VERIFY_OK");print("Runtime: DirectML FP32 NextGen GPU; no PyTorch required.");print("M2D output shape:",tuple(out.shape));return
    import torch
    require(torch.__version__=="2.13.0+cu126",f"unexpected torch {torch.__version__}")
    require(torch.cuda.is_available(),"NextGen requires CUDA")
    trace=m2d_torchscript()
    if trace is not None:
        if receipt_path(trace).is_file():require(trace_valid(trace),"Exact trace receipt/hash mismatch")
        else:
            # Older compatible installations may have a traced artifact but no receipt. Verify their exact pinned full checkpoint.
            require(source_valid(m2d_checkpoint()),"Older unreceipted trace requires the pinned original checkpoint")
    else:
        require(source_valid(m2d_checkpoint()),"Pinned full M2D checkpoint missing or invalid")
        require(m2d_repo().is_dir(),"M2D fallback source missing")
    from asmr_v2_shadow import get_m2d_model
    model=get_m2d_model()
    with torch.inference_mode():out=model(torch.zeros((1,160000),dtype=torch.float32,device="cuda"))
    require(out.ndim==3 and out.shape[0]==1 and out.shape[1]==62 and out.shape[2]==3840 and bool(torch.isfinite(out).all()),"M2D output geometry invalid")
    print("VERIFY_OK");print("Runtime: existing verified CUDA NextGen compatibility fallback.");print("M2D output shape:",tuple(out.shape))
if __name__=="__main__":main()
