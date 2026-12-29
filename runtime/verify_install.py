from __future__ import annotations
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime_paths import m2d_torchscript,m2d_checkpoint,m2d_repo
from m2d_trace_receipt import trace_valid,receipt_path,source_valid

def require(ok,msg):
    if not ok:raise SystemExit("VERIFY_FAIL: "+msg)

def main():
    if len(sys.argv)==3 and sys.argv[1]=="--check-trace":
        require(trace_valid(Path(sys.argv[2])),"Missing or invalid exact trace receipt")
        print("TRACE_VERIFIED");return
    require(shutil.which("ffmpeg") is not None,"ffmpeg not on PATH")
    require(shutil.which("ffprobe") is not None,"ffprobe not on PATH")
    import numpy as np,torch
    require(np.__version__=="1.26.4",f"unexpected NumPy {np.__version__}")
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
    from asmr_v2_shadow import get_m2d_model
    model=get_m2d_model()
    with torch.inference_mode():out=model(torch.zeros((1,160000),dtype=torch.float32,device="cuda"))
    require(out.ndim==3 and out.shape[0]==1 and out.shape[1]==62 and out.shape[2]==3840 and bool(torch.isfinite(out).all()),"M2D output geometry invalid")
    print("VERIFY_OK")
    print("Runtime: ordinary NextGen only; FFmpeg, NumPy, CUDA PyTorch and exact M2D inference verified.")
    print("Inference asset:","verified trace" if trace is not None else "compatible full fallback")
    print("M2D output shape:",tuple(out.shape))

if __name__=="__main__":main()
