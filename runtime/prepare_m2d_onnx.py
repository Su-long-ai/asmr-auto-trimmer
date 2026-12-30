from __future__ import annotations
"""Local FP32 graph compiler for an independently obtained, pinned evaluation asset."""
import argparse,json,os,sys
from pathlib import Path
from inference_backend import SOURCE_SHA256,SOURCE_BYTES,SOURCE_REVISION,digest
from m2d_trace_receipt import trace_valid
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path);p.add_argument("--m2d-repo",type=Path);p.add_argument("--trace",type=Path)
    p.add_argument("--graph",type=Path,required=True);p.add_argument("--calibration",type=Path,required=True)
    a=p.parse_args()
    if a.trace:
        if not trace_valid(a.trace):raise ValueError("Only a verified pinned-source trace may be reused")
    else:
        if not a.source or not a.source.is_file() or a.source.stat().st_size!=SOURCE_BYTES or digest(a.source)!=SOURCE_SHA256:raise ValueError("Pinned original source SHA-256 mismatch")
        if a.source.parent.name!="m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025":raise ValueError("Pinned M2D weight parent must match model geometry")
        if not a.m2d_repo or not (a.m2d_repo/"examples/portable_m2d.py").is_file():raise ValueError("Pinned M2D source missing")
        if (a.m2d_repo/".asmr_source_revision").read_text(encoding="utf-8-sig").strip()!=SOURCE_REVISION:raise ValueError("Pinned source revision missing")
        sys.path.insert(0,str(a.m2d_repo))
        # Trusted pinned input only; do not modify the upstream source files.
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]="1"
    import numpy as np,torch,onnx
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    if torch.__version__!="2.13.0+cpu" or onnx.__version__!="1.22.0":raise RuntimeError("Unexpected compiler version")
    if a.trace:model=torch.jit.load(str(a.trace),map_location="cpu").eval()
    else:
        from examples.portable_m2d import PortableM2D
        model=PortableM2D(str(a.source)).cpu().eval()
    rng=np.random.default_rng(7119);t=np.arange(160000,dtype=np.float32)/16000
    clips=np.stack([np.zeros(160000,np.float32),rng.standard_normal(160000,dtype=np.float32)*.012,(np.sin(2*np.pi*(400*t+36*t*t))*.008).astype(np.float32),(rng.standard_normal(160000,dtype=np.float32)*np.exp(-6*(t%1.7))*.04).astype(np.float32)])
    def inference(m,x):
        with torch.inference_mode():return m(torch.from_numpy(x[None,:])).float().cpu().numpy()
    reference=np.stack([inference(model,x)[0] for x in clips])
    if reference.shape!=(4,62,3840) or not np.all(np.isfinite(reference)):raise RuntimeError("Pinned CPU reference geometry")
    with torch.inference_mode():
        traced=model if a.trace else torch.jit.trace(model,torch.zeros((1,160000),dtype=torch.float32),check_trace=False,strict=False)
    got=np.stack([inference(traced,x)[0] for x in clips]);delta=float(np.max(np.abs(got-reference)))
    if delta>0.0003:raise RuntimeError("CPU trace changed source inference: "+str(delta))
    tmp=a.graph.with_name(a.graph.name+".tmp");a.graph.parent.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(traced,torch.zeros((1,160000),dtype=torch.float32),str(tmp),input_names=["waveform"],output_names=["frames"],opset_version=17,dynamo=False,do_constant_folding=True,external_data=False)
    onnx.checker.check_model(str(tmp));tmp.replace(a.graph)
    with a.calibration.open("wb") as f:np.savez(f,clips=clips,reference=reference,cpu_trace_max_abs=np.float64(delta),source_sha256=SOURCE_SHA256,source_revision=SOURCE_REVISION,compiler=torch.__version__,onnx=onnx.__version__)
    print(json.dumps({"status":"ONNX_BUILT","graph_bytes":a.graph.stat().st_size,"graph_sha256":digest(a.graph),"cpu_trace_max_abs":delta,"torch":torch.__version__,"onnx":onnx.__version__}),flush=True)
if __name__=="__main__":main()
