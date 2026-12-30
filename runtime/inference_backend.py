from __future__ import annotations
import hashlib,json,os,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODEL_REL=Path("models/m2d_clap_2025/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.runtime-m2d.onnx")
SCHEMA="asmr_m2d_onnx_fp32_v1"
ORTH_VERSION="1.24.4"
SOURCE_SHA256="238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1"
SOURCE_REVISION="3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
SOURCE_BYTES=1694677655
def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def onnx_path():
    explicit=os.environ.get("ASMR_M2D_ONNX")
    return Path(explicit).expanduser() if explicit else ROOT/MODEL_REL
def backend():
    mode=os.environ.get("ASMR_BACKEND","").strip().lower()
    if mode:
        if mode not in ("directml","cuda"):raise ValueError("ASMR_BACKEND must be directml or cuda")
        return mode
    return "directml" if os.environ.get("ASMR_M2D_ONNX") or onnx_path().exists() else "cuda"
def receipt_path(graph):return Path(graph).with_suffix(".receipt.json")
def read_receipt(graph,*,hash_graph=False):
    graph=Path(graph);rec=json.loads(receipt_path(graph).read_text(encoding="utf-8"))
    if rec.get("schema")!=SCHEMA or rec.get("source_sha256")!=SOURCE_SHA256 or rec.get("source_revision")!=SOURCE_REVISION or rec.get("source_bytes")!=SOURCE_BYTES or rec.get("opset")!=17 or rec.get("dtype")!="float32" or rec.get("input_shape")!=[1,160000] or rec.get("output_shape")!=[1,62,3840] or rec.get("ort_version")!=ORTH_VERSION or not re.fullmatch("[0-9a-f]{64}",str(rec.get("graph_sha256",""))):
        raise ValueError("invalid M2D ONNX receipt")
    if rec.get("all_profile_nodes_directml") is not True or rec.get("compiler_torch")!="2.13.0+cpu" or rec.get("compiler_onnx")!="1.22.0" or not (0<=rec.get("calibration_max_abs",float("inf"))<=.001) or not (0<=rec.get("calibration_mean_abs",float("inf"))<=.00003):raise ValueError("unverified DirectML calibration")
    if not graph.is_file() or graph.stat().st_size!=rec.get("graph_bytes") or graph.stat().st_size<100_000_000:
        raise ValueError("M2D ONNX graph missing or size mismatch")
    if hash_graph and digest(graph)!=rec["graph_sha256"]:raise ValueError("M2D ONNX SHA-256 mismatch")
    return rec
def cache_path(source,root=ROOT):
    p=Path(source);st=p.stat()
    k=hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    if backend()=="cuda":return Path(root)/".v2_shadow_cache"/"m2d_decision_v1"/f"{k}.npz"
    rec=read_receipt(onnx_path())
    return Path(root)/".v2_shadow_cache"/"m2d_decision_dml_fp32_v1"/rec["graph_sha256"]/f"{k}.npz"
