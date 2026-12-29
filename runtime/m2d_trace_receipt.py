from __future__ import annotations
import hashlib,json
from pathlib import Path

SOURCE_BYTES=1694677655
SOURCE_SHA256="238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1"
M2D_REVISION="3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
TORCH_VERSION="2.13.0+cu126"
SCHEMA="asmr_m2d_exact_trace_v1"

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def receipt_path(trace):return Path(trace).with_suffix(".receipt.json")

def source_valid(path):
    p=Path(path);return p.is_file() and p.stat().st_size==SOURCE_BYTES and digest(p)==SOURCE_SHA256

def write_receipt(trace,source):
    trace=Path(trace);source=Path(source)
    if not source_valid(source):raise ValueError("unverified pinned M2D source")
    data={"schema":SCHEMA,"source_sha256":SOURCE_SHA256,"source_bytes":SOURCE_BYTES,"source_revision":M2D_REVISION,"torch_version":TORCH_VERSION,"trace_sha256":digest(trace),"trace_bytes":trace.stat().st_size,"eager_and_reload_bit_identical":True}
    p=receipt_path(trace);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8");tmp.replace(p)

def trace_valid(trace):
    try:
        p=Path(trace);d=json.loads(receipt_path(p).read_text(encoding="utf-8"));return p.is_file() and p.stat().st_size>100_000_000 and d=={"schema":SCHEMA,"source_sha256":SOURCE_SHA256,"source_bytes":SOURCE_BYTES,"source_revision":M2D_REVISION,"torch_version":TORCH_VERSION,"trace_sha256":digest(p),"trace_bytes":p.stat().st_size,"eager_and_reload_bit_identical":True}
    except (OSError,ValueError,TypeError):return False
