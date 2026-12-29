from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _valid_existing(source: Path, output: Path) -> bool:
    return (
        output.is_file()
        and output.stat().st_size > 100_000_000
        and output.stat().st_mtime_ns >= source.stat().st_mtime_ns
    )


def prepare(source: Path, output: Path | None, m2d_repo: Path, *,
            torchscript_output: Path | None = None, force: bool = False):
    source=Path(source).resolve()
    output=Path(output).resolve() if output is not None else None
    m2d_repo=Path(m2d_repo).resolve()
    torchscript_output=(
        Path(torchscript_output).resolve() if torchscript_output is not None else None
    )
    slim_ok=(output is None or (not force and _valid_existing(source,output)))
    ts_ok=(
        torchscript_output is None
        or (not force and _valid_existing(source,torchscript_output))
    )
    if slim_ok and ts_ok:
        return {
            "status":"REUSE",
            "output":str(output) if output is not None else None,
            "bytes":output.stat().st_size if output is not None else 0,
            "torchscript":str(torchscript_output) if torchscript_output else None,
            "torchscript_bytes":(
                torchscript_output.stat().st_size if torchscript_output else 0
            ),
        }

    if str(m2d_repo) not in sys.path:
        sys.path.insert(0,str(m2d_repo))
    import torch
    from examples.portable_m2d import PortableM2D

    # Reuse the exact slim state to construct the model when only the traced
    # graph is missing. Otherwise load the pinned full checkpoint once and
    # derive both runtime artifacts from the same model instance.
    model_source=(output if output is not None and slim_ok else source)
    model=PortableM2D(str(model_source))
    state={k:v.detach().cpu() for k,v in model.backbone.state_dict().items()}

    if output is not None and not slim_ok:
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp=output.with_name(output.name+".tmp")
        tmp.unlink(missing_ok=True)
        torch.save(state,tmp)
        check=torch.load(tmp,map_location="cpu",weights_only=False)
        if list(check.keys())!=list(state.keys()):
            tmp.unlink(missing_ok=True)
            raise RuntimeError("runtime checkpoint key mismatch")
        for key in state:
            if not torch.equal(state[key],check[key]):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"runtime checkpoint tensor mismatch: {key}")
        tmp.replace(output)

    built_ts=False
    if torchscript_output is not None and not ts_ok:
        from m2d_trace_receipt import source_valid,write_receipt
        if not source_valid(source):raise RuntimeError("Pinned source checkpoint hash mismatch")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to prepare the M2D TorchScript runtime")
        torchscript_output.parent.mkdir(parents=True,exist_ok=True)
        model=model.cuda().eval()
        example=torch.zeros((1,160000),dtype=torch.float32,device="cuda")
        with torch.inference_mode():
            eager=model(example)
            traced=torch.jit.trace(model,example,check_trace=False,strict=False)
            traced_out=traced(example)
        if not torch.equal(eager,traced_out):
            raise RuntimeError("M2D TorchScript trace changed model output")
        tmp_ts=torchscript_output.with_name(torchscript_output.name+".tmp")
        tmp_ts.unlink(missing_ok=True)
        torch.jit.save(traced,str(tmp_ts))
        loaded=torch.jit.load(str(tmp_ts),map_location="cpu").cuda().eval()
        with torch.inference_mode():
            loaded_out=loaded(example)
        if not torch.equal(eager,loaded_out):
            tmp_ts.unlink(missing_ok=True)
            raise RuntimeError("saved M2D TorchScript output mismatch")
        tmp_ts.replace(torchscript_output)
        write_receipt(torchscript_output,source)
        built_ts=True

    return {
        "status":"BUILT",
        "output":str(output) if output is not None else None,
        "bytes":output.stat().st_size if output is not None else 0,
        "parameters":len(state),
        "torchscript":str(torchscript_output) if torchscript_output else None,
        "torchscript_built":built_ts,
        "torchscript_bytes":(
            torchscript_output.stat().st_size
            if torchscript_output is not None and torchscript_output.is_file() else 0
        ),
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--m2d-repo",type=Path,required=True)
    ap.add_argument("--torchscript-output",type=Path)
    ap.add_argument("--force",action="store_true")
    args=ap.parse_args()
    print(prepare(
        args.source,args.output,args.m2d_repo,
        torchscript_output=args.torchscript_output,force=args.force,
    ))


if __name__=="__main__":
    main()
