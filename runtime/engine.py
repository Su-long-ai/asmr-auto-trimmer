from __future__ import annotations
import argparse, os, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0,str(HERE))

def main():
    ap=argparse.ArgumentParser(description="ASMR Auto Trimmer v0.7.0 Boundary Refiner RC adapter")
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--mode",choices=("standard","aggressive"),default="standard")
    args=ap.parse_args()

    inp=Path(args.input).expanduser().resolve()
    out=Path(args.output).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)

    # All GPU subprocesses must use this exact managed environment.
    os.environ["ASMR_PYTHON"]=sys.executable
    os.environ["ASMR_V9_PYTHON"]=sys.executable
    os.environ["ASMR_OUTPUT_ROOT"]=str(out)

    from asmr_batch_trim import batch
    ok,rejected,failed=batch([str(inp)],mode=args.mode)
    print(f"[summary] ok={ok} rejected={rejected} failed={failed}",flush=True)
    if failed:
        raise SystemExit(2)

if __name__=="__main__":
    main()
