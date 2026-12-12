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


def prepare(source: Path, output: Path, m2d_repo: Path, *, force: bool = False):
    source = Path(source).resolve()
    output = Path(output).resolve()
    m2d_repo = Path(m2d_repo).resolve()
    if not force and _valid_existing(source, output):
        return {"status": "REUSE", "output": str(output), "bytes": output.stat().st_size}

    if str(m2d_repo) not in sys.path:
        sys.path.insert(0, str(m2d_repo))
    import torch
    from examples.portable_m2d import PortableM2D

    model = PortableM2D(str(source))
    state = {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    tmp.unlink(missing_ok=True)
    torch.save(state, tmp)

    check = torch.load(tmp, map_location="cpu", weights_only=False)
    if list(check.keys()) != list(state.keys()):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("runtime checkpoint key mismatch")
    for key in state:
        if not torch.equal(state[key], check[key]):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"runtime checkpoint tensor mismatch: {key}")
    tmp.replace(output)
    return {
        "status": "BUILT",
        "output": str(output),
        "bytes": output.stat().st_size,
        "parameters": len(state),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--m2d-repo", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    print(prepare(args.source, args.output, args.m2d_repo, force=args.force))


if __name__ == "__main__":
    main()
