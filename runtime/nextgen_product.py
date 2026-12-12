from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from nextgen_selector import get_selector
from virtual_timeline import ffmpeg_stage, output_duration

DEFAULT_XFADE_S = 0.08


def _run(args, **kwargs):
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    return subprocess.run(args, **kwargs)


def _codec_args(fmt: str):
    fmt = str(fmt).lower()
    if fmt == "flac":
        return ["-c:a", "flac", "-compression_level", "5"], ".flac"
    if fmt == "wav":
        return ["-c:a", "pcm_s24le"], ".wav"
    if fmt == "m4a":
        return ["-c:a", "aac", "-b:a", "256k"], ".m4a"
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", "320k"], ".mp3"
    raise ValueError(f"unsupported output format: {fmt}")


def render_keep(source: Path, keep, output: Path, *, xfade_s=DEFAULT_XFADE_S,
                output_format="flac"):
    """Render a NextGen KEEP plan directly from the original source once."""
    source = Path(source)
    output = Path(output)
    keep = [[float(a), float(b)] for a, b in keep if float(b) > float(a)]
    if not keep:
        raise ValueError("NextGen plan has no KEEP intervals")
    codec, suffix = _codec_args(output_format)
    if output.suffix.lower() != suffix:
        output = output.with_suffix(suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ffmpeg_stage("0:a", keep, "out", "ng", xfade=float(xfade_s))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".filter.txt", prefix="asmr_nextgen_",
        encoding="utf-8", delete=False
    ) as f:
        f.write(";\n".join(lines))
        filter_path = Path(f.name)
    t0 = time.perf_counter()
    try:
        _run([
            "ffmpeg", "-y", "-v", "error", "-i", str(source),
            "-filter_complex_script", str(filter_path),
            "-map", "[out]", *codec, str(output),
        ], check=True)
    finally:
        filter_path.unlink(missing_ok=True)
    return {
        "output": str(output),
        "render_s": time.perf_counter() - t0,
        "keep_segments": len(keep),
        "predicted_duration_s": output_duration(keep, float(xfade_s)),
        "output_bytes": output.stat().st_size,
        "output_format": str(output_format).lower(),
        "xfade_s": float(xfade_s),
        "filter_lines": len(lines),
    }


def run(source: Path, out_dir: Path, *, output_format="flac",
        xfade_s=DEFAULT_XFADE_S, plan_only=False,
        precomputed_plan=None, precomputed_decision_wall_s=None):
    source = Path(source).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if precomputed_plan is None:
        plan = get_selector().plan_source(source)
        decision_s = time.perf_counter() - t0
    else:
        plan = precomputed_plan
        decision_s = float(precomputed_decision_wall_s or 0.0)
    result = {
        "schema": "asmr_nextgen_product_v1",
        "authority": "PRODUCTION_DEFAULT_OOF_GATED",
        "source": str(source),
        "plan": plan,
        "decision_wall_s": decision_s,
        "render": None,
    }
    if not plan_only and plan.get("keep"):
        suffix = _codec_args(output_format)[1]
        out = out_dir / f"{source.stem}_nextgen{suffix}"
        result["render"] = render_keep(
            source, plan["keep"], out,
            xfade_s=xfade_s, output_format=output_format,
        )
    result["total_wall_s"] = time.perf_counter() - t0
    report = out_dir / f"{source.stem}_nextgen_report.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["report"] = str(report)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="+")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--format", choices=("flac", "wav", "m4a", "mp3"), default="flac")
    ap.add_argument("--xfade", type=float, default=DEFAULT_XFADE_S)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    for item in args.input:
        print(json.dumps(run(Path(item), args.out_dir, output_format=args.format,
                             xfade_s=args.xfade, plan_only=args.plan_only),
                         ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
