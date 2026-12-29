from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0,str(HERE))


def _run_hidden(cmd: list[str]) -> subprocess.CompletedProcess:
    kwargs={}
    if os.name=="nt":
        kwargs["creationflags"]=getattr(subprocess,"CREATE_NO_WINDOW",0x08000000)
        si=subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow=0
        kwargs["startupinfo"]=si
    return subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", **kwargs
    )


def _natural_key(text: str):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", text)
    ]


def _safe_album_name(name: str) -> str:
    name=re.sub(r'[<>:"/\\|?*]+', "_", str(name)).strip(" .")
    return name or "album"


def _audio_signature(path: Path) -> dict:
    p=_run_hidden([
        "ffprobe","-v","error","-select_streams","a:0",
        "-show_entries","stream=sample_rate,channels,channel_layout",
        "-of","json",str(path),
    ])
    if p.returncode!=0:
        raise RuntimeError(f"ffprobe failed for {path.name}: {p.stderr.strip()[-500:]}")
    data=json.loads(p.stdout or "{}")
    streams=data.get("streams") or []
    if not streams:
        raise RuntimeError(f"no audio stream: {path}")
    s=streams[0]
    return {
        "sample_rate":int(s.get("sample_rate") or 0),
        "channels":int(s.get("channels") or 0),
        "channel_layout":str(s.get("channel_layout") or ""),
    }


def _concat_list_line(path: Path) -> str:
    # concat demuxer accepts forward slashes on Windows. Escape single quotes
    # using ffmpeg's documented shell-style sequence.
    text=str(path.resolve()).replace("\\","/")
    text=text.replace("'","'\\''")
    return "file '"+text+"'\n"


def _concat_flac(inputs: list[Path], output: Path) -> dict:
    if not inputs:
        raise ValueError("no album inputs")
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp_output=output.with_name(output.stem+".tmp.flac")
    tmp_output.unlink(missing_ok=True)

    signatures=[_audio_signature(p) for p in inputs]
    same_signature=all(x==signatures[0] for x in signatures[1:])
    normalized=False
    temp_root=None
    concat_inputs=list(inputs)

    try:
        if not same_signature:
            normalized=True
            target_sr=max(max(x["sample_rate"],1) for x in signatures)
            target_ch=max(max(x["channels"],1) for x in signatures)
            temp_root=Path(tempfile.mkdtemp(prefix="asmr_album_normalize_"))
            concat_inputs=[]
            for idx,src in enumerate(inputs,1):
                dst=temp_root/f"{idx:05d}.flac"
                p=_run_hidden([
                    "ffmpeg","-hide_banner","-loglevel","error","-y",
                    "-i",str(src),"-map","0:a:0","-vn",
                    "-ar",str(target_sr),"-ac",str(target_ch),
                    "-c:a","flac","-compression_level","8",str(dst),
                ])
                if p.returncode!=0:
                    raise RuntimeError(
                        f"album normalize failed for {src.name}: {p.stderr.strip()[-1200:]}"
                    )
                concat_inputs.append(dst)

        fd,list_name=tempfile.mkstemp(prefix="asmr_album_concat_",suffix=".txt")
        os.close(fd)
        list_path=Path(list_name)
        try:
            list_path.write_text(
                "".join(_concat_list_line(p) for p in concat_inputs),
                encoding="utf-8",
            )
            p=_run_hidden([
                "ffmpeg","-hide_banner","-loglevel","error","-y",
                "-f","concat","-safe","0","-i",str(list_path),
                "-map","0:a:0","-vn","-c:a","flac","-compression_level","8",
                str(tmp_output),
            ])
            if p.returncode!=0:
                raise RuntimeError(f"album concat failed: {p.stderr.strip()[-1500:]}")
        finally:
            list_path.unlink(missing_ok=True)

        if not tmp_output.is_file() or tmp_output.stat().st_size<=0:
            raise RuntimeError("album concat produced no output")
        if output.exists():
            output.unlink()
        tmp_output.replace(output)
        return {
            "output":str(output),
            "track_count":len(inputs),
            "normalized_for_compatibility":normalized,
            "input_signatures":signatures,
            "output_signature":_audio_signature(output),
        }
    finally:
        tmp_output.unlink(missing_ok=True)
        if temp_root is not None:
            shutil.rmtree(temp_root,ignore_errors=True)


def _collect_successful_tracks(inp, out: Path, mode: str):
    from asmr_batch_trim import collect_inputs
    inputs=[inp] if isinstance(inp,Path) else list(inp)
    pairs=collect_inputs([str(p) for p in inputs])
    if len(inputs)==1 and inputs[0].is_dir():
        inp=inputs[0]
        pairs=sorted(
            pairs,
            key=lambda item:_natural_key(
                str(item[0].relative_to(inp)).replace("\\","/")
            ),
        )

    summary_name={
        "standard":"batch_summary.csv",
        "aggressive":"batch_summary_aggressive.csv",
        "nextgen":"batch_summary_nextgen.csv",
    }.get(mode,"batch_summary.csv")
    summary=out/summary_name
    if not summary.is_file():
        return []
    with summary.open("r",newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    row_by_source={}
    for row in rows:
        src=row.get("source","")
        if src:
            try:
                row_by_source[str(Path(src).resolve()).casefold()]=row
            except Exception:
                pass

    tracks=[]
    for src,_root in pairs:
        row=row_by_source.get(str(src.resolve()).casefold())
        if not row or str(row.get("status","")).upper()!="OK":
            continue
        product=Path(row.get("output",""))
        if product.is_file():
            tracks.append((src,product))
    return tracks


def _export_album(inp, out: Path, mode: str, layout: str):
    inputs=[inp] if isinstance(inp,Path) else list(inp)
    if not inputs or (len(inputs)==1 and not inputs[0].is_dir()):
        print("[album] single-file input: album merge is not applicable; keeping normal track output.",flush=True)
        return None

    pairs=_collect_successful_tracks(inp,out,mode)
    if not pairs:
        print("[album] no successful tracks to merge.",flush=True)
        return None

    suffix={
        "aggressive":"_aggressive_merged.flac",
        "nextgen":"_nextgen_merged.flac",
    }.get(mode,"_merged.flac")
    if len(inputs)==1:
        album_name=inputs[0].name
        album_root=str(inputs[0])
    else:
        # A different explicit subset must not overwrite a previous merged
        # selection. Preserve the supplied ordering and identify the subset.
        parents={str(p.parent).casefold() for p in inputs}
        label=inputs[0].parent.name if len(parents)==1 else "selected_tracks"
        token=hashlib.sha256("\n".join(str(p).casefold() for p in inputs).encode("utf-8")).hexdigest()[:12]
        album_name=f"{label[:40]}_selected_{token}"
        album_root=str(inputs[0].parent) if len(parents)==1 else None
    album_path=out/f"{_safe_album_name(album_name)}{suffix}"
    print(f"[album] merging {len(pairs)} successful track(s) -> {album_path.name}",flush=True)
    meta=_concat_flac([p for _src,p in pairs],album_path)
    meta.update({
        "schema":"asmr_album_merge_v1",
        "layout":layout,
        "album_root":album_root,
        "ordered_tracks":[
            {"source":str(src),"trimmed":str(product)}
            for src,product in pairs
        ],
    })
    report_name={
        "aggressive":"album_merge_aggressive.json",
        "nextgen":"album_merge_nextgen.json",
    }.get(mode,"album_merge.json")
    report=out/report_name
    report.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(
        f"[album] done: {album_path.name}; "
        f"tracks={meta['track_count']} normalized={meta['normalized_for_compatibility']}",
        flush=True,
    )

    if layout=="album":
        deleted=0
        for _src,product in pairs:
            try:
                if product.resolve()!=album_path.resolve() and product.is_file():
                    product.unlink()
                    deleted+=1
            except Exception as exc:
                print(f"[album] warning: could not remove {product.name}: {exc}",flush=True)
        print(f"[album] album-only mode: removed {deleted} individual FLAC product(s); reports kept.",flush=True)
    return album_path


SUPPORTED_INPUT_SUFFIXES={".wav",".flac",".mp3",".m4a",".aac",".ogg",".opus",".wma"}

def _validated_inputs(raw):
    paths=[]
    seen=set()
    for entry in raw:
        if not entry or not entry.strip():raise ValueError("empty selected input")
        p=Path(entry).expanduser().resolve()
        key=str(p).casefold() if os.name=="nt" else str(p)
        if key in seen:continue
        seen.add(key)
        if not p.is_dir() and (not p.is_file() or p.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES):
            raise ValueError(f"unsupported or missing selected input: {p}")
        paths.append(p)
    if not paths:
        raise ValueError("no input selected")
    if len(paths)>1 and any(p.is_dir() for p in paths):
        raise ValueError("select audio files, or exactly one source directory")
    return paths


def _explicit_output_routes(inputs,out):
    """Keep normal filenames, but isolate equal-stem explicit selections."""
    if len(inputs)<2:return {}
    groups={}
    for p in inputs:
        groups.setdefault(p.stem.casefold(),[]).append(p)
    routes={}
    for colliding in groups.values():
        if len(colliding)<2:continue
        for p in colliding:
            # Absolute identity gives a stable disjoint path across folders
            # and extensions. Preserve the old product naming within it.
            token=hashlib.sha256(str(p).casefold().encode("utf-8")).hexdigest()[:16]
            sub=_safe_album_name(p.stem[:42])+"_"+p.suffix[1:].lower()+"_"+token
            routes[str(p).casefold()]=out/"_ASMR_selected"/sub
    return routes


def main():
    ap=argparse.ArgumentParser(description="ASMR Auto Trimmer v0.7.8 Boundary Refiner adapter")
    pick=ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--input",action="append",help="one audio path; repeat for an exact selection")
    pick.add_argument("--input-list",help="UTF-8 file containing one selected audio path per line")
    ap.add_argument("--output",required=True)
    ap.add_argument("--mode",choices=("standard","aggressive","nextgen"),default="nextgen")
    ap.add_argument("--format",choices=("flac","wav","m4a","mp3"),default="flac")
    ap.add_argument(
        "--output-layout",
        choices=("tracks","album","both"),
        default="tracks",
        help="tracks=individual FLACs, album=merged FLAC only, both=individual + merged",
    )
    ap.add_argument(
        "--nextgen-precise", action="store_true",
        help="Enable guarded FULL_DELETE enhancement only in NextGen (default off).",
    )
    args=ap.parse_args()
    precise=bool(args.nextgen_precise and args.mode=="nextgen")
    if args.nextgen_precise and not precise:
        print("[precise] ignored outside NextGen mode.",flush=True)

    try:
        raw=args.input if args.input_list is None else Path(args.input_list).read_text(encoding="utf-8-sig").splitlines()
        inputs=_validated_inputs(raw)
    except (OSError,ValueError) as exc:
        ap.error(str(exc))
    out=Path(args.output).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)

    # All GPU subprocesses must use this exact selected environment.
    os.environ["ASMR_PYTHON"]=sys.executable
    os.environ["ASMR_V9_PYTHON"]=sys.executable
    os.environ["ASMR_OUTPUT_ROOT"]=str(out)

    from asmr_batch_trim import batch
    def live_log(message):
        print(message,flush=True)
    multi=len(inputs)>1
    routing={}
    if multi or inputs[0].is_dir():routing["summary_directory"]=out
    if multi:routing["explicit_output_dirs"]=_explicit_output_routes(inputs,out)
    ok,rejected,failed=batch(
        [str(p) for p in inputs],log=live_log,mode=args.mode,output_format=args.format,
        nextgen_precise=precise,**routing
    )
    print(f"[summary] ok={ok} rejected={rejected} failed={failed}",flush=True)
    if failed:
        raise SystemExit(2)

    if args.output_layout in ("album","both"):
        try:
            _export_album(inputs[0] if len(inputs)==1 else inputs,out,args.mode,args.output_layout)
        except Exception as exc:
            print(f"[album-error] {type(exc).__name__}: {exc}",flush=True)
            # Preserve individual products on merge failure.
            raise SystemExit(3)


if __name__=="__main__":
    main()
