from __future__ import annotations
import argparse,hashlib,json,os,queue,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,torch

HERE=Path(__file__).resolve().parent
LEGACY_TRUTH=HERE/"v2_shadow_truth_v3.json"
ACTIVE_TRUTH=HERE/"asmr_user_labels_fresh_v1.json"
TRUTH=LEGACY_TRUTH  # legacy frozen-baseline compatibility only; not active user truth
ICACHE=HERE/".v2_shadow_cache"/"m2d_clap_2025_v1"
FCACHE=HERE/".v2_shadow_cache"/"m2d_fulltrack_frames_v2"
DCACHE=HERE/".v2_shadow_cache"/"m2d_decision_v1"
from runtime_paths import m2d_repo, m2d_runtime_checkpoint, m2d_torchscript
M2D_TORCHSCRIPT=m2d_torchscript()
M2D_REPO=m2d_repo() if M2D_TORCHSCRIPT is None else None
WEIGHT=m2d_runtime_checkpoint() if M2D_TORCHSCRIPT is None else None
HEAD_NPZ=HERE/"v2_preference_head_v1.npz"
HEAD_META=HERE/"v2_preference_head_v1.json"
SR=16000;BLOCK_S=10.0;BLOCK_N=int(SR*BLOCK_S);FRAME_S=10/62
POOL_S=2.0;STRIDE_S=1.0;WIN=max(1,round(POOL_S/FRAME_S));STR=max(1,round(STRIDE_S/FRAME_S))
LINEAR_PROBE_C=0.1
DEFAULT_DP_COST=24.0
DP_COST_PROVENANCE="historical_group_holdout_global_pareto_20261125"
RENDER_XFADE_SECONDS=0.08

def hidden_run(args,**kw):
    if hasattr(subprocess,"CREATE_NO_WINDOW"):kw.setdefault("creationflags",subprocess.CREATE_NO_WINDOW)
    return subprocess.run(args,**kw)

class FrozenPreferenceProbe:
    def __init__(self,mean,scale,coef,intercept):
        self.mean=np.asarray(mean,dtype=np.float64)
        self.scale=np.asarray(scale,dtype=np.float64)
        self.coef=np.asarray(coef,dtype=np.float64)
        self.intercept=float(np.asarray(intercept).reshape(-1)[0])

    def predict_proba(self,X):
        x=np.asarray(X,dtype=np.float64)
        z=(x-self.mean)/self.scale
        logit=z@self.coef+self.intercept
        p=1.0/(1.0+np.exp(-np.clip(logit,-60.0,60.0)))
        return np.stack([1.0-p,p],axis=1)

def load_frozen_probe():
    if not HEAD_NPZ.is_file() or not HEAD_META.is_file():
        raise FileNotFoundError("frozen V2 preference head is missing")
    meta=json.loads(HEAD_META.read_text(encoding="utf-8"))
    truth_sha=hashlib.sha256(TRUTH.read_bytes()).hexdigest()
    if str(meta.get("truth_sha256") or "").lower()!=truth_sha.lower():
        raise RuntimeError("frozen preference head truth fingerprint mismatch")
    z=np.load(HEAD_NPZ)
    return FrozenPreferenceProbe(z["mean"],z["scale"],z["coef"],z["intercept"]),meta

def ikey(x):
    p=Path(x["path"]);st=p.stat()
    s=f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{x['start']:.6f}|{x['end']:.6f}"
    return hashlib.sha256(s.encode()).hexdigest()

def fkey(p):
    p=Path(p);st=p.stat()
    return hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()

def load_active_user_labels():
    """Return the post-reset active user-label dataset. Legacy truth is excluded."""
    if not ACTIVE_TRUTH.is_file():
        raise FileNotFoundError(f"active user-label dataset is missing: {ACTIVE_TRUTH}")
    j=json.loads(ACTIVE_TRUTH.read_text(encoding="utf-8"))
    if j.get("schema")!="asmr_user_labels_fresh_v1":
        raise RuntimeError(f"unexpected active label schema: {j.get('schema')}")
    return j


def train_probe(exclude_group=""):
    """Legacy V2 baseline loader.

    The old truth set was retired on 2026-11-27. Loading the frozen historical
    head is allowed for baseline/candidate-proposal compatibility, but any
    retraining from retired labels is blocked by default. Set
    ASMR_ALLOW_RETIRED_LABEL_TRAINING=1 only for explicit historical
    reproduction, never for new model development.
    """
    j=json.loads(LEGACY_TRUTH.read_text(encoding="utf-8"))
    rows=[x for x in j["rows"] if x.get("exists") and x.get("train")]
    if not exclude_group:
        model,_=load_frozen_probe()
        return model,rows
    if os.environ.get("ASMR_ALLOW_RETIRED_LABEL_TRAINING")!="1":
        raise RuntimeError(
            "retired label training is disabled after the 2026-11-27 reset; "
            "use the frozen legacy head only, or build a new model from "
            "asmr_user_labels_fresh_v1.json"
        )
    rows=[x for x in rows if x.get("group")!=exclude_group]
    # Historical reproduction only: retrain from cached retired embeddings.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X=[];y=[];missing=[]
    for x in rows:
        cp=ICACHE/f"{ikey(x)}.npz"
        if not cp.is_file():
            missing.append(x["id"]);continue
        X.append(np.load(cp)["raw"].astype(np.float32));y.append(int(x["label"]))
    if missing:raise RuntimeError(f"missing interval feature cache: {missing[:10]}")
    X=np.stack(X);y=np.asarray(y)
    m=make_pipeline(StandardScaler(),LogisticRegression(C=LINEAR_PROBE_C,class_weight="balanced",max_iter=5000,random_state=0))
    m.fit(X,y)
    return m,rows

_M2D_MODEL=None
STREAM_M2D_ENABLED=os.environ.get("ASMR_NEXTGEN_STREAMING_M2D","1").strip().lower() not in ("0","false","off","no")

def get_m2d_model():
    global _M2D_MODEL
    if _M2D_MODEL is None:
        if not torch.cuda.is_available():
            raise RuntimeError("V2 shadow requires CUDA for M2D inference")
        if M2D_TORCHSCRIPT is not None:
            _M2D_MODEL=torch.jit.load(
                str(M2D_TORCHSCRIPT),map_location="cpu"
            ).cuda().eval()
        else:
            if str(M2D_REPO) not in sys.path:
                sys.path.insert(0,str(M2D_REPO))
            from examples.portable_m2d import PortableM2D
            _M2D_MODEL=PortableM2D(str(WEIGHT)).cuda().eval()
    return _M2D_MODEL

def _decode_fulltrack_with_model(src:Path):
    """Decode while the traced M2D runtime is loaded on a worker thread.

    This is enabled only for the TorchScript runtime. The legacy PortableM2D
    loader imports timm/nnAudio and was previously measured to contend with
    FFmpeg decoding, so the fallback path deliberately stays sequential.
    """
    src=Path(src)
    def decode():
        t=time.perf_counter()
        q=hidden_run([
            "ffmpeg","-v","error","-i",str(src),"-ac","1","-ar",
            str(SR),"-f","f32le","pipe:1"
        ],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
        audio=np.frombuffer(q.stdout,dtype="<f4").copy()
        return audio,time.perf_counter()-t

    if M2D_TORCHSCRIPT is None:
        audio,decode_s=decode()
        return audio,decode_s,get_m2d_model()

    with ThreadPoolExecutor(max_workers=1) as pool:
        model_future=pool.submit(get_m2d_model)
        audio,decode_s=decode()
        model=model_future.result()
    return audio,decode_s,model


def _stream_fulltrack_frames(src:Path):
    """Decode f32le and encode M2D batches concurrently without changing bytes.

    The producer reads exactly six 10-second blocks per queue item, matching the
    production M2D batch geometry.  Only the traced runtime uses this path; the
    PortableM2D fallback stays on the proven sequential decoder.
    """
    if M2D_TORCHSCRIPT is None or not STREAM_M2D_ENABLED:
        return None

    src=Path(src)
    batch_blocks=6
    batch_bytes=batch_blocks*BLOCK_N*4
    q=queue.Queue(maxsize=4)
    state={}

    def producer():
        t0=time.perf_counter()
        proc=subprocess.Popen([
            "ffmpeg","-v","error","-i",str(src),"-ac","1","-ar",
            str(SR),"-f","f32le","pipe:1"
        ],stdout=subprocess.PIPE,stderr=subprocess.PIPE,
          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            total_samples=0
            while True:
                chunks=[];got=0
                while got<batch_bytes:
                    chunk=proc.stdout.read(batch_bytes-got)
                    if not chunk:
                        break
                    chunks.append(chunk);got+=len(chunk)
                if got:
                    if got%4:
                        raise RuntimeError("unaligned FFmpeg f32le stream")
                    data=b"".join(chunks)
                    total_samples+=got//4
                    q.put(data)
                if got<batch_bytes:
                    break
            err=proc.stderr.read()
            rc=proc.wait()
            if rc:
                raise RuntimeError(
                    "FFmpeg decode failed: "+err.decode(errors="ignore")[-2000:]
                )
            state["samples"]=total_samples
            state["decode_s"]=time.perf_counter()-t0
        except BaseException as exc:
            state["error"]=exc
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            q.put(None)

    t_all=time.perf_counter()
    worker=threading.Thread(target=producer,daemon=True)
    worker.start()
    # Loading the traced model now overlaps its CPU/GPU setup with early decode.
    model=get_m2d_model()
    parts=[];encode_s=0.0
    while True:
        data=q.get()
        if data is None:
            break
        # Copy only one small batch so the NumPy buffer is writable for PyTorch;
        # the legacy path copied the entire decoded track at once.
        audio=np.frombuffer(data,dtype="<f4").copy()
        n=(len(audio)+BLOCK_N-1)//BLOCK_N
        valid=[BLOCK_N]*n
        if n and len(audio)%BLOCK_N:
            valid[-1]=len(audio)%BLOCK_N
        pad=n*BLOCK_N-len(audio)
        if pad:
            audio=np.pad(audio,(0,pad))
        matrix=audio.reshape(n,BLOCK_N)
        t0=time.perf_counter()
        batch=torch.from_numpy(matrix).cuda()
        with torch.inference_mode():
            encoded=model(batch).float().cpu().numpy()
        encode_s+=time.perf_counter()-t0
        for one,v in zip(encoded,valid):
            nv=max(1,min(len(one),int(np.ceil(v/BLOCK_N*len(one)))))
            parts.append(one[:nv].astype(np.float16))

    worker.join()
    if "error" in state:
        raise state["error"]
    if not parts:
        raise RuntimeError("FFmpeg produced no audio frames")
    frames=np.concatenate(parts).astype(np.float32)
    duration=float(state["samples"])/SR
    return frames,duration,{
        "cache_hit":False,
        "decode_s":float(state.get("decode_s",0.0)),
        "encode_s":encode_s,
        "streaming":True,
        "feature_wall_s":time.perf_counter()-t_all,
    }


def extract_fulltrack_frames(src:Path):
    FCACHE.mkdir(parents=True,exist_ok=True)
    k=fkey(src);fp=FCACHE/f"{k}.npy";mp=FCACHE/f"{k}.json"
    if fp.is_file() and fp.stat().st_size>0 and mp.is_file():
        meta=json.loads(mp.read_text(encoding="utf-8"))
        return np.load(fp).astype(np.float32),float(meta["duration_s"]),{"cache_hit":True,"decode_s":0.0,"encode_s":0.0}
    streamed=_stream_fulltrack_frames(src)
    if streamed is not None:
        frames,duration,timing=streamed
        np.save(fp,frames.astype(np.float16))
        mp.write_text(json.dumps({"duration_s":duration,"encoder":"M2D-CLAP-2025","frame_dim":int(frames.shape[1])}),encoding="utf-8")
        return frames,duration,timing

    audio,decode_s,model=_decode_fulltrack_with_model(src)
    duration=len(audio)/SR
    clips=[];valid=[]
    for i in range(0,len(audio),BLOCK_N):
        z=audio[i:i+BLOCK_N];valid.append(len(z))
        clips.append(np.pad(z,(0,max(0,BLOCK_N-len(z))))[:BLOCK_N].astype(np.float32))
    parts=[];t=time.perf_counter()
    for i in range(0,len(clips),6):
        b=torch.from_numpy(np.stack(clips[i:i+6])).cuda()
        with torch.inference_mode():ff=model(b).float().cpu().numpy()
        for one,v in zip(ff,valid[i:i+6]):
            nv=max(1,min(len(one),int(np.ceil(v/BLOCK_N*len(one)))));parts.append(one[:nv])
    encode_s=time.perf_counter()-t
    # Quantize before first-use so cold inference and later float16 cache reloads use
    # identical frame values. This keeps v0.7 boundary plans bit-deterministic.
    frames=np.concatenate(parts).astype(np.float16).astype(np.float32)
    np.save(fp,frames.astype(np.float16))
    mp.write_text(json.dumps({"duration_s":duration,"encoder":"M2D-CLAP-2025","frame_dim":int(frames.shape[1])}),encoding="utf-8")
    return frames,duration,{"cache_hit":False,"decode_s":decode_s,"encode_s":encode_s}

def pool(frames):
    T=len(frames)
    if T<=WIN:ss=[0];w=min(WIN,T)
    else:
        ss=list(range(0,T-WIN+1,STR));w=WIN
        if ss[-1]!=T-WIN:ss.append(T-WIN)
    X=np.stack([frames[s:s+w].mean(0) for s in ss]).astype(np.float32)
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9)
    centers=np.asarray(ss,dtype=float)*FRAME_S+w*FRAME_S/2
    return X,centers

def extract_decision_features(src:Path):
    """Return pooled decision features; raw frame caches are migration-only."""
    DCACHE.mkdir(parents=True,exist_ok=True)
    k=fkey(src);cp=DCACHE/f"{k}.npz"
    if cp.is_file() and cp.stat().st_size>0:
        z=np.load(cp)
        return (z["features"].astype(np.float32),z["centers"].astype(np.float64),
                float(z["duration"]),{"cache_hit":True,"cache_kind":"decision","decode_s":0.0,"encode_s":0.0})

    # Reuse an existing historical raw-frame cache without re-running M2D.
    raw=FCACHE/f"{k}.npy";meta=FCACHE/f"{k}.json"
    if raw.is_file() and meta.is_file():
        frames=np.load(raw).astype(np.float32)
        duration=float(json.loads(meta.read_text(encoding="utf-8"))["duration_s"])
        X,c=pool(frames)
        np.savez(cp,features=X.astype(np.float32),centers=c.astype(np.float64),
                 duration=np.float64(duration),source_frames=np.int64(len(frames)))
        return X,c,duration,{"cache_hit":True,"cache_kind":"migrated_raw","decode_s":0.0,"encode_s":0.0}

    # New source: preserve the exact f32le stream and batch geometry while the
    # traced model consumes batches as FFmpeg produces them.
    streamed=_stream_fulltrack_frames(src)
    if streamed is not None:
        frames,duration,timing=streamed
        X,c=pool(frames)
        np.savez(cp,features=X.astype(np.float32),centers=c.astype(np.float64),
                 duration=np.float64(duration),source_frames=np.int64(len(frames)))
        timing=dict(timing);timing["cache_kind"]="decision"
        return X,c,duration,timing

    # PortableM2D fallback: one decode + one M2D pass. Quantize frames once to
    # the historical float16 representation, then pool in float32.
    audio,decode_s,model=_decode_fulltrack_with_model(src)
    duration=len(audio)/SR
    clips=[];valid=[]
    for i in range(0,len(audio),BLOCK_N):
        z=audio[i:i+BLOCK_N];valid.append(len(z))
        clips.append(np.pad(z,(0,max(0,BLOCK_N-len(z))))[:BLOCK_N].astype(np.float32))
    parts=[];t=time.perf_counter()
    for i in range(0,len(clips),6):
        b=torch.from_numpy(np.stack(clips[i:i+6])).cuda()
        with torch.inference_mode():ff=model(b).float().cpu().numpy()
        for one,v in zip(ff,valid[i:i+6]):
            nv=max(1,min(len(one),int(np.ceil(v/BLOCK_N*len(one)))))
            parts.append(one[:nv].astype(np.float16))
    encode_s=time.perf_counter()-t
    frames=np.concatenate(parts).astype(np.float32)
    X,c=pool(frames)
    np.savez(cp,features=X.astype(np.float32),centers=c.astype(np.float64),
             duration=np.float64(duration),source_frames=np.int64(len(frames)))
    return X,c,duration,{"cache_hit":False,"cache_kind":"decision","decode_s":decode_s,"encode_s":encode_s}

def dp(prob,cost):
    p=np.clip(prob,1e-5,1-1e-5);v=np.log(p/(1-p));n=len(v)
    d0=np.zeros(n);d1=np.zeros(n);b0=np.zeros(n,dtype=np.int8);b1=np.zeros(n,dtype=np.int8)
    d1[0]=v[0]-cost
    for i in range(1,n):
        if d0[i-1]>=d1[i-1]:d0[i]=d0[i-1];b0[i]=0
        else:d0[i]=d1[i-1];b0[i]=1
        stay=d1[i-1]+v[i];start=d0[i-1]-cost+v[i]
        if stay>=start:d1[i]=stay;b1[i]=1
        else:d1[i]=start;b1[i]=0
    m=np.zeros(n,dtype=bool);st=1 if d1[-1]>d0[-1] else 0
    for i in range(n-1,-1,-1):
        m[i]=st==1
        if i>0:st=b1[i] if st else b0[i]
    return m

def merge_spans(centers,mask,duration,pad=.8):
    spans=[];i=0
    while i<len(mask):
        if not mask[i]:i+=1;continue
        j=i
        while j<len(mask) and mask[j]:j+=1
        a=max(0.0,float(centers[i]-pad));b=min(duration,float(centers[j-1]+pad))
        if spans and a<=spans[-1][1]+.05:spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
        i=j
    return spans

def render(src:Path,spans,out:Path,xfade=RENDER_XFADE_SECONDS):
    """Review render using input-level seeks so unkept source audio is never decoded."""
    if not spans: return None
    out.parent.mkdir(parents=True,exist_ok=True)
    args=["ffmpeg","-y","-v","error"]
    for a,b in spans:
        args.extend(["-ss",f"{a:.6f}","-t",f"{b-a:.6f}","-i",str(src)])
    filt=[]
    for i in range(len(spans)):
        filt.append(f"[{i}:a]asetpts=PTS-STARTPTS[k{i}]")
    if len(spans)==1:filt.append("[k0]anull[out]")
    else:
        prev="k0"
        for i in range(1,len(spans)):
            d=min(xfade,(spans[i-1][1]-spans[i-1][0])/3,(spans[i][1]-spans[i][0])/3)
            d=max(.02,d);lab=f"x{i}"
            filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]");prev=lab
        filt.append(f"[{prev}]anull[out]")
    fs=out.with_suffix(".filter.txt");fs.write_text(";\n".join(filt),encoding="utf-8")
    args.extend(["-filter_complex_script",str(fs),"-map","[out]","-c:a","aac","-b:a","256k",str(out)])
    hidden_run(args,check=True)
    return fs

def process_source(src:Path,outdir:Path,model,train_rows,exclude_group="",dp_cost=DEFAULT_DP_COST,do_render=False):
    total_t=time.perf_counter()
    src=Path(src);outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    X,c,duration,timing=extract_decision_features(src)
    score=model.predict_proba(X)[:,1];mask=dp(score,dp_cost);sp=merge_spans(c,mask,duration)
    stem=src.stem[:80]
    plan=outdir/(stem+"_v2shadow_plan.json")
    payload={"schema":"asmr_v2_shadow_plan_v1","source":str(src),"duration_s":duration,"exclude_group":exclude_group or None,
      "training_intervals":len(train_rows),"encoder":"M2D-CLAP-2025","preference_head":"holdout_retrain" if exclude_group else "v2_preference_head_v1","decision_pool_s":POOL_S,"decision_stride_s":STRIDE_S,
      "decoder":{"type":"binary_dp","segment_start_cost":dp_cost,"frozen_default":DEFAULT_DP_COST,"provenance":DP_COST_PROVENANCE},"timing":timing,
      "keep":{"segments":len(sp),"seconds":sum(b-a for a,b in sp),"ratio":sum(b-a for a,b in sp)/max(duration,1e-9),"spans":sp},
      "score_quantiles":{str(q):float(np.quantile(score,q)) for q in [.5,.75,.9,.95,.99]}}
    plan.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    rendered=None;render_s=0.0
    if do_render and sp:
        cost_tag=(f"{dp_cost:g}").replace(".","p")
        rendered=outdir/(stem+f"_v2shadow_dp{cost_tag}.m4a")
        rt=time.perf_counter();render(src,sp,rendered);render_s=time.perf_counter()-rt
    timing["render_s"]=render_s
    timing["total_s"]=time.perf_counter()-total_t
    payload["timing"]=timing
    plan.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"plan":str(plan),"rendered":str(rendered) if rendered else None,
            "segments":len(sp),"keep_s":payload["keep"]["seconds"],
            "ratio":payload["keep"]["ratio"],"timing":timing}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("input",nargs="+")
    ap.add_argument("--exclude-group",default="")
    ap.add_argument("--dp-cost",type=float,default=DEFAULT_DP_COST)
    ap.add_argument("--out-dir",default=str(Path.cwd()/"_ASMR_shadow"))
    ap.add_argument("--render",action="store_true")
    args=ap.parse_args()
    batch_t=time.perf_counter()
    model,train_rows=train_probe(args.exclude_group)
    results=[]
    for item in args.input:
        result=process_source(Path(item),Path(args.out_dir),model,train_rows,args.exclude_group,args.dp_cost,args.render)
        results.append(result)
        print(json.dumps(result,ensure_ascii=True),flush=True)
    if len(results)>1:
        print(json.dumps({"schema":"asmr_v2_shadow_batch_summary_v1","inputs":len(results),
                          "total_s":time.perf_counter()-batch_t,
                          "model_loaded_once":_M2D_MODEL is not None,
                          "results":results},ensure_ascii=True),flush=True)
if __name__=="__main__":main()
