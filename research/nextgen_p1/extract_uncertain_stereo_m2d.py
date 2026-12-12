from __future__ import annotations
import argparse,json,math,subprocess,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np,torch

ROOT=Path(r"D:\cpod\speech_vad_eval")
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import asmr_v2_shadow as core

def probe_duration(src):
    q=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
        "-of","default=noprint_wrappers=1:nokey=1",str(src)],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    return float(q.stdout.decode("ascii").strip())

def decode_run(src,first,last):
    start=first*core.BLOCK_S;dur=(last-first+1)*core.BLOCK_S
    q=subprocess.run(["ffmpeg","-v","error","-ss",f"{start:.6f}","-i",str(src),
        "-t",f"{dur:.6f}","-map","0:a:0","-ac","2","-ar",str(core.SR),"-f","f32le","pipe:1"],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    raw=np.frombuffer(q.stdout,dtype="<f4")
    if raw.size%2:raw=raw[:-1]
    if raw.size==0:raise RuntimeError(f"empty decode {src} {first}-{last}")
    return raw.reshape(-1,2).T.copy()

def pooled(block_frames,frame_start,ch):
    remain=core.WIN;pos=int(frame_start);chunks=[]
    while remain:
        bi=pos//62;off=pos%62
        z=block_frames[ch][bi];take=min(remain,len(z)-off)
        if take<=0:raise RuntimeError(f"frame underflow {bi} {off}")
        chunks.append(z[off:off+take]);pos+=take;remain-=take
    v=np.concatenate(chunks).mean(0).astype(np.float32)
    v/=max(float(np.linalg.norm(v)),1e-9)
    return v

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--uncertain",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    u=np.load(args.uncertain,allow_pickle=False)
    src=u["source"].astype(str);cent=u["center"].astype(float)
    by=defaultdict(list)
    for i,(s,c) in enumerate(zip(src,cent)):by[s].append((i,float(c)))

    model=core.get_m2d_model()
    L=np.empty((len(src),3840),np.float32);R=np.empty_like(L)
    t0=time.time();done=0
    for si,(src_text,items) in enumerate(by.items(),1):
        p=Path(src_text);duration=probe_duration(p)
        full=int(duration//core.BLOCK_S);rem=duration-full*core.BLOCK_S
        total_frames=full*62+(max(1,min(62,int(math.ceil(rem/core.BLOCK_S*62)))) if rem>1e-5 else 0)
        total_frames=max(total_frames,core.WIN)
        starts={};need=set()
        for i,c in items:
            target=(c-core.WIN*core.FRAME_S/2)/(core.STR*core.FRAME_S)
            regular=int(round(target))*core.STR
            regular=max(0,min(regular,max(0,total_frames-core.WIN)))
            final=max(0,total_frames-core.WIN)
            fs=min((regular,final),key=lambda z:abs((z*core.FRAME_S+core.WIN*core.FRAME_S/2)-c))
            starts[i]=fs;need.update(range(fs//62,(fs+core.WIN-1)//62+1))
        sb=sorted(need);runs=[]
        if sb:
            a=prev=sb[0]
            for b in sb[1:]:
                if b>prev+1:runs.append((a,prev));a=b
                prev=b
            runs.append((a,prev))
        frames={0:{},1:{}}
        for first,last in runs:
            wave=decode_run(p,first,last)
            clips=[];valid=[];owners=[]
            for block in range(first,last+1):
                rel=block-first;seg=wave[:,rel*core.BLOCK_N:(rel+1)*core.BLOCK_N];vlen=seg.shape[1]
                for ch in (0,1):
                    z=seg[ch];clips.append(np.pad(z,(0,max(0,core.BLOCK_N-len(z))))[:core.BLOCK_N].astype(np.float32))
                    valid.append(vlen);owners.append((block,ch))
            for j in range(0,len(clips),6):
                b=torch.from_numpy(np.stack(clips[j:j+6])).cuda()
                with torch.inference_mode():ff=model(b).float().cpu().numpy()
                for one,vlen,(block,ch) in zip(ff,valid[j:j+6],owners[j:j+6]):
                    nv=max(1,min(len(one),int(math.ceil(vlen/core.BLOCK_N*len(one)))))
                    frames[ch][block]=one[:nv].astype(np.float32)
        for i,_ in items:
            L[i]=pooled(frames,starts[i],0);R[i]=pooled(frames,starts[i],1)
        done+=len(items)
        if si%5==0 or si==len(by):
            print(f"{si}/{len(by)} sources {done}/{len(src)} windows elapsed={time.time()-t0:.1f}s",flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,L=L.astype(np.float16),R=R.astype(np.float16),
        indices=u["indices"],y=u["y"],weight=u["weight"],source=src,group=u["group"],
        center=cent,fold=u["fold"],p_base=u["p_base"])
    meta={"schema":"asmr_nextgen_uncertain_stereo_m2d_v1","rows":len(src),"sources":len(by),
          "dim":3840,"elapsed_s":time.time()-t0}
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
