from __future__ import annotations
import argparse,hashlib,json,math,os,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.random_projection import SparseRandomProjection

REPO=Path(__file__).resolve().parents[2]
P3=REPO/"research"/"nextgen_p3"
RUNTIME=REPO/"runtime"
LEGACY=Path(r"D:\cpod\speech_vad_eval")
for p in (P3,RUNTIME,LEGACY):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import v070_boundary_raw1_shadow as raw1
from boundary_adapter import keep_to_cuts,cuts_to_keep,merge_spans

FRAME_S=10.0/62.0
TRAIN_STEP_FRAMES=3
TRAIN_MARGIN_S=(3+0.5)*FRAME_S
RP_DIM=512
ALPHA=3e-5
EDGE_CONTEXT=6.0
MIN_DELETE=.75
FCACHE=LEGACY/".v2_shadow_cache"/"m2d_fulltrack_frames_v2"

def norm(p):return os.path.normcase(os.path.abspath(str(p)))
def fkey(p):
    p=Path(p);st=p.stat()
    return hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
def cpath(p):return FCACHE/f"{fkey(p)}.npy"
def fbatch(frames,idx,chunk=256):
    idx=np.asarray(idx,np.int64);out=np.empty((len(idx),frames.shape[1]),np.float32)
    for s in range(0,len(idx),chunk):
        ii=idx[s:s+chunk];x=np.asarray(frames[ii],np.float32)
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
        out[s:s+len(ii)]=x
    return out
def project(rp,F):
    z=rp.transform(F).astype(np.float32)
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
    return z
def fit(X,y):
    m=SGDClassifier(loss="log_loss",alpha=ALPHA,class_weight="balanced",max_iter=500,tol=1e-3,random_state=2026,average=True)
    m.fit(X,y);return m
def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"]}
        if r["kind"] in ("KEEP","DELETE"):
            a,b=float(r["start_s"]),float(r["end_s"])
            if b>a:seg.append({**base,"label":1 if r["kind"]=="KEEP" else 0,"start":a,"end":b})
        elif r["kind"]=="PARTIAL_KEEP":
            for a,b in r.get("resolved_original_keep",[]):
                a,b=float(a),float(b)
                if b>a:seg.append({**base,"label":1,"start":a,"end":b})
            for a,b in r.get("resolved_original_delete",[]):
                a,b=float(a),float(b)
                if b-a>=.2:seg.append({**base,"label":0,"start":a,"end":b})
    return seg
def overlap(a,b,spans):
    return min(sum(max(0.0,min(b,z)-max(a,x)) for x,z in spans),max(0.0,b-a))
def metrics(seg,plans):
    kt=dt=kc=dc=0.;gm=defaultdict(lambda:[0.,0.,0.,0.])
    for r in seg:
        d=r["end"]-r["start"];f=overlap(r["start"],r["end"],plans.get(r["source"],[]))/d
        if r["label"]==1:kt+=d;kc+=d*f;gm[r["group"]][0]+=d;gm[r["group"]][2]+=d*f
        else:dt+=d;dc+=d*(1-f);gm[r["group"]][1]+=d;gm[r["group"]][3]+=d*(1-f)
    m={"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt,
       "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}
    groups={g:{"keep_s":x[0],"delete_s":x[1],"correct_keep_s":x[2],"correct_delete_s":x[3]} for g,x in gm.items()}
    return m,groups
def bootstrap(groups,n=50000):
    M=np.asarray([[x["keep_s"],x["delete_s"],x["correct_keep_s"],x["correct_delete_s"]] for x in groups.values()],float)
    rng=np.random.default_rng(20261212);V=np.empty((n,3))
    for i in range(n):
        ix=rng.integers(0,len(M),len(M));kt,dt,kc,dc=M[ix].sum(0)
        V[i]=[(kc+dc)/(kt+dt),kc/kt if kt else np.nan,dc/dt if dt else np.nan]
    ci={}
    for name,z in zip(("accuracy","keep_recall","delete_recall"),V.T):
        ci[name]={"p2_5":float(np.nanquantile(z,.025)),"p50":float(np.nanquantile(z,.5)),"p97_5":float(np.nanquantile(z,.975))}
    return {"replicates":n,"cluster":"album_group","ci95":ci,
      "pass_rates":{"accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
                    "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
                    "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
                    "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)))}}

def refine_cut_oof(fr,model,rp,a,b):
    a=float(a);b=float(b);new_a=a;new_b=b;left=right=None
    def local(x,z,hint):
        if z-x<MIN_DELETE+raw1.MIN_SHRINK_S:return None
        n=len(fr);lo=max(0,int(math.floor(x/FRAME_S-.5))-1);hi=min(n,int(math.ceil(z/FRAME_S-.5))+2)
        idx=np.arange(lo,hi,dtype=np.int64)
        centers=(idx.astype(float)+.5)*FRAME_S
        sel=(centers>=x)&(centers<=z)
        idx=idx[sel];centers=centers[sel]
        if len(idx)<2:return None
        F=fbatch(fr,idx);p=model.predict_proba(project(rp,F))[:,1]
        q=raw1.refine_from_scores(x,z,centers,p,direction_hint=hint)
        return q if q.get("action")=="SHRINK" else None
    if a>1e-7:
        left=local(a,min(b,a+EDGE_CONTEXT),"LEFT_KEEP")
        if left is not None:new_a=max(new_a,float(left["proposal"][0]))
    # Source duration check is unnecessary here; terminal cuts still get no
    # useful RIGHT rescue unless their local raw edge independently supports it.
    right=local(max(a,b-EDGE_CONTEXT),b,"RIGHT_KEEP")
    if right is not None:new_b=min(new_b,float(right["proposal"][1]))
    if new_b-new_a<MIN_DELETE:
        cand=[]
        if left is not None:cand.append((float(left.get("rescued_s",0)),max(a,float(left["proposal"][0])),b,"left"))
        if right is not None:cand.append((float(right.get("rescued_s",0)),a,min(b,float(right["proposal"][1])),"right"))
        valid=[x for x in cand if x[2]-x[1]>=MIN_DELETE]
        if valid:_,new_a,new_b,_=min(valid,key=lambda x:x[0])
        else:new_a,new_b=a,b
    return [new_a,new_b],{"original":[a,b],"proposal":[new_a,new_b],
                          "rescued_s":max(0.,(b-a)-(new_b-new_a)),"left":left,"right":right}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--candidates",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();t0=time.time()
    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    cand=json.loads(args.candidates.read_text(encoding="utf-8"))
    base={r["source"]:merge_spans(r["keep"]) for r in cand["sources_detail"]}
    source_group={norm(r["source"]):r["group"] for r in seg}
    source_path={norm(r["source"]):Path(r["source"]) for r in seg}

    # Exact historical raw1 training lattice.
    lab=defaultdict(lambda:defaultdict(set))
    for r in seg:
        k=norm(r["source"]);a=r["start"];b=r["end"];y=r["label"]
        lo=int(math.ceil((a+TRAIN_MARGIN_S)/FRAME_S-.5));hi=int(math.floor((b-TRAIN_MARGIN_S)/FRAME_S-.5))
        if hi<lo:continue
        first=lo+((-lo)%TRAIN_STEP_FRAMES)
        for i in range(first,hi+1,TRAIN_STEP_FRAMES):lab[k][i].add(y)
    rows=[]
    for k,mp in lab.items():
        for i,ys in mp.items():
            if len(ys)==1:rows.append((k,i,next(iter(ys)),source_group[k]))
    rows.sort()
    by=defaultdict(list)
    for r in rows:by[r[0]].append(r)
    raw=[];y=[];groups=[]
    for si,(k,rr) in enumerate(by.items(),1):
        fr=np.load(cpath(source_path[k]),mmap_mode="r")
        rr=[r for r in rr if 3<=r[1]<len(fr)-3];idx=[r[1] for r in rr]
        raw.append(fbatch(fr,idx));y.extend(r[2] for r in rr);groups.extend(r[3] for r in rr)
    raw=np.concatenate(raw).astype(np.float32);y=np.asarray(y,int);groups=np.asarray(groups)
    rp=SparseRandomProjection(n_components=RP_DIM,density="auto",random_state=2026).fit(np.zeros((1,raw.shape[1]),np.float32))
    X=project(rp,raw);del raw
    ags=sorted(set(groups.tolist()))
    print("training_samples",len(y),"groups",len(ags),flush=True)

    refined={};details={};total_rescue=0.;changed=0
    for gi,g in enumerate(ags,1):
        tr=groups!=g;model=fit(X[tr],y[tr])
        for src in [s for s in base if source_group.get(norm(s))==g]:
            fr=np.load(cpath(Path(src)),mmap_mode="r")
            duration=next(r["duration"] for r in cand["sources_detail"] if r["source"]==src)
            cuts=keep_to_cuts(base[src],float(duration))
            rc=[];dd=[]
            for a,b in cuts:
                prop,z=refine_cut_oof(fr,model,rp,a,b);rc.append(prop);dd.append(z)
                total_rescue+=z["rescued_s"];changed+=int(z["proposal"]!=z["original"])
            refined[src]=cuts_to_keep(merge_spans(rc),float(duration));details[src]=dd
        print("fold",gi,"/",len(ags),g,"rescued",round(total_rescue,3),"changed",changed,flush=True)

    bm,bg=metrics(seg,base);rm,rg=metrics(seg,refined)
    out={"schema":"asmr_nextgen_boundary_group_oof_v1",
         "authority":"STRICT_ALBUM_GROUP_OOF_BOUNDARY_REFINER_ON_DEPLOYABLE_NEXTGEN_GEOMETRY",
         "training":{"samples":len(y),"groups":len(ags),"rp_dim":RP_DIM,"alpha":ALPHA,"frame_s":FRAME_S},
         "config":{"edge_context_s":EDGE_CONTEXT,"min_delete_s":MIN_DELETE},
         "summary":{"rescued_s":total_rescue,"changed_cuts":changed,"elapsed_s":time.time()-t0},
         "metrics":{"nextgen":bm,"nextgen_boundary_oof":rm,
                    "delta_accuracy":rm["accuracy"]-bm["accuracy"],
                    "delta_keep_recall":rm["keep_recall"]-bm["keep_recall"],
                    "delta_delete_recall":rm["delete_recall"]-bm["delete_recall"]},
         "bootstrap":{"nextgen":bootstrap(bg),"nextgen_boundary_oof":bootstrap(rg)},
         "refined_keep":refined,"details":details}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("METRICS",json.dumps(out["metrics"],ensure_ascii=False,indent=2),flush=True)
    print("PASS",json.dumps({k:v["pass_rates"] for k,v in out["bootstrap"].items()},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":main()
