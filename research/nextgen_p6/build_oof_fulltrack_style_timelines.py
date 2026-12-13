from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
STYLE=ROOT/'research'/'nextgen_p6'/'fulltrack_album_style_vectors_v1.npz'
OUTRAW=ROOT/'research'/'nextgen_p6'/'oof_interval_raw_pca32'
OUTSTYLE=ROOT/'research'/'nextgen_p6'/'oof_interval_fullstyle_pca32'
PCA_N=32;C=1.0

def key(src):return hashlib.sha256(src.lower().encode('utf-8')).hexdigest()[:24]
def fit(A,y,w):
 p=PCA(n_components=min(PCA_N,len(A)-1,A.shape[1]),svd_solver='randomized',random_state=0);Z=p.fit_transform(A);m=LogisticRegression(C=C,max_iter=5000,random_state=0);m.fit(Z,y,sample_weight=w);return p,m

def main():
 z=np.load(DATA,allow_pickle=True);st=np.load(STYLE,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(np.int8);w=z['duration'].astype(float);fold=z['fold'].astype(int);groups=z['group'].astype(str);sources=z['source'].astype(str)
 sm={str(g):st['window_mean'][i].astype(np.float32) for i,g in enumerate(st['groups'].astype(str))};Cen=np.stack([X[i]-sm[groups[i]] for i in range(len(X))]);XC=np.concatenate([X,Cen],1).astype(np.float32)
 for out in (OUTRAW,OUTSTYLE):out.mkdir(parents=True,exist_ok=True)
 srcmeta={}
 for s,g,f in zip(sources,groups,fold):srcmeta[s]=(g,int(f))
 rows_raw=[];rows_style=[];t0=time.time()
 for of in sorted(set(fold.tolist())):
  tr=fold!=of;pr,mr=fit(X[tr],y[tr],w[tr]);pc,mc=fit(XC[tr],y[tr],w[tr]);held=[(s,g) for s,(g,f) in srcmeta.items() if f==of]
  for src,g in held:
   F,c,dur,info=core.extract_decision_features(Path(src));F=np.asarray(F,np.float32);c=np.asarray(c,np.float64);Fc=np.concatenate([F,F-sm[g]],1).astype(np.float32)
   rr=mr.predict_proba(pr.transform(F))[:,1].astype(np.float32);ss=mc.predict_proba(pc.transform(Fc))[:,1].astype(np.float32);fn=key(src)+'.npz';np.savez_compressed(OUTRAW/fn,centers=c,p_keep=rr,duration=np.float64(dur));np.savez_compressed(OUTSTYLE/fn,centers=c,p_keep=ss,duration=np.float64(dur))
   common={'source':src,'group':g,'fold':int(of),'file':fn,'windows':int(len(c)),'duration_s':float(dur),'cache_hit':bool(info.get('cache_hit')),'cache_kind':info.get('cache_kind')};rows_raw.append({**common,'p_min':float(rr.min()),'p_max':float(rr.max()),'p_mean':float(rr.mean())});rows_style.append({**common,'p_min':float(ss.min()),'p_max':float(ss.max()),'p_mean':float(ss.mean())})
  print('FOLD',of,'sources',len(held),flush=True)
 for out,rows,name in ((OUTRAW,rows_raw,'raw_pca32'),(OUTSTYLE,rows_style,'raw_plus_fulltrack_style_pca32')):
  idx={'schema':'asmr_nextgen_p6_oof_interval_timeline_v1','model':{'name':name,'pca':PCA_N,'C':C,'style':'none' if name=='raw_pca32' else 'unlabeled_fulltrack_window_mean'},'sources':len(rows),'all_cache_hits':all(r['cache_hit'] for r in rows),'total_audio_hours':sum(r['duration_s'] for r in rows)/3600,'rows':rows,'elapsed_s':time.time()-t0};(out/'index.json').write_text(json.dumps(idx,ensure_ascii=False,indent=2),encoding='utf-8')
 print('DONE',len(rows_raw),'sources','elapsed',round(time.time()-t0,2),flush=True)
if __name__=='__main__':main()
