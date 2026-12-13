from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core
INDEX=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'/'index.json'
OUT=Path(r'D:\ASMR\_P7_CACHE\unlabeled_m2d_windows32_v1.npz')
def main():
 d=json.loads(INDEX.read_text(encoding='utf-8'));X=[];G=[];S=[];C=[];t0=time.time()
 for i,r in enumerate(d['rows']):
  F,c,dur,info=core.extract_decision_features(Path(r['source']));F=np.asarray(F,np.float32);c=np.asarray(c,float)
  n=min(32,len(F));idx=np.unique(np.linspace(0,len(F)-1,n).round().astype(int));X.append(F[idx]);G.extend([r['group']]*len(idx));S.extend([r['source']]*len(idx));C.extend(c[idx].tolist())
  if (i+1)%10==0 or i+1==len(d['rows']):print('SOURCE',i+1,'/',len(d['rows']),'rows',sum(len(x) for x in X),'elapsed',round(time.time()-t0,1),flush=True)
 A=np.concatenate(X);np.savez_compressed(OUT,X=A,group=np.array(G,dtype='U64'),source=np.array(S,dtype='U512'),center=np.array(C,float))
 print('SAVED',OUT,A.shape,'MB',round(OUT.stat().st_size/1048576,1),'elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
