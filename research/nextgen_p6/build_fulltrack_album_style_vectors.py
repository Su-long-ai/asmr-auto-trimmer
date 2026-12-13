from __future__ import annotations
import json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,r'D:\cpod\speech_vad_eval')
import asmr_v2_shadow as core
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
OUT=ROOT/'research'/'nextgen_p6'/'fulltrack_album_style_vectors_v1.npz'
META=OUT.with_suffix('.json')
z=np.load(DATA,allow_pickle=True);sources=z['source'].astype(str);groups=z['group'].astype(str)
sg={}
for s,g in zip(sources,groups):
 if s in sg and sg[s]!=g:raise RuntimeError(f'source in multiple groups {s}')
 sg[s]=g
acc={g:{'sum':np.zeros(z['X'].shape[1],np.float64),'n':0,'track_means':[],'sources':[]} for g in sorted(set(groups.tolist()))}
t0=time.time();hits=0
for i,(s,g) in enumerate(sorted(sg.items()),1):
 X,c,d,info=core.extract_decision_features(Path(s));X=np.asarray(X,np.float32);hits+=int(bool(info.get('cache_hit')))
 q=acc[g];q['sum']+=X.sum(0,dtype=np.float64);q['n']+=len(X);q['track_means'].append(X.mean(0,dtype=np.float64));q['sources'].append({'source':s,'windows':len(X),'duration_s':float(d),'cache_kind':info.get('cache_kind')})
 if i%10==0 or i==len(sg):print('SOURCE',i,'/',len(sg),'elapsed',round(time.time()-t0,1),flush=True)
gs=sorted(acc);window=[];track=[];counts=[];tracks=[]
meta={}
for g in gs:
 q=acc[g];wm=(q['sum']/q['n']).astype(np.float32);tm=np.mean(np.stack(q['track_means']),axis=0).astype(np.float32);window.append(wm);track.append(tm);counts.append(q['n']);tracks.append(len(q['track_means']));meta[g]={'window_count':q['n'],'track_count':len(q['track_means']),'sources':q['sources'],'window_style_norm':float(np.linalg.norm(wm)),'track_equal_style_norm':float(np.linalg.norm(tm)),'style_cos':float(np.dot(wm,tm)/(np.linalg.norm(wm)*np.linalg.norm(tm)+1e-12))}
np.savez_compressed(OUT,groups=np.asarray(gs),window_mean=np.stack(window),track_equal_mean=np.stack(track),window_count=np.asarray(counts),track_count=np.asarray(tracks))
META.write_text(json.dumps({'schema':'asmr_nextgen_p6_fulltrack_album_style_vectors_v1','authority':'UNLABELED_FULLTRACK_FEATURES','source_feature_space':'exact cached M2D-CLAP decision windows, 3840-D normalized','groups':len(gs),'sources':len(sg),'cache_hits':hits,'elapsed_s':time.time()-t0,'group_meta':meta},ensure_ascii=False,indent=2),encoding='utf-8')
print('DONE groups',len(gs),'sources',len(sg),'cache_hits',hits,'elapsed',round(time.time()-t0,1),flush=True)
