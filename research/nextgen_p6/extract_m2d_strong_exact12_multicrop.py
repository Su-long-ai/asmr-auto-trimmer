from __future__ import annotations
import json, os, pathlib, subprocess, sys, time
import numpy as np
import torch

PRE=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\PretrainedSED')
TRUTH=pathlib.Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_strong_exact12_multicrop_v1.npz')
META=OUT.with_suffix('.json')
sys.path.insert(0,str(PRE)); os.chdir(PRE)
from models.m2d.M2D_wrapper import M2DWrapper
from models.prediction_wrapper import PredictionsWrapper

def decode12(path,start,sr=16000):
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-ss',f'{start:.6f}','-i',str(path),'-t','12','-ac','1','-ar',str(sr),'-f','f32le','pipe:1']
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
    y=np.frombuffer(raw,np.float32); n=12*sr
    if len(y)<n: y=np.pad(y,(0,n-len(y)))
    return y[:n].copy()

device='cuda' if torch.cuda.is_available() else 'cpu'
base=M2DWrapper(); model=PredictionsWrapper(base,checkpoint='M2D_strong_1',embed_dim=base.m2d.cfg.feature_d).eval().to(device)
j=json.loads(TRUTH.read_text(encoding='utf-8'))
rows=[r for r in j['rows'] if r.get('kind') in ('KEEP','DELETE') and abs(float(r['end_s'])-float(r['start_s'])-12.0)<1e-6 and pathlib.Path(r['source']).exists()]
print('ROWS',len(rows),sum(r['kind']=='KEEP' for r in rows),sum(r['kind']=='DELETE' for r in rows),flush=True)
sr=16000; crop_n=10*sr; B=3; FEAT=[]; meta=[]; t0=time.time(); decode_s=0.; infer_s=0.
for i in range(0,len(rows),B):
    part=rows[i:i+B]; waves=[]; keep=[]
    for r in part:
        td=time.time(); y=decode12(r['source'],float(r['start_s']),sr); decode_s+=time.time()-td
        waves.extend([y[:crop_n],y[sr:sr+crop_n],y[2*sr:2*sr+crop_n]]); keep.append(r)
    x=torch.from_numpy(np.stack(waves)).to(device)
    ti=time.time()
    with torch.inference_mode():
        mel=model.mel_forward(x); seq=model.model(mel)
        b=len(keep); seq=seq.view(b,3,seq.shape[1],seq.shape[2]); flat=seq.reshape(b,-1,seq.shape[-1]); crop_mean=seq.mean(2)
        ef=torch.cat([flat.mean(1),flat.std(1),crop_mean.std(1)],dim=1)
    if device=='cuda': torch.cuda.synchronize()
    infer_s+=time.time()-ti; FEAT.append(ef.cpu().numpy().astype(np.float32)); meta.extend([{k:r.get(k) for k in ('id','group','kind','source','start_s','end_s')} for r in keep])
    if i%24==0 or i+B>=len(rows): print('PROGRESS',min(i+B,len(rows)),'/',len(rows),'elapsed',round(time.time()-t0,1),'decode',round(decode_s,1),'infer',round(infer_s,1),flush=True)
E=np.concatenate(FEAT)
np.savez_compressed(OUT,embedding_stats=E,y=np.array([1 if r['kind']=='KEEP' else 0 for r in meta],np.int8),groups=np.array([r['group'] for r in meta],dtype='U64'),ids=np.array([r['id'] for r in meta],dtype='U96'))
META.write_text(json.dumps({'schema':'m2d_strong_exact12_multicrop_v1','model':'M2D_strong_1','crops_s':[[0,10],[1,11],[2,12]],'embedding_stats':['mean','std','crop_mean_std'],'rows':len(meta),'keep':sum(r['kind']=='KEEP' for r in meta),'delete':sum(r['kind']=='DELETE' for r in meta),'embedding_shape':list(E.shape),'elapsed_s':time.time()-t0,'decode_s':decode_s,'infer_s':infer_s,'rows_meta':meta},ensure_ascii=False,indent=2),encoding='utf-8')
print('SAVED',OUT,E.shape,'elapsed',round(time.time()-t0,1),'decode',round(decode_s,1),'infer',round(infer_s,1),flush=True)
