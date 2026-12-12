from __future__ import annotations
import json, os, pathlib, subprocess, sys, time
import numpy as np
import torch

PRE=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\PretrainedSED')
TRUTH=pathlib.Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_strong_stereo_event_relation_exact12_v1.npz')
META=OUT.with_suffix('.json')
sys.path.insert(0,str(PRE)); os.chdir(PRE)
from models.m2d.M2D_wrapper import M2DWrapper
from models.prediction_wrapper import PredictionsWrapper

def decode12_stereo(path,start,sr=16000):
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-ss',f'{start:.6f}','-i',str(path),'-t','12','-ac','2','-ar',str(sr),'-f','f32le','pipe:1']
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
    a=np.frombuffer(raw,np.float32)
    if len(a)%2: a=a[:-1]
    y=a.reshape(-1,2); n=12*sr
    if len(y)<n: y=np.pad(y,((0,n-len(y)),(0,0)))
    return y[:n].copy()

device='cuda' if torch.cuda.is_available() else 'cpu'
base=M2DWrapper(); model=PredictionsWrapper(base,checkpoint='M2D_strong_1',embed_dim=base.m2d.cfg.feature_d).eval().to(device)
j=json.loads(TRUTH.read_text(encoding='utf-8'))
rows=[r for r in j['rows'] if r.get('kind') in ('KEEP','DELETE') and abs(float(r['end_s'])-float(r['start_s'])-12.0)<1e-6 and pathlib.Path(r['source']).exists()]
print('ROWS',len(rows),sum(r['kind']=='KEEP' for r in rows),sum(r['kind']=='DELETE' for r in rows),flush=True)
sr=16000; crop_n=10*sr; B=2; FEAT=[]; RAW=[]; meta=[]; t0=time.time(); decode_s=0.; infer_s=0.
for i in range(0,len(rows),B):
    part=rows[i:i+B]; waves=[]
    for r in part:
        td=time.time(); y=decode12_stereo(r['source'],float(r['start_s']),sr); decode_s+=time.time()-td
        # row-major: L crops 0/1/2, then R crops 0/1/2
        for ch in (0,1):
            z=y[:,ch]
            waves.extend([z[:crop_n],z[sr:sr+crop_n],z[2*sr:2*sr+crop_n]])
    x=torch.from_numpy(np.stack(waves)).to(device); ti=time.time()
    with torch.inference_mode():
        mel=model.mel_forward(x); strong,_=model(mel); prob=torch.sigmoid(strong) # [b*6,447,250]
        b=len(part); prob=prob.view(b,2,3,prob.shape[1],prob.shape[2])
        flat=prob.permute(0,1,3,2,4).reshape(b,2,prob.shape[3],-1) # [b,2,447,750]
        mean=flat.mean(-1); peak=flat.amax(-1); duty=(flat>=0.5).float().mean(-1)
        raw=torch.cat([mean[:,0],mean[:,1],peak[:,0],peak[:,1],duty[:,0],duty[:,1]],dim=1)
        rel=[]
        for s in (mean,peak,duty):
            L,R=s[:,0],s[:,1]; rel.extend([torch.minimum(L,R),torch.maximum(L,R),torch.abs(L-R)])
        f=torch.cat(rel,dim=1)
    if device=='cuda': torch.cuda.synchronize()
    infer_s+=time.time()-ti; FEAT.append(f.cpu().numpy().astype(np.float32)); RAW.append(raw.cpu().numpy().astype(np.float32)); meta.extend([{k:r.get(k) for k in ('id','group','kind','source','start_s','end_s')} for r in part])
    if i%20==0 or i+B>=len(rows): print('PROGRESS',min(i+B,len(rows)),'/',len(rows),'elapsed',round(time.time()-t0,1),'decode',round(decode_s,1),'infer',round(infer_s,1),flush=True)
F=np.concatenate(FEAT); R=np.concatenate(RAW)
np.savez_compressed(OUT,event_relation=F,event_raw_lr=R,y=np.array([1 if r['kind']=='KEEP' else 0 for r in meta],np.int8),groups=np.array([r['group'] for r in meta],dtype='U64'),ids=np.array([r['id'] for r in meta],dtype='U96'))
META.write_text(json.dumps({'schema':'m2d_strong_stereo_event_relation_exact12_v1','model':'M2D_strong_1 AudioSet-Strong','crops_s':[[0,10],[1,11],[2,12]],'event_stats':['mean','max','duty_ge_0.5'],'relation':['min_lr','max_lr','absdiff_lr'],'rows':len(meta),'feature_shape':list(F.shape),'raw_lr_shape':list(R.shape),'elapsed_s':time.time()-t0,'decode_s':decode_s,'infer_s':infer_s,'rows_meta':meta},ensure_ascii=False,indent=2),encoding='utf-8')
print('SAVED',OUT,F.shape,R.shape,'elapsed',round(time.time()-t0,1),'decode',round(decode_s,1),'infer',round(infer_s,1),flush=True)
