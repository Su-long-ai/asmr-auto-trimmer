from __future__ import annotations
import json, sys, time, os
from pathlib import Path
import numpy as np
import torch, librosa

PRE=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\PretrainedSED')
TRUTH=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\atst_strong_exact12_multicrop_v1.npz')
META=OUT.with_suffix('.json')
sys.path.insert(0,str(PRE))
os.chdir(PRE)
from models.atstframe.ATSTF_wrapper import ATSTWrapper
from models.prediction_wrapper import PredictionsWrapper

device='cuda' if torch.cuda.is_available() else 'cpu'
base=ATSTWrapper()
model=PredictionsWrapper(base,checkpoint='ATST-F_strong_1').eval().to(device)

j=json.loads(TRUTH.read_text(encoding='utf-8'))
rows=[r for r in j['rows'] if r.get('kind') in ('KEEP','DELETE') and abs((float(r['end_s'])-float(r['start_s']))-12.0)<1e-6 and Path(r['source']).exists()]
print('ROWS',len(rows),sum(r['kind']=='KEEP' for r in rows),sum(r['kind']=='DELETE' for r in rows),flush=True)

sr=16000; full_n=12*sr; crop_n=10*sr; B=4
EMB=[]; POST=[]; meta=[]; t0=time.time()
for i in range(0,len(rows),B):
    part=rows[i:i+B]; waves=[]; keep=[]
    for r in part:
        try:
            y,_=librosa.load(str(r['source']),sr=sr,mono=True,offset=float(r['start_s']),duration=12.0)
            if len(y)<full_n:y=np.pad(y,(0,full_n-len(y)))
            y=y[:full_n].astype(np.float32,copy=False)
            waves.extend([y[0:crop_n],y[sr:sr+crop_n],y[2*sr:2*sr+crop_n]])
            keep.append(r)
        except Exception as exc:
            print('LOAD_FAIL',r.get('id'),type(exc).__name__,exc,flush=True)
    if not keep: continue
    x=torch.from_numpy(np.stack(waves)).to(device)
    with torch.inference_mode():
        mel=model.mel_forward(x)
        seq=model.model(mel) # [B*3,250,768]
        logits=model.strong_head(seq)
        prob=torch.sigmoid(logits)
        b=len(keep); seq=seq.view(b,3,seq.shape[1],seq.shape[2]); prob=prob.view(b,3,prob.shape[1],prob.shape[2])
        flat=seq.reshape(b,-1,seq.shape[-1])
        crop_mean=seq.mean(2)
        ef=torch.cat([
            flat.mean(1), flat.std(1),
            torch.quantile(flat,.10,dim=1), torch.quantile(flat,.90,dim=1),
            crop_mean.std(1)
        ],dim=1)
        pf=torch.cat([
            prob.mean((1,3)), prob.amax((1,3)),
            (prob>.1).float().mean((1,3))
        ],dim=1)
    EMB.append(ef.cpu().numpy().astype(np.float32)); POST.append(pf.cpu().numpy().astype(np.float32))
    meta.extend([{k:r.get(k) for k in ('id','group','kind','source','start_s','end_s')} for r in keep])
    if i%20==0 or i+B>=len(rows): print('PROGRESS',min(i+B,len(rows)),'/',len(rows),'elapsed',round(time.time()-t0,1),flush=True)

E=np.concatenate(EMB); P=np.concatenate(POST)
np.savez_compressed(OUT,embedding_stats=E,posterior_stats=P,
    y=np.array([1 if r['kind']=='KEEP' else 0 for r in meta],np.int8),
    groups=np.array([r['group'] for r in meta],dtype='U64'),ids=np.array([r['id'] for r in meta],dtype='U96'))
META.write_text(json.dumps({'schema':'atst_strong_exact12_multicrop_v1','model':'ATST-F_strong_1','crops_s':[[0,10],[1,11],[2,12]],'rows':len(meta),'keep':sum(r['kind']=='KEEP' for r in meta),'delete':sum(r['kind']=='DELETE' for r in meta),'embedding_shape':list(E.shape),'posterior_shape':list(P.shape),'elapsed_s':time.time()-t0,'rows_meta':meta},ensure_ascii=False,indent=2),encoding='utf-8')
print('SAVED',OUT,E.shape,P.shape,'elapsed',round(time.time()-t0,1),flush=True)

