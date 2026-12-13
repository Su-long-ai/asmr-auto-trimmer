from __future__ import annotations
import json,sys,time,os
from pathlib import Path
import numpy as np
import torch,librosa
PRE=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\PretrainedSED')
TRUTH=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\beats_strong_exact12_v1.npz');META=OUT.with_suffix('.json')
sys.path.insert(0,str(PRE));os.chdir(PRE)
from models.beats.BEATs_wrapper import BEATsWrapper
from models.prediction_wrapper import PredictionsWrapper
device='cuda' if torch.cuda.is_available() else 'cpu';base=BEATsWrapper();model=PredictionsWrapper(base,checkpoint='BEATs_strong_1').eval().to(device)
j=json.loads(TRUTH.read_text(encoding='utf-8'));rows=[r for r in j['rows'] if r.get('kind') in ('KEEP','DELETE') and abs((float(r['end_s'])-float(r['start_s']))-12)<1e-6 and Path(r['source']).exists()]
print('ROWS',len(rows),sum(r['kind']=='KEEP' for r in rows),sum(r['kind']=='DELETE' for r in rows),flush=True)
sr=16000;n=12*sr;B=2;E=[];P=[];meta=[];t0=time.time();torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
for i in range(0,len(rows),B):
 part=rows[i:i+B];waves=[];keep=[]
 for r in part:
  try:
   y,_=librosa.load(str(r['source']),sr=sr,mono=True,offset=float(r['start_s']),duration=12.0);y=np.pad(y,(0,max(0,n-len(y))))[:n].astype(np.float32,copy=False);waves.append(y);keep.append(r)
  except Exception as exc:print('LOAD_FAIL',r.get('id'),type(exc).__name__,exc,flush=True)
 if not keep:continue
 x=torch.from_numpy(np.stack(waves)).to(device)
 with torch.inference_mode():
  mel=model.mel_forward(x);seq=model.model(mel);flat=seq
  ef=torch.cat([flat.mean(1),flat.std(1),torch.quantile(flat,.10,dim=1),torch.quantile(flat,.90,dim=1)],1)
  strong,weak=model(mel)
  prob=torch.sigmoid(strong) if (float(strong.min())<0 or float(strong.max())>1) else strong
  pf=torch.cat([prob.mean(2),prob.amax(2),(prob>.1).float().mean(2)],1)
 E.append(ef.cpu().numpy().astype(np.float32));P.append(pf.cpu().numpy().astype(np.float32));meta.extend([{k:r.get(k) for k in ('id','group','kind','source','start_s','end_s')} for r in keep])
 if i%20==0 or i+B>=len(rows):print('PROGRESS',min(i+B,len(rows)),'/',len(rows),'seq',tuple(seq.shape),'elapsed',round(time.time()-t0,1),flush=True)
E=np.concatenate(E);P=np.concatenate(P);np.savez_compressed(OUT,embedding_stats=E,posterior_stats=P,y=np.array([1 if r['kind']=='KEEP' else 0 for r in meta],np.int8),groups=np.array([r['group'] for r in meta],dtype='U64'),ids=np.array([r['id'] for r in meta],dtype='U96'))
META.write_text(json.dumps({'schema':'beats_strong_exact12_v1','model':'BEATs_strong_1','rows':len(meta),'keep':sum(r['kind']=='KEEP' for r in meta),'delete':sum(r['kind']=='DELETE' for r in meta),'embedding_shape':list(E.shape),'posterior_shape':list(P.shape),'elapsed_s':time.time()-t0,'gpu_peak_mb':round(torch.cuda.max_memory_allocated()/1048576,1) if torch.cuda.is_available() else None,'rows_meta':meta},ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,E.shape,P.shape,'elapsed',round(time.time()-t0,1),flush=True)
