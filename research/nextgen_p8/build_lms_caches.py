from __future__ import annotations
import json,math,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch,soundfile as sf
from scipy.signal import resample_poly
import nnAudio.features
ROOT=Path(__file__).resolve().parents[2]
INDEX=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'/'index.json'
CROP=Path(r'D:\ASMR\_P7_CACHE\m2d_prelast_2s_crops_v1.npz')
OUTU=Path(r'D:\ASMR\_P8_M2D_TRAIN\asmr_unlabeled_lms10s_8per_source_v1.npz')
OUTL=Path(r'D:\ASMR\_P8_M2D_TRAIN\asmr_labeled_lms2s_crops_v1.npz')
SR=16000
mel=nnAudio.features.MelSpectrogram(sr=SR,n_fft=400,win_length=400,hop_length=160,n_mels=80,fmin=50,fmax=8000,center=True,power=2,verbose=False).cuda()

def read(f,start,dur):
 sr=int(f.samplerate);f.seek(max(0,int(round(start*sr))));raw=f.read(int(math.ceil(dur*sr)),dtype='float32',always_2d=True);y=raw.mean(1) if len(raw) else np.zeros(0,np.float32)
 if sr!=SR and len(y):
  g=math.gcd(sr,SR);y=resample_poly(y,SR//g,sr//g).astype(np.float32,copy=False)
 n=int(round(dur*SR))
 if len(y)<n:y=np.pad(y,(0,n-len(y)))
 return y[:n].astype(np.float32,copy=False)
def tomel(waves):
 x=torch.from_numpy(np.stack(waves)).cuda();
 with torch.inference_mode():s=mel(x);s=(s+torch.finfo(torch.float32).eps).log()
 return s.cpu().numpy().astype(np.float32)
def build_unlab():
 rows=json.loads(INDEX.read_text(encoding='utf-8'))['rows'];arr=[];groups=[];folds=[];srcs=[];starts=[];t0=time.time()
 for i,r in enumerate(rows):
  dur=float(r['duration_s']);ss=np.linspace(0,max(0,dur-10),8).tolist();waves=[]
  with sf.SoundFile(r['source'],'r') as f:
   for s in ss:waves.append(read(f,s,10.0))
  A=tomel(waves);arr.append(A);groups.extend([r['group']]*len(A));folds.extend([int(r.get('fold',-1))]*len(A));srcs.extend([r['source']]*len(A));starts.extend(ss)
  if (i+1)%10==0 or i+1==len(rows):print('UNLAB',i+1,'/',len(rows),'rows',sum(len(x) for x in arr),'elapsed',round(time.time()-t0,1),flush=True)
 X=np.concatenate(arr);np.savez_compressed(OUTU,X=X,group=np.array(groups,dtype='U64'),fold=np.array(folds,np.int8),source=np.array(srcs,dtype='U512'),start=np.array(starts,float));print('SAVED_UNLAB',X.shape,round(OUTU.stat().st_size/1048576,1),'MB',flush=True)
def build_lab():
 z=np.load(CROP,allow_pickle=True);meta=[{'source':str(s),'start':float(a),'group':str(g),'fold':int(f),'y':int(y),'label_id':str(i)} for s,a,g,f,y,i in zip(z['source'],z['start'],z['group'],z['fold'],z['y'],z['label_id'])];by=defaultdict(list)
 for j,r in enumerate(meta):by[r['source']].append((j,r));out=[None]*len(meta);t0=time.time();done=0
 for si,(src,rr) in enumerate(by.items()):
  with sf.SoundFile(src,'r') as f:
   for k in range(0,len(rr),32):
    part=rr[k:k+32];A=tomel([read(f,r['start'],2.0) for _,r in part])
    for (j,_),a in zip(part,A):out[j]=a
    done+=len(part)
  if (si+1)%10==0 or si+1==len(by):print('LAB',si+1,'/',len(by),'rows',done,'elapsed',round(time.time()-t0,1),flush=True)
 X=np.stack(out);np.savez_compressed(OUTL,X=X,y=z['y'],group=z['group'],fold=z['fold'],label_id=z['label_id'],source=z['source'],start=z['start']);print('SAVED_LAB',X.shape,round(OUTL.stat().st_size/1048576,1),'MB',flush=True)
if __name__=='__main__':build_unlab();build_lab()
