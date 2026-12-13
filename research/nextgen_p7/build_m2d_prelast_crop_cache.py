from __future__ import annotations
import sys,time,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch, soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
from runtime_paths import m2d_repo,m2d_checkpoint
sys.path.insert(0,str(m2d_repo()))
from examples.portable_m2d import PortableM2D

DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
OUT=Path(r'D:\ASMR\_P7_CACHE\m2d_prelast_2s_crops_v1.npz')
SR=16000;DUR=2.;N=int(SR*DUR);BATCH=24

def crop_starts(a,b):
    d=b-a
    if d<2-1e-6:return []
    n=1 if d<4 else (2 if d<8 else 3)
    return np.linspace(a,max(a,b-2),n).tolist()

def read_crop(f,start):
    sr=int(f.samplerate);f.seek(max(0,int(round(start*sr))));raw=f.read(int(math.ceil(DUR*sr)),dtype='float32',always_2d=True)
    y=raw.mean(1) if len(raw) else np.zeros(0,np.float32)
    if sr!=SR and len(y):
        g=math.gcd(sr,SR);y=resample_poly(y,SR//g,sr//g).astype(np.float32,copy=False)
    if len(y)<N:y=np.pad(y,(0,N-len(y)))
    return y[:N].astype(np.float32,copy=False)

def prelast(model,audio):
    x=model.to_normalized_feature(audio);bb=model.backbone;x=bb.patch_embed(x);pos=bb.pos_embed[:,1:,:]
    if x.shape[1]<pos.shape[1]:
        dims=pos.shape[-1];fbins=bb.grid_size()[0];frames=x.shape[1]//fbins;pos=pos.reshape(1,fbins,-1,dims)[:,:,:frames,:].reshape(1,fbins*frames,dims)
    x=x+pos;cls=(bb.cls_token+bb.pos_embed[:,:1,:]).expand(x.shape[0],-1,-1);x=torch.cat((cls,x),dim=1)
    for blk in bb.blocks[:-1]:x=blk(x)
    return x

def main():
    z=np.load(DATA,allow_pickle=True);rows=[]
    for i in range(len(z['y'])):
        a=float(z['start'][i]);b=float(z['end'][i])
        for cs in crop_starts(a,b):rows.append({'source':str(z['source'][i]),'group':str(z['group'][i]),'fold':int(z['fold'][i]),'y':int(z['y'][i]),'label_id':str(z['label_id'][i]),'start':float(cs)})
    print('CROPS',len(rows),'KEEP',sum(r['y'] for r in rows),'DELETE',sum(1-r['y'] for r in rows),'GROUPS',len(set(r['group'] for r in rows)),flush=True)
    by=defaultdict(list)
    for r in rows:by[r['source']].append(r)
    model=PortableM2D(str(m2d_checkpoint())).cuda().eval();tokens=[];meta=[];t0=time.time();sources=sorted(by)
    for si,src in enumerate(sources):
        part=by[src];waves=[];keep=[]
        try:
            with sf.SoundFile(src,'r') as f:
                for r in part:
                    waves.append(read_crop(f,r['start']));keep.append(r)
        except Exception as e:
            print('SOURCE_FAIL',src,type(e).__name__,str(e),flush=True);continue
        for j in range(0,len(waves),BATCH):
            x=torch.from_numpy(np.stack(waves[j:j+BATCH])).cuda()
            with torch.inference_mode():h=prelast(model,x)
            tokens.append(h.cpu().numpy().astype(np.float16));meta.extend(keep[j:j+BATCH])
        if (si+1)%10==0 or si+1==len(sources):print('SOURCE',si+1,'/',len(sources),'crops',len(meta),'elapsed',round(time.time()-t0,1),flush=True)
    H=np.concatenate(tokens)
    np.savez_compressed(OUT,tokens=H,y=np.array([r['y'] for r in meta],np.int8),group=np.array([r['group'] for r in meta],dtype='U64'),fold=np.array([r['fold'] for r in meta],np.int8),label_id=np.array([r['label_id'] for r in meta],dtype='U96'),source=np.array([r['source'] for r in meta],dtype='U512'),start=np.array([r['start'] for r in meta],float))
    print('SAVED',OUT,'shape',H.shape,'MB',round(OUT.stat().st_size/1048576,1),'elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
