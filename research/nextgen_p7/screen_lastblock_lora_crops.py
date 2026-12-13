from __future__ import annotations
import copy,json,math,sys,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from einops import rearrange

ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
from runtime_paths import m2d_repo,m2d_checkpoint
sys.path.insert(0,str(m2d_repo()))
from examples.portable_m2d import PortableM2D

CACHE=Path(r'D:\ASMR\_P7_CACHE\m2d_prelast_2s_crops_v1.npz')
OUT=ROOT/'research'/'nextgen_p7'/'lastblock_lora_crop_oof_v1.json'
STATE=Path(r'D:\ASMR\_P7_CACHE\lastblock_lora_states_v1.pt')
CONFIGS={'head_only':0,'lora_r4':4,'lora_r8':8}
EPOCHS=40; BATCH=128; LR_HEAD=2e-3; LR_LORA=2e-4; WD=2e-3
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def seedall(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

class LoRALinear(nn.Module):
    def __init__(self,base:nn.Linear,r:int,alpha:float|None=None):
        super().__init__();self.base=base;self.r=int(r);self.scale=(float(alpha or r)/r) if r else 0.
        for p in self.base.parameters():p.requires_grad=False
        if r:
            self.A=nn.Linear(base.in_features,r,bias=False);self.B=nn.Linear(r,base.out_features,bias=False)
            nn.init.kaiming_uniform_(self.A.weight,a=math.sqrt(5));nn.init.zeros_(self.B.weight)
    def forward(self,x):
        y=self.base(x)
        return y if not self.r else y+self.B(self.A(x))*self.scale

def inject(block,r):
    if not r:return block
    block.attn.qkv=LoRALinear(block.attn.qkv,r)
    block.attn.proj=LoRALinear(block.attn.proj,r)
    block.mlp.fc1=LoRALinear(block.mlp.fc1,r)
    block.mlp.fc2=LoRALinear(block.mlp.fc2,r)
    return block

class Tail(nn.Module):
    def __init__(self,block,norm,r):
        super().__init__();self.block=inject(copy.deepcopy(block),r);self.norm=copy.deepcopy(norm);self.head=nn.Linear(3840,1)
        for n,p in self.block.named_parameters():
            if '.A.' not in n and '.B.' not in n:p.requires_grad=False
        for p in self.norm.parameters():p.requires_grad=False
    def feats(self,h):
        x=self.norm(self.block(h));x=x[:,1:,:];x=rearrange(x,'b (f t) d -> b t (f d)',f=5,d=768).mean(1);return nn.functional.normalize(x,dim=1)
    def forward(self,h):return self.head(self.feats(h)).squeeze(-1)

def metrics(y,p,groups):
    y=np.asarray(y,int);p=np.asarray(p,float);pr=p>=.5
    out={'accuracy':float(np.mean(pr==y)),'keep_recall':float(np.mean(pr[y==1])),'delete_recall':float(np.mean(~pr[y==0]))}
    per={}
    for g in sorted(set(groups.tolist())):
        m=groups==g;yy=y[m];qq=pr[m];per[g]={'n':int(m.sum()),'accuracy':float(np.mean(qq==yy)),'keep_recall':float(np.mean(qq[yy==1])) if np.any(yy==1) else None,'delete_recall':float(np.mean(~qq[yy==0])) if np.any(yy==0) else None}
    ks=[v['keep_recall'] for v in per.values() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in per.values() if v['delete_recall'] is not None]
    out.update({'album_equal_accuracy':float(np.mean([v['accuracy'] for v in per.values()])),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'per_group':per})
    return out

def train_one(base_block,base_norm,H,y,tr,te,r,sd):
    seedall(sd);m=Tail(base_block,base_norm,r).to(DEVICE);params=[p for p in m.parameters() if p.requires_grad]
    lora=[p for n,p in m.named_parameters() if p.requires_grad and not n.startswith('head.')];head=list(m.head.parameters());opt=torch.optim.AdamW([{'params':head,'lr':LR_HEAD},{'params':lora,'lr':LR_LORA}],weight_decay=WD)
    yt=y[tr];pos=max(1,int((yt==1).sum()));neg=max(1,int((yt==0).sum()));pw=torch.tensor([neg/pos],device=DEVICE);lossfn=nn.BCEWithLogitsLoss(pos_weight=pw)
    tri=np.where(tr)[0]
    best=None;bestloss=1e99
    for ep in range(EPOCHS):
        m.train();order=np.random.permutation(tri);tot=0.;cnt=0
        for j in range(0,len(order),BATCH):
            ix=order[j:j+BATCH];x=torch.from_numpy(H[ix].astype(np.float32)).to(DEVICE);yy=torch.from_numpy(y[ix].astype(np.float32)).to(DEVICE);opt.zero_grad(set_to_none=True);lo=m(x);loss=lossfn(lo,yy);loss.backward();torch.nn.utils.clip_grad_norm_(params,2.);opt.step();tot+=float(loss.detach())*len(ix);cnt+=len(ix)
        av=tot/max(1,cnt)
        if av<bestloss:bestloss=av;best={k:v.detach().cpu().clone() for k,v in m.state_dict().items() if k.startswith('head.') or '.A.' in k or '.B.' in k}
    # Restore trainable deltas only; frozen base remains identical.
    cur=m.state_dict();cur.update(best);m.load_state_dict(cur);m.eval();probs=[]
    ti=np.where(te)[0]
    with torch.inference_mode():
        for j in range(0,len(ti),BATCH):
            ix=ti[j:j+BATCH];x=torch.from_numpy(H[ix].astype(np.float32)).to(DEVICE);probs.extend(torch.sigmoid(m(x)).cpu().numpy().tolist())
    return np.asarray(probs,float),best,bestloss,sum(p.numel() for p in params)

def main():
    z=np.load(CACHE,allow_pickle=True);H=z['tokens'];y=z['y'].astype(int);fold=z['fold'].astype(int);groups=z['group'].astype(str)
    print('DATA',H.shape,'KEEP',int(y.sum()),'DELETE',int((y==0).sum()),flush=True)
    full=PortableM2D(str(m2d_checkpoint())).cpu().eval();base_block=copy.deepcopy(full.backbone.blocks[-1]).cpu();base_norm=copy.deepcopy(full.backbone.norm).cpu();del full
    oof={k:np.full(len(y),np.nan) for k in CONFIGS};states={};folds=[];t0=time.time()
    for f in sorted(set(fold.tolist())):
        tr=fold!=f;te=fold==f;fd={'fold':int(f),'held_groups':sorted(set(groups[te].tolist())),'configs':{}}
        for ci,(name,r) in enumerate(CONFIGS.items()):
            p,st,loss,npar=train_one(base_block,base_norm,H,y,tr,te,r,5000+f*10+ci);oof[name][te]=p;states[(name,int(f))]=st;fd['configs'][name]={'rank':r,'train_loss':loss,'trainable_params':npar}
        folds.append(fd);print('FOLD',f,'held',fd['held_groups'],'elapsed',round(time.time()-t0,1),flush=True)
    out={'schema':'asmr_nextgen_p7_lastblock_lora_crop_oof_v1','authority':'STRICT_EXISTING_ALBUM_FOLD_HELDOUT_CROP_SCREEN_ONLY','data':{'n':len(y),'keep':int(y.sum()),'delete':int((y==0).sum()),'crop_s':2.0},'configs':{},'folds':folds,'qualification':'LoRA must improve head_only overall and KEEP on unseen-album crops before any full-track fixed-DP run'}
    for name in CONFIGS:
        m=metrics(y,oof[name],groups);out['configs'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='per_group'},ensure_ascii=False),flush=True)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');torch.save(states,STATE);print('SAVED',OUT,STATE,flush=True)
if __name__=='__main__':main()

