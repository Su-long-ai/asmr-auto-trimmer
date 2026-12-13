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
BASE_STATES=Path(r'D:\ASMR\_P7_CACHE\lastblock_lora_states_v1.pt')
OUT=ROOT/'research'/'nextgen_p7'/'lastblock_residual_lora_crop_oof_v1.json'
STATE=Path(r'D:\ASMR\_P7_CACHE\lastblock_residual_lora_states_v1.pt')
CONFIGS={
 'r4_lr5e5_anchor1':(4,5e-5,1.0),
 'r4_lr1e4_anchor3':(4,1e-4,3.0),
 'r4_lr2e4_anchor10':(4,2e-4,10.0),
}
EPOCHS=20;BATCH=128;WD=5e-3;DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def seedall(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
class LoRALinear(nn.Module):
 def __init__(self,base,r):
  super().__init__();self.base=base;self.r=r;self.scale=1.0
  for p in base.parameters():p.requires_grad=False
  self.A=nn.Linear(base.in_features,r,bias=False);self.B=nn.Linear(r,base.out_features,bias=False);nn.init.kaiming_uniform_(self.A.weight,a=math.sqrt(5));nn.init.zeros_(self.B.weight)
 def forward(self,x):return self.base(x)+self.B(self.A(x))*self.scale
def inject(b,r):
 b.attn.qkv=LoRALinear(b.attn.qkv,r);b.attn.proj=LoRALinear(b.attn.proj,r);b.mlp.fc1=LoRALinear(b.mlp.fc1,r);b.mlp.fc2=LoRALinear(b.mlp.fc2,r);return b
class Tail(nn.Module):
 def __init__(self,block,norm,r,head_state=None):
  super().__init__();self.block=copy.deepcopy(block) if r==0 else inject(copy.deepcopy(block),r);self.norm=copy.deepcopy(norm);self.head=nn.Linear(3840,1)
  for n,p in self.block.named_parameters():
   p.requires_grad=('.A.' in n or '.B.' in n)
  for p in self.norm.parameters():p.requires_grad=False
  if head_state:
   self.head.weight.data.copy_(head_state['head.weight']);self.head.bias.data.copy_(head_state['head.bias'])
 def feats(self,h):
  x=self.norm(self.block(h))[:,1:,:];x=rearrange(x,'b (f t) d -> b t (f d)',f=5,d=768).mean(1);return nn.functional.normalize(x,dim=1)
 def forward(self,h):return self.head(self.feats(h)).squeeze(-1)
def metrics(y,p,g):
 pr=p>=.5;out={'accuracy':float(np.mean(pr==y)),'keep_recall':float(np.mean(pr[y==1])),'delete_recall':float(np.mean(~pr[y==0]))};per={}
 for gg in sorted(set(g.tolist())):
  m=g==gg;yy=y[m];qq=pr[m];per[gg]={'n':int(m.sum()),'accuracy':float(np.mean(qq==yy)),'keep_recall':float(np.mean(qq[yy==1])) if np.any(yy==1) else None,'delete_recall':float(np.mean(~qq[yy==0])) if np.any(yy==0) else None}
 ks=[v['keep_recall'] for v in per.values() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in per.values() if v['delete_recall'] is not None];out.update({'album_equal_accuracy':float(np.mean([v['accuracy'] for v in per.values()])),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'per_group':per});return out

def eval_probs(m,H,ix):
 out=[];m.eval()
 with torch.inference_mode():
  for j in range(0,len(ix),BATCH):
   x=torch.from_numpy(H[ix[j:j+BATCH]].astype(np.float32)).to(DEVICE);out.extend(torch.sigmoid(m(x)).cpu().numpy().tolist())
 return np.asarray(out,float)

def train_resid(base_block,base_norm,head_state,H,y,tr,te,r,lr,anchor,sd):
 seedall(sd);base=Tail(base_block,base_norm,0,head_state).to(DEVICE).eval();m=Tail(base_block,base_norm,r,head_state).to(DEVICE);[setattr(p,'requires_grad',False) for p in m.head.parameters()];pars=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=lr,weight_decay=WD);yt=y[tr];pw=torch.tensor([max(1,(yt==0).sum())/max(1,(yt==1).sum())],device=DEVICE);bce=nn.BCEWithLogitsLoss(pos_weight=pw);tri=np.where(tr)[0];best=None;bestloss=1e99
 for ep in range(EPOCHS):
  m.train();order=np.random.permutation(tri);tot=0.;cnt=0
  for j in range(0,len(order),BATCH):
   ix=order[j:j+BATCH];x=torch.from_numpy(H[ix].astype(np.float32)).to(DEVICE);yy=torch.from_numpy(y[ix].astype(np.float32)).to(DEVICE)
   with torch.no_grad():bf=base.feats(x)
   af=m.feats(x);lo=m.head(af).squeeze(-1);ld=bce(lo,yy);la=(1-(af*bf).sum(1)).mean();loss=ld+anchor*la;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pars,1.);opt.step();tot+=float(loss.detach())*len(ix);cnt+=len(ix)
  av=tot/max(1,cnt)
  if av<bestloss:bestloss=av;best={k:v.detach().cpu().clone() for k,v in m.state_dict().items() if '.A.' in k or '.B.' in k}
 cur=m.state_dict();cur.update(best);m.load_state_dict(cur);ti=np.where(te)[0];return eval_probs(m,H,ti),best,bestloss,sum(p.numel() for p in pars)

def main():
 z=np.load(CACHE,allow_pickle=True);H=z['tokens'];y=z['y'].astype(int);fold=z['fold'].astype(int);groups=z['group'].astype(str);saved=torch.load(BASE_STATES,map_location='cpu',weights_only=False)
 full=PortableM2D(str(m2d_checkpoint())).cpu().eval();bb=copy.deepcopy(full.backbone.blocks[-1]).cpu();bn=copy.deepcopy(full.backbone.norm).cpu();del full
 base_oof=np.full(len(y),np.nan);oof={k:np.full(len(y),np.nan) for k in CONFIGS};states={};fl=[];t0=time.time()
 for f in sorted(set(fold.tolist())):
  tr=fold!=f;te=fold==f;hs=saved[('head_only',int(f))];base=Tail(bb,bn,0,hs).to(DEVICE);ti=np.where(te)[0];base_oof[te]=eval_probs(base,H,ti);del base;fd={'fold':int(f),'held_groups':sorted(set(groups[te].tolist())),'configs':{}}
  for ci,(name,(r,lr,a)) in enumerate(CONFIGS.items()):
   p,st,loss,npar=train_resid(bb,bn,hs,H,y,tr,te,r,lr,a,7000+f*10+ci);oof[name][te]=p;states[(name,int(f))]=st;fd['configs'][name]={'rank':r,'lr':lr,'anchor':a,'train_loss':loss,'trainable_params':npar}
  fl.append(fd);print('FOLD',f,'held',fd['held_groups'],'elapsed',round(time.time()-t0,1),flush=True)
 out={'schema':'asmr_nextgen_p7_lastblock_residual_lora_crop_oof_v1','authority':'STRICT_EXISTING_ALBUM_FOLD_HELDOUT_CROP_SCREEN_ONLY','protocol':'freeze head-only classifier and all base M2D weights; zero-init last-block rank4 LoRA only; cosine anchor to original frozen feature; pure in-label 2s crops','baseline':metrics(y,base_oof,groups),'configs':{},'folds':fl}
 print('BASE',json.dumps({k:v for k,v in out['baseline'].items() if k!='per_group'},ensure_ascii=False),flush=True)
 for name in CONFIGS:
  m=metrics(y,oof[name],groups);out['configs'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='per_group'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');torch.save(states,STATE);print('SAVED',OUT,flush=True)
if __name__=='__main__':main()

