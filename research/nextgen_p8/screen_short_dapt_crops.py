from __future__ import annotations
import copy,json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
M2D=Path(r'D:\ASMR\_P8_M2D_TRAIN\m2d');sys.path.insert(0,str(M2D))
from m2d import models_mae
WARM=Path(r'D:\ASMR\_P8_M2D_TRAIN\warmstart_stage1_from_prod.pth')
UFILE=Path(r'D:\ASMR\_P8_M2D_TRAIN\asmr_unlabeled_lms10s_8per_source_v1.npz')
LFILE=Path(r'D:\ASMR\_P8_M2D_TRAIN\asmr_labeled_lms2s_crops_v1.npz')
OUT=ROOT/'research'/'nextgen_p8'/'short_dapt_crop_oof_v1.json'
STEPS=12; BATCH=4; LR=1e-6; WD=.05; MASK=.7; EMA=.999; HEAD_EPOCHS=40; HEAD_BATCH=128
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def seedall(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def make_model():
 ck=torch.load(WARM,map_location='cpu',weights_only=False);ns=torch.tensor(ck['warmstart_meta']['prod_norm_stats'])
 m=models_mae.m2d_vit_base(img_size=[80,1001],patch_size=[16,16],decoder_depth=8,norm_pix_loss=True,norm_stats=ns)
 m.load_state_dict(ck['model'],strict=True)
 return m,ns

def encode(m,ns,X,batch=48):
 out=[];m.eval();fb=5
 with torch.inference_mode():
  for j in range(0,len(X),batch):
   x=torch.from_numpy(X[j:j+batch].astype(np.float32)).to(DEVICE).unsqueeze(1)
   x=(x-ns[0].to(DEVICE))/ns[1].to(DEVICE)
   h,_,_,_=m.forward_encoder(x,0,adjust_short=True);h=h[:,1:,:]
   t=h.shape[1]//fb;h=h[:,:fb*t,:].reshape(h.shape[0],fb,t,768).permute(0,2,1,3).reshape(h.shape[0],t,fb*768).mean(1)
   h=nn.functional.normalize(h,dim=1);out.append(h.cpu().numpy().astype(np.float32))
 return np.concatenate(out)

def train_head(F,y,tr,te,sd):
 seedall(sd);m=nn.Linear(F.shape[1],1).to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=2e-3)
 yt=y[tr];pw=torch.tensor([max(1,int((yt==0).sum()))/max(1,int((yt==1).sum()))],device=DEVICE);lossfn=nn.BCEWithLogitsLoss(pos_weight=pw);tri=np.where(tr)[0];best=None;bestloss=1e99
 for ep in range(HEAD_EPOCHS):
  m.train();order=np.random.permutation(tri);tot=0.;cnt=0
  for j in range(0,len(order),HEAD_BATCH):
   ix=order[j:j+HEAD_BATCH];x=torch.from_numpy(F[ix]).to(DEVICE);yy=torch.from_numpy(y[ix].astype(np.float32)).to(DEVICE)
   opt.zero_grad(set_to_none=True);lo=m(x).squeeze(-1);loss=lossfn(lo,yy);loss.backward();opt.step();tot+=float(loss.detach())*len(ix);cnt+=len(ix)
  av=tot/max(1,cnt)
  if av<bestloss:bestloss=av;best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(best);m.eval();ti=np.where(te)[0];p=[]
 with torch.inference_mode():
  for j in range(0,len(ti),HEAD_BATCH):
   p.extend(torch.sigmoid(m(torch.from_numpy(F[ti[j:j+HEAD_BATCH]]).to(DEVICE)).squeeze(-1)).cpu().numpy().tolist())
 return np.asarray(p,float),bestloss

def metrics(y,p,g):
 pr=p>=.5;out={'accuracy':float(np.mean(pr==y)),'keep_recall':float(np.mean(pr[y==1])),'delete_recall':float(np.mean(~pr[y==0]))};per={}
 for gg in sorted(set(g.tolist())):
  m=g==gg;yy=y[m];qq=pr[m];per[gg]={'n':int(m.sum()),'accuracy':float(np.mean(qq==yy)),'keep_recall':float(np.mean(qq[yy==1])) if np.any(yy==1) else None,'delete_recall':float(np.mean(~qq[yy==0])) if np.any(yy==0) else None}
 ks=[v['keep_recall'] for v in per.values() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in per.values() if v['delete_recall'] is not None]
 q=max(1,math.ceil(len(ks)*.25));wk=sorted([(gg,v['keep_recall']) for gg,v in per.items() if v['keep_recall'] is not None],key=lambda z:z[1])[:q]
 out.update({'album_equal_accuracy':float(np.mean([v['accuracy'] for v in per.values()])),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'per_group':per});return out

def main():
 seedall(8000);u=np.load(UFILE,allow_pickle=True);l=np.load(LFILE,allow_pickle=True);UX=u['X'].astype(np.float32);uf=u['fold'].astype(int);LX=l['X'].astype(np.float32);y=l['y'].astype(int);lf=l['fold'].astype(int);groups=l['group'].astype(str)
 print('DATA U',UX.shape,'L',LX.shape,'DEVICE',DEVICE,flush=True)
 base,ns=make_model();base=base.to(DEVICE);F0=encode(base,ns,LX);del base;torch.cuda.empty_cache() if torch.cuda.is_available() else None
 base_oof=np.full(len(y),np.nan);adapt_oof=np.full(len(y),np.nan);folds=[];t0=time.time()
 for f in sorted(set(lf.tolist())):
  tr=lf!=f;te=lf==f;p0,bl=train_head(F0,y,tr,te,8100+f);base_oof[te]=p0
  m,ns=make_model();m=m.to(DEVICE).train();pars=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=LR,weight_decay=WD);idx=np.where(uf!=f)[0];rng=np.random.default_rng(8200+f);order=rng.permutation(idx);pos=0;losses=[]
  before=m.blocks[-1].attn.qkv.weight.detach().clone()
  for st in range(STEPS):
   if pos+BATCH>len(order):order=rng.permutation(idx);pos=0
   ix=order[pos:pos+BATCH];pos+=BATCH;x=torch.from_numpy(UX[ix]).to(DEVICE).unsqueeze(1);x=(x-ns[0].to(DEVICE))/ns[1].to(DEVICE)
   opt.zero_grad(set_to_none=True);loss,*_=m(x,mask_ratio=MASK);loss.backward();torch.nn.utils.clip_grad_norm_(pars,5.);opt.step();m.update_target_network(EMA);losses.append(float(loss.detach()))
  delta=float((m.blocks[-1].attn.qkv.weight.detach()-before).abs().max());F=encode(m,ns,LX);pa,al=train_head(F,y,tr,te,8100+f);adapt_oof[te]=pa
  held=sorted(set(groups[te].tolist()));folds.append({'fold':int(f),'held_groups':held,'unlabeled_train_n':int(len(idx)),'steps':STEPS,'loss_start':losses[0],'loss_end':losses[-1],'loss_mean':float(np.mean(losses)),'encoder_delta_max':delta,'baseline_head_loss':bl,'adapt_head_loss':al})
  print('FOLD',f,'held',held,'loss',round(losses[0],4),'->',round(losses[-1],4),'delta',delta,'elapsed',round(time.time()-t0,1),flush=True);del m,F;torch.cuda.empty_cache() if torch.cuda.is_available() else None
 b=metrics(y,base_oof,groups);a=metrics(y,adapt_oof,groups);out={'schema':'asmr_nextgen_p8_short_dapt_crop_oof_v1','authority':'STRICT_ALBUM_HELDOUT_UNLABELED_DAPT_CROP_SCREEN_ONLY','protocol':{'unlabeled_dapt':'fold-specific; heldout album excluded even unlabeled','steps_per_fold':STEPS,'batch':BATCH,'lr':LR,'mask_ratio':MASK,'ema':EMA,'warmstart':'production M2D backbone + fresh target/decoder','evaluation':'freeze adapted backbone; same linear preference head protocol on 2s crops'},'baseline':b,'candidate':a,'delta':{k:a[k]-b[k] for k in ['accuracy','keep_recall','delete_recall','album_equal_accuracy','album_equal_keep_recall','album_equal_delete_recall','worst_keep_quartile']},'folds':folds,'oof':{'baseline':base_oof.tolist(),'candidate':adapt_oof.tolist()},'elapsed_s':time.time()-t0}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('BASE',json.dumps({k:v for k,v in b.items() if k!='per_group'},ensure_ascii=False),flush=True);print('DAPT',json.dumps({k:v for k,v in a.items() if k!='per_group'},ensure_ascii=False),flush=True);print('DELTA',json.dumps(out['delta'],ensure_ascii=False),flush=True);print('SAVED',OUT,flush=True)
if __name__=='__main__':main()

