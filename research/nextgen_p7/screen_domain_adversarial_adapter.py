from __future__ import annotations
import json, math, sys, time, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov

LAB=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
UNLAB=Path(r'D:\ASMR\_P7_CACHE\unlabeled_m2d_windows32_v1.npz')
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p7'/'domain_adversarial_adapter_fixed_dp_v1.json'
LAMBDAS=(0.,.03,.1,.3)
PCA_N=128;LATENT=64;EPOCHS=140
ALPHA=.15;BETA=.25;BIAS=.25;COST=4.;MIN=6.
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lamb):ctx.lamb=lamb;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.lamb*g,None

class Adapter(nn.Module):
    def __init__(self,din,latent,ndom):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(din,latent),nn.GELU(),nn.LayerNorm(latent))
        self.lab=nn.Linear(latent,1)
        self.dom=nn.Sequential(nn.Linear(latent,64),nn.GELU(),nn.Linear(64,ndom))
    def forward_lab(self,x):
        z=self.enc(x);return self.lab(z).squeeze(-1),z
    def forward_dom(self,x,lamb):
        z=self.enc(x);return self.dom(GRL.apply(z,lamb))

def seedall(s=1234):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def train_model(Xl,yl,wl,Xu,gu,lamb,seed):
    seedall(seed); uniq=sorted(set(gu.tolist())); dm={g:i for i,g in enumerate(uniq)};du=np.array([dm[g] for g in gu],np.int64)
    m=Adapter(Xl.shape[1],LATENT,len(uniq)).to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=2e-3)
    xl=torch.from_numpy(Xl.astype(np.float32)).to(DEVICE); yy=torch.from_numpy(yl.astype(np.float32)).to(DEVICE); ww=torch.from_numpy((wl/wl.mean()).astype(np.float32)).to(DEVICE)
    xu=torch.from_numpy(Xu.astype(np.float32)).to(DEVICE); dd=torch.from_numpy(du).to(DEVICE)
    cnt=np.bincount(du,minlength=len(uniq)).astype(np.float32);cw=torch.from_numpy((cnt.sum()/(len(cnt)*cnt)).astype(np.float32)).to(DEVICE)
    bce=nn.BCEWithLogitsLoss(reduction='none'); ce=nn.CrossEntropyLoss(weight=cw)
    best=None;bestloss=1e99
    for ep in range(EPOCHS):
        m.train();opt.zero_grad(set_to_none=True)
        lo,_=m.forward_lab(xl);ld=(bce(lo,yy)*ww).mean();do=m.forward_dom(xu,float(lamb));loss=ld+ce(do,dd);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
        if float(ld.detach())<bestloss:
            bestloss=float(ld.detach());best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(best);m.eval()
    with torch.inference_mode():
        _,zl=m.forward_lab(xl); da=(m.forward_dom(xu,0).argmax(1)==dd).float().mean().item()
    cal=LogisticRegression(C=1.0,max_iter=4000,solver='liblinear',random_state=seed)
    cal.fit(zl.cpu().numpy(),yl,sample_weight=wl)
    return m,cal,bestloss,da

def latent(model,X):
    out=[]
    for i in range(0,len(X),4096):
        t=torch.from_numpy(X[i:i+4096].astype(np.float32)).to(DEVICE)
        with torch.inference_mode():_,z=model.forward_lab(t)
        out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,LATENT),np.float32)

def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):
    den=q['kt']+q['dt'];return {'accuracy':(q['kc']+q['dc'])/den if den else None,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(per):
    vals=[m for m in per.values() if m['accuracy'] is not None];ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None];ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn]
    return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in vals])),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}
def summarize(per):
    q=zero()
    for m in per.values():
        for k in q:q[k]+=m[k]
    x=met(q);x.update(macro(per));return x

def main():
    z=np.load(LAB,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);g=z['group'].astype(str);fold=z['fold'].astype(int)
    u=np.load(UNLAB,allow_pickle=True);UX=u['X'].astype(np.float32);UG=u['group'].astype(str)
    fmap={gg:int(np.unique(fold[g==gg])[0]) for gg in sorted(set(g.tolist()))};UF=np.array([fmap[x] for x in UG],int)
    _,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];bysrc=defaultdict(list)
    for iv in truth:bysrc[iv.source].append(iv)
    li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));lm={r['source']:r for r in li['rows']}
    interval={str(l):{'y':[],'p':[],'w':[],'group':[]} for l in LAMBDAS};full={str(l):{} for l in LAMBDAS};foldlog=[];t0=time.time()
    for of in sorted(set(fold.tolist())):
        tr=fold!=of;te=fold==of;utr=UF!=of
        scaler=StandardScaler().fit(UX[utr]);U0=scaler.transform(UX[utr]).astype(np.float32);Xtr0=scaler.transform(X[tr]).astype(np.float32);Xte0=scaler.transform(X[te]).astype(np.float32)
        pca=PCA(n_components=PCA_N,svd_solver='randomized',random_state=of).fit(U0);Utr=pca.transform(U0).astype(np.float32);Xtr=pca.transform(Xtr0).astype(np.float32);Xte=pca.transform(Xte0).astype(np.float32)
        models={}
        for lam in LAMBDAS:
            m,cal,ll,da=train_model(Xtr,y[tr],w[tr],Utr,UG[utr],lam,1000+of*10+int(lam*100));p=cal.predict_proba(latent(m,Xte))[:,1];key=str(lam);interval[key]['y'].extend(y[te].tolist());interval[key]['p'].extend(p.tolist());interval[key]['w'].extend(w[te].tolist());interval[key]['group'].extend(g[te].tolist());models[key]=(m,cal,ll,da)
        heldgroups={gg for gg,ff in fmap.items() if ff==of};heldsrc=[r for r in li['rows'] if r['group'] in heldgroups]
        gq={str(l):defaultdict(zero) for l in LAMBDAS}
        for rr in heldsrc:
            src=rr['source'];F,c,dur,info=core.extract_decision_features(Path(src));F=np.asarray(F,np.float32);c=np.asarray(c,float);T=pca.transform(scaler.transform(F)).astype(np.float32);zl=np.load(LOCAL/rr['file']);p1=zl['p_keep'].astype(float);cc=zl['centers'].astype(float)
            if len(c)!=len(cc) or not np.allclose(c,cc,atol=1e-6):raise RuntimeError(src)
            stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);con=l1-mov(l1,max(1,round(60/stride)))
            for lam in LAMBDAS:
                key=str(lam);m,cal,_,_=models[key];p2=cal.predict_proba(latent(m,T))[:,1];uval=ALPHA*l1+(1-ALPHA)*logit(p2)+BETA*con+BIAS;seg=select_segments(uval,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,base+a),min(float(dur),base+b)] for a,b in seg if b>a];q=gq[key][rr['group']]
                for iv in bysrc[src]:
                    kept=ov(iv.start,iv.end,sp)
                    if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
                    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
        for key in gq:
            for gg,q in gq[key].items():full[key][gg]=met(q)
        foldlog.append({'fold':int(of),'held_groups':sorted(heldgroups),'train_labels':int(tr.sum()),'train_unlabeled':int(utr.sum()),'models':{k:{'label_loss':v[2],'domain_train_accuracy':v[3]} for k,v in models.items()}})
        print('FOLD',of,'/',max(fold),'held',sorted(heldgroups),'elapsed',round(time.time()-t0,1),flush=True)
    out={'schema':'asmr_nextgen_p7_domain_adversarial_adapter_fixed_dp_v1','authority':'RESEARCH_STRICT_ALBUM_FOLD_HELDOUT_NO_PRODUCTION_CHANGE','protocol':{'unlabeled_windows':int(len(UX)),'pca':PCA_N,'latent':LATENT,'epochs':EPOCHS,'lambdas':LAMBDAS,'domain_loss':'gradient reversal album identity on unlabeled windows','label_loss':'duration-weighted KEEP/DELETE on labeled intervals','head':'post-adapter weighted logistic calibration','deployment_screen':'adapter replaces P5 interval head; local head/context/DP frozen'},'results':{},'folds':foldlog,'elapsed_s':time.time()-t0}
    for lam in LAMBDAS:
        key=str(lam);a=interval[key];yy=np.array(a['y']);pp=np.array(a['p']);ww=np.array(a['w']);pred=pp>=.5;im={'duration_weighted_accuracy':float(np.average(pred==yy,weights=ww)),'keep_recall':float(np.average(pred[yy==1],weights=ww[yy==1])),'delete_recall':float(np.average((~pred)[yy==0],weights=ww[yy==0]))}
        fm=summarize(full[key]);out['results'][key]={'interval':im,'fixed_dp':fm,'per_group':full[key]};print('LAMBDA',lam,'INTERVAL',json.dumps(im,ensure_ascii=False),'DP',json.dumps(fm,ensure_ascii=False),flush=True)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
