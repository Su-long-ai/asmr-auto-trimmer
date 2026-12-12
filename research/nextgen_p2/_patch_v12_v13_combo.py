from pathlib import Path
p=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\research\nextgen_p2\eval_hybrid_v13_residual.py")
s=p.read_text(encoding="utf-8")
old='''    ap.add_argument("--v13",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
'''
new='''    ap.add_argument("--v13",type=Path,required=True)
    ap.add_argument("--v12-freeze",type=Path)
    ap.add_argument("--out",type=Path,required=True)
'''
if old not in s: raise SystemExit("arg anchor missing")
s=s.replace(old,new,1)

old='''    def guarded(frac):
        q=np.asarray(frac,float).copy();q[fire]=0.0;return q

    labels=np.asarray([r["label"] for r in seg],int)
    hy13=guarded(hy_frac)
'''
new='''    def guarded(frac, mask):
        q=np.asarray(frac,float).copy()
        q[np.asarray(mask,bool)]=0.0
        return q

    v12fire=np.zeros(len(seg),bool)
    v12_ids=set()
    if args.v12_freeze:
        v12j=json.loads(args.v12_freeze.read_text(encoding="utf-8"))
        v12_ids=set(
            ((v12j.get("evidence") or {}).get("all_truth_stress") or {})
            .get("all",{}).get("hit_ids",[])
        )
        for i,r in enumerate(seg):
            if r["id"] in v12_ids and r["label"]==0 and abs((r["end"]-r["start"])-12.0)<1e-3:
                v12fire[i]=True

    labels=np.asarray([r["label"] for r in seg],int)
    hy13=guarded(hy_frac,fire)
    hy12=guarded(hy_frac,v12fire)
    both_fire=fire|v12fire
    hy1213=guarded(hy_frac,both_fire)
'''
if old not in s: raise SystemExit("guard anchor missing")
s=s.replace(old,new,1)

s=s.replace('''        "v7_plus_v13":metrics(seg,guarded(v7_frac)),
        "nextgen_plus_v13":metrics(seg,guarded(ng_frac)),
        "hybrid_plus_v13":metrics(seg,guarded(hy_frac)),
''','''        "v7_plus_v13":metrics(seg,guarded(v7_frac,fire)),
        "nextgen_plus_v13":metrics(seg,guarded(ng_frac,fire)),
        "hybrid_plus_v13":metrics(seg,hy13),
        "hybrid_plus_v12":metrics(seg,hy12),
        "hybrid_plus_v12_v13":metrics(seg,hy1213),
''',1)

old='''    group_metrics={}
    for g in sorted(set(r["group"] for r in seg)):
        ix=np.asarray([r["group"]==g for r in seg],bool)
        rows_g=[r for r,x in zip(seg,ix) if x]
        group_metrics[g]=metrics(rows_g,hy13[ix])
'''
new='''    group_metrics={}
    group_metrics_both={}
    for g in sorted(set(r["group"] for r in seg)):
        ix=np.asarray([r["group"]==g for r in seg],bool)
        rows_g=[r for r,x in zip(seg,ix) if x]
        group_metrics[g]=metrics(rows_g,hy13[ix])
        group_metrics_both[g]=metrics(rows_g,hy1213[ix])
'''
if old not in s: raise SystemExit("group anchor missing")
s=s.replace(old,new,1)

old='''      "groups":group_metrics,
      "fire_rows":[{**r,"fire_v13":bool(f)} for r,f in zip(seg,fire) if f],
'''
new='''      "groups":group_metrics,
      "groups_v12_v13":group_metrics_both,
      "v12_ids":sorted(v12_ids),
      "v12_fires":int(v12fire.sum()),
      "v12_keep_fires":int(np.sum(v12fire & (labels==1))),
      "v12_unique_over_v13":int(np.sum(v12fire & ~fire)),
      "fire_rows":[{**r,"fire_v13":bool(f)} for r,f in zip(seg,fire) if f],
      "v12_fire_rows":[{**r,"fire_v12":bool(f)} for r,f in zip(seg,v12fire) if f],
'''
if old not in s: raise SystemExit("out anchor missing")
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("patched",p)
