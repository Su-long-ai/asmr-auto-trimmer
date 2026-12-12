from pathlib import Path
p=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\runtime\asmr_post_audit.py")
s=p.read_text(encoding="utf-8")
anchor='''    def audit_fast_standard_converge(self,path:Path,max_rounds=6):
'''
if anchor not in s: raise SystemExit("anchor missing")
method=r'''
    def audit_long_standard_audio(self,path:Path,audio):
        """Memory-only equivalent of the long-track fast standard path.

        Discovery and deletion authority are unchanged: CUDA/no-VAD Base plus
        the independent residual Base view, both confirmed by the same Small
        verifier.  Only rendering/data flow changes.
        """
        from virtual_timeline import apply_cuts_crossfade

        path=Path(path)
        current=np.asarray(audio,dtype=np.float32)
        duration=len(current)/float(SR)
        t_all=time.perf_counter()
        self.log(
            f"Long-track virtual audit: {duration/60.0:.1f} min; "
            "dual discovery + Small verification, no file render"
        )

        if LONG_TRACK_PARALLEL_DISCOVERY:
            t0=time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fp=pool.submit(
                    self.analyze,path,False,current
                )
                if LONG_TRACK_RESIDUAL_BACKEND=="cpu_int8":
                    fs=pool.submit(
                        self.analyze_secondary_vad_residual,
                        path,False,"cpu_int8",current
                    )
                else:
                    fs=None
                primary=fp.result()
                secondary=fs.result() if fs is not None else None
            t_base_discovery=time.perf_counter()-t0
            if secondary is None:
                t1=time.perf_counter()
                secondary=self.analyze_secondary_vad_residual(
                    path,False,"cuda_vad",current
                )
                t_secondary_discovery=time.perf_counter()-t1
            else:
                t_secondary_discovery=t_base_discovery

            t0=time.perf_counter()
            p_verified,p_checks=self._verify_candidates(
                path,primary.get("base_candidates",[]) or [],
                allow_short=False,audio_override=current
            )
            primary["candidates"]=p_verified
            primary["verification_checks"]=p_checks
            t_primary_verify=time.perf_counter()-t0

            t0=time.perf_counter()
            s_verified,s_checks=self._verify_candidates(
                path,secondary.get("base_candidates",[]) or [],
                allow_short=True,audio_override=current
            )
            secondary["candidates"]=s_verified
            secondary["verification_checks"]=s_checks
            t_secondary_verify=time.perf_counter()-t0
            t_primary=t_base_discovery+t_primary_verify
            t_secondary=t_secondary_discovery+t_secondary_verify
        else:
            t0=time.perf_counter()
            primary=self.analyze(path,audio_override=current)
            t_primary=time.perf_counter()-t0
            t0=time.perf_counter()
            secondary=self.analyze_secondary_vad_residual(
                path,discovery_backend=LONG_TRACK_RESIDUAL_BACKEND,
                audio_override=current
            )
            t_secondary=time.perf_counter()-t0
            t_base_discovery=t_primary+t_secondary
            t_primary_verify=0.0
            t_secondary_verify=0.0

        cuts=[];decisions=[]
        for c in primary.get("candidates",[]) or []:
            ca=float(c["start"]);cb=float(c["end"])
            a,b,meta=natural_cut(current,ca,cb)
            cuts.append([a,b])
            decisions.append({
                "source":"primary_cuda_base_small",
                "candidate":c,"cut":[a,b],**meta,
            })
        for c in secondary.get("candidates",[]) or []:
            ca=float(c["start"]);cb=float(c["end"])
            a,b,meta=natural_cut(current,ca,cb)
            raw_a,raw_b=a,b
            a=max(a,ca-SECONDARY_SHORT_NATURAL_PRE_CAP)
            b=min(b,cb+SECONDARY_SHORT_NATURAL_POST_CAP)
            meta=dict(meta)
            meta.update({
                "raw_natural_cut":[raw_a,raw_b],
                "residual_pre_cap_s":SECONDARY_SHORT_NATURAL_PRE_CAP,
                "residual_post_cap_s":SECONDARY_SHORT_NATURAL_POST_CAP,
                "boundary_capped":bool(a!=raw_a or b!=raw_b),
            })
            cuts.append([a,b])
            decisions.append({
                "source":"secondary_cpu_vad_small",
                "candidate":c,"cut":[a,b],**meta,
            })

        cuts.sort()
        merged=[]
        for a,b in cuts:
            a=max(0.0,float(a));b=min(duration,float(b))
            if b<=a:
                continue
            if not merged or a>merged[-1][1]+2.0:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        verification_checks=(
            list(primary.get("verification_checks",[]) or [])
            + list(secondary.get("verification_checks",[]) or [])
        )
        all_candidates=(
            list(primary.get("candidates",[]) or [])
            + list(secondary.get("candidates",[]) or [])
        )
        base_candidates=(
            list(primary.get("base_candidates",[]) or [])
            + list(secondary.get("base_candidates",[]) or [])
        )
        speech_removed=sum(b-a for a,b in merged)

        common={
            "engine":"long_dualview_virtual_v1",
            "long_track_fast":True,
            "source_duration_before":duration,
            "candidates":all_candidates,
            "base_candidates":base_candidates,
            "verification_checks":verification_checks,
            "decisions":decisions,
            "secondary_vad_residual":secondary,
            "extra_fulltrack_triggered":False,
            "extra_fulltrack_passes":0,
            "extra_fulltrack_pass_budget":0,
        }

        if not merged:
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_no_edits",
                "applied":False,"converged":True,
                "removed_seconds":0.0,"speech_removed_seconds":0.0,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[{"round":1,"phase":"dual_discovery_same_timeline",
                           "primary_candidate_count":len(primary.get("candidates",[]) or []),
                           "secondary_candidate_count":len(secondary.get("candidates",[]) or [])}],
                "cuts":[],"stages":[],"audio":current,
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        if should_reject_near_all_dense_speech(speech_removed,duration):
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_near_all_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "near_all_dense_speech_reject":True,
                "removed_seconds":duration,
                "speech_removed_seconds":speech_removed,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[],"cuts":[[0.0,duration]],"stages":[],
                "audio":np.empty(0,dtype=np.float32),
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        new_audio,keep,merged2=apply_cuts_crossfade(
            current,merged,SR,xfade=XFADE,min_keep=.5
        )
        if not keep:
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_all_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "removed_seconds":duration,"speech_removed_seconds":duration,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[],"cuts":[[0.0,duration]],"stages":[],
                "audio":np.empty(0,dtype=np.float32),
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        stage={
            "kind":"speech",
            "cuts":merged2,
            "keep":keep,
        }
        t0=time.perf_counter()
        join=self.converge_joins_audio(
            new_audio,merged2,source_duration_before=duration,max_rounds=3
        )
        t_join=time.perf_counter()-t0
        join_removed=float(join.get("removed_seconds",0.0) or 0.0)
        stages=[stage]
        for st in join.get("stages",[]) or []:
            stages.append({
                "kind":"speech_join",
                "cuts":st.get("cuts",[]) or [],
                "keep":st.get("keep",[]) or [],
            })
        final_audio=np.asarray(join.get("audio",new_audio),dtype=np.float32)
        total=time.perf_counter()-t_all
        return {
            **common,
            "verification_scope":"dual_fulltrack_discovery_virtual_local_join",
            "applied":True,
            "converged":bool(join.get("converged",False)),
            "removed_seconds":speech_removed+join_removed,
            "speech_removed_seconds":speech_removed,
            "join_removed_seconds":join_removed,
            "joint_removed_seconds":0.0,
            "rounds":[{
                "round":1,"phase":"dual_discovery_same_timeline",
                "primary_candidate_count":len(primary.get("candidates",[]) or []),
                "secondary_candidate_count":len(secondary.get("candidates",[]) or []),
                "cuts":merged2,
                "join_convergence":{k:v for k,v in join.items() if k!="audio"},
            }],
            "cuts":merged2,"stages":stages,"audio":final_audio,
            "timing_seconds":{
                "primary_fulltrack":t_primary,
                "secondary_fulltrack":t_secondary,
                "base_discovery_wall":t_base_discovery,
                "primary_verify":t_primary_verify,
                "secondary_verify":t_secondary_verify,
                "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                "render":0.0,"join_verify":t_join,"total":total,
            },
        }

'''
s=s.replace(anchor,method+anchor,1)
p.write_text(s,encoding="utf-8")
print("patched",p)
