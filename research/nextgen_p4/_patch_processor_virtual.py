from pathlib import Path
p=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\runtime\asmr_batch_trim.py")
s=p.read_text(encoding="utf-8")
old='''    def process(self, src: Path, out_dir: Path, extra_semantic=None, artifact_base=None,
                mode="standard", protected_target_windows=None):
'''
new='''    def process(self, src: Path, out_dir: Path, extra_semantic=None, artifact_base=None,
                mode="standard", protected_target_windows=None, virtual_mode=False):
'''
if old not in s: raise SystemExit("signature anchor missing")
s=s.replace(old,new,1)

old='''        fp=out_dir/f"{artifact_base}_filter.txt"
        fp.write_text(";\\n".join(filt),encoding="utf-8")
        run_hidden(["ffmpeg","-y","-v","error","-i",str(src),
                        "-filter_complex_script",str(fp),"-map","[out]",
                        *work_codec,"-ar",str(sample_rate),"-ac",str(channels),str(out)],
                       check=True)
        rep={
            "source":str(src),"output":str(out),
'''
new='''        fp=out_dir/f"{artifact_base}_filter.txt"
        virtual_audio=None
        if virtual_mode:
            if mode!="standard":
                raise ValueError("virtual_mode is currently supported only in standard mode")
            from virtual_timeline import apply_keep_crossfade
            virtual_audio=apply_keep_crossfade(
                audio,keep,SR_ANALYSIS,xfade=XFADE
            )
        else:
            fp.write_text(";\\n".join(filt),encoding="utf-8")
            run_hidden(["ffmpeg","-y","-v","error","-i",str(src),
                            "-filter_complex_script",str(fp),"-map","[out]",
                            *work_codec,"-ar",str(sample_rate),"-ac",str(channels),str(out)],
                           check=True)
        rep={
            "source":str(src),"output":("" if virtual_mode else str(out)),
'''
if old not in s: raise SystemExit("render anchor missing")
s=s.replace(old,new,1)

old='''            "cuts":merged,"keep":keep,"decisions":decisions,
            "policy":{
'''
new='''            "cuts":merged,"keep":keep,"decisions":decisions,
            "virtual_mode":bool(virtual_mode),
            "policy":{
'''
if old not in s: raise SystemExit("rep anchor missing")
s=s.replace(old,new,1)

old='''        rp.write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf-8")
        removed=sum(b-a for a,b in merged)
        self.log(f"���: {src.name} -> {out.name}  ɾ��Լ {removed:.1f}s")
        return rep
'''
new='''        rp.write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf-8")
        removed=sum(b-a for a,b in merged)
        if virtual_mode:
            rep["_virtual_audio"]=virtual_audio
            rep["_virtual_stages"]=[{
                "kind":"first_pass","cuts":merged,"keep":keep,
            }]
            self.log(
                f"Virtual first pass: {src.name} -> memory proxy; "
                f"removed about {removed:.1f}s"
            )
        else:
            self.log(f"���: {src.name} -> {out.name}  ɾ��Լ {removed:.1f}s")
        return rep
'''
if old not in s: raise SystemExit("return anchor missing")
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("patched",p)
