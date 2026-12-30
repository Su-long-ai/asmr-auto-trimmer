from __future__ import annotations
import ctypes as C,queue,subprocess,threading,time,uuid,os
from pathlib import Path
import numpy as np
from inference_backend import ORTH_VERSION,cache_path,onnx_path,read_receipt
HERE=Path(__file__).resolve().parent
SR=16000; N=160000; FRAME=10/62; WIN=round(2/FRAME); STR=round(1/FRAME); BATCH=6
NO_WINDOW=getattr(subprocess,"CREATE_NO_WINDOW",0)
class GUID(C.Structure):
    _fields_=[("raw",C.c_ubyte*16)]
def method(ptr,slot,result,*args):
    table=C.cast(ptr,C.POINTER(C.POINTER(C.c_void_p))).contents
    return C.WINFUNCTYPE(result,C.c_void_p,*args)(table[slot])
class AdapterDesc1(C.Structure):
    _fields_=[("Description",C.c_wchar*128),("VendorId",C.c_uint32),("DeviceId",C.c_uint32),("SubSysId",C.c_uint32),("Revision",C.c_uint32),("DedicatedVideoMemory",C.c_size_t),("DedicatedSystemMemory",C.c_size_t),("SharedSystemMemory",C.c_size_t),("Luid",C.c_longlong),("Flags",C.c_uint32)]
def dxgi():
    dll=C.WinDLL("dxgi");create=dll.CreateDXGIFactory1;create.argtypes=[C.POINTER(GUID),C.POINTER(C.c_void_p)];create.restype=C.c_long
    guid=GUID();C.memmove(C.byref(guid),uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le,16)
    factory=C.c_void_p();hr=create(C.byref(guid),C.byref(factory))
    if hr!=0:raise RuntimeError(f"CreateDXGIFactory1 HRESULT {hr:#x}")
    rows=[]
    try:
        enum=method(factory,12,C.c_long,C.c_uint32,C.POINTER(C.c_void_p))
        for i in range(32):
            a=C.c_void_p();hr=enum(factory,i,C.byref(a))
            if hr!=0:
                if hr&0xffffffff==0x887a0002:break
                raise RuntimeError(f"EnumAdapters1 HRESULT {hr:#x}")
            try:
                desc=AdapterDesc1();hr=method(a,10,C.c_long,C.POINTER(AdapterDesc1))(a,C.byref(desc))
                if hr!=0:raise RuntimeError(f"GetDesc1 HRESULT {hr:#x}")
                rows.append({"id":i,"name":desc.Description,"vendor":hex(desc.VendorId),"dedicated_video_bytes":int(desc.DedicatedVideoMemory),"shared_system_bytes":int(desc.SharedSystemMemory),"flags":int(desc.Flags)})
            finally:method(a,2,C.c_ulong)(a)
    finally:method(factory,2,C.c_ulong)(factory)
    return rows
def load_dml(model,profile=False,profile_prefix=None):
    import onnxruntime as ort
    if ort.__version__!=ORTH_VERSION:raise RuntimeError("Unexpected ONNX Runtime version")
    adapters=dxgi();hardware=[x for x in adapters if not(x["flags"]&2)]
    if not hardware:raise RuntimeError("No DirectML hardware adapter")
    gpu=[max(hardware,key=lambda x:(x["dedicated_video_bytes"],-x["id"]))]
    so=ort.SessionOptions();so.enable_mem_pattern=False;so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads=2;so.inter_op_num_threads=1
    so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile:so.enable_profiling=True;so.profile_file_prefix=str(profile_prefix or (HERE/"dml_provider_profile"))
    start=time.perf_counter()
    sess=ort.InferenceSession(str(model),sess_options=so,providers=[("DmlExecutionProvider",{"device_id":str(gpu[0]["id"])}),"CPUExecutionProvider"])
    assert sess.get_providers()[0]=="DmlExecutionProvider",sess.get_providers()
    shape=sess.get_inputs()[0].shape;outshape=sess.get_outputs()[0].shape
    assert shape[1]==N and outshape[1:]==[62,3840],(shape,outshape)
    b=int(shape[0]);print("DML_SESSION",gpu[0],shape,outshape,"load_s",round(time.perf_counter()-start,3),flush=True)
    inference_lock=threading.Lock()
    def infer(matrix):
        results=[]
        for i in range(0,len(matrix),b):
            x=matrix[i:i+b];valid=len(x)
            if valid<b:x=np.pad(x,((0,b-valid),(0,0)))
            with inference_lock:got=sess.run(["frames"],{"waveform":np.ascontiguousarray(x,np.float32)})[0][:valid]
            if not np.all(np.isfinite(got)):raise RuntimeError("nonfinite inference")
            results.append(got)
        return np.concatenate(results)
    meta={"version":ort.__version__,"adapters":adapters,"selected_adapter":gpu[0],"providers":sess.get_providers(),"batch":b,"session_load_s":time.perf_counter()-start}
    return infer,meta,sess
def pool(frames):
    T=len(frames);w=min(WIN,T);ss=[0] if T<=WIN else list(range(0,T-WIN+1,STR))
    if T>WIN and ss[-1]!=T-WIN:ss.append(T-WIN)
    X=np.stack([frames[i:i+w].mean(0) for i in ss]).astype(np.float32)
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9)
    return X,np.asarray(ss,dtype=float)*FRAME+w*FRAME/2
def extract(src,loader):
    q=queue.Queue(maxsize=4);state={};stop=threading.Event()
    def put(x):
        while not stop.is_set():
            try:q.put(x,timeout=.2);return True
            except queue.Full:pass
        return False
    def producer():
        t=time.perf_counter();p=subprocess.Popen(["ffmpeg","-v","error","-i",str(src),"-ac","1","-ar",str(SR),"-f","f32le","pipe:1"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=NO_WINDOW)
        try:
            total=0;sz=BATCH*N*4
            while not stop.is_set():
                buf=[];n=0
                while n<sz:
                    x=p.stdout.read(sz-n)
                    if not x:break
                    buf.append(x);n+=len(x)
                if n:
                    if n%4:raise ValueError("unaligned FFmpeg samples")
                    total+=n//4
                    if not put(b"".join(buf)):break
                if n<sz:break
            if stop.is_set():
                p.kill();p.wait();return
            err=p.stderr.read();rc=p.wait()
            if rc:raise RuntimeError(err.decode(errors="replace"))
            state.update(samples=total,decode_s=time.perf_counter()-t)
        except BaseException as ex:state["error"]=ex
        finally:put(None)
    t=time.perf_counter();producer_thread=threading.Thread(target=producer,daemon=True);producer_thread.start()
    parts=[];encode=0;windows=0
    try:
        infer=loader()
        while True:
            data=q.get()
            if data is None:break
            x=np.frombuffer(data,dtype="<f4").copy();n=(len(x)+N-1)//N
            valid=[N]*n
            if len(x)%N:valid[-1]=len(x)%N
            matrix=np.pad(x,(0,n*N-len(x))).reshape(n,N) if len(x)!=n*N else x.reshape(n,N)
            now=time.perf_counter();enc=infer(matrix);encode+=time.perf_counter()-now;windows+=n
            assert enc.shape==(n,62,3840),enc.shape
            for one,v in zip(enc,valid):
                nv=max(1,min(len(one),int(np.ceil(v/N*len(one)))))
                parts.append(one[:nv].astype(np.float16))
        producer_thread.join()
        if "error" in state:raise state["error"]
        if not parts:raise RuntimeError("no audio")
        frames=np.concatenate(parts).astype(np.float32);X,c=pool(frames)
        return X,c,state["samples"]/SR,{"decode_s":state["decode_s"],"encode_s":encode,"feature_wall_s":time.perf_counter()-t,"windows":windows}
    finally:
        stop.set()

_SESSION=None
_SESSION_LOCK=threading.Lock()
def get_dml_infer():
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            graph=onnx_path()
            read_receipt(graph,hash_graph=True)
            infer,meta,session=load_dml(graph)
            _SESSION=(infer,meta,session)
        return _SESSION[0]
def extract_decision_features(source):
    cp=cache_path(source);cp.parent.mkdir(parents=True,exist_ok=True)
    if cp.is_file():
        with np.load(cp) as z:
            return z["features"].astype(np.float32),z["centers"].astype(np.float64),float(z["duration"]),{"cache_hit":True,"cache_kind":"decision_directml","decode_s":0.0,"encode_s":0.0,"backend":"directml"}
    X,c,duration,timing=extract(Path(source),get_dml_infer)
    tmp=cp.with_name(cp.name+"."+str(os.getpid())+".tmp")
    with tmp.open("wb") as f:np.savez(f,features=X.astype(np.float32),centers=c.astype(np.float64),duration=np.float64(duration))
    tmp.replace(cp)
    timing.update(cache_hit=False,cache_kind="decision_directml",backend="directml")
    return X,c,duration,timing
