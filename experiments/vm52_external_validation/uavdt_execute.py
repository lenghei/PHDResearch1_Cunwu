"""Full official UAVDT DET test split, frozen D04, bounded by established thermal guard."""
import argparse,os,sys,subprocess,json,csv,math,time,uuid
from datetime import datetime,timezone,timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import psutil,numpy as np,pandas as pd
from uavdt_data import *
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"main/experiments/uav_05_evaluation"))
import run_round3_fast as fast
core=fast.core
SCOPE="VM52_UAVDT_OFFICIAL_DET_FULL_TEST_VEHICLE"
def live():
    line=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,temperature.gpu,memory.free,utilization.gpu,memory.total","--format=csv,noheader,nounits"],text=True).strip()
    u,name,t,f,v,total=[a.strip() for a in line.split(",")];power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    assert int(t)<87 and int(f)>=3072 and int(v)<=20 and power in {"2","3","6","7","8","9","11"} and psutil.virtual_memory().available>=8*2**30
    return dict(uuid=u,name=name,temperature_C=int(t),free_MiB=int(f),utilization_pct=int(v),total_MiB=int(total),power_state=power,RAM_available_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=psutil.disk_usage(str(ROOT)).free/2**30)
def freeze(out):
    from ultralytics import YOLO,__version__
    from main.training_health import model_health
    from main.labels import VIS_NAMES
    a=load(out/"UAVDT_DATA_ADMISSION.json");par=load(out/"OFFICIAL_EVALUATOR_PARITY.json");assert a["status"]=="PASS_OFFICIAL_DET_TEST_SOURCE" and par["status"]=="PASS"
    old=load(PRE/"supplemental_execution/supervisor.json");assert old["returncode"]==0 and old["stop_reason"] is None and old["peak_temp_C"]==79
    src=pd.read_csv(PRE/"supplemental_freeze/FROZEN_MATCHED_PLAN.csv");r=src.iloc[0];weight=Path(r.weight_path);assert sha(weight)==r.checkpoint_sha256
    expected=load(PRE/"supplemental_execution/protocol.json")["runtime"];assert __version__=="8.4.61" and core.runtime_binding()==expected
    model=YOLO(str(weight));assert list(model.names.values())==VIS_NAMES;model_health(model.model);names=list(model.names.values());del model
    cls=[names.index(x) for x in ("car","truck","bus")];assert cls==[3,5,8]
    assert r.D=="D04" and int(r.infer_px)==1280 and r.precision=="FP32" and int(r.batch)==1 and float(r.conf)==.001 and float(r.nms_iou)==.7 and int(r.max_det)==3000
    manifest=pd.read_csv(out/"UAVDT_FRAME_MANIFEST.csv");assert len(manifest)==a["official_test_images"] and manifest.sequence.nunique()==20
    cost=[]
    for loc in (PARENT,PRE):
        for line in (loc/"supplemental_execution/progress.jsonl").read_text().splitlines():
            rr=json.loads(line)
            if rr["stage"]=="INFERENCE_ONLY":cost.append(float(rr["seconds"]))
    p90=float(np.quantile(cost,.9));est=4*(len(manifest)/1610)*p90+1200
    assert est<28800
    base=out.stat().st_ctime;start=datetime.fromtimestamp(base,timezone.utc);now=datetime.now(timezone.utc)
    files=["UAVDT_FRAME_MANIFEST.csv","UAVDT_OBJECT_SIZE_ANALYSIS.csv","UAVDT_OFFICIAL_IGNORE_REGIONS.csv","UAVDT_SEQUENCE_SPLIT_AUDIT.csv","NORMALIZED_SIZE_THRESHOLDS.json","UAVDT_DATA_ADMISSION.json","OFFICIAL_EVALUATOR_PARITY.json","UAVDT_TOOLKIT_SOURCE_SHA.csv"]
    code=[Path(__file__),HERE/"uavdt_data.py",HERE/"official_metric.py",ROOT/"main/code/main/predictor.py",ROOT/"main/code/main/training_health.py",ROOT/"main/experiments/uav_05_evaluation/testdev_supervisor.py"]
    prot=dict(status="FROZEN",scope=SCOPE,images=len(manifest),sequence_count=20,source_split="Original official labeled DET test, excludes SOT",model="YOLO26s T1280",D="D04",checkpoint=str(weight),checkpoint_sha256=r.checkpoint_sha256,architecture="YOLO26s",train_record_sha256=sha(weight.parent/"args.yaml"),training_dataset="VisDrone native10 historical fine-tuning; source args.yaml",native_classes=names,shared_vehicle_native_indices=cls,vehicle_mapping="car/truck/bus; exclude van",imgsz=1280,batch=1,precision="FP32",conf=.001,nms_iou=.7,max_det=3000,end2end=False,rect=False,agnostic_nms=False,augment=False,multi_label=True,tf32=False,device="0",runtime=expected,bootstrap_sequence_replicates=200,bootstrap_seed=20261208,official_AP_IoU=.7,cohort="FULL_OFFICIAL_DET_TEST",timing_scope="New local RTX4060 JPEG decode/quality + predict; not directly paired with VisDrone latency",host_requested="RTX 5080 Laptop 16GB in author attachment; actual local hardware recorded separately; no 5080 access assumed",host_admission=live(),cost=dict(source_inference_p90_seconds_1610=p90,conservative_seconds=est,method="4× historical cell inference p90 scaled by population + 1200 s reserve; excludes CPU-only posthoc scoring outside GPU worker"),file_sha256={n:sha(out/n) for n in files},source_sha256={str(p.relative_to(ROOT)):sha(p) for p in code})
    dump(out/"FROZEN_UAVDT_PROTOCOL.json",prot)
    dump(out/"AUTHORIZATION.json",dict(status="APPROVED",scope=SCOPE,source="Current user attachment: Phase G full official DET split if within 8h; no new YOLO training; only D04; no automatic retry",budget_seconds=28800,project_deadline_utc=(start+timedelta(hours=48)).isoformat(),expires_utc=min(start+timedelta(hours=48),now+timedelta(hours=8)).isoformat(),protocol_sha256=sha(out/"FROZEN_UAVDT_PROTOCOL.json"),no_retry=True,physical_context="Previous confirmed laptop cooling and recent VM51 79 C peak without stop; live AC/idle check required"))
    print("Frozen full test",len(manifest),"conservative seconds",est,prot["host_admission"],flush=True)
def worker(out):
    import torch,cv2
    from ultralytics import YOLO
    from main.predictor import IEEEDetectionPredictor
    from main.training_health import model_health
    spec=load(out/"protocol.json");ticket=load(out/"ticket.json")
    assert ticket["token"]==os.environ.get(fast.LEASE) and time.perf_counter()<ticket["deadline"]
    fast.watch_lease(ticket["parent_pid"],ticket["deadline"]);core.runtime(out)
    assert core.runtime_binding()==spec["runtime"] and torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0]>=3*2**30
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);cv2.setNumThreads(1)
    class Traced(IEEEDetectionPredictor):
        def preprocess(self,images):
            tensor=super().preprocess(images);self.trace={"NCHW":list(tensor.shape),"dtype":str(tensor.dtype)};return tensor
    model=YOLO(spec["checkpoint"]);assert sha(Path(spec["checkpoint"]))==spec["checkpoint_sha256"];model_health(model.model);assert list(model.names.values())==spec["native_classes"]
    cfg=dict(predictor=Traced,imgsz=1280,batch=1,device="0",half=False,conf=.001,iou=.7,max_det=3000,end2end=False,rect=False,agnostic_nms=False,classes=None,augment=False,save=False,verbose=False)
    rows=pd.read_csv(out/"frozen_frames.csv").to_dict("records");assert len(rows)==spec["images"]
    d=out/"sequences";d.mkdir()
    def record(**q):
        q["utc"]=datetime.now(timezone.utc).isoformat()
        with (out/"progress.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(q)+"\n")
        print(q,flush=True)
    def decode(r):
        start=time.perf_counter();raw=(DATA/"test/img"/r["filename"]).read_bytes();assert hashlib.sha256(raw).hexdigest()==r["image_sha256"]
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);assert im is not None and im.shape==(r["height"],r["width"],3)
        y=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);hist=np.bincount(y.ravel(),minlength=256);cs=np.cumsum(hist)
        quant=lambda q:int(np.searchsorted(cs,q*y.size))
        smooth=cv2.GaussianBlur(y,(3,3),0)
        hp=y.astype(np.float32)-smooth.astype(np.float32)
        yy=dict(sequence=r["sequence"],frame=int(r["frame"]),image_id=r["image_id"],weather=r["weather"],altitude=r["altitude"],view_tags=r["local_frame_view_tags"],width=r["width"],height=r["height"],luminance_mean=float(y.mean()),luminance_p10=quant(.10),luminance_p50=quant(.50),luminance_p90=quant(.90),contrast_std=float(y.std()),sharpness_laplacian_variance=float(cv2.Laplacian(y,cv2.CV_32F).var()),highfrequency_residual_MAD=float(np.median(np.abs(hp)))/.67448975,dark_channel_mean=float(cv2.erode(im.min(2),np.ones((5,5),np.uint8)).mean()/255),image_sha256=r["image_sha256"],decode_quality_ms=(time.perf_counter()-start)*1000)
        return im,yy
    def predict(im):
        t=time.perf_counter()
        with torch.inference_mode():result,=model.predict(source=im,**cfg)
        assert model.predictor.trace=={"NCHW":[1,3,1280,1280],"dtype":"torch.float32"} and not bool(model.predictor.model.end2end) and result.orig_shape==im.shape[:2]
        b=result.boxes.data.detach().cpu().numpy().astype(np.float32,copy=False);torch.cuda.synchronize()
        assert b.ndim==2 and b.shape[1]==6 and np.isfinite(b).all() and ((b[:,2:4]-b[:,:2])>=0).all()
        return b,(time.perf_counter()-t)*1000
    first,_=decode(rows[0])
    for _ in range(3):predict(first)
    del first
    def save_seq(seq,raw,features,t):
        folder=d/seq;folder.mkdir(exist_ok=False);offsets=np.zeros(len(raw)+1,np.int64);offsets[1:]=np.cumsum([len(x) for x in raw])
        arr=np.concatenate(raw,axis=0) if offsets[-1] else np.empty((0,6),np.float32)
        np.savez_compressed(folder/"native10_predictions.npz",detections=arr,offsets=offsets,frames=np.asarray([r["frame"] for r in features],np.int32))
        save(features,folder/"quality_and_timing.csv")
        cfg=dict(status="COMPLETE",sequence=seq,images=len(raw),detections=len(arr),seconds=t,sha256={n:sha(folder/n) for n in ("native10_predictions.npz","quality_and_timing.csv")},checkpoint_sha256=spec["checkpoint_sha256"])
        dump(folder/"COMPLETE.json",cfg);record(stage="SEQUENCE_COMPLETE",sequence=seq,images=len(raw),detections=len(arr),sha256=sha(folder/"COMPLETE.json"))
    groups=list(pd.DataFrame(rows).groupby("sequence",sort=False));jobs=[]
    with ThreadPoolExecutor(6) as readers,ThreadPoolExecutor(1) as writer:
        for seq,g in groups:
            assert time.perf_counter()<ticket["deadline"]-120
            rr=g.to_dict("records");start=time.perf_counter();raw=[];features=[]
            # Bounded lookahead maintains one serial native10 GPU inference stream.
            from collections import deque
            pending=deque();it=iter(rr)
            for _ in range(min(32,len(rr))):pending.append(readers.submit(decode,next(it)))
            for i,r in enumerate(rr):
                im,feat=pending.popleft().result()
                nxt=next(it,None)
                if nxt is not None:pending.append(readers.submit(decode,nxt))
                b,ms=predict(im);feat["predict_wall_ms"]=ms;feat["native10_predictions"]=len(b)
                raw.append(b);features.append(feat)
                if (i+1)%200==0:record(stage="INFERENCE_PROGRESS",sequence=seq,completed=i+1,total=len(rr))
                if time.perf_counter()>=ticket["deadline"]-30:raise RuntimeError("Hard budget reserve reached")
            jobs.append(writer.submit(save_seq,seq,raw,features,time.perf_counter()-start))
            while len(jobs)>=2:jobs.pop(0).result()
        for j in jobs:j.result()
    assert len(list(d.glob("*/COMPLETE.json")))==20
    dump(out/"WORKER_COMPLETE.json",dict(status="COMPLETE",images=len(rows),sequences=20,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
def execute(run):
    spec=load(run/"FROZEN_UAVDT_PROTOCOL.json");auth=load(run/"AUTHORIZATION.json");assert auth["status"]=="APPROVED" and auth["scope"]==SCOPE and auth["protocol_sha256"]==sha(run/"FROZEN_UAVDT_PROTOCOL.json")
    for n,h in spec["file_sha256"].items():assert sha(run/n)==h
    for n,h in spec["source_sha256"].items():assert sha(ROOT/n)==h
    assert sha(Path(spec["checkpoint"]))==spec["checkpoint_sha256"] and core.runtime_binding()==spec["runtime"]
    t=live();assert t["uuid"]==spec["host_admission"]["uuid"] and t["free_disk_GiB"]>=30
    cap=min(auth["budget_seconds"],(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
    assert cap>=spec["cost"]["conservative_seconds"]
    out=run/"gpu_execution";out.mkdir(exist_ok=False)
    with core.gpu_lock(out):
        core.disk_guard(out,30*2**30);dump(out/"protocol.json",spec)
        import shutil
        shutil.copy2(run/"UAVDT_FRAME_MANIFEST.csv",out/"frozen_frames.csv");shutil.copy2(run/"AUTHORIZATION.json",out/"authorization.json")
        token=uuid.uuid4().hex;dump(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=time.perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--out",str(out)]
        dump(out/"command.json",cmd)
        core.guarded_run(cmd,out,cap,dict(os.environ,**{fast.LEASE:token}),t["uuid"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--freeze",action="store_true");p.add_argument("--worker",action="store_true");a=p.parse_args()
    if a.worker:worker(a.out)
    elif a.freeze:freeze(a.out)
    else:execute(a.out)
