"""Guarded UAV-10 execution, reusing accepted evaluators and detector backends."""
import argparse,csv,json,os,sys,subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone,timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import psutil
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/experiments/uav_05_evaluation"))
import run_round3_fast as fast
core=fast.core
from testdev_cache_parallel import render_member
RAW=ROOT/"staging/round2_raw_cache_speedup"
SCORER=ROOT/"staging/uav_gap_round2_4060_173/score_adaptive.py"
sys.path.insert(0,str(RAW))
from raw_cache_local import build_cache,read_raw_image
import fast_prediction_io
R1=fast.R1
SCOPE="VM54_500_NEW_P_D04_TINY_LARGE"
OLD=ROOT/"datasets/local_runs/vm51_parameter_severity/final_severity_20261208/supplemental_execution"
BASE=ROOT/"datasets/local_runs/uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):return core.sha256(p)
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(p,rr):
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def check_inputs(frozen):
    spec=load(frozen/"FROZEN_PROTOCOL.json")
    assert all(sha(frozen/n)==h for n,h in spec["frozen_sha256"].items())
    rows=read(frozen/"EXECUTION_PAIRS_LOCAL.csv")
    assert len(rows)==len({r["cell_id"] for r in rows})==spec["planned_cells"] and len(rows)==500
    assert all(r["experiment"]=="D" and r["D"]=="D04" for r in rows)
    # Exact original frozen detector fields, including NMS-free's blank NMS parameter.
    original={r["D"]:r for r in read(fast.PLAN/"pair_plan_4000.csv") if r["p_slot"]=="PSET001"}
    for r in rows:
        t=original[r["D"]]
        for k in ("D","model_id","d_id","checkpoint_sha256","train_px","infer_px","precision","mode","strategy","postprocessing","preprocessing","tta","backend","d_features","split","images","dataset_sha256","test_dev_members_sha256","class_scope"):
            assert r[k]==t[k],(r["D"],k,r[k],t[k])
        for k in ("batch","conf","nms_iou","max_det","bootstrap_draws","bootstrap_seed","tiny_ap_threshold","cached_latency_limit_ms"):
            if r["D"]=="D07" and k=="nms_iou":
                assert t[k]=="";r[k]=""
            else:assert float(r[k])==float(t[k]),(r["D"],k)
            r[k]=t[k]
        assert sha(Path(r["weight_path"]))==r["checkpoint_sha256"]
        assert core.identity(json.loads(r["numeric_recipe_json"]))==r["p_recipe_sha256"]
    return spec,rows
def preflight(frozen):
    import torch
    from ultralytics import YOLO,__version__
    from main.training_health import model_health
    from main.labels import VIS_NAMES
    import numpy as np
    torch.set_num_threads(2)
    spec,rows=check_inputs(frozen)
    expected=load(OLD/"protocol.json")["runtime"]
    assert __version__=="8.4.61" and core.runtime_binding()==expected
    assert sha(core.TEST)==rows[0]["dataset_sha256"] and sha(core.MEMBERS)==rows[0]["test_dev_members_sha256"]
    previous=load(OLD/"supervisor.json")
    assert previous["peak_temp_C"]<90 and previous["stop_reason"] is None
    telemetry=[json.loads(s) for s in (OLD/"gpu_telemetry.jsonl").read_text().splitlines()]
    assert max(r["temperature_C"] for r in telemetry)==previous["peak_temp_C"]
    gap=max(b["monotonic_seconds"]-a["monotonic_seconds"] for a,b in zip(telemetry,telemetry[1:]))
    longest=0.;start=None
    for r in telemetry:
        if r["temperature_C"]>=87:
            if start is None:start=r["monotonic_seconds"]
            longest=max(longest,r["monotonic_seconds"]-start)
        else:start=None
    assert longest<30 and gap<=2
    modes=fast.modules()
    checked=[]; unique={}
    for r in rows:unique[r["weight_path"]]=r
    for w,r in unique.items():
        if r["model_id"]=="external_leaf_yolo_n":
            sys.path.insert(0,str(modes.leaf.RUNTIME))
            try:
                from models import yolo
                net,entry=modes.leaf.load_leaf(r["model_id"],torch)
                assert entry["sha256"]==r["checkpoint_sha256"]
                del net
            finally:sys.path.remove(str(modes.leaf.RUNTIME))
        else:
            net=YOLO(w);model_health(net.model);assert list(net.names.values())==VIS_NAMES;del net
        checked.append(dict(model=r["model"],sha256=r["checkpoint_sha256"],cpu_health=True))
    renderer=modes.load_renderer()
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    assert len(members)==len({r["image_id"] for r in members})==1610
    reader=core.OriginalZIP(core.TEST,1610)
    pix=[];seen=set()
    try:
        for row in rows:
            if row["p_id"] in seen:continue
            seen.add(row["p_id"]);deg=core.degradation(row)
            for i in (0,543,1609):
                a=render_member(reader,renderer.generate,deg,"RollingShutter" in deg["leaves"],(i,members[i]))
                b=render_member(reader,renderer.generate,deg,"RollingShutter" in deg["leaves"],(i,members[i]))
                assert a[1]["pixel_sha256"]==b[1]["pixel_sha256"] and core.identity(a[2])==core.identity(b[2]) and core.identity(a[3])==core.identity(b[3])
                pix.append(dict(P=row["validation_P"],image_id=members[i]["image_id"],pixel_sha256=a[1]["pixel_sha256"],gt_identity=core.identity(a[2])))
    finally:reader.close()
    assert len(pix)==3*spec["p_count"]
    # Complete end-to-end measured 300-cell timeline, including cache and overlapped scoring.
    from datetime import datetime as dt
    base_root=ROOT/"datasets/local_runs/vm53_final_severity_validation"
    times=[];sizes=[];wall=0.;counts=0
    for folder,tag in [(base_root/"final_validation_20261208T190000","A"),(base_root/"final_validation_20261208T190000","B"),(base_root/"round_C_unseen_20261209T151600","C")]:
        prev=folder/f"round_{tag}_execution";sup=load(prev/"supervisor.json");assert sup["returncode"]==0 and sup["stop_reason"] is None
        ev=[json.loads(x) for x in (prev/"progress.jsonl").read_text().splitlines()];ts=[dt.fromisoformat(x["utc"]) for x in ev if x["stage"]=="COMPLETE"];assert len(ts)==100
        ts=sorted(ts);times.extend((b-a).total_seconds() for a,b in zip(ts,ts[1:]));wall+=sup["worker_wall_seconds"];counts+=len(ts)
        sizes.extend(sum(p.stat().st_size for p in q.iterdir() if p.is_file()) for q in (prev/"pairs").iterdir() if q.is_dir() and (q/"COMPLETE.json").exists())
    assert counts==300 and len(sizes)==300
    costs={"D04":float(np.quantile(times,.95))}
    cache_est=0.0
    base_cost=spec["planned_cells"]*costs["D04"]
    conservative=base_cost*1.2+1200
    size_p95=float(np.quantile(sizes,.95));estimated_storage=spec["planned_cells"]*size_p95*1.10+10*2**30+30*2**30
    assert psutil.disk_usage(str(frozen)).free>=estimated_storage,("500-pair projected storage + reserve unavailable",estimated_storage,psutil.disk_usage(str(frozen)).free)
    sources=[Path(__file__),fast.ADAPTER/"portable_modes.py",fast.OPT/"fast_prediction_io.py",SCORER,RAW/"raw_cache_local.py",R1/"int8_streams.py",R1/"int8_detector.py",R1/"parallel_pairs.py",R1/"bounded_sparse_bootstrap.py",R1/"backend/engine_admission.json",R1/"backend/int8.engine",R1/"calibration_manifest.csv",ROOT/"main/experiments/uav_05_evaluation/testdev_supervisor.py",ROOT/"main/experiments/uav_05_evaluation/testdev_cache_parallel.py",ROOT/"main/experiments/uav_05_evaluation/adaptive_cpu_scoring.py",ROOT/"main/experiments/uav_05_evaluation/run_round3_fast.py",ROOT/"main/experiments/uav_05_evaluation/run_testdev_101p.py",fast.OPT/"accelerated_coco_replay.py"]
    bound={**{("main/"+n):v for n,v in core.code_binding().items()},**{str(p.relative_to(ROOT)):sha(p) for p in sources}}
    save(frozen/"EXECUTION_PAIRS_BOUND.csv",rows)
    receipt=dict(status="CPU_PREFLIGHT_PASS",rows=len(rows),pixel_checks=pix,cpu_models=checked,runtime=expected,old_peak_C=previous["peak_temp_C"],old_sustained_ge87_seconds=longest,old_max_telemetry_gap_seconds=gap,source_sha256=bound,frozen_plan_sha256=sha(frozen/"FROZEN_MATCHED_PLAN.csv"),bound_pairs_sha256=sha(frozen/"EXECUTION_PAIRS_BOUND.csv"),dataset_sha256=rows[0]["dataset_sha256"],member_sha256=rows[0]["test_dev_members_sha256"],cost=dict(cell_p90_seconds=costs,cache_seconds_per_P=cache_est,base_seconds=base_cost,conservative_seconds=conservative,method="300 accepted A/B/C complete inter-cell p95 including overlapped cache and scoring; 20% contingency and 1200s reserve; no guarantee",historical_wall_seconds=wall,historical_cells=counts,estimated_mean_seconds=wall/counts,pair_size_p95_bytes=size_p95,total_storage_admission_bytes=estimated_storage))
    core.write(frozen/"GPU_CPU_PREFLIGHT.json",receipt)
    print(json.dumps(dict(status=receipt["status"],models=len(checked),pixels=len(pix),estimated_seconds=conservative),indent=2),flush=True)
def worker(out):
    import torch,cv2
    spec=load(out/"protocol.json");ticket=load(out/"ticket.json")
    core.require(ticket["token"]==os.environ.get(fast.LEASE) and perf_counter()<ticket["deadline"],"Invalid GPU lease")
    fast.watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.runtime(out)
    core.require(core.runtime_binding()==spec["runtime"],"Runtime changed")
    sys.path.insert(0,str(R1/"deps"))
    dlls={}
    for path in (R1/"deps").iterdir():
        if path.is_dir() and (path.name.startswith("tensorrt") or path.name=="nvidia"):
            for p in path.rglob("*.dll"):
                parent=p.parent.resolve()
                if parent not in dlls:dlls[parent]=os.add_dll_directory(str(parent))
    import int8_streams
    from int8_streams import Streams,infer_pair_parallel
    fast_prediction_io.read_cache_image=read_raw_image
    int8_streams.read_cache_image=read_raw_image
    int8_streams.write_stream=fast_prediction_io.write_stream
    int8_streams.prediction_rows=fast_prediction_io.prediction_rows
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cv2.setNumThreads(1);torch.set_num_threads(2)
    core.require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9),"Wrong GPU")
    modes=fast.modules();renderer=modes.load_renderer()
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    groups=defaultdict(list)
    for r in read(out/"frozen_pairs.csv"):groups[r["validation_P"]].append(r)
    assert len(members)==1610 and len(groups)==spec["p_count"] and sum(map(len,groups.values()))==spec["cell_limit"]
    # Each full 20D case remains contiguous with one shared cache and original D04/D19.
    groups=list(groups.items())
    pairs=out/"pairs";pairs.mkdir();inferred=out/"inferred";inferred.mkdir()
    def record(**x):
        x["utc"]=datetime.now(timezone.utc).isoformat()
        with (out/"progress.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(x)+"\n")
        print(x,flush=True)
    def score(src,dst):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",str(SCORER),str(src),str(dst),str(out)],env=env,check=True,timeout=max(1,ticket["deadline"]-perf_counter()))
        core.verify_pair(dst,load(dst/"configuration.json"))
        record(stage="COMPLETE",pair=dst.name,sha256=sha(dst/"COMPLETE.json"))
        assert src.parent.resolve()==inferred.resolve()
        for n in (*fast.INFERENCE_FILES,"COMPLETE.json"):(src/n).unlink()
        src.rmdir()
    def cache_for(folder,r,workers):
        reader=core.OriginalZIP(core.TEST,1610)
        try:cached=build_cache(folder,core.identity({"dataset":spec["dataset_sha256"],"P":r["p_id"],"recipe":r["p_recipe_sha256"]}),core.degradation(r),members,reader,renderer.generate,workers=workers)
        finally:reader.close()
        core.require(len(cached["rows"])==1610 and all((folder/f"{row['image_id']:04d}.bgr").is_file() for row in cached["rows"]),"Incomplete BGR cache")
        record(stage="CACHE_VERIFIED",P=r["validation_P"],seconds=cached["cache_generation_seconds"],pixel_count=1610)
        return cached
    jobs=[];pending=None
    def collect(block=False):
        if block and jobs:wait(jobs,return_when=FIRST_COMPLETED)
        for j in list(jobs):
            if j.done():j.result();jobs.remove(j)
    memory=lambda:{"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()}
    memory_trt=lambda:{**memory(),"memory_scope":"PyTorch allocator; TensorRT native memory not included"}
    with TemporaryDirectory(prefix="vm53-cache-",dir=out) as scratch,ThreadPoolExecutor(max_workers=2) as scoring,ThreadPoolExecutor(max_workers=1) as caching:
        for i,(p,rows) in enumerate(groups):
            core.require(perf_counter()<ticket["deadline"]-300,"Completion reserve reached")
            core.disk_guard(out,30*2**30)
            folder=Path(scratch)/p;cached=pending.result() if pending is not None else cache_for(folder,rows[0],8)
            pending=None
            if i+1<len(groups) and psutil.virtual_memory().available>=12*2**30:
                np,nrows=groups[i+1];pending=caching.submit(cache_for,Path(scratch)/np,nrows[0],6)
            study={**spec,"images":1610,"cache_manifest_sha256":sha(folder/"manifest.json"),"gt_sha256":sha(folder/"ground_truth.json"),"cache":"raw_bgr_pixel_verified"}
            # D04 and D19 first within a 20D group, then the frozen B cells.
            rows=sorted(rows,key=lambda r:(r["experiment"]!="A",r["D"]))
            for r in rows:
                collect()
                while jobs and (len(jobs)>=2 or psutil.virtual_memory().available<8*2**30):collect(True)
                core.require(psutil.virtual_memory().available>=5.5*2**30,"Insufficient memory reserve")
                core.require(perf_counter()<ticket["deadline"]-120,"No safe time for next cell")
                start=perf_counter();src=inferred/r["pair_id"];dst=pairs/r["pair_id"]
                core.require(sha(Path(r["weight_path"]))==r["checkpoint_sha256"],"Weight changed")
                binding=core.base_binding(study,r)
                if r["D"]=="D11":
                    pool=Streams(R1/"backend/int8.engine",6)
                    try:infer_pair_parallel(src,binding,folder,cached,pool,memory_trt)
                    finally:pool.close()
                elif r["D"] in fast.SPECIAL:
                    loaded=perf_counter()
                    predict,cleanup=modes.predict_leaf(r,torch) if r["D"]=="D08" else modes.predict_ultralytics(r,Path(r["weight_path"]),torch)
                    try:fast.infer_pair(src,binding,folder,cached,predict,partial(core.with_sparse_matching,core.evaluate_saved),partial(core.sparse_bootstrap,fallback=core.bootstrap_coco),torch.cuda.synchronize,torch.cuda.reset_peak_memory_stats,memory,samples=int(r["bootstrap_draws"]),seed=int(r["bootstrap_seed"]),clock_origin=loaded,model_load_seconds=perf_counter()-loaded)
                    finally:
                        cleanup();del predict,cleanup;torch.cuda.empty_cache()
                else:modes.profile(src,r,Path(r["weight_path"]),study,cached,folder)
                record(stage="INFERENCE_ONLY",pair=r["pair_id"],seconds=perf_counter()-start)
                jobs.append(scoring.submit(score,src,dst))
            assert folder.resolve().is_relative_to(Path(scratch).resolve())
            for f in folder.iterdir():
                assert f.is_file();f.unlink()
            folder.rmdir()
        while jobs:collect(True)
    assert len(list(pairs.glob("*/COMPLETE.json")))==spec["cell_limit"]
def execute(frozen,out,authorization):
    auth=load(authorization);spec,rows=check_inputs(frozen)
    assert auth["prediction_sha256"]==sha(frozen/"predictions.csv") and auth["freeze_receipt_sha256"]==sha(frozen/"PREDICTION_FREEZE.json")
    pr=load(frozen/"PREDICTION_FREEZE.json");assert pr["sha256"]==auth["prediction_sha256"] and pr["round"]==rows[0]["experiment"]
    core.require(auth["status"]=="APPROVED" and auth["scope"]==SCOPE and 0<auth["budget_seconds"]<=172800 and auth["prior_cooling_confirmation"] and auth["power_confirmation"] and auth["frozen_plan_sha256"]==sha(frozen/"FROZEN_MATCHED_PLAN.csv") and auth["cell_limit"]==spec["planned_cells"] and auth["no_retry"],"New authorization missing")
    rec=load(frozen/"GPU_CPU_PREFLIGHT.json")
    core.require(rec["status"]=="CPU_PREFLIGHT_PASS" and rec["frozen_plan_sha256"]==auth["frozen_plan_sha256"] and rec["bound_pairs_sha256"]==sha(frozen/"EXECUTION_PAIRS_BOUND.csv") and rec["runtime"]==core.runtime_binding(),"Preflight changed")
    for n,h in rec["source_sha256"].items():core.require(sha(ROOT/n)==h,"Code or engine SHA changed: "+n)
    cap=min(auth["budget_seconds"],(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
    core.require(cap>=rec["cost"]["conservative_seconds"],"Complete study cost not admitted")
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    uuid,temp,free,util=[v.strip() for v in subprocess.check_output(["nvidia-smi","--query-gpu=uuid,temperature.gpu,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")]
    core.require(power in {"2","3","6","7","8","9","11"} and int(temp)<87 and int(free)>=3072 and int(util)<=20 and psutil.virtual_memory().available>=10*2**30,"Host safety admission failed")
    out.mkdir(parents=True,exist_ok=False)
    with core.gpu_lock(out):
        core.disk_guard(out,30*2**30)
        protocol=dict(protocol=SCOPE,scope="VM54_500_UNKNOWN_CONFIGS_SAME_TESTDEV_IMAGES",runtime=rec["runtime"],dataset_sha256=rec["dataset_sha256"],members_sha256=rec["member_sha256"],gpu_uuid=uuid,code_sha256=rec["source_sha256"],selection_sha256=auth["frozen_plan_sha256"],bound_pairs_sha256=rec["bound_pairs_sha256"],latency_scope="RTX4060 raw BGR cache, mixed reference timing",cache="raw_bgr_pixel_verified",cell_limit=spec["planned_cells"],p_count=spec["p_count"],execution={"gpu_producers":1,"cpu_scorers":2,"bootstrap_max_threads":8,"int8_streams":6,"cache_workers":8,"lookahead_workers":6},host_admission={"temperature_C":int(temp),"free_MiB":int(free),"utilization_percent":int(util),"power_state":power})
        core.write(out/"protocol.json",protocol);core.write(out/"authorization.json",auth);save(out/"frozen_pairs.csv",read(frozen/"EXECUTION_PAIRS_BOUND.csv"))
        cap=min(cap,(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
        core.require(cap>=rec["cost"]["conservative_seconds"],"Deadline too close")
        token=uuid4().hex
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--out",str(out)]
        core.write(out/"command.json",cmd)
        core.guarded_run(cmd,out,cap,dict(os.environ,**{fast.LEASE:token}),uuid)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path);p.add_argument("--out",type=Path);p.add_argument("--authorization",type=Path);p.add_argument("--preflight",action="store_true");p.add_argument("--worker",action="store_true");a=p.parse_args()
    if a.worker:worker(a.out)
    elif a.preflight:preflight(a.frozen)
    else:execute(a.frozen,a.out,a.authorization)
