"""Execute the frozen twenty cells with the verified BGR and parallel CPU pipeline."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import psutil
import validate20 as base

ROOT=base.ROOT
core=base.core
fast=base.fast
RAW=ROOT/"staging/round2_raw_cache_speedup"
SCORER=ROOT/"staging/uav_gap_round2_4060_173/score_adaptive.py"
sys.path.insert(0,str(RAW))
from raw_cache_local import build_cache,read_raw_image
import fast_prediction_io
from predictor_84210 import profile
read,load,sha,save_csv=base.read,base.load,base.sha,base.save_csv
SCOPE=base.SCOPE
MINIMUM=4700

def worker(out):
    import torch,cv2
    spec=load(out/"protocol.json");ticket=load(out/"ticket.json")
    core.require(ticket["token"]==os.environ.get(fast.LEASE) and perf_counter()<ticket["deadline"],"Invalid GPU lease")
    fast.watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.runtime(out)
    core.require(core.runtime_binding()==spec["runtime"],"Runtime changed")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cv2.setNumThreads(1);torch.set_num_threads(2)
    core.require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9),"Wrong GPU")
    fast_prediction_io.read_cache_image=read_raw_image
    modes=fast.modules();renderer=modes.load_renderer()
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    core.require(len(members)==len({x["image_id"] for x in members})==1610,"Wrong member count")
    groups=defaultdict(list)
    for r in read(out/"frozen_pairs.csv"):groups[r["validation_P"]].append(r)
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
        for name in (*fast.INFERENCE_FILES,"COMPLETE.json"):
            (src/name).unlink()
        src.rmdir()
    def cache_for(folder,r,workers):
        reader=core.OriginalZIP(core.TEST,1610)
        try:
            cached=build_cache(folder,core.identity({"dataset":spec["dataset_sha256"],"P":r["p_id"],"recipe":r["p_recipe_sha256"]}),core.degradation(r),members,reader,renderer.generate,workers=workers)
        finally:reader.close()
        core.require(len(cached["rows"])==1610 and all((folder/f"{row['image_id']:04d}.bgr").is_file() for row in cached["rows"]),"Incomplete BGR cache")
        record(stage="CACHE_VERIFIED",P=r["validation_P"],seconds=cached["cache_generation_seconds"],pixel_count=len(cached["rows"]))
        return cached
    jobs=[];pending=None
    def collect(block=False):
        if block and jobs:wait(jobs,return_when=FIRST_COMPLETED)
        for job in list(jobs):
            if job.done():job.result();jobs.remove(job)
    with TemporaryDirectory(prefix="uav08-cache-",dir=out) as scratch, ThreadPoolExecutor(max_workers=2) as scoring,ThreadPoolExecutor(max_workers=1) as caching:
        for i,(p,rows) in enumerate(groups):
            core.require(perf_counter()<ticket["deadline"]-300,"Completion reserve reached")
            folder=Path(scratch)/p
            cached=pending.result() if pending is not None else cache_for(folder,rows[0],8)
            pending=None
            if i+1<len(groups) and psutil.virtual_memory().available>=12*2**30:
                np,nrows=groups[i+1]
                pending=caching.submit(cache_for,Path(scratch)/np,nrows[0],6)
            study={**spec,"images":1610,"cache_manifest_sha256":sha(folder/"manifest.json"),"gt_sha256":sha(folder/"ground_truth.json"),"cache":"raw_bgr_pixel_verified"}
            for r in rows:
                collect()
                while jobs and (len(jobs)>=2 or psutil.virtual_memory().available<8*2**30):collect(True)
                core.require(psutil.virtual_memory().available>=5.5*2**30,"Insufficient memory reserve")
                core.require(perf_counter()<ticket["deadline"]-120,"No safe time for next cell")
                start=perf_counter();src=inferred/r["pair_id"];dst=pairs/r["pair_id"]
                core.require(sha(Path(r["weight_path"]))==r["checkpoint_sha256"],"Weight changed")
                profile(src,r,Path(r["weight_path"]),study,cached,folder)
                record(stage="INFERENCE_ONLY",pair=r["pair_id"],seconds=perf_counter()-start)
                jobs.append(scoring.submit(score,src,dst))
            # Only transient cache files from this run are removed.
            assert folder.resolve().is_relative_to(Path(scratch).resolve())
            for f in folder.iterdir():
                assert f.is_file()
                f.unlink()
            folder.rmdir()
        while jobs:collect(True)
    assert len(list(pairs.glob("*/COMPLETE.json")))==20

def execute(frozen,out,authorization):
    auth=load(authorization)
    prior=Path(auth["retry_of"])
    prior_auth=load(prior/"authorization.json");prior_supervisor=load(prior/"supervisor.json")
    core.require(auth.get("one_retry_approved") is True and auth["expires_utc"]==prior_auth["expires_utc"] and auth["prior_supervisor_sha256"]==sha(prior/"supervisor.json"),"Explicit recovery authorization required.")
    core.require(prior_supervisor["stop_reason"]=="WORKER_ERROR" and not list((prior/"pairs").glob("*/COMPLETE.json")) and auth["budget_seconds"]+prior_supervisor["worker_wall_seconds"]<=prior_auth["budget_seconds"],"No budget reset or completed-cell rerun.")
    regression=Path(auth["compatibility_receipt"]);reg=load(regression)
    core.require(sha(regression)==auth["compatibility_receipt_sha256"] and reg["status"]=="CPU_FIXTURE_PASS" and not reg["gpu_executed"] and reg["adapter_sha256"]==sha(Path(__file__).with_name("predictor_84210.py")),"CPU predictor fixture not admitted.")
    core.require(auth["status"]=="APPROVED" and auth["scope"]==SCOPE and auth["budget_seconds"]<=5400 and auth["frozen_predictions_sha256"]==sha(frozen/"FROZEN_PREDICTIONS.csv"),"New bounded authorization required")
    cap=min(float(auth["budget_seconds"]),(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
    core.require(cap>=MINIMUM,"Insufficient complete-study cost and reserve")
    spec,rows=base.inputs(frozen)
    receipt=load(frozen/"GPU_CPU_PREFLIGHT.json")
    core.require(receipt["status"]=="CPU_PREFLIGHT_PASS" and receipt["frozen_predictions_sha256"]==sha(frozen/"FROZEN_PREDICTIONS.csv") and receipt["frozen_manifest_sha256"]==sha(frozen/"FROZEN_UNSEEN_P_MANIFEST.csv") and receipt["runtime"]==core.runtime_binding() and receipt["ultralytics"]=="8.4.210","Frozen CPU admission or runtime differs")
    for name,h in receipt["code_sha256"].items():
        path=ROOT/name if Path(name).parts[0] in ("main","staging","datasets") else ROOT/"main"/name
        core.require(path.is_file() and sha(path)==h,"Source code changed: "+name)
    core.require(sha(core.TEST)==receipt["dataset_sha256"] and sha(core.MEMBERS)==receipt["members_sha256"],"Dataset changed")
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,temperature.gpu,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
    uuid,temp,free,util=[v.strip() for v in gpu]
    core.require(power in {"2","3","6","7","8","9","11"} and int(temp)<87 and int(free)>=3072 and int(util)<=20 and psutil.virtual_memory().available>=10*2**30,"Host safety admission failed")
    out.mkdir(parents=True,exist_ok=False)
    with core.gpu_lock(out):
        core.disk_guard(out,30*2**30)
        added=[Path(__file__),Path(__file__).with_name("predictor_84210.py"),RAW/"raw_cache_local.py",SCORER,ROOT/"main/experiments/uav_05_evaluation/adaptive_cpu_scoring.py"]
        code={**receipt["code_sha256"],**{str(p.relative_to(ROOT)):sha(p) for p in added}}
        spec=dict(protocol=SCOPE,scope="LIMITED_TEST_DEV_BENCHMARK_CONFIGURATION_HOLDOUT",runtime=receipt["runtime"],dataset_sha256=receipt["dataset_sha256"],members_sha256=receipt["members_sha256"],gpu_uuid=uuid,code_sha256=code,selection_sha256=sha(frozen/"FROZEN_PREDICTIONS.csv"),latency_scope="RTX4060 raw BGR verified cache; reference matrix mixes hardware/cache/runtime",cache="raw_bgr_pixel_verified",execution=dict(gpu_producers=1,cpu_scorers=2,bootstrap_max_threads=8,cache_workers=8,lookahead_workers=6),host_admission=dict(power_status=power,temp_C=int(temp),memory_free_MiB=int(free),utilization_percent=int(util)))
        core.write(out/"protocol.json",spec);core.write(out/"authorization.json",auth);save_csv(out/"frozen_pairs.csv",rows)
        cap=min(cap,(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
        core.require(cap>=MINIMUM,"Deadline too close")
        token=uuid4().hex
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--out",str(out)]
        core.write(out/"command.json",cmd)
        core.guarded_run(cmd,out,cap,dict(os.environ,**{fast.LEASE:token}),uuid)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--frozen",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--authorization",type=Path);p.add_argument("--worker",action="store_true")
    a=p.parse_args()
    if a.worker:worker(a.out)
    else:execute(a.frozen,a.out,a.authorization)



