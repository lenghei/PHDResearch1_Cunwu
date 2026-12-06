"""Run only the frozen twenty cells under a fresh, bounded GPU authorization."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[3]
W5=ROOT/"main/experiments/uav_05_evaluation"
sys.path.insert(0,str(W5))
import run_round3_fast as fast
from testdev_cache_parallel import render_member

core=fast.core
SCOPE="UAV08_FROZEN_20_CONFIGURATION_VALIDATION"

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save_csv(p,rows):
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def inputs(frozen):
    spec=load(frozen/"FROZEN_VALIDATION_PROTOCOL.json")
    for name,h in [("FROZEN_UNSEEN_P_MANIFEST.csv","manifest_sha256"),("FROZEN_PREDICTIONS.csv","predictions_sha256"),("FROZEN_MODEL.joblib","model_sha256"),("FROZEN_AUGMENTATION_HYPOTHESES.csv","augmentation_hypotheses_sha256")]:
        core.require(sha(frozen/name)==spec[h],"Frozen artifact changed: "+name)
    manifest={r["validation_P"]:r for r in read(frozen/"FROZEN_UNSEEN_P_MANIFEST.csv")}
    ptable={r["cell_id"]:r for r in read(frozen/"FROZEN_PREDICTIONS.csv")}
    assert len(manifest)==8 and len(ptable)==20
    matrix=read(ROOT/"datasets/local_runs/uav_05_evaluation/campaign_4000_complete_20261204T163459Z/verified_measured_matrix.csv")
    template={r["D"]:r for r in matrix}
    rows=[]
    for c in ptable.values():
        p=manifest[c["validation_P"]]
        d=template[c["D"] if c["experiment"]=="A" else "D02"]
        weight=Path(c["weight_path"])
        core.require(sha(weight)==c["checkpoint_sha256"],"Weight changed")
        row={**c,"p_slot":c["validation_P"],"p_id":p["p_id"],"p_recipe_sha256":p["recipe_sha256"],"numeric_recipe_json":p["numeric_recipe_json"],"render_seed":p["render_seed"],"annotation_mode":p["annotation_mode"],"pair_id":c["cell_id"],"checkpoint":str(weight),"train_px":"1280","batch":"1","conf":".001","nms_iou":".7","max_det":"3000","mode":"FullFrame","class_scope":"native10","bootstrap_seed":"20261207","bootstrap_draws":"200","split":"VisDrone2019-DET-test-dev","dataset_sha256":d["dataset_sha256"],"test_dev_members_sha256":d["test_dev_members_sha256"],"preprocessing":"None","tta":"False"}
        core.require(core.identity(json.loads(row["numeric_recipe_json"]))==row["p_recipe_sha256"],"Recipe SHA mismatch")
        rows.append(row)
    return spec,rows

def preflight(frozen):
    import numpy as np
    from ultralytics import YOLO,__version__
    from main.training_health import model_health
    from main.labels import VIS_NAMES
    import torch
    spec,rows=inputs(frozen)
    core.require(__version__=="8.4.210","New local runs use Ultralytics 8.4.210")
    core.require(sha(core.TEST)==rows[0]["dataset_sha256"] and sha(core.MEMBERS)==rows[0]["test_dev_members_sha256"],"Dataset identity mismatch")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    core.require(len(members)==1610,"Invalid split")
    model_info=[]
    for w in sorted({r["weight_path"] for r in rows}):
        model=YOLO(w)
        model_health(model.model);core.require(list(model.names.values())==VIS_NAMES,"Class order differs")
        model_info.append(dict(path=w,sha256=sha(Path(w)),native10=True,healthy=True))
        del model
    renderer=fast.modules().load_renderer()
    reader=core.OriginalZIP(core.TEST,1610)
    checked=[];done=set()
    try:
        for r in rows:
            p=r["p_id"]
            if p in done:continue
            done.add(p)
            d=core.degradation(r)
            for i in (0,543,1609):
                item=(i,members[i]);a=render_member(reader,renderer.generate,d,"RollingShutter" in d["leaves"],item);b=render_member(reader,renderer.generate,d,"RollingShutter" in d["leaves"],item)
                core.require(a[1]["pixel_sha256"]==b[1]["pixel_sha256"] and core.identity(a[2])==core.identity(b[2]) and core.identity(a[3])==core.identity(b[3]),"Pixel or annotation not deterministic")
                checked.append(dict(P=r["validation_P"],image_id=members[i]["image_id"],pixel_sha256=a[1]["pixel_sha256"],gt_identity=core.identity(a[2]),geometry=r["annotation_mode"]))
    finally:reader.close()
    receipt=dict(status="CPU_PREFLIGHT_PASS",gpu_executed=False,scope=SCOPE,rows=len(rows),model_health=model_info,pixel_checks=checked,ultralytics=__version__,torch=torch.__version__,runtime=core.runtime_binding(),dataset_sha256=rows[0]["dataset_sha256"],members_sha256=rows[0]["test_dev_members_sha256"],frozen_manifest_sha256=sha(frozen/"FROZEN_UNSEEN_P_MANIFEST.csv"),frozen_predictions_sha256=sha(frozen/"FROZEN_PREDICTIONS.csv"),code_sha256={**core.code_binding(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),str((fast.ADAPTER/"portable_modes.py").relative_to(ROOT)):sha(fast.ADAPTER/"portable_modes.py"),str((fast.OPT/"score_compact.py").relative_to(ROOT)):sha(fast.OPT/"score_compact.py"),str((fast.OPT/"fast_prediction_io.py").relative_to(ROOT)):sha(fast.OPT/"fast_prediction_io.py")})
    core.write(frozen/"GPU_CPU_PREFLIGHT.json",receipt)
    print(json.dumps(dict(status=receipt["status"],weights=len(model_info),pixel_checks=len(checked),environment=__version__),indent=2),flush=True)
    return rows,receipt

def worker(out):
    import torch,cv2,psutil
    from concurrent.futures import wait,FIRST_COMPLETED
    spec=load(out/"protocol.json");ticket=load(out/"ticket.json")
    core.require(ticket["token"]==os.environ.get(fast.LEASE) and perf_counter()<ticket["deadline"],"Invalid GPU lease")
    fast.watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.runtime(out)
    core.require(core.runtime_binding()==spec["runtime"],"Runtime changed")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;cv2.setNumThreads(1)
    core.require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9),"Wrong GPU")
    modes=fast.modules();renderer=modes.load_renderer()
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    groups=defaultdict(list)
    for r in read(out/"frozen_pairs.csv"):groups[r["validation_P"]].append(r)
    pairs=out/"pairs";pairs.mkdir();inferred=out/"inferred";inferred.mkdir()
    def record(**x):
        with (out/"progress.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(x)+"\n")
        print(x,flush=True)
    def score(src,dest):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",str(fast.OPT/"score_compact.py"),str(src),str(dest),str(out)],env=env,check=True,timeout=ticket["deadline"]-perf_counter())
        core.verify_pair(dest,load(dest/"configuration.json"))
        record(stage="COMPLETE",pair=dest.name,sha256=sha(dest/"COMPLETE.json"))
    jobs=[]
    with TemporaryDirectory(prefix="uav08-cache-",dir=out) as scratch,ThreadPoolExecutor(max_workers=2) as pool:
        for p,rows in groups.items():
            core.require(perf_counter()<ticket["deadline"]-600,"Insufficient completion reserve")
            r=rows[0];folder=Path(scratch)/p;reader=core.OriginalZIP(core.TEST,1610)
            try:cached=fast.build_cache(folder,core.identity({"dataset":spec["dataset_sha256"],"P":r["p_id"],"recipe":r["p_recipe_sha256"]}),core.degradation(r),members,reader,renderer.generate,workers=8)
            finally:reader.close()
            study={**spec,"images":1610,"cache_manifest_sha256":sha(folder/"manifest.json"),"gt_sha256":sha(folder/"ground_truth.json"),"cache":"PNG"}
            for r in rows:
                while jobs and (len(jobs)>=2 or psutil.virtual_memory().available<8*2**30):
                    wait(jobs,return_when=FIRST_COMPLETED)
                    for job in list(jobs):
                        if job.done():job.result();jobs.remove(job)
                for job in jobs:
                    if job.done():job.result()
                start=perf_counter();src=inferred/r["pair_id"];dst=pairs/r["pair_id"]
                core.require(sha(Path(r["weight_path"]))==r["checkpoint_sha256"],"Weight changed")
                modes.profile(src,r,Path(r["weight_path"]),study,cached,folder)
                record(stage="INFERENCE",pair=r["pair_id"],seconds=perf_counter()-start)
                jobs.append(pool.submit(score,src,dst))
            # Remove only the newly generated temporary PNG cache after all its cells have inferred.
            assert folder.resolve().is_relative_to(Path(scratch).resolve())
            for f in folder.iterdir():
                assert f.is_file()
                f.unlink()
            folder.rmdir()
        for job in jobs:job.result()
    assert len(list(pairs.glob("*/COMPLETE.json")))==20

def execute(frozen,out,authorization_path):
    import psutil
    auth=load(authorization_path)
    core.require(auth.get("status")=="APPROVED" and auth.get("scope")==SCOPE and auth.get("cooling_confirmed") is True and auth.get("power_confirmed") is True,"Dedicated authorization required")
    core.require(auth.get("frozen_predictions_sha256")==sha(frozen/"FROZEN_PREDICTIONS.csv"),"Authorization does not bind frozen cells")
    cap=min(float(auth["budget_seconds"]),(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
    core.require(cap>=7200,"Insufficient complete-study cost and reserve")
    spec,rows=inputs(frozen)
    receipt=load(frozen/"GPU_CPU_PREFLIGHT.json")
    core.require(receipt["status"]=="CPU_PREFLIGHT_PASS" and receipt["frozen_predictions_sha256"]==sha(frozen/"FROZEN_PREDICTIONS.csv") and receipt["frozen_manifest_sha256"]==sha(frozen/"FROZEN_UNSEEN_P_MANIFEST.csv") and receipt["runtime"]==core.runtime_binding(),"Preflight or runtime changed")
    for name,expected in receipt["code_sha256"].items():core.require(sha(ROOT/name)==expected,"Code SHA changed: "+name)
    core.require(sha(core.TEST)==receipt["dataset_sha256"] and sha(core.MEMBERS)==receipt["members_sha256"],"Data changed")
    uuid=subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    core.require(power in {"2","3","6","7","8","9","11"} and psutil.virtual_memory().available>=10*2**30,"Host admission failed")
    out.mkdir(parents=True,exist_ok=False)
    with core.gpu_lock(out):
        core.disk_guard(out,30*2**30)
        spec=dict(protocol=SCOPE,scope="LIMITED_TEST_DEV_BENCHMARK_CONFIGURATION_HOLDOUT",runtime=receipt["runtime"],dataset_sha256=receipt["dataset_sha256"],members_sha256=receipt["members_sha256"],gpu_uuid=uuid,code_sha256=receipt["code_sha256"],selection_sha256=sha(frozen/"FROZEN_PREDICTIONS.csv"),latency_scope="RTX4060 PNG pipeline; reference matrix contains mixed hardware/cache and runtime")
        core.write(out/"protocol.json",spec);core.write(out/"authorization.json",auth);save_csv(out/"frozen_pairs.csv",rows)
        token=uuid4().hex;cap=min(cap,(datetime.fromisoformat(auth["expires_utc"])-datetime.now(timezone.utc)).total_seconds())
        core.require(cap>=7200,"Deadline too close")
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--out",str(out)]
        core.write(out/"command.json",cmd);core.guarded_run(cmd,out,cap,dict(os.environ,**{fast.LEASE:token}),uuid)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path);p.add_argument("--out",type=Path);p.add_argument("--authorization",type=Path);p.add_argument("--check",action="store_true");p.add_argument("--worker",action="store_true");a=p.parse_args()
    if a.worker:worker(a.out)
    elif a.check:preflight(a.frozen)
    else:execute(a.frozen,a.out,a.authorization)

