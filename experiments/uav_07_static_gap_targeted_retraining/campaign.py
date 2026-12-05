"""Supervise the frozen training and evaluation groups with a single 36-hour allocation."""
import argparse
from datetime import datetime,timezone,timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

from prepare import ROOT,RUNS,PKG,read,load,digest,verify

HERE=Path(__file__).resolve().parent
PLAN=RUNS/"uav_07_static_gap_targeted_retraining/epoch1_diagnostic_20261205"
W5=ROOT/"main/experiments/uav_05_evaluation"
sys.path.insert(0,str(W5))
import run_testdev_101p as core

GPU_UUID="GPU-1dcc4d8e-3346-93c1-53db-f899d1f9efaf"
EVAL_PY=ROOT/".venv/Scripts/python.exe"
TRAIN_PY=ROOT/".venv_rq4/Scripts/python.exe"
PROTOCOL="UAV07_STATIC_GAP_EPOCH1_189_V1"
STAGES=(3,4,5,6)
TOTAL=36*3600
RESERVE=1200

def utc():return datetime.now(timezone.utc)

def event(run,**row):
    row["utc"]=utc().isoformat()
    with (run/"progress.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row)+"\n")
    print(row,flush=True)

def latest(run,**row):
    tmp=run/"status.partial"
    tmp.write_text(json.dumps(dict(row,utc=utc().isoformat()),indent=2),encoding="utf-8")
    tmp.replace(run/"status.json")

def resources(run):
    import psutil,shutil
    fields=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total,memory.free,temperature.gpu,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
    name,uid,mem,free,temp,util=[x.strip() for x in fields]
    core.require(uid==GPU_UUID and "RTX 4060 Laptop" in name and int(free)>=3072 and int(temp)<87 and int(util)<=20,
                 "GPU identity, temperature, memory or idle admission failed.")
    core.require(psutil.virtual_memory().available>=8*2**30,"Available RAM is below 8 GiB.")
    core.require(shutil.disk_usage(run).free>=20*2**30,"Available storage is below 20 GiB.")
    return dict(gpu=name,uuid=uid,memory_MiB=int(mem),free_MiB=int(free),temp_C=int(temp),
      cpu_threads=os.cpu_count(),available_ram_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=shutil.disk_usage(run).free/2**30)

def stage_bounds(run,stage,arms,evals):
    # Bounds depend on elapsed cost only, never on scientific outcomes.
    control=3000.;allfive=8400.;single=6000.
    for strategy,key in (("CONTROL","control"),("ALL_FIVE_TARGETED","allfive")):
        group=[]
        for a in arms:
            if a["strategy"]!=strategy:continue
            path=run/"arms"/a["arm_id"]/"supervisor.json"
            if path.is_file():
                sup=load(path)
                if sup["stop_reason"] is None and sup["returncode"]==0:group.append(sup["worker_wall_seconds"])
        if group:
            n=max(group)*1.35+300
            if key=="control":control=max(1800,n)
            else:allfive=max(3600,n)
    cap={a["arm_id"]:control if a["strategy"]=="CONTROL" else allfive if a["strategy"]=="ALL_FIVE_TARGETED" else single
        for a in arms if int(a["stage"])==stage}
    count=sum(int(e["eval_stage"])==stage for e in evals)
    if stage==6:count+=5
    cache_slots=10 if stage==3 else 6 if stage==6 else 0
    # 230 s/cell is above measured historical 4060 p90; 450 s/P cache reserve.
    evaluation=230*count+450*cache_slots+1200
    return cap,evaluation

def supervise(run,name,command,folder,cap,deadline):
    avail=min(cap,(deadline-utc()).total_seconds()-RESERVE)
    core.require(avail>=60,"Budget exhausted.")
    core.require(not (folder/"supervisor.json").exists(),"Refusing to rerun an attempted stage.")
    lease=dict(stage=name,token=uuid4().hex,parent_pid=os.getpid(),
       deadline_utc=min(deadline-timedelta(seconds=RESERVE),utc()+timedelta(seconds=avail-15)).isoformat(),
       authorization_sha256=digest(run/"authorization.json"))
    core.write(run/"leases"/(name+".json"),lease)
    core.write(folder/"command.json",command)
    event(run,stage=name,event="START",cap_seconds=avail)
    latest(run,state="RUNNING",stage=name,deadline_utc=deadline.isoformat(),cap_seconds=avail)
    env=dict(os.environ,UAVGAP_EPOCH1_TOKEN=lease["token"],PYTHONDONTWRITEBYTECODE="1")
    core.guarded_run(command,folder,avail,env,GPU_UUID)
    receipt=load(folder/"supervisor.json")
    core.require(receipt["returncode"]==0 and receipt["stop_reason"] is None,"Worker stopped.")
    event(run,stage=name,event="COMPLETE",wall_seconds=receipt["worker_wall_seconds"],peak_temperature_C=receipt["peak_temp_C"])

def main(run):
    assert not run.exists()
    verify(PLAN)
    arms=read(PLAN/"TRAINING_MANIFEST.csv");evals=read(PLAN/"EVALUATION_MANIFEST.csv")
    assert len(arms)==17 and len(evals)==189
    core.require((HERE/"eval_worker.py").is_file(),"Evaluation implementation missing.")
    with core.gpu_lock(run):
        run.mkdir(parents=True)
        (run/"arms").mkdir();(run/"leases").mkdir();(run/"evaluation").mkdir()
        hw=resources(run)
        start=utc();deadline=start+timedelta(seconds=TOTAL)
        auth=dict(status="APPROVED",scope=PROTOCOL,budget_seconds=TOTAL,started_utc=start.isoformat(),
          expires_utc=deadline.isoformat(),author_source="2026-12-05 user explicitly authorized 36 hours, cooling and power normal; full 17 arms by complete groups.",
          cooling_confirmed=True,power_confirmed=True,prior_allocation_reset=False,
          test_scope="LIMITED_TEST_DEV_BENCHMARK",gpu_uuid=GPU_UUID,hardware=hw)
        core.write(run/"authorization.json",auth)
        sources=[HERE/name for name in ("campaign.py","train_worker.py","eval_worker.py","analyze_results.py")]
        sources += [PLAN/"SHA256SUMS.txt",PLAN/"TRAINING_CONTRACTS.json",PLAN/"TRAINING_MANIFEST.csv",
                PLAN/"P_MANIFEST.csv",PLAN/"EVALUATION_MANIFEST.csv",PLAN/"ORIGINAL_BASELINE.csv",
                PLAN/"cpu_preflight/receipt.json",PKG/"package/package_manifest.json"]
        sources += [ROOT/"main/experiments/experiments_test/vm37_yolo26_rq4/post_cost"/n for n in ("portable.py","portable_v3.py","fast_input.py","input_ops.py")]
        sources += [ROOT/"main/experiments/experiments_test/vm37_yolo26_rq4/training.py",
                    ROOT/"main/experiments/vm48_formal_rq4/trainer48.py",
                    ROOT/"main/code/main/training_data.py",ROOT/"main/code/main/training_effects.py",
                    ROOT/"main/code/main/training_health.py",W5/"testdev_supervisor.py",W5/"pipeline.py",
                    W5/"adaptive_cpu_scoring.py",W5/"testdev_cache_parallel.py",W5/"run_testdev_101p.py",
                    ROOT/"staging/round3_coco_acceleration/fast_prediction_io.py",
                    ROOT/"staging/round3_coco_acceleration/accelerated_coco_replay.py",
                    ROOT/"staging/round2_raw_cache_speedup/raw_cache_local.py",
                    ROOT/"staging/uav_gap_round2_4060_173/score_adaptive.py"]
        core.write(run/"protocol.json",dict(id=PROTOCOL,plan_dir=str(PLAN),source_sha256={str(p):digest(p) for p in sources},
          original_4000_repeated=False,images=1610,eval_cells=189,extra_baseline_cells=5,training_arms=17,
          scope="LIMITED_TEST_DEV_BENCHMARK",precision="FP32",thermal="90C immediate; 87C for 30s; <=2s supervision",
          no_retry=True,cache="pixel-verified raw BGR with PNG provenance",evaluation_pipeline="1 GPU producer; 2-3 adaptive CPU scorers; bounded bootstrap"))
        event(run,event="ADMITTED",deadline=deadline.isoformat(),hardware=hw)
        state="FAILED";why=None
        try:
            for s in STAGES:
                caps,evaluation=stage_bounds(run,s,arms,evals)
                need=sum(caps.values())+evaluation+RESERVE
                remain=(deadline-utc()).total_seconds()
                event(run,event="GROUP_ADMISSION",group=s,required_seconds=need,remaining_seconds=remain,
                      arm_caps=caps,evaluation_cap=evaluation)
                if remain<need:
                    state="BUDGET_BLOCKED"; why=f"Complete group {s} does not fit remaining allocation";break
                for a in arms:
                    aid=a["arm_id"]
                    if aid not in caps:continue
                    resources(run)
                    folder=run/"arms"/aid;folder.mkdir()
                    args=[str(TRAIN_PY),"-B",str(HERE/"train_worker.py"),"--run",str(run),"--arm",aid]
                    supervise(run,aid,args,folder,caps[aid],deadline)
                    core.require((folder/"training_acceptance.json").is_file(),"Missing complete training receipt.")
                resources(run)
                folder=run/"evaluation"/f"stage{s}";folder.mkdir()
                args=[str(EVAL_PY),"-B",str(HERE/"eval_worker.py"),"--run",str(run),"--stage",str(s)]
                supervise(run,f"EVAL{s}",args,folder,evaluation,deadline)
                core.require(load(folder/"result.json")["status"]=="COMPLETE","Incomplete evaluation group.")
                event(run,event="GROUP_COMPLETE",group=s)
            else:state="COMPLETE"
        except BaseException as exc:
            why=f"{type(exc).__name__}: {exc}"
            event(run,event="STOP",reason=why)
        finally:
            try:
                subprocess.run([str(EVAL_PY),"-B",str(HERE/"analyze_results.py"),"--run",str(run)],
                               check=True,timeout=max(60,min(1800,(deadline-utc()).total_seconds())))
            except BaseException as exc:
                event(run,event="FINAL_ANALYSIS_ERROR",reason=str(exc))
            charged=(utc()-start).total_seconds()
            latest(run,state=state,reason=why,charged_seconds=charged,remaining_seconds=max(0,TOTAL-charged),
                   deadline_utc=deadline.isoformat())
            event(run,event="FINAL",state=state,reason=why,charged_seconds=charged)
    if state!="COMPLETE":sys.exit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--authorized-36h",action="store_true")
    a=p.parse_args()
    if not a.authorized_36h:raise PermissionError("Missing explicit new allocation.")
    main(a.run.resolve())
