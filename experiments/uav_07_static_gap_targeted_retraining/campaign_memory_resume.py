"""Continue after the CPU scoring memory error within the original allocation."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep

import campaign as base
from prepare import load,digest,verify,read
from eval_worker import checkpoint,INFERENCE_FILES
from pipeline import verify as verify_files
from eval_worker_serial import MIN_AVAILABLE

HERE=Path(__file__).resolve().parent
PARENT=base.RUNS/"uav_07_static_gap_targeted_retraining/epoch1_paced_recovery_20261205T055129Z_67536a74"
INHERITED=("A01","A02","A12","A13")


def resources(run):
    import psutil
    deadline=base.utc().timestamp()+120
    while psutil.virtual_memory().available<MIN_AVAILABLE:
        if base.utc().timestamp()>=deadline:raise RuntimeError("RAM insufficient for an isolated worker.")
        sleep(3)
    fields=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total,memory.free,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True).strip().split(",")
    name,uid,mem,free,temp,util=[x.strip() for x in fields]
    base.core.require(uid==base.GPU_UUID and "RTX 4060 Laptop" in name and int(free)>=3072 and int(temp)<87 and int(util)<=20,
        "GPU preflight failed.")
    base.core.require(shutil.disk_usage(run).free>=20*2**30,"Available storage is below 20 GiB.")
    return dict(gpu=name,uuid=uid,memory_MiB=int(mem),free_MiB=int(free),temp_C=int(temp),
        available_ram_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=shutil.disk_usage(run).free/2**30)


def link_files(source,target,names):
    target.mkdir(parents=True)
    for name in names:
        original=source/name
        assert original.is_file()
        os.link(original,target/name)
        assert digest(original)==digest(target/name)


def retain(run):
    contracts=load(base.PLAN/"TRAINING_CONTRACTS.json")
    inventory=[]
    for aid in INHERITED:
        path,sha=checkpoint(PARENT,{"arm_id":aid},contracts)
        old=PARENT/"arms"/aid
        sup=load(old/"supervisor.json")
        assert sup["returncode"]==0 and sup["stop_reason"] is None
        names=["training_acceptance.json","supervisor.json","protocol.json"]
        if (old/"augmentation_events.jsonl").exists():names.append("augmentation_events.jsonl")
        link_files(old,run/"arms"/aid,names)
        inventory.append(dict(type="TRAINING",id=aid,source=str(old),checkpoint=str(path),checkpoint_sha256=sha))
    old=PARENT/"evaluation/stage3"
    new=run/"evaluation/stage3"
    final=old/"pairs/PSET038__A01"
    base.core.verify_pair(final,load(final/"configuration.json"))
    link_files(final,new/"pairs"/final.name,[x.name for x in final.iterdir() if x.is_file()])
    inventory.append(dict(type="COMPLETE_PAIR",id=final.name,source=str(final),receipt_sha256=digest(final/"COMPLETE.json")))
    incoming=old/"inferred/PSET038__A02"
    binding=load(incoming/"configuration.json")
    verify_files(incoming,INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":base.core.identity(binding),"images":1610})
    link_files(incoming,new/"inferred"/incoming.name,(*INFERENCE_FILES,"COMPLETE.json"))
    inventory.append(dict(type="SEALED_INFERENCE",id=incoming.name,source=str(incoming),receipt_sha256=digest(incoming/"COMPLETE.json")))
    base.core.write(run/"retained_evidence.json",inventory)


def eval_cap(run,stage,evals):
    count=sum(int(e["eval_stage"])==stage for e in evals)+(5 if stage==6 else 0)
    if stage==3:return 300*(count-1)+450*9+1200
    durations={}
    for path in sorted(run.glob("evaluation/stage*/progress.jsonl")):
        for line in path.open(encoding="utf-8"):
            row=json.loads(line)
            cell=row.get("pair_id")
            if row["stage"]=="INFERENCE_ONLY":durations.setdefault(cell,{})["infer"]=row["seconds"]
            if row["stage"]=="COMPLETE":durations.setdefault(cell,{})["score"]=row["scoring_seconds"]
    times=sorted(v["infer"]+v["score"] for v in durations.values() if set(v)=={"infer","score"})
    unit=max(230,math.ceil(times[min(len(times)-1,int(.9*len(times)))]*1.15)) if times else 300
    return unit*count+(450*6 if stage==6 else 0)+1200


def main(run):
    assert not run.exists() and run.parent==PARENT.parent
    verify(base.PLAN)
    prior=load(PARENT/"status.json");auth0=load(PARENT/"authorization.json");protocol=load(PARENT/"protocol.json")
    assert prior["state"]=="FAILED" and "WORKER_ERROR" in prior["reason"]
    failure=load(PARENT/"evaluation/stage3/supervisor.json")
    assert failure["stop_reason"]=="WORKER_ERROR" and failure["peak_temp_C"]<87
    assert "CPU memory reserve below 8 GiB" in (PARENT/"evaluation/stage3/worker.log").read_text(encoding="utf-8")
    for path,sha in protocol["source_sha256"].items():assert digest(Path(path))==sha,path
    deadline=datetime.fromisoformat(auth0["expires_utc"])
    prior_charge=float(prior["charged_seconds"])
    assert base.utc()<deadline and prior_charge>0
    for other in PARENT.parent.glob("*/authorization.json"):
        if other.parent!=PARENT:assert load(other).get("continuation_of")!=PARENT.name
    arms=read(base.PLAN/"TRAINING_MANIFEST.csv");evals=read(base.PLAN/"EVALUATION_MANIFEST.csv")
    assert len(arms)==17 and len(evals)==189
    with base.core.gpu_lock(run):
        run.mkdir()
        for n in ("arms","leases","evaluation"):(run/n).mkdir()
        hw=resources(run)
        started=base.utc()
        auth={**auth0,"continuation_of":PARENT.name,"continuation_started_utc":started.isoformat(),
            "continuation_parent_status_sha256":digest(PARENT/"status.json"),"prior_charged_seconds":prior_charge,
            "memory_error_recovery":True,"budget_reset":False,"hardware":hw}
        base.core.write(run/"authorization.json",auth)
        sources={**protocol["source_sha256"],**{str(HERE/n):digest(HERE/n) for n in ("campaign_memory_resume.py","eval_worker_serial.py")}}
        base.core.write(run/"protocol.json",{**protocol,"source_sha256":sources,"retained_run":str(PARENT),
            "evaluation_pipeline":"One isolated GPU inference process followed by one CPU scoring process; no concurrent cache construction.",
            "retained_completed_arms":list(INHERITED),"memory_admission_GiB":MIN_AVAILABLE/2**30})
        retain(run)
        base.event(run,event="CONTINUATION_ADMITTED",deadline=deadline.isoformat(),prior_charged_seconds=prior_charge,hardware=hw)
        state="FAILED";reason=None
        try:
            for stage in base.STAGES:
                caps,_=base.stage_bounds(run,stage,arms,evals)
                if stage==3:caps={}
                if stage==5:caps={k:max(v,6600) for k,v in caps.items()}
                evaluation=eval_cap(run,stage,evals)
                need=sum(caps.values())+evaluation+base.RESERVE
                remaining=min(base.TOTAL-prior_charge-(base.utc()-started).total_seconds(),(deadline-base.utc()).total_seconds())
                base.event(run,event="GROUP_ADMISSION",group=stage,required_seconds=need,remaining_seconds=remaining,
                    arm_caps=caps,evaluation_cap=evaluation)
                if remaining<need:
                    state="BUDGET_BLOCKED";reason=f"Complete group {stage} exceeds the remaining allocation.";break
                for a in arms:
                    aid=a["arm_id"]
                    if aid not in caps:continue
                    resources(run)
                    folder=run/"arms"/aid;folder.mkdir()
                    base.supervise(run,aid,[str(base.TRAIN_PY),"-B",str(HERE/"train_worker_paced.py"),"--run",str(run),"--arm",aid],folder,caps[aid],deadline)
                    assert (folder/"training_acceptance.json").is_file()
                resources(run)
                folder=run/"evaluation"/f"stage{stage}";folder.mkdir(exist_ok=True)
                base.supervise(run,f"EVAL{stage}",[str(base.EVAL_PY),"-B",str(HERE/"eval_worker_serial.py"),"--run",str(run),"--stage",str(stage)],folder,evaluation,deadline)
                assert load(folder/"result.json")["status"]=="COMPLETE"
                base.event(run,event="GROUP_COMPLETE",group=stage)
            else:state="COMPLETE"
        except BaseException as exc:
            reason=f"{type(exc).__name__}: {exc}";base.event(run,event="STOP",reason=reason)
        finally:
            try:
                subprocess.run([str(base.EVAL_PY),"-B",str(HERE/"analyze_results.py"),"--run",str(run)],check=True,
                    timeout=max(60,min(1800,(deadline-base.utc()).total_seconds())))
            except BaseException as exc:
                base.event(run,event="FINAL_ANALYSIS_ERROR",reason=str(exc))
            additional=(base.utc()-started).total_seconds();total=prior_charge+additional
            remaining=max(0,min(base.TOTAL-total,(deadline-base.utc()).total_seconds()))
            base.latest(run,state=state,reason=reason,charged_this_run_seconds=additional,prior_charged_seconds=prior_charge,
                charged_seconds=total,remaining_seconds=remaining,deadline_utc=deadline.isoformat())
            base.event(run,event="FINAL",state=state,reason=reason,charged_seconds=total,remaining_seconds=remaining)
    if state!="COMPLETE":sys.exit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();main(a.run.resolve())
