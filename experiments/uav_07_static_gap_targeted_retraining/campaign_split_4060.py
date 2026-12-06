"""Execute the 4060 partition after handing seed43/44 to the new computer."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import campaign as base
from campaign_memory_resume import resources,link_files
from prepare import load,digest,verify,read,write,ROOT
from eval_worker import checkpoint,INFERENCE_FILES
from pipeline import verify as verify_files

HERE=Path(__file__).resolve().parent
PARENT=base.RUNS/"uav_07_static_gap_targeted_retraining/epoch1_memory_resume_20261205T102215Z_aafb17f5"
INHERITED=("A01","A02","A12","A13")
LOCAL_STAGES=(3,5,6)
REMOTE_ARMS=("A08","A09","A10","A11","A14","A15","A16","A17")


def retain(run,weight_run):
    contracts=load(base.PLAN/"TRAINING_CONTRACTS.json")
    inventory=[]
    for aid in INHERITED:
        path,sha=checkpoint(weight_run,{"arm_id":aid},contracts)
        old=PARENT/"arms"/aid
        sup=load(old/"supervisor.json")
        assert sup["returncode"]==0 and sup["stop_reason"] is None
        names=["training_acceptance.json","supervisor.json","protocol.json"]
        if (old/"augmentation_events.jsonl").is_file():names.append("augmentation_events.jsonl")
        link_files(old,run/"arms"/aid,names)
        inventory.append(dict(type="TRAINING",id=aid,source=str(old),checkpoint=str(path),checkpoint_sha256=sha))
    allowed={f"{x['P']}__{x['arm_id']}" for x in read(base.PLAN/"EVALUATION_MANIFEST.csv") if x["eval_stage"]=="3"}
    old=PARENT/"evaluation/stage3"
    new=run/"evaluation/stage3"
    (new/"pairs").mkdir(parents=True)
    (new/"inferred").mkdir()
    for receipt in sorted((old/"pairs").glob("*/COMPLETE.json")):
        final=receipt.parent;assert final.name in allowed
        b=load(final/"configuration.json");base.core.verify_pair(final,b)
        link_files(final,new/"pairs"/final.name,[x.name for x in final.iterdir() if x.is_file()])
        inventory.append(dict(type="COMPLETE_PAIR",id=final.name,source=str(final),receipt_sha256=digest(receipt)))
    for receipt in sorted((old/"inferred").glob("*/COMPLETE.json")):
        incoming=receipt.parent;assert incoming.name in allowed
        if (new/"pairs"/incoming.name/"COMPLETE.json").is_file():continue
        b=load(incoming/"configuration.json")
        verify_files(incoming,INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":base.core.identity(b),"images":1610})
        link_files(incoming,new/"inferred"/incoming.name,(*INFERENCE_FILES,"COMPLETE.json"))
        inventory.append(dict(type="SEALED_INFERENCE",id=incoming.name,source=str(incoming),receipt_sha256=digest(receipt)))
    base.core.write(run/"retained_evidence.json",inventory)
    return sum(x["type"]=="COMPLETE_PAIR" for x in inventory)


def historical_d04(run):
    old=base.RUNS/"uav_05_evaluation/static_gap_d04_execution_20261203T095053Z_040d30fb"
    diag={x["p_id"]:x for x in read(base.PLAN/"P_MANIFEST.csv") if x["P"].startswith("DIAG")}
    rows=[]
    for r in read(old/"acceptance_20261203T102934Z/static_gap_d04_metrics.csv"):
        if r["p_id"] not in diag:continue
        p=ROOT/r["source_pair"];b=load(p/"configuration.json")
        base.core.verify_pair(p,b)
        assert digest(p/"COMPLETE.json")==r["source_receipt_sha256"]
        assert int(r["images"])==1610 and int(b["pair"]["render_seed"])==int(diag[r["p_id"]]["render_seed"])
        rows.append(dict(P=diag[r["p_id"]]["P"],D="D04",role="HISTORICAL_REFERENCE_DIFFERENT_MODEL",
            features=r["features"],tiny_AP50_95_pct=r["tiny_map50_95_pct"],latency_ms=r["latency_ms"],
            state_at10=r["tiny_10_decision"],images=r["images"],checkpoint_sha256=r["checkpoint_sha256"],
            source_pair=str(p),receipt_sha256=r["source_receipt_sha256"]))
    assert len(rows)==5
    write(run/"HISTORICAL_D04_DIAGNOSTIC_REFERENCES.csv",rows)


def evaluation_cap(run,stage,evals):
    count=sum(int(e["eval_stage"])==stage for e in evals)+(5 if stage==6 else 0)
    if stage==3:count-=len(list((run/"evaluation/stage3/pairs").glob("*/COMPLETE.json")))
    times=[]
    for root in (PARENT,run):
        for path in sorted(root.glob("evaluation/stage*/progress.jsonl")):
            durations={}
            for line in path.open(encoding="utf-8"):
                row=json.loads(line);cell=row.get("pair_id")
                if row["stage"]=="INFERENCE_ONLY":durations.setdefault(cell,{})["infer"]=row["seconds"]
                elif row["stage"]=="COMPLETE":durations.setdefault(cell,{})["score"]=row["scoring_seconds"]
            times.extend(v["infer"]+v["score"] for v in durations.values() if set(v)=={"infer","score"})
    times.sort()
    unit=max(230,math.ceil(times[min(len(times)-1,int(.9*len(times)))]*1.15)) if times else 300
    cache=450*(6 if stage==6 else 10 if stage==3 else 0)
    return unit*count+cache+1200


def main(run,handoff):
    assert not run.exists() and run.parent==PARENT.parent
    verify(base.PLAN)
    marker=load(handoff);assert marker["status"]=="CONTROLLED_PARTITION_HANDOFF" and marker["source_run"]==str(PARENT)
    prior=load(PARENT/"status.json");auth0=load(PARENT/"authorization.json");protocol=load(PARENT/"protocol.json")
    assert prior["state"] in ("FAILED","BUDGET_BLOCKED")
    for path,sha in protocol["source_sha256"].items():assert digest(Path(path))==sha,path
    deadline=datetime.fromisoformat(auth0["expires_utc"])
    prior_charge=float(prior["charged_seconds"])
    assert base.utc()<deadline and prior_charge>0
    assert not any((PARENT/"arms"/a).exists() for a in REMOTE_ARMS)
    arms=read(base.PLAN/"TRAINING_MANIFEST.csv");evals=read(base.PLAN/"EVALUATION_MANIFEST.csv")
    assert {a["arm_id"] for a in arms if a["stage"]=="4"}==set(REMOTE_ARMS)
    assert sum(e["eval_stage"]=="4" for e in evals)==80
    weight_run=Path(protocol["retained_run"])
    with base.core.gpu_lock(run):
        run.mkdir()
        for n in ("arms","leases","evaluation"):(run/n).mkdir()
        hw=resources(run);started=base.utc()
        auth={**auth0,"continuation_of":PARENT.name,"continuation_started_utc":started.isoformat(),
            "continuation_parent_status_sha256":digest(PARENT/"status.json"),"prior_charged_seconds":prior_charge,
            "budget_reset":False,"hardware":hw,"partition":"4060_STAGES_3_5_6",
            "remote_stage4_author_confirmed":True,"controlled_handoff_sha256":digest(handoff)}
        base.core.write(run/"authorization.json",auth)
        sources={**protocol["source_sha256"],**{str(HERE/n):digest(HERE/n) for n in
            ("campaign_split_4060.py","eval_worker_split.py","score_single_optimized.py","split_handoff_controller.py")}}
        base.core.write(run/"protocol.json",{**protocol,"source_sha256":sources,
            "retained_cache_roots":[str(PARENT/"cache"),str(weight_run/"cache")],
            "local_stages":list(LOCAL_STAGES),"remote_arm_ids":list(REMOTE_ARMS),
            "local_expected_training_arms":9,"local_expected_new_cells":109,"remote_expected_new_cells":80,
            "evaluation_pipeline":"Isolated inference and COCO scoring; one scorer, bounded exact bootstrap up to 8 CPU threads; read-only retained caches."})
        n=retain(run,weight_run)
        historical_d04(run)
        base.event(run,event="PARTITION_ADMITTED",deadline=deadline.isoformat(),prior_charged_seconds=prior_charge,
            retained_pairs=n,retained_arms=4,remote_training_arms=8,remote_pairs=80,hardware=hw)
        state="FAILED";reason=None
        try:
            for stage in LOCAL_STAGES:
                caps,_=base.stage_bounds(run,stage,arms,evals)
                if stage==3:
                    caps={}
                    if n==40:
                        base.event(run,event="GROUP_RETAINED",group=3,cells=40);continue
                if stage==5:caps={k:max(v,6600) for k,v in caps.items()}
                evaluation=evaluation_cap(run,stage,evals)
                need=sum(caps.values())+evaluation+base.RESERVE
                remaining=min(base.TOTAL-prior_charge-(base.utc()-started).total_seconds(),(deadline-base.utc()).total_seconds())
                base.event(run,event="GROUP_ADMISSION",group=stage,required_seconds=need,remaining_seconds=remaining,
                    arm_caps=caps,evaluation_cap=evaluation)
                if remaining<need:
                    state="BUDGET_BLOCKED";reason=f"Complete local group {stage} exceeds remaining allocation.";break
                for a in arms:
                    aid=a["arm_id"]
                    if aid not in caps:continue
                    resources(run)
                    folder=run/"arms"/aid;folder.mkdir()
                    base.supervise(run,aid,[str(base.TRAIN_PY),"-B",str(HERE/"train_worker_paced.py"),"--run",str(run),"--arm",aid],folder,caps[aid],deadline)
                    assert (folder/"training_acceptance.json").is_file()
                resources(run)
                folder=run/"evaluation"/f"stage{stage}";folder.mkdir(exist_ok=True)
                base.supervise(run,f"EVAL{stage}",[str(base.EVAL_PY),"-B",str(HERE/"eval_worker_split.py"),"--run",str(run),"--stage",str(stage)],folder,evaluation,deadline)
                assert load(folder/"result.json")["status"]=="COMPLETE"
                base.event(run,event="GROUP_COMPLETE",group=stage)
            else:state="LOCAL_PARTITION_COMPLETE"
        except BaseException as exc:
            reason=f"{type(exc).__name__}: {exc}";base.event(run,event="STOP",reason=reason)
        finally:
            try:
                subprocess.run([str(base.EVAL_PY),"-B",str(HERE/"analyze_results.py"),"--run",str(run)],check=True,
                    timeout=max(60,min(1800,(deadline-base.utc()).total_seconds())))
            except BaseException as exc:base.event(run,event="FINAL_ANALYSIS_ERROR",reason=str(exc))
            additional=(base.utc()-started).total_seconds();total=prior_charge+additional
            remaining=max(0,min(base.TOTAL-total,(deadline-base.utc()).total_seconds()))
            base.latest(run,state=state,reason=reason,charged_this_run_seconds=additional,prior_charged_seconds=prior_charge,
                charged_seconds=total,remaining_seconds=remaining,deadline_utc=deadline.isoformat(),remote_stage4="PENDING_IMPORT")
            base.event(run,event="FINAL",state=state,reason=reason,charged_seconds=total,remaining_seconds=remaining)
    if state!="LOCAL_PARTITION_COMPLETE":sys.exit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--handoff",type=Path,required=True)
    a=p.parse_args();main(a.run.resolve(),a.handoff.resolve())
