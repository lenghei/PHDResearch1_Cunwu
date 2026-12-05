"""One authorized thermal recovery attempt using the original deadline."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

import campaign as base
from prepare import load,digest,verify,read
from thermal_pacing import POLICY

HERE=Path(__file__).resolve().parent
PARENT=base.RUNS/"uav_07_static_gap_targeted_retraining/epoch1_execution_20261205T053621Z_30946566"


def main(run):
    assert not run.exists() and run.parent==PARENT.parent
    verify(PARENT);verify(base.PLAN)
    prior_auth=load(PARENT/"authorization.json");prior=load(PARENT/"status.json")
    assert prior["state"]=="FAILED" and "TEMPERATURE_HARD_STOP" in prior["reason"]
    assert prior_auth["budget_seconds"]==base.TOTAL and prior_auth["expires_utc"]==prior["deadline_utc"]
    assert not list(PARENT.glob("arms/*/training_acceptance.json"))
    assert not list(PARENT.glob("evaluation/stage*/pairs/*/COMPLETE.json"))
    deadline=datetime.fromisoformat(prior_auth["expires_utc"])
    prior_charge=float(prior["charged_seconds"])
    assert base.utc()<deadline and prior_charge>0
    for other in PARENT.parent.glob("*/authorization.json"):
        if other.parent==PARENT:continue
        assert load(other).get("parent_RunID")!=PARENT.name,"The one recovery authorization has already been used."
    arms=read(base.PLAN/"TRAINING_MANIFEST.csv");evals=read(base.PLAN/"EVALUATION_MANIFEST.csv")
    assert len(arms)==17 and len(evals)==189
    original=load(PARENT/"protocol.json")
    for path,sha in original["source_sha256"].items():
        assert digest(Path(path))==sha,"Frozen source changed: "+path
    with base.core.gpu_lock(run):
        run.mkdir(parents=True)
        (run/"arms").mkdir();(run/"leases").mkdir();(run/"evaluation").mkdir()
        hw=base.resources(run)
        base.core.require(hw["temp_C"]<=65,"Recovery requires a cooled idle GPU.")
        start=base.utc()
        original_remaining=min(base.TOTAL-prior_charge,(deadline-start).total_seconds())
        auth={**prior_auth,"author_source":"2026-12-05: user requested continuation and explicitly confirmed fresh physical cooling/power checks and one restart.",
            "parent_RunID":PARENT.name,"parent_authorization_sha256":digest(PARENT/"authorization.json"),
            "parent_stop_status_sha256":digest(PARENT/"status.json"),"original_started_utc":prior_auth["started_utc"],
            "recovery_started_utc":start.isoformat(),"prior_charged_seconds":prior_charge,
            "available_at_recovery_seconds":original_remaining,"budget_reset":False,"retry_number":1,
            "cooling_reconfirmed":True,"power_reconfirmed":True,"recovery_hardware":hw}
        base.core.write(run/"authorization.json",auth)
        source={**original["source_sha256"],**{str(HERE/n):digest(HERE/n) for n in
            ("campaign_paced.py","thermal_pacing.py","train_worker_paced.py")}}
        base.core.write(run/"protocol.json",{**original,"source_sha256":source,"parent_RunID":PARENT.name,
            "thermal_pacing_policy":POLICY,"pacing_scope":"Host wait after train/validation batch; no scientific parameter or input changed.",
            "restart_from_original":True,"same_original_deadline_utc":deadline.isoformat(),"no_retry":True})
        base.event(run,event="RECOVERY_ADMITTED",deadline=deadline.isoformat(),prior_charged_seconds=prior_charge,
            available_seconds=original_remaining,hardware=hw)
        state="FAILED";why=None
        try:
            for s in base.STAGES:
                caps,evaluation=base.stage_bounds(run,s,arms,evals)
                # First group requires conservative room for cooling waits; future caps use actual paced timings.
                if s==3:
                    caps={k:(max(v,5400) if k in ("A01","A12") else max(v,10800)) for k,v in caps.items()}
                if s==5:
                    caps={k:max(v,7200) for k,v in caps.items()}
                need=sum(caps.values())+evaluation+base.RESERVE
                remaining=min(base.TOTAL-prior_charge-(base.utc()-start).total_seconds(),(deadline-base.utc()).total_seconds())
                base.event(run,event="GROUP_ADMISSION",group=s,required_seconds=need,remaining_seconds=remaining,
                    arm_caps=caps,evaluation_cap=evaluation)
                if remaining<need:
                    state="BUDGET_BLOCKED";why=f"Complete paced group {s} does not fit the original allocation";break
                for a in arms:
                    aid=a["arm_id"]
                    if aid not in caps:continue
                    base.resources(run)
                    folder=run/"arms"/aid;folder.mkdir()
                    args=[str(base.TRAIN_PY),"-B",str(HERE/"train_worker_paced.py"),"--run",str(run),"--arm",aid]
                    base.supervise(run,aid,args,folder,caps[aid],deadline)
                    base.core.require((folder/"training_acceptance.json").is_file(),"Missing complete training receipt.")
                base.resources(run)
                folder=run/"evaluation"/f"stage{s}";folder.mkdir()
                args=[str(base.EVAL_PY),"-B",str(HERE/"eval_worker.py"),"--run",str(run),"--stage",str(s)]
                base.supervise(run,f"EVAL{s}",args,folder,evaluation,deadline)
                base.core.require(load(folder/"result.json")["status"]=="COMPLETE","Incomplete evaluation group.")
                base.event(run,event="GROUP_COMPLETE",group=s)
            else:state="COMPLETE"
        except BaseException as exc:
            why=f"{type(exc).__name__}: {exc}"
            base.event(run,event="STOP",reason=why)
        finally:
            try:
                subprocess.run([str(base.EVAL_PY),"-B",str(HERE/"analyze_results.py"),"--run",str(run)],check=True,
                    timeout=max(60,min(1800,(deadline-base.utc()).total_seconds())))
            except BaseException as exc:
                base.event(run,event="FINAL_ANALYSIS_ERROR",reason=str(exc))
            additional=(base.utc()-start).total_seconds();total=prior_charge+additional
            remaining=max(0,min(base.TOTAL-total,(deadline-base.utc()).total_seconds()))
            base.latest(run,state=state,reason=why,charged_this_run_seconds=additional,prior_charged_seconds=prior_charge,
                charged_seconds=total,remaining_seconds=remaining,deadline_utc=deadline.isoformat())
            base.event(run,event="FINAL",state=state,reason=why,charged_seconds=total,remaining_seconds=remaining)
    if state!="COMPLETE":sys.exit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--confirmed-thermal-recovery",action="store_true")
    a=p.parse_args()
    if not a.confirmed_thermal_recovery:raise PermissionError("Fresh physical clearance and explicit retry authorization required.")
    main(a.run.resolve())
