"""Run one authorized arm using the accepted VM48 training worker."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from prepare import ROOT, PKG, load, digest

EXP=ROOT/"main/experiments"
POST=EXP/"experiments_test/vm37_yolo26_rq4/post_cost"
PACKAGE=PKG/"package"
sys.path[:0]=[str(ROOT/"main/code"),str(EXP/"vm48_formal_rq4"),str(POST),str(POST.parent),
              str(EXP/"experiments_test/vm36_supervisor_reproduction")]


def verify_lease(run, arm):
    lease=load(run/"leases"/(arm+".json"))
    if os.environ.get("UAVGAP_EPOCH1_TOKEN")!=lease["token"] or arm!=lease["stage"]:
        raise PermissionError("Missing authorized arm lease.")
    if datetime.now(timezone.utc)>=datetime.fromisoformat(lease["deadline_utc"]):
        raise PermissionError("Training lease expired.")
    if digest(run/"authorization.json")!=lease["authorization_sha256"]:
        raise PermissionError("Authorization changed.")
    frozen=load(run/"protocol.json")
    for path,h in frozen["source_sha256"].items():
        if digest(Path(path))!=h:raise PermissionError("Source changed: "+path)
    return lease


def train(run, arm):
    lease=verify_lease(run,arm)
    folder=run/"arms"/arm
    frozen=load(run/"protocol.json")
    contract=load(Path(frozen["plan_dir"])/"TRAINING_CONTRACTS.json")[arm]
    from common48 import v3,base
    base.runtime(folder)
    base.verify_bundle(PACKAGE)
    base.environment_check(PACKAGE)
    import torch
    from main.labels import VIS_NAMES
    from main.training_health import cpu_state,model_health,same_state
    from ultralytics.nn.tasks import DetectionModel
    from trainer48 import trainer_factory
    torch.set_num_threads(2)
    path=ROOT/contract["source_checkpoint"]
    assert digest(path)==contract["source_checkpoint_sha256"]
    record=torch.load(path,map_location="cpu",weights_only=False)
    model=(record.get("ema") or record["model"]).float()
    assert list(model.names.values())==VIS_NAMES
    model_health(model)
    rebuilt=DetectionModel(deepcopy(model.yaml),ch=3,nc=10,verbose=False)
    rebuilt.load(model,verbose=False)
    assert same_state(rebuilt,cpu_state(model))
    initial=folder/"initialization_fp32.pt"
    torch.save({"model":model,"ema":None,"train_args":record["train_args"]},initial)
    assert same_state(torch.load(initial,map_location="cpu",weights_only=False)["model"],cpu_state(model))
    population=base.resolve_data(PACKAGE,ROOT/"datasets/VisDrone",verify=True)
    assert (len(population["train"]),len(population["val"]))==(6471,548)
    protocol=base.load(PACKAGE/"formal100_protocol.json")
    protocol["epochs"]=1
    protocol["schedule_horizon_epochs"]=1
    protocol["shared_training_args"].update(contract["args"])
    plan=base.plan_arm(PACKAGE,population,protocol,contract["architecture"],contract["args"]["seed"],"CONTROL",folder)
    plan.pop("COCO_source_SHA256",None)
    plan.update(arm=arm,source_checkpoint_sha256=contract["source_checkpoint_sha256"],
         scope="DEVELOPMENT_ONLY",mode="STATIC_GAP_EPOCH1",selection="FIXED_EPOCH1_EMA",
         initialization={"path":str(initial),"sha256":digest(initial)},targeted_recipe=contract["recipe"],
         expected=contract["expected"],input_pipeline="optimized",execution_epochs=1,
         stop_after_completed_epochs=1,benchmark_only=False,protocol_name="uav07_epoch1")
    plan["args"].update(contract["args"],model=str(initial),data=str(folder/"dataset.yaml"),
                        project=str(folder),name="trainer",pretrained=True)
    assert plan["args"]["epochs"]==1 and plan["args"]["imgsz"]==1280 and plan["args"]["warmup_epochs"]==0
    base.save(folder/"protocol.json",plan)
    base.save(folder/"WORKER_LEASE.json",{"deadline_UTC":lease["deadline_utc"]})
    # Leave enough memory for the actual train initialization.
    del model,record,rebuilt
    with patch.object(v3,"check_worker",lambda _:(plan,PACKAGE)),patch.object(v3,"trainer_factory",trainer_factory):
        status=v3.training_worker(folder)
    if status!="TRAINING_COMPLETED":
        raise RuntimeError("Training worker did not complete: "+status)
    rec=base.load(folder/"training_acceptance.json")
    assert rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471
    assert rec["optimizer_updates"]==contract["expected"]["updates"]==rec["EMA_updates"]
    ck=Path(rec["selected_checkpoint"]["path"])
    assert ck.parent==folder/"weights" and ck.name=="epoch0001_fp32.pt" and digest(ck)==rec["selected_checkpoint"]["sha256"]
    print(f"Accepted {arm}: fixed epoch1 EMA {ck}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--arm",required=True)
    a=p.parse_args();train(a.run.resolve(),a.arm)
