"""Bounded 500-cell D04 execution and receipt collection. No retry."""
import sys,os,argparse,subprocess,json
from pathlib import Path
from datetime import datetime,timedelta
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/"main/experiments/vm53_final_severity_validation"))
from rounds import read,save,dump,sha,load,now,oracle,T
def collect(out,rnd):
    frozen=out/f"round_{rnd}_freeze";execution=out/f"round_{rnd}_execution"
    spec=load(frozen/"FROZEN_PROTOCOL.json");assert spec["planned_cells"]==500
    freeze=load(frozen/"PREDICTION_FREEZE.json");assert sha(frozen/"predictions.csv")==freeze["sha256"]
    z=read(frozen/"FROZEN_MATCHED_PLAN.csv");res=[]
    for x in z.itertuples(index=False):
        d=execution/"pairs"/x.pair_id;receipt=d/"COMPLETE.json"
        if not receipt.is_file():continue
        rec=load(receipt);assert rec["status"]=="COMPLETE" and rec["images"]==1610
        for name,h in rec["sha256"].items():assert sha(d/name)==h,(d,name)
        cfg=load(d/"configuration.json");p=cfg["pair"];assert p["p_features"]==x.p_features and p["checkpoint_sha256"]==x.checkpoint_sha256 and p["p_recipe_sha256"]==x.p_recipe_sha256 and p["D"]=="D04"
        m=load(d/"metrics.json");b=load(d/"bootstrap.json");t=load(d/"timing.json");assert m["images"]==1610 and b["samples"]==200 and len(b["image_ids"])==1610
        j=dict(round=rnd,P=x.validation_P,p_features=x.p_features,D="D04",images=1610,source_pair=d.relative_to(ROOT).as_posix(),receipt_sha256=sha(receipt),checkpoint_sha256=x.checkpoint_sha256,bootstrap_index_sha256=rec["sha256"]["bootstrap_indices.npy.gz"],prediction_sha256=rec["sha256"]["predictions.jsonl.gz"],gt_sha256=rec["sha256"]["ground_truth.json"],mean_latency_ms=t["cached_pipeline_mean_ms"],latency_lo_ms=t["cached_pipeline_mean_ci95_ms"][0],latency_hi_ms=t["cached_pipeline_mean_ci95_ms"][1])
        for area in ("all","tiny","small","medium","large"):
            for key in ("map50_95","map50","ar50_95"):
                a=next(v for v in m["per_area"] if v["size"]==area);ci=next(v for v in b["metrics"] if v["size"]==area and v["metric"]==key)
                j[f"{area}_{key}_pct"]=100*a[key];j[f"{area}_{key}_low_pct"]=100*ci["ci95"][0];j[f"{area}_{key}_high_pct"]=100*ci["ci95"][1]
        for tt in T:
            for joint in [False,True]:j[f"{'JOINT' if joint else 'AP'}_{tt}"]=oracle(j["tiny_map50_95_low_pct"],j["tiny_map50_95_high_pct"],tt,j["latency_lo_ms"],j["latency_hi_ms"],joint)
        res.append(j)
    if res:save(out/f"round_{rnd}_results.csv",res)
    sup=load(execution/"supervisor.json");dump(out/f"round_{rnd}_acceptance.json",dict(completed=len(res),target=500,full_pass=len(res)==500 and sup["returncode"]==0 and sup["stop_reason"] is None,gpu_supervisor=sup,prediction_freeze_sha=sha(frozen/"PREDICTION_FREEZE.json"),result_sha=sha(out/f"round_{rnd}_results.csv") if res else None))
    print(f"Round {rnd}: {len(res)}/500 verified receipts; stop={sup['stop_reason']}",flush=True)
    return len(res)==500 and sup["returncode"]==0 and sup["stop_reason"] is None

def prepare(out):
    f=out/"round_D_freeze";f.mkdir(exist_ok=False)
    plan=read(out/"ALL_500_FROZEN_DESIGN.csv");sat=read(out/"P_SAT_ADMISSION.csv");known=read(out/"KNOWN_P_EXCLUSION.csv")
    rec=load(out/"DESIGN_RECEIPT.json");assert len(plan)==plan.p_features.nunique()==len(sat)==500 and set(plan.validation_P)==set(sat.P) and not(set(plan.p_features)&set(known.P_features))
    assert rec["selection_sha"]==sha(out/"ALL_500_FROZEN_DESIGN.csv") and rec["known_exclusion_sha"]==sha(out/"KNOWN_P_EXCLUSION.csv")
    for n in ("FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv"):save(f/n,plan)
    save(f/"P_SAT_ADMISSION.csv",sat)
    mo=load(out/"MODEL_FREEZE.json");assert mo["AP_predictions_sha"]==sha(out/"FROZEN_TINY_LARGE_AP_PREDICTIONS.csv") and mo["Tiny_oracle_predictions_sha"]==sha(out/"FROZEN_TINY_ORACLE_PREDICTIONS.csv")
    import shutil
    shutil.copy2(out/"FROZEN_TINY_LARGE_AP_PREDICTIONS.csv",f/"predictions.csv");shutil.copy2(out/"FROZEN_TINY_ORACLE_PREDICTIONS.csv",f/"Tiny_oracle_predictions.csv")
    p=pd.read_csv(f/"predictions.csv");assert len(p)==500*2*3*2*2 and p.P.nunique()==500 and set(p["size"])=={"tiny","large"}
    names=("FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv","P_SAT_ADMISSION.csv","predictions.csv","Tiny_oracle_predictions.csv")
    dump(f/"FROZEN_PROTOCOL.json",dict(status="FROZEN_PROSPECTIVE",p_count=500,planned_cells=500,images_per_cell=1610,bootstrap_draws=200,bootstrap_seed=20261207,original_threshold=10,sensitivity=[3,5,7],frozen_sha256={n:sha(f/n) for n in names},round="D",design_sha=rec["selection_sha"]))
    dump(f/"PREDICTION_FREEZE.json",dict(status="FROZEN_BEFORE_GPU",round="D",utc=now().isoformat(),sha256=sha(f/"predictions.csv"),selection_sha256=sha(f/"FROZEN_MATCHED_PLAN.csv"),tiny_oracle_sha=sha(f/"Tiny_oracle_predictions.csv"),model_bundle_sha256=mo["tiny_original_bundle_sha"],large_bundle_sha256=mo["large_bundle_sha"],A_calibrator_sha=mo["A_calibrator_sha"],no_new_outcomes=True))
    print("500 legal P + Tiny/Large frozen predictions accepted.",flush=True)
def execute(out):
    auth=load(out/"PROJECT_AUTHORIZATION.json");deadline=datetime.fromisoformat(auth["deadline_utc"])
    assert auth["status"]=="AUTHORIZATION_RECORDED" and auth["max_new_cells"]==500 and auth["GPU_budget_seconds"]==172800 and now()<deadline and auth["no_retry"]
    f=out/"round_D_freeze";e=out/"round_D_execution"
    assert not e.exists()
    env=dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1");env.pop("PYTHONPATH",None)
    subprocess.run([sys.executable,"-B",str(CODE/"execute_500.py"),"--frozen",str(f),"--preflight"],env=env,check=True)
    pre=load(f/"GPU_CPU_PREFLIGHT.json");need=pre["cost"]["conservative_seconds"];cap=min(auth["GPU_budget_seconds"],(deadline-now()).total_seconds(),need*1.20+600)
    assert cap>=need,("Complete 500-cell conservative cost not admitted",need,cap)
    a=dict(status="APPROVED",scope="VM54_500_NEW_P_D04_TINY_LARGE",budget_seconds=cap,prior_cooling_confirmation=auth["physical_confirmation"],power_confirmation="Live AC required",frozen_plan_sha256=sha(f/"FROZEN_MATCHED_PLAN.csv"),prediction_sha256=sha(f/"predictions.csv"),freeze_receipt_sha256=sha(f/"PREDICTION_FREEZE.json"),cell_limit=500,no_retry=True,expires_utc=min(deadline,now()+timedelta(seconds=cap+30)).isoformat(),source_authorization_sha256=sha(out/"PROJECT_AUTHORIZATION.json"))
    dump(f/"AUTHORIZATION.json",a);dump(out/"GPU_ADMISSION.json",dict(status="PASS",conservative_seconds=need,worker_limit_seconds=cap,authorization_seconds=auth["GPU_budget_seconds"],fixed_deadline_utc=deadline.isoformat(),storage_admission_bytes=pre["cost"]["total_storage_admission_bytes"],historical_mean_per_P_seconds=pre["cost"]["estimated_mean_seconds"]))
    print("VM54 GPU launch once: 500 P; conservative h",need/3600,"worker cap h",cap/3600,flush=True)
    p=subprocess.run([sys.executable,"-B",str(CODE/"execute_500.py"),"--frozen",str(f),"--out",str(e),"--authorization",str(f/"AUTHORIZATION.json")],env=env,check=False,timeout=cap+180)
    if not (e/"supervisor.json").exists():raise RuntimeError("No supervisor result; no auto retry")
    good=collect(out,"D");a0=load(out/"round_D_acceptance.json");spent=a0["gpu_supervisor"]["worker_wall_seconds"];assert spent<=auth["GPU_budget_seconds"]
    dump(out/"GPU_CAMPAIGN_COMPLETE.json",dict(status="COMPLETE" if good else "PARTIAL_NO_RETRY",new_cells=a0["completed"],images=a0["completed"]*1610,GPU_seconds=spent,remaining_GPU_seconds=auth["GPU_budget_seconds"]-spent,peak_C=a0["gpu_supervisor"]["peak_temp_C"],no_retry=True,deadline_utc=auth["deadline_utc"]))
    return good
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--prepare",action="store_true");p.add_argument("--execute",action="store_true");a=p.parse_args()
    try:
        if a.prepare:prepare(a.out)
        elif a.execute:execute(a.out)
    except BaseException as e:
        dump(a.out/"GPU_CAMPAIGN_STOP.json",dict(status="STOP_NO_RETRY",reason=repr(e),utc=now().isoformat()));raise
