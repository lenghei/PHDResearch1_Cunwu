"""Frozen two-stage protocol. Calibration uses A only; B never feeds models."""
import sys,hashlib,csv,json,math,argparse,subprocess,time,os
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]; CODE=Path(__file__).parent
ML=ROOT/".venv_flamapy/Lib/site-packages"; sys.path.append(str(ML))
from sklearn.linear_model import LogisticRegression
import joblib
T=(3,5,7,10); LABELS=["FAIL","PASS","UNCERTAIN"]
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf-8")
def save(p,x):pd.DataFrame(x).to_csv(p,index=False,encoding="utf-8-sig")
def read(p):return pd.read_csv(p,keep_default_na=False)
def now():return datetime.now(timezone.utc)
def oracle(lo,hi,t,ll=0,lh=0,joint=False):
    if hi<t or (joint and ll>100):return "FAIL"
    if lo>=t and (not joint or lh<=100):return "PASS"
    return "UNCERTAIN"
def load_orig(out):
    rec=load(out/"MODEL_FREEZE.json");assert sha(out/"original_predictions_all200.csv")==rec["predictions_sha"]
    return pd.read_csv(out/"original_predictions_all200.csv")
def prepare(out,rnd):
    d=out/f"round_{rnd}_freeze";assert not d.exists();d.mkdir()
    design=load(out/"DESIGN_RECEIPT.json");assert sha(out/"ALL_200_FROZEN_DESIGN.csv")==design["selection_sha"]
    allrows=read(out/"ALL_200_FROZEN_DESIGN.csv");z=allrows[allrows.experiment==rnd];assert len(z)==100
    sat=read(out/"P_SAT_ADMISSION.csv");assert len(sat)==200 and set(sat[sat["round"]==rnd].P)==set(z.validation_P)
    save(d/"FROZEN_MATCHED_PLAN.csv",z);save(d/"EXECUTION_PAIRS_LOCAL.csv",z);save(d/"P_SAT_ADMISSION.csv",sat[sat["round"]==rnd])
    names=["FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv","P_SAT_ADMISSION.csv"]
    dump(d/"FROZEN_PROTOCOL.json",dict(status="FROZEN_PROSPECTIVE",p_count=100,planned_cells=100,images_per_cell=1610,bootstrap_draws=200,bootstrap_seed=20261207,original_threshold=10,sensitivity=[3,5,7],frozen_sha256={n:sha(d/n) for n in names},round=rnd,design_sha=design["selection_sha"]))
    p=load_orig(out);p=p[p["round"]==rnd].copy();p["version"]="ORIGINAL";p["source_model_sha256"]=load(out/"MODEL_FREEZE.json")["source_original_model_sha"]
    if rnd=="B":
        receipt=load(out/"CALIBRATION_RECEIPT.json");assert receipt["A_completed"]==100 and sha(out/"round_A_results.csv")==receipt["A_results_sha"] and sha(out/"calibrated_B_predictions.csv")==receipt["B_predictions_sha"]
        q=pd.read_csv(out/"calibrated_B_predictions.csv");p=pd.concat([p,q],ignore_index=True)
    strata=read(out/"SELECTION_STRATA.csv")[["round","P","stratum","parameter_levels","active_factors"]]
    p=p.merge(strata,on=["round","P"],validate="many_to_one");save(d/"predictions.csv",p)
    save(out/f"round_{rnd}_predictions.csv",p)
    dump(d/"PREDICTION_FREEZE.json",dict(status="FROZEN_BEFORE_GPU",round=rnd,utc=now().isoformat(),sha256=sha(d/"predictions.csv"),selection_sha256=sha(d/"FROZEN_MATCHED_PLAN.csv"),model_bundle_sha256=load(out/"MODEL_FREEZE.json")["source_original_model_sha"],classifier_bundle_sha256=load(out/"MODEL_FREEZE.json")["new_classifier_bundle_sha"],calibration_sha256=sha(out/"CALIBRATION_RECEIPT.json") if rnd=="B" else None))
    print(f"Round {rnd} frozen: {len(z)} P, {len(p)} predictions.",flush=True)
    return d
def collect(out,rnd):
    frozen=out/f"round_{rnd}_freeze";execution=out/f"round_{rnd}_execution"
    spec=load(frozen/"FROZEN_PROTOCOL.json");assert spec["planned_cells"]==100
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
    sup=load(execution/"supervisor.json");dump(out/f"round_{rnd}_acceptance.json",dict(completed=len(res),target=100,full_pass=len(res)==100 and sup["returncode"]==0 and sup["stop_reason"] is None,gpu_supervisor=sup,prediction_freeze_sha=sha(frozen/"PREDICTION_FREEZE.json"),result_sha=sha(out/f"round_{rnd}_results.csv") if res else None))
    print(f"Round {rnd}: {len(res)}/100 verified receipts; stop={sup['stop_reason']}",flush=True)
    return len(res)==100 and sup["returncode"]==0 and sup["stop_reason"] is None
def calibrate(out):
    assert load(out/"round_A_acceptance.json")["full_pass"] and not (out/"round_B_execution").exists()
    a=pd.read_csv(out/"round_A_results.csv");assert len(a)==100
    orig=load_orig(out);A=orig[orig["round"]=="A"];B=orig[orig["round"]=="B"];res=[];cal=[];models={}
    for (model,est,target),z in A.groupby(["model","estimator","target"]):
        w=B[(B.model==model)&(B.estimator==est)&(B.target==target)]
        if target=="Tiny_AP":
            m=z.merge(a[["P","tiny_map50_95_pct"]],on="P",validate="one_to_one")
            err=abs(m.prediction-m.tiny_map50_95_pct).to_numpy();rank=min(len(err),math.ceil((len(err)+1)*.90));r=float(np.sort(err)[rank-1])
            k=w.copy();k["lower90"]=np.maximum(0,k.prediction-r);k["upper90"]=np.minimum(100,k.prediction+r);k["radius90"]=r;k["version"]="A_CALIBRATED";res+=k.to_dict("records");cal.append(dict(model=model,estimator=est,target=target,method="90% split conformal on 100 complete A P; point predictor unchanged",radius90=r,n_A=100))
        else:
            for tt,gg in z.groupby("threshold"):
                bb=w[w.threshold==tt].copy();y=gg.merge(a[["P",f"{target}_{int(tt)}"]],on="P",validate="one_to_one")[f"{target}_{int(tt)}"].to_numpy()
                x=np.log(np.clip(gg[["prob_"+c for c in LABELS]].to_numpy(float),1e-6,1));xb=np.log(np.clip(bb[["prob_"+c for c in LABELS]].to_numpy(float),1e-6,1));risk=[]
                for label in LABELS:
                    yy=(y==label).astype(int);n=int(yy.sum())
                    if 0<n<len(yy):
                        fit=LogisticRegression(C=1.0,solver="lbfgs",random_state=20261208,max_iter=1000);fit.fit(x,yy);q=fit.predict_proba(xb)[:,1];models[(model,est,target,int(tt),label)]=fit
                    else:
                        q=np.full(len(bb),(n+1)/(len(yy)+2));models[(model,est,target,int(tt),label)]=float(q[0])
                    risk.append(q)
                prob=np.column_stack(risk);prob/=prob.sum(1,keepdims=True)
                for i,label in enumerate(LABELS):bb["prob_"+label]=prob[:,i]
                bb["predicted"]=np.array(LABELS)[prob.argmax(1)];bb["version"]="A_CALIBRATED";res+=bb.to_dict("records")
                cal.append(dict(model=model,estimator=est,target=target,threshold=tt,method="Fixed one-vs-rest ridge logistic probability calibration; normalize; absent labels Laplace constant",n_A=100,A_FAIL=sum(y=="FAIL"),A_PASS=sum(y=="PASS"),A_UNCERTAIN=sum(y=="UNCERTAIN")))
    joblib.dump(models,out/"A_calibrators.joblib");source_sha=sha(out/"A_calibrators.joblib")
    for r in res:r["source_model_sha256"]=source_sha
    save(out/"calibrated_B_predictions.csv",res);save(out/"calibration_diagnostics.csv",cal)
    dump(out/"CALIBRATION_RECEIPT.json",dict(status="FROZEN_AFTER_A_BEFORE_B_GPU",utc=now().isoformat(),A_completed=100,A_results_sha=sha(out/"round_A_results.csv"),original_prediction_sha=sha(out/"original_predictions_all200.csv"),calibrator_sha=source_sha,B_predictions_sha=sha(out/"calibrated_B_predictions.csv"),new_model_refit=False,B_outcomes_used=False,scope="A-only calibration; B selection previously frozen; 90% intervals under exchangeability; purposive strata differ, no guaranteed population coverage"))
    print("A-only calibration complete; B predictions frozen.",flush=True)
def pipeline(out):
    start=now();deadline=start+timedelta(hours=48);gpu_budget=86400.;spent=0.
    assert load(out/"AUDIT_ACCEPTANCE.json")["status"]=="PASS_REUSE_WITH_LIMITATIONS"
    assert len(read(out/"P_SAT_ADMISSION.csv"))==200
    dump(out/"PIPELINE_BUDGET.json",dict(started_utc=start.isoformat(),deadline_utc=deadline.isoformat(),gpu_budget_seconds=gpu_budget,max_cells=200,no_retry=True,actual_hardware="RTX 4060 Laptop",authorization="Current attached author instruction PART6: GPU <=24h within 48h; 100+100 D04; no retraining"))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1");env.pop("PYTHONPATH",None)
    for rnd in ("A","B"):
        d=prepare(out,rnd)
        cmd=[sys.executable,"-B",str(CODE/"execute_round.py"),"--frozen",str(d),"--preflight"]
        # Preflight is CPU-only; supervised worker consumes all elapsed GPU-worker wall time.
        subprocess.run(cmd,env=env,check=True)
        pre=load(d/"GPU_CPU_PREFLIGHT.json");need=float(pre["cost"]["conservative_seconds"])
        remain=gpu_budget-spent;left=(deadline-now()).total_seconds()
        if rnd=="A":assert 2*need+600<=min(remain,left),"Whole A+B conservative cost cannot fit"
        cap=min(remain,left,need*1.25+600)
        assert cap>=need and cap>0,("Complete next round cannot fit",rnd,need,remain,left)
        f=d/"AUTHORIZATION.json";dump(f,dict(status="APPROVED",scope="VM53_PROSPECTIVE_D04_100P_ROUND",budget_seconds=cap,prior_cooling_confirmation="Previous recorded checks and immediately preceding VM52 supervised 88C completion; live host safety gates retained",power_confirmation="Live AC status required",frozen_plan_sha256=sha(d/"FROZEN_MATCHED_PLAN.csv"),prediction_sha256=sha(d/"predictions.csv"),freeze_receipt_sha256=sha(d/"PREDICTION_FREEZE.json"),cell_limit=100,no_retry=True,expires_utc=min(deadline,now()+timedelta(seconds=cap+30)).isoformat(),cumulative_GPU_seconds_before=spent,total_GPU_seconds_cap=gpu_budget))
        execution=out/f"round_{rnd}_execution";cmd=[sys.executable,"-B",str(CODE/"execute_round.py"),"--frozen",str(d),"--out",str(execution),"--authorization",str(f)]
        print("Launching",rnd,"cap hours",cap/3600,"conservative hours",need/3600,flush=True)
        proc=subprocess.run(cmd,env=env,check=False,timeout=min(left,cap+180))
        if not (execution/"supervisor.json").is_file():raise RuntimeError(f"Round {rnd} stopped before worker result; no retry; returncode {proc.returncode}")
        sup=load(execution/"supervisor.json");spent+=sup["worker_wall_seconds"];assert spent<=gpu_budget
        good=collect(out,rnd);dump(out/"PIPELINE_PROGRESS.json",dict(round=rnd,full_PASS=good,GPU_seconds=spent,budget_remaining_seconds=gpu_budget-spent,deadline_utc=deadline.isoformat(),completed_utc=now().isoformat()))
        if not good:raise RuntimeError(f"Round {rnd} incomplete; no calibration, no next GPU, no retry")
        if rnd=="A":calibrate(out)
    dump(out/"GPU_CAMPAIGN_COMPLETE.json",dict(status="COMPLETE",complete_A=100,complete_B=100,GPU_seconds=spent,images=322000,new_training_epochs=0,deadline_utc=deadline.isoformat()))
    print("Both rounds accepted. CPU final analysis follows.",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--pipeline",action="store_true");p.add_argument("--prepare",choices=["A","B"]);p.add_argument("--collect",choices=["A","B"]);p.add_argument("--calibrate",action="store_true");a=p.parse_args()
    if a.pipeline:
        try:pipeline(a.out)
        except BaseException as e:
            dump(a.out/"CAMPAIGN_STOP.json",dict(status="STOP_NO_RETRY",utc=now().isoformat(),reason=repr(e)));raise
    elif a.prepare:prepare(a.out,a.prepare)
    elif a.collect:collect(a.out,a.collect)
    elif a.calibrate:calibrate(a.out)
