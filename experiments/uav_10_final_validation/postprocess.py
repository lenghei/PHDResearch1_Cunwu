"""Summarize only accepted, measured UAV-10 cells and the original frozen UAV-08 cohort."""
import argparse,csv,gzip,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/experiments/uav_08_failure_prediction"))
from predict import classification,regression,risk,read,write,dump,sha,TH,LABELS,BANDS
OLD=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
CPU=ROOT/"datasets/local_runs/uav_08_failure_prediction/final_prediction_20261206"
D4=("D04","D09","D11","D19")
AREAS=("all","tiny","small","medium","large")
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def state(lo,hi,t,latlo=None,lathi=None):
    if hi<t or latlo is not None and latlo>100:return "FAIL"
    if lo>=t and (lathi is None or lathi<=100):return "PASS"
    return "UNCERTAIN"
def region(states,expected):
    if len(states)!=expected:return "INCOMPLETE"
    if "PASS" in states:return "COVERED"
    return "GAP" if all(s=="FAIL" for s in states) else "UNCERTAIN"
def parse_cell(cell,r,execution):
    receipt=load(cell/"COMPLETE.json")
    assert receipt["status"]=="COMPLETE" and receipt["images"]==1610 and len(receipt["sha256"])==8
    for name,h in receipt["sha256"].items():assert sha(cell/name)==h,name
    c=load(cell/"configuration.json")
    for key in ("cell_id","p_id","p_recipe_sha256","D","checkpoint_sha256","d_features","annotation_mode","render_seed","dataset_sha256","test_dev_members_sha256"):
        if key in r:assert str(c["pair"][key])==str(r[key]),key
    m,b,t=(load(cell/f"{name}.json") for name in ("metrics","bootstrap","timing"))
    assert m["images"]==t["images"]==len(b["image_ids"])==1610 and b["samples"]==200
    area={a["size"]:a for a in m["per_area"]};assert set(AREAS)<=set(area)
    lo,hi=(100*v for v in next(a["ci95"] for a in b["metrics"] if a["metric"]=="map50_95" and a["size"]=="tiny"))
    latlo,lathi=t["cached_pipeline_mean_ci95_ms"]
    rr={**r,"images":1610,**{f"{s}_{k}_pct":100*area[s][k] for s in AREAS for k in ("map50","map50_95","ar50_95")},"actual_tiny_low_pct":lo,"actual_tiny_high_pct":hi,"latency_ms":t["cached_pipeline_mean_ms"],"latency_ci_low_ms":latlo,"latency_ci_high_ms":lathi,"actual_tiny_band":"L"+str(np.digitize(100*area["tiny"]["map50_95"],BANDS)),"receipt_sha256":sha(cell/"COMPLETE.json"),"predictions_sha256":receipt["sha256"]["predictions.jsonl.gz"],"gt_sha256":receipt["sha256"]["ground_truth.json"],"bootstrap_indices_sha256":receipt["sha256"]["bootstrap_indices.npy.gz"],"cache_manifest_sha256":c["cache_manifest_sha256"],"run_id":execution.name,"gpu_uuid":c.get("gpu_uuid",""),"reference_joint_scope":"DEVICE_SPECIFIC; reference model trained on mixed hardware/cache"}
    rr.update({f"actual_AP_only_state{t}":state(lo,hi,t) for t in TH})
    rr.update({f"actual_device_joint_state{t}":state(lo,hi,t,latlo,lathi) for t in TH})
    rr["error_pp"]=float(rr["prediction_tiny_pct"])-rr["tiny_map50_95_pct"]
    rr["interval_contains"]=float(rr["prediction_lower90_pct"])<=rr["tiny_map50_95_pct"]<=float(rr["prediction_upper90_pct"])
    return rr

def historical(frozen):
    old=read(frozen/"UAV08_ORIGINAL_PREDICTION_RESULTS.csv")
    oldth={(r["cell_id"],int(r["threshold_pct"])):r for r in read(frozen/"UAV08_ORIGINAL_THRESHOLD_RESULTS.csv")}
    manifest={r["validation_P"]:r for r in read(CPU/"FROZEN_UNSEEN_P_MANIFEST.csv")}
    assert len(old)==16 and len(oldth)==64
    for r in old:
        r["batch"]="UAV08";r["stratum"]=manifest[r["validation_P"]]["stratum"]
        for t in TH:
            o=oldth[r["cell_id"],t]
            r[f"prediction_state{t}"]=o["predicted_state"]
            r[f"actual_AP_only_state{t}"]=o["actual_AP_only_state"]
            r[f"actual_device_joint_state{t}"]=o["actual_device_specific_state"]
    return old

def group_summary(rr,key):
    if not rr:return [],[],[]
    a=np.array([float(r["tiny_map50_95_pct"]) for r in rr]);z=np.array([float(r["prediction_tiny_pct"]) for r in rr])
    lo=np.array([float(r["prediction_lower90_pct"]) for r in rr]);hi=np.array([float(r["prediction_upper90_pct"]) for r in rr])
    ans=dict(cohort=key,**regression(a,z,lo,hi),P=len({r["validation_P"] for r in rr}))
    ans["near0_1_correct"]=int(((a<.1)==(z<.1)).sum());ans["near1_correct"]=int(((a<1)==(z<1)).sum())
    ids=np.array([r["validation_P"] for r in rr]);groups=np.unique(ids)
    rng=np.random.default_rng(20261208)
    samples=[np.concatenate([np.flatnonzero(ids==j) for j in rng.choice(groups,size=len(groups),replace=True)]) for _ in range(2000)]
    vals=[np.mean(abs(a[i]-z[i])) for i in samples]
    ans["MAE_group_bootstrap_low_pp"],ans["MAE_group_bootstrap_high_pp"]=np.quantile(vals,[.025,.975]).tolist()
    results=[];conf=[]
    for t in TH:
        p=np.array([LABELS.index(r[f"prediction_state{t}"]) for r in rr])
        for which in ("AP_only","device_joint"):
            y=np.array([LABELS.index(r[f"actual_{which}_state{t}"]) for r in rr])
            d=classification(y,p,(0,1,2));dv=[np.mean(y[i]==p[i]) for i in samples]
            results.append(dict(cohort=key,threshold=t,actual_scope=which,prediction_scope="FROZEN_JOINT_CLASSIFIER",P=len(groups),group_CI_low=float(np.quantile(dv,.025)),group_CI_high=float(np.quantile(dv,.975)),**d))
            for j,s in enumerate(LABELS):
                for k,v in enumerate(LABELS):conf.append(dict(cohort=key,threshold=t,actual_scope=which,actual=s,predicted=v,count=int(((y==j)&(p==k)).sum())))
        y=(a>=t).astype(int);pred=(z>=t).astype(int)
        d=classification(y,pred,(0,1));dv=[np.mean(y[i]==pred[i]) for i in samples]
        results.append(dict(cohort=key,threshold=t,actual_scope="AP_POINT",prediction_scope="AP_POINT_THRESHOLD",P=len(groups),group_CI_low=float(np.quantile(dv,.025)),group_CI_high=float(np.quantile(dv,.975)),**d))
        for j in (0,1):
            for k in (0,1):conf.append(dict(cohort=key,threshold=t,actual_scope="AP_POINT",actual=LABELS[j],predicted=LABELS[k],count=int(((y==j)&(pred==k)).sum())))
    risks=[dict(cohort=key,threshold_pct=t,**risk(a,z,t)) for t in (.1,1)]
    return [ans],results,conf,risks

def main(frozen,execution,out):
    out.mkdir(parents=True,exist_ok=True)
    plan=read(frozen/"FROZEN_PREDICTIONS.csv");assert len(plan)==60
    assert sha(frozen/"FROZEN_PREDICTIONS.csv")==load(frozen/"FROZEN_PROTOCOL.json")["frozen_sha256"]["FROZEN_PREDICTIONS.csv"]
    if (execution/"protocol.json").is_file():assert load(execution/"protocol.json")["selection_sha256"]==sha(frozen/"FROZEN_PREDICTIONS.csv")
    obs=[]
    for r in plan:
        cell=execution/"pairs"/r["cell_id"]
        if (cell/"COMPLETE.json").is_file():obs.append(parse_cell(cell,r,execution))
    assert len(obs)<=60 and len({r["cell_id"] for r in obs})==len(obs)
    if obs:write(out/("FINAL_60_CELL_RESULTS.csv" if len(obs)==60 else "PARTIAL_CELL_RESULTS.csv"),obs)
    old=historical(frozen)
    new=[{**r,"batch":"UAV10"} for r in obs if r["experiment"]=="A"]
    combined=old+new
    assert len(combined)<=40
    if len(combined)==40:write(out/"COMBINED_40_CELL_PREDICTION_RESULTS.csv",combined)
    elif new:write(out/"COMBINED_AVAILABLE_PREDICTION_RESULTS.csv",combined)
    errors=[];cohorts={"UAV08_original":old}
    if new:cohorts.update(UAV10_new=new,combined_available=combined)
    for tag,rr in (("UAV08",old),("UAV10",new)):
        for s in ("UNIFORM_RANDOM","TARGETED"):
            sub=[r for r in rr if ("UNIFORM" in r["stratum"])==(s=="UNIFORM_RANDOM")]
            if sub:cohorts[tag+"_"+s]=sub
    sums=[];threshold=[];conf=[];risks=[]
    for name,rr in cohorts.items():
        a,b,c,d=group_summary(rr,name);sums+=a;threshold+=b;conf+=c;risks+=d
    write(out/"PREDICTION_METRICS.csv",sums);write(out/"THRESHOLD_CONFUSIONS_SUMMARY.csv",threshold);write(out/"CONFUSION_MATRICES.csv",conf);write(out/"NEAR_ZERO_PREDICTION.csv",risks)
    for r in combined:
        predicted=float(r["prediction_tiny_pct"]);measured=float(r["tiny_map50_95_pct"])
        reasons=[]
        if r["prediction_band"]!=r["actual_tiny_band"]:reasons.append("BAND")
        if not float(r["prediction_lower90_pct"])<=measured<=float(r["prediction_upper90_pct"]):reasons.append("INTERVAL")
        for t in TH:
            if r[f"prediction_state{t}"]!=r[f"actual_device_joint_state{t}"]:reasons.append(f"JOINT_{t}")
        if reasons:errors.append(dict(batch=r["batch"],P=r["validation_P"],D=r["D"],features=r["p_features"],predicted_tiny_pct=predicted,actual_tiny_pct=measured,error_pp=predicted-measured,error_types="|".join(reasons),prediction_rule=r["candidate_rule"],source=["UAV10","UAV08"][r["batch"]=="UAV08"]))
    if errors:write(out/"FINAL_PREDICTION_ERRORS.csv",errors)
    full=[];pruning=[];regret=[]
    for P in sorted({r["validation_P"] for r in combined}):
        rows=[r for r in combined if r["validation_P"]==P]
        if len(rows)==2:
            predicted=max(rows,key=lambda r:float(r["prediction_tiny_pct"]));actual=max(rows,key=lambda r:float(r["tiny_map50_95_pct"]))
            regret.append(dict(batch=rows[0]["batch"],scope="D04_D19",P=P,predicted_best_D=predicted["D"],actual_best_D=actual["D"],actual_best_tiny_pct=actual["tiny_map50_95_pct"],recommended_D_actual_tiny_pct=predicted["tiny_map50_95_pct"],regret_pp=float(actual["tiny_map50_95_pct"])-float(predicted["tiny_map50_95_pct"])))
    cases=sorted({r["validation_P"] for r in plan if r["complete20_case"]=="True"})
    for P in cases:
        planned=[r for r in plan if r["validation_P"]==P];rows=[r for r in obs if r["validation_P"]==P];assert len(planned)==20
        if len(rows)!=20:continue
        assert len({r["cache_manifest_sha256"] for r in rows})==len({r["gt_sha256"] for r in rows})==len({r["gpu_uuid"] for r in rows})==1
        a=max(rows,key=lambda r:float(r["tiny_map50_95_pct"]));p=max(rows,key=lambda r:float(r["prediction_tiny_pct"]))
        for t in TH:
            for kind in ("AP_only","device_joint"):
                actual=region([r[f"actual_{kind}_state{t}"] for r in rows],20);pred=region([r[f"prediction_state{t}"] for r in planned],20)
                state4=region([r[f"actual_{kind}_state{t}"] for r in rows if r["D"] in D4],4)
                full.append(dict(P=P,threshold=t,actual_scope=kind,predicted_state=pred,actual_20D_state=actual,predicted_best_D=p["D"],actual_best_D=a["D"],actual_best_tiny_pct=a["tiny_map50_95_pct"],recommended_actual_tiny_pct=p["tiny_map50_95_pct"],regret_pp=float(a["tiny_map50_95_pct"])-float(p["tiny_map50_95_pct"]),measured_D=20,scope="TWO_CASES_NOT_PREVALENCE"))
                pruning.append(dict(P=P,threshold=t,scope=kind,actual_4D_state=state4,actual_20D_state=actual,missed_covered=state4!="COVERED" and actual=="COVERED",omitted_passing_D="|".join(r["D"] for r in rows if r["D"] not in D4 and r[f"actual_{kind}_state{t}"]=="PASS")))
    if regret:write(out/"DETECTOR_RECOMMENDATION_REGRET.csv",regret)
    if full:write(out/"FULL20D_GAP_VALIDATION.csv",full);write(out/"PRUNING_INDEPENDENT_CHECK.csv",pruning)
    summary=dict(status="COMPLETE_LIMITED_CONFIGURATION_HOLDOUT" if len(obs)==60 else "PARTIAL" if obs else "GPU_NOT_MEASURED",new_measured_cells=len(obs),new_A=len(new),new_B=len(obs)-len(new),actual_image_evaluations=len(obs)*1610,combined_dual_D=len(combined),full20_cases_completed=len({r["P"] for r in full}),scope="CONFIGURATION-HOLDOUT ONLY; SAME TEST-DEV IMAGES; historical mixed reference latency",supervisor=load(execution/"supervisor.json") if (execution/"supervisor.json").is_file() else None)
    dump(out/"execution_summary.json",summary);print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--execution",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.frozen,a.execution,a.out)

