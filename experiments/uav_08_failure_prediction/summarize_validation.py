"""Analyze completed frozen validation cells without rerunning inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BANDS=[.1,1,3,5,7,10]
AREAS=("all","tiny","small","medium","large")
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,r):
    if not r:return
    with p.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)));w.writeheader();w.writerows(r)
def state(lo,hi,t):return "PASS" if lo>=t else "FAIL" if hi<t else "UNCERTAIN"
def main(frozen,execution):
    plan=read(frozen/"FROZEN_PREDICTIONS.csv")
    assert sha(frozen/"FROZEN_PREDICTIONS.csv")==load(execution/"protocol.json")["selection_sha256"]
    observed=[];pred=[];guid=[];data={}
    for r in plan:
        cell=execution/"pairs"/r["cell_id"]
        if not (cell/"COMPLETE.json").exists():continue
        receipt=load(cell/"COMPLETE.json")
        assert receipt["status"]=="COMPLETE" and receipt["images"]==1610
        for f,h in receipt["sha256"].items():assert sha(cell/f)==h,f
        config=load(cell/"configuration.json");assert config["pair"]["checkpoint_sha256"]==r["checkpoint_sha256"] and config["pair"]["cell_id"]==r["cell_id"]
        metrics=load(cell/"metrics.json");boot=load(cell/"bootstrap.json");timing=load(cell/"timing.json")
        assert metrics["images"]==timing["images"]==len(boot["image_ids"])==1610 and boot["samples"]==200
        areas={a["size"]:a for a in metrics["per_area"]}
        lo,hi=map(lambda x:x*100,next(a["ci95"] for a in boot["metrics"] if a["metric"]=="map50_95" and a["size"]=="tiny"))
        p=100*areas["tiny"]["map50_95"];latlo,lathi=timing["cached_pipeline_mean_ci95_ms"]
        joint="FAIL" if hi<10 or latlo>100 else "PASS" if lo>=10 and lathi<=100 else "UNCERTAIN"
        x=dict(**r,**{f"{s}_{k}_pct":100*areas[s][k] for s in AREAS for k in ("map50","map50_95","ar50_95")},actual_tiny_low_pct=lo,actual_tiny_high_pct=hi,actual_tiny_band="L"+str(np.digitize(p,BANDS)),actual_AP_only_state10=state(lo,hi,10),actual_device_joint_state10=joint,reference_joint_comparability="NOT_FIXED_HARDWARE_OR_RUNTIME",latency_ms=timing["cached_pipeline_mean_ms"],latency_ci_low_ms=latlo,latency_ci_high_ms=lathi,receipt_sha256=sha(cell/"COMPLETE.json"),gt_sha256=receipt["sha256"]["ground_truth.json"],predictions_sha256=receipt["sha256"]["predictions.jsonl.gz"])
        observed.append(x);data[r["cell_id"]]=(x,boot,cell,config)
        if r["experiment"]=="A":
            v=float(r["prediction_tiny_pct"]);pred.append(dict(**x,error_pp=v-p,absolute_error_pp=abs(v-p),band_correct=r["prediction_band"]==x["actual_tiny_band"],same_device_state_correct=r["prediction_state10"]==joint,predicted_lt1=v<1,actual_lt1=p<1,interval_contains=float(r["prediction_lower90_pct"])<=p<=float(r["prediction_upper90_pct"])))
    for p in read(frozen/"FROZEN_AUGMENTATION_HYPOTHESES.csv"):
        k=p["validation_P"]
        matches=[data[r["cell_id"]] for r in plan if r["validation_P"]==k and r["experiment"]=="B" and r["cell_id"] in data]
        if len(matches)!=2:continue
        a,b=sorted(matches,key=lambda v:0 if v[0]["D"].endswith("CONTROL") else 1)
        x,ba,ca,conf_a=a;y,bb,cb,conf_b=b
        assert x["D"].endswith("CONTROL") and not y["D"].endswith("CONTROL")
        assert conf_a["gt_sha256"]==conf_b["gt_sha256"] and conf_a["cache_manifest_sha256"]==conf_b["cache_manifest_sha256"]
        import gzip
        with gzip.open(ca/"bootstrap_indices.npy.gz","rb") as f:ha=hashlib.sha256(f.read()).hexdigest()
        with gzip.open(cb/"bootstrap_indices.npy.gz","rb") as f:hb=hashlib.sha256(f.read()).hexdigest()
        assert ha==hb and ba["draws"]["image_ids"]==bb["draws"]["image_ids"] and ba["seed"]==bb["seed"]
        result={**p,"control_cell":x["cell_id"],"guided_cell":y["cell_id"],"bootstrap_indices_sha256":ha,"state_before":x["actual_device_joint_state10"],"state_after":y["actual_device_joint_state10"],"latency_before_ms":x["latency_ms"],"latency_after_ms":y["latency_ms"]}
        for s in AREAS:
            before=x[s+"_map50_95_pct"];after=y[s+"_map50_95_pct"]
            draws=(np.asarray(bb["draws"]["values"][s]["map50_95"])-np.asarray(ba["draws"]["values"][s]["map50_95"]))*100
            lo,hi=np.percentile(draws,[2.5,97.5]);result.update({f"{s}_before_pct":before,f"{s}_after_pct":after,f"{s}_delta_pp":after-before,f"{s}_ci_low_pp":lo,f"{s}_ci_high_pp":hi})
        result["tiny_shortfall_before_pp"]=max(0,10-result["tiny_before_pct"]);result["tiny_shortfall_after_pp"]=max(0,10-result["tiny_after_pct"]);result["direction_supported"]=result["tiny_ci_low_pp"]>0
        guid.append(result)
    if observed:write(execution/"FINAL_20_CELL_RESULTS.csv",observed)
    if pred:write(execution/"INDEPENDENT_PREDICTION_VALIDATION.csv",pred)
    if guid:write(execution/"GUIDED_AUGMENTATION_VALIDATION.csv",guid)
    s=dict(status="COMPLETE_LIMITED_CONFIGURATION_VALIDATION" if len(observed)==20 else "PARTIAL",measured_cells=len(observed),images=len(observed)*1610,experiment_A=len(pred),experiment_B_pairs=len(guid),scope="Previously used Test-dev images, new P only; joint state device-specific")
    if pred:
        e=np.array([r["error_pp"] for r in pred]);s.update(MAE_pp=float(np.mean(abs(e))),RMSE_pp=float(np.sqrt(np.mean(e**2))),max_error_pp=float(np.max(abs(e))),band_correct=sum(r["band_correct"] for r in pred),interval_contains=sum(r["interval_contains"] for r in pred),nearzero_correct=sum(r["predicted_lt1"]==r["actual_lt1"] for r in pred),same_device_state_correct=sum(r["same_device_state_correct"] for r in pred))
    with (execution/"validation_summary.json").open("x",encoding="utf-8") as f:json.dump(s,f,indent=2)
    print(json.dumps(s,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--execution",type=Path,required=True);a=p.parse_args();main(a.frozen,a.execution)

