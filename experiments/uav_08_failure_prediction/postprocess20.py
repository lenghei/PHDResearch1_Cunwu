"""Finalize the admitted validation once the supervised run has ended."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import summarize_validation as validation

ROOT=Path(__file__).resolve().parents[3]
TH=(3,5,7,10)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,items):
    if not items:return
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)));w.writeheader();w.writerows(items)
def oracle(lo,hi,latlo,lathi,t):
    return "FAIL" if hi<t or latlo>100 else "PASS" if lo>=t and lathi<=100 else "UNCERTAIN"
def ratio(n,d):return n/d if d else None
def summarize(frozen,run):
    auth=load(run/"authorization.json")
    end=datetime.fromisoformat(auth["expires_utc"]).timestamp()+180
    while not (run/"supervisor.json").is_file() and time.time()<end:
        time.sleep(10)
    supervisor=load(run/"supervisor.json") if (run/"supervisor.json").is_file() else {"stop_reason":"SUPERVISOR_RECEIPT_MISSING"}
    print("Supervisor completed",supervisor,flush=True)
    validation.main(frozen,run)
    report=load(run/"validation_summary.json")
    actual=read(run/"FINAL_20_CELL_RESULTS.csv") if (run/"FINAL_20_CELL_RESULTS.csv").exists() else []
    pred=read(run/"FROZEN_THRESHOLD_SENSITIVITY.csv")
    lookup={r["cell_id"]:r for r in actual}
    states=[]
    for r in pred:
        if r["cell_id"] not in lookup:continue
        v=lookup[r["cell_id"]];t=int(r["threshold_pct"])
        lo,hi,latlo,lathi=map(float,[v["actual_tiny_low_pct"],v["actual_tiny_high_pct"],v["latency_ci_low_ms"],v["latency_ci_high_ms"]])
        states.append(dict(**r,measured_AP_pct=v["tiny_map50_95_pct"],AP_CI_low_pct=lo,AP_CI_high_pct=hi,latency_ms=v["latency_ms"],latency_ci_low_ms=latlo,latency_ci_high_ms=lathi,
            actual_AP_only_state=validation.state(lo,hi,t),actual_device_specific_state=oracle(lo,hi,latlo,lathi,t),
            scope="MIXED_REFERENCE_VERSUS_LOCAL_DEVICE; JOINT COMPARISON DESCRIPTIVE"))
    write(run/"THRESHOLD_SENSITIVITY_RESULTS.csv",states)
    sm=[]
    for t in TH:
        k=[r for r in states if int(r["threshold_pct"])==t]
        if not k:continue
        n=len(k)
        a=[r["actual_device_specific_state"] for r in k];p=[r["predicted_state"] for r in k]
        tp=sum(x==y=="PASS" for x,y in zip(a,p));fp=sum(x=="FAIL" and y=="PASS" for x,y in zip(a,p))
        sm.append(dict(threshold=t,n=n,actual_PASS=a.count("PASS"),actual_FAIL=a.count("FAIL"),actual_UNCERTAIN=a.count("UNCERTAIN"),predicted_PASS=p.count("PASS"),correct=sum(x==y for x,y in zip(a,p)),accuracy=ratio(sum(x==y for x,y in zip(a,p)),n),false_PASS=fp,PASS_precision=ratio(tp,p.count("PASS")),PASS_recall=ratio(tp,a.count("PASS")),scope="DEVICE_SPECIFIC_COMPARISON"))
    write(run/"THRESHOLD_SENSITIVITY_SUMMARY.csv",sm)
    guided=read(run/"GUIDED_AUGMENTATION_VALIDATION.csv") if (run/"GUIDED_AUGMENTATION_VALIDATION.csv").exists() else []
    transitions=[]
    for g in guided:
        a=lookup[g["control_cell"]];b=lookup[g["guided_cell"]]
        for t in TH:
            def status(v):
                return oracle(*map(float,[v["actual_tiny_low_pct"],v["actual_tiny_high_pct"],v["latency_ci_low_ms"],v["latency_ci_high_ms"]]),t)
            x,y=status(a),status(b)
            transitions.append(dict(validation_P=g["validation_P"],recommendation=g["recommendation"],threshold=t,control_state=x,guided_state=y,control_tiny_pct=g["tiny_before_pct"],guided_tiny_pct=g["tiny_after_pct"],delta_pp=g["tiny_delta_pp"],ci_low_pp=g["tiny_ci_low_pp"],ci_high_pp=g["tiny_ci_high_pp"],shortfall_reduction_pp=max(0,t-float(g["tiny_before_pct"]))-max(0,t-float(g["tiny_after_pct"])),confirmed_single_pair_transition=x=="FAIL" and y=="PASS"))
    write(run/"GUIDED_AUGMENTATION_THRESHOLD_TRANSITIONS.csv",transitions)
    if actual:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figs=run/"figures";figs.mkdir(exist_ok=True)
        a=[r for r in actual if r["experiment"]=="A"]
        if a:
            x=np.arange(len(a));y=np.array([float(r["prediction_tiny_pct"]) for r in a]);lo=np.array([float(r["prediction_lower90_pct"]) for r in a]);hi=np.array([float(r["prediction_upper90_pct"]) for r in a])
            z=np.array([float(r["tiny_map50_95_pct"]) for r in a]);zl=np.array([float(r["actual_tiny_low_pct"]) for r in a]);zh=np.array([float(r["actual_tiny_high_pct"]) for r in a])
            fig,ax=plt.subplots(figsize=(12,5))
            ax.errorbar(x-.13,y,yerr=[y-lo,hi-y],fmt="o",capsize=3,label="Frozen prediction (90% interval)",color="#3D8B98")
            ax.errorbar(x+.13,z,yerr=[np.maximum(0,z-zl),np.maximum(0,zh-z)],fmt="o",capsize=3,label="Measured (95% image bootstrap)",color="#C27953")
            for t,k in [(7,"#777"),(10,"#aaa")]:ax.axhline(t,linestyle="--",color=k,lw=.9)
            ax.set(xticks=x,xticklabels=[r["cell_id"].replace("__","\n") for r in a],ylabel="Tiny AP50:95 (%)",title="Frozen predictions vs measured configurations")
            ax.legend();fig.tight_layout()
            for ext in ("png","pdf"):fig.savefig(figs/("prediction_validation."+ext),dpi=240)
            plt.close(fig)
        if guided:
            fig,ax=plt.subplots(figsize=(7,4.4));x=np.arange(len(guided));a=np.array([float(g["tiny_before_pct"]) for g in guided]);b=np.array([float(g["tiny_after_pct"]) for g in guided])
            ax.bar(x-.18,a,.34,label="CONTROL",color="#6488A4");ax.bar(x+.18,b,.34,label="Recommended augmentation",color="#3B9B86")
            ax.axhline(7,c="#777",ls="--");ax.set(xticks=x,xticklabels=[g["validation_P"]+"\n"+g["recommendation"] for g in guided],ylabel="Tiny AP50:95 (%)",title="Held-configuration augmentation comparison");ax.legend();fig.tight_layout()
            for ext in ("png","pdf"):fig.savefig(figs/("augmentation_validation."+ext),dpi=240)
            plt.close(fig)
    report.update(supervisor=supervisor,authorization_seconds=auth["budget_seconds"],threshold_focus_pct=7,reference_threshold_pct=10,complete_cell_limit=20)
    (run/"final_acceptance.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    # Keep per-cell receipts for the raw archive and hash all derived outputs.
    import html
    imgs="".join(f'<img src="figures/{p.name}" alt="{p.stem}" style="max-width:100%;display:block;margin:1em 0">' for p in sorted((run/"figures").glob("*.png")))
    (run/"index.html").write_text(f'<html lang="en"><meta charset="utf-8"><title>UAV08 validation</title><body style="font:16px Segoe UI,Arial;margin:2em auto;max-width:1100px"><h1>UAV08 held-configuration validation</h1><p>Measured: {report["measured_cells"]}/20 cells · {report["images"]:,} image evaluations</p><pre>{html.escape(json.dumps(report,indent=2))}</pre>{imgs}<p><a href="FINAL_20_CELL_RESULTS.csv">Actual metrics (if measured)</a> · <a href="THRESHOLD_SENSITIVITY_SUMMARY.csv">Threshold sensitivity (if measured)</a></p></body></html>',encoding="utf-8")
    files=[p for p in run.iterdir() if p.is_file() and p.name not in ("SHA256SUMS.txt","postprocess.log","postprocess_error.log")]+list((run/"figures").glob("*"))+list((run/"pairs").glob("*/COMPLETE.json"))
    (run/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(run).as_posix()}\n" for p in sorted(files)),encoding="ascii")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--execution",type=Path,required=True);a=p.parse_args();summarize(a.frozen,a.execution)
