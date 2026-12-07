"""Recompute paired augmentation effects from retained metric/bootstrap files (CPU only)."""
import argparse,csv,gzip,hashlib,json,sys
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/experiments/uav_08_failure_prediction"))
from predict import read,write,sha,dump
MERGE=ROOT/"datasets/local_runs/uav_07_static_gap_targeted_retraining/epoch1_combined_20261206"
AN=MERGE/"analysis/20261206T063138821305Z"
OLD=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
AREAS=("all","tiny","small","medium","large")
TH=(3,5,7,10)
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def state(lo,hi,ll,lh,t):
    if hi<t or ll>100:return "FAIL"
    return "PASS" if lo>=t and lh<=100 else "UNCERTAIN"
@lru_cache(maxsize=None)
def cell(path):
    p=Path(path);rec=load(p/"COMPLETE.json");assert rec["status"]=="COMPLETE" and rec["images"]==1610
    for n in ("metrics.json","bootstrap.json","timing.json","image_manifest.jsonl","configuration.json","bootstrap_indices.npy.gz"):
        assert sha(p/n)==rec["sha256"][n],p/n
    m,b,t,c=(load(p/f"{n}.json") for n in ("metrics","bootstrap","timing","configuration"))
    assert len(b["image_ids"])==m["images"]==t["images"]==1610 and b["samples"]==200
    pixels=tuple((r["image_id"],r["pixel_sha256"]) for r in map(json.loads,(p/"image_manifest.jsonl").read_text(encoding="utf-8-sig").splitlines()))
    with gzip.open(p/"bootstrap_indices.npy.gz","rb") as f:indices=hashlib.sha256(f.read()).hexdigest()
    ci=next(x["ci95"] for x in b["metrics"] if x["metric"]=="map50_95" and x["size"]=="tiny")
    return dict(areas={x["size"]:x for x in m["per_area"]},boot=b,indices=indices,gt=rec["sha256"]["ground_truth.json"],pixels=pixels,ci=[100*v for v in ci],latency=t["cached_pipeline_mean_ci95_ms"],receipt=sha(p/"COMPLETE.json"),config=c)
def comparison(a,b,area,k):
    assert a["gt"]==b["gt"] and a["pixels"]==b["pixels"]
    x=100*a["areas"][area][k];y=100*b["areas"][area][k]
    if a["indices"]!=b["indices"] or a["boot"]["image_ids"]!=b["boot"]["image_ids"]:return x,y,y-x,None,None
    aa=np.asarray(a["boot"]["draws"]["values"][area][k]);bb=np.asarray(b["boot"]["draws"]["values"][area][k])
    good=np.isfinite(aa)&np.isfinite(bb)
    if not good.any():return x,y,y-x,None,None
    lo,hi=np.quantile(100*(bb-aa)[good],[.025,.975])
    return x,y,y-x,float(lo),float(hi)
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    source=read(AN/"EPOCH01_RESULTS_WITH_DEVICE.csv");idx={(r["P"],r["arm_id"]):r for r in source}
    control={(r["P"],r["D"],r["seed"]):r for r in source if r["strategy"]=="CONTROL"}
    orig={(r["P"],r["D"]):r for r in source if r["strategy"]=="ORIGINAL"}
    prior=read(AN/"PAIRED_AP_COMPARISONS.csv");rows=[];trans=[];seen=set()
    for r in prior:
        v=idx[r["P"],r["arm_id"]];u=control[r["P"],r["D"],r["seed"]] if r["comparison"]=="CONTROL_TO_GUIDED" else orig[r["P"],r["D"]]
        a,b=cell(u["source_path"]),cell(v["source_path"])
        assert a["receipt"]==u["receipt_sha256"] and b["receipt"]==v["receipt_sha256"]
        x,y,delta,lo,hi=comparison(a,b,r["area"],r["metric"])
        assert abs(x-float(r["before_pct"]))<1e-7 and abs(y-float(r["after_pct"]))<1e-7 and abs(delta-float(r["delta_pp"]))<1e-7
        if lo is not None:
            assert abs(lo-float(r["ci_low_pp"]))<1e-7 and abs(hi-float(r["ci_high_pp"]))<1e-7
        rows.append(dict(**{k:r[k] for k in ("P","D","seed","arm_id","strategy","comparison","area","metric")},before_pct=x,after_pct=y,delta_pp=delta,ci_low_pp=lo,ci_high_pp=hi,benefit="POSITIVE" if lo is not None and lo>0 else "NEGATIVE" if hi is not None and hi<0 else "UNCERTAIN" if lo is not None else "NO_MATCHED_INTERVAL",control_receipt_sha=a["receipt"],guided_receipt_sha=b["receipt"],bootstrap_indices_sha256=a["indices"] if lo is not None else "",scope="MATCHED_HISTORICAL_SAME_IMAGES_NO_NEW_TRAINING"))
        key=(r["P"],r["arm_id"],r["comparison"])
        if key not in seen:
            seen.add(key)
            for t in TH:
                x=100*a["areas"]["tiny"]["map50_95"];y=100*b["areas"]["tiny"]["map50_95"]
                s=state(*a["ci"],*a["latency"],t);z=state(*b["ci"],*b["latency"],t)
                trans.append(dict(P=r["P"],D=r["D"],seed=r["seed"],arm_id=r["arm_id"],strategy=r["strategy"],comparison=r["comparison"],threshold=t,before=s,after=z,shortfall_before_pp=max(0,t-x),shortfall_after_pp=max(0,t-y),shortfall_reduction_pp=max(0,t-x)-max(0,t-y),confirmed_pair_transition=s=="FAIL" and z=="PASS",scope="DEVICE_SPECIFIC_HISTORICAL_TIMING"))
    write(out/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv",rows);write(out/"FINAL_AUGMENTATION_TRANSITIONS.csv",trans)
    # Same historical two independent-configuration matched pairs; rederive each draw.
    guide=read(OLD/"GUIDED_AUGMENTATION_VALIDATION.csv");rr=[]
    for g in guide:
        a=cell(str(OLD/"pairs"/g["control_cell"]));b=cell(str(OLD/"pairs"/g["guided_cell"]))
        for area in AREAS:
            x,y,d,lo,hi=comparison(a,b,area,"map50_95")
            assert all(abs(v-float(g[area+"_"+k]))<1e-7 for v,k in [(x,"before_pct"),(y,"after_pct"),(d,"delta_pp"),(lo,"ci_low_pp"),(hi,"ci_high_pp")])
            for t in TH:
                r=dict(P=g["validation_P"],strategy=g["recommendation"],area=area,threshold=t,before_pct=x,after_pct=y,delta_pp=d,ci_low_pp=lo,ci_high_pp=hi,control_receipt_sha=a["receipt"],guided_receipt_sha=b["receipt"],paired_indices_sha256=a["indices"])
                if area=="tiny":r.update(before_state=state(*a["ci"],*a["latency"],t),after_state=state(*b["ci"],*b["latency"],t),shortfall_reduction_pp=max(0,t-x)-max(0,t-y))
                rr.append(r)
    write(out/"FINAL_UNKNOWN_P_AUGMENTATION.csv",rr)
    normal=[r for r in rows if r["P"]=="PSET101" and r["metric"]=="map50_95"]
    write(out/"FINAL_NORMAL_COST.csv",normal)
    dump(out/"AUGMENTATION_CPU_ACCEPTANCE.json",dict(status="PAIRED_DRAWS_RECOMPUTED",comparison_metric_rows=len(rows),strategy_pair_rows=len(seen),historical_measured_index_rows=len(source),unknown_p_matched_pairs=len(guide),normal_metric_rows=len(normal),source_sha={n:sha(AN/n) for n in ("EPOCH01_RESULTS_WITH_DEVICE.csv","PAIRED_AP_COMPARISONS.csv")},limitations="Fixed one-epoch exploratory arms; same previously used Test-dev images; no new training; mixed timing. Pair PASS transition is not full P gap closure."))
    print("Recomputed",len(rows),"metric rows,",len(rr),"unknown P metric-threshold rows",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
