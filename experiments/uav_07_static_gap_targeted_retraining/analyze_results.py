"""Regenerate matched comparisons from sealed evaluation receipts."""
import argparse
import csv
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean,stdev
import sys
from datetime import datetime,timezone
import numpy as np

from prepare import ROOT,MATRIX,read,load,write,save,digest,AREAS
from eval_worker import core,baseline_source,pixels_from

TH=(3,5,7,10)


def state(ci,latency,t):
    low,high=ci
    ll,lh=latency
    if high<t/100 or ll>100:return "FAIL"
    return "PASS" if low>=t/100 and lh<=100 else "UNCERTAIN"


def p_state(states,expected):
    if "PASS" in states:return "COVERED"
    if len(states)<expected:return "INCOMPLETE"
    return "GAP" if all(x=="FAIL" for x in states) else "UNCERTAIN"


def cell(path,aid,p,d,seed,strategy):
    conf=load(path/"configuration.json")
    core.verify_pair(path,conf)
    m,b,t=(load(path/f"{name}.json") for name in ("metrics","bootstrap","timing"))
    assert m["images"]==t["images"]==len(b["image_ids"])==1610 and b["samples"]==200
    values={a["size"]:a for a in m["per_area"]}
    tiny=next(z["ci95"] for z in b["metrics"] if z["size"]=="tiny" and z["metric"]=="map50_95")
    latency=t["cached_pipeline_mean_ci95_ms"]
    row=dict(arm_id=aid,P=p,D=d,seed=seed,strategy=strategy,images=1610,
        source_path=str(path),receipt_sha256=digest(path/"COMPLETE.json"),
        checkpoint_sha256=(conf.get("pair",{}).get("checkpoint_sha256") or ""),
        gt_sha256=digest(path/"ground_truth.json"),boot_indices_sha256=digest(path/"bootstrap_indices.npy.gz"),
        latency_ms=t["cached_pipeline_mean_ms"],latency_low_ms=latency[0],latency_high_ms=latency[1],
        peak_allocated_bytes=t.get("peak_allocated_bytes","NA"),peak_reserved_bytes=t.get("peak_reserved_bytes","NA"),
        cache=conf.get("cache","HISTORICAL_CACHE"),tiny_ci_low_pct=100*tiny[0],tiny_ci_high_pct=100*tiny[1])
    for a in AREAS:
        for k in ("map50","map50_95","ar50_95"):
            row[f"{a}_{k}_pct"]=100*values[a][k]
    for threshold in TH:row[f"state_{threshold}"]=state(tiny,latency,threshold)
    return row,b


def paired(a,b,key):
    ap,ab=a;bp,bb=b
    path,other=Path(ap["source_path"]),Path(bp["source_path"])
    assert ap["gt_sha256"]==bp["gt_sha256"]
    assert pixels_from(path/"image_manifest.jsonl")==pixels_from(other/"image_manifest.jsonl")
    if ab["image_ids"]!=bb["image_ids"]:return None
    with gzip.open(path/"bootstrap_indices.npy.gz","rb") as f:x=np.load(f,allow_pickle=False)
    with gzip.open(other/"bootstrap_indices.npy.gz","rb") as f:y=np.load(f,allow_pickle=False)
    if not np.array_equal(x,y):return None
    area,metric=key
    aa=np.asarray(ab["draws"]["values"][area][metric],dtype=float)
    ba=np.asarray(bb["draws"]["values"][area][metric],dtype=float)
    good=np.isfinite(aa)&np.isfinite(ba)
    if not good.any():return None
    return (100*np.quantile((ba-aa)[good],[.025,.975])).tolist()


def main(run):
    plan=Path(load(run/"protocol.json")["plan_dir"])
    arms=read(plan/"TRAINING_MANIFEST.csv");pm=read(plan/"P_MANIFEST.csv")
    prospective=read(plan/"EVALUATION_MANIFEST.csv")
    out=run/"analysis"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    status=[];cost=[];checks=[];triggers=[]
    for a in arms:
        aid=a["arm_id"];folder=run/"arms"/aid
        recpath=folder/"training_acceptance.json";supfile=folder/"supervisor.json"
        rec=load(recpath) if recpath.is_file() else None
        sup=load(supfile) if supfile.is_file() else {}
        valid=False
        if rec:
            path=Path(rec["selected_checkpoint"]["path"])
            valid=rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471 and rec["optimizer_updates"]==rec["EMA_updates"]==101 and digest(path)==rec["selected_checkpoint"]["sha256"] and sup.get("returncode")==0 and sup.get("stop_reason") is None
            if valid:checks.append(dict(arm_id=aid,checkpoint=str(path),sha256=digest(path),epoch=1,seed=a["seed"]))
        status.append(dict(arm_id=aid,model=a["model"],seed=a["seed"],strategy=a["strategy"],
            status="ACCEPTED" if valid else "INCOMPLETE" if folder.exists() else "NOT_STARTED"))
        if valid:
            cost.append(dict(arm_id=aid,training_seconds=rec["training_wall_seconds"],loader_seconds=rec["loader_seconds"],
                supervisor_seconds=sup["worker_wall_seconds"],peak_temperature_C=sup["peak_temp_C"],
                peak_allocated_bytes=rec["GPU_peak_bytes"]["allocated"],peak_reserved_bytes=rec["GPU_peak_bytes"]["reserved"]))
            evt=folder/"augmentation_events.jsonl"
            counts=defaultdict(Counter);n=0;compound=Counter();ranges=defaultdict(list)
            if evt.exists():
                for line in evt.open(encoding="utf-8"):
                    item=json.loads(line);n+=1
                    active=0
                    for e in item.get("effects",[]):
                        k=e.get("variant",e["family"]);counts[k]["calls"]+=1
                        counts[k]["active"]+=int(e["active"])
                        if e["active"]:
                            active+=1
                            for name,value in e.get("parameters",{}).items():ranges[k,name].append(value)
                    compound[active]+=1
                for k,count in counts.items():
                    ranges_row={param:{"min":min(v),"max":max(v),"mean":mean(v)} for (family,param),v in ranges.items() if family==k and v}
                    triggers.append(dict(arm_id=aid,family=k,image_occurrences=n,calls=count["calls"],active=count["active"],
                        params_json=json.dumps(ranges_row),compound_counts=json.dumps(compound)))
    write(out/"ARM_STATUS.csv",status)
    for name,rows in (("TRAINING_COST.csv",cost),("CHECKPOINT_SHA256.csv",checks),("AUGMENTATION_TRIGGER_LOG.csv",triggers)):
        if rows:write(out/name,rows)
    if not any(run.glob("evaluation/stage*/pairs/*/COMPLETE.json")):
        save(out/"summary.json",dict(trained_arms=len(checks),evaluated_cells=0,status="NO_NEW_EVALUATION"))
        print(str(out));return
    measured={}
    paths=list(run.glob("evaluation/stage*/pairs/*/COMPLETE.json"))
    for receipt in paths:
        path=receipt.parent;row=load(path/"configuration.json")["pair"]
        key=(row["P"],row["arm_id"])
        assert key not in measured
        measured[key]=cell(path,row["arm_id"],row["P"],row["D"],row["seed"],row["strategy"])
    main_ids={r["pair_id"] for r in read(plan/"ORIGINAL_BASELINE.csv") if r["baseline_state"]=="REUSE_ACCEPTED_4000"}
    for r in read(MATRIX/"verified_measured_matrix.csv"):
        if r["pair_id"] in main_ids:
            src=baseline_source(r)
            k=(r["p_slot"],"ORIGINAL_"+r["D"])
            measured[k]=cell(src,k[1],k[0],r["D"],"","ORIGINAL")
    write(out/"EPOCH01_RESULTS.csv",[v[0] for v in measured.values()])
    comparisons=[];shortfall=[];trans=[]
    byarm={r["arm_id"]:r for r in arms}
    for e in prospective:
        p,aid=e["P"],e["arm_id"]
        if (p,aid) not in measured:continue
        keys=[("ORIGINAL_TO_"+e["strategy"],(p,"ORIGINAL_"+e["D"]))]
        if e["strategy"]!="CONTROL":keys.append(("CONTROL_TO_GUIDED",(p,e["control_arm"])))
        for k,source in keys:
            if source not in measured:continue
            a,b=measured[source],measured[p,aid]
            assert a[0]["gt_sha256"]==b[0]["gt_sha256"]
            assert pixels_from(Path(a[0]["source_path"])/"image_manifest.jsonl")==pixels_from(Path(b[0]["source_path"])/"image_manifest.jsonl")
            # Check paired bootstrap indices once per cell comparison.
            for area in AREAS:
                for metric in ("map50","map50_95","ar50_95"):
                    field=f"{area}_{metric}_pct"
                    lohi=paired(a,b,(area,metric))
                    lo,hi=lohi if lohi is not None else (None,None)
                    benefit="POSITIVE" if lo is not None and lo>0 else "NEGATIVE" if hi is not None and hi<0 else "UNCERTAIN" if lo is not None else "NO_MATCHED_INTERVAL"
                    comparisons.append(dict(P=p,D=e["D"],seed=e["seed"],arm_id=aid,strategy=e["strategy"],comparison=k,area=area,metric=metric,
                        before_pct=a[0][field],after_pct=b[0][field],delta_pp=b[0][field]-a[0][field],
                        ci_low_pp=lo,ci_high_pp=hi,benefit=benefit))
            for tau in TH:
                before=a[0][f"state_{tau}"];after=b[0][f"state_{tau}"]
                v0=max(0,tau-a[0]["tiny_map50_95_pct"]);v1=max(0,tau-b[0]["tiny_map50_95_pct"])
                common=dict(P=p,D=e["D"],seed=e["seed"],arm_id=aid,strategy=e["strategy"],comparison=k,threshold=tau)
                shortfall.append(dict(common,before_shortfall_pp=v0,after_shortfall_pp=v1,reduction_pp=v0-v1,
                    reduction_pct=100*(v0-v1)/v0 if v0 else "NA"))
                trans.append(dict(common,before=before,after=after,transition=before+"->"+after))
    for name,rows in (("PAIRED_AP_COMPARISONS.csv",comparisons),("GAP_SHORTFALL.csv",shortfall),("PAIR_STATE_TRANSITIONS.csv",trans)):
        if rows:write(out/name,rows)
    if comparisons:
        ab=[r for r in comparisons if r["comparison"]=="CONTROL_TO_GUIDED" and r["strategy"].startswith("SINGLE_")]
        if ab:write(out/"AUGMENTATION_ABLATION.csv",ab)
        groups=defaultdict(list)
        for r in comparisons:
            if r["comparison"]=="CONTROL_TO_GUIDED" and r["strategy"]=="ALL_FIVE_TARGETED":
                groups[(r["P"],r["D"],r["area"],r["metric"])].append(r)
        agg=[]
        for (p,d,a,m),rows in groups.items():
            delta=[x["delta_pp"] for x in rows]
            agg.append(dict(P=p,D=d,area=a,metric=m,seeds="|".join(x["seed"] for x in rows),
                n=len(rows),mean_delta_pp=mean(delta),sample_sd_pp=stdev(delta) if len(rows)>1 else "NA",
                complete_three_seeds=len(rows)==3))
        if agg:write(out/"SEED_COMPARISON.csv",agg)
    base=defaultdict(dict)
    for r in read(MATRIX/"verified_measured_matrix.csv"):
        base[r["p_slot"]][r["D"]]=r
    pn=[]
    for p in pm:
        slot=p["P"]
        for tau in TH:
            initial=p_state([x[f"decision_tiny{tau}"] for x in base[slot].values()],20)
            new=[v[0][f"state_{tau}"] for (s,k),v in measured.items() if s==slot and k.startswith("A")]
            expected=sum(e["P"]==slot for e in prospective)
            expanded="COVERED" if initial=="COVERED" or "PASS" in new else (
               "GAP" if initial=="GAP" and len(new)==expected and all(k=="FAIL" for k in new) else "UNCERTAIN" if len(new)==expected else "INCOMPLETE")
            for seed in (42,43,44):
                match={}
                for st in ("CONTROL","ALL_FIVE_TARGETED"):
                    eligible=[a for a in arms if int(a["seed"])==seed and a["strategy"]==st and
                              any(e["P"]==slot and e["arm_id"]==a["arm_id"] for e in prospective)]
                    vals=[measured[slot,a["arm_id"]][0][f"state_{tau}"] for a in eligible if (slot,a["arm_id"]) in measured]
                    match[st]=p_state(vals,len(eligible)) if eligible else "NOT_PLANNED"
                pn.append(dict(P=slot,threshold=tau,seed=seed,original20_state=initial,
                    matched_CONTROL=match["CONTROL"],matched_ALL_FIVE=match["ALL_FIVE_TARGETED"],
                    new_cells=len(new),expected_new_cells=expected,expanded_state=expanded,
                    confirmed_original20_closure=initial=="GAP" and expanded=="COVERED"))
    write(out/"P_LEVEL_GAP_TRANSITIONS.csv",pn)
    save(out/"summary.json",dict(trained_arms=len(checks),new_weight_cells=sum(k[1].startswith("A") for k in measured),
        extra_baseline_cells=sum(k[0].startswith("DIAG") and k[1]=="ORIGINAL_D02" for k in measured),
        confirmed_closed_P_at10=sorted({r["P"] for r in pn if r["threshold"]==10 and r["confirmed_original20_closure"]}),
        scope="LIMITED_TEST_DEV_BENCHMARK; retrospective selection",partial=len(paths)!=194))
    print(str(out),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);main(p.parse_args().run.resolve())
