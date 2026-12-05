"""Merge the frozen campaign without rerunning or imputing evaluations."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AREAS = ["all", "tiny", "small", "medium", "large"]
METRICS = [f"{a}_{m}" for a in AREAS for m in ("map50", "map50_95", "ar50_95")]
T = [3, 5, 7, 10]
COVER = {"Normal", "Overexposed_mild", "Underexposed_mild", "Defocus_r3", "Downscale_x1_5", "Downscale_x2"}
PLAN_HASH = "353c9acd7d726bc26e26297717cea788a17363c678d367259158f70bf08ce409"
R3_HASH = "81d45d2aa5d3936524b538745b90a6a28df4347615d452021778c91879a3cfb1"
R2_HASH = "37da63dc4b34b1785ae9a5b571a04fd73041cc08e8ec8ae2282f34811704d06b"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(flag, msg):
    if not flag:
        raise ValueError(msg)

def verify_dir(p):
    verified = {}
    for line in (p / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        h, name = line.split(maxsplit=1)
        f = p / name.strip().lstrip("*")
        require(f.is_file() and sha(f) == h, f"SHA mismatch: {f}")
        verified[f.name] = h
    return verified

def read(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)

def jread(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def csv(df, out, name):
    df.to_csv(out / name, index=False, encoding="utf-8-sig")

def labels(g,t,lat=True):
    fail = g.tiny_ci_high < t
    passed = g.tiny_ci_low >= t
    if lat:
        fail |= g.latency_ci_low_ms > 100
        passed &= g.latency_ci_high_ms <= 100
    return np.where(fail,"FAIL",np.where(passed,"PASS","UNCERTAIN"))

def pstate(values,n,expected):
    if "PASS" in values:
        return "COVERED"
    if n == expected and all(v=="FAIL" for v in values):
        return "GAP"
    return "UNCERTAIN"

def features(s):
    return set(s.split("|")) - {""}

def check5080(row,raw):
    p=raw/row["pair_id"]
    receipt=p/"COMPLETE.json"
    require(sha(receipt)==row["pair_receipt_sha256"],f"Receipt mismatch {p}")
    r=jread(receipt)
    require(r["status"]=="COMPLETE" and r["images"]==1610,f"Incomplete {p}")
    for name,h in r["sha256"].items():
        f=p/name
        require(f.is_file() and f.stat().st_size>0,f"Missing {f}")
        if name in ("metrics.json","bootstrap.json","configuration.json","timing.json","bootstrap_indices.npy.gz"):
            require(sha(f)==h,f"SHA mismatch {f}")
    for fn,col in [("predictions.jsonl.gz","predictions_sha256"),("ground_truth.json","gt_sha256"),("bootstrap_indices.npy.gz","bootstrap_indices_sha256")]:
        require(r["sha256"][fn]==row[col],f"Export receipt mismatch {p}: {fn}")
    c=jread(p/"configuration.json")
    for k in ("p_id","d_id","p_slot","D","checkpoint_sha256","dataset_sha256","p_recipe_sha256","render_seed","images"):
        require(str(c["pair"][k])==str(row[k]),f"Configuration mismatch {p}: {k}")
    require(c["cache_manifest_sha256"]==row["cache_manifest_sha256"],f"Cache mismatch {p}")
    m=jread(p/"metrics.json")
    require(m["images"]==1610,f"Metric image count {p}")
    for area in m["per_area"]:
        if area["size"] not in AREAS:
            continue
        for metric in ("map50","map50_95","ar50_95"):
            require(math.isclose(float(row[f"{area['size']}_{metric}"]),float(area[metric]),abs_tol=1e-12),f"Metric mismatch {p}")
    t=jread(p/"timing.json")
    require(math.isclose(float(row["latency_ms"]),float(t["cached_pipeline_mean_ms"]),abs_tol=1e-8),f"Latency mismatch {p}")
    return {"pair_id":row["pair_id"],"receipt_sha256":row["pair_receipt_sha256"],"metadata_verified":True,
            "prediction_GT_SHA_status":"VERIFIED_RECEIPT_NOT_REHASHED","image_manifest_sha256":r["sha256"]["image_manifest.jsonl"]}

def normalize(f,phase,name,hardware,base):
    f=f.copy()
    f["phase"],f["source_dataset"]=phase,name
    if "hardware_label" not in f:
        f["hardware_label"]=hardware
    f["receipt_hash_level"]="ACCEPTED_MATRIX_SHA"
    if phase=="R2":
        f.rename(columns={"tiny_ci95_low":"tiny_ci_low","tiny_ci95_high":"tiny_ci_high",
                          "latency_ci95_low_ms":"latency_ci_low_ms","latency_ci95_high_ms":"latency_ci_high_ms",
                          "decision_10pct_100ms":"pair_decision","pair_receipt_sha256":"source_receipt_sha256",
                          "gt_sha256":"ground_truth_sha256","state":"status"},inplace=True)
        f["source_pair"]=f["pair_id"]
        if hardware=="RTX_5080_LAPTOP":
            f["measurement_protocol"]="uav_05_round2_testdev_5080_v1"
            mapping={s:("RAW_BGR" if "run_second_batch_raw_cache.py" in str(jread(base/s/"command.json")) else "PNG") for s in f.source_run.unique()}
            f["latency_cache"]=f.source_run.map(mapping)
            f["receipt_hash_level"]="RECEIPT_AND_METADATA_REHASHED"
        else:
            f["measurement_protocol"]=f["source_protocol"]
            f["receipt_hash_level"]="SOURCE_EXPORT_RAW_REHASHED"
    else:
        f["latency_cache"]="PNG"
    return f

def merge(root,new,out):
    base=root/"datasets/local_runs/uav_05_evaluation"
    nbase=new/"datasets/local_runs/uav_05_evaluation"
    r1=base/"round1_int8_20261202T063306Z_672bb4fe/round1_acceptance_20261202T095401Z"
    r3=base/"round3_execution_fast_20261202T160554Z_7da2184a/acceptance_20261202T225522Z"
    e4060=base/"handoff_exports/r2-4060-PSET173-180-20261203T160821Z"
    e5080=nbase/"handoff_exports/r2-20261203T155451Z-8d04b273"
    raw=nbase/"round2_5080/pairs"
    pathplan=base/"testdev_101p_5d/plans/4000_campaign_v4_three_rounds/pair_plan_4000.csv"
    r3plan=base/"round3_r1_only_frozen_20261202/round3_pairs.csv"
    require(sha(pathplan)==PLAN_HASH and sha(r3plan)==R3_HASH,"Frozen plan mismatch")
    manifest={str(p):verify_dir(p) for p in [r1,r3,e4060,e5080]}
    print("Source manifests verified.",flush=True)
    for p in [e4060,e5080]:
        m=jread(p/"round2_manifest.json")
        require(m["source_plan_sha256"]==PLAN_HASH and m["plan_sha256"]==R2_HASH,"R2 plan mismatch")
    original=read(pathplan)
    plan=pd.concat([original[original.phase!="R3"],read(r3plan)],ignore_index=True)
    require(len(plan)==4000 and plan.slot_id.nunique()==4000 and plan.pair_id.nunique()==4000 and plan.p_id.nunique()==200 and (plan.groupby("p_slot").D.nunique()==20).all(),"Invalid finalized plan")
    f5080=read(e5080/"round2_metrics.csv")
    require(len(f5080)==jread(e5080/"round2_manifest.json")["counts"]["COMPLETE"] and (f5080.state=="COMPLETE").all(),"5080 export mismatch")
    actual={p.name for p in raw.iterdir() if p.is_dir() and (p/"COMPLETE.json").is_file()}
    require(actual==set(f5080.pair_id),"5080 sealed cells differ from export")
    require(set(f5080.p_slot)=={f"PSET{i:03d}" for i in range(101,173)},"5080 assignment mismatch")
    with ThreadPoolExecutor(max_workers=5) as pool:
        audit=list(pool.map(lambda row:check5080(row,raw),f5080.to_dict("records")))
    csv(pd.DataFrame(audit),out,"5080_receipt_verification.csv")
    print(f"Verified {len(audit)} 5080 sealed cells.",flush=True)
    f4060=read(e4060/"round2_metrics.csv")
    require(len(f4060)==jread(e4060/"round2_manifest.json")["counts"]["COMPLETE"] and (f4060.state=="COMPLETE").all(),"4060 export mismatch")
    require(set(f4060.p_slot)=={f"PSET{i:03d}" for i in range(173,181)} and (f4060.raw_sha_recomputed=="True").all(),"4060 source mismatch")
    frames=[normalize(read(r1/"round1_matrix.csv"),"R1","R1_ACCEPTED","RTX_4060_LAPTOP",base),
            normalize(f5080,"R2","R2_5080","RTX_5080_LAPTOP",nbase/"round2_5080"),
            normalize(f4060,"R2","R2_4060","RTX_4060_LAPTOP",base),
            normalize(read(r3/"round3_matrix.csv"),"R3","R3_ACCEPTED","RTX_4060_LAPTOP",base)]
    data=pd.concat(frames,ignore_index=True,sort=False)
    require(data.pair_id.is_unique,"Duplicate measured pairs")
    idx=plan.set_index("pair_id")
    for k in ["p_slot","p_id","p_features","p_source","D","d_id","model","model_id","train_px","infer_px","precision","mode","checkpoint_sha256","images","phase"]:
        expected=data.pair_id.map(idx[k])
        require(expected.notna().all() and (expected.astype(str)==data[k].astype(str)).all(),f"Plan binding mismatch: {k}")
    for k in ("dataset_sha256","p_recipe_sha256","render_seed"):
        m=data[k].notna()
        require((data.loc[m,"pair_id"].map(idx[k])==data.loc[m,k]).all(),f"R2 binding mismatch: {k}")
    nums=METRICS+["tiny_ci_low","tiny_ci_high","latency_ms","latency_ci_low_ms","latency_ci_high_ms"]
    data[nums]=data[nums].apply(pd.to_numeric,errors="raise")
    require(data[METRICS].notna().all().all() and ((data[METRICS]>=0)&(data[METRICS]<=1)).all().all(),"Invalid metrics")
    require((data.tiny_ci_low<=data.tiny_ci_high).all() and (data.latency_ci_low_ms<=data.latency_ci_high_ms).all(),"Invalid intervals")
    require((data.groupby("p_id").ground_truth_sha256.nunique()==1).all(),"GT differs within P")
    for f in [f5080,f4060]:
        require((f.groupby("p_id").cache_manifest_sha256.nunique()==1).all(),"R2 cache differs within P")
    for k in ["source_receipt_sha256","predictions_sha256","ground_truth_sha256","bootstrap_indices_sha256"]:
        require(data[k].str.fullmatch("[a-f0-9]{64}").all(),f"Missing digest: {k}")
    data["static_label"]=data.p_features.map(lambda s:"COVERED_PROXY" if features(s)<=COVER else "STATIC_GAP")
    data["feature_count"]=data.p_features.map(lambda s:len(features(s)-{"Normal"}))
    data["common19"]=data.D!="D11"
    for t in T:
        data[f"decision_tiny{t}"]=labels(data,t/100)
        data[f"ap_only_tiny{t}"]=labels(data,t/100,False)
    require((data.decision_tiny10==data.pair_decision).all(),"Oracle decision mismatch")
    for k in ["slot_id","numeric_recipe_json","p_recipe_sha256","render_seed","annotation_mode","prevalence_sample","strategy","postprocessing","preprocessing","tta","backend","d_features","split","dataset_sha256","test_dev_members_sha256","class_scope","bootstrap_draws","bootstrap_seed"]:
        data[k]=data.pair_id.map(idx[k])
    data.sort_values(["p_slot","D"],inplace=True)
    csv(data,out,"measured_matrix.csv")
    status=plan.drop(columns=["status","legacy_pair_id","legacy_receipt_sha256"]).merge(
        data[["pair_id","source_dataset","source_run","hardware_label","latency_cache","decision_tiny10","source_receipt_sha256"]],on="pair_id",how="left",validate="one_to_one")
    status["measurement_status"]=np.where(status.source_run.notna(),"MEASURED","UNMEASURED")
    status["missing_reason"]=np.where(status.measurement_status=="UNMEASURED","D11_INT8_NOT_ADMITTED_ON_5080","")
    missing=status[status.measurement_status=="UNMEASURED"]
    require((missing.D=="D11").all() and (missing.phase=="R2").all(),"Unexpected missing cells")
    csv(status,out,"campaign_status_4000.csv")
    csv(missing,out,"missing_pairs.csv")
    print(f"Measured {len(data)}/4000; missing {len(missing)}.",flush=True)
    (out/"source_manifest.json").write_text(json.dumps({"verified_source_files":manifest,"original_plan":str(pathplan),"original_plan_sha256":PLAN_HASH,"actual_r3_plan":str(r3plan),"actual_r3_plan_sha256":R3_HASH,"analysis_script_sha256":sha(Path(__file__)),"source_5080_raw":str(raw)},indent=2),encoding="utf-8")
    return data,missing,e4060,e5080

def analyze(data,missing,out):
    common=data[data.common19]
    require(len(common)==3800 and (common.groupby("p_id").size()==19).all(),"Common scope incomplete")
    p_rows=[]
    for (p_slot,p_id),g in data.groupby(["p_slot","p_id"]):
        z=g.iloc[0]; h=g[g.common19]
        row={k:z[k] for k in ["p_slot","p_id","p_features","p_source","phase","static_label","feature_count"]}
        row.update(measured_D=len(g),complete_20D=len(g)==20)
        for ar in AREAS:
            v=h.loc[h[f"{ar}_map50_95"].idxmax()]
            row[f"best_{ar}_ap_pct"]=100*v[f"{ar}_map50_95"]
            row[f"best_{ar}_D"]=v.D
        top=h.loc[h.tiny_map50_95.idxmax()]
        row.update(best_tiny_model=top.model,best_tiny_ci_low_pct=top.tiny_ci_low*100,best_tiny_ci_high_pct=top.tiny_ci_high*100,best_tiny_latency_ms=top.latency_ms,hardware_label=top.hardware_label)
        for t in T:
            for scope,gg,n in [("20D",g,20),("19D",h,19)]:
                row[f"gap_{scope}_tiny{t}"]=pstate(list(gg[f"decision_tiny{t}"]),len(gg),n)
                row[f"ap_only_gap_{scope}_tiny{t}"]=pstate(list(gg[f"ap_only_tiny{t}"]),len(gg),n)
        val=row["best_tiny_ap_pct"]
        row["tiny_point_band"]=("<0.1" if val<.1 else "0.1–<1" if val<1 else "1–<3" if val<3 else "3–<5" if val<5 else "5–<7" if val<7 else "7–<10" if val<10 else "≥10")
        p_rows.append(row)
    ps=pd.DataFrame(p_rows)
    csv(ps,out,"P_gap_levels.csv")
    counts=[]
    for scope,g,n in [("common19",common,19),("planned20",data,20)]:
        for phase in ["ALL","R1","R2","R3"]:
            pp=ps if phase=="ALL" else ps[ps.phase==phase]
            gg=g if phase=="ALL" else g[g.phase==phase]
            for t in T:
                c=pp[f"gap_{n}D_tiny{t}"].value_counts(); ca=pp[f"ap_only_gap_{n}D_tiny{t}"].value_counts()
                cells=gg[f"decision_tiny{t}"].value_counts()
                counts.append(dict(scope=scope,phase=phase,tiny_threshold_pct=t,P_count=len(pp),measured_cells=len(gg),planned_cells=len(pp)*n,
                    P_covered=int(c.get("COVERED",0)),P_gap=int(c.get("GAP",0)),P_uncertain=int(c.get("UNCERTAIN",0)),
                    P_covered_AP_only=int(ca.get("COVERED",0)),P_gap_AP_only=int(ca.get("GAP",0)),P_uncertain_AP_only=int(ca.get("UNCERTAIN",0)),
                    cells_point_ge_threshold=int((gg.tiny_map50_95>=t/100).sum()),cell_pass=int(cells.get("PASS",0)),cell_fail=int(cells.get("FAIL",0)),cell_uncertain=int(cells.get("UNCERTAIN",0))))
    thr=pd.DataFrame(counts)
    csv(thr,out,"threshold_counts.csv")
    ds=[]
    for scope,g in [("all_measured_per_D",data),("common_19D_200P",common),("all_20D_complete_P",data[data.p_slot.isin(ps.loc[ps.complete_20D,"p_slot"])])]:
        for D,h in g.groupby("D"):
            z=h.iloc[0]
            row={"scope":scope,**{k:z[k] for k in ["D","model","model_id","train_px","infer_px","precision","mode","postprocessing","preprocessing"]},"P_count":len(h)}
            for ar in AREAS:
                row[f"mean_{ar}_ap_pct"]=100*h[f"{ar}_map50_95"].mean()
                row[f"median_{ar}_ap_pct"]=100*h[f"{ar}_map50_95"].median()
            for t in T:
                row[f"pass_tiny{t}"]=int((h[f"decision_tiny{t}"]=="PASS").sum())
                row[f"point_ge_tiny{t}"]=int((h.tiny_map50_95>=t/100).sum())
            row["latency_pass_count"]=int((h.latency_ci_high_ms<=100).sum())
            row["median_latency_ms_mixed_hardware"]=h.latency_ms.median()
            ds.append(row)
    dsum=pd.DataFrame(ds)
    csv(dsum,out,"D_summary.csv")
    timing=data.groupby(["hardware_label","latency_cache","D","model","infer_px","precision","mode"],as_index=False).agg(cells=("pair_id","size"),median_ms=("latency_ms","median"),mean_ms=("latency_ms","mean"),p90_ms=("latency_ms",lambda s:s.quantile(.9)),confirmed_lte100=("latency_ci_high_ms",lambda s:(s<=100).sum()))
    csv(timing,out,"latency_by_hardware_cache.csv")
    tops=["p_slot","p_features","phase","D","model","train_px","infer_px","precision","mode","hardware_label","latency_cache","latency_ms","tiny_ci_low","tiny_ci_high","decision_tiny10"]+METRICS
    for ar in AREAS:
        top=data.sort_values(f"{ar}_map50_95",ascending=False).head(10)[tops].copy()
        for c in METRICS+["tiny_ci_low","tiny_ci_high"]:
            top[c]*=100
        top.rename(columns={c:c+"_pct" for c in METRICS+["tiny_ci_low","tiny_ci_high"]},inplace=True)
        csv(top,out,f"top10_{ar}_ap.csv")
    csv(data[data.p_features=="Normal"],out,"normal_reference.csv")
    static=[]
    feature_rows=[]
    for phase in ["ALL","R1","R2","R3"]:
        q=ps if phase=="ALL" else ps[ps.phase==phase]
        for s,g in q.groupby("static_label"):
            for t in T:
                c=g[f"gap_19D_tiny{t}"].value_counts()
                static.append(dict(phase=phase,static_label=s,tiny_threshold_pct=t,P_count=len(g),covered=c.get("COVERED",0),gap=c.get("GAP",0),uncertain=c.get("UNCERTAIN",0)))
        for f in sorted(set().union(*q.p_features.map(features))):
            g=q[q.p_features.map(lambda s:f in features(s))]
            c=g.gap_19D_tiny10.value_counts()
            feature_rows.append(dict(phase=phase,feature=f,P_count=len(g),median_feature_count=g.feature_count.median(),
                **{f"median_best_{ar}_ap_pct":g[f"best_{ar}_ap_pct"].median() for ar in AREAS},gap=c.get("GAP",0),covered=c.get("COVERED",0),uncertain=c.get("UNCERTAIN",0)))
    csv(pd.DataFrame(static),out,"static_vs_empirical_common19.csv")
    csv(pd.DataFrame(feature_rows),out,"feature_level_reference.csv")
    # Exact one-feature changes, with detector fixed.
    pmap={row.p_slot:features(row.p_features)-{"Normal"} for row in ps.itertuples()}
    idx=common.set_index(["p_slot","D"]); contrasts=[]
    def dim(f):
        s=f.split("_")[0]
        return "Exposure" if s in ("Overexposed","Underexposed","LowLight") else s
    for i,A in enumerate(sorted(pmap)):
        for B in sorted(pmap)[i+1:]:
            a,b=pmap[A]-pmap[B],pmap[B]-pmap[A]
            if not ((len(a)+len(b)==1) or (len(a)==len(b)==1 and dim(next(iter(a)))==dim(next(iter(b))))):
                continue
            x0,y0=A,B
            if len(a)==1 and not b:
                x0,y0=B,A; a,b=b,a
            for D in sorted(common.D.unique()):
                x,y=idx.loc[(x0,D)],idx.loc[(y0,D)]
                r=dict(P_from=x0,P_to=y0,D=D,from_feature="|".join(a) or "None",to_feature="|".join(b) or "None",
                    from_P_features=x.p_features,to_P_features=y.p_features,same_hardware_cache=x.hardware_label==y.hardware_label and x.latency_cache==y.latency_cache,
                    same_hardware=x.hardware_label==y.hardware_label,from_hardware=x.hardware_label,to_hardware=y.hardware_label)
                for ar in AREAS:
                    r[f"from_{ar}_pct"]=100*x[f"{ar}_map50_95"]
                    r[f"to_{ar}_pct"]=100*y[f"{ar}_map50_95"]
                    r[f"delta_{ar}_pp"]=100*(y[f"{ar}_map50_95"]-x[f"{ar}_map50_95"])
                contrasts.append(r)
    cdf=pd.DataFrame(contrasts); csv(cdf,out,"one_factor_P_contrasts.csv")
    comparisons=[("Resolution 640 to 960","D01","D09"),("Resolution 640 to 1280","D01","D05"),
                 ("Resolution 1280 to 1536","D05","D15"),("YOLO11 resolution 960 to 1280","D12","D18"),
                 ("YOLO11 resolution 1280 to 1536","D18","D19"),("FP32 to FP16","D09","D10"),
                 ("FP32 to INT8","D09","D11"),("SAHI","D01","D13"),("TTA","D12","D14"),
                 ("CLAHE","D12","D16"),("NMS-Free","D06","D07"),("YOLOv8n 640 to 1280","D03","D17"),
                 ("YOLO26n 640 to 960","D06","D20")]
    dr=[]
    for name,d0,d1 in comparisons:
        x=data[data.D==d0].set_index("p_slot"); y=data[data.D==d1].set_index("p_slot")
        for p in sorted(set(x.index)&set(y.index)):
            v,w=x.loc[p],y.loc[p]
            r=dict(contrast=name,P=p,phase=v.phase,features=v.p_features,D_from=d0,D_to=d1,
                same_hardware_cache=v.hardware_label==w.hardware_label and v.latency_cache==w.latency_cache,
                hardware=v.hardware_label,latency_delta_ms=w.latency_ms-v.latency_ms)
            for ar in AREAS:
                r[f"from_{ar}_ap_pct"]=100*v[f"{ar}_map50_95"]
                r[f"to_{ar}_ap_pct"]=100*w[f"{ar}_map50_95"]
                r[f"delta_{ar}_pp"]=100*(w[f"{ar}_map50_95"]-v[f"{ar}_map50_95"])
            dr.append(r)
    dc=pd.DataFrame(dr); csv(dc,out,"matched_D_contrasts.csv")
    ds2=[]
    for (name,d0,d1),g in dc.groupby(["contrast","D_from","D_to"]):
        r=dict(contrast=name,D_from=d0,D_to=d1,paired_P=len(g))
        for ar in AREAS:
            r[f"mean_delta_{ar}_pp"]=g[f"delta_{ar}_pp"].mean()
            r[f"median_delta_{ar}_pp"]=g[f"delta_{ar}_pp"].median()
            r[f"P_improved_{ar}"]=int((g[f"delta_{ar}_pp"]>0).sum())
        comp=g[g.same_hardware_cache]
        r.update(same_hardware_cache_P=len(comp),median_latency_delta_ms_same_hardware_cache=comp.latency_delta_ms.median())
        ds2.append(r)
    dcs=pd.DataFrame(ds2); csv(dcs,out,"matched_D_summary.csv")
    # Retrospective R1-only rule with held-out complete P groups; no fitting on R2/R3.
    rules=[]; train=common[common.phase=="R1"]; valid=common[common.phase!="R1"]
    for t in T:
        col=f"decision_tiny{t}"
        for D,g in train.groupby("D"):
            for f in sorted(set().union(*g.p_features.map(features))):
                h=g[g.p_features.map(lambda s:f in features(s))]
                if len(h)>=10 and h[col].nunique()==1 and h[col].iloc[0] in ("PASS","FAIL"):
                    rules.append(dict(threshold=t,D=D,feature=f,support=len(h),rule=h[col].iloc[0]))
    rdf=pd.DataFrame(rules,columns=["threshold","D","feature","support","rule"]); csv(rdf,out,"R1_rules.csv")
    preds=[]
    for t in T:
        lookup={(r.D,r.feature):r.rule for r in rdf[rdf.threshold==t].itertuples()}
        for r in valid.itertuples():
            vote={lookup[r.D,f] for f in features(r.p_features) if (r.D,f) in lookup}
            pred=next(iter(vote)) if len(vote)==1 else "ABSTAIN"
            preds.append(dict(threshold=t,phase=r.phase,p_slot=r.p_slot,p_features=r.p_features,D=r.D,predicted=pred,actual=getattr(r,f"decision_tiny{t}")))
    pr=pd.DataFrame(preds); csv(pr,out,"R1_rule_heldout_R2_R3.csv")
    risk=[]
    for (t,ph),g in pr.groupby(["threshold","phase"]):
        h=g[g.actual!="UNCERTAIN"]
        for method in ["R1_FEATURE_RULE","ALWAYS_FAIL"]:
            pred=h.predicted if method=="R1_FEATURE_RULE" else pd.Series("FAIL",index=h.index)
            fp=int(((pred=="PASS")&(h.actual=="FAIL")).sum()); tp=int(((pred=="PASS")&(h.actual=="PASS")).sum())
            risk.append(dict(threshold=t,phase=ph,method=method,total_cells=len(g),known_label_cells=len(h),uncertain_actual=len(g)-len(h),
                actual_pass=int((h.actual=="PASS").sum()),actual_fail=int((h.actual=="FAIL").sum()),abstain_known=int((pred=="ABSTAIN").sum()),
                false_PASS=fp,false_FAIL=int(((pred=="FAIL")&(h.actual=="PASS")).sum()),PASS_precision=tp/(tp+fp) if tp+fp else np.nan,
                false_PASS_rate_given_actual_FAIL=fp/(h.actual=="FAIL").sum() if (h.actual=="FAIL").any() else np.nan,
                accuracy_counting_abstain_as_incorrect=(pred==h.actual).mean() if len(h) else np.nan))
    csv(pd.DataFrame(risk),out,"heldout_rule_risk.csv")
    return common,ps,thr,dsum,dc,dcs,cdf

def paired_bootstrap(data,dc,exports,out):
    # Only identical resampling identities permit paired intervals.
    draws={}
    for p in exports:
        with gzip.open(p/"round2_bootstrap.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                j=json.loads(line)
                require(j["pair_id"] not in draws and int(j["draws"])==200,"Bootstrap identity")
                draws[j["pair_id"]]=j
    require(set(draws)==set(data.loc[data.phase=="R2","pair_id"]),"R2 bootstrap coverage")
    r2=data[data.phase=="R2"].set_index(["p_slot","D"]); rows=[]
    for r in dc[dc.phase=="R2"].itertuples():
        x,y=r2.loc[(r.P,r.D_from)],r2.loc[(r.P,r.D_to)]
        u,v=draws[x.pair_id],draws[y.pair_id]
        if u["image_order_sha256"]!=v["image_order_sha256"] or u["decompressed_index_sha256"]!=v["decompressed_index_sha256"]:
            continue
        for ar in AREAS:
            delta=100*(np.array(v["values"][ar]["map50_95"])-np.array(u["values"][ar]["map50_95"]))
            require(len(delta)==200 and np.isfinite(delta).all(),"Bootstrap values")
            lo,hi=np.quantile(delta,[.025,.975])
            rows.append(dict(P=r.P,contrast=r.contrast,D_from=r.D_from,D_to=r.D_to,area=ar,delta_pp=getattr(r,f"delta_{ar}_pp"),
                ci95_low_pp=lo,ci95_high_pp=hi,draws=200,image_order_sha256=u["image_order_sha256"],index_sha256=u["decompressed_index_sha256"]))
    csv(pd.DataFrame(rows),out,"R2_paired_D_bootstrap.csv")
    print(f"Computed {len(rows)} R2 paired bootstrap contrasts.",flush=True)
    return len(rows)

def saveplot(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=200,bbox_inches="tight",facecolor="white"); fig.savefig(out/(name+".pdf"),bbox_inches="tight",facecolor="white")
    plt.close(fig)

def figures(data,ps,thr,dsum,dcs,out):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    ordered=ps.sort_values("best_tiny_ap_pct",ascending=False).p_slot
    mat=data.pivot(index="p_slot",columns="D",values="tiny_map50_95").reindex(ordered)*100
    fig,ax=plt.subplots(figsize=(12,12))
    cmap=plt.get_cmap("viridis").copy(); cmap.set_bad("#d9d9d9")
    im=ax.imshow(mat,aspect="auto",cmap=cmap,vmin=0,vmax=max(10,np.nanmax(mat.to_numpy())))
    ax.set_xticks(range(20),mat.columns); ax.set_yticks(np.arange(0,200,10),ordered.iloc[::10])
    ax.set_xlabel("Detector configuration"); ax.set_ylabel("P (ranked by best common-19 Tiny AP)")
    ax.set_title("Measured Tiny AP50:95 across the 200 × 20 design")
    fig.colorbar(im,ax=ax,label="Tiny AP50:95 (%)"); ax.text(0,-.055,"Grey = missing or quarantined; native10 Test-dev protocol",transform=ax.transAxes)
    saveplot(fig,out,"tiny_matrix_200x20")
    fig,axs=plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1.25,1]})
    ss=ps.sort_values("best_tiny_ap_pct",ascending=False).reset_index(drop=True)
    for ph,color in [("R1","#355c9b"),("R2","#e49a37"),("R3","#3a936e")]:
        m=ss.phase==ph; axs[0].scatter(ss.index[m]+1,ss.loc[m,"best_tiny_ap_pct"],s=12,label=ph,color=color)
    for t in T: axs[0].axhline(t,color="#555",linestyle="--",linewidth=.7)
    axs[0].set(xlabel="P rank",ylabel="Best measured Tiny AP (%)",title="Performance boundary (common 19 D)"); axs[0].legend(frameon=False)
    tt=thr[(thr.scope=="common19")&(thr.phase=="ALL")]; bottom=np.zeros(4)
    for col,lab,color in [("P_covered","Covered","#3a936e"),("P_uncertain","Uncertain","#e7ad4c"),("P_gap","Gap","#ad4c4c")]:
        axs[1].bar(tt.tiny_threshold_pct.astype(str),tt[col],bottom=bottom,label=lab,color=color); bottom+=tt[col].to_numpy()
    axs[1].set(xlabel="Tiny AP threshold (%)",ylabel="P configurations",title="95% CI oracle, latency ≤ 100 ms"); axs[1].legend(frameon=False)
    saveplot(fig,out,"gap_boundary_thresholds")
    dd=dsum[dsum.scope.isin(["common_19D_200P","balanced_common19"])].sort_values("mean_tiny_ap_pct",ascending=False)
    fig,ax=plt.subplots(figsize=(12,7)); arr=dd[[f"mean_{ar}_ap_pct" for ar in AREAS]].to_numpy(); im=ax.imshow(arr,aspect="auto",cmap="Blues")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]): ax.text(j,i,f"{arr[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if arr[i,j]>arr.max()*.58 else "#17253c")
    ax.set_xticks(range(5),["All","Tiny","Small","Medium","Large"]); ax.set_yticks(range(len(dd)),[f"{r.D}  {r.model} / I{r.infer_px} {r.precision} {r.mode}" for r in dd.itertuples()],fontsize=8)
    ax.set_title(f"Average AP50:95 on the same {dd.P_count.iloc[0]} complete P (19 D)"); fig.colorbar(im,ax=ax,label="AP50:95 (%)")
    saveplot(fig,out,"detector_size_reference")
    fig,ax=plt.subplots(figsize=(11,6)); z=dcs.sort_values("mean_delta_tiny_pp"); x=np.arange(len(z)); width=.16
    for k,ar in enumerate(AREAS): ax.barh(x+(k-2)*width,z[f"mean_delta_{ar}_pp"],height=width,label=ar.capitalize())
    ax.set_yticks(x,[f"{r.D_from} to {r.D_to} {r.contrast}" for r in z.itertuples()],fontsize=8); ax.axvline(0,color="#333",linewidth=.8)
    ax.set_xlabel("Mean matched AP50:95 change (percentage points)"); ax.set_title("Detector settings: paired changes by object size"); ax.legend(ncol=5,frameon=False,loc="lower right")
    saveplot(fig,out,"matched_detector_size_changes")


def verify_raw_5080(new_root,out):
    raw=new_root/"datasets/local_runs/uav_05_evaluation/round2_5080/pairs"
    f=read(out/"measured_matrix.csv")
    f=f[f.source_dataset=="R2_5080"]
    def verify(row):
        p=raw/row["pair_id"]; r=jread(p/"COMPLETE.json"); checked=0; mismatches=[]
        for name,expected in r["sha256"].items():
            file=p/name
            actual=sha(file)
            if actual!=expected:
                mismatches.append({"file":name,"expected":expected,"actual":actual})
            checked+=file.stat().st_size
        h=hashlib.sha256(); n=0
        with (p/"image_manifest.jsonl").open(encoding="utf-8") as file:
            for line in file:
                obj=json.loads(line)
                h.update(f"{obj['image_id']}:{obj['pixel_sha256']}\n".encode())
                n+=1
        require(n==1610,f"Pixel manifest image count {p}")
        return dict(pair_id=row["pair_id"],p_slot=row["p_slot"],files=len(r["sha256"]),bytes_hashed=checked,raw_SHA_verified=not mismatches,mismatch_json=json.dumps(mismatches),pixel_order_digest=h.hexdigest())
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(verify,f.to_dict("records")):
            rows.append(row)
            if len(rows)%200==0:
                print(f"Raw transfer SHA verification: {len(rows)}/{len(f)}",flush=True)
    a=pd.DataFrame(rows)
    require((a.groupby("p_slot").pixel_order_digest.nunique()==1).all(),"Shared pixel identity differs within a P")
    csv(a,out,"5080_raw_sha_verification.csv")
    print(f"Checked {len(a)} raw cells; {a.bytes_hashed.sum()/2**30:.2f} GiB hashed; {int((~a.raw_SHA_verified).sum())} have mismatches; all 72 P pixel ledgers agree.",flush=True)
    return a


def finish_transfer(out):
    m=pd.read_csv(out/"measured_matrix.csv")
    a=pd.read_csv(out/"5080_raw_sha_verification.csv")
    s=pd.read_csv(out/"campaign_status_4000.csv")
    bad=set(a.loc[~a.raw_SHA_verified,"pair_id"])
    m["raw_transfer_integrity"]=m.pair_id.map(dict(zip(a.pair_id,np.where(a.raw_SHA_verified,"VERIFIED_RAW_SHA","QUARANTINED_RAW_SHA_MISMATCH")))).fillna("PRIOR_ACCEPTED_SOURCE")
    m["analysis_admitted"]=~m.pair_id.isin(bad)
    q=m[m.analysis_admitted].copy()
    csv(q,out,"verified_measured_matrix.csv")
    normal=q[q.p_features=="Normal"].copy()
    for k in METRICS+["tiny_ci_low","tiny_ci_high"]: normal[k+"_pct"]=100*normal[k]
    csv(normal,out,"verified_normal_reference.csv")
    s=s.merge(m[["pair_id"]+METRICS+["tiny_ci_low","tiny_ci_high","latency_ms","latency_ci_low_ms","latency_ci_high_ms","raw_transfer_integrity","analysis_admitted"]],on="pair_id",how="left",validate="one_to_one")
    s.loc[s.pair_id.isin(bad),"measurement_status"]="MEASURED_RAW_QUARANTINED"
    s.loc[s.pair_id.isin(bad),"missing_reason"]="TRANSFERRED_PREDICTIONS_SHA_MISMATCH"
    s["analysis_admitted"]=s["measurement_status"].eq("MEASURED")
    for k in METRICS+["tiny_ci_low","tiny_ci_high"]:
        s[k+"_pct"]=100*s[k]
    csv(s,out,"matrix_4000.csv")
    csv(m[~m.analysis_admitted],out,"quarantined_pairs.csv")
    # A measured PASS still certifies coverage when another detector is missing.
    strict=[]
    for scope,n,z in [("common19",19,q[q.D!="D11"]),("planned20",20,q)]:
        for ph in ["ALL","R1","R2","R3"]:
            g=z if ph=="ALL" else z[z.phase==ph]
            for t in T:
                c={k:0 for k in ("COVERED","GAP","UNCERTAIN")}
                ca=c.copy()
                for _,h in g.groupby("p_slot"):
                    c[pstate(list(h[f"decision_tiny{t}"]),len(h),n)]+=1
                    ca[pstate(list(h[f"ap_only_tiny{t}"]),len(h),n)]+=1
                cl=g[f"decision_tiny{t}"].value_counts()
                strict.append(dict(scope=scope,phase=ph,tiny_threshold_pct=t,P_count=g.p_slot.nunique(),admitted_cells=len(g),
                    planned_cells=g.p_slot.nunique()*n,P_covered=c["COVERED"],P_gap=c["GAP"],P_uncertain=c["UNCERTAIN"],
                    P_covered_AP_only=ca["COVERED"],P_gap_AP_only=ca["GAP"],P_uncertain_AP_only=ca["UNCERTAIN"],
                    cells_point_ge_threshold=int((g.tiny_map50_95>=t/100).sum()),cell_pass=int(cl.get("PASS",0)),cell_fail=int(cl.get("FAIL",0)),cell_uncertain=int(cl.get("UNCERTAIN",0))))
    strict=pd.DataFrame(strict); csv(strict,out,"verified_threshold_counts.csv")
    # A balanced comparison excludes the affected P from all D, not only from D12.
    common=q[q.D!="D11"]
    full_p=common.groupby("p_slot").size(); complete=common[common.p_slot.isin(full_p[full_p==19].index)]
    records=[]
    for scope,g in [("all_admitted_per_D",q),("balanced_common19",complete)]:
        for D,h in g.groupby("D"):
            r={"scope":scope,"D":D,**{k:h.iloc[0][k] for k in ["model","train_px","infer_px","precision","mode"]},"P_count":len(h)}
            for ar in AREAS:
                r[f"mean_{ar}_ap_pct"]=100*h[f"{ar}_map50_95"].mean()
                r[f"median_{ar}_ap_pct"]=100*h[f"{ar}_map50_95"].median()
            for t in T:
                r[f"confirmed_pass_tiny{t}"]=int((h[f"decision_tiny{t}"]=="PASS").sum())
            records.append(r)
    csv(pd.DataFrame(records),out,"verified_D_summary.csv")
    dc=pd.read_csv(out/"matched_D_contrasts.csv"); bad_keys=set(zip(m.loc[~m.analysis_admitted,"p_slot"],m.loc[~m.analysis_admitted,"D"]))
    dc=dc[~dc.apply(lambda r:(r.P,r.D_from) in bad_keys or (r.P,r.D_to) in bad_keys,axis=1)]
    rows=[]
    for (name,d0,d1),g in dc.groupby(["contrast","D_from","D_to"]):
        r={"contrast":name,"D_from":d0,"D_to":d1,"paired_P":len(g)}
        for ar in AREAS:
            r[f"mean_delta_{ar}_pp"]=g[f"delta_{ar}_pp"].mean()
            r[f"median_delta_{ar}_pp"]=g[f"delta_{ar}_pp"].median()
            r[f"P_improved_{ar}"]=int((g[f"delta_{ar}_pp"]>0).sum())
        h=g[g.same_hardware_cache]
        r.update(same_hardware_cache_P=len(h),median_latency_delta_ms_same_hardware_cache=h.latency_delta_ms.median())
        rows.append(r)
    csv(pd.DataFrame(rows),out,"verified_matched_D_summary.csv")
    ci=pd.read_csv(out/"R2_paired_D_bootstrap.csv")
    ci=ci[~ci.apply(lambda r:(r.P,r.D_from) in bad_keys or (r.P,r.D_to) in bad_keys,axis=1)]
    csv(ci,out,"verified_R2_paired_D_bootstrap.csv")
    rows=[]
    for p,g in common.groupby("p_slot"):
        z=g.iloc[0]
        r={k:z[k] for k in ["p_slot","p_id","p_features","phase","p_source","static_label","feature_count"]}
        for ar in AREAS:
            h=g.loc[g[f"{ar}_map50_95"].idxmax()]
            r[f"best_{ar}_ap_pct"]=100*h[f"{ar}_map50_95"]; r[f"best_{ar}_D"]=h.D
        r["verified_D"]=len(g)
        rows.append(r)
    ps=pd.DataFrame(rows)
    old=pd.read_csv(out/"P_gap_levels.csv")
    for ar in AREAS:
        require(np.allclose(ps[f"best_{ar}_ap_pct"],old[f"best_{ar}_ap_pct"]),f"Quarantine changes best {ar} AP")
    for t in T:
        passcol=f"decision_tiny{t}"
        ps[f"gap_19D_tiny{t}"]=[pstate(list(g[passcol]),len(g),19) for _,g in common.groupby("p_slot")]
    ps["tiny_point_band"]=old["tiny_point_band"]
    csv(ps,out,"verified_P_gap_levels.csv")
    bands=ps.groupby("tiny_point_band",as_index=False).agg(P_count=("p_slot","size"),**{f"median_best_{ar}_ap_pct":(f"best_{ar}_ap_pct","median") for ar in AREAS})
    csv(bands,out,"P_performance_bands.csv")
    cf=ps.groupby("feature_count",as_index=False).agg(P_count=("p_slot","size"),**{f"median_best_{ar}_ap_pct":(f"best_{ar}_ap_pct","median") for ar in AREAS})
    csv(cf,out,"P_feature_count_summary.csv")
    csv(ps[ps.feature_count<=1].sort_values("best_tiny_ap_pct",ascending=False),out,"single_factor_reference.csv")
    lookup=[]
    for p,g in q.groupby("p_slot"):
        for t in T:
            h=g[g[f"decision_tiny{t}"]=="PASS"]
            r={"p_slot":p,"p_features":g.iloc[0].p_features,"threshold_pct":t,"admitted_D":len(g),"pass_D_count":len(h),
               "tested_scope_decision":pstate(list(g[f"decision_tiny{t}"]),len(g),20)}
            if len(h):
                best=h.sort_values(["tiny_ci_low","latency_ms"],ascending=[False,True]).iloc[0]
                r.update(recommendation="MEASURED_LOOKUP_ONLY",recommended_D=best.D,model=best.model,infer_px=best.infer_px,
                         tiny_ap_pct=100*best.tiny_map50_95,tiny_lower_pct=100*best.tiny_ci_low,latency_ms=best.latency_ms,hardware=best.hardware_label)
            else:
                r.update(recommendation="ABSTAIN_NO_CONFIRMED_PASS",recommended_D="")
            lookup.append(r)
    csv(pd.DataFrame(lookup),out,"P_detector_lookup.csv")
    for ar in AREAS:
        pvt=(q.pivot(index="p_slot",columns="D",values=f"{ar}_map50_95")*100).reset_index()
        pvt=ps[["p_slot","p_features","phase"]].merge(pvt,on="p_slot",validate="one_to_one")
        csv(pvt,out,f"P_D_{ar}_AP_pct.csv")
        top=q.sort_values(f"{ar}_map50_95",ascending=False).head(10)[["p_slot","p_features","D","model","infer_px","precision","mode","latency_ms","hardware_label"]+METRICS].copy()
        top[METRICS]*=100
        top.rename(columns={k:k+"_pct" for k in METRICS},inplace=True)
        csv(top,out,f"verified_top10_{ar}_ap.csv")
    # Keep held-out outcomes distinct from rule-fitting data; include abstention in the denominator.
    pred=pd.read_csv(out/"R1_rule_heldout_R2_R3.csv")
    pred=pred[~pred.apply(lambda r:(r.p_slot,r.D) in bad_keys,axis=1)]
    risk=[]
    for (t,phase),g in pred.groupby(["threshold","phase"]):
        h=g[g.actual!="UNCERTAIN"]
        for method in ("R1_FEATURE_RULE","ALWAYS_FAIL"):
            y=h.predicted if method=="R1_FEATURE_RULE" else pd.Series("FAIL",index=h.index)
            fp=int(((y=="PASS")&(h.actual=="FAIL")).sum()); tp=int(((y=="PASS")&(h.actual=="PASS")).sum())
            npass=int((h.actual=="PASS").sum()); nfail=int((h.actual=="FAIL").sum())
            fn=int(((y=="FAIL")&(h.actual=="PASS")).sum()); tn=int(((y=="FAIL")&(h.actual=="FAIL")).sum())
            risk.append(dict(threshold=t,phase=phase,method=method,known_cells=len(h),actual_uncertain=len(g)-len(h),actual_pass=npass,actual_fail=nfail,
                predicted_pass=int((y=="PASS").sum()),false_PASS=fp,false_FAIL=fn,abstain_known=int((y=="ABSTAIN").sum()),
                coverage=float((y!="ABSTAIN").mean()),PASS_precision=tp/(tp+fp) if tp+fp else np.nan,
                failure_recall=tn/nfail if nfail else np.nan,balanced_accuracy=(tp/npass+tn/nfail)/2 if npass and nfail else np.nan,
                false_PASS_rate=fp/nfail if nfail else np.nan,accuracy=float((y==h.actual).mean())))
    csv(pd.DataFrame(risk),out,"verified_heldout_rule_risk.csv")
    size_rows=[]
    for ar in AREAS:
        for t in T:
            size_rows.append(dict(area=ar,threshold_pct=t,P_with_best_point_ge_threshold=int((ps[f"best_{ar}_ap_pct"]>=t).sum()),P_count=len(ps)))
    csv(pd.DataFrame(size_rows),out,"P_size_threshold_points.csv")
    ranked=ps.sort_values("best_tiny_ap_pct",ascending=False).p_slot
    fig,axes=plt.subplots(2,2,figsize=(14,12),sharex=True,sharey=True)
    for ax,ar in zip(axes.ravel(),["all","small","medium","large"]):
        mat=q.pivot(index="p_slot",columns="D",values=f"{ar}_map50_95").reindex(ranked)*100
        cmap=plt.get_cmap("viridis").copy(); cmap.set_bad("#d9d9d9")
        im=ax.imshow(mat,aspect="auto",cmap=cmap,vmin=0,vmax=max(1,np.nanmax(mat.to_numpy())))
        ax.set_title(ar.capitalize()+" AP50:95 (%)")
        ax.set_xticks(range(20),mat.columns,rotation=90,fontsize=8)
        ax.set_yticks(np.arange(0,200,20),ranked.iloc[::20],fontsize=8)
        fig.colorbar(im,ax=ax,shrink=.85)
    fig.suptitle("Measured accuracy by object size (P ranked by Tiny AP; grey = no admitted cell)",fontsize=13)
    saveplot(fig,out,"P_D_size_matrices")
    fig,ax=plt.subplots(figsize=(11,5.2))
    z=ps[ps.feature_count<=1].sort_values("best_tiny_ap_pct",ascending=True)
    x=np.arange(len(z))
    ax.barh(x,z.best_tiny_ap_pct,color=["#34906b" if a>=10 else "#dfaa59" if a>=7 else "#b85b57" for a in z.best_tiny_ap_pct])
    ax.set_yticks(x,[f"{r.p_slot}  {r.p_features} ({r.best_tiny_D})" for r in z.itertuples()],fontsize=9)
    for i,v in enumerate(z.best_tiny_ap_pct): ax.text(v+.12,i,f"{v:.2f}",va="center",fontsize=9)
    ax.axvline(10,color="#333",ls="--",lw=1); ax.set(xlim=(0,12.4),xlabel="Best measured Tiny AP50:95 (%)",title="Single-factor reference: operational severity, not a physical calibration")
    saveplot(fig,out,"single_factor_tiny_reference")
    figures(q,ps,strict,pd.read_csv(out/"verified_D_summary.csv"),pd.read_csv(out/"verified_matched_D_summary.csv"),out)
    summary=jread(out/"summary.json"); summary.update(raw_transfer_checked=len(a),raw_transfer_SHA_pass=int(a.raw_SHA_verified.sum()),
        raw_transfer_SHA_failed=len(bad),analysis_admitted=len(q),unmeasured=int((s.measurement_status=="UNMEASURED").sum()),
        verified_common19_cells=len(common),verified_common19_complete_P=int((full_p==19).sum()),
        verified_threshold_counts=strict[strict.phase=="ALL"].to_dict("records"),verified_R2_paired_D_bootstrap_rows=len(ci))
    summary["source_validation"]["raw_prediction_and_GT_5080_rehashed"]=True
    summary["source_validation"]["raw_transfer_mismatch_pair_ids"]=sorted(bad)
    summary["source_validation"]["raw_bytes_hashed_5080"]=int(a.bytes_hashed.sum())
    summary["source_validation"]["shared_pixel_ledgers_verified_P"]=int(a.p_slot.nunique())
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    man=jread(out/"source_manifest.json")
    man.setdefault("analysis_initial_script_sha256",man["analysis_script_sha256"])
    man["analysis_script_sha256"]=sha(Path(__file__))
    man["raw_transfer_checked_sha256"]=sha(out/"5080_raw_sha_verification.csv")
    (out/"source_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8")
    pics="".join(f'<section><h2>{p.stem.replace("_"," ")}</h2><a href="{p.stem}.pdf"><img src="{p.name}" style="max-width:100%"></a></section>' for p in sorted(out.glob("*.png")))
    links="".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(out.glob("*.csv")))
    (out/"index.html").write_text(f'<!doctype html><meta charset="utf-8"><title>UAV-GAP Campaign</title><style>body{{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 25px;color:#203040}}section{{margin:30px 0}}a{{color:#265a96}}</style><h1>UAV-GAP | 200 P × 20 D</h1><p>{len(m)}/4000 sealed measurements, {len(q)} admitted after transfer checks, {len(bad)} quarantined, {summary["unmeasured"]} unmeasured. Primary tables: verified_*.csv. Figures and verified tables exclude the quarantined cell. Non-verified tables retain sealed summary metrics for traceability.</p>{pics}<h2>Analysis tables</h2><ul>{links}</ul>',encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("\n".join(f"{sha(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS.txt")+"\n",encoding="utf-8")
    print(f"Final: {len(q)} admitted, {len(bad)} quarantined, {summary['unmeasured']} not measured.",flush=True)

def main():
    ap=argparse.ArgumentParser()
    for option in ["root","new-root","out"]: ap.add_argument("--"+option,required=True,type=Path)
    a=ap.parse_args(); out=a.out; out.mkdir(parents=True,exist_ok=False)
    data,missing,e4060,e5080=merge(a.root,a.new_root,out)
    common,ps,thr,dsum,dc,dcs,cdf=analyze(data,missing,out)
    nci=paired_bootstrap(data,dc,[e4060,e5080],out)
    figures(data,ps,thr,dsum,dcs,out)
    summary=dict(scope="LIMITED_TEST_DEV_BENCHMARK",planned=4000,measured=len(data),missing=len(missing),measured_image_evaluations=len(data)*1610,
        P=200,D=20,complete_20D_P=int(ps.complete_20D.sum()),common19_measured=len(common),source_counts=data.source_dataset.value_counts().to_dict(),
        hardware_counts=data.hardware_label.value_counts().to_dict(),static_counts=ps.static_label.value_counts().to_dict(),
        full_threshold_counts=thr[(thr.scope=="planned20")&(thr.phase=="ALL")].to_dict("records"),common_threshold_counts=thr[(thr.scope=="common19")&(thr.phase=="ALL")].to_dict("records"),
        R2_paired_D_bootstrap_rows=nci,P_single_factor_contrast_rows=len(cdf),source_validation=dict(verified_5080_receipts=len(data[data.source_dataset=="R2_5080"]),
        raw_prediction_and_GT_5080_rehashed=False,raw_4060_R2_verified_by_source_export=True,R1_R3_accepted_matrix_checksums_verified=True),
        latency_limitation="Mixed hardware, cache and concurrency; no fixed-device pooled latency claim.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    links="".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(out.glob("*.csv")))
    pics="".join(f'<section><h2>{p.stem.replace("_"," ")}</h2><a href="{p.stem}.pdf"><img src="{p.name}" style="max-width:100%"></a></section>' for p in sorted(out.glob("*.png")))
    (out/"index.html").write_text(f'<!doctype html><meta charset="utf-8"><title>UAV-GAP Campaign</title><style>body{{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 25px;color:#203040}}section{{margin:30px 0}}a{{color:#265a96}}</style><h1>UAV-GAP | 200 P × 20 D</h1><p>{len(data)}/4000 measured; {len(missing)} missing. {len(common)} complete common-19 cells. Limited Test-dev benchmark.</p>{pics}<h2>Analysis tables</h2><ul>{links}</ul>',encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("\n".join(f"{sha(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file())+"\n",encoding="utf-8")
    verify_raw_5080(a.new_root,out)
    finish_transfer(out)
    print(json.dumps(jread(out/"summary.json")),flush=True)

if __name__=="__main__":
    main()







