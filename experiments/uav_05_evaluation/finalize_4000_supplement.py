"""Rebuild the complete 4000-cell analysis from admitted source receipts."""
import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/"datasets/local_runs/uav_05_evaluation"
REVIEW=RUNS/"campaign_4000_review_20261204_v2"
sys.path[:0]=[str(ROOT/"main/experiments/uav_06_gap_analysis"),str(ROOT/"staging/uav_gap_round2_4060_173")]
import merge_4000 as m
from export_all_4060 import export

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement",type=Path,required=True)
    a=parser.parse_args()
    run=a.supplement.resolve()
    prior=m.verify_dir(REVIEW)
    accepted=sorted(run.glob("acceptance_*"))[-1]
    m.require(m.jread(accepted/"summary.json")["complete_pairs"]==73,"Incomplete supplement")
    spec=m.jread(run/"protocol.json")
    supervisor=m.jread(run/"supervisor.json")
    m.require(supervisor["returncode"]==0 and supervisor["stop_reason"] is None,"Unaccepted supervisor outcome")
    m.require(spec["parent_plan_sha256"]==m.PLAN_HASH and spec["assigned_pairs"]==73,"Supplement identity differs")
    exported=run/"handoff_export"
    if not exported.exists():
        export([run],exported,verify_raw=True,include_bootstrap=True)
    m.verify_dir(exported)
    fresh=m.read(exported/"round2_metrics.csv")
    m.require(len(fresh)==73 and (fresh.state=="COMPLETE").all() and (fresh.raw_sha_recomputed=="True").all(),"Invalid supplement export")
    old=pd.read_csv(REVIEW/"verified_measured_matrix.csv",low_memory=False)
    missing=m.read(REVIEW/"missing_pairs.csv")
    quarantined=m.read(REVIEW/"quarantined_pairs.csv")
    m.require(set(fresh.pair_id)==set(missing.pair_id)|set(quarantined.pair_id),"Supplement differs from frozen selection")
    m.require(not set(fresh.pair_id)&set(old.pair_id),"Duplicate admitted cells")
    original=RUNS/"testdev_101p_5d/plans/4000_campaign_v4_three_rounds/pair_plan_4000.csv"
    actual3=RUNS/"round3_r1_only_frozen_20261202/round3_pairs.csv"
    m.require(m.sha(original)==m.PLAN_HASH and m.sha(actual3)==m.R3_HASH,"Plan hash mismatch")
    plan=pd.concat([m.read(original).query("phase != 'R3'"),m.read(actual3)],ignore_index=True)
    idx=plan.set_index("pair_id")
    new=m.normalize(fresh,"R2","R2_4060_SUPPLEMENT","RTX_4060_LAPTOP",RUNS)
    for k in ["p_slot","p_id","D","d_id","checkpoint_sha256","images","dataset_sha256","p_recipe_sha256","render_seed","p_features"]:
        m.require((new.pair_id.map(idx[k])==new[k]).all(),f"Supplement identity differs: {k}")
    for k in ["slot_id","numeric_recipe_json","p_recipe_sha256","render_seed","annotation_mode","prevalence_sample","strategy","postprocessing","preprocessing","tta","backend","d_features","split","dataset_sha256","test_dev_members_sha256","class_scope","bootstrap_draws","bootstrap_seed"]:
        new[k]=new.pair_id.map(idx[k])
    numerical=m.METRICS+["tiny_ci_low","tiny_ci_high","latency_ms","latency_ci_low_ms","latency_ci_high_ms"]
    new[numerical]=new[numerical].apply(pd.to_numeric,errors="raise")
    for c in ("train_px","infer_px","images","render_seed","bootstrap_draws","bootstrap_seed"):
        new[c]=pd.to_numeric(new[c],errors="raise")
    new["static_label"]=new.p_features.map(lambda s:"COVERED_PROXY" if m.features(s)<=m.COVER else "STATIC_GAP")
    new["feature_count"]=new.p_features.map(lambda s:len(m.features(s)-{"Normal"}))
    new["common19"]=new.D!="D11"
    for t in m.T:
        new[f"decision_tiny{t}"]=m.labels(new,t/100)
        new[f"ap_only_tiny{t}"]=m.labels(new,t/100,False)
    m.require((new.decision_tiny10==new.pair_decision).all(),"Oracle differs")
    new["raw_transfer_integrity"]="SUPPLEMENT_RAW_SHA_VERIFIED"
    new["analysis_admitted"]=True
    data=pd.concat([old,new],ignore_index=True,sort=False).sort_values(["p_slot","D"]).reset_index(drop=True)
    m.require(len(data)==data.pair_id.nunique()==4000 and set(data.pair_id)==set(plan.pair_id),"Campaign not complete")
    m.require((data.groupby("p_slot").D.nunique()==20).all() and (data.groupby("p_id").ground_truth_sha256.nunique()==1).all(),"P scope or GT mismatch")
    for k in numerical:
        m.require(np.isfinite(data[k].astype(float)).all(),f"Nonfinite {k}")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out=RUNS/f"campaign_4000_complete_{stamp}"
    out.mkdir(exist_ok=False)
    m.csv(data,out,"verified_measured_matrix.csv")
    status=plan.drop(columns=["status","legacy_pair_id","legacy_receipt_sha256"]).merge(
        data[["pair_id","source_dataset","source_run","hardware_label","latency_cache","decision_tiny10","source_receipt_sha256","raw_transfer_integrity","analysis_admitted"]+numerical],
        on="pair_id",how="left",validate="one_to_one")
    status["measurement_status"]="MEASURED"
    for c in m.METRICS+["tiny_ci_low","tiny_ci_high"]: status[c+"_pct"]=100*status[c]
    m.csv(status,out,"matrix_4000.csv")
    m.csv(new,out,"supplement_73.csv")
    m.csv(quarantined,out,"superseded_corrupted_source.csv")
    common,ps,thr,dsum,dc,dcs,cdf=m.analyze(data,pd.DataFrame(),out)
    # Full-20 maxima complement the fixed common-19 comparison.
    full=[]
    for p,g in data.groupby("p_slot"):
        r={"p_slot":p,"p_features":g.iloc[0].p_features,"phase":g.iloc[0].phase,"static_label":g.iloc[0].static_label}
        for ar in m.AREAS:
            v=g.loc[g[f"{ar}_map50_95"].idxmax()]
            r[f"best_{ar}_ap_pct"]=100*v[f"{ar}_map50_95"]
            r[f"best_{ar}_D"]=v.D
        for t in m.T:
            r[f"gap_20D_tiny{t}"]=m.pstate(list(g[f"decision_tiny{t}"]),20,20)
        full.append(r)
    full=pd.DataFrame(full)
    m.csv(full,out,"P_full20_gap_levels.csv")
    for ar in m.AREAS:
        mat=(data.pivot(index="p_slot",columns="D",values=f"{ar}_map50_95")*100).reset_index()
        m.csv(full[["p_slot","p_features","phase"]].merge(mat,on="p_slot"),out,f"P_D_{ar}_AP_pct.csv")
    static=[]
    for s,g in full.groupby("static_label"):
        for t in m.T:
            c=g[f"gap_20D_tiny{t}"].value_counts()
            static.append({"static_label":s,"threshold_pct":t,"P_count":len(g),"covered":int(c.get("COVERED",0)),"gap":int(c.get("GAP",0)),"uncertain":int(c.get("UNCERTAIN",0))})
    m.csv(pd.DataFrame(static),out,"static_vs_empirical_full20.csv")
    # Retain all previous R2 draws except the explicitly replaced corrupted D12 cell.
    sources=[RUNS/"handoff_exports/r2-4060-PSET173-180-20261203T160821Z",
             ROOT.parent/"uavgap2/datasets/local_runs/uav_05_evaluation/handoff_exports/r2-20261203T155451Z-8d04b273",exported]
    seen=set()
    with gzip.open(out/"round2_bootstrap.jsonl.gz","wt",encoding="utf-8") as dest:
        for source in sources:
            m.verify_dir(source)
            with gzip.open(source/"round2_bootstrap.jsonl.gz","rt",encoding="utf-8") as original:
                for line in original:
                    j=json.loads(line)
                    if source!=exported and j["pair_id"] in set(quarantined.pair_id): continue
                    m.require(j["pair_id"] not in seen,"Duplicate bootstrap draw")
                    seen.add(j["pair_id"])
                    dest.write(line)
    m.require(len(seen)==1600,"R2 draws incomplete")
    nci=m.paired_bootstrap(data,dc,[out],out)
    m.figures(data,ps,thr,dsum,dcs,out)
    selected=thr[(thr.scope=="planned20")&(thr.phase=="ALL")]
    fig,ax=m.plt.subplots(figsize=(8,5)); bottom=np.zeros(len(selected))
    for col,label,color in [("P_covered","Covered","#3a936e"),("P_uncertain","Uncertain","#e7ad4c"),("P_gap","Gap","#ad4c4c")]:
        ax.bar(selected.tiny_threshold_pct.astype(str),selected[col],bottom=bottom,label=label,color=color)
        bottom+=selected[col].to_numpy()
    ax.set(xlabel="Tiny AP threshold (%)",ylabel="P configurations",title="Complete 20-detector oracle: 200 P")
    ax.legend(frameon=False)
    m.saveplot(fig,out,"full20_gap_thresholds")
    summary={"status":"COMPLETE","scope":"LIMITED_TEST_DEV_BENCHMARK","P":200,"D":20,"measured_pairs":4000,"image_evaluations":6440000,
             "supplement_pairs":73,"unmeasured":0,"quarantined_remaining":0,"full20_threshold_counts":selected.to_dict("records"),
             "R2_paired_D_bootstrap_rows":nci,"prior_review":str(REVIEW),"supplement_run":str(run),
             "prior_review_checksums_sha256":m.sha(REVIEW/"SHA256SUMS.txt"),"supplement_export_sha256":m.sha(exported/"SHA256SUMS.txt"),
             "source_code_sha256":m.sha(Path(__file__)),"latency_scope":"Mixed measured hardware/cache; not a fixed-device benchmark."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    links="".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(out.glob("*.csv")))
    images="".join(f'<h2>{p.stem}</h2><a href="{p.stem}.pdf"><img src="{p.name}" style="max-width:100%"></a>' for p in sorted(out.glob("*.png")))
    (out/"index.html").write_text(f'<!doctype html><meta charset="utf-8"><title>UAV-GAP complete</title><h1>UAV-GAP: 4000/4000 verified cells</h1><p>Limited Test-dev benchmark; 6,440,000 image evaluations.</p>{images}<h2>Tables</h2><ul>{links}</ul>',encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("".join(f"{m.sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()),encoding="utf-8")
    m.verify_dir(out)
    (run/"final_analysis.json").write_text(json.dumps({"status":"COMPLETE","path":str(out),"summary_sha256":m.sha(out/"summary.json")},indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
