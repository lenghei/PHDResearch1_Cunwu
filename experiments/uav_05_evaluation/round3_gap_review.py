"""Review the completed R3 matrix and paired image-bootstrap contrasts."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round1_gap_review import ROOT, RUNS, PLAN, R1, METRIC, checked, digest, load_matrix, decisions, p_decision, write_csv, save_json, seal

R3_RUN=RUNS/"round3_execution_fast_20261202T160554Z_7da2184a"
R3=R3_RUN/"acceptance_20261202T225522Z"
FIRST=RUNS/"round3_execution_20261202T115423Z_f8ba3993"
FROZEN=RUNS/"round3_r1_only_frozen_20261202"
STATIC=RUNS/"uav_05_evaluation_testdev_static_cover_d4_20261128T134108_5fb303c5"

FACTORS=[
    ("PSET181","PSET187","JPEG_q75 / mild underexposure"),
    ("PSET182","PSET188","JPEG_q75 / mild overexposure"),
    ("PSET183","PSET189","JPEG_q75 / downscale x1.5"),
    ("PSET184","PSET192","JPEG_q75 / defocus r3"),
    ("PSET185","PSET190","Gaussian sigma5.5 / motion k7"),
    ("PSET186","PSET191","JPEG_q75 / light haze"),
]
NEIGHBORS=[
    ("PSET069","PSET193","JPEG Q75 to Q25"),
    ("PSET069","PSET194","Add mild overexposure"),
    ("PSET069","PSET195","Add mild underexposure"),
    ("PSET038","PSET196","JPEG Q50 to Q25"),
    ("PSET038","PSET197","Gaussian sigma5.5 to sigma15"),
]


def thresholds(x,round_name):
    records=[]
    for t in (3,5,7,10):
        labels=decisions(x,t/100)
        states=pd.Series(labels,index=x.index).groupby(x.p_slot).agg(p_decision)
        records.append(dict(round=round_name,P_count=x.p_slot.nunique(),pairs=len(x),tiny_threshold_pct=t,
            point_pairs=int(x.tiny_map50_95.ge(t/100).sum()),
            point_P=int(x.loc[x.tiny_map50_95.ge(t/100),"p_slot"].nunique()),
            pass_pairs=int((labels=="PASS").sum()),fail_pairs=int((labels=="FAIL").sum()),
            uncertain_pairs=int((labels=="UNCERTAIN").sum()),covered_P=int(states.eq("COVERED").sum()),
            gap_P=int(states.eq("GAP").sum()),uncertain_P=int(states.eq("UNCERTAIN").sum())))
    return records


def p_summary(x,round_name,family):
    rows=[]
    for p,g in x.groupby("p_slot"):
        b=g.sort_values(["tiny_map50_95","D"],ascending=[False,True]).iloc[0]
        permitted=g[g.latency_ci_high_ms.le(100)]
        c=permitted.sort_values(["tiny_map50_95","D"],ascending=[False,True]).iloc[0] if len(permitted) else None
        result=dict(round=round_name,p_slot=p,p_id=b.p_id,p_features=b.p_features,family=family.get(p,"UNIFORM_BDD"),
            best_tiny_D=b.D,best_tiny_model=b.model,infer_px=b.infer_px,precision=b.precision,mode=b["mode"],
            **{f"same_D_{s}_pct":100*b[v] for s,v in METRIC.items()},
            tiny_low_pct=100*b.tiny_ci_low,tiny_high_pct=100*b.tiny_ci_high,latency_ms=b.latency_ms,
            latency_high_ms=b.latency_ci_high_ms,best_D_decision=b.pair_decision,
            best_latency_admitted_D=c.D if c is not None else "",
            best_latency_admitted_tiny_pct=100*c.tiny_map50_95 if c is not None else np.nan,
            best_gap_state=p_decision(g.pair_decision),point_ge10_D=int(g.tiny_map50_95.ge(.1).sum()),
            pass_D=int(g.pair_decision.eq("PASS").sum()),fail_D=int(g.pair_decision.eq("FAIL").sum()),
            uncertain_D=int(g.pair_decision.eq("UNCERTAIN").sum()))
        for size,metric in METRIC.items():
            best=g.sort_values([metric,"D"],ascending=[False,True]).iloc[0]
            result[f"best_{size}_D"]=best.D
            result[f"best_{size}_pct"]=100*best[metric]
        rows.append(result)
    return pd.DataFrame(rows).sort_values(["best_tiny_pct","p_slot"],ascending=[False,True])


@lru_cache(maxsize=None)
def bootstrap(source_run,source_pair,receipt_sha,index_sha):
    folder=RUNS/source_run/"pairs"/source_pair
    receipt=folder/"COMPLETE.json"
    if digest(receipt)!=receipt_sha:
        raise ValueError(f"Cell receipt changed: {folder}")
    files=json.loads(receipt.read_bytes())["sha256"]
    indices=folder/"bootstrap_indices.npy.gz"
    if digest(indices)!=index_sha or files["bootstrap_indices.npy.gz"]!=index_sha:
        raise ValueError("Resampling index hash mismatch")
    data=folder/"bootstrap.json"
    if digest(data)!=files["bootstrap.json"]:
        raise ValueError("Bootstrap draw hash mismatch")
    h=sha256()
    with gzip.open(indices,"rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    draws=json.loads(data.read_bytes())["draws"]
    if draws["samples"]!=200 or len(draws["image_ids"])!=1610:
        raise ValueError("Unexpected bootstrap population")
    return h.hexdigest(),draws


def paired(left,right,contrast,kind):
    def draw(row):
        return bootstrap(row.source_run,row.source_pair,row.source_receipt_sha256,row.bootstrap_indices_sha256)
    h1,a=draw(left)
    h2,b=draw(right)
    if h1!=h2 or a["image_ids"]!=b["image_ids"] or a["seed"]!=b["seed"]:
        raise ValueError(f"Different bootstrap indices: {contrast}")
    result=dict(kind=kind,contrast=contrast,from_P=left.p_slot,to_P=right.p_slot,from_D=left.D,to_D=right.D,
        bootstrap_draws=200,shared_indices_sha256=h1,bootstrap_seed=a["seed"],
        from_protocol=left.measurement_protocol,to_protocol=right.measurement_protocol,
        from_pair=left.pair_id,to_pair=right.pair_id)
    for size,metric in METRIC.items():
        va=np.asarray(a["values"][size]["map50_95"],dtype=float)
        vb=np.asarray(b["values"][size]["map50_95"],dtype=float)
        if len(va)!=200 or not np.isfinite(va).all() or not np.isfinite(vb).all() or len(vb)!=200:
            raise ValueError("Invalid stored draws")
        delta=(vb-va)*100
        lo,hi=np.percentile(delta,[2.5,97.5])
        result.update({f"{size}_before_pct":100*left[metric],f"{size}_after_pct":100*right[metric],
                       f"{size}_change_pp":100*(right[metric]-left[metric]),
                       f"{size}_ci_low_pp":lo,f"{size}_ci_high_pp":hi})
    return result


def charts(x,p,t,out):
    ordered=p.sort_values("best_tiny_pct")
    fig,ax=plt.subplots(figsize=(11,8),layout="constrained")
    y=np.arange(len(ordered))
    colors=ordered.best_gap_state.map({"GAP":"#A65B5B","UNCERTAIN":"#D5A544","COVERED":"#39806C"})
    ax.barh(y,ordered.best_tiny_pct,color=colors)
    ax.hlines(y,ordered.tiny_low_pct,ordered.tiny_high_pct,color="#26374A",lw=1.4)
    ax.scatter(ordered.best_tiny_pct,y,color="#26374A",s=12)
    ax.axvline(10,color="#B02B2B",linestyle="--",label="10% target")
    ax.set_yticks(y,[f"{r.p_slot} | {r.best_tiny_D}" for r in ordered.itertuples()])
    ax.set(xlabel="Best measured Tiny AP50:95 (%)",title="Round 3: targeted degradation boundaries (95% image intervals)")
    ax.legend(loc="lower right")
    fig.savefig(out/"round3_tiny_boundary.png",dpi=220)
    plt.close(fig)
    grid=x.assign(tiny_pct=100*x.tiny_map50_95).pivot(index="p_slot",columns="D",values="tiny_pct").loc[p.p_slot]
    fig,ax=plt.subplots(figsize=(13,6.5),layout="constrained")
    im=ax.imshow(grid,cmap="viridis",aspect="auto",vmin=0,vmax=11,interpolation="nearest")
    ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=45,ha="right")
    ax.set_yticks(range(len(grid)),grid.index)
    ax.set(title="Round 3: 20 targeted P × 20 D",xlabel="Detector configuration",ylabel="P ranked by measured Tiny AP")
    fig.colorbar(im,ax=ax,label="Tiny AP50:95 (%)")
    fig.savefig(out/"round3_tiny_matrix.png",dpi=220)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained",sharex=True)
    for ax,group in zip(axs,("R1","R3")):
        rows=t[t["round"].eq(group)]
        left=np.zeros(len(rows))
        for col,label,color in (("gap_P","Gap","#A65B5B"),("uncertain_P","Uncertain","#D5A544"),("covered_P","Covered","#39806C")):
            vals=100*rows[col].to_numpy()/rows.P_count.to_numpy()
            ax.barh(rows.tiny_threshold_pct.astype(str),vals,left=left,label=label,color=color)
            left+=vals
        ax.set(title=f"{group} ({int(rows.P_count.iloc[0])} P)",xlabel="Measured P share (%)",ylabel="Tiny threshold (%)",xlim=(0,100))
    axs[1].legend(loc="lower right")
    fig.suptitle("Separate sampling strata | 100 ms latency criterion")
    fig.savefig(out/"round1_round3_thresholds.png",dpi=220)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    old_plan=pd.read_csv(checked(PLAN/"pair_plan_4000.csv"))
    r3_plan=pd.read_csv(checked(FROZEN/"round3_pairs.csv"))
    x1=load_matrix(R1/"round1_matrix.csv","R1",old_plan)
    x3=load_matrix(R3/"round3_matrix.csv","R3",r3_plan)
    accepted=json.loads(checked(R3/"summary.json").read_bytes())
    if accepted["status"]!="ROUND3_COMPLETE" or accepted["complete_pairs"]!=400:
        raise ValueError("Round 3 is not complete")
    fast=json.loads((R3_RUN/"supervisor.json").read_bytes())
    original=json.loads((FIRST/"supervisor.json").read_bytes())
    if fast["returncode"]!=0 or fast["stop_reason"] is not None:
        raise ValueError("Final supervisor did not complete")
    if set(x1.p_id)&set(x3.p_id) or x3.p_id.nunique()!=20:
        raise ValueError("Sampling identities overlap")
    selection=pd.read_csv(checked(FROZEN/"round3_selection.csv"))
    family=dict(zip(selection.p_slot,selection.family))
    p1=p_summary(x1,"R1",{})
    p3=p_summary(x3,"R3",family)
    p=pd.concat([p1,p3],ignore_index=True)
    t=pd.DataFrame(thresholds(x1,"R1")+thresholds(x3,"R3"))
    d_records=[]
    for round_name,x in (("R1",x1),("R3",x3)):
        for d,g in x.groupby("D"):
            r=g.iloc[0]
            d_records.append(dict(round=round_name,D=d,model=r.model,train_px=r.train_px,infer_px=r.infer_px,
                precision=r.precision,mode=r["mode"],P_count=len(g),mean_latency_ms=g.latency_ms.mean(),
                **{f"mean_{s}_AP_pct":100*g[v].mean() for s,v in METRIC.items()},
                max_tiny_pct=100*g.tiny_map50_95.max(),point_ge10=int(g.tiny_map50_95.ge(.1).sum()),
                confirmed10=int(g.pair_decision.eq("PASS").sum())))
    all_contrasts=[]
    d1=x1.set_index(["p_slot","D"])
    d3=x3.set_index(["p_slot","D"])
    for a,b,reason in FACTORS:
        for d in sorted(x3.D.unique()):
            all_contrasts.append(paired(d3.loc[a,d].rename(None).to_frame().T.assign(p_slot=a,D=d).iloc[0],
                d3.loc[b,d].rename(None).to_frame().T.assign(p_slot=b,D=d).iloc[0],reason,"ONE_FACTOR_P"))
    for pslot in sorted(x3.p_slot.unique()):
        a=x3[(x3.p_slot==pslot)&(x3.D=="D18")].iloc[0]
        b=x3[(x3.p_slot==pslot)&(x3.D=="D19")].iloc[0]
        if a.checkpoint_sha256!=b.checkpoint_sha256:
            raise ValueError("Resolution contrast uses different weights")
        all_contrasts.append(paired(a,b,"YOLO11s I1536 vs I1280","RESOLUTION"))
    for a,b,reason in NEIGHBORS:
        left=x1[(x1.p_slot==a)&(x1.D=="D04")].iloc[0]
        right=x3[(x3.p_slot==b)&(x3.D=="D04")].iloc[0]
        if left.checkpoint_sha256!=right.checkpoint_sha256:
            raise ValueError("Neighbor contrast uses different weights")
        all_contrasts.append(paired(left,right,reason,"R1_NEIGHBOR"))
    contrast=pd.DataFrame(all_contrasts)
    static=pd.read_csv(checked(STATIC/"static_testdev_d4_metrics.csv"))
    old=x3[x3.D.eq("D04")].merge(static,on="p_id")
    repeats=[]
    for row in old.itertuples():
        r=dict(p_slot=row.p_slot,p_features=row.p_features,D="D04",prior_source=STATIC.name)
        for size,metric in METRIC.items():
            r[f"{size}_before_pct"]=getattr(row,f"{metric}_pct")
            r[f"{size}_after_pct"]=100*getattr(row,metric)
            r[f"{size}_change_pp"]=r[f"{size}_after_pct"]-r[f"{size}_before_pct"]
        repeats.append(r)
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(p,args.out,"P_gap_levels.csv")
    write_csv(t,args.out,"threshold_counts_by_round.csv")
    write_csv(pd.DataFrame(d_records),args.out,"D_summary_by_round.csv")
    write_csv(contrast,args.out,"paired_contrasts.csv")
    write_csv(pd.DataFrame(repeats),args.out,"static_D04_replay.csv")
    high=x3[x3.tiny_map50_95.ge(.10)].copy()
    for size,metric in METRIC.items():
        high[f"{size}_AP_pct"]=high[metric]*100
    high["tiny_low_pct"]=high.tiny_ci_low*100
    high["tiny_high_pct"]=high.tiny_ci_high*100
    high=high.sort_values("tiny_map50_95",ascending=False)
    write_csv(high[["p_slot","p_features","D","model","infer_px",*[f"{s}_AP_pct" for s in METRIC],
        "tiny_low_pct","tiny_high_pct","latency_ms","latency_ci_high_ms","pair_decision"]],args.out,"tiny_point_ge10.csv")
    charts(x3,p3,t,args.out)
    summary=dict(status="ROUND3_COMPLETE_CPU_REVIEW_PASS",measured_pairs={"R1":2000,"R3":400,"local_total":2400},
        R2="NOT_IMPORTED",unique_measured_P=120,third_round_scope="TARGETED_R1_ONLY_NOT_PREVALENCE",
        r3_gap_counts=p3.best_gap_state.value_counts().to_dict(),r3_point_ge10_P=int(high.p_slot.nunique()),
        r3_point_ge10_pairs=len(high),r3_max_tiny_pct=float(x3.tiny_map50_95.max()*100),
        r3_pairs_by_protocol=x3.measurement_protocol.value_counts().to_dict(),
        checked_paired_contrasts=len(contrast),static_D04_repeat_P=len(repeats),
        supervisor_seconds_original=original["worker_wall_seconds"],supervisor_seconds_optimized=fast["worker_wall_seconds"],
        peak_C=max(original["peak_temp_C"],fast["peak_temp_C"]),
        inputs={str(q.relative_to(ROOT)):digest(q) for q in (R1/"round1_matrix.csv",R3/"round3_matrix.csv",
             FROZEN/"round3_pairs.csv",FROZEN/"round3_selection.csv",STATIC/"static_testdev_d4_metrics.csv",
             FIRST/"supervisor.json",R3_RUN/"supervisor.json",Path(__file__).resolve())})
    save_json(args.out/"summary.json",summary)
    seal(args.out)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
