"""Summarize the measured first-round matrix and prepare the active-sampling review."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "datasets/local_runs/uav_05_evaluation"
PLAN = RUNS / "testdev_101p_5d/plans/4000_campaign_v4_three_rounds"
R1 = RUNS / "round1_int8_20261202T063306Z_672bb4fe/round1_acceptance_20261202T095401Z"
METRIC = {s: f"{s}_map50_95" for s in ("all", "tiny", "small", "medium", "large")}
HASH_COLS = ("checkpoint_sha256", "source_receipt_sha256", "predictions_sha256",
             "ground_truth_sha256", "bootstrap_indices_sha256")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path):
    lines = (path.parent / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    hashes = {name.strip().lstrip("*"): value for value, name in (s.split(maxsplit=1) for s in lines)}
    if hashes.get(path.name) != digest(path):
        raise ValueError(f"SHA verification failed: {path}")
    return path


def load_matrix(path, phase, plan):
    x = pd.read_csv(checked(path))
    p = plan[plan.phase.eq(phase)]
    if len(x) != len(p) or x.pair_id.duplicated().any() or set(x.pair_id) != set(p.pair_id):
        raise ValueError(f"{phase}: incomplete or unexpected pairs")
    fields = ["p_slot", "p_id", "p_features", "D", "d_id", "checkpoint_sha256", "images"]
    a = x.set_index("pair_id").sort_index()
    b = p.set_index("pair_id").sort_index()
    if not a[fields].astype(str).equals(b[fields].astype(str)):
        raise ValueError(f"{phase}: configuration identity mismatch")
    if not x.groupby("p_id").ground_truth_sha256.nunique().eq(1).all():
        raise ValueError(f"{phase}: GT differs between detector configurations")
    if not x.status.isin(("NEW_MEASURED","NEW_MEASURED_INT8","VERIFIED_HISTORICAL_REUSE")).all():
        raise ValueError(f"{phase}: includes unaccepted cells")
    for col in HASH_COLS:
        if not x[col].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
            raise ValueError(f"{phase}: missing provenance in {col}")
    for col in [*METRIC.values(), "tiny_ci_low", "tiny_ci_high"]:
        if not np.isfinite(x[col]).all() or not x[col].between(0, 1).all():
            raise ValueError(f"{phase}: invalid values in {col}")
    for low, high in (("tiny_ci_low", "tiny_ci_high"), ("latency_ci_low_ms", "latency_ci_high_ms")):
        if not np.isfinite(x[[low, high]]).all().all() or not (x[low] <= x[high]).all():
            raise ValueError(f"{phase}: invalid interval")
    if not (x.latency_ci_low_ms >= 0).all() or not (x.latency_ms >= 0).all():
        raise ValueError(f"{phase}: invalid latency")
    if not x.pair_decision.isin(("PASS", "FAIL", "UNCERTAIN")).all():
        raise ValueError(f"{phase}: invalid decision")
    if not (x.images == 1610).all():
        raise ValueError(f"{phase}: wrong image population")
    if not x.pair_decision.eq(decisions(x, 0.10)).all():
        raise ValueError(f"{phase}: decisions disagree with frozen thresholds")
    return x


def decisions(x, threshold):
    p = (x.tiny_ci_low >= threshold) & (x.latency_ci_high_ms <= 100)
    f = (x.tiny_ci_high < threshold) | (x.latency_ci_low_ms > 100)
    return np.select([p, f], ["PASS", "FAIL"], default="UNCERTAIN")


def p_decision(d):
    return "COVERED" if "PASS" in set(d) else "GAP" if set(d) == {"FAIL"} else "UNCERTAIN"


def write_csv(table, out, name):
    table.to_csv(out / name, index=False, float_format="%.8f", encoding="utf-8-sig")


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def summary_tables(x, out, legacy):
    x = x.copy()
    x["legacy_P"] = x.p_id.map(legacy)
    x["eligible_latency_ci"] = x.latency_ci_high_ms <= 100
    x["p_decision"] = decisions(x, .10)
    for size, metric in METRIC.items():
        x[f"{size}_AP_pct"] = x[metric] * 100
    p_rows = []
    for slot, g in x.groupby("p_slot"):
        best = g.sort_values(["tiny_map50_95", "D"], ascending=[False, True]).iloc[0]
        allowed = g[g.eligible_latency_ci]
        feasible = allowed.sort_values(["tiny_map50_95", "D"], ascending=[False, True]).iloc[0] if len(allowed) else None
        r = dict(p_slot=slot, legacy_P=best.legacy_P, p_id=best.p_id, features=best.p_features,
                 best_tiny_D=best.D, best_tiny_model=best.model, best_tiny_pct=best.tiny_AP_pct,
                 tiny_ci_low_pct=100*best.tiny_ci_low, tiny_ci_high_pct=100*best.tiny_ci_high,
                 best_tiny_latency_ms=best.latency_ms, confirmed_latency_Ds=int(len(allowed)),
                 best_eligible_D=feasible.D if feasible is not None else "",
                 best_eligible_tiny_pct=float(feasible.tiny_AP_pct) if feasible is not None else np.nan,
                 gap_10pct=p_decision(g.p_decision))
        for size in ("all", "small", "medium", "large"):
            b = g.sort_values([METRIC[size], "D"], ascending=[False, True]).iloc[0]
            r[f"best_{size}_D"] = b.D
            r[f"best_{size}_pct"] = b[f"{size}_AP_pct"]
        r["tiny_level"] = ("NEAR_ZERO_<1" if best.tiny_AP_pct<1 else "LOW_1_TO_3" if best.tiny_AP_pct<3 else
                           "PROMISING_3_TO_5" if best.tiny_AP_pct<5 else "NEAR_5_TO_7" if best.tiny_AP_pct<7
                           else "NEAR_7_TO_10" if best.tiny_AP_pct<10 else "POINT_GE_10")
        p_rows.append(r)
    p = pd.DataFrame(p_rows).sort_values(["best_tiny_pct","p_slot"], ascending=[False,True])
    write_csv(p, out, "P_gap_levels.csv")
    thresholds=[]
    for threshold in (1,3,5,7,10):
        label=decisions(x,threshold/100)
        by_p=pd.Series(label,index=x.index).groupby(x.p_slot).agg(p_decision)
        thresholds.append(dict(tiny_threshold_pct=threshold,point_pairs=int((x.tiny_AP_pct>=threshold).sum()),
            point_pairs_with_latency_le100=int(((x.tiny_AP_pct>=threshold)&(x.latency_ms<=100)).sum()),
            pass_pairs=int((label=="PASS").sum()), fail_pairs=int((label=="FAIL").sum()),
            uncertain_pairs=int((label=="UNCERTAIN").sum()), covered_P=int((by_p=="COVERED").sum()),
            gap_P=int((by_p=="GAP").sum()), uncertain_P=int((by_p=="UNCERTAIN").sum())))
    t=pd.DataFrame(thresholds)
    write_csv(t, out, "threshold_counts.csv")
    d_rows=[]
    for d,g in x.groupby("D"):
        first=g.iloc[0]
        r=dict(D=d,model=first.model,train_px=first.train_px,infer_px=first.infer_px,precision=first.precision,
               mode=first["mode"],mean_latency_ms=g.latency_ms.mean(),median_latency_ms=g.latency_ms.median(),
               latency_ci_pass_P=int(g.eligible_latency_ci.sum()))
        for s in METRIC:
            r[f"mean_{s}_pct"]=g[f"{s}_AP_pct"].mean()
            r[f"max_{s}_pct"]=g[f"{s}_AP_pct"].max()
            col="best_tiny_D" if s=="tiny" else f"best_{s}_D"
            r[f"top_{s}_P_count"]=int(p[col].eq(d).sum())
        d_rows.append(r)
    d=pd.DataFrame(d_rows)
    write_csv(d,out,"D_summary.csv")
    detail=["p_slot","legacy_P","p_id","p_features","D","model","train_px","infer_px","precision","mode",
            *[f"{s}_AP_pct" for s in METRIC],"tiny_ci_low","tiny_ci_high","latency_ms","latency_ci_high_ms",
            "pair_decision","source_run","source_pair"]
    for size in ("tiny","all"):
        top=x.sort_values([METRIC[size],"D","p_slot"],ascending=[False,True,True]).head(10)[detail].copy()
        top["tiny_ci_low_pct"]=top.pop("tiny_ci_low")*100
        top["tiny_ci_high_pct"]=top.pop("tiny_ci_high")*100
        write_csv(top,out,f"top10_{size}.csv")
    static = json.loads((ROOT/"main/experiments/uav_03_fmd_static_gap/coverage_rules.json").read_text())
    covered=set(sum(static["covered_levels"].values(),[]))
    features=sorted(set().union(*(set(s.split("|")) for s in p.features)))
    records=[]
    for feature in features:
        a=p[p.features.str.split("|").map(lambda f:feature in f)]
        b=p[~p.index.isin(a.index)]
        records.append(dict(feature=feature,p_count=len(a),median_best_tiny_pct=a.best_tiny_pct.median(),
            mean_best_tiny_pct=a.best_tiny_pct.mean(),median_without_pct=b.best_tiny_pct.median(),
            max_best_tiny_pct=a.best_tiny_pct.max(),p_under_1_pct=int((a.best_tiny_pct<1).sum()),
            p_ge_3_pct=int((a.best_tiny_pct>=3).sum()),p_ge_5_pct=int((a.best_tiny_pct>=5).sum())))
    write_csv(pd.DataFrame(records).sort_values("median_best_tiny_pct",ascending=False),out,"feature_level_reference.csv")
    static_sets=p.features.str.split("|").map(set)
    p_static=int(static_sets.map(lambda s:s<=covered).sum())
    stat=dict(p_count=len(p),proxy_covered_P=p_static,proxy_gap_P=len(p)-p_static,strict_normal_P=int(p.features.eq("Normal").sum()))
    contrasts=[]
    for a,b in [("D01","D09"),("D09","D05"),("D05","D15"),("D09","D10"),("D09","D11"),
                ("D01","D13"),("D12","D14"),("D12","D16"),("D12","D18"),("D18","D19"),
                ("D03","D17"),("D06","D07"),("D06","D20")]:
        left=x[x.D.eq(a)].set_index("p_slot").sort_index()
        right=x[x.D.eq(b)].set_index("p_slot").sort_index()
        if not left.checkpoint_sha256.equals(right.checkpoint_sha256):
            continue
        r=dict(from_D=a,to_D=b,n_P=len(left),from_mode=left.iloc[0]["mode"],to_mode=right.iloc[0]["mode"],
               mean_latency_change_ms=(right.latency_ms-left.latency_ms).mean())
        for size in METRIC:
            diff=right[f"{size}_AP_pct"]-left[f"{size}_AP_pct"]
            r[f"mean_{size}_change_pp"]=diff.mean()
            r[f"{size}_improved_P"]=int((diff>0).sum())
        contrasts.append(r)
    write_csv(pd.DataFrame(contrasts),out,"within_weight_contrasts.csv")
    fig,ax=plt.subplots(figsize=(12,9),layout="constrained")
    grid=x.pivot(index="p_slot",columns="D",values="tiny_AP_pct").loc[p.p_slot]
    im=ax.imshow(grid.values,cmap="viridis",vmin=0,vmax=10,aspect="auto",interpolation="nearest")
    ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=45,ha="right")
    tick=list(range(0,len(grid),5))
    ax.set_yticks(tick,grid.index[tick])
    ax.set(xlabel="Detector configuration",ylabel="P ranked by best Tiny AP",title="Round 1: Tiny AP50:95 across 100 P × 20 D")
    fig.colorbar(im,ax=ax,label="Tiny AP50:95 (%) | target 10%")
    fig.savefig(out/"tiny_gap_matrix.png",dpi=220)
    plt.close(fig)
    top=p.head(10).iloc[::-1]
    fig,axs=plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
    axs[0].barh(top.p_slot,top.best_tiny_pct,color="#397D92")
    axs[0].scatter(top.tiny_ci_high_pct,top.p_slot,s=22,color="#233346",label="95% upper bound")
    axs[0].axvline(10,color="#A43838",linestyle="--",label="Target")
    axs[0].set(xlim=(0,10.6),xlabel="Tiny AP50:95 (%)",title="Top 10 distinct P conditions")
    axs[0].legend(loc="lower right",fontsize=8)
    start=np.zeros(len(t))
    for col,name,color in (("gap_P","Gap","#A64D50"),("uncertain_P","Uncertain","#D8AF55"),("covered_P","Covered","#508E74")):
        axs[1].barh(t.tiny_threshold_pct.astype(str),t[col],left=start,label=name,color=color)
        start+=t[col].to_numpy()
    axs[1].set(xlim=(0,100),xlabel="Measured P count",ylabel="Tiny threshold (%)",title="Sensitivity at 100 ms (95% intervals)")
    axs[1].legend(loc="lower right",fontsize=8)
    fig.savefig(out/"tiny_threshold_and_near_gap.png",dpi=220)
    plt.close(fig)
    stat.update(pair_count=len(x),confirmed_gap_P=int(p.gap_10pct.eq("GAP").sum()),
                point_max_tiny_pct=float(x.tiny_AP_pct.max()),ci_max_tiny_pct=float(x.tiny_ci_high.max()*100),
                latency_pass_pairs=int(x.eligible_latency_ci.sum()),
                latency_fail_pairs=int((x.latency_ci_low_ms>100).sum()))
    return stat


def seal(out):
    paths=sorted(p for p in out.iterdir() if p.is_file() and p.name!="SHA256SUMS.txt")
    (out/"SHA256SUMS.txt").write_text("".join(f"{digest(p)}  {p.name}\n" for p in paths),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--r1",type=Path,default=R1/"round1_matrix.csv")
    args=parser.parse_args()
    plan=pd.read_csv(checked(PLAN/"pair_plan_4000.csv"))
    x=load_matrix(args.r1,"R1",plan)
    acceptance=json.loads(checked(args.r1.parent/"summary.json").read_text())
    if (acceptance["completed_pairs"]!=2000 or acceptance["status"]!="ROUND1_COMPLETE"
            or acceptance["source_plan_sha256"]!=digest(PLAN/"pair_plan_4000.csv")):
        raise ValueError("Round 1 acceptance is incomplete")
    old=pd.read_csv(checked(RUNS/"testdev_101p_5d/results/metrics.csv"))
    legacy={r.p_id:f"P{int(r.p_order):02d}" for r in old[old.analysis_group.eq("UNIFORM")].itertuples()}
    if not set(x.p_id)<=set(legacy):
        raise ValueError("Legacy P mapping is incomplete")
    args.out.mkdir(parents=True,exist_ok=False)
    stats=summary_tables(x,args.out,legacy)
    save_json(args.out/"summary.json",dict(scope="LIMITED_TEST_DEV_BENCHMARK",ap_units="percent",
        latency_scope=acceptance["latency_scope"],source_plan_sha256=digest(PLAN/"pair_plan_4000.csv"),
        round1_matrix_sha256=digest(args.r1),analysis_sha256=digest(Path(__file__)),**stats))
    seal(args.out)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
