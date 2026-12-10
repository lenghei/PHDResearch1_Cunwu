"""Evaluate frozen Tiny/Large predictions and seal genuine 500-P results. CPU only."""
import argparse,sys,os,json,time,html,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,psutil
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/"main/experiments/vm53_final_severity_validation"))
from rounds import T,LABELS,sha,load,dump,save,read,now
from analysis import clsstats,ci
from run_500 import collect
def scope(st):
    return "TINY_BOUNDARY" if st.startswith("TINY_BOUNDARY") else "LARGE_QUINTILES" if st.startswith("LARGE_PREDICTED_QUINTILE") else st
def main(out):
    plan=read(out/"ALL_500_FROZEN_DESIGN.csv");known=read(out/"KNOWN_P_EXCLUSION.csv");sat=read(out/"P_SAT_ADMISSION.csv")
    assert len(plan)==plan.p_features.nunique()==len(sat)==500 and not(set(plan.p_features)&set(known.P_features))
    f=out/"round_D_freeze";fr=load(f/"PREDICTION_FREEZE.json")
    assert fr["sha256"]==sha(f/"predictions.csv") and fr["tiny_oracle_sha"]==sha(f/"Tiny_oracle_predictions.csv") and fr["no_new_outcomes"]
    if not (out/"round_D_acceptance.json").exists() and (out/"round_D_execution/supervisor.json").exists():collect(out,"D")
    if not (out/"round_D_results.csv").exists():
        dump(out/"FINAL_ACCEPTANCE.json",dict(status="BLOCKED_NO_REAL_RESULTS",new_P=0,reason="No accepted pairs; no retry"));return
    real=pd.read_csv(out/"round_D_results.csv");pr=pd.read_csv(f/"predictions.csv");cr=pd.read_csv(f/"Tiny_oracle_predictions.csv")
    j=pr.merge(real,on=["P","p_features"],validate="many_to_one",suffixes=("","_real"));assert j.P.nunique()==len(real)
    j["eval_scope"]=j.stratum.map(scope);j["actual_AP_pct"]=np.where(j["size"]=="tiny",j.tiny_map50_95_pct,j.large_map50_95_pct);j["error_pp"]=j.predicted_AP_pct-j.actual_AP_pct;j["covered90"]=(j.lower90_pct<=j.actual_AP_pct)&(j.upper90_pct>=j.actual_AP_pct);j["interval_width_pp"]=j.upper90_pct-j.lower90_pct
    rows=[];err=[];rngseed=20261209500
    for name,part in [("ALL",j)]+list(j.groupby("eval_scope")):
        n=part.P.nunique();rng=np.random.default_rng(rngseed);ix=rng.integers(0,n,(1000,n))
        for (size,model,est,ver),g in part.groupby(["size","model","estimator","version"]):
            g=g.sort_values("P");e=g.error_pp.to_numpy();cover=g.covered90.to_numpy();w=g.interval_width_pp.to_numpy()
            z=dict(scope=name,size=size,model=model,estimator=est,version=ver,n=len(g),MAE_pp=np.mean(abs(e)),RMSE_pp=np.sqrt(np.mean(e**2)),bias_pp=np.mean(e),max_abs_error_pp=np.max(abs(e)),coverage90=np.mean(cover),mean_width_pp=np.mean(w),within_1pp=np.mean(abs(e)<=1),within_3pp=np.mean(abs(e)<=3),within_5pp=np.mean(abs(e)<=5))
            for k,v in (("MAE",abs(e)),("coverage",cover),("width",w)):z[k+"_low"],z[k+"_high"]=ci(v[ix].mean(1))
            z["scope_note"]="Uniform subgroup drawn from remaining known valid space; other strata purposeful; same 1610 images, descriptive P-bootstrap"
            rows.append(z)
    reg=pd.DataFrame(rows);save(out/"TINY_LARGE_PREDICTION_METRICS.csv",reg)
    cols=["P","p_features","stratum","eval_scope","size","model","estimator","version","predicted_AP_pct","lower90_pct","upper90_pct","actual_AP_pct","error_pp","covered90","interval_width_pp","receipt_sha256"]
    save(out/"PREDICTION_ERROR_DETAILS.csv",j[cols])
    # Actual measured full-size table; only Tiny inherits established Oracle thresholds.
    meta=pd.read_csv(out/"SELECTION_STRATA.csv")[["P","stratum","active_factors"]];actual=real.merge(meta,on="P",validate="one_to_one");actual["scope"]=actual.stratum.map(scope)
    save(out/"ACTUAL_500P_SIZE_METRICS.csv",actual.drop(columns=["source_pair"],errors="ignore"))
    cls=[];cm=[];oc=[];na=[]
    cj=cr.merge(real,on="P",validate="many_to_one");cj["eval_scope"]=cj.stratum.map(scope)
    for name,part in [("ALL",cj)]+list(cj.groupby("eval_scope")):
        n=part.P.nunique();rng=np.random.default_rng(rngseed);ix=rng.integers(0,n,(1000,n))
        realpart=real[real.P.isin(part.P)].sort_values("P")
        for t in T:
            for tar in ("AP","JOINT"):
                a=realpart[f"{tar}_{t}"].to_numpy()
                v,m=clsstats(a,np.array(["FAIL"]*len(a)));cls.append(dict(scope=name,model="Always_FAIL",estimator="Rule",version="BASELINE",target=tar,threshold=t,**v))
                for st in LABELS:oc.append(dict(scope=name,target=tar,threshold=t,state=st,n=int((a==st).sum()),P=n))
        for (model,est,ver,tar,t),q in part.groupby(["model","estimator","version","target","threshold"]):
            q=q.sort_values("P");a=q[f"{tar}_{int(t)}"].to_numpy();p=q.predicted.to_numpy();v,m=clsstats(a,p);v["accuracy_low"],v["accuracy_high"]=ci((a==p)[ix].mean(1));v["multiclass_brier"]=np.mean(np.sum((q[["prob_"+x for x in LABELS]].to_numpy()-np.column_stack([a==x for x in LABELS]))**2,axis=1))
            k=dict(scope=name,model=model,estimator=est,version=ver,target=tar,threshold=int(t));cls.append({**k,**v})
            for i,x in enumerate(LABELS):
                for z,y in enumerate(LABELS):cm.append({**k,"actual":x,"predicted":y,"n":int(m[i,z])})
    for n,v in [("TINY_CLASSIFICATION_METRICS.csv",cls),("TINY_CONFUSION_MATRICES.csv",cm),("TINY_ORACLE_COUNTS.csv",oc)]:save(out/n,v)
    strata=[]
    for name,g in [("ALL",actual)]+list(actual.groupby("scope")):
        for area in ("all","tiny","small","medium","large"):
            v=g[f"{area}_map50_95_pct"];strata.append(dict(scope=name,area=area,P=len(g),mean_pct=v.mean(),median_pct=v.median(),p10=v.quantile(.1),p90=v.quantile(.9),min_pct=v.min(),max_pct=v.max(),point_below_1=int((v<1).sum())))
    save(out/"SIZE_DISTRIBUTIONS.csv",strata)
    # Professional figures; plot data is machine-exported and retained.
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    figs=out/"figures";figs.mkdir(exist_ok=True);manifest=[]
    sub=f"VisDrone Test-dev | D04 YOLO26s T1280/I1280 FP32 | {len(real)} unseen P | 1,610 images/P | frozen before GPU"
    def plot(fig,idx,name,data,src):
        stem=f"Fig{idx:02d}_{name}";p=figs/(stem+".csv");save(p,data);fig._suptitle.set_position((.5,.992));fig._suptitle.set_verticalalignment("top");fig.text(.5,.943,sub,ha="center",va="top",fontsize=8,color="#53677B");fig.tight_layout(rect=[0,0,1,.89])
        for ext in ("png","pdf","svg"):
            q=figs/(stem+"."+ext);fig.savefig(q,dpi=300,bbox_inches="tight");manifest.append(dict(figure=idx,file=q.relative_to(out).as_posix(),sha256=sha(q),source_csv=p.relative_to(out).as_posix(),source_csv_sha=sha(p),source_table=src))
        plt.close(fig)
    # M1 and M2 point/interval scatter for both sizes.
    x=j[(j.estimator=="RF")&(j.model.isin(["M1","M2"]))&(j.version=="A_CALIBRATED")];fig,axs=plt.subplots(2,2,figsize=(11,9))
    colors={"UNIFORM_UNSEEN":"#819FB5","LOWER_COMPLEXITY":"#00877A","TINY_BOUNDARY":"#C6824B","LARGE_QUINTILES":"#80599C"}
    for ax,(size,model) in zip(axs.ravel(),[(s,m) for s in ("tiny","large") for m in ("M1","M2")]):
        z=x[(x["size"]==size)&(x.model==model)]
        for st,g in z.groupby("eval_scope"):ax.vlines(g.actual_AP_pct,g.lower90_pct,g.upper90_pct,color=colors.get(st,"gray"),alpha=.10,lw=.8);ax.scatter(g.actual_AP_pct,g.predicted_AP_pct,s=10,alpha=.65,color=colors.get(st,"gray"),label=st)
        lim=max(z.actual_AP_pct.max(),z.upper90_pct.max(),1);ax.plot([0,lim],[0,lim],ls="--",c="#687985");ax.set(xlabel=f"Actual {size.title()} AP50:95 (%)",ylabel=f"Predicted {size.title()} AP50:95 (%)",title=f"{size.title()} / {model}")
    axs[0,0].legend(frameon=False,fontsize=7);fig.suptitle("Frozen size-specific predictions on unseen P",fontweight="bold");plot(fig,1,"Tiny_Large_Predicted_Observed",x[cols],"PREDICTION_ERROR_DETAILS.csv")
    q=reg[(reg.scope=="ALL")&(reg.estimator=="RF")];fig,axs=plt.subplots(2,3,figsize=(13,8))
    for i,s in enumerate(("tiny","large")):
        z=q[q["size"]==s];xp=np.arange(3)
        for ax,key,title in zip(axs[i],("MAE_pp","coverage90","mean_width_pp"),("MAE (pp)","90% interval coverage (%)","Interval width (pp)")):
            for k,(ver,col) in enumerate((("ORIGINAL","#A8BFCD"),("A_CALIBRATED","#0B887A"))):
                v=z[z.version==ver].set_index("model").reindex(["M0","M1","M2"]);ax.bar(xp+(k-.5)*.3,v[key]*(100 if key=="coverage90" else 1),.3,color=col,label=ver)
            ax.set_xticks(xp,["M0","M1","M2"]);ax.set_ylabel(title);ax.set_title(s.title())
            if key=="coverage90":ax.axhline(90,ls="--",c="#64788B");ax.set_ylim(0,105)
    axs[0,0].legend(frameon=False,fontsize=7);fig.suptitle("Point accuracy and frozen A-only interval calibration",fontweight="bold");plot(fig,2,"Prediction_Calibration_Comparison",q,"TINY_LARGE_PREDICTION_METRICS.csv")
    q=reg[(reg.estimator=="RF")&(reg.version=="A_CALIBRATED")&(reg.scope!="ALL")];fig,axs=plt.subplots(2,2,figsize=(12,8));scopes=list(q.scope.unique());xp=np.arange(len(scopes))
    for i,s in enumerate(("tiny","large")):
        z=q[q["size"]==s]
        for ax,key,l in zip(axs[i],("MAE_pp","coverage90"),("MAE (pp)","Interval coverage (%)")):
            for k,(m,col) in enumerate(zip(["M0","M1","M2"],["#A8BFCD","#0B887A","#C6824B"])):
                v=z[z.model==m].set_index("scope").reindex(scopes);ax.bar(xp+(k-1)*.25,v[key]*(100 if key=="coverage90" else 1),.24,color=col,label=m)
            ax.set_xticks(xp,[v.replace("_"," ") for v in scopes],rotation=25,ha="right",fontsize=7);ax.set_ylabel(l);ax.set_title(s.title())
            if key=="coverage90":ax.axhline(90,ls="--",c="#677A8C")
    axs[0,0].legend(frameon=False);fig.suptitle("Prediction errors by sampling stratum",fontweight="bold");plot(fig,3,"Stratified_Prediction_Errors",q,"TINY_LARGE_PREDICTION_METRICS.csv")
    fig,ax=plt.subplots(figsize=(9,6))
    for st,g in actual.groupby("scope"):ax.scatter(g.tiny_map50_95_pct,g.large_map50_95_pct,label=st,color=colors.get(st,"gray"),alpha=.7,s=17)
    ax.set(xlabel="Measured Tiny AP50:95 (%)",ylabel="Measured Large AP50:95 (%)");ax.legend(frameon=False,fontsize=8);fig.suptitle("Measured Tiny versus Large AP across unseen configurations",fontweight="bold");plot(fig,4,"Actual_Tiny_Large_500P",actual.drop(columns=["source_pair"],errors="ignore"),"ACTUAL_500P_SIZE_METRICS.csv")
    ocdf=pd.DataFrame(oc);z=ocdf[(ocdf.scope=="ALL")&(ocdf.target=="JOINT")];w=z.pivot(index="threshold",columns="state",values="n").reindex(T);fig,ax=plt.subplots(figsize=(8,5));bottom=np.zeros(4)
    for state,color in (("PASS","#08847D"),("UNCERTAIN","#D1AD56"),("FAIL","#C87158")):
        v=w[state].to_numpy();ax.bar(range(4),v,bottom=bottom,label=state,color=color)
        for i,j0 in enumerate(v):
            if j0:ax.text(i,bottom[i]+j0/2,str(j0),ha="center",va="center",fontsize=9,color="#263444" if state=="UNCERTAIN" else "white")
        bottom+=v
    ax.set_xticks(range(4),[f"{t}%" for t in T]);ax.set(xlabel="Tiny AP threshold",ylabel="Measured P configurations");ax.legend(frameon=False);fig.suptitle("Tiny AP empirical joint Oracle (D04 only)",fontweight="bold");plot(fig,5,"Tiny_Oracle_Thresholds",z,"TINY_ORACLE_COUNTS.csv")
    # Parameter-level associated size performance: descriptive observed means, not causal contrasts.
    leaves=pd.read_csv(out/"parameter_severity_mapping.csv");rows=[]
    for leaf in leaves.leaf:
        g=actual[actual.p_features.map(lambda x:leaf in x.split("|"))]
        if len(g)==0:continue
        rows.append(dict(leaf=leaf,P=len(g),tiny_mean_pct=g.tiny_map50_95_pct.mean(),large_mean_pct=g.large_map50_95_pct.mean(),tiny_median_pct=g.tiny_map50_95_pct.median(),large_median_pct=g.large_map50_95_pct.median(),scope="Observed feature membership, not causal matched effect; other features vary"))
    q=pd.DataFrame(rows).sort_values("large_mean_pct");save(out/"FEATURE_SIZE_ASSOCIATIONS.csv",q);fig,ax=plt.subplots(figsize=(9,8));y=np.arange(len(q));ax.scatter(q.tiny_mean_pct,y,c="#07847B",label="Tiny");ax.scatter(q.large_mean_pct,y,c="#C68758",label="Large");ax.hlines(y,q.tiny_mean_pct,q.large_mean_pct,colors="#BAC6D0",lw=.8);ax.set_yticks(y,[f"{r.leaf} (n={r.P})" for r in q.itertuples()]);ax.set_xlabel("Mean measured AP50:95 (%)");ax.legend(frameon=False);fig.suptitle("Size-specific observed performance by degradation leaf",fontweight="bold");plot(fig,6,"Feature_Size_Associations",q,"FEATURE_SIZE_ASSOCIATIONS.csv")
    save(out/"FIGURE_MANIFEST.csv",manifest)
    a0=load(out/"round_D_acceptance.json");g=a0["gpu_supervisor"];hist=load(out/"KNOWN_P_EXCLUSION_RECEIPT.json");acc=load(out/"PROJECT_AUTHORIZATION.json")
    d0=reg[(reg.scope=="ALL")&(reg.estimator=="RF")].set_index(["size","model","version"])
    report=f"""# VM54 500P 未知配置 Tiny 与 Large AP预测
## 实际完成
- 全新未知P {len(real)}/500，图像张次 {len(real)*1610:,}，使用同一D04 YOLO26s T1280/I1280 FP32、原VisDrone Test-dev 1610图及200图像Bootstrap。
- 排除{hist['known_unique_P']}个历史唯一P，扫描{hist['configuration_receipts_checked']}份可用配置记录，全部500P经FlamaPy SAT校验；与之前A/B/C 300P零重叠。
- 250均匀、125低复杂度、75 Tiny预测边界、50 Large预测五分位。所有选样、预测及模型SHA在首次GPU前冻结。
- Tiny沿用已冻结预测器及A-only校准；Large同模型族，用历史4000格中的160P组训练、40P组原区间校准和A轮100P的D04区间校准；B/C/新500真实标签不进入模型。
- GPU监督耗时 {g['worker_wall_seconds']/3600:.3f} h、最高{g['peak_temp_C']}°C；专项48小时独立账本，旧账本不重置。零YOLO训练。
## Tiny/Large点预测及区间
| Size | Model | MAE(pp) | RMSE(pp) | 原始90%覆盖 | A校准后覆盖 | 校准区间平均宽度(pp) |
|---|---|---:|---:|---:|---:|---:|
"""
    for s in ("tiny","large"):
        for m in ("M0","M1","M2"):
            old=d0.loc[(s,m,"ORIGINAL")];new=d0.loc[(s,m,"A_CALIBRATED")];report+=f"| {s} | {m} | {new.MAE_pp:.3f} | {new.RMSE_pp:.3f} | {old.coverage90:.1%} | {new.coverage90:.1%} | {new.mean_width_pp:.3f} |\n"
    report+="\n区间校准只改变宽度，不改变点预测。均匀子样本与针对性子样本分开统计，详细见 TINY_LARGE_PREDICTION_METRICS.csv。所有AP为0–100尺度，差值pp。Large不新增未经研究计划确认的通过阈值。\n\n## 实测Tiny状态\n| 阈值 | PASS | FAIL | UNCERTAIN |\n|---|---:|---:|---:|\n"
    for t in T:
        n=real[f"JOINT_{t}"].value_counts();report+=f"| {t}% | {n.get('PASS',0)} | {n.get('FAIL',0)} | {n.get('UNCERTAIN',0)} |\n"
    report+=f"\nTiny点AP<1%：{int((real.tiny_map50_95_pct<1).sum())}/{len(real)}。该范围为D04、非完整20D经验Gap。Large和Tiny的风险大小不同；分尺寸结果及逐P预测误差在CSV中。真实图像仍是同一Test-dev，不是独立图像；目的性样本不能用于无偏全空间估计。未修改任何冻结模型或门槛。\n"
    (out/"VM54_500P_TINY_LARGE_REPORT_CN.md").write_text(report,encoding="utf-8")
    (out/"VM54_500P_REPORT_EN.md").write_text(f"# VM54 — 500 unseen P size-specific prediction validation\n{len(real)}/500; {len(real)*1610:,} image evaluations, same D04 and VisDrone Test-dev. Tiny frozen original models and A calibration; new Large models fitted on primary 160 P groups (40 original calibration groups), A-only interval calibration. No B/C/new outcomes used. 250 uniform, 125 lower-complexity, 75 Tiny boundary, 50 Large predicted quintiles. Separate cohort metrics; not independent images or full-space Gap. See evidence CSVs.\n",encoding="utf-8")
    dump(out/"FINAL_ACCEPTANCE.json",dict(status="COMPLETE_WITH_LIMITATIONS" if a0["full_pass"] else "PARTIAL_NO_RETRY",new_P=len(real),images=len(real)*1610,GPU_seconds=g["worker_wall_seconds"],remaining_special_GPU_seconds=acc["GPU_budget_seconds"]-g["worker_wall_seconds"],peak_C=g["peak_temp_C"],old_GPU_budget_reset=False,new_YOLO_epochs=0,figures=6,known_P_exclusion=hist["known_unique_P"],source_model_freeze_sha=sha(f/"PREDICTION_FREEZE.json"),no_B_C_new_refit=True))
    pub=ROOT/"main/reports/results/vm54_tiny_large_unseen_validation"/out.name;pub.mkdir(parents=True,exist_ok=False)
    names=["TINY_LARGE_PREDICTION_METRICS.csv","PREDICTION_ERROR_DETAILS.csv","ACTUAL_500P_SIZE_METRICS.csv","TINY_CLASSIFICATION_METRICS.csv","TINY_CONFUSION_MATRICES.csv","TINY_ORACLE_COUNTS.csv","SIZE_DISTRIBUTIONS.csv","FEATURE_SIZE_ASSOCIATIONS.csv","SELECTION_STRATA.csv","P_SAT_ADMISSION.csv","LARGE_MODEL_CALIBRATION.csv","FINAL_ACCEPTANCE.json","VM54_500P_REPORT_EN.md","FIGURE_MANIFEST.csv"]
    for n in names:shutil.copy2(out/n,pub/n)
    shutil.copytree(figs,pub/"figures")
    # Code and frozen source provenance.
    dump(out/"SOURCE_PROVENANCE.json",dict(code={p.name:sha(p) for p in sorted(CODE.glob("*.py"))},design_sha=sha(out/"ALL_500_FROZEN_DESIGN.csv"),predictions_sha=fr["sha256"],large_model_sha=fr["large_bundle_sha256"],authorization_sha=sha(out/"PROJECT_AUTHORIZATION.json"),source_A_calibration_sha=fr["A_calibrator_sha"]))
    for folder in (out,pub):
        f=folder/"SHA256SUMS.txt";lines=[f"{sha(p)}  {p.relative_to(folder).as_posix()}" for p in sorted(folder.rglob("*")) if p.is_file() and p!=f and p.suffix not in (".log",".pid")];f.write_text(chr(10).join(lines)+chr(10),encoding="utf-8")
    dest=ROOT/"datasets/reportcn/VM54_500P_Tiny_Large预测验证_CN.md";assert not dest.exists();shutil.copy2(out/"VM54_500P_TINY_LARGE_REPORT_CN.md",dest)
    print("VM54 CPU evidence sealed. 500-point Tiny/Large prediction report and paper figures generated.",flush=True)
def wait(out):
    pid=int((out/"pipeline.pid").read_text().strip());deadline=datetime.fromisoformat(load(out/"PROJECT_AUTHORIZATION.json")["deadline_utc"])
    while now()<deadline and psutil.pid_exists(pid):
        if (out/"GPU_CAMPAIGN_COMPLETE.json").exists() or (out/"GPU_CAMPAIGN_STOP.json").exists():break
        time.sleep(30)
    for _ in range(10):
        if not psutil.pid_exists(pid):break
        time.sleep(2)
    main(out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--wait",action="store_true");a=p.parse_args()
    try:wait(a.out) if a.wait else main(a.out)
    except BaseException as e:dump(a.out/"ANALYSIS_STOP.json",dict(status="BLOCKED",reason=repr(e),utc=now().isoformat()));raise
