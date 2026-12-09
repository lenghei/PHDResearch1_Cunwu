"""Assess new C labels using frozen A-only models. No re-fit, no GPU."""
import argparse,sys,os,json,time,html,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,psutil
from rounds import ROOT,sha,load,dump,save,now,collect,T,LABELS
from audit import check_seal
from analysis import clsstats,ci
OLD=ROOT/"datasets/local_runs/vm53_final_severity_validation/final_validation_20261208T190000"
def main(out):
    plan=pd.read_csv(out/"ALL_100_FROZEN_DESIGN.csv");known=pd.read_csv(out/"KNOWN_P_EXCLUSION.csv");sat=pd.read_csv(out/"P_SAT_ADMISSION.csv")
    assert plan.p_features.nunique()==100 and not(set(plan.p_features)&set(known.P_features)) and len(sat)==100 and sat.SAT.all()
    assert sha(out/"ALL_100_FROZEN_DESIGN.csv")==load(out/"DESIGN_RECEIPT.json")["selection_sha"]
    fr=load(out/"round_C_freeze/PREDICTION_FREEZE.json");assert fr["sha256"]==sha(out/"round_C_freeze/predictions.csv") and fr["no_B_or_C_refit"]
    if not (out/"round_C_acceptance.json").exists() and (out/"round_C_execution/supervisor.json").exists():collect(out,"C")
    if not (out/"round_C_results.csv").exists():
        dump(out/"FINAL_C_ACCEPTANCE.json",dict(status="BLOCKED_NO_REAL_RESULTS",new_P=0,reason="No accepted worker results; no retry"));return
    real=pd.read_csv(out/"round_C_results.csv");pr=pd.read_csv(out/"round_C_freeze/predictions.csv");j=pr.merge(real,on=["round","P","D","p_features"],validate="many_to_one")
    assert j.P.nunique()==len(real) and len(real)<=100 and set(real.P)<=set(plan.validation_P)
    j["evaluation_scope"]=j.stratum.where(~j.stratum.str.startswith("BOUNDARY"),"BOUNDARY")
    sets=[("ALL",j)]+[(s,g) for s,g in j.groupby("evaluation_scope")]
    cls=[];cm=[];reg=[];near=[];oracle=[];error_rows=[]
    for scope,part in sets:
        n=part.P.nunique()
        if not n:continue
        rng=np.random.default_rng(202612091);ix=rng.integers(0,n,(1000,n))
        one=real[real.P.isin(part.P)]
        for t in T:
            for tar in ("AP","JOINT"):
                actual=one[f"{tar}_{t}"].to_numpy();v,mat=clsstats(actual,np.array(["FAIL"]*len(actual)))
                cls.append(dict(scope=scope,version="BASELINE",model="Always_FAIL",estimator="Rule",target=tar,threshold=t,**v))
                oracle.extend(dict(scope=scope,target=tar,threshold=t,state=x,n=int((actual==x).sum()),P=n) for x in LABELS)
        for (version,model,est,target),g in part.groupby(["version","model","estimator","target"]):
            if target=="Tiny_AP":
                g=g.sort_values("P");e=(g.prediction-g.tiny_map50_95_pct).to_numpy();cover=((g.lower90<=g.tiny_map50_95_pct)&(g.upper90>=g.tiny_map50_95_pct)).to_numpy();width=(g.upper90-g.lower90).to_numpy()
                row=dict(scope=scope,version=version,model=model,estimator=est,n=len(g),MAE_pp=np.mean(abs(e)),RMSE_pp=np.sqrt(np.mean(e**2)),coverage90=np.mean(cover),mean_width_pp=np.mean(width),max_error_pp=np.max(abs(e)))
                for k,v in [("MAE",abs(e)),("coverage",cover),("width",width)]:row[k+"_low"],row[k+"_high"]=ci(v[ix].mean(1))
                reg.append(row)
                for t in (.1,1.):
                    a=(g.tiny_map50_95_pct<t).to_numpy();p=(g.prediction<t).to_numpy();near.append(dict(scope=scope,version=version,model=model,estimator=est,threshold=t,n=len(a),actual_near_zero=int(a.sum()),predicted_near_zero=int(p.sum()),accuracy=np.mean(a==p),recall=np.sum(a&p)/sum(a) if sum(a) else np.nan,precision=np.sum(a&p)/sum(p) if sum(p) else np.nan,confirmed_CI_upper_below=int((g.tiny_map50_95_high_pct<t).sum())))
                if scope=="ALL":
                    for _,r in g.iterrows():error_rows.append(dict(P=r.P,p_features=r.p_features,stratum=r.stratum,model=model,estimator=est,version=version,actual_tiny_pct=r.tiny_map50_95_pct,predicted_tiny_pct=r.prediction,lower90=r.lower90,upper90=r.upper90,absolute_error_pp=abs(r.prediction-r.tiny_map50_95_pct),covered=r.lower90<=r.tiny_map50_95_pct<=r.upper90))
            else:
                for tt,q in g.groupby("threshold"):
                    q=q.sort_values("P");a=q[f"{target}_{int(tt)}"].to_numpy();p=q.predicted.to_numpy();v,m=clsstats(a,p)
                    probs=q[["prob_"+l for l in LABELS]].to_numpy(float);actual=np.column_stack([a==l for l in LABELS]);v["multiclass_brier"]=np.mean(np.sum((probs-actual)**2,axis=1));v["accuracy_low"],v["accuracy_high"]=ci((a==p)[ix].mean(1))
                    meta=dict(scope=scope,version=version,model=model,estimator=est,target=target,threshold=int(tt));cls.append({**meta,**v});cm.extend({**meta,"actual":x,"predicted":y,"n":int(m[i,k])} for i,x in enumerate(LABELS) for k,y in enumerate(LABELS))
    for n,v in [("C_REGRESSION_METRICS.csv",reg),("C_CLASSIFICATION_METRICS.csv",cls),("C_CONFUSIONS.csv",cm),("C_NEAR_ZERO.csv",near),("C_ORACLE_COUNTS.csv",oracle),("C_PREDICTION_ERRORS.csv",error_rows)]:save(out/n,v)
    old=pd.read_csv(check_seal(OLD,"prediction_regression_metrics.csv"));old=old[old["round"]=="B"].copy();old["scope"]="ALL";new=pd.DataFrame(reg);new=new[new.scope=="ALL"].copy();new["round"]="C";combined=pd.concat([old,new],ignore_index=True);save(out/"B_C_REGRESSION_COMPARISON.csv",combined)
    # Plot only sourced tables. No model changes.
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    figures=out/"figures";figures.mkdir(exist_ok=True);man=[]
    def finish(fig,idx,name,data,sources):
        stem=f"Fig{idx:02d}_{name}";p=figures/(stem+".csv");save(p,data)
        fig._suptitle.set_position((.5,.992));fig._suptitle.set_verticalalignment("top");fig.text(.5,.943,f"VisDrone Test-dev | D04 YOLO26s T1280/I1280 FP32 | C {len(real)} unseen P | 1,610 images/P | frozen A-only calibration",ha="center",va="top",fontsize=8,color="#50687C");fig.tight_layout(rect=[0,0,1,.887])
        for ext in ("png","pdf","svg"):
            f=figures/(stem+"."+ext);fig.savefig(f,dpi=300,bbox_inches="tight");man.append(dict(figure=idx,file=f.relative_to(out).as_posix(),sha256=sha(f),source_csv=p.relative_to(out).as_posix(),source_sha=sha(p),source_tables=sources))
        plt.close(fig)
    er=pd.DataFrame(error_rows);sel=er[(er.estimator=="RF")&(er.model.isin(["M1","M2"]))&(er.version=="A_CALIBRATED")]
    fig,axs=plt.subplots(1,2,figsize=(11,5.2))
    for ax,model in zip(axs,("M1","M2")):
        q=sel[sel.model==model]
        for st,g in q.groupby(q.stratum.where(~q.stratum.str.startswith("BOUNDARY"),"BOUNDARY")):
            ax.vlines(g.actual_tiny_pct,g.lower90,g.upper90,alpha=.42);ax.scatter(g.actual_tiny_pct,g.predicted_tiny_pct,s=24,label=st,alpha=.77)
        lim=max(10,q.upper90.max(),q.actual_tiny_pct.max());ax.plot([0,lim],[0,lim],"--",c="#6D7E8A");ax.set(xlabel="Actual Tiny AP (%)",ylabel="Predicted Tiny AP (%)",title=model);ax.legend(frameon=False,fontsize=7)
    fig.suptitle("Round C predictions and 90% intervals",fontweight="bold");finish(fig,1,"Prediction_vs_Measured",sel,"C_PREDICTION_ERRORS.csv")
    cc=combined[combined.estimator=="RF"].copy();cc["cohort"]=cc["round"]+" "+cc.version.map({"ORIGINAL":"original","A_CALIBRATED":"A-calibrated"});cats=["B original","B A-calibrated","C original","C A-calibrated"];fig,axs=plt.subplots(1,3,figsize=(13,4.8));x=np.arange(4)
    for ax,key,title in zip(axs,("MAE_pp","coverage90","mean_width_pp"),("MAE (pp)","90% interval coverage (%)","Mean interval width (pp)")):
        for k,(m,col) in enumerate(zip(["M0","M1","M2"],["#A9BCCE","#08847D","#C6794E"])):
            q=cc[cc.model==m].set_index("cohort").reindex(cats);ax.bar(x+(k-1)*.24,q[key]*(100 if key=="coverage90" else 1),.24,label=m,color=col)
        ax.set_xticks(x,cats,rotation=25,ha="right");ax.set_ylabel(title)
        if key=="coverage90":ax.axhline(90,ls="--",c="#788D9B");ax.set_ylim(0,105)
    axs[0].legend(frameon=False);fig.suptitle("Independent B and C validation of the same frozen calibration",fontweight="bold");finish(fig,2,"B_C_Tiny_Prediction",cc,"B_C_REGRESSION_COMPARISON.csv")
    oc=pd.DataFrame(oracle);z=oc[(oc.scope=="ALL")&(oc.target=="JOINT")];wide=z.pivot(index="threshold",columns="state",values="n").reindex(T);fig,ax=plt.subplots(figsize=(8,5));bottom=np.zeros(4)
    for label,color in [("PASS","#08847D"),("UNCERTAIN","#D1AD56"),("FAIL","#C87158")]:
        vals=wide[label].to_numpy();ax.bar(range(4),vals,bottom=bottom,label=label,color=color)
        for i,v in enumerate(vals):
            if v:ax.text(i,bottom[i]+v/2,str(v),ha="center",va="center",color="white" if label!="UNCERTAIN" else "#354356")
        bottom+=vals
    ax.set_xticks(range(4),[f"{t}%" for t in T]);ax.set(xlabel="Tiny AP threshold",ylabel="P configurations");ax.legend(frameon=False);fig.suptitle("Round C empirical joint Oracle states",fontweight="bold");finish(fig,3,"Oracle_State_Counts",z,"C_ORACLE_COUNTS.csv")
    cf=pd.DataFrame(cm);q=cf[(cf.scope=="ALL")&(cf.model=="M2")&(cf.estimator=="RF")&(cf.target=="JOINT")&(cf.threshold.isin([7,10]))];fig,axs=plt.subplots(2,2,figsize=(8.5,7))
    for ax,((ver,t),g) in zip(axs.ravel(),q.groupby(["version","threshold"])):
        m=g.pivot(index="actual",columns="predicted",values="n").reindex(index=LABELS,columns=LABELS).fillna(0);ax.imshow(m,cmap="Blues",vmin=0,vmax=max(1,m.to_numpy().max()))
        for i,k in np.ndindex(3,3):ax.text(k,i,int(m.iloc[i,k]),ha="center",va="center",color="white" if m.iloc[i,k]>.6*m.to_numpy().max() else "#25364D")
        ax.set_xticks(range(3),LABELS,rotation=25,fontsize=8);ax.set_yticks(range(3),LABELS,fontsize=8);ax.set(title=f"{ver}, threshold {t}%",xlabel="Predicted",ylabel="Actual")
    fig.suptitle("M2/RF joint classification before and after A calibration",fontweight="bold");finish(fig,4,"C_Confusion_Matrices",q,"C_CONFUSIONS.csv")
    save(out/"FIGURE_MANIFEST.csv",man)
    acc=load(out/"round_C_acceptance.json");b=load(OLD/"GPU_CAMPAIGN_COMPLETE.json");g=acc["gpu_supervisor"];total=b["GPU_seconds"]+g["worker_wall_seconds"]
    regdf=pd.DataFrame(reg);z=regdf[(regdf.scope=="ALL")&(regdf.estimator=="RF")].set_index(["model","version"]);cl=pd.DataFrame(cls);v=cl[(cl.scope=="ALL")&(cl.model=="M2")&(cl.estimator=="RF")&(cl.target=="JOINT")&(cl.threshold==7)].set_index("version")
    num=(real.tiny_map50_95_pct<1).sum();hist=load(out/"KNOWN_P_EXCLUSION_RECEIPT.json")
    report=f"""# VM53 第三轮未知P验证（Round C）
## 实际完成
- {len(real)}/100格，{len(real)*1610:,}张次，D04 YOLO26s T1280/I1280，FP32 batch1，原Test-dev全1610图及200次图像Bootstrap。
- 历史排除扫描了{hist['configuration_receipts_checked']}份现存配置记录，共排除{hist['known_unique_P']}个已知唯一P（含A/B、原主体与已知历史探索）；所选100全部SAT合法、不在已知历史集合，预测冻结先于GPU。
- 50个均匀未测P、25个低复杂度、25个预测边界；来源分别统计。目的性分层不能替代无偏均匀样本估计。
- 监督GPU {g['worker_wall_seconds']/3600:.3f} h，最高{g['peak_temp_C']}°C；A/B/C累计GPU {total/3600:.3f} h。无新训练、无模型重拟合；原8.075h已计入24h上限。
## 预测再验证
| RF模型 | C MAE (pp) | 原区间覆盖 | A校准后覆盖 | 校准后平均宽度(pp) |
|---|---:|---:|---:|---:|
"""
    for m in ("M0","M1","M2"):
        p=z.loc[(m,"ORIGINAL")];q=z.loc[(m,"A_CALIBRATED")];report+=f"| {m} | {q.MAE_pp:.3f} | {p.coverage90:.1%} | {q.coverage90:.1%} | {q.mean_width_pp:.3f} |\n"
    report+=f"""
B与C使用完全相同的A-only校准器，不使用B、C真实标签再训练。区间校准不改变点预测。7%联合Oracle M2原/校准准确率 {v.loc['ORIGINAL'].accuracy:.1%} / {v.loc['A_CALIBRATED'].accuracy:.1%}；错误实际FAIL放行 {int(v.loc['ORIGINAL'].false_PASS)} / {int(v.loc['A_CALIBRATED'].false_PASS)}。预测PASS精确率、召回率与UNCERTAIN统计见C_CLASSIFICATION_METRICS.csv。不能根据高准确率直接允许控制器放行。
## 实测边界
Tiny AP点估计<1%：{num}/{len(real)}。该统计独立于95%CI联合Oracle。
| Tiny阈值 | PASS | FAIL | UNCERTAIN |
|---|---:|---:|---:|
"""
    for t in T:
        counts=real[f"JOINT_{t}"].value_counts();report+=f"| {t}% | {counts.get('PASS',0)} | {counts.get('FAIL',0)} | {counts.get('UNCERTAIN',0)} |\n"
    report+="\n仅指D04实测状态；非全20D或全FM_D经验Gap。C是新配置独立验证而不是新图像数据集。正式RQ4局限不变。全部原始结果留档，不因结果修改门槛、重训练或增加试验。\n"
    (out/"ROUND_C_REPORT_CN.md").write_text(report,encoding="utf-8")
    (out/"ROUND_C_REPORT_EN.md").write_text(f"# Round C held-out configuration validation\n{len(real)}/100 unseen P, {1610*len(real):,} image evaluations on original 1,610-image Test-dev; same D04. Original A-only regressors/calibrators remain frozen. {hist['known_unique_P']} known P excluded, {hist['configuration_receipts_checked']} available configuration receipts inspected. Separate uniform/lower-complexity/boundary strata. Original 10% reference and 3/5/7 sensitivities. This is unseen P, not independent images or full-detector Gap validation. No training.\n",encoding="utf-8")
    dump(out/"FINAL_C_ACCEPTANCE.json",dict(status="COMPLETE_WITH_LIMITATIONS" if acc["full_pass"] else "PARTIAL_NO_RETRY",new_P=len(real),images=len(real)*1610,known_P_excluded=hist["known_unique_P"],source_configuration_receipts=hist["configuration_receipts_checked"],A_B_C_cells=200+len(real),GPU_seconds=g["worker_wall_seconds"],cumulative_GPU_seconds=total,remaining_24h_seconds=86400-total,peak_C=g["peak_temp_C"],no_B_or_C_refit=True,new_training_epochs=0,figures=4))
    # Publish only aggregates. Private configuration archive and predictions remain local.
    pub=ROOT/"main/reports/results/vm53_final_severity_validation"/out.name;pub.mkdir(parents=True,exist_ok=False)
    for n in ("C_REGRESSION_METRICS.csv","C_CLASSIFICATION_METRICS.csv","C_CONFUSIONS.csv","C_NEAR_ZERO.csv","C_ORACLE_COUNTS.csv","C_PREDICTION_ERRORS.csv","B_C_REGRESSION_COMPARISON.csv","FINAL_C_ACCEPTANCE.json","ROUND_C_REPORT_EN.md","FIGURE_MANIFEST.csv","SELECTION_STRATA.csv","P_SAT_ADMISSION.csv"):
        shutil.copy2(out/n,pub/n)
    shutil.copytree(figures,pub/"figures")
    for folder in (out,pub):
        f=folder/"SHA256SUMS.txt";lines=[f"{sha(p)}  {p.relative_to(folder).as_posix()}" for p in sorted(folder.rglob("*")) if p.is_file() and p!=f and p.suffix not in (".log",".pid")];f.write_text(chr(10).join(lines)+chr(10),encoding="utf-8")
    dest=ROOT/"datasets/reportcn/VM53_第三轮未知P验证_CN.md";assert not dest.exists();shutil.copy2(out/"ROUND_C_REPORT_CN.md",dest)
    print("Round C results sealed; report and figures ready; no Git push.",flush=True)
def wait(out):
    pid=int((out/"pipeline.pid").read_text().strip());deadline=datetime.fromisoformat(load(OLD/"PIPELINE_BUDGET.json")["deadline_utc"])
    while now()<deadline and psutil.pid_exists(pid):
        if (out/"ROUND_C_GPU_COMPLETE.json").exists() or (out/"ROUND_C_STOP.json").exists():break
        time.sleep(20)
    for _ in range(10):
        if not psutil.pid_exists(pid):break
        time.sleep(2)
    main(out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--wait",action="store_true");a=p.parse_args()
    try:wait(a.out) if a.wait else main(a.out)
    except BaseException as e:dump(a.out/"FINAL_C_ANALYSIS_STOP.json",dict(status="BLOCKED",reason=repr(e),utc=now().isoformat()));raise
