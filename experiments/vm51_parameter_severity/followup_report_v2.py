"""Analyze only accepted followup cells and update cumulative matched severity evidence."""
import argparse,json,shutil,html,subprocess
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inventory import *
from contrasts import PRIORITY,ci
from continue_plan import TARGET,SEVERE
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#27354A","text.color":"#27354A","pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white"})
def main(out,parent,source,publish=False):
    assert not (out/"SHA256SUMS.txt").exists()
    oldacc=load(parent/"FINAL_ACCEPTANCE.json");sup=load(source/"supplemental_execution/supervisor.json")
    plan=read(source/"supplemental_freeze/FROZEN_MATCHED_PLAN.csv");newP=set(plan.validation_P)
    master=read(source/"MASTER_EVIDENCE_INDEX.csv");new=master[(master.cohort=="SUPPLEMENTAL_D04")&master.P.isin(newP)].copy()
    assert len(new)<=len(plan)==10 and new.D.eq("D04").all() and new.valid_UVL.all()
    accepted=len(new);assert accepted==len(list((source/"supplemental_execution/pairs").glob("*/COMPLETE.json")))
    newcost=float(sup["worker_wall_seconds"]);cumulative=oldacc["supervisor_gpu_wall_seconds"]+newcost
    assert cumulative<=28800 and oldacc["additional_P"]+accepted<=40
    status=plan[["validation_P","p_features","numeric_recipe_json","p_recipe_sha256","checkpoint_sha256","D"]].rename(columns={"validation_P":"P"})
    met=["P","D","tiny_pct","tiny_low_pct","tiny_high_pct","AP_pct","AP50_pct","AR_pct","small_pct","medium_pct","large_pct","latency_ms","AP_7","AP_10","JOINT_7","JOINT_10","source_receipt_sha256","predictions_sha256","gt_sha256"]
    status=status.merge(new[met],on=["P","D"],how="left",validate="one_to_one");status["status"]=np.where(status.source_receipt_sha256.notna(),"COMPLETE","NOT_COMPLETED");save(status,out/"FINAL_FOLLOWUP_CELL_RESULTS.csv")
    # Full new cumulative coverage, preserving prior 30-cell evidence as a separate sealed source.
    a=read(parent/"P_LEVEL_COVERAGE_AUDIT.csv");b=read(source/"P_LEVEL_COVERAGE_AUDIT.csv")
    x=a[a.scope=="SUPPLEMENTED_D04"][["leaf","matched_contexts"]].rename(columns={"matched_contexts":"before_contexts"})
    y=b[b.scope=="SUPPLEMENTED_D04"][["leaf","matched_contexts","coverage","factor","severity_label","uvl_attributes"]].rename(columns={"matched_contexts":"after_contexts"})
    lev=y.merge(x,on="leaf");lev["additional_contexts"]=lev.after_contexts-lev.before_contexts;save(lev,out/"FINAL_LEVEL_COVERAGE_CHANGE.csv")
    a=read(parent/"P_INTERACTION_COVERAGE_AUDIT.csv");b=read(source/"P_INTERACTION_COVERAGE_AUDIT.csv")
    a=a[(a.scope=="SUPPLEMENTED_D04")&a.priority];b=b[(b.scope=="SUPPLEMENTED_D04")&b.priority]
    cc=b[["A","B","complete_contexts","coverage"]].rename(columns={"complete_contexts":"after_contexts"}).merge(a[["A","B","complete_contexts"]].rename(columns={"complete_contexts":"before_contexts"}),on=["A","B"])
    cc["additional_contexts"]=cc.after_contexts-cc.before_contexts;cc["pair"]=cc.A+" × "+cc.B
    inter=read(source/"P_PAIR_INTERACTION_EFFECTS.csv");s=inter[(inter.D=="D04")&(inter.metric=="tiny")][["A","B","mean","CI_low","CI_high","P_contexts"]]
    cc["pair_key"]=cc.apply(lambda t:"|".join(sorted([t.A,t.B])),axis=1)
    s["pair_key"]=s.apply(lambda t:"|".join(sorted([t.A,t.B])),axis=1)
    cc=cc.merge(s.drop(columns=["A","B"]),on="pair_key",how="left",validate="one_to_one")
    assert cc.loc[cc.after_contexts>0,["mean","CI_low","CI_high","P_contexts"]].notna().all().all()
    assert (cc.P_contexts==cc.after_contexts).all()
    cc["target5_reached"]=cc.after_contexts>=5;save(cc,out/"FINAL_PRIORITY_INTERACTION_UPDATE.csv")
    mf=read(source/"P_MATCHED_CONTRAST_AUDIT.csv");md=mf[(mf.D=="D04")&(mf.metric=="tiny")& (mf.P0.isin(newP)|mf.P1.isin(newP))].copy();save(md,out/"FOLLOWUP_NEW_MATCHED_MAIN_EFFECTS.csv")
    ids=read(source/"P_DOMINANT_FACTOR_ANALYSIS.csv");z=ids[(ids.D=="D04")&ids[["P0","PA","PB","PAB"]].isin(newP).any(axis=1)].copy();save(z,out/"FOLLOWUP_NEW_COMPLETE_INTERACTION_BLOCKS.csv")
    # Conditional 200 shared-image bootstrap CIs for the actually added comparisons.
    arr=np.load(source/"BOOTSTRAP_DRAWS.npz")["draws"];by={r.source_receipt_sha256:r for r in master.itertuples()}
    eff=[]
    for leaf,g in md.groupby("leaf"):
        dr=np.array([arr[int(by[r.factor_receipt].draw_row),0]-arr[int(by[r.baseline_receipt].draw_row),0] for r in g.itertuples()]);l,h=ci(dr.mean(axis=0))
        eff.append(dict(leaf=leaf,added_contexts=g.context.nunique(),mean_delta_pp=g.delta_pp.mean(),ci_low_pp=l,ci_high_pp=h,scope="Newly completed exact D04 removal/addition contrasts only; conditional image CI"))
    ef=pd.DataFrame(eff);save(ef,out/"FOLLOWUP_NEW_FACTOR_SUMMARY.csv")
    f=read(source/"P_FACTOR_EFFECTS.csv");f=f[(f.D=="D04")&(f.metric=="tiny")].copy();pr=read(parent/"P_FACTOR_EFFECTS.csv");pr=pr[(pr.D=="D04")&(pr.metric=="tiny")]
    severe=f[f.leaf.isin(SEVERE)][["leaf","P_contexts","mean","CI_low","CI_high","coverage"]].merge(pr[["leaf","P_contexts","mean","CI_low","CI_high"]],on="leaf",suffixes=("_cumulative","_prior"),how="left")
    save(severe,out/"FINAL_SEVERE_LEVEL_EFFECT_UPDATE.csv")
    # Frozen previously trained models, no parameter fitting at any point in this followup.
    fp=read(source/"FROZEN_FOLLOWUP_PREDICTIONS.csv");freeze=load(source/"FOLLOWUP_PREDICTION_FREEZE.json")
    assert sha(source/"FROZEN_FOLLOWUP_PREDICTIONS.csv")==freeze["prediction_sha256"]
    pred=fp.merge(new[["P","D","tiny_pct","tiny_low_pct","tiny_high_pct","source_receipt_sha256"]],on=["P","D"],validate="many_to_one")
    pred["abs_error_pp"]=abs(pred.predicted_tiny_pct-pred.tiny_pct);pred["interval_covered"]=(pred.tiny_pct>=pred.prediction_low90_pct)&(pred.tiny_pct<=pred.prediction_high90_pct);save(pred,out/"FOLLOWUP_FROZEN_PREDICTION_RESULTS.csv")
    priorpred=read(parent/"SUPPLEMENTAL_FROZEN_PREDICTION_RESULTS.csv");stats=[]
    for cohort,tab in [("FIRST_30",priorpred),("FOLLOWUP_10",pred),("CUMULATIVE_40",pd.concat([priorpred,pred],ignore_index=True))]:
        for (m,e),g in tab.groupby(["model","estimator"]):
            stats.append(dict(cohort=cohort,model=m,estimator=e,P=g.P.nunique(),MAE_pp=g.abs_error_pp.mean(),RMSE_pp=np.sqrt((g.abs_error_pp**2).mean()),interval_coverage=g.interval_covered.mean(),interval_width_pp=(g.prediction_high90_pct-g.prediction_low90_pct).mean(),scope="Coverage-selected P; same Test-dev images; no refit; not an independent random test"))
    ps=pd.DataFrame(stats);save(ps,out/"FINAL_40P_PREDICTION_COMPARISON.csv")
    # Preserve source hashes and usable data behind new figures.
    fdir=out/"figures";fdir.mkdir(exist_ok=True);manifest=[]
    def figure(fig,stem,data,inputs,caption):
        datafile=fdir/(stem+".csv");data.to_csv(datafile,index=False,encoding="utf-8-sig")
        for ext in ("png","pdf","svg"):
            p=fdir/(stem+"."+ext);fig.savefig(p,bbox_inches="tight",pad_inches=.18,dpi=300)
            manifest.append(dict(file=p.relative_to(out).as_posix(),sha256=sha(p),data=datafile.relative_to(out).as_posix(),data_sha256=sha(datafile),source=";".join(inputs),source_sha256=";".join(sha(out/n if (out/n).is_file() else source/n) for n in inputs),generator_sha256=sha(Path(__file__)),caption=caption))
        plt.close(fig)
    n40=30+accepted;nd=200+28+n40
    cc=cc.sort_values(["after_contexts","pair"])
    fig,ax=plt.subplots(figsize=(11,5.8));yy=np.arange(len(cc));ax.barh(yy-.17,cc.before_contexts,.34,label="Before followup",color="#9AB2C8");ax.barh(yy+.17,cc.after_contexts,.34,label="After followup",color="#007E80")
    ax.axvline(5,ls="--",color="#BA5A31",label="Operational target: 5");ax.axvline(8,ls=":",color="#7E8795",label="Preferred: 8");ax.set_yticks(yy,cc.pair);ax.set_xlabel("Distinct complete matched backgrounds");ax.legend(frameon=False,loc="lower right");ax.set_title("Interaction coverage after the final matched-corner followup",loc="left");ax.text(0,1.02,f"Test-dev | D04 YOLO26s T1280/I1280 | 1,610 images/cell | {nd} measured D04 P; {n40} new P cumulative",transform=ax.transAxes,fontsize=8)
    for j,r in enumerate(cc.itertuples()):ax.text(r.after_contexts+.08,j+.17,str(r.after_contexts),va="center",fontsize=8)
    ax.set_xlim(0,max(9,cc.after_contexts.max()+1))
    figure(fig,"Fig01_Final_Interaction_Coverage",cc,["FINAL_PRIORITY_INTERACTION_UPDATE.csv"],"Matched P contexts, not number of detector cells. Target 5 is an operational coverage guideline, not formal power.")
    h=severe.sort_values("mean_cumulative");fig,ax=plt.subplots(figsize=(11,6.4));y=np.arange(len(h));ax.axvline(0,color="#7F8795",lw=.7)
    for i,r in enumerate(h.itertuples()):
        ax.hlines(i-.14,r.CI_low_prior,r.CI_high_prior,color="#8CAAC5",lw=1.2);ax.scatter(r.mean_prior,i-.14,color="#8CAAC5",marker="o",s=25,label="Prior" if i==0 else None)
        ax.hlines(i+.14,r.CI_low_cumulative,r.CI_high_cumulative,color="#007E80",lw=1.4);ax.scatter(r.mean_cumulative,i+.14,color="#007E80",marker="D",s=27,label="Cumulative" if i==0 else None)
    ax.set_yticks(y,[f"{r.leaf} ({int(r.P_contexts_prior)} → {int(r.P_contexts_cumulative)})" for r in h.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Matched Tiny AP50:95 difference (pp), 95% paired-image CI");ax.legend(frameon=False);ax.set_title("Severe parameter-level evidence before and after followup",loc="left");ax.text(0,1.02,f"Test-dev | D04 | 1,610 images/cell | {nd} P in candidate scope | bracket: matched contexts",transform=ax.transAxes,fontsize=8)
    figure(fig,"Fig02_Severe_Parameter_Effects",h,["FINAL_SEVERE_LEVEL_EFFECT_UPDATE.csv"],"Different sets of contexts before and after; conditional image intervals, not population causal comparison.")
    # Three under-supported interaction families and every observed background.
    select={frozenset(x) for x in TARGET};h=cc[cc.apply(lambda r:frozenset([r.A,r.B]) in select,axis=1)].copy()
    detail=ids[(ids.D=="D04")&ids.apply(lambda r:frozenset([r.A,r.B]) in select,axis=1)].copy()
    fig,ax=plt.subplots(figsize=(11,4.8));y=np.arange(len(h))
    for j,r in enumerate(h.itertuples()):
        g=detail[detail.apply(lambda v:frozenset([v.A,v.B])==frozenset([r.A,r.B]),axis=1)];ax.scatter(g.interaction_pp,np.full(len(g),j),s=25,facecolor="none",edgecolor="#A1AEBB")
        ax.hlines(j,r.CI_low,r.CI_high,color="#007E80",lw=2);ax.scatter(r.mean,j,marker="D",color="#007E80",s=45)
    ax.axvline(0,ls="--",color="#88919C");ax.set_yticks(y,[f"{r.pair}  (n={int(r.after_contexts)})" for r in h.itertuples()]);ax.set_xlabel("Interaction DID, AB − A − B + 0 (pp)");ax.set_title("Three previously under-supported interactions",loc="left");ax.text(0,1.02,f"Test-dev | D04 | 1,610 images/cell | {nd} P | diamond: mean, line: conditional 95% image CI",transform=ax.transAxes,fontsize=8)
    figure(fig,"Fig03_Updated_Three_Interaction_Effects",h,["FINAL_PRIORITY_INTERACTION_UPDATE.csv","P_DOMINANT_FACTOR_ANALYSIS.csv"],"Each open point is one complete matched background. Positive DID is not evidence of physical compensation.")
    fig,axs=plt.subplots(1,2,figsize=(11,4.7));p=pred[(pred.model=="M2")&(pred.estimator=="RF")].sort_values("predicted_tiny_pct")
    ax=axs[0];xx=np.arange(len(p));ax.vlines(xx,p.prediction_low90_pct,p.prediction_high90_pct,color="#9AB2C8",lw=2,label="90% interval");ax.scatter(xx,p.predicted_tiny_pct,color="#007E80",label="Predicted");ax.scatter(xx,p.tiny_pct,color="#BA5533",marker="x",label="Observed");ax.set_xticks(xx,p.P,rotation=45);ax.set_ylabel("Tiny AP (%)");ax.set_title("A  Frozen M2 RF vs followup observations");ax.legend(frameon=False,fontsize=8)
    q=ps[(ps.estimator=="RF")&(ps.cohort.isin(["FIRST_30","FOLLOWUP_10","CUMULATIVE_40"]))];ax=axs[1];xx=np.arange(3)
    for j,(m,color) in enumerate([("M0","#9AB2C8"),("M1","#007E80"),("M2","#BC603A")]):
        v=q[q.model==m].set_index("cohort").reindex(["FIRST_30","FOLLOWUP_10","CUMULATIVE_40"]);ax.bar(xx+(j-1)*.25,v.MAE_pp,.25,label=m,color=color)
    ax.set_xticks(xx,["First 30","Followup 10","All 40"]);ax.set_ylabel("MAE (pp)");ax.set_title("B  Previously frozen Random Forest models");ax.legend(frameon=False)
    fig.suptitle("Configuration-holdout prediction — no refit",fontweight="bold");fig.text(.5,.94,"VisDrone Test-dev 1,610 images/cell | D04 | coverage-selected P | same image population",ha="center",fontsize=8);fig.tight_layout(rect=[0,0,1,.91])
    figure(fig,"Fig04_Frozen_Followup_Predictions",pred,["FOLLOWUP_FROZEN_PREDICTION_RESULTS.csv","FINAL_40P_PREDICTION_COMPARISON.csv"],"No new model training; predictions frozen before new GPU work. Prior 30 and followup 10 are separately reported.")
    save(manifest,out/"FIGURE_MANIFEST.csv")
    # concise report with actual numbers auto-extracted
    def table(df,columns):
        d=df[columns]
        def fmt(x):return "NA" if pd.isna(x) else f"{x:.3f}" if isinstance(x,float) else str(x).replace("|"," / ")
        return "| "+" | ".join(columns)+" |\n| "+" | ".join(["---"]*len(columns))+" |\n"+"\n".join("| "+" | ".join(fmt(x) for x in r)+" |" for r in d.itertuples(index=False,name=None))
    report=f"""# VM51 最终10P补充实验（分析核验修订）

## 实际执行
本修订仅纠正派生表的A/B列顺序连接：交互使用无序参数对，所有8项均已核对支持背景数与效应。原10格测量、原始预测、权重、Bootstrap、监督记录和v1封存均保持不变；未启动GPU。
- 本次 {accepted}/10 个新P × D04，{accepted*1610:,}图像张次，监督耗时 {newcost/60:.2f} 分钟，峰温 {sup['peak_temp_C']}°C，停止原因 {sup.get('stop_reason')}。
- 累计新增 {n40}P，GPU {cumulative/3600:.3f} 小时；原上限40P、8h，原48h项目截止不延长。无重新训练、无原4000格或60格重跑、无重试。
- 新P使用覆盖优化（MILP），只依据缺失合法四角点与严重参数对照，不以AP筛选；原UVL、checkpoint、FP32 I1280、Test-dev 1610、200次共享图像Bootstrap不变。

## 1. 三项不足交互的实际新增覆盖
{table(cc[cc.apply(lambda r:frozenset([r.A,r.B]) in select,axis=1)],['pair','before_contexts','after_contexts','additional_contexts','mean','CI_low','CI_high'])}

累计8项中达到5个独立P背景的有 {int(cc.target5_reached.sum())}/8。仍不足的条件保留为探索性或证据不足，不强称已经充分覆盖。实际新增{len(z)}个D04完整交互背景（含其他偶然补齐的组合），匹配单因素{len(md)}条。

## 2. 严重等级的累计单因素证据
{table(severe,['leaf','P_contexts_prior','P_contexts_cumulative','mean_cumulative','CI_low_cumulative','CI_high_cumulative','coverage'])}

均值由严格匹配的同背景对照得出，95%区间是相同图像的配对重采样；不是全空间自然环境的配置分布。

## 3. 冻结模型预测比较（无重训）
{table(ps[(ps.estimator=='RF')],['cohort','model','P','MAE_pp','RMSE_pp','interval_coverage'])}

## 4. 结论与停止
原4000格20D经验Gap仍有效，10%主门槛与3/5/7%敏感性不变。新增40P只有D04，不能据此宣称完整20D经验Gap或正式RQ4闭合。UAVDT、100轮正式重训仍不在本次任务范围。原40P上限内补充任务结束，封存，不再追加。
"""
    (out/"FINAL_FOLLOWUP_REPORT_CN.md").write_text(report,encoding="utf-8")
    (out/"FINAL_FOLLOWUP_REPORT_EN.md").write_text(f"# Final VM51 matched-corner followup\n\nAccepted {accepted}/10 new D04 cells; {accepted*1610:,} Test-dev image evaluations; {newcost/60:.2f} minutes supervised GPU; peak {sup['peak_temp_C']} C. Cumulative {n40} new P, no new training, no original matrix reruns.\n\n"+table(cc,['pair','before_contexts','after_contexts','mean','CI_low','CI_high'])+"\n\n"+table(ps[ps.estimator=='RF'],['cohort','model','P','MAE_pp','RMSE_pp','interval_coverage'])+"\n\nOnly D04 supplements; no full20D gap claim. Frozen models were not fitted on followup outcomes. Operational context targets remain unmet for some pairs.\n",encoding="utf-8")
    now=datetime.now(timezone.utc)
    meta=dict(status="COMPLETED_WITH_LIMITATIONS" if accepted==10 else "PARTIAL_NO_RETRY",parent_run=parent.name,source_followup_run=source.name,analysis_revision="V2_CANONICAL_UNORDERED_PAIR_JOIN",followup_P=accepted,followup_images=accepted*1610,followup_GPU_wall_s=newcost,peak_C=sup["peak_temp_C"],stop_reason=sup.get("stop_reason"),cumulative_P=n40,cumulative_GPU_wall_s=cumulative,remaining_P=40-n40,original_GPU_cap_s=28800,original_project_deadline=(datetime.fromisoformat(oldacc["started_utc"])+__import__("datetime").timedelta(hours=48)).isoformat(),sealed_utc=now.isoformat(),new_training_epochs=0,original_matrix_rerun=0,project_scope="D04 only; 20D Gap unchanged",target5_reached=int(cc.target5_reached.sum()),figures=4)
    jsonout(out/"FINAL_ACCEPTANCE.json",meta)
    head=subprocess.check_output(["git","-C",str(ROOT/"main"),"rev-parse","HEAD"],text=True).strip()
    evidence=[dict(kind="FOLLOWUP_V1_SEAL",path=str(source/"SHA256SUMS.txt"),sha256=sha(source/"SHA256SUMS.txt"),git_HEAD=head),dict(kind="PARENT_SEAL",path=str(parent/"SHA256SUMS.txt"),sha256=sha(parent/"SHA256SUMS.txt"),git_HEAD=head),dict(kind="PARENT_MODEL",path=str(parent/"secondary_predictions/MODEL_BUNDLE.joblib"),sha256=sha(parent/"secondary_predictions/MODEL_BUNDLE.joblib"),git_HEAD=head)]
    for r in new.itertuples():evidence.append(dict(kind="NEW_RAW_RECEIPT",path=str(Path(r.source_path)/"COMPLETE.json"),sha256=r.source_receipt_sha256,git_HEAD=head))
    for f in sorted(Path(__file__).parent.glob("*.py")):evidence.append(dict(kind="CODE",path=f.relative_to(ROOT).as_posix(),sha256=sha(f),git_HEAD=head))
    for f in sorted(out.rglob("*")):
        if f.is_file() and not ("supplemental_execution" in f.parts and "pairs" in f.parts):evidence.append(dict(kind="OUTPUT",path=f.relative_to(out).as_posix(),sha256=sha(f),git_HEAD=head))
    save(evidence,out/"FINAL_EVIDENCE_INDEX.csv")
    images="".join(f'<section><h2>{Path(r.file).stem}</h2><img src="{r.file}" style="width:100%"><p>{html.escape(r.caption)}</p><a href="{r.data}">CSV</a></section>' for r in pd.DataFrame(manifest).itertuples() if r.file.endswith(".png"))
    (out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>VM51 followup</title><main style="max-width:1200px;margin:auto;font-family:system-ui"><h1>VM51 final matched-corner followup</h1><p><a href="FINAL_FOLLOWUP_REPORT_CN.md">Chinese report</a> · <a href="FINAL_FOLLOWUP_REPORT_EN.md">English report</a></p>'+images+"</main>",encoding="utf-8")
    def seal(p):
        files=sorted(f for f in p.rglob("*") if f.is_file() and f.name!="SHA256SUMS.txt");(p/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.relative_to(p).as_posix()}\n" for f in files),encoding="utf-8");return len(files)
    if publish:
        public=ROOT/"main/reports/results/vm51_parameter_severity"/out.name;public.mkdir(parents=True,exist_ok=False)
        for n in ("FINAL_FOLLOWUP_CELL_RESULTS.csv","FINAL_LEVEL_COVERAGE_CHANGE.csv","FINAL_PRIORITY_INTERACTION_UPDATE.csv","FINAL_SEVERE_LEVEL_EFFECT_UPDATE.csv","FINAL_40P_PREDICTION_COMPARISON.csv","FINAL_FOLLOWUP_REPORT_EN.md","FINAL_ACCEPTANCE.json","FIGURE_MANIFEST.csv","FOLLOWUP_NEW_FACTOR_SUMMARY.csv"):shutil.copy2(out/n,public/n)
        shutil.copytree(fdir,public/"figures");print("Public seal",seal(public))
        cn=ROOT/"datasets/reportcn/VM51_最终10P补充实验_核验修订_CN.md";assert not cn.exists();shutil.copy2(out/"FINAL_FOLLOWUP_REPORT_CN.md",cn)
    print("Local seal",seal(out),json.dumps(meta),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--publish-local",action="store_true");a=p.parse_args();main(a.out,a.parent,a.source,a.publish_local)
