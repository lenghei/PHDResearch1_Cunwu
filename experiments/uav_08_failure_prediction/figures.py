"""Render CPU evidence from saved predictions and verified measurements."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textwrap import fill

def main(out):
    figs=out/"figures";figs.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":150,"savefig.dpi":250,"axes.titleweight":"bold"})
    def load(n):return pd.read_csv(out/n)
    def save(fig,n,source):
        fig.text(.01,.008,source+" | VisDrone Test-dev, 1,610 images/cell; BASE_4000 (200 P × 20 D)",fontsize=7,color="#536575")
        fig.tight_layout(rect=[0,.035,1,1])
        for e in ("png","pdf"):fig.savefig(figs/(n+"."+e),bbox_inches="tight")
        plt.close(fig)
    colors=["#6584A1","#D28F56","#248C85"]
    m=load("GROUP_CV_METRICS.csv");o=m[(m.fold=="OOF")&(m["mode"]=="binary")&(m.feature_set=="M5")]
    fig,ax=plt.subplots(figsize=(8,4.4));x=np.arange(4)
    for j,method in enumerate(["Majority","Tree","RF"]):
        k=o[o.method==method].sort_values("threshold")
        ax.bar(x+(j-1)*.24,k.balanced_accuracy*100,.23,label=method,color=colors[j])
    ax.set(xticks=x,xticklabels=["3%","5%","7%","10%"],ylabel="Balanced accuracy (%)",ylim=(0,105),title="PASS / FAIL: five-fold P-group holdout")
    ax.axhline(50,c="#74828b",ls="--",lw=.8);ax.legend();save(fig,"01_classifier_comparison","GROUP_CV_METRICS.csv")
    r=load("AP_REGRESSION_METRICS.csv");r=r[(r.fold=="OOF")&(r.method=="RF")&(r.area=="tiny")].sort_values("feature_set")
    fig,axs=plt.subplots(1,2,figsize=(9,4.1))
    axs[0].bar(r.feature_set,r.MAE_pp,color=["#7895ad"]*4+["#248C85"]);axs[0].set(ylabel="Tiny AP MAE (pp)",title="Random forest AP prediction")
    for n,v in enumerate(r.MAE_pp):axs[0].text(n,v+.025,f"{v:.3f}",ha="center")
    b=m[(m.fold=="OOF")&(m["mode"]=="binary")&(m.threshold==3)&(m.method=="RF")].sort_values("feature_set")
    axs[1].bar(b.feature_set,b.balanced_accuracy*100,color=["#7895ad"]*4+["#248C85"]);axs[1].set(ylabel="Balanced accuracy (%)",title="3% oracle classification",ylim=(0,105))
    save(fig,"02_static_ablation","AP_REGRESSION_METRICS.csv; GROUP_CV_METRICS.csv; M4=FM_P+FM_D; M5=+Static")
    conf=load("CONFUSION_MATRICES.csv");fig,axs=plt.subplots(1,2,figsize=(8,4.0))
    for t,ax in zip([3,10],axs):
        s=conf[(conf.feature_set=="M5")&(conf.method=="RF")&(conf["mode"]=="binary")&(conf.threshold==t)]
        mat=s.pivot(index="actual",columns="predicted",values="n").reindex(index=["FAIL","PASS"],columns=["FAIL","PASS"]).values
        ax.imshow(mat/(mat.sum(axis=1,keepdims=True)),vmin=0,vmax=1,cmap="Blues")
        for i in range(2):
            for j in range(2):ax.text(j,i,str(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]/mat[i].sum()>.55 else "black",fontweight="bold")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["FAIL","PASS"],yticklabels=["FAIL","PASS"],xlabel="Predicted",ylabel="Measured",title=f"Tiny threshold {t}%")
    save(fig,"03_pass_fail_confusion","CONFUSION_MATRICES.csv; uncertain excluded only from binary panel")
    z=load("NEAR_ZERO_PREDICTION_RESULTS.csv");z=z[(z.feature_set=="M5")&(z.method=="RF")]
    fig,axs=plt.subplots(1,2,figsize=(8,4.1))
    for (_,s),ax in zip(z.iterrows(),axs):
        mat=np.array([[s.tn,s.fp],[s.fn,s.tp]],dtype=float);ax.imshow(mat/mat.sum(axis=1,keepdims=True),vmin=0,vmax=1,cmap="Greens")
        for i in range(2):
            for j in range(2):ax.text(j,i,int(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]/mat[i].sum()>.6 else "black",fontweight="bold")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Other","Near zero"],yticklabels=["Other","Near zero"],xlabel="Predicted",ylabel="Measured",title=f"Tiny AP < {s.threshold_pct:g}%")
    save(fig,"04_near_zero_confusion","NEAR_ZERO_PREDICTION_RESULTS.csv; full OOF cells")
    p=load("AP_PREDICTION_INTERVALS.csv");p=p[(p.feature_set=="M5")&(p.area=="tiny")&(p.method=="RF")].copy()
    fig,ax=plt.subplots(figsize=(6.8,5.0));ax.scatter(p.actual_AP_pct,p.predicted_AP_pct,s=8,alpha=.22,c="#248C85",edgecolors="none");mx=max(p.actual_AP_pct.max(),p.predicted_AP_pct.max());ax.plot([0,mx],[0,mx],ls="--",c="#555",lw=1)
    ax.set(xlabel="Measured Tiny AP50:95 (%)",ylabel="Predicted Tiny AP50:95 (%)",title="Grouped held-out AP prediction"); save(fig,"05_ap_prediction","AP_PREDICTION_INTERVALS.csv; no training-set predictions")
    fig,axs=plt.subplots(1,2,figsize=(10,4.4));s=p.sort_values("actual_AP_pct").iloc[::40].reset_index(drop=True)
    axs[0].fill_between(np.arange(len(s)),s.lower90_pct,s.upper90_pct,color="#87B4C1",alpha=.4,label="Calibrated interval")
    axs[0].plot(s.predicted_AP_pct,c="#227A88",lw=1,label="Prediction");axs[0].scatter(range(len(s)),s.actual_AP_pct,s=8,c="#CB6E4F",label="Measured")
    axs[0].set(xlabel="Sorted OOF cells (100 shown)",ylabel="Tiny AP (%)",title="90% target prediction intervals");axs[0].legend(fontsize=7)
    axs[1].hist(p.predicted_AP_pct-p.actual_AP_pct,bins=65,color="#688AA1");axs[1].axvline(0,c="#333",lw=1);axs[1].set(xlabel="Prediction error (pp)",ylabel="Cells",title="OOF error distribution")
    save(fig,"06_prediction_interval_errors","AP_PREDICTION_INTERVALS.csv; intervals are NOT image bootstrap CIs")
    c=load("PREDICTED_REGION_COUNTS.csv");s=c[(c.scope=="20D")&(c.threshold.astype(str)=="band")].sort_values("region")
    fig,ax=plt.subplots(figsize=(8,4.3));ax.bar(s.region,s.P_count,color=["#9C533E","#CE815B","#DDB16F","#91A8A8","#67A69E","#3E8D83","#23675F"])
    for i,v in enumerate(s.P_count):ax.text(i,v+150,f"{v:,}",ha="center",fontsize=8)
    ax.set(ylabel="Legal P configurations",xlabel="Best predicted Tiny AP band",title="Candidate performance regions: 46,368 P × fixed 20 D")
    ax.text(.99,.96,"L0 <0.1%; L1 <1%; L2 <3%; L3 <5%;\nL4 <7%; L5 <10%; L6 ≥10%",ha="right",va="top",transform=ax.transAxes,fontsize=8)
    save(fig,"07_predicted_legal_regions","PREDICTED_REGION_COUNTS.csv; predictions not measured prevalence")
    rules=load("FAILURE_RULES.csv");s=rules[rules.predicted_state=="FAIL"].sort_values("measured_cells",ascending=False).head(8).iloc[::-1]
    fig,ax=plt.subplots(figsize=(13,6));y=np.arange(len(s));ax.barh(y,s.actual_FAIL,color="#667C91",label="Actual FAIL");ax.barh(y,s.actual_UNCERTAIN,left=s.actual_FAIL,color="#C6AB78",label="Actual UNCERTAIN");ax.barh(y,s.actual_PASS,left=s.actual_FAIL+s.actual_UNCERTAIN,color="#3D927F",label="Actual PASS")
    ax.set(yticks=y,yticklabels=[f"{i}: "+fill(k.replace(" AND ","; "),75) for i,k in zip(s.rule_id,s.predicate)],xlabel="Fitted leaf support (cells)",title="Actual 10% decision-tree failure rules (training description)")
    ax.legend(loc="lower right");save(fig,"08_failure_rules","FAILURE_RULES.csv; fitted leaf support, not held-out accuracy")
    a=load("AUGMENTATION_SELECTION_RULES.csv");s=a[a.strategy.str.startswith("SINGLE_")].sort_values("mean_tiny_delta_pp")
    fig,ax=plt.subplots(figsize=(8,4.3));y=np.arange(len(s));ax.barh(y,s.mean_tiny_delta_pp,color="#248C85",label="Matching degradation")
    ax.scatter(s.clean_tiny_delta_pp,y,color="#C76F4D",label="Normal cost / gain",zorder=3);ax.axvline(0,c="#333",lw=.8);ax.set(yticks=y,yticklabels=[x.replace("SINGLE_","") for x in s.strategy],xlabel="Tiny AP change (pp)",title="Matched single-augmentation evidence (YOLOv8s, seed42)")
    ax.legend();save(fig,"09_augmentation_guidance","AUGMENTATION_SELECTION_RULES.csv; one epoch, matched observed selected P")
    p=load("FROZEN_PREDICTIONS.csv");p=p[p.experiment=="A"].copy();fig,ax=plt.subplots(figsize=(9,4.5))
    for j,(_,s) in enumerate(p.groupby("D")):
        x=np.arange(len(s))+(j-.5)*.27;y=s.prediction_tiny_pct.to_numpy()
        ax.errorbar(x,y,yerr=[y-s.prediction_lower90_pct.to_numpy(),s.prediction_upper90_pct.to_numpy()-y],fmt="o",capsize=3,label=s.D.iloc[0],color=colors[j])
    ax.set(xticks=np.arange(8),xticklabels=sorted(p.validation_P.unique()),ylabel="Predicted Tiny AP (%)",title="Frozen unseen-P validation predictions — not measured");ax.axhline(10,ls="--",c="#996643");ax.legend();save(fig,"10_frozen_prediction_only","FROZEN_PREDICTIONS.csv; prospective test pending")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)

