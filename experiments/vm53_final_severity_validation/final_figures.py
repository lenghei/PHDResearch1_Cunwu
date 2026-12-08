"""Paper-ready figures from accepted tables, no manually entered results."""
import argparse,shutil
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from audit import sha,V52
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white"})
def main(out):
    f=out/"FINAL_PAPER_FIGURES";f.mkdir(exist_ok=True);manifest=[]
    def read(n):return pd.read_csv(out/n)
    def save(fig,i,name,data,source,subtitle):
        stem=f"Fig{i:02d}_{name}";data.to_csv(f/(stem+".csv"),index=False,encoding="utf-8-sig");fig._suptitle.set_position((.5,.992));fig._suptitle.set_verticalalignment("top");fig.text(.5,.941,subtitle,ha="center",va="top",fontsize=8,color="#4F6575");fig.tight_layout(rect=[0,0,1,.887])
        for ext in ("png","pdf","svg"):
            p=f/(stem+"."+ext);fig.savefig(p,dpi=300,bbox_inches="tight");manifest.append(dict(figure=i,file=p.relative_to(out).as_posix(),sha256=sha(p),source_csv=(f/(stem+".csv")).relative_to(out).as_posix(),csv_sha256=sha(f/(stem+".csv")),source_table=source,generator_sha256=sha(Path(__file__))))
        plt.close(fig)
    se=read("severity_effects.csv");b=read("severity_failure_boundary.csv");d=se[se.metric=="tiny"];pcount=len(b)
    vis=f"VisDrone2019-DET Test-dev | D04 YOLO26s T1280/I1280 FP32 | {pcount} measured P, 1,610 images per cell | 200 paired image bootstrap; context support indicated"
    fig,axs=plt.subplots(3,4,figsize=(14,8.3));groups=list(d.groupby(["factor","branch"],sort=False))
    for ax,(g,q) in zip(axs.ravel(),groups):
        q=q.sort_values("ordinal");x=np.arange(len(q));ax.axhline(0,c="#808A91",lw=.7)
        for k,r in enumerate(q.itertuples()):
            ax.vlines(k,r.CI_low,r.CI_high,colors="#087F78");ax.scatter(k,r.mean_delta_pp,c="#087F78");ax.annotate(f"n={r.contexts}",(k,r.mean_delta_pp),xytext=(0,7),textcoords="offset points",ha="center",fontsize=7)
        ax.set_xticks(x,[f"{z}\n{l}" for z,l in zip(q.leaf,q.severity_label)],rotation=20,ha="right",fontsize=6);ax.set_ylabel("Δ Tiny AP (pp)");ax.set_title(g[1],loc="left")
    for ax in axs.ravel()[len(groups):]:ax.axis("off")
    fig.suptitle("Parameter severity and matched Tiny AP change",fontweight="bold");save(fig,1,"Severity_Level_Response",d,"severity_effects.csv",vis)
    d=d.sort_values("mean_delta_pp");fig,ax=plt.subplots(figsize=(10,8));y=np.arange(len(d));col=["#087F78" if n>=8 else "#C39043" if n>=5 else "#A5AFB8" for n in d.contexts]
    ax.hlines(y,d.CI_low,d.CI_high,colors=col);ax.scatter(d.mean_delta_pp,y,c=col,s=28);ax.axvline(0,c="#738393");ax.set_yticks(y,[f"{r.leaf} (n={r.contexts})" for r in d.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Matched Tiny AP50:95 change (pp)");fig.suptitle("Degradation factor effects",fontweight="bold");save(fig,2,"Factor_Effects",d,"severity_effects.csv",vis)
    inter=read("interaction_model.csv");q=inter[(inter.metric=="tiny")&(inter.contexts>=2)];mat=q.pivot(index="A",columns="B",values="DID_mean");n=q.pivot(index="A",columns="B",values="contexts").reindex_like(mat);lim=max(.1,np.nanmax(abs(mat.to_numpy())))
    fig,ax=plt.subplots(figsize=(12,8));im=ax.imshow(mat,cmap="RdBu",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto")
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=60,ha="right",fontsize=7);ax.set_yticks(range(len(mat)),mat.index,fontsize=7)
    for i in range(len(mat)):
        for j in range(len(mat.columns)):
            if np.isfinite(mat.iloc[i,j]):ax.text(j,i,f"{mat.iloc[i,j]:+.1f}\n({int(n.iloc[i,j])})",ha="center",va="center",fontsize=6,color="white" if abs(mat.iloc[i,j])>.6*lim else "#203040")
    fig.colorbar(im,label="Four-corner interaction DID (pp)",shrink=.7);fig.suptitle("Matched degradation combinations (n ≥ 2 backgrounds)",fontweight="bold");save(fig,3,"Combination_Interactions",q,"interaction_model.csv",vis)
    q=b.sort_values("tiny_pct",ascending=False);fig,axs=plt.subplots(1,2,figsize=(12,5))
    for label,g in q.groupby("cohort"):axs[0].scatter(g.active_factors,g.tiny_pct,s=13,alpha=.65,label=label)
    axs[0].set(xlabel="Active degradation factors (not a severity score)",ylabel="Tiny AP50:95 (%)");axs[0].legend(frameon=False);axs[1].plot(np.arange(1,len(q)+1),q.tiny_pct,c="#087F78");axs[1].set(xlabel="Measured P rank",ylabel="Tiny AP50:95 (%)")
    for ax in axs:
        for t in (1,3,5,7,10):ax.axhline(t,c="#81909F",ls="--",lw=.65)
    fig.suptitle("Measured performance and failure boundaries",fontweight="bold");save(fig,4,"Failure_Boundary",q,"severity_failure_boundary.csv",vis)
    if (out/"ap_prediction_intervals.csv").exists():
        z=read("ap_prediction_intervals.csv");z=z[(z.model=="M2")&(z.estimator=="RF")];z=z[(z["round"]=="A")&(z.version=="ORIGINAL")|(z["round"]=="B")&(z.version=="A_CALIBRATED")];fig,ax=plt.subplots(figsize=(7.5,6))
        for rnd,g in z.groupby("round"):
            ax.vlines(g.tiny_map50_95_pct,g.lower90,g.upper90,colors="#91ADBA" if rnd=="A" else "#C5956C",alpha=.35);ax.scatter(g.tiny_map50_95_pct,g.prediction,label=f"Round {rnd} (n={len(g)})",s=22,alpha=.7)
        lim=max(10,z.upper90.max(),z.tiny_map50_95_pct.max());ax.plot([0,lim],[0,lim],c="#677786",ls="--");ax.set(xlabel="Measured Tiny AP (%)",ylabel="Frozen predicted Tiny AP (%)");ax.legend(frameon=False);fig.suptitle("Frozen predictions and 90% prediction intervals",fontweight="bold");save(fig,5,"Predicted_Observed",z,"ap_prediction_intervals.csv","VisDrone Test-dev | D04 | 1,610 images/P | A original; B A-only calibrated, no B tuning; same images")
        ap=read("prediction_regression_metrics.csv");ap=ap[(ap.estimator=="RF")];fig,axs=plt.subplots(1,3,figsize=(12,4.4));ap["cohort"]=ap["round"]+" "+ap.version.str.replace("A_CALIBRATED","Calibrated").str.replace("ORIGINAL","Original");cats=list(dict.fromkeys(ap.cohort));x=np.arange(len(cats))
        for ax,metric,yl in zip(axs,["MAE_pp","coverage90","mean_width_pp"],["MAE (pp)","90% interval coverage (%)","Width (pp)"]):
            for j,(m,color) in enumerate([("M0","#9DB8CB"),("M1","#087F78"),("M2","#CC8758")]):
                g=ap[ap.model==m].set_index("cohort").reindex(cats);ax.bar(x+(j-1)*.25,g[metric]*(100 if metric=="coverage90" else 1),.24,label=m,color=color)
            ax.set_xticks(x,cats,rotation=24,ha="right");ax.set_ylabel(yl)
            if metric=="coverage90":ax.axhline(90,c="#607B8E",ls="--");ax.set_ylim(0,110)
        axs[0].legend(frameon=False);fig.suptitle("Round A and B calibration assessment",fontweight="bold");save(fig,6,"Round_A_B_Comparison",ap,"prediction_regression_metrics.csv","D04 | frozen M0/M1/M2 RF point predictions | 1,610 images/P; purposeful strata | comparison on B with and without A-only calibration")
        cm=read("prediction_confusion_matrices.csv");cm=cm[(cm.model=="M2")&(cm.estimator=="RF")&(cm.target=="JOINT")&(cm.threshold.isin([7,10]))];cm["cohort"]=cm["round"]+" "+cm.version;groups=list(cm.groupby(["cohort","threshold"]));fig,axs=plt.subplots(2,max(1,int(np.ceil(len(groups)/2))),figsize=(11,6),squeeze=False)
        labs=["FAIL","PASS","UNCERTAIN"]
        for ax,((coh,t),g) in zip(axs.ravel(),groups):
            mat=g.pivot(index="actual",columns="predicted",values="n").reindex(index=labs,columns=labs).fillna(0);ax.imshow(mat,cmap="Blues",vmin=0,vmax=max(1,mat.to_numpy().max()))
            for i in range(3):
                for j in range(3):ax.text(j,i,int(mat.iloc[i,j]),ha="center",va="center",color="white" if mat.iloc[i,j]>.6*mat.to_numpy().max() else "#223344")
            ax.set_xticks(range(3),labs,rotation=25,fontsize=7);ax.set_yticks(range(3),labs,fontsize=7);ax.set_title(f"{coh}, τ={t}%");ax.set_xlabel("Predicted");ax.set_ylabel("Observed")
        for ax in axs.ravel()[len(groups):]:ax.axis("off")
        fig.suptitle("M2/RF joint Oracle confusion matrices",fontweight="bold");save(fig,7,"Confusion_Matrices",cm,"prediction_confusion_matrices.csv","VisDrone Test-dev | D04 | 95% paired image CI and 100 ms latency Oracle | 7% sensitivity and original 10% primary")
    if (out/"uavdt_actual_results.csv").exists():
        u=read("uavdt_actual_results.csv");q=u[(u.area=="all")&(u.group.isin(["weather","altitude"]))];fig,axs=plt.subplots(1,2,figsize=(11,4.8))
        for ax,kind in zip(axs,["weather","altitude"]):
            g=q[q.group==kind];x=np.arange(len(g));ax.bar(x,g.AP50_95_pct,color="#087F78",width=.55);ax.vlines(x,g.AP50_95_low,g.AP50_95_high,colors="#30465A");ax.set_xticks(x,[f"{v.condition}\n{v.sequences} seq, {v.images:,} frames" for v in g.itertuples()]);ax.set_ylabel("Vehicle COCO-style AP50:95 (%)");ax.set_title(kind.title(),loc="left")
        fig.suptitle("External UAVDT real conditions",fontweight="bold");save(fig,8,"UAVDT_Real_Condition_AP",q,"uavdt_actual_results.csv","UAVDT official labeled DET test | D04 shared vehicle | 20 sequences, 16,592 frames | 200 sequence-cluster bootstrap; supplemental COCO-style metric")
    else:
        q=read("UAVDT_CONDITION_PERFORMANCE.csv");q=q[q.group.isin(["weather","altitude"])];fig,ax=plt.subplots(figsize=(9,4.8));x=np.arange(len(q));ax.bar(x,q.AP70_pct,color="#087F78");ax.vlines(x,q.AP70_CI_low,q.AP70_CI_high,colors="#30465A");ax.set_xticks(x,[f"{r.condition}\n{r.sequence_count} seq" for r in q.itertuples()]);ax.set_ylabel("Official-equivalent AP70 (%)");fig.suptitle("UAVDT official-equivalent vehicle AP",fontweight="bold");save(fig,8,"UAVDT_Real_Condition_AP",q,"UAVDT_CONDITION_PERFORMANCE.csv","UAVDT whole DET test; D04; 20 sequences/16,592 frames; sequence-cluster 95% CI")
    q=read("uavdt_rule_transfer.csv");q=q[q.real_group.isin(["weather","altitude"])];fig,ax=plt.subplots(figsize=(8.5,4));y=np.arange(len(q));ax.axvline(0,c="#777");ax.hlines(y,q.CI_low,q.CI_high,colors="#BA8057");ax.scatter(q.AP70_difference_pp,y,c="#BA8057");ax.set_yticks(y,[f"{r.real_condition} vs {r.reference}\n{r.related_VD_factor}: approximate only" for r in q.itertuples()]);ax.set_xlabel("Real vehicle AP70 difference (pp)");fig.suptitle("Qualitative transfer of degradation-related observations",fontweight="bold");save(fig,9,"Real_Synthetic_Crosswalk",q,"uavdt_rule_transfer.csv","UAVDT 20 sequences / 16,592 frames | D04 | sequence clusters | numeric FM_P mapping unavailable, predicted Oracle ABSTAIN")
    g=read("RQ4_GAP_PORTFOLIO_COUNTS.csv");g=g[g.scope=="AP_ONLY"];fig,axs=plt.subplots(1,2,figsize=(11,4.8));colors={"COVERED":"#087F78","GAP":"#C66B4B","UNCERTAIN":"#D3B266"}
    for ax,t in zip(axs,[7,10]):
        q=g[g.threshold==t];x=np.arange(len(q));bot=np.zeros(len(q))
        for c,cl in colors.items():ax.bar(x,q[c],bottom=bot,color=cl,label=c);bot+=q[c].to_numpy()
        ax.set_xticks(x,["Original 20D","Plus CONTROL","Plus all arms"],rotation=20,ha="right");ax.set_ylabel("P configurations");ax.set_title(f"Tiny AP τ={t}% (AP-only)")
    axs[0].legend(frameon=False);fig.suptitle("Observed Gap transitions with targeted augmentation",fontweight="bold");save(fig,10,"RQ4_Gap_Transitions",g,"RQ4_GAP_PORTFOLIO_COUNTS.csv","VisDrone Test-dev | 11 selected P, 17 one-epoch arms, 189 post-training cells | 1,610 images/pair, 95% image intervals; not 200P closure")
    pd.DataFrame(manifest).to_csv(out/"FIGURE_MANIFEST.csv",index=False,encoding="utf-8-sig");print("Figures complete:",len(manifest)//3,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
