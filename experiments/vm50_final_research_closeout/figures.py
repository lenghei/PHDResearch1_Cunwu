"""Publication figures from sealed measurements. No inference or fitting."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from raw_audit import ROOT,RUN,sha,write
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
COL={"COVERED":"#007D79","PASS":"#007D79","GAP":"#A23D40","FAIL":"#A23D40","UNCERTAIN":"#E2A83B"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#243247","text.color":"#243247","axes.edgecolor":"#718196","pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"})
def main(out):
    d=out/"figures";d.mkdir(exist_ok=True);manifest=[]
    def read(n):return pd.read_csv(out/n)
    def save(fig,num,name,data,sources,caption):
        stem=f"Fig{num:02d}_{name}";csv=d/(stem+".csv")
        data.to_csv(csv,index=False)
        for ext in ("png","pdf","svg"):
            p=d/(stem+"."+ext);fig.savefig(p,dpi=300,bbox_inches="tight",pad_inches=.2)
            manifest.append(dict(figure=f"Fig.{num:02d}",file=p.relative_to(out).as_posix(),sha256=sha(p),data=csv.relative_to(out).as_posix(),data_sha256=sha(csv),source=";".join(sources),source_sha256=";".join(sha(Path(s)) for s in sources),generator_sha256=sha(Path(__file__)),caption=caption))
        plt.close(fig)
    def local(n):return str(out/n)
    def title(fig,t,sub):fig.suptitle(t,fontsize=15,fontweight="bold",y=1.025);fig.text(.5,.985,sub,ha="center",va="top",fontsize=9,color="#516075")
    def stacked(ax,table,labels):
        at=np.arange(len(table));left=np.zeros(len(table))
        for status in ("COVERED","GAP","UNCERTAIN"):
            z=table[status].to_numpy();ax.barh(at,z,left=left,color=COL[status],label=status,height=.65)
            for i,(l,x) in enumerate(zip(left,z)):
                if x>0:ax.text(l+x/2,i,str(int(x)),ha="center",va="center",fontsize=8,color="white" if status!="UNCERTAIN" else "#243247",fontweight="bold")
            left+=z
        ax.set_yticks(at,labels);ax.invert_yaxis();ax.set_xlabel("Configurations (P)");ax.legend(loc="lower center",bbox_to_anchor=(.5,-.28),ncol=3,frameon=False)
    m=read("MODEL_COUNTS.csv");z=read("STATIC_LOGICAL_COUNTS.csv")
    fig,axs=plt.subplots(1,2,figsize=(9,4.8),gridspec_kw={"width_ratios":[1.3,1]})
    vals=m.valid_configurations;axs[0].barh(["FM_P","FM_D"],vals,color=["#007D79","#4B6C9E"]);axs[0].set_xscale("log");axs[0].set_xlim(1e4,1.7e6);axs[0].set_xlabel("Logical configurations (log scale)");axs[0].invert_yaxis()
    for i,r in m.iterrows():axs[0].text(r.valid_configurations*1.08,i,f"{r.valid_configurations:,}",va="center",fontweight="bold")
    axs[0].set_title("A  Legal configuration space",loc="left")
    info=np.array([m.leaf_count,m.cross_tree_constraints]).T
    x=np.arange(2);axs[1].bar(x-.18,info[:,0],.36,color="#4B6C9E",label="Leaf features");axs[1].bar(x+.18,info[:,1],.36,color="#E2A83B",label="Cross-tree constraints")
    axs[1].set_xticks(x,m.model);axs[1].set_ylim(0,42);axs[1].set_title("B  Model structure",loc="left")
    for bars in axs[1].containers:axs[1].bar_label(bars)
    axs[1].legend(frameon=False);fig.tight_layout(rect=[0,0,1,.9])
    title(fig,"Variability models and legal spaces","FlamaPy BDD count | 844 training projections; 200 P × 20 D measured, not exhaustive")
    save(fig,1,"configuration_spaces",m,[local("MODEL_COUNTS.csv")],"Exact logical counts; runnable coverage is separate.")
    b=read("BASE_4000_AUDITED_METRICS.csv");b["tiny_pct"]=100*b.tiny_map50_95
    dmap=read("FINAL_MODEL_AUDIT.csv").set_index("D")
    rank=b.groupby("p_slot").tiny_pct.max().sort_values(ascending=False).index
    mat=b.pivot(index="p_slot",columns="D",values="tiny_pct").loc[rank]
    dlabels=[f"{x}  {dmap.loc[x,'model']} / I{dmap.loc[x,'infer_px']} {dmap.loc[x,'precision']}" for x in mat.columns]
    fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(mat,aspect="auto",cmap="viridis",norm=PowerNorm(.45,vmin=0,vmax=max(10,float(mat.max().max()))),interpolation="nearest")
    ticks=np.arange(0,200,20);ax.set_yticks(ticks,[rank[i] for i in ticks]);ax.set_xticks(np.arange(20),dlabels,rotation=72,ha="right",fontsize=7);ax.set_ylabel("P ranked by best measured Tiny AP");fig.colorbar(im,ax=ax,label="Tiny AP50:95 (%)",shrink=.78)
    title(fig,"Tiny-object performance across 4,000 measured pairs","VisDrone2019-DET Test-dev (1,610 images/pair) | 200 P × 20 D | original-coordinate size bins")
    fig.tight_layout(rect=[0,0,1,.96]);save(fig,2,"tiny_heatmap",b[["p_slot","p_features","D","model","infer_px","precision","strategy","tiny_pct","tiny_ci_low","tiny_ci_high","source_receipt_sha256"]],[local("BASE_4000_AUDITED_METRICS.csv"),local("FINAL_MODEL_AUDIT.csv")],"Power-normalized colors to show the low-AP tail; D IDs are exact measured settings.")
    q=b.loc[b.groupby("p_slot").tiny_pct.idxmax(),["p_slot","p_features","D","tiny_pct","tiny_ci_low","tiny_ci_high"]].set_index("p_slot").loc[rank].reset_index()
    def pstate(s):return "COVERED" if "PASS" in set(s) else ("GAP" if set(s)=={"FAIL"} else "UNCERTAIN")
    for t in (3,5,7,10):
        for oracle in ("AP","JOINT"):q[oracle+"_"+str(t)]=q.p_slot.map(b.groupby("p_slot")[oracle+"_"+str(t)].agg(pstate))
    q["rank"]=np.arange(1,201);q.to_csv(out/"P_BEST_AP_BOUNDARY.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={"width_ratios":[1.3,1]})
    ax=axs[0];ax.fill_between(q["rank"],100*q.tiny_ci_low,100*q.tiny_ci_high,color="#BCD0E0",alpha=.65,label="Selected best D: 95% image CI");ax.plot(q["rank"],q.tiny_pct,color="#244D73",lw=1.5)
    for t in (3,5,7,10):ax.axhline(t,color="#7F8691",ls="--",lw=.75);ax.text(201,t,f"{t}%",va="center",fontsize=8)
    ax.set(xlabel="P rank (best point estimate)",ylabel="Best Tiny AP50:95 (%)",xlim=(1,208));ax.legend(frameon=False,fontsize=8);ax.set_title("A  Best observed performance",loc="left")
    counts=read("FINAL_GAP_COUNT.csv").query("scope=='BASE200P_20D' and oracle=='JOINT'");stacked(axs[1],counts,[f"{t}%" for t in counts.threshold]);axs[1].set_title("B  Latency-constrained Oracle",loc="left")
    title(fig,"Empirical performance boundary on the sampled P space","Test-dev 1,610 images | 20 D per P | 95% image CI, 100 ms cached latency | mixed recorded hardware")
    fig.tight_layout(rect=[0,0,1,.93]);save(fig,3,"empirical_boundary",q,[local("BASE_4000_AUDITED_METRICS.csv"),local("FINAL_GAP_COUNT.csv")],"Pointwise CI of the best observed D is descriptive; not selection-adjusted.")
    feats=read("FMP_FEATURE_GENERATOR_AUDIT.csv").feature;rr=[]
    for f in feats:
        g=q[q.p_features.str.split("|",regex=False).apply(lambda x:f in x)]
        for t in (7,10):
            ct=g["JOINT_"+str(t)].value_counts()
            rr.append(dict(feature=f,threshold=t,P=len(g),COVERED=ct.get("COVERED",0),GAP=ct.get("GAP",0),UNCERTAIN=ct.get("UNCERTAIN",0)))
    fdata=pd.DataFrame(rr);fig,axs=plt.subplots(1,2,figsize=(11,9),sharey=True)
    order=fdata.query("threshold==7").assign(gap_ratio=lambda x:x.GAP/x.P).sort_values(["gap_ratio","feature"],ascending=[False,True]).feature
    for ax,t in zip(axs,(7,10)):
        g=fdata.query("threshold==@t").set_index("feature").loc[order]
        y=np.arange(len(g));left=np.zeros(len(g))
        for s in ("COVERED","GAP","UNCERTAIN"):
            z=100*g[s]/g.P.replace(0,np.nan);ax.barh(y,z,left=left,color=COL[s],height=.72,label=s);left+=z.fillna(0).to_numpy()
        ax.set_yticks(y,g.index);ax.set_xlim(0,112);ax.set_xlabel("Observed P share (%)");ax.set_title(f"Tiny threshold {t}%")
        for i,n in enumerate(g.P):ax.text(101,i,f"n={n}",va="center",fontsize=7)
    axs[0].invert_yaxis();axs[1].legend(loc="lower center",bbox_to_anchor=(.5,-.1),ncol=3,frameon=False)
    title(fig,"Degradation feature presence and measured Gap","200 P × 20 D | Test-dev 1,610 images/pair | 100 ms | overlapping features, not causal effects")
    fig.tight_layout(rect=[0,0,1,.95]);save(fig,4,"feature_gap_distribution",fdata,[local("BASE_4000_AUDITED_METRICS.csv"),local("FMP_FEATURE_GENERATOR_AUDIT.csv")],"Features co-occur; sample sizes are displayed and support is unequal.")
    st=read("STATIC_EMPIRICAL_RELATION.csv");fig,axs=plt.subplots(1,2,figsize=(10,4.6),sharey=True)
    for ax,t in zip(axs,(7,10)):
        g=st.query("threshold==@t and oracle=='JOINT'").copy();x=np.arange(len(g));bottom=np.zeros(len(g))
        for s in ("PASS","FAIL","UNCERTAIN"):
            val=100*g[s]/g.n;ax.bar(x,val,bottom=bottom,color=COL[s],label=s,width=.6)
            for i,(v,bot,c) in enumerate(zip(val,bottom,g[s])):
                if v>7:ax.text(i,bot+v/2,str(c),ha="center",va="center",color="white" if s!="UNCERTAIN" else "#243247",fontweight="bold")
            bottom+=val
        ax.set_xticks(x,[f"{s.replace('STATIC_','').title()}\n(n={n:,})" for s,n in zip(g.static_group,g.n)]);ax.set_ylim(0,100);ax.set_title(f"Tiny threshold {t}%")
    axs[0].set_ylabel("Measured cell share (%)");axs[1].legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.22),ncol=3)
    title(fig,"Static coverage versus empirical Oracle states","4,000 pairs | 18-configuration static proxy | 95% Tiny AP CI and 100 ms | Test-dev")
    fig.tight_layout(rect=[0,0,1,.93]);save(fig,5,"static_empirical",st,[local("STATIC_EMPIRICAL_RELATION.csv")],"Numbers within large segments are measured cells; CSV contains all counts and AP-only results.")
    pred=read("FINAL_PREDICTION_AUDIT.csv");methods=["Always_FAIL","Static_Coverage","M4_Tree","M4_RF","M5_Tree","M5_RF"]
    g=pred.query("mode=='binary' and method in @methods and threshold in [7,10]").copy()
    labels=["Always FAIL","Static rule","P+D tree","P+D RF","P+D+static tree","P+D+static RF"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.9),sharey=True)
    for ax,t in zip(axs,(7,10)):
        v=g.query("threshold==@t").set_index("method").loc[methods];x=np.arange(len(v))
        for j,(key,label,color) in enumerate([("accuracy","Accuracy","#7799B6"),("balanced_accuracy","Balanced accuracy","#007D79"),("PASS_precision","PASS precision","#E2A83B"),("PASS_recall","PASS recall","#A23D40")]):
            ax.bar(x+(j-1.5)*.19,100*v[key],.19,label=label,color=color)
            for i,missing in enumerate(v[key].isna()):
                if missing:ax.text(i+(j-1.5)*.19,2,"NA",rotation=90,fontsize=6,ha="center")
        ax.set_xticks(x,labels,rotation=35,ha="right");ax.set_ylim(0,105);ax.set_title(f"Tiny {t}% | n={int(v.n.iloc[0]):,}; PASS={int(v.actual_PASS.iloc[0])}")
    axs[0].set_ylabel("Score (%)");fig.legend(*axs[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,-.005),ncol=4,frameon=False)
    title(fig,"Frozen grouped cross-validation: precision matters","5 folds grouped by P | same known PASS/FAIL cells; UNCERTAIN excluded | 200 P × 20 D")
    fig.tight_layout(rect=[0,.12,1,.94]);save(fig,6,"predictive_comparison",g,[local("FINAL_PREDICTION_AUDIT.csv")],"No model refit. M4=P+D and M5=P+D+static; NA=undefined precision.")
    v=pd.read_csv(U10/"FINAL_60_CELL_RESULTS.csv");comb=pd.read_csv(U10/"COMBINED_40_CELL_PREDICTION_RESULTS.csv")
    fig,axs=plt.subplots(1,2,figsize=(11,5.2))
    for ax,tbl,heading in [(axs[0],v,"A  New 60 cells"),(axs[1],comb,"B  Primary 40 dual-D cells (old + new)")]:
        groups=[(k,x) for k,x in tbl.groupby("experiment")] if heading.startswith("A") else [(str(k),x) for k,x in tbl.groupby("batch")] if "batch" in tbl else [("Dual-D",tbl)]
        for i,(name,x) in enumerate(groups):ax.scatter(x.prediction_tiny_pct,x.tiny_map50_95_pct,label=f"{name} (n={len(x)})",s=27,alpha=.76,marker=["o","^","s"][i%3],color=["#007D79","#B46D35","#5973A2"][i%3])
        mx=max(11,float(tbl.prediction_tiny_pct.max())+1,float(tbl.tiny_map50_95_pct.max())+1);ax.plot([0,mx],[0,mx],color="#7F8792",lw=1,ls="--");ax.axvline(7,color="#A23D40",ls=":");ax.axhline(7,color="#A23D40",ls=":")
        ax.set(xlim=(-.25,mx),ylim=(-.25,mx),xlabel="Frozen predicted Tiny AP (%)",ylabel="Measured Tiny AP (%)");ax.set_title(heading,loc="left");ax.legend(frameon=False,fontsize=8)
    title(fig,"Configuration holdout: prediction versus measurement","Same Test-dev image population | D04 & D19 main comparison; 36 extension cells belong to two P")
    fig.tight_layout(rect=[0,0,1,.94]);v2=v.copy();v2["plot_scope"]="UAV10_60";v3=comb.copy();v3["plot_scope"]="COMBINED_DUAL40";save(fig,7,"independent_prediction",pd.concat([v2,v3],ignore_index=True)[["plot_scope","validation_P","D","model","p_features","experiment","stratum","prediction_tiny_pct","tiny_map50_95_pct","actual_tiny_low_pct","actual_tiny_high_pct","prediction_lower90_pct","prediction_upper90_pct","receipt_sha256"]],[str(U10/"FINAL_60_CELL_RESULTS.csv"),str(U10/"COMBINED_40_CELL_PREDICTION_RESULTS.csv")],"Panels overlap; 60 cells are not 60 independent P.")
    h=v[v.validation_P.isin(["V05","V11"])].sort_values(["validation_P","D"]);fig,axs=plt.subplots(2,1,figsize=(12,7.5))
    for ax,(P,g) in zip(axs,h.groupby("validation_P")):
        assert len(g)==20
        x=np.arange(20);y=g.tiny_map50_95_pct.to_numpy();lo=g.actual_tiny_low_pct.to_numpy();hi=g.actual_tiny_high_pct.to_numpy()
        ax.errorbar(x-.13,y,yerr=np.maximum(0,np.array([y-lo,hi-y])),fmt="o",color="#007D79",capsize=2,label="Measured + 95% image CI")
        ax.scatter(x+.13,g.prediction_tiny_pct,color="#BD6E34",marker="D",s=24,label="Frozen prediction")
        if P=="V11":
            for t in (7,10):ax.axhline(t,ls="--",color="#969DA5",lw=.7)
        ax.set_xticks(x,g.D);ax.set_ylabel("Tiny AP50:95 (%)");ax.set_title(f"{P}: {g.p_features.iloc[0]}",loc="left",fontsize=9);ax.legend(frameon=False,loc="upper left",fontsize=8)
    title(fig,"Two held-out P: complete 20D validation","40 cells | same RTX 4060 | Test-dev 1,610 images/cell | V05 zoomed near zero; V11 includes 7% and 10%")
    fig.tight_layout(rect=[0,0,1,.94]);save(fig,8,"complete20_cases",h[["validation_P","D","model","p_features","prediction_tiny_pct","tiny_map50_95_pct","actual_tiny_low_pct","actual_tiny_high_pct","actual_device_joint_state7","actual_device_joint_state10","receipt_sha256"]],[str(U10/"FINAL_60_CELL_RESULTS.csv")],"Two case studies, not population accuracy; V05 uses a close-up scale.")
    aug=pd.read_csv(U10/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv")
    g=aug.query("comparison=='CONTROL_TO_GUIDED' and metric=='map50_95' and area in ['all','tiny','small','medium','large']").copy()
    g["group"]=g.D+" "+g.strategy;g["condition"]=np.where(g.P=="PSET101","Normal","Degraded")
    stats=g.groupby(["group","area","condition"],as_index=False).agg(mean_delta_pp=("delta_pp","mean"),n=("delta_pp","size"),positive_CI=("ci_low_pp",lambda s:(s>0).sum()),negative_CI=("ci_high_pp",lambda s:(s<0).sum()))
    fig,axs=plt.subplots(1,2,figsize=(12,6),sharey=True);groups=sorted(stats.group.unique());areas=["all","tiny","small","medium","large"];lim=max(1,float(np.nanmax(np.abs(stats.mean_delta_pp))))
    for ax,cond in zip(axs,["Degraded","Normal"]):
        z=stats.query("condition==@cond").pivot(index="group",columns="area",values="mean_delta_pp").reindex(index=groups,columns=areas);im=ax.imshow(z,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto");ax.set_xticks(range(5),areas);ax.set_yticks(range(len(groups)),groups);ax.set_title(cond)
        for i in range(len(groups)):
            for j in range(5):
                if pd.notna(z.iloc[i,j]):ax.text(j,i,f"{z.iloc[i,j]:+.2f}",ha="center",va="center",fontsize=8,color="white" if abs(z.iloc[i,j])>.65*lim else "#243247")
    cax=fig.add_axes([.90,.22,.017,.54]);fig.colorbar(im,cax=cax,label="Mean matched AP change (pp)")
    title(fig,"Targeted augmentation: paired benefits and clean-image costs","17 one-epoch arms; 189 trained-weight cells | matched CONTROL by model/seed | Test-dev 1,610 images")
    fig.subplots_adjust(left=.25,right=.87,top=.87,bottom=.1,wspace=.2);save(fig,9,"augmentation_benefit",stats,[str(U10/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv")],"Descriptive mean over available matched pairs; diagnostic P availability varies by strategy; no new seed confidence interval.")
    pt=read("RQ4_GAP_PORTFOLIO_COUNTS.csv").query("scope=='DEVICE_JOINT' and threshold in [7,10]").copy();unknown=pd.read_csv(U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv").query("area=='tiny' and threshold==7").copy()
    fig,axs=plt.subplots(1,2,figsize=(11,5.1),gridspec_kw={"width_ratios":[1.2,1]})
    stacked(axs[0],pt,[f"{t}% | {label}" for t,label in zip(pt.threshold,pt.portfolio.map({"original_20D":"20D","original_plus_available_control":"+ control","expanded_20_plus_available_arms":"+ all arms"}))]);axs[0].set_title("A  Eleven overlapping P",loc="left")
    ax=axs[1];x=np.arange(len(unknown));ax.bar(x-.18,unknown.before_pct,.36,color="#7799B6",label="CONTROL");ax.bar(x+.18,unknown.after_pct,.36,color="#007D79",label="GUIDED")
    ax.set_xticks(x,[f"{p}\n{s}" for p,s in zip(unknown.P,unknown.strategy)]);ax.axhline(7,color="#A23D40",ls="--",label="7%");ax.axhline(10,color="#777",ls=":",label="10%");ax.set_ylabel("Tiny AP50:95 (%)");ax.set_title("B  Two configuration-holdout pairs",loc="left");ax.legend(frameon=False)
    for i,row in enumerate(unknown.itertuples()):ax.text(i,max(row.before_pct,row.after_pct)+.24,f"{row.delta_pp:+.2f} pp",ha="center",fontsize=8)
    title(fig,"Gap transitions and independent augmentation cases","Test-dev 1,610 images | expanded portfolio retains original D | historical mixed timing; no full 200P retraining assessment")
    fig.tight_layout(rect=[0,0,1,.94]);save(fig,10,"gap_transitions",pd.concat([pt.assign(plot_group="portfolio"),unknown.assign(plot_group="heldout_pair")],ignore_index=True),[local("RQ4_GAP_PORTFOLIO_COUNTS.csv"),str(U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv")],"Portfolio counts include all available arms; paired gain does not imply a P-level Gap closure.")
    write(out/"FINAL_FIGURE_MANIFEST.csv",manifest)
    print("Generated",len(manifest),"plot files")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
