"""Eleven reproducible figures from admitted test-dev evidence and blocked real-data audit."""
import argparse,itertools,json
import pandas as pd,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from inventory import *
from contrasts import PRIORITY
COL={"COVERED":"#087F78","GAP":"#AC4541","UNCERTAIN":"#DEAA45"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#243247","text.color":"#243247","axes.edgecolor":"#637489","pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"})
def main(out):
    fdir=out/"figures";fdir.mkdir(exist_ok=True);manifest=[];pool=read(out/"ADMITTED_CONTRAST_POOL.csv");nD04=pool[pool.D=="D04"].canonical_P.nunique()
    def get(n):return pd.read_csv(out/n)
    def figtitle(fig,title,sub):
        fig.suptitle(title,fontsize=15,fontweight="bold",y=1.01);fig.text(.5,.977,sub,ha="center",va="top",fontsize=8,color="#516075")
    def savefig(fig,num,stem,data,sources,caption):
        name=f"Fig{num:02d}_{stem}";csv=fdir/(name+".csv");data.to_csv(csv,index=False,encoding="utf-8-sig")
        for ext in ("png","pdf","svg"):
            p=fdir/(name+"."+ext);fig.savefig(p,dpi=300,bbox_inches="tight",pad_inches=.15)
            manifest.append(dict(figure=f"Fig.{num:02d}",file=p.relative_to(out).as_posix(),sha256=sha(p),data=csv.relative_to(out).as_posix(),data_sha256=sha(csv),sources=";".join(sources),source_sha256=";".join(sha(out/s) for s in sources),generator_sha256=sha(Path(__file__)),caption=caption))
        plt.close(fig)
    dic=get("P_SEVERITY_DICTIONARY.csv");lvl=get("P_LEVEL_COVERAGE_AUDIT.csv");m=get("P_FACTOR_EFFECTS.csv");cur=get("P_SEVERITY_RESPONSE_CURVES.csv");d04=m[(m.D=="D04")&(m.metric=="tiny")].copy()
    curves=cur[(cur.D=="D04")&(cur.metric=="tiny")].copy()
    # Show the actual parameter levels (not invented intervals or uniform scales).
    def param_label(leaf):
        dd=dic[dic.leaf==leaf].iloc[0];p=json.loads(dd.uvl_attributes)
        if leaf.startswith("Motion"):return "k"+str(p["kernel"])
        if leaf.startswith("Gauss"):return "σ"+str(p["sigma"])
        if leaf.startswith("JPEG"):return "Q"+str(p["quality"])
        if leaf.startswith("Defocus"):return "r"+str(p["radius"])
        if leaf.startswith("Haze"):return "β"+str(p["beta"])
        if leaf.startswith("Downscale"):return "×"+str(p["factor"])
        if leaf.startswith("Shot"):return str(p["photons"])+" ph"
        if "gain" in p:return f'{p["gain"]}, {p["bias"]:+d}'
        return "Present"
    fams=list(dic[dic.leaf!="Normal"].groupby(["factor","branch"],sort=False))
    fig,axs=plt.subplots(3,4,figsize=(13.2,9.4));axs=axs.ravel()
    for ax,((fam,branch),levels) in zip(axs,fams):
        levels=levels.sort_values("ordinal");x=np.arange(len(levels));sub=curves.set_index("leaf").reindex(levels.leaf)
        y=sub["mean"].to_numpy(float);l=sub.CI_low.to_numpy(float);h=sub.CI_high.to_numpy(float)
        ax.axhline(0,color="#8793A2",lw=.7);ax.errorbar(x,y,yerr=np.maximum(0,[y-l,h-y]),fmt="o",capsize=3,color="#006F79")
        # Separate backgrounds: do not connect means through changing context composition.
        ax.set_xticks(x,[param_label(z) for z in levels.leaf],rotation=25,ha="right",fontsize=8)
        for j,n in enumerate(sub.contexts):
            if np.isfinite(n):ax.annotate(f"n={int(n)}",(x[j],y[j]),xytext=(0,9),textcoords="offset points",ha="center",fontsize=7)
        ax.set_title(fam if fam==branch else branch.replace("_"," ").title(),loc="left",fontsize=10);ax.set_ylabel("Δ Tiny AP (pp)",fontsize=8)
    for ax in axs[len(fams):]:ax.axis("off")
    figtitle(fig,"Parameter severity responses","Test-dev 1,610 images/cell | D04 YOLO26s T1280/I1280 FP32 | "+str(nD04)+" P | paired image 95% CI; n = distinct matched backgrounds")
    fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,1,"P_Severity_Performance_Curves",curves,["P_SEVERITY_RESPONSE_CURVES.csv","P_SEVERITY_DICTIONARY.csv"],"Levels from UVL; each level compares exact matched absent/Normal baseline. Means with different contexts are not a dose-response curve.")
    z=d04.sort_values("mean");fig,ax=plt.subplots(figsize=(10,9))
    yy=np.arange(len(z));cl=[{"PREFERRED":"#087F78","EXPLORATORY":"#C18D36","INSUFFICIENT":"#A0AAB6"}[v] for v in z.coverage]
    for j,rr in enumerate(z.itertuples()):ax.errorbar(rr.mean,j,xerr=np.maximum(0,[[rr.mean-rr.CI_low],[rr.CI_high-rr.mean]]),fmt="o",color=cl[j],capsize=2)
    ax.axvline(0,ls="--",lw=.8,color="#778594");ax.set_yticks(yy,[f"{r.leaf}  (n={r.P_contexts})" for r in z.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Matched change in Tiny AP50:95 (percentage points)")
    figtitle(fig,"Individual degradation effects","Test-dev 1,610 images per cell | D04 | "+str(nD04)+" observed P, 1 D | 95% paired image interval")
    fig.tight_layout(rect=[0,0,1,.96]);savefig(fig,2,"P_Individual_Factor_Effects",z,["P_FACTOR_EFFECTS.csv"],"Green ≥8 contexts, amber 5–7, gray <5; conditional image uncertainty, not independent context generalization.")
    i=get("P_DOMINANT_FACTOR_ANALYSIS.csv");s=get("P_PAIR_INTERACTION_EFFECTS.csv");s=s[(s.metric=="tiny")&(s.D=="D04")].copy();keys=[frozenset(x) for x in PRIORITY]
    s=s[s.apply(lambda q:frozenset([q.A,q.B]) in keys,axis=1)].copy();s["order"]=s.apply(lambda q:keys.index(frozenset([q.A,q.B])),axis=1);s=s.sort_values("order")
    fig,ax=plt.subplots(figsize=(11,5.6));y=np.arange(len(s))
    for j,r in enumerate(s.itertuples()):
        ax.errorbar(r.mean,j,xerr=np.maximum(0,[[r.mean-r.CI_low],[r.CI_high-r.mean]]),fmt="D",capsize=3,color="#007A82" if r.P_contexts>=5 else "#9AABB7")
        a=i[(i.D=="D04")&(i.A==r.A)&(i.B==r.B)];ax.scatter(a.interaction_pp,np.full(len(a),j),s=15,facecolor="none",edgecolor="#556B83",alpha=.65)
    ax.set_yticks(y,[f"{x.A} × {x.B}   (n={x.P_contexts})" for x in s.itertuples()]);ax.invert_yaxis();ax.axvline(0,color="#7C8794",ls="--");ax.set_xlabel("Four-corner interaction I = AB − A − B + 0 (pp)")
    figtitle(fig,"Matched combined-degradation interactions","Test-dev 1,610 / cell | D04 | "+str(nD04)+" P | diamonds: context mean; circles: individual matched contexts; 95% image CI")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,3,"P_Combined_Degradation_Interactions",s,["P_PAIR_INTERACTION_EFFECTS.csv","P_DOMINANT_FACTOR_ANALYSIS.csv"],"Positive I may be sub-additive/floor effects, not physical compensation by itself; gray rows have <5 contexts.")
    d=i[(i.D=="D04")&i.apply(lambda q:frozenset([q.A,q.B]) in keys,axis=1)].copy()
    h=d.groupby(["A","B"],as_index=False).agg(n=("context","nunique"),origin=("AP0_pct","mean"),A_only=("APA_pct","mean"),B_only=("APB_pct","mean"),combined=("APAB_pct","mean"),dominance=("dominance_pp","mean"),floor_blocks=("floor_flag",lambda x:(x=="FLOOR_NEAR_ZERO").sum()))
    h["order"]=h.apply(lambda q:keys.index(frozenset([q.A,q.B])),axis=1);h=h.sort_values("order")
    fig,axs=plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={"width_ratios":[3,1]})
    mm=h[["origin","A_only","B_only","combined"]].to_numpy();im=axs[0].imshow(mm,aspect="auto",cmap="viridis",vmin=0,vmax=max(1,float(mm.max())))
    axs[0].set_xticks(range(4),["Neither","A only","B only","A+B"]);axs[0].set_yticks(range(len(h)),[f"{x.A} × {x.B} (n={x.n})" for x in h.itertuples()])
    for y in range(len(h)):
        for x in range(4):axs[0].text(x,y,f"{mm[y,x]:.2f}",ha="center",va="center",color="white" if mm[y,x]<mm.max()*.55 else "#223047",fontsize=8)
    fig.colorbar(im,ax=axs[0],label="Mean Tiny AP (%)",shrink=.75)
    axs[1].barh(range(len(h)),h.dominance,color=["#A94442" if x<0 else "#007D79" for x in h.dominance]);axs[1].set_yticks(range(len(h)),[""]*len(h));axs[1].invert_yaxis();axs[1].axvline(0,color="#8995A0",lw=.7);axs[1].set_xlabel("AB − min(A,B) (pp)")
    figtitle(fig,"Dominance and floor effects in matched four-corner blocks","Test-dev | D04 | paired 1,610 images/cell | n = contexts; individual dominance 95% CIs in source detail")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,4,"P_Dominant_Factor_Heatmap",h,["P_DOMINANT_FACTOR_ANALYSIS.csv"],"Column means summarize available exact matched contexts; dominance margin is descriptive, not an oracle.")
    D=get("D_PARAMETER_EFFECTS.csv");ben=get("D_CONFIGURATION_BENEFITS.csv");x=D[D.metric.isin(["tiny","AP"])].copy();x["label"]=x.D+" / "+x.contrast
    labels=x[x.metric=="tiny"].sort_values(["contrast","D"]).label.tolist();fig,axs=plt.subplots(1,2,figsize=(14,10),sharey=True)
    for ax,metric,title in zip(axs,["tiny","AP"],["Tiny AP","Overall AP"]):
        z=x[x.metric==metric].set_index("label").loc[labels];yy=np.arange(len(z));ax.errorbar(z["mean"],yy,xerr=np.maximum(0,[z["mean"]-z.CI_low,z.CI_high-z["mean"]]),fmt="o",capsize=2,color="#257D87");ax.axvline(0,color="#8090A0",lw=.8);ax.set_yticks(yy,labels);ax.set_xlabel("Mean paired difference (pp)");ax.set_title(title)
    axs[0].invert_yaxis();figtitle(fig,"Detector configuration benefits","Test-dev 200 P × 20 D | 4,400 paired detector contrasts | 1,610 images/cell | paired image 95% CI; bundle comparisons explicitly labeled")
    fig.tight_layout(rect=[0,0,1,.96]);savefig(fig,5,"D_Configuration_Parameter_Benefits",x,["D_PARAMETER_EFFECTS.csv","D_CONFIGURATION_BENEFITS.csv"],"Within-checkpoint contrasts isolate inference changes when possible; cross-checkpoint bundles do not isolate architecture or training resolution.")
    p=get("P_D_INTERACTION_EFFECTS.csv");p=p[(p.metric=="tiny")&(p.contrast=="InferResolution")].copy();m=p.pivot(index="leaf",columns="D",values="mean");nn=p.pivot(index="leaf",columns="D",values="P_contexts").reindex_like(m)
    fig,ax=plt.subplots(figsize=(12,9));v=max(.25,float(np.nanmax(abs(m.to_numpy()))));im=ax.imshow(m,cmap="RdBu",norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect="auto")
    ax.set_xticks(range(len(m.columns)),m.columns,rotation=45,ha="right");ax.set_yticks(range(len(m.index)),m.index)
    for y in range(m.shape[0]):
        for x in range(m.shape[1]):
            k=m.iloc[y,x];n=nn.iloc[y,x]
            if np.isfinite(k):ax.text(x,y,f"{k:+.2f}\n({int(n)})",fontsize=6,ha="center",va="center",color="white" if abs(k)>.6*v else "#25344B")
    fig.colorbar(im,ax=ax,label="Change in resolution benefit under degradation (pp)",shrink=.7)
    figtitle(fig,"P × D: degradation-dependent resolution benefits","Test-dev 200 P | original 20 D | same-weight matched resolution settings | values: mean Tiny AP interaction; (n) matched contexts")
    fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,6,"P_D_Interaction_Analysis",p,["P_D_INTERACTION_EFFECTS.csv"],"Each value compares the matched detector gain with versus without the factor, holding background fixed; CIs in CSV.")
    c=get("MODEL_M0_M1_M2_COMPARISON.csv");a=c[c.target=="Tiny_AP"];b=c[(c.target=="JOINT") & (c.threshold==7) & (c.estimator.isin(["Tree","RF","Always_FAIL"]))].copy();b["label"]=b.model+" "+b.estimator
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"width_ratios":[.8,1.4]});x=np.arange(3)
    for j,(est,color) in enumerate([("Ridge","#799AB9"),("RF","#007D79")]):
        z=a[a.estimator==est].set_index("model").loc[["M0","M1","M2"]];axs[0].bar(x+(j-.5)*.36,z.MAE_pp,.36,color=color,label=est)
    axs[0].set_xticks(x,["M0","M1","M2"]);axs[0].set_ylabel("Tiny AP MAE (pp)");axs[0].legend(frameon=False);axs[0].set_title("A  Point prediction (held-out P)")
    x=np.arange(len(b));axs[1].bar(x-.18,100*b.balanced_accuracy,.36,color="#007D79",label="Balanced acc.");axs[1].bar(x+.18,100*b.PASS_precision,.36,color="#C69238",label="PASS precision");axs[1].set_xticks(x,b.label,rotation=45,ha="right");axs[1].set_ylim(0,104);axs[1].set_ylabel("Score (%)");axs[1].set_title("B  7% three-state joint Oracle");axs[1].legend(frameon=False)
    figtitle(fig,"Parameter-aware and interaction model comparison","Original 4000 Test-dev cells, 200 P × 20 D | five outer P-grouped folds | no final holdout tuning")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,7,"M0_M1_M2_Prediction_Comparison",pd.concat([a,b],ignore_index=True),["MODEL_M0_M1_M2_COMPARISON.csv"],"M1 adds deterministic severity features; M2 fixed interactions. Both accuracy and false-PASS risk remain necessary.")
    pred=get("AP_PREDICTION_INTERVALS.csv");a=pred[(pred.model=="M2")&(pred.estimator=="RF")&(pred.D=="D04")].copy().sort_values("predicted_tiny_pct");a["rank"]=np.arange(1,len(a)+1)
    fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1.5,1]});ax=axs[0];ax.fill_between(a["rank"],a.prediction_low90_pct,a.prediction_high90_pct,color="#BAD0DF",alpha=.6,label="90% group-calibrated interval");ax.plot(a["rank"],a.predicted_tiny_pct,color="#007D79",label="OOF predicted");ax.scatter(a["rank"],a.actual_tiny_pct,s=10,color="#A94442",alpha=.7,label="Measured");ax.set_xlabel("200 P ranked by predicted Tiny AP");ax.set_ylabel("Tiny AP50:95 (%)");ax.legend(frameon=False,fontsize=8);ax.set_title("A  D04 held-out grouped prediction")
    allp=pred[(pred.model=="M2")&(pred.estimator=="RF")];ax=axs[1];ax.scatter(allp.predicted_tiny_pct,allp.actual_tiny_pct,s=10,alpha=.25,color="#007D79");mx=max(float(allp.actual_tiny_pct.max()),float(allp.predicted_tiny_pct.max()))+1;ax.plot([0,mx],[0,mx],color="#7B8795",ls="--");ax.set(xlabel="OOF predicted Tiny AP (%)",ylabel="Measured Tiny AP (%)",xlim=(0,mx),ylim=(0,mx));ax.set_title("B  All 4,000 held-out cells")
    figtitle(fig,"Calibrated detector-specific prediction intervals","Test-dev | 200 P × 20 D | primary group CV only | target 90% simultaneous group coverage; empirical actual coverage reported separately")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,8,"AP_Prediction_Intervals",allp,["AP_PREDICTION_INTERVALS.csv","MODEL_PREDICTION_INTERVAL_AUDIT.csv"],"Split-conformal group-max radius avoids treating 20 D as independent; targeted sample is not guaranteed exchangeable.")
    en=get("BEST_DETECTOR_AP_ENVELOPE.csv").sort_values("best_tiny_pct",ascending=False);en["rank"]=np.arange(1,len(en)+1);g=get("GAP_PASS_FAIL_UNCERTAIN.csv");fig,axs=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"width_ratios":[1.2,1]})
    ax=axs[0];ax.fill_between(en["rank"],en.max_per_draw_low_pct,en.max_per_draw_high_pct,color="#BAD0DF",alpha=.6);ax.plot(en["rank"],en.best_tiny_pct,color="#007D79")
    for t in (3,5,7,10):ax.axhline(t,color="#8494A1",ls="--",lw=.75);ax.text(201,t,f"{t}%",fontsize=8,va="center")
    ax.set(xlabel="200 P rank",ylabel="Best observed Tiny AP50:95 (%)",xlim=(1,211));ax.set_title("A  Best across original 20D")
    ax=axs[1];p=g.pivot(index=["threshold","oracle"],columns="state",values="size").fillna(0).reset_index();y=np.arange(len(p));left=np.zeros(len(p))
    for st in ("COVERED","GAP","UNCERTAIN"):
        z=p[st].to_numpy() if st in p else np.zeros(len(p));ax.barh(y,z,left=left,color=COL[st],label=st)
        for j,(l,val) in enumerate(zip(left,z)):
            if val:ax.text(l+val/2,j,int(val),ha="center",va="center",fontsize=7,color="white" if st!="UNCERTAIN" else "#243247")
        left+=z
    ax.set_yticks(y,[f"{r.threshold}% {r.oracle}" for r in p.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Observed P");ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.24),ncol=3,fontsize=8);ax.set_title("B  AP-only and historical joint Oracle")
    figtitle(fig,"Empirical Gap boundaries","Test-dev 1,610 / cell | 200 P × 20 D | 95% image bootstrap; latency-constrained counts use recorded mixed device context")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,9,"Empirical_Gap_Boundaries",pd.concat([en.assign(plot_kind="best"),g.assign(plot_kind="state_counts")],ignore_index=True),["BEST_DETECTOR_AP_ENVELOPE.csv","GAP_PASS_FAIL_UNCERTAIN.csv"],"Original 10% primary; 3/5/7 sensitivity. Observed 20D only; no full-space empirical prevalence.")
    aug=get("TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv");a=aug[aug.area=="tiny"].copy();a["group"]=a.D+" "+a.strategy.str.replace("SINGLE_","",regex=False);m=a.pivot_table(index="group",columns="leaf",values="mean_gain_pp",aggfunc="mean");n=a.pivot_table(index="group",columns="leaf",values="P",aggfunc="sum").reindex_like(m)
    cols=["Normal"]+[c for c in dic.leaf if c!="Normal" and c in m.columns];m=m.reindex(columns=cols);n=n.reindex(columns=cols)
    fig,ax=plt.subplots(figsize=(15,5.5));lim=max(.1,float(np.nanmax(abs(m.to_numpy()))));im=ax.imshow(m,cmap="RdBu",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto");ax.set_xticks(range(len(cols)),cols,rotation=55,ha="right");ax.set_yticks(range(len(m)),m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            k=m.iloc[i,j]
            if np.isfinite(k):ax.text(j,i,f"{k:+.2f}\n({int(n.iloc[i,j])})",fontsize=6,ha="center",va="center",color="white" if abs(k)>.6*lim else "#25344B")
    fig.colorbar(im,ax=ax,label="Matched Tiny AP gain (pp)",shrink=.7)
    figtitle(fig,"Targeted augmentation benefit by tested parameter level","Test-dev | 17 one-epoch arms, 189 trained cells | D02/D04 matched CONTROL | overlapping factor labels; n = tested P per group")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,10,"Targeted_Augmentation_Benefits",a,["TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv"],"Normal shows clean-image cost. Factor membership is descriptive, not causal attribution; paired CIs and negative effects retained.")
    u=get("UAVDT_SEVERITY_MAPPING.csv");z=u[u.split=="test"];fig,ax=plt.subplots(figsize=(9,4.8));x=np.arange(len(z));ax.bar(x,z.frames,color="#799BB4");ax.set_xticks(x,z.condition,rotation=25,ha="right");ax.set_ylabel("Tagged test frames")
    for j,r in enumerate(z.itertuples()):ax.text(j,r.frames+130,f"{r.frames:,}\n{r.sequences} seq",ha="center",fontsize=8)
    figtitle(fig,"UAVDT external data readiness — evaluation blocked","UAVDT test metadata only | no comparable VisDrone native10 mapping | P/D: not admitted | 0 measured GPU cells; no AP/CI")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,11,"UAVDT_Real_World_Validation",u,["UAVDT_SEVERITY_MAPPING.csv","UAVDT_PREDICTION_VS_OBSERVATION.csv"],"Data inventory only. Categorical metadata cannot be interpreted as numeric synthetic degradation or observed detector performance.")
    save(manifest,out/"FINAL_PAPER_FIGURE_MANIFEST.csv");print("Generated 11 figures, 33 graphics formats",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
