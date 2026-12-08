"""Paper figures generated only from reconciled and measured CSVs."""
import argparse,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from uavdt_data import *
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#26384D","text.color":"#26384D","pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white"})
def main(out):
    f=out/"figures";f.mkdir(exist_ok=True);manifest=[];ad=load(out/"UAVDT_EVALUATION_ACCEPTANCE.json");rec=load(out/"VISDRONE_RECONCILIATION.json");d04n=rec["primary_P"]+rec["static_extra"]+rec["cumulative_VM51_new_P"]
    def read(n):return pd.read_csv(out/n)
    def title(fig,t,s):fig.suptitle(t,fontsize=15,fontweight="bold",y=1.018);fig.text(.5,.98,s,ha="center",va="top",fontsize=8,color="#506075")
    def savefig(fig,number,name,data,sources,caption):
        stem=f"Fig{number:02d}_{name}";csv=f/(stem+".csv");data.to_csv(csv,index=False,encoding="utf-8-sig")
        for ext in ("png","pdf","svg"):
            p=f/(stem+"."+ext);fig.savefig(p,dpi=300,bbox_inches="tight",pad_inches=.18)
            manifest.append(dict(figure=number,file=p.relative_to(out).as_posix(),sha256=sha(p),data=csv.relative_to(out).as_posix(),data_sha256=sha(csv),source=";".join(sources),source_sha256=";".join(sha(out/n) for n in sources),generator_sha256=sha(Path(__file__)),caption=caption))
        plt.close(fig)
    dic=read("FINAL_FACTOR_SEVERITY.csv");eff=read("FINAL_FACTOR_AP_EFFECTS.csv");d04=eff[(eff.D=="D04")&(eff.metric=="tiny")].copy()
    cv=read("FINAL_SEVERITY_RESPONSE_CURVES.csv");cv=cv[(cv.D=="D04")&(cv.metric=="tiny")]
    def label(leaf):
        d=dic[dic.leaf==leaf].iloc[0];p=json.loads(d.uvl_attributes)
        return " ".join(f"{k} {v:g}" for k,v in p.items()) if p else "present"
    fig,axs=plt.subplots(3,4,figsize=(13.8,9.3));axs=axs.ravel();groups=list(dic[dic.leaf!="Normal"].groupby(["factor","branch"],sort=False))
    for ax,((fam,branch),g) in zip(axs,groups):
        g=g.sort_values("ordinal");z=d04.set_index("leaf").reindex(g.leaf);x=np.arange(len(z))
        ax.axhline(0,c="#8593A0",lw=.7)
        for j,r in enumerate(z.itertuples()):
            if np.isfinite(r.mean):
                ax.vlines(j,r.CI_low,r.CI_high,color="#087F78",lw=1.4);ax.scatter(j,r.mean,c="#087F78",s=24);ax.annotate(f"n={int(r.P_contexts)}",(j,r.mean),xytext=(0,8),textcoords="offset points",ha="center",fontsize=7)
        ax.set_xticks(x,[label(v) for v in g.leaf],rotation=25,ha="right",fontsize=7);ax.set_title(fam if fam==branch else branch.replace("_"," ").title(),loc="left");ax.set_ylabel("Δ Tiny AP (pp)",fontsize=8)
    for ax in axs[len(groups):]:ax.axis("off")
    title(fig,"Parameter severity responses","VisDrone Test-dev | D04 YOLO26s T1280/I1280 FP32 | "+str(d04n)+" P incl. D04 supplements | 1,610 images/cell | n = matched backgrounds, 95% paired-image CI")
    fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,1,"Severity_Response",cv,["FINAL_SEVERITY_RESPONSE_CURVES.csv","FINAL_FACTOR_SEVERITY.csv","FINAL_FACTOR_AP_EFFECTS.csv"],"Do not connect levels with different matched contexts into a physical dose-response curve.")
    z=d04.sort_values("mean");fig,ax=plt.subplots(figsize=(10,8.7));y=np.arange(len(z))
    for i,r in enumerate(z.itertuples()):
        c={"PREFERRED":"#087F78","EXPLORATORY":"#CE9031","INSUFFICIENT":"#A0A9B5"}[r.coverage];ax.hlines(i,r.CI_low,r.CI_high,c,lw=1.3);ax.scatter(r.mean,i,c=c,s=27)
    ax.set_yticks(y,[f"{r.leaf} (n={r.P_contexts})" for r in z.itertuples()]);ax.invert_yaxis();ax.axvline(0,ls="--",c="#788796");ax.set_xlabel("Matched Tiny AP50:95 change (pp)")
    title(fig,"Individual degradation effects","VisDrone Test-dev | D04 | "+str(d04n)+" P; 1,610 images/cell | 95% paired image CI | Green ≥8, amber 5–7, gray <5 matched contexts")
    fig.tight_layout(rect=[0,0,1,.96]);savefig(fig,2,"Factor_Impact",z,["FINAL_FACTOR_AP_EFFECTS.csv"],"Strength labels refer to context counts, not significance; source table covers all sizes.")
    pri=read("FINAL_PRIORITY_INTERACTION_UPDATE.csv");i=read("FINAL_P_PAIR_INTERACTIONS.csv");i=i[i.metric=="tiny"].copy();i["pair_key"]=i.apply(lambda r:"|".join(sorted([r.A,r.B])),axis=1);i=i[i.pair_key.isin(pri.pair_key)]
    mat=i.pivot(index="pair_key",columns="D",values="mean").reindex(index=pri.pair_key);nn=i.pivot(index="pair_key",columns="D",values="P_contexts").reindex_like(mat)
    fig,ax=plt.subplots(figsize=(14,5.8));v=max(.1,float(np.nanmax(abs(mat.to_numpy()))));im=ax.imshow(mat,cmap="RdBu",norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect="auto")
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=45,ha="right");ax.set_yticks(range(len(mat)),[x.replace("|"," × ") for x in mat.index])
    for y in range(len(mat)):
        for x in range(len(mat.columns)):
            k=mat.iloc[y,x];n=nn.iloc[y,x]
            if np.isfinite(k):ax.text(x,y,f"{k:+.2f}\n({int(n)})",ha="center",va="center",fontsize=6,color="white" if abs(k)>.6*v else "#243247")
    fig.colorbar(im,ax=ax,label="Interaction I (pp)",shrink=.8);title(fig,"Eight priority degradation interactions by detector","VisDrone Test-dev | original 200P × 20D; D04 uses "+str(d04n)+" P incl. supplements | 1,610 images/cell | value: DID; (n): complete contexts; 95% CIs in source CSV")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,3,"P_P_Interaction_Heatmap",i,["FINAL_P_PAIR_INTERACTIONS.csv","FINAL_PRIORITY_INTERACTION_UPDATE.csv"],"Blank cells lack a complete matched block. D04-only context support must not be transferred to other D.")
    p=read("FINAL_P_DOMINANT_FACTOR_RESULTS.csv");p=p[p.D=="D04"].copy();p["pair_key"]=p.apply(lambda r:"|".join(sorted([r.A,r.B])),axis=1);p=p[p.pair_key.isin(pri.pair_key)]
    h=p.groupby("pair_key",as_index=False).agg(AP0=("AP0_pct","mean"),A=("APA_pct","mean"),B=("APB_pct","mean"),AB=("APAB_pct","mean"),n=("context","nunique")).set_index("pair_key").reindex(pri.pair_key)
    en=read("FINAL_BEST_DETECTOR_AP_ENVELOPE.csv").sort_values("best_tiny_pct",ascending=False);en["rank"]=np.arange(1,len(en)+1)
    fig,axs=plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1.25,1]});m=h[["AP0","A","B","AB"]].to_numpy();im=axs[0].imshow(m,aspect="auto",cmap="viridis",vmin=0);axs[0].set_xticks(range(4),["Neither","A only","B only","A+B"]);axs[0].set_yticks(range(len(h)),[f"{r.replace('|',' × ')} (n={int(n)})" for r,n in zip(h.index,h.n)])
    for y in range(len(h)):
        for x in range(4):axs[0].text(x,y,f"{m[y,x]:.2f}",ha="center",va="center",fontsize=8,color="white" if m[y,x]<np.nanmax(m)*.53 else "#20364C")
    fig.colorbar(im,ax=axs[0],label="Mean Tiny AP (%)",shrink=.7);axs[0].set_title("A  D04 complete four-corner blocks")
    ax=axs[1];ax.fill_between(en["rank"],en.max_per_draw_low_pct,en.max_per_draw_high_pct,color="#B8CFDE",alpha=.7);ax.plot(en["rank"],en.best_tiny_pct,c="#087F78")
    for t in (3,5,7,10):ax.axhline(t,ls="--",lw=.7,c="#8793A0");ax.text(202,t,f"{t}%",fontsize=8,va="center")
    ax.set(xlabel="Original 200 P ranked",ylabel="Best observed Tiny AP (%)",xlim=(1,213));ax.set_title("B  Original 20D empirical boundary")
    title(fig,"Dominant degradation and empirical failure boundaries","VisDrone Test-dev | 1,610 images/cell | D04 four-corner means; original 200P × 20D best envelope, paired 95% image CI")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,4,"Dominance_Failure_Boundary",pd.concat([h.reset_index().assign(panel="four_corner"),en.assign(panel="envelope")],ignore_index=True),["FINAL_P_DOMINANT_FACTOR_RESULTS.csv","FINAL_BEST_DETECTOR_AP_ENVELOPE.csv"],"Positive interaction under a near-zero floor is not physical compensation; 20D envelope excludes D04-only supplements.")
    d=read("FINAL_D_PARAMETER_EFFECTS.csv");p=read("FINAL_P_D_INTERACTIONS.csv");d=d[(d.metric=="tiny")&d.contrast.isin(["InferResolution","FP32_to_FP16","FP32_to_INT8_engine_bundle","FullFrame_to_SAHI_bundle","NMS_to_EndToEnd","TTA","CLAHE_Pre"])].copy().sort_values(["contrast","D"])
    rr=p[(p.metric=="tiny")&(p.contrast=="InferResolution")];counts=rr.groupby("leaf").P_contexts.max();rr=rr[rr.leaf.isin(counts[counts>=3].index)]
    mm=rr.pivot(index="leaf",columns="D",values="mean");nn=rr.pivot(index="leaf",columns="D",values="P_contexts").reindex_like(mm)
    fig,axs=plt.subplots(1,2,figsize=(15,7.5),gridspec_kw={"width_ratios":[1.0,1.3]});ax=axs[0];y=np.arange(len(d));ax.hlines(y,d.CI_low,d.CI_high,color="#087F78");ax.scatter(d["mean"],y,c="#087F78",s=22);ax.axvline(0,c="#8A95A1");ax.set_yticks(y,[f"{a} {b}" for a,b in zip(d.D,d.contrast)],fontsize=7);ax.invert_yaxis();ax.set_xlabel("Mean Tiny AP change (pp)");ax.set_title("A  Matched detector settings (200 P)")
    ax=axs[1];v=max(.1,float(np.nanmax(abs(mm.to_numpy()))));im=ax.imshow(mm,cmap="RdBu",norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect="auto");ax.set_xticks(range(len(mm.columns)),mm.columns,rotation=55,ha="right",fontsize=7);ax.set_yticks(range(len(mm)),mm.index,fontsize=8)
    for y in range(len(mm)):
        for x in range(len(mm.columns)):
            k=mm.iloc[y,x];n=nn.iloc[y,x]
            if np.isfinite(k):ax.text(x,y,f"{k:+.2f}\n({int(n)})",ha="center",va="center",fontsize=6,color="white" if abs(k)>.6*v else "#20364C")
    fig.colorbar(im,ax=ax,label="P × resolution DID (pp)",shrink=.65);ax.set_title("B  Resolution benefit under degradation")
    title(fig,"Detector configuration benefits and P × D interactions","VisDrone Test-dev | 200P × 20D only | 1,610 images/pair | 95% paired image CI (B source CSV); (n) matched contexts; bundles labeled")
    fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,5,"D_Benefits_P_D",pd.concat([d.assign(panel="D_effects"),rr.assign(panel="P_D")],ignore_index=True),["FINAL_D_PARAMETER_EFFECTS.csv","FINAL_P_D_INTERACTIONS.csv"],"Only controlled settings isolate an inference factor; paired weight/architecture changes remain bundles.")
    m=read("FINAL_M0_M1_M2_COMPARISON.csv");z=m[(m.target=="Tiny_AP")&(m.estimator=="RF")].copy();coh=["PRIMARY_4000_GROUP_CV","FIRST_30","FOLLOWUP_10","CUMULATIVE_40"];name=["Primary CV","First 30","Followup 10","All 40"];fig,axs=plt.subplots(1,3,figsize=(13,4.5));x=np.arange(len(coh))
    for ax,metric,yl in zip(axs,["MAE_pp","interval_coverage","interval_width_pp"],["MAE (pp)","90% interval coverage (%)","Mean interval width (pp)"]):
        for j,(model,color) in enumerate([("M0","#92AFC7"),("M1","#087F78"),("M2","#C56B42")]):
            r=z[z.model==model].set_index("cohort").reindex(coh);a=r[metric]*(100 if metric=="interval_coverage" else 1);ax.bar(x+(j-1)*.25,a,.25,label=model,color=color)
        ax.set_xticks(x,name,rotation=25,ha="right");ax.set_ylabel(yl)
        if metric=="interval_coverage":ax.axhline(90,ls="--",color="#6F7E8F");ax.set_ylim(0,105)
    axs[0].legend(frameon=False);title(fig,"Point-prediction accuracy and interval calibration are separate","VisDrone Test-dev | primary 200P × 20D grouped CV; D04 selected 40P holdout (30 + 10) | 1,610 images/cell | frozen RF, no new fit")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,6,"M0_M1_M2_Calibration",z,["FINAL_M0_M1_M2_COMPARISON.csv"],"First30 and Followup10 are outcome-only cohorts. Interval calibration used primary fit/calibration groups, not these labels.")
    a=read("FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv");a=a[a.area=="tiny"].copy();a["group"]=a.D+" "+a.strategy.str.replace("SINGLE_","",regex=False);v=a.pivot(index="group",columns="leaf",values="mean_gain_pp");nn=a.pivot(index="group",columns="leaf",values="P").reindex_like(v);columns=["Normal"]+[x for x in dic.leaf if x!="Normal" and x in v.columns];v=v.reindex(columns=columns);nn=nn.reindex(columns=columns)
    fig,ax=plt.subplots(figsize=(15,5.7));lim=max(.1,float(np.nanmax(abs(v.to_numpy()))));im=ax.imshow(v,cmap="RdBu",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto");ax.set_xticks(range(len(v.columns)),v.columns,rotation=55,ha="right");ax.set_yticks(range(len(v)),v.index)
    for y in range(len(v)):
        for x in range(len(v.columns)):
            k=v.iloc[y,x];n=nn.iloc[y,x]
            if np.isfinite(k):ax.text(x,y,f"{k:+.2f}\n({int(n)})",ha="center",va="center",fontsize=6,color="white" if abs(k)>.6*lim else "#20364C")
    fig.colorbar(im,ax=ax,label="Mean matched Tiny AP gain (pp)",shrink=.7);title(fig,"Targeted augmentation benefits by severity","VisDrone Test-dev | D02/D04 | 17 one-epoch training arms, 189 trained-weight evaluations | 1,610 images/cell | values pp; (n) P, image CIs source CSV")
    fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,7,"Augmentation_Severity_Benefit",a,["FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv"],"Normal is clean cost. Overlapping severity memberships not causal decomposition; no confirmed 10% portfolio closure.")
    u=read("UAVDT_CONDITION_PERFORMANCE.csv");x=u[u.group.isin(["weather","altitude"])].copy();fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    for ax,group in zip(axs,["weather","altitude"]):
        z=x[x.group==group];k=np.arange(len(z));ax.bar(k,z.AP70_pct,color="#087F78",width=.56,label="Vehicle AP@0.70")
        for j,r in enumerate(z.itertuples()):
            if np.isfinite(r.AP70_CI_low):ax.vlines(j,r.AP70_CI_low,r.AP70_CI_high,colors="#20364C",lw=1.8);ax.scatter(j,r.AP70_pct,c="#20364C",s=12)
        ax.set_xticks(k,[f"{r.condition}\n{r.sequence_count} seq / {r.images:,}" for r in z.itertuples()]);ax.set_ylim(0,max(10,float(x.AP70_CI_high.max())*1.12));ax.set_ylabel("Official-equivalent vehicle AP (%)");ax.set_title(group.title(),loc="left")
    title(fig,"Real-world vehicle detection by weather and altitude","UAVDT official labeled DET test | D04 YOLO26s T1280/I1280 FP32 | 20 sequences, "+f"{ad['images']:,}"+" frames | VOC AP@0.70, 95% sequence-cluster CI")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,8,"UAVDT_Weather_Altitude_AP",x,["UAVDT_CONDITION_PERFORMANCE.csv"],"Sky/lighting and altitude are observational labels; fog and high-altitude have few sequences; no direct comparison with VisDrone AP.")
    size=u[u.group=="object_size"].sort_values("condition");cont=read("UAVDT_CONTINUOUS_SIZE_RECALL.csv");fig,axs=plt.subplots(1,2,figsize=(11,5))
    ax=axs[0];k=np.arange(len(size));ax.bar(k-.18,size.AP70_pct,.36,label="Supplemental AP70",color="#087F78");ax.bar(k+.18,size.recall70_pct,.36,label="Recall70",color="#92AFC7")
    for j,r in enumerate(size.itertuples()):
        for a,b,x0 in [(r.AP70_CI_low,r.AP70_CI_high,j-.18),(r.recall70_CI_low,r.recall70_CI_high,j+.18)]:ax.vlines(x0,a,b,color="#31465D",lw=1.3)
    ax.set_xticks(k,[f"{r.condition}\n{r.GT:,} GT" for r in size.itertuples()]);ax.set_ylabel("Performance (%)");ax.legend(frameon=False,fontsize=8);ax.set_title("A  Val-derived normalized size quartiles")
    ax=axs[1];ax.plot(cont.median_area,cont.recall70_pct,marker="o",c="#087F78");ax.set_xscale("log");ax.set_xlabel("Median normalized box area per UAVDT decile");ax.set_ylabel("Matched object recall @ IoU .70 (%)");ax.set_title("B  Continuous size and recall (descriptive)")
    title(fig,"Real-world object-size sensitivity","UAVDT full DET test | D04 | 20 sequences / 16,592 frames | Q1–Q4 cutoffs frozen from VisDrone Val vehicle GT | sequence 95% CI in A")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,9,"UAVDT_Size_Performance",pd.concat([size.assign(panel="quartile"),cont.assign(panel="decile")],ignore_index=True),["UAVDT_CONDITION_PERFORMANCE.csv","UAVDT_CONTINUOUS_SIZE_RECALL.csv"],"Quartiles are normalized area thresholds from dev, not VisDrone native Tiny/Small. Per-object stratum AP uses neutral non-target GT, not the buggy official object-attribute routine.")
    tr=read("UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv");sel=tr[tr.real_group!="external_nuisance"].copy();xd=d04[d04.leaf.isin(["Haze_light","Haze_dense","Underexposed_mild","Underexposed_strong","LowLight","Downscale_x1_5","Downscale_x2"])].copy()
    fig,axs=plt.subplots(1,2,figsize=(13,5.3));ax=axs[0];y=np.arange(len(xd))
    for j,r in enumerate(xd.itertuples()):ax.hlines(j,r.CI_low,r.CI_high,colors="#087F78");ax.scatter(r.mean,j,c="#087F78")
    ax.axvline(0,c="#86919B");ax.set_yticks(y,[f"{r.leaf} (n={r.P_contexts})" for r in xd.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Synthetic matched Tiny AP change (pp)");ax.set_title("A  VisDrone Test-dev, D04")
    ax=axs[1];y=np.arange(len(sel));ax.axvline(0,c="#86919B")
    for j,r in enumerate(sel.itertuples()):ax.hlines(j,r.CI_low,r.CI_high,colors="#C16F43",lw=1.5);ax.scatter(r.AP70_difference_pp,j,c="#C16F43",s=30)
    ax.set_yticks(y,[f"{r.real_condition} − {r.reference}\n({r.N_seq_condition}/{r.N_seq_reference} seq)" for r in sel.itertuples()]);ax.invert_yaxis();ax.set_xlabel("Real-world vehicle AP70 difference (pp)");ax.set_title("B  UAVDT official DET test, D04")
    title(fig,"Cross-domain directional consistency, not numeric AP transfer","VisDrone: "+str(d04n)+" D04 P / 1,610 images per cell, image CI | UAVDT: 20 seq / 16,592 frames, sequence-cluster CI | separate metrics/scales")
    fig.tight_layout(rect=[0,0,1,.94]);savefig(fig,10,"VisDrone_UAVDT_Transfer",pd.concat([xd.assign(panel="synthetic"),sel.assign(panel="real")],ignore_index=True),["FINAL_FACTOR_AP_EFFECTS.csv","UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv"],"Qualitative crosswalk only; no numeric beta, gain, scale or M2 input mapping to UAVDT.")
    save(manifest,out/"FINAL_PAPER_FIGURE_MANIFEST.csv");print("Generated",len(manifest),"figure format files",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
