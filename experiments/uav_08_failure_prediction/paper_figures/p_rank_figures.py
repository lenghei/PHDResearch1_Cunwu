from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from export_data import OUT

def detector_label(r):
    extra=[]
    if r.strategy!="FullFrame": extra.append("SAHI")
    if r.postprocessing!="NMS": extra.append("E2E")
    if pd.notna(r.preprocessing) and str(r.preprocessing): extra.append(str(r.preprocessing).replace("_Pre",""))
    if str(r.tta).lower()=="true": extra.append("TTA")
    return f"{r.D} {r.model} / I{r.infer_px} / {r.precision}"+(" / "+", ".join(extra) if extra else "")

def main(out=OUT):
    q=pd.read_csv(out/"base_4000_summary.csv")
    assert len(q)==4000 and q.groupby("p_slot").D.nunique().eq(20).all()
    best=q.sort_values(["tiny_ap_pct","D"],ascending=[False,True]).drop_duplicates("p_slot").copy()
    best.insert(0,"p_rank",range(1,len(best)+1))
    best.to_csv(out/"p_best_tiny_rank.csv",index=False)
    g=best.head(20).copy()
    g.to_csv(out/"p_top20_best_tiny.csv",index=False)
    g=g.iloc[::-1]
    y=np.arange(len(g))
    colors=["#2B7590","#B48143","#7386AB","#629883","#476B87"]
    cols=["tiny_ap_pct","all_ap_pct","small_ap_pct","medium_ap_pct","large_ap_pct"]
    fig,(a,b)=plt.subplots(1,2,figsize=(17,10),gridspec_kw={"width_ratios":[1.15,1]},sharey=True)
    a.barh(y,g.tiny_ap_pct,color=colors[0],height=.72)
    a.errorbar(g.tiny_ap_pct,y,xerr=[np.maximum(0,g.tiny_ap_pct-g.tiny_ci_low_pct),np.maximum(0,g.tiny_ci_high_pct-g.tiny_ap_pct)],fmt="none",ecolor="#243B4D",capsize=2)
    for t,c in [(7,"#8B795A"),(10,"#A15E4D")]:
        a.axvline(t,color=c,ls="--",lw=1.2,label=f"{t}% reference")
    a.set_yticks(y,[f"{r.p_rank:02d}  {r.p_slot} | {r.p_parameters}\n{detector_label(r)}" for r in g.itertuples()],fontsize=8)
    a.set(xlabel="Tiny AP50:95 (%)",title="A  Best measured Tiny AP by unique P")
    a.legend(loc="lower right",frameon=False);a.grid(axis="x",alpha=.2)
    vals=g[cols[1:]].to_numpy()
    im=b.imshow(vals,aspect="auto",origin="lower",cmap="YlGnBu",vmin=0,vmax=max(40,float(vals.max())))
    b.set_xticks(range(4),["Overall","Small","Medium","Large"])
    b.tick_params(axis="y",left=False,labelleft=False)
    b.set_title("B  Other AP at the same winning D")
    for i in range(len(g)):
        for j in range(4):
            v=vals[i,j];b.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if im.norm(v)>.65 else "#143145",fontsize=9)
    fig.colorbar(im,ax=b,pad=.02,label="AP50:95 (%)")
    fig.suptitle("Top 20 unique degradation configurations by Tiny AP",fontsize=19,fontweight="bold")
    fig.text(.02,.012,"VisDrone2019-DET Test-dev · 1,610 images per cell · best D among the measured 20 · 95% image-bootstrap intervals · Normal is included",fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.95])
    for ext in ("png","pdf"):fig.savefig(out/f"12_top20_unique_p.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
    # Parameter-associated empirical performance: each level among the observed P, using best D.
    rec=[]
    for leaf in sorted({x for fs in best.p_features for x in fs.split("|") if x!="Normal"}):
        h=best[best.p_features.str.split("|",regex=False).apply(lambda x:leaf in x)]
        rec.append(dict(feature=leaf,n_P=len(h),median_best_tiny_pct=h.tiny_ap_pct.median(),q25=h.tiny_ap_pct.quantile(.25),q75=h.tiny_ap_pct.quantile(.75),median_other_overall_pct=h.all_ap_pct.median()))
    s=pd.DataFrame(rec).sort_values("median_best_tiny_pct",ascending=False)
    s.to_csv(out/"p_feature_empirical_performance.csv",index=False)
    s=s.iloc[::-1];y=np.arange(len(s))
    fig,ax=plt.subplots(figsize=(10,10))
    ax.errorbar(s.median_best_tiny_pct,y,xerr=[s.median_best_tiny_pct-s.q25,s.q75-s.median_best_tiny_pct],fmt="o",color="#287F88",ecolor="#9ABBC4",capsize=3)
    ax.set_yticks(y,[f"{x}  (n={n})" for x,n in zip(s.feature,s.n_P)])
    ax.set(xlabel="Best measured Tiny AP50:95 (%) across 20 D",title="Degradation features ranked by median best Tiny AP")
    ax.grid(axis="x",alpha=.2)
    fig.text(.02,.012,"Observed feature-containing P; median and interquartile range. Co-occurring features are not controlled.",fontsize=9)
    fig.tight_layout(rect=[0,.035,1,1])
    for ext in ("png","pdf"):fig.savefig(out/f"13_p_feature_performance.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":main()
