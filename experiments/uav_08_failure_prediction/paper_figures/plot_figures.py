"""Generate publication figures from the exported CSV tables."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from p_rank_figures import detector_label
from matplotlib.colors import BoundaryNorm,ListedColormap
from matplotlib.patches import Patch

OUT=Path(__file__).resolve().parents[3]/"reports/results/uav_08_failure_prediction/final_paper_figures_20261206"
AREAS=["all","tiny","small","medium","large"]
COL=["#2C526E","#287F88","#D68B58","#7D6C9E","#4D8C72"]
STATE={"COVERED":"#2D927C","GAP":"#BD6650","UNCERTAIN":"#CCB36C"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#23394A","text.color":"#23394A","axes.titlesize":13,"axes.titleweight":"bold","figure.dpi":150,"savefig.dpi":300,"pdf.fonttype":42})
def main(out):
    def read(n):return pd.read_csv(out/n)
    def save(fig,name,source,foot=""):
        fig.text(.015,.012,f"VisDrone2019-DET Test-dev · 1,610 images per cell · {source}"+(" · "+foot if foot else ""),fontsize=7,color="#536779")
        fig.tight_layout(rect=[0,.035,1,.96])
        for ext in ("png","pdf"):fig.savefig(out/f"{name}.{ext}",bbox_inches="tight")
        plt.close(fig)
    q=read("base_4000_summary.csv");assert len(q)==4000
    d=sorted(q.D.unique());cmap=plt.get_cmap("tab20")
    # Full matrix and a ranked scatter overview.
    mat=q.pivot(index="p_slot",columns="D",values="tiny_ap_pct")[d]
    order=mat.max(axis=1).sort_values(ascending=False).index;mat=mat.loc[order]
    fig,ax=plt.subplots(figsize=(12,10))
    cmap2=ListedColormap(["#EFF2F2","#C9DDDB","#91C3BC","#58A6A3","#3C8594","#266278","#153B56"])
    bounds=[0,.1,1,3,5,7,10,max(11,float(mat.max().max())+.01)]
    im=ax.imshow(mat,aspect="auto",interpolation="nearest",cmap=cmap2,norm=BoundaryNorm(bounds,cmap2.N))
    ax.set(xticks=range(20),xticklabels=d,yticks=np.arange(0,200,10),yticklabels=order[::10],xlabel="Detector configuration",ylabel="P (sorted by best Tiny AP)",title="200 P × 20 D: measured Tiny AP50:95")
    cb=fig.colorbar(im,ax=ax,pad=.015,ticks=[.05,.55,2,4,6,8.5,(10+bounds[-1])/2]);cb.ax.set_yticklabels(["<0.1","0.1–<1","1–<3","3–<5","5–<7","7–<10","≥10"]);cb.set_label("Tiny AP (%)")
    save(fig,"01_4000_tiny_heatmap","BASE_4000, 4,000 measured pairs","D identities in detectors_20.csv")
    top=q.nlargest(20,"tiny_ap_pct").copy()
    fig,axes=plt.subplots(1,2,figsize=(22,10),gridspec_kw={"width_ratios":[1.15,1]})
    ax=axes[0]
    for j,k in enumerate(d):
        g=q[q.D==k];ax.scatter(g.all_ap_pct,g.tiny_ap_pct,s=16,alpha=.45,color=cmap(j),label=detector_label(g.iloc[0]),edgecolors="none")
    # Mutually exclusive point-estimate bands, independent of the CI/latency oracle.
    bands=[(0,1),(1,3),(3,7),(7,10),(10,np.inf)]
    rows=[]
    for lo,hi in bands:
        n=int(((q.tiny_ap_pct>=lo)&(q.tiny_ap_pct<hi)).sum())
        rows.append(dict(lower_pct=lo,upper_pct=hi if np.isfinite(hi) else None,
                         cells=n,share_pct=100*n/len(q)))
    assert sum(r["cells"] for r in rows)==len(q)
    pd.DataFrame(rows).to_csv(out/"tiny_ap_band_counts.csv",index=False)
    ymax=max(11.8,float(q.tiny_ap_pct.max())+.6)
    ax.set_ylim(-.15,ymax)
    for t in (1,3,7,10):
        ax.axhline(t,color="#865E4B" if t==10 else "#758695",ls="--",lw=.8)
    for (lo,hi),r in zip(bands,rows):
        upper=min(hi,ymax)
        label=f'{lo:g}–<{hi:g}%' if np.isfinite(hi) else '≥10%'
        ax.text(.985,(lo+upper)/2,f'{label}: {r["cells"]:,} ({r["share_pct"]:.1f}%)',
                transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=9,
                bbox=dict(facecolor="white",edgecolor="none",alpha=.88,pad=2))
    ax.set(xlabel="Overall AP50:95 (%)",ylabel="Tiny AP50:95 (%)",title="A  All 4,000 measured pairs");ax.grid(alpha=.17);ax.legend(ncols=2,fontsize=7.5,loc="upper left",frameon=False)
    ax=axes[1];g=top.iloc[::-1];y=np.arange(len(g))
    ax.barh(y,g.tiny_ap_pct,color=[cmap(d.index(k)) for k in g.D],height=.72)
    ax.errorbar(g.tiny_ap_pct,y,xerr=[np.maximum(0,g.tiny_ap_pct-g.tiny_ci_low_pct),np.maximum(0,g.tiny_ci_high_pct-g.tiny_ap_pct)],fmt="none",ecolor="#334A5C",capsize=2,lw=.8)
    ax.set(yticks=y,yticklabels=[f"{p} · {k} | {c}" for p,k,c in zip(g.p_slot,g.D,g.p_parameters)],xlabel="Tiny AP50:95 (%)",title="B  Top 20 by Tiny AP");ax.axvline(10,color="#A15E4D",ls="--",label="10% reference");ax.axvline(7,color="#758695",ls="--",label="7% reference");ax.legend(loc="lower right",frameon=False,fontsize=8);ax.grid(axis="x",alpha=.15);ax.tick_params(axis="y",labelsize=8)
    save(fig,"02_4000_overview_top20","BASE_4000; top 20 are point-estimate ranked","95% image-bootstrap intervals; D04 YOLO26s T1280/I1280; D15 YOLOv8s T640/I1536; D19 YOLO11s T1280/I1536 (FP32)")
    # P-level oracle, performance bands and measured degradation burden.
    p=q.groupby("p_slot").agg(best_tiny=("tiny_ap_pct","max"),features=("p_features","first"),n=("degradation_count","first")).reset_index()
    def oracle(g,t):
        s=g[f"decision_tiny{t}"];return "COVERED" if (s=="PASS").any() else "GAP" if (s=="FAIL").all() else "UNCERTAIN"
    tt=[]
    for n,g in q.groupby("p_slot"):
        r={"p_slot":n}
        for t in (3,5,7,10):r[f"state{t}"]=oracle(g,t)
        tt.append(r)
    p=p.merge(pd.DataFrame(tt),on="p_slot").sort_values("best_tiny",ascending=False)
    p.to_csv(out/"p_level_performance.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    a=ax[0]
    for state,c in STATE.items():
        m=p.state10==state;a.scatter(np.arange(len(p))[m],p.best_tiny[m],s=24,color=c,label=state,zorder=3)
    a.axhline(10,ls="--",c="#8D5143");a.axhline(7,ls=":",c="#596E80");a.set(xlabel="P rank (best measured Tiny AP)",ylabel="Best Tiny AP50:95 across 20 D (%)",title="A  Empirical performance boundary");a.legend(frameon=False);a.grid(alpha=.15)
    a=ax[1];bottom=np.zeros(4)
    for st,c in STATE.items():
        n=np.array([sum(p[f"state{t}"]==st) for t in (3,5,7,10)]);a.bar(range(4),n,bottom=bottom,color=c,label=st)
        for j,v in enumerate(n):
            if v>0:a.text(j,bottom[j]+v/2,str(v),ha="center",va="center",fontsize=9,color="white" if st!="UNCERTAIN" else "#26384A")
        bottom+=n
    a.set(xticks=range(4),xticklabels=["3%","5%","7%","10%"],ylabel="P configurations",title="B  Confidence-bound oracle (≤100 ms)")
    save(fig,"03_empirical_gap_boundary","200 measured P × fixed 20 D","10% primary; other thresholds sensitivity")
    # Observed burden: count is not a calibrated physical severity.
    fig,ax=plt.subplots(figsize=(10,5)); levels=sorted(p.n.unique()); y=[p.loc[p.n==l,"best_tiny"].to_numpy() for l in levels]
    ax.boxplot(y,positions=levels,patch_artist=True,boxprops={"facecolor":"#A5CECA","edgecolor":"#507C7C"},medianprops={"color":"#213E51","linewidth":1.6},showfliers=True,flierprops={"markersize":3,"markeredgecolor":"#708C9C"})
    ax.set(xticks=levels,xticklabels=[f"{l}\n(n={len(v)})" for l,v in zip(levels,y)],xlabel="Number of active non-Normal degradation leaves",ylabel="Best Tiny AP50:95 (%)",title="Degradation burden and measured performance")
    ax.axhline(10,c="#9A6054",ls="--");ax.grid(axis="y",alpha=.15);save(fig,"04_degradation_burden","200 measured P","Count is descriptive, not physical severity")
    # Leaf-level associations, including each size; matched detector effects are separate.
    po=q.groupby("p_slot").agg(features=("p_features","first"),**{a:(a+"_ap_pct","max") for a in AREAS}).reset_index()
    leaf=[]
    for f in sorted(set("|".join(po.features).split("|"))):
        v=po[po.features.str.split("|").map(lambda x:f in x)]
        leaf.append({"feature":f,"n_P":len(v),**{a:float(v[a].median()) for a in AREAS}})
    f=pd.DataFrame(leaf).sort_values("tiny");f.to_csv(out/"feature_associations.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,9));a=f[AREAS].to_numpy()
    im=ax.imshow(a,aspect="auto",cmap="YlGnBu",vmin=0,vmax=max(1,a.max()))
    ax.set(xticks=range(5),xticklabels=["Overall","Tiny","Small","Medium","Large"],yticks=range(len(f)),yticklabels=[f"{r.feature} (n={r.n_P})" for r in f.itertuples()],title="Observed degradation-feature associations")
    for i in range(a.shape[0]):
        for j in range(5):ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if a[i,j]>.55*a.max() else "#23394A")
    fig.colorbar(im,ax=ax,pad=.015,label="Median of best measured AP by P (%)")
    save(fig,"05_feature_size_associations","BASE_4000","Overlapping P groups; associations, not isolated causal effects")
    m=read("matched_detector_effects.csv").sort_values("mean_delta_tiny_pp")
    fig,ax=plt.subplots(figsize=(12,6.7));x=m[[f"mean_delta_{a}_pp" for a in AREAS]].to_numpy();lim=max(abs(x).max(),.1)
    im=ax.imshow(x,aspect="auto",cmap="RdBu",vmin=-lim,vmax=lim)
    ax.set(xticks=range(5),xticklabels=["Overall","Tiny","Small","Medium","Large"],yticks=range(len(m)),yticklabels=[f"{r.contrast} ({r.D_from} → {r.D_to})" for r in m.itertuples()],title="Matched detector-setting effects across identical P")
    for i in range(x.shape[0]):
        for j in range(5):ax.text(j,i,f"{x[i,j]:+.2f}",ha="center",va="center",color="white" if abs(x[i,j])>.65*lim else "#24384A",fontsize=8)
    fig.colorbar(im,ax=ax,pad=.015,label="Mean AP change (pp)")
    save(fig,"06_matched_detector_effects","200 paired P per listed contrast","Only accepted matched detector contrasts; not independent physical effects")
    # Paired point comparison, with separate panels for the two fixed detector settings.
    v=read("unseen_prediction_validation.csv");order=sorted(v.validation_P.unique())
    fig,axs=plt.subplots(1,2,figsize=(14,6.1),sharey=True)
    for a,k,name in zip(axs,["D04","D19"],["D04 · YOLO26s T1280 / I1280","D19 · YOLO11s T1280 / I1536"]):
        z=v[v.D==k].set_index("validation_P").loc[order];y=np.arange(len(z));meas=z.tiny_map50_95_pct.to_numpy();forecast=z.prediction_tiny_pct.to_numpy()
        a.hlines(y,meas,forecast,color="#9EAAB1",lw=1.8,zorder=1)
        a.scatter(forecast,y,s=62,marker="D",color="#264B70",label="Predicted",zorder=3)
        a.scatter(meas,y,s=65,marker="o",color="#D08051",label="Measured",zorder=3)
        for j,(m,p) in enumerate(zip(meas,forecast)):
            if abs(m-p)>.3:
                a.text(m,j+.21,f"{m:.2f}",ha="center",va="center",fontsize=8,color="#B3653C")
                a.text(p,j-.21,f"{p:.2f}",ha="center",va="center",fontsize=8,color="#264B70")
            else:a.text(max(m,p)+.15,j,f"{m:.2f} / {p:.2f}",ha="left",va="center",fontsize=7,color="#536575")
        a.axvline(7,c="#8899A4",ls=":",lw=.8);a.axvline(10,c="#A36A56",ls="--",lw=.9)
        a.set(xlim=(-.2,11.5),yticks=y,yticklabels=order,xlabel="Tiny AP50:95 (%)",title=name)
        a.set_ylim(len(z)-.5,-.5);a.grid(axis="x",alpha=.16)
    axs[0].set_ylabel("Held degradation configuration")
    handles,lab=axs[0].get_legend_handles_labels();fig.legend(handles,lab,loc="upper center",ncols=2,frameon=False,bbox_to_anchor=(.5,.995))
    fig.suptitle("Frozen prediction and measured performance",fontsize=15,fontweight="bold",y=1.04)
    save(fig,"07_unseen_prediction_validation","16 cells; 8 held P × 2 D; FP32","P parameters in unseen_prediction_validation.csv")
    g=read("guided_augmentation.csv")
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for a,(_,r) in zip(axs,g.iterrows()):
        xx=np.arange(5);before=np.array([r[f"{k}_before_pct"] for k in AREAS]);after=np.array([r[f"{k}_after_pct"] for k in AREAS])
        a.bar(xx-.18,before,.35,label="CONTROL",color="#8CA1B3");a.bar(xx+.18,after,.35,label=r.recommendation,color="#278D82")
        a.set(xticks=xx,xticklabels=["All","Tiny","Small","Medium","Large"],ylabel="AP50:95 (%)",title=f"{r.validation_P}: {r.recommendation}");a.legend(frameon=False,fontsize=9)
        a.text(.02,.97,f"Tiny change: {r.tiny_delta_pp:+.3f} pp\n95% CI [{r.tiny_ci_low_pp:+.3f}, {r.tiny_ci_high_pp:+.3f}]",transform=a.transAxes,va="top",fontsize=9)
    save(fig,"08_guided_augmentation","2 held-P matched pairs; YOLOv8s T1280 / I1280, seed42","One-epoch interventions; 200 shared image-bootstrap draws")
    # Refresh generated-data and figure hashes without including the manifest itself.
    p=out/"manifest.json";manifest=json.loads(p.read_text())
    def sha(f):
        with f.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
    manifest["files"]={f.name:{"sha256":sha(f),"size":f.stat().st_size} for f in sorted(out.iterdir()) if f.is_file() and f.name not in ("manifest.json","SHA256SUMS.txt")}
    p.write_text(json.dumps(manifest,indent=2))
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file() and f.name!="SHA256SUMS.txt"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);main(p.parse_args().out)


