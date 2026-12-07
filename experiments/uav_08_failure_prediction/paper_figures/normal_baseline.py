"""Generate the Normal PSET101 baseline directly from the accepted 4,000-cell table."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from export_data import OUT

def main(out=OUT):
    q=pd.read_csv(out/"base_4000_summary.csv")
    g=q.loc[q.p_features.eq("Normal")].copy().sort_values("tiny_ap_pct",ascending=False)
    assert len(g)==20 and g.D.nunique()==20 and g.p_slot.nunique()==1 and g.images.eq(1610).all()
    cols=["all_ap_pct","tiny_ap_pct","small_ap_pct","medium_ap_pct","large_ap_pct"]
    assert g[cols].notna().all().all()
    g.insert(0,"tiny_rank",range(1,21))
    g.to_csv(out/"normal_20d_baseline.csv",index=False)
    def label(r):
        extras=[]
        if r.strategy!="FullFrame": extras.append("SAHI")
        if r.postprocessing!="NMS": extras.append("E2E")
        if pd.notna(r.preprocessing) and str(r.preprocessing): extras.append(str(r.preprocessing).replace("_Pre",""))
        if str(r.tta).lower()=="true": extras.append("TTA")
        return f"{r.D}  {r.model} / I{r.infer_px} / {r.precision}"+(" / "+", ".join(extras) if extras else "")
    values=g[cols].to_numpy()
    fig,ax=plt.subplots(figsize=(11.5,10))
    im=ax.imshow(values,aspect="auto",cmap="YlGnBu",vmin=0,vmax=max(40,float(values.max())),interpolation="nearest")
    ax.set_xticks(range(5),["Overall","Tiny","Small","Medium","Large"],fontsize=12,fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(20),[f"{i:02d}   {label(r)}" for i,r in enumerate(g.itertuples(),1)],fontsize=10)
    ax.tick_params(length=0,pad=8)
    for i in range(20):
        for j in range(5):
            val=values[i,j]
            ax.text(j,i,f"{val:.2f}",ha="center",va="center",fontsize=11,
                    color="white" if im.norm(val)>.65 else "#162D42",fontweight="bold" if j==1 else "normal")
    ax.set_xticks(np.arange(-.5,5,1),minor=True)
    ax.set_yticks(np.arange(-.5,20,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=1.2)
    ax.tick_params(which="minor",length=0)
    ax.add_patch(plt.Rectangle((.5,-.5),1,20,fill=False,edgecolor="#CB7840",linewidth=2.3,clip_on=False))
    for s in ax.spines.values():s.set_visible(False)
    cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label("AP50:95 (%)")
    fig.suptitle("Normal-image baseline across 20 detector configurations",fontsize=19,fontweight="bold",y=.98)
    fig.text(.5,.938,"VisDrone2019-DET Test-dev  |  PSET101 Normal  |  1,610 images per D  |  Sorted by Tiny AP",ha="center",fontsize=11,color="#42566C")
    fig.text(.02,.022,"T = training input size; I = inference input size. Values are measured AP50:95 percentages.",fontsize=9,color="#42566C")
    fig.tight_layout(rect=[0,.045,1,.91])
    for ext in ("png","pdf"):fig.savefig(out/f"11_normal_20d_baseline.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":main()
