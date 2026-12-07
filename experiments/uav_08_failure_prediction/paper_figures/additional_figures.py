"""Supplement the portfolio and severity analysis using matched measured contrasts."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from export_data import BASE, OUT, checked,sha

AREAS=["all","tiny","small","medium","large"]
FAMILIES=[
    ["None","Motion_k7","Motion_k15","Motion_k21"],
    ["None","Defocus_r3","Defocus_r6"],
    ["None","Gauss_s5","Gauss_s15","Gauss_s30"],
    ["None","Shot_low","Shot_high"],
    ["None","JPEG_q75","JPEG_q50","JPEG_q25"],
    ["None","Haze_light","Haze_dense"],
    ["None","Downscale_x1_5","Downscale_x2"],
    ["Normal","Underexposed_mild","Underexposed_strong","LowLight"],
    ["Normal","Overexposed_mild","Overexposed_strong"],
]
def main(out,export):
    manifest=json.loads((out/"manifest.json").read_text())
    if export:
        p=checked(BASE,"one_factor_P_contrasts.csv");q=pd.read_csv(p,keep_default_na=False)
        cols=["P_from","P_to","D","from_feature","to_feature","from_P_features","to_P_features","same_hardware_cache",*[f"delta_{a}_pp" for a in AREAS]]
        q[cols].to_csv(out/"matched_degradation_pairs.csv",index=False)
        manifest["source_sha256"][p.name]={"run_id":BASE.name,"file":p.name,"sha256":sha(p)}
    q=pd.read_csv(out/"base_4000_summary.csv")
    g=q.groupby("D")
    rows=[]
    for d,x in g:
        r=dict(D=d,model=x.model.iloc[0],infer_px=x.infer_px.iloc[0],precision=x.precision.iloc[0],strategy=x.strategy.iloc[0],postprocessing=x.postprocessing.iloc[0],preprocessing=x.preprocessing.iloc[0],tta=x.tta.iloc[0],n=len(x))
        r.update({f"mean_{a}_pct":x[a+"_ap_pct"].mean() for a in AREAS})
        r.update({f"pass_tiny{t}":sum(x[f"decision_tiny{t}"]=="PASS") for t in (3,5,7,10)})
        rows.append(r)
    data=pd.DataFrame(rows).sort_values("mean_tiny_pct",ascending=False)
    data.to_csv(out/"detector_performance_summary.csv",index=False)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    def save(fig,name,foot):
        fig.text(.015,.012,"VisDrone2019-DET Test-dev · 1,610 images per cell · BASE_4000 · "+foot,fontsize=8,color="#536779")
        fig.tight_layout(rect=[0,.035,1,.96])
        for ext in ("png","pdf"):fig.savefig(out/(name+"."+ext),dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(14,8),gridspec_kw={"width_ratios":[1.8,1]})
    x=data[[f"mean_{a}_pct" for a in AREAS]].to_numpy()
    a=axs[0];im=a.imshow(x,cmap="YlGnBu",aspect="auto")
    a.set(xticks=range(5),xticklabels=["Overall","Tiny","Small","Medium","Large"],yticks=range(20),yticklabels=[f"{r.D}  {r.model} / I{r.infer_px} {r.precision}" + {"D07":" · NMS-free","D13":" · SAHI","D14":" · TTA","D16":" · CLAHE"}.get(r.D,"") for r in data.itertuples()],title="A  Mean measured AP across all 200 P")
    for i in range(20):
        for j in range(5):a.text(j,i,f"{x[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if x[i,j]>.6*x.max() else "#253B49")
    fig.colorbar(im,ax=a,pad=.01,label="AP50:95 (%)")
    a=axs[1];xx=data[[f"pass_tiny{t}" for t in (3,5,7,10)]].to_numpy();im=a.imshow(xx,cmap="Blues",aspect="auto")
    a.set(xticks=range(4),xticklabels=["3%","5%","7%","10%"],yticks=range(20),yticklabels=data.D,title="B  Confirmed PASS counts")
    for i in range(20):
        for j in range(4):a.text(j,i,str(xx[i,j]),ha="center",va="center",fontsize=8,color="white" if xx[i,j]>.6*xx.max() else "#253B49")
    fig.colorbar(im,ax=a,pad=.01,label="P configurations")
    save(fig,"09_detector_portfolio","Mixed hardware latency; per-D oracle scope only")
    # Within-family ordered levels; one-factor changes only.
    q=pd.read_csv(out/"matched_degradation_pairs.csv",keep_default_na=False)
    q=q[q.same_hardware_cache.astype(str).str.lower()=="true"]
    groups={}
    for r in q.to_dict("records"):
        f,t=r["from_feature"],r["to_feature"]
        if f=="None" and t.startswith(("Overexposed_","Underexposed_")):f="Normal"
        if t=="None" and f.startswith(("Overexposed_","Underexposed_")):t="Normal"
        family=next((z for z in FAMILIES if f in z and t in z and f!=t),None)
        if family is None:continue
        sign=1 if family.index(t)>family.index(f) else -1
        a,b=(f,t) if sign==1 else (t,f)
        p1,p2=(r["P_from"],r["P_to"]) if sign==1 else (r["P_to"],r["P_from"])
        key=(a,b,p1,p2,r["D"])
        groups[key]=[sign*float(r["delta_"+s+"_pp"]) for s in AREAS]
    rows=[]
    for a,b in sorted(set((a,b) for a,b,*_ in groups)):
        keys=[k for k in groups if k[:2]==(a,b)]
        data2=np.array([groups[k] for k in keys])
        rows.append(dict(from_level=a,to_level=b,n_PD=len(keys),n_P_pairs=len({k[2:4] for k in keys}),**{f"median_{s}_delta_pp":float(np.median(data2[:,j])) for j,s in enumerate(AREAS)}))
    s=pd.DataFrame(rows).sort_values("median_tiny_delta_pp")
    s.to_csv(out/"matched_severity_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(12,max(5,len(s)*.29)));x=s[[f"median_{a}_delta_pp" for a in AREAS]].to_numpy();lim=max(abs(x).max(),.1)
    im=ax.imshow(x,cmap="RdBu",aspect="auto",vmin=-lim,vmax=lim)
    ax.set(xticks=range(5),xticklabels=["Overall","Tiny","Small","Medium","Large"],yticks=range(len(s)),yticklabels=[f"{r.from_level} → {r.to_level} (P pairs={r.n_P_pairs})" for r in s.itertuples()],title="Matched degradation dose contrasts")
    for i in range(x.shape[0]):
        for j in range(5):ax.text(j,i,f"{x[i,j]:+.2f}",ha="center",va="center",fontsize=7,color="white" if abs(x[i,j])>.65*lim else "#253B49")
    fig.colorbar(im,ax=ax,pad=.02,label="Median AP change (pp)")
    save(fig,"10_matched_severity_effects","Same D, other P leaves fixed, same hardware/cache; small supports are descriptive")
    manifest["files"]={p.name:{"sha256":sha(p),"size":p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file() and p.name not in ("manifest.json","SHA256SUMS.txt")}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS.txt"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);p.add_argument("--export-local-source",action="store_true");a=p.parse_args();main(a.out,a.export_local_source)

