"""Create evidence-linked publication plots and a read-only HTML index."""
import argparse,hashlib,html,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"datasets/local_runs/uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
PRUNE=ROOT/"datasets/local_runs/uav_06_gap_analysis/boundary_feasibility_20261205_final"
CPU=ROOT/"datasets/local_runs/uav_08_failure_prediction/final_prediction_20261206"
OLD=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
P7=ROOT/"datasets/local_runs/uav_07_static_gap_targeted_retraining/epoch1_diagnostic_20261205"
AREAS=["all","tiny","small","medium","large"]
COLORS={"PASS":"#388D7D","FAIL":"#B96A57","UNCERTAIN":"#D7B261","COVERED":"#388D7D","GAP":"#B96A57"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,"savefig.dpi":300,"pdf.fonttype":42})
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def checked(folder,n):
    h={s.split(maxsplit=1)[1].strip():s.split(maxsplit=1)[0] for s in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()}
    p=folder/n
    assert sha(p)==h[n],n
    return p
def main(frozen,result,out):
    out.mkdir(parents=True,exist_ok=True)
    figdir=out/"figures";figdir.mkdir(exist_ok=True)
    figures=[]
    sources=[]
    def load_csv(p):return pd.read_csv(p)
    def data(name,df,source):
        f=out/name;df.to_csv(f,index=False)
        sources.append(dict(artifact=name,source_run=source.parent.name,source_file=source.name,source_sha256=sha(source),generator_sha256=sha(Path(__file__))))
        return f
    def save(fig,name,table,foot):
        fig.text(.015,.012,foot,fontsize=8,color="#506879");fig.tight_layout(rect=[0,.04,1,.96])
        for ext in ("png","pdf"):
            f=figdir/(name+"."+ext);fig.savefig(f,dpi=300,bbox_inches="tight")
            figures.append(dict(figure=f.name,sha256=sha(f),data_csv=table.name,data_sha256=sha(table),generator_sha256=sha(Path(__file__))))
        plt.close(fig)
    bsrc=checked(BASE,"verified_measured_matrix.csv");q=load_csv(bsrc);assert len(q)==4000
    for a in AREAS:q[a+"_ap_pct"]=100*q[a+"_map50_95"]
    cols=["p_slot","p_features","D","model","infer_px","precision","strategy","checkpoint_sha256","images","source_receipt_sha256",*[a+"_ap_pct" for a in AREAS],*[f"decision_tiny{t}" for t in (3,5,7,10)]]
    bdata=data("BASE_4000_FIGURE_DATA.csv",q[["p_slot","D","tiny_ap_pct","source_receipt_sha256"]],bsrc)
    m=q.pivot(index="p_slot",columns="D",values="tiny_ap_pct")
    order=m.max(axis=1).sort_values(ascending=False).index;m=m.loc[order]
    fig,ax=plt.subplots(figsize=(12,9))
    cmap=ListedColormap(["#F4F5F5","#CADAD9","#92C0BB","#56A5A4","#327F91","#255970","#112F49"])
    bounds=[0,.1,1,3,5,7,10,max(11.1,m.max().max()+.01)]
    im=ax.imshow(m,aspect="auto",interpolation="nearest",cmap=cmap,norm=BoundaryNorm(bounds,cmap.N))
    ax.set(xticks=range(20),xticklabels=m.columns,yticks=np.arange(0,200,10),yticklabels=order[::10],xlabel="Detector configuration",ylabel="P ranked by best Tiny AP",title="200 P × 20 D — measured Tiny AP50:95")
    cb=fig.colorbar(im,ax=ax,ticks=[.05,.55,2,4,6,8.5,(10+bounds[-1])/2]);cb.set_label("Tiny AP (%)");cb.ax.set_yticklabels(["<0.1","0.1–<1","1–<3","3–<5","5–<7","7–<10","≥10"])
    save(fig,"01_4000_heatmap",bdata,"VisDrone Test-dev · 1,610 images per cell · complete measured 4,000 cells")
    p=q.sort_values(["tiny_ap_pct","D"],ascending=[False,True]).drop_duplicates("p_slot")
    p=p[["p_slot","p_features","D","model","infer_px",*[a+"_ap_pct" for a in AREAS]]].copy()
    for t in (3,5,7,10):
        p[f"state{t}"]=p.p_slot.map(q.groupby("p_slot")[f"decision_tiny{t}"].apply(lambda x:"COVERED" if (x=="PASS").any() else "GAP" if (x=="FAIL").all() else "UNCERTAIN"))
    p.insert(0,"rank",range(1,201));pdat=data("P_BEST_AP_BOUNDARY.csv",p,bsrc)
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5))
    for k,c in COLORS.items():
        if k not in ("GAP","COVERED","UNCERTAIN"):continue
        g=p[p.state10==k];a.scatter(g["rank"],g.tiny_ap_pct,s=22,color=c,label=k)
    a.axhline(10,color="#B96A57",ls="--");a.axhline(7,color="#A18B57",ls=":");a.set(xlabel="Unique P rank",ylabel="Best measured Tiny AP (%)",title="A  Best D among all 20");a.legend(frameon=False)
    for k,c in zip(["all","small","medium","large"],["#57648B","#86ACB1","#287D8B","#C89460"]):b.plot(p["rank"],p[k+"_ap_pct"],label=k.title(),color=c,lw=1.2)
    b.set(xlabel="Unique P rank",ylabel="AP50:95 (%)",title="B  Other AP at the same best-Tiny D");b.legend(frameon=False)
    save(fig,"02_performance_boundary",pdat,"Ranked point estimates; colors are measured joint oracle at original 10% (historical device/cache-specific).")
    facts=[]
    for f in sorted({v for s in p.p_features for v in s.split("|")}):
        g=p[p.p_features.str.split("|",regex=False).apply(lambda x:f in x)]
        for t in (3,5,7,10):
            for k in ("COVERED","GAP","UNCERTAIN"):facts.append(dict(feature=f,threshold=t,n_P=len(g),state=k,count=(g[f"state{t}"]==k).sum(),median_best_tiny_pct=g.tiny_ap_pct.median()))
    fdf=pd.DataFrame(facts);fdat=data("FEATURE_EMPIRICAL_GAP.csv",fdf,bsrc)
    fig,axes=plt.subplots(1,2,figsize=(13,9),sharey=True)
    order=fdf[fdf.threshold==10].drop_duplicates("feature").sort_values("median_best_tiny_pct").feature
    for ax,t in zip(axes,(7,10)):
        g=fdf[fdf.threshold==t].pivot(index="feature",columns="state",values="count").loc[order]
        y=np.arange(len(g));left=np.zeros(len(g))
        for k in ("GAP","UNCERTAIN","COVERED"):
            v=g[k]/g.sum(axis=1);ax.barh(y,v,left=left,label=k,color=COLORS[k]);left+=v
        ax.set(yticks=y,yticklabels=[f"{i} (n={n})" for i,n in zip(g.index,g.sum(axis=1))],xlim=(0,1),xlabel="Fraction of measured P",title=f"Tiny threshold {t}%")
    axes[1].legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.13),ncols=3)
    save(fig,"03_features_and_empirical_gap",fdat,"Feature-containing observed P only; co-occurring features are not controlled; no full-space prevalence claim.")
    psrc=checked(PRUNE,"DETECTOR_PRUNING.csv");pr=load_csv(psrc);prdat=data("DETECTOR_PRUNING.csv",pr,psrc)
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8))
    for t,c in zip((3,5,7,10),["#26677F","#4D9A93","#B79A63","#BD6650"]):a.plot(pr.retained_D,pr[f"covered_tiny{t}"],"o-",label=f"τ={t}%",color=c)
    a.axvline(4,ls="--",color="#667788");a.set(xlabel="Retained D",ylabel="Covered P",title="A  Coverage retained");a.legend(frameon=False)
    b.plot(pr.retained_D,pr.evaluation_cell_saving_pct,"o-",color="#26677F");b.axvline(4,ls="--",c="#667788");b.set(xlabel="Retained D",ylabel="Evaluation cells saved (%)",title="B  Evaluation cost")
    save(fig,"04_detector_pruning",prdat,"Historical measured 200 P; selected 4D=D04,D09,D11,D19; pruning is not an independent result.")
    # Original grouped predictions, no re-fit.
    static=load_csv(frozen/"STATIC_GAP_FINAL_AUDIT.csv");stdata=data("STATIC_GAP_FINAL_AUDIT.csv",static,frozen/"STATIC_GAP_FINAL_AUDIT.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,t in zip(axes,(7,10)):
        g=static[(static.threshold==t)&(static.scope=="BASE4000")].pivot(index="static_group",columns="state",values="n")
        bot=np.zeros(len(g))
        for k in ("FAIL","UNCERTAIN","PASS"):
            z=g[k]/g.sum(axis=1);ax.bar(g.index,z,bottom=bot,color=COLORS[k],label=k)
            for i,(v,n) in enumerate(zip(z,g[k])):
                if v>.025:ax.text(i,bot[i]+v/2,str(n),ha="center",va="center")
            bot+=z.to_numpy()
        ax.set(ylim=(0,1),title=f"Tiny {t}%",ylabel="Fraction of measured cells");ax.tick_params(axis="x",labelrotation=10)
    axes[1].legend(frameon=False);save(fig,"05_static_coverage_predictive_value",stdata,"Logical static coverage is an approximation, not an empirical PASS label. BASE_4000 only.")
    cv=load_csv(frozen/"BASELINE_PREDICTIVE_COMPARISON.csv");cvdat=data("BASELINE_PREDICTIVE_COMPARISON.csv",cv,frozen/"BASELINE_PREDICTIVE_COMPARISON.csv")
    methods=["Always_FAIL","Static_Coverage","M4_Tree","M4_RF","M5_Tree","M5_RF"]
    x=np.arange(len(methods));labs=["Always fail","Static rule","P+D tree","P+D RF","P+D+static tree","P+D+static RF"]
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,t in zip(axes,(7,10)):
        g=cv[(cv.threshold==t)&(cv["mode"]=="binary")].set_index("method").loc[methods]
        for i,(k,c) in enumerate([("balanced_accuracy","#2D6A83"),("PASS_precision","#47998C"),("PASS_recall","#D49B69")]):
            ax.bar(x+(i-1)*.25,g[k]*100,.24,label=k.replace("_"," "),color=c)
        ax.set(xticks=x,xticklabels=labs,ylim=(0,105),ylabel="Percent (%)",title=f"Tiny {t}%: binary oracle");ax.tick_params(axis="x",rotation=45)
    axes[1].legend(frameon=False,fontsize=9);save(fig,"06_grouped_baseline_prediction",cvdat,"Original complete-P five-fold OOF, fixed methods. Binary excludes UNCERTAIN; all three-state results in CSV. Absent PASS precision = NA.")
    newfile=result/"COMBINED_40_CELL_PREDICTION_RESULTS.csv"
    if not newfile.exists():newfile=result/"COMBINED_AVAILABLE_PREDICTION_RESULTS.csv"
    if not newfile.exists():newfile=frozen/"UAV08_ORIGINAL_PREDICTION_RESULTS.csv"
    v=load_csv(newfile)
    # Ensure the historical-only plot is labelled 16, not 40.
    if "batch" not in v:v["batch"]="UAV08"
    vdata=data("PREDICTION_VALIDATION_FIGURE_DATA.csv",v[["batch","cell_id","validation_P","D","p_features","prediction_tiny_pct","prediction_lower90_pct","prediction_upper90_pct","tiny_map50_95_pct","actual_tiny_low_pct","actual_tiny_high_pct"]],newfile)
    fig,axes=plt.subplots(1,2,figsize=(13,max(5,len(v)//4*.38+.8)),sharey=True)
    for ax,(d,g) in zip(axes,v.groupby("D",sort=True)):
        g=g.sort_values(["batch","validation_P"]);y=np.arange(len(g))
        ax.hlines(y,g.tiny_map50_95_pct,g.prediction_tiny_pct,color="#B8C2C9")
        ax.scatter(g.prediction_tiny_pct,y,marker="x",color="#BD6650",label="Frozen prediction")
        ax.errorbar(g.tiny_map50_95_pct,y,xerr=[np.maximum(0,g.tiny_map50_95_pct-g.actual_tiny_low_pct),np.maximum(0,g.actual_tiny_high_pct-g.tiny_map50_95_pct)],fmt="o",color="#2B7188",capsize=2,label="Measured / 95% image CI")
        ax.axvline(7,ls="--",c="#AB8D52");ax.axvline(10,ls=":",c="#AB8D52");ax.set(yticks=y,yticklabels=g.validation_P,xlabel="Tiny AP50:95 (%)",title=d,ylim=(len(g)-.5,-.5));ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f"Frozen prediction vs observed AP — {len(v)} measured dual-D cells",fontsize=15)
    save(fig,"07_prediction_validation",vdata,"New P configurations only, shared previously used Test-dev image population. No prospective result claimed for unmeasured cells.")
    full=result/"FULL20D_GAP_VALIDATION.csv"
    if full.exists():
        cfile=result/("FINAL_60_CELL_RESULTS.csv" if (result/"FINAL_60_CELL_RESULTS.csv").exists() else "PARTIAL_CELL_RESULTS.csv")
        c=load_csv(cfile);cases=load_csv(full).P.unique();c=c[c.validation_P.isin(cases)]
        cdat=data("FULL20D_CASE_FIGURE_DATA.csv",c[["validation_P","D","prediction_tiny_pct","tiny_map50_95_pct","actual_tiny_low_pct","actual_tiny_high_pct",*[f"prediction_state{t}" for t in (7,10)],*[f"actual_device_joint_state{t}" for t in (7,10)]]],cfile)
        fig,axes=plt.subplots(len(cases),1,figsize=(13,4.5*len(cases)),squeeze=False)
        for ax,(P,g) in zip(axes[:,0],c.groupby("validation_P")):
            g=g.sort_values("D");x=np.arange(len(g))
            ax.bar(x-.17,g.prediction_tiny_pct,.34,color="#E0A58B",label="Frozen prediction")
            ax.bar(x+.17,g.tiny_map50_95_pct,.34,color="#438899",label="Measured")
            ax.set(xticks=x,xticklabels=g.D,ylabel="Tiny AP (%)",title=P);ax.axhline(7,ls="--",c="#AC8B51");ax.axhline(10,ls=":",c="#AC8B51");ax.legend(frameon=False)
        save(fig,"08_complete20D_cases",cdat,"Only full 20D cases; same GPU and cache within P; no population accuracy from two cases.")
    aug=load_csv(result/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv")
    main_p=set(load_csv(P7/"P_MANIFEST.csv").query("group == 'MAIN'").P)
    h=aug[(aug.comparison=="CONTROL_TO_GUIDED")&(aug.metric=="map50_95")&aug.P.isin(main_p)]
    ar=h.groupby(["strategy","D","area"]).agg(n=("delta_pp","size"),mean_delta_pp=("delta_pp","mean"),median_delta_pp=("delta_pp","median")).reset_index()
    adata=data("AUGMENTATION_TRAINING_FIGURE_DATA.csv",ar,result/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv")
    ar["group"]=ar.strategy.str.replace("SINGLE_","")+" · "+ar.D
    a=ar.pivot(index="group",columns="area",values="mean_delta_pp")[AREAS]
    fig,ax=plt.subplots(figsize=(10,5.2));lim=max(.1,abs(a.to_numpy()).max());im=ax.imshow(a,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
    ax.set(xticks=range(5),xticklabels=["Overall","Tiny","Small","Medium","Large"],yticks=range(len(a)),yticklabels=a.index,title="Matched one-epoch augmentation effects")
    for i in range(len(a)):
        for j in range(5):ax.text(j,i,f"{a.iloc[i,j]:+.2f}",ha="center",va="center",color="white" if abs(a.iloc[i,j])>.6*lim else "#253D4F")
    fig.colorbar(im,ax=ax,label="Mean AP change (pp)");save(fig,"09_augmentation_effects",adata,"17 arms, primary matched P subset; not formal 100-epoch retraining. AP gains are not necessarily Gap closure.")
    n=load_csv(result/"FINAL_UNKNOWN_P_AUGMENTATION.csv");n=n[(n.area=="tiny")&(n.threshold==10)]
    ndat=data("UNKNOWN_P_AUGMENTATION_FIGURE_DATA.csv",n,result/"FINAL_UNKNOWN_P_AUGMENTATION.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.6));x=np.arange(len(n))
    a.bar(x-.17,n.before_pct,.34,color="#9DABAD",label="Control");a.bar(x+.17,n.after_pct,.34,color="#30878F",label="Guided");a.axhline(7,ls="--",c="#AB8D52");a.axhline(10,ls=":",c="#AB8D52");a.set(xticks=x,xticklabels=n.P+" "+n.strategy,ylabel="Tiny AP (%)",title="A  Matched AP");a.legend(frameon=False)
    b.errorbar(n.delta_pp,x,xerr=[n.delta_pp-n.ci_low_pp,n.ci_high_pp-n.delta_pp],fmt="o",color="#2E8292",capsize=3);b.axvline(0,c="#809099");b.set(yticks=x,yticklabels=n.P+" "+n.strategy,xlabel="Tiny AP change (pp)",title="B  Paired 95% image CI")
    save(fig,"10_unknown_P_guided_augmentation",ndat,"UAV-08 matched pairs, before/after fixed training weights; no new training or evaluation.")
    pd.DataFrame(figures).to_csv(out/"FIGURE_MANIFEST.csv",index=False)
    pd.DataFrame(sources).to_csv(out/"PAPER_EVIDENCE_INDEX.csv",index=False)
    summary=json.loads((result/"execution_summary.json").read_text())
    links="".join(f'<figure><img loading="lazy" src="figures/{html.escape(r["figure"])}"><figcaption>{html.escape(r["figure"])} · <a href="{html.escape(r["data_csv"])}">plot data</a></figcaption></figure>' for r in figures if r["figure"].endswith(".png"))
    (out/"index.html").write_text(f'<!doctype html><meta charset="utf-8"><title>UAV-10 evidence</title><style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;color:#213d4b;background:#fafafa}}figure{{background:white;border:1px solid #dae4e7;padding:18px;margin:20px 0}}img{{max-width:100%}}a{{color:#236c85}}</style><h1>UAV-10 Final Validation Evidence</h1><p>Status: {html.escape(summary["status"])} | New measured {summary["new_measured_cells"]}/60 | Dual-D measured {summary["combined_dual_D"]}/40 | full20D cases {summary["full20_cases_completed"]}/2</p><p>Original Tiny threshold 10%; sensitivity 3%, 5%, 7%. Same Test-dev images. No synthetic metrics.</p>{links}<p><a href="FIGURE_MANIFEST.csv">Figure manifest</a> · <a href="PAPER_EVIDENCE_INDEX.csv">Evidence index</a></p>',encoding="utf-8")
    print("Generated",len(figures)//2,"figures",out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--results",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.frozen,a.results,a.out)


