"""Reproducible measured performance grades and diagnostic figures; no fitting."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[4]
PUBLIC=ROOT/"main/reports/results/uav_08_failure_prediction/final_paper_figures_20261206"
OUT=ROOT/"main/reports/results/uav_08_failure_prediction/prediction_refinement_20261207"
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"paper_figures"))
from parameter_labels import label
from p_rank_figures import detector_label
FAMS=["Motion","Defocus","Gaussian","Shot","JPEG","Haze","Rain","Downscale","Exposure +","Exposure -","Rolling"]
AREAS=["all","tiny","small","medium","large"]
LEVELS=["<0.1","0.1–<1","1–<3","3–<5","5–<7","7–<10","≥10"]
CUTS=[.1,1,3,5,7,10]
COLORS=["#E8EAEB","#C8D0D4","#A9C6CC","#77A9B1","#508B9D","#326B85","#1D405C"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,"savefig.dpi":300,"pdf.fonttype":42,"text.color":"#23394A"})

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(fig,name,out,foot):
    fig.text(.012,.012,foot,fontsize=8,color="#536779")
    fig.tight_layout(rect=[0,.035,1,.95])
    for ext in ("png","pdf"):fig.savefig(out/f"{name}.{ext}",bbox_inches="tight")
    plt.close(fig)

def family_level(k):
    # Descriptive within-family order, not calibrated severity shared by all families.
    definitions=[
        ["Motion_k7","Motion_k15","Motion_k21"],["Defocus_r3","Defocus_r6"],
        ["Gauss_s5","Gauss_s15","Gauss_s30"],["Shot_low","Shot_high"],
        ["JPEG_q75","JPEG_q50","JPEG_q25"],["Haze_light","Haze_dense"],
        ["Rain"],["Downscale_x1_5","Downscale_x2"],["Overexposed_mild","Overexposed_strong"],
        ["Underexposed_mild","Underexposed_strong","LowLight"],["RollingShutter"]]
    for i,f in enumerate(definitions):
        if k in f:return i,f.index(k)+1
    raise ValueError(k)

def main(out):
    m=json.loads((PUBLIC/"manifest.json").read_text())
    def read(name):
        p=PUBLIC/name
        assert sha(p)==m["artifact_files"][name]["sha256"],name
        return pd.read_csv(p)
    q=read("base_4000_summary.csv");assert len(q)==4000 and q.groupby("p_slot").D.nunique().eq(20).all()
    q["grade"]=np.digitize(q.tiny_ap_pct,CUTS)
    p=q.sort_values(["tiny_ap_pct","D"],ascending=[False,True]).drop_duplicates("p_slot").copy()
    p.insert(0,"P_rank",range(1,len(p)+1))
    for t in (3,5,7,10):
        st=q.groupby("p_slot")[f"decision_tiny{t}"].apply(lambda s:"COVERED" if (s=="PASS").any() else "GAP" if (s=="FAIL").all() else "UNCERTAIN")
        p[f"state{t}"]=p.p_slot.map(st)
        p[f"point_D_ge{t}"]=p.p_slot.map(q.groupby("p_slot").tiny_ap_pct.apply(lambda v:(v>=t).sum()))
    matrices=[];features=[]
    for r in p.itertuples():
        vals=np.zeros(len(FAMS),dtype=int)
        recipe=json.loads(r.numeric_recipe_json)
        for k,v in recipe.items():
            if k=="Normal":continue
            i,l=family_level(k);vals[i]=l
            features.append(dict(P=r.p_slot,feature=k,family=FAMS[i],level=l,parameter=label({k:v}),best_D=r.D,best_tiny_pct=r.tiny_ap_pct,best_all_pct=r.all_ap_pct))
        matrices.append(vals)
    pp=p[["P_rank","p_slot","p_parameters","D","model","infer_px","precision","grade","degradation_count",*[f"{a}_ap_pct" for a in AREAS],*[f"state{t}" for t in (3,5,7,10)],*[f"point_D_ge{t}" for t in (3,5,7,10)]]].copy()
    for j,f in enumerate(FAMS):pp[f+"_level"]=[v[j] for v in matrices]
    pp["shortfall_to7_pp"]=np.maximum(0,7-pp.tiny_ap_pct)
    pp["best_D_tiny_ci_low_pct"]=p.tiny_ci_low_pct
    pp["best_D_tiny_ci_high_pct"]=p.tiny_ci_high_pct
    pp["best_D_joint_state7"]=p.decision_tiny7
    pp["best_D_latency_ms"]=p.latency_ms
    pp.to_csv(out/"p_performance_grades.csv",index=False)
    pp.loc[pp.tiny_ap_pct.between(5,7,inclusive="left") | pp.state7.eq("UNCERTAIN")].sort_values(["shortfall_to7_pp","P_rank"]).to_csv(out/"near_7pct_boundary_candidates.csv",index=False)
    rows=[]
    for g in range(7):
        z=p[p.grade==g];v=q[q.grade==g]
        rows.append(dict(grade=g,AP_range_pct=LEVELS[g],PD_cells=len(v),P_best_in_grade=len(z),median_active_features=z.degradation_count.median(),**{f"median_{a}_at_best_tiny_D_pct":z[f"{a}_ap_pct"].median() for a in AREAS}))
    counts=pd.DataFrame(rows)
    counts.to_csv(out/"performance_grade_summary.csv",index=False)
    th=[]
    for t in (3,5,7,10):
        v=p[f"state{t}"]
        th.append(dict(threshold_pct=t,total_P=len(p),COVERED=(v=="COVERED").sum(),GAP=(v=="GAP").sum(),UNCERTAIN=(v=="UNCERTAIN").sum(),PD_point_ge=int((q.tiny_ap_pct>=t).sum()),PD_joint_PASS=int((q[f"decision_tiny{t}"]=="PASS").sum()),PD_joint_FAIL=int((q[f"decision_tiny{t}"]=="FAIL").sum()),PD_joint_UNCERTAIN=int((q[f"decision_tiny{t}"]=="UNCERTAIN").sum())))
    pd.DataFrame(th).to_csv(out/"threshold_coverage.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(16,8),gridspec_kw={"width_ratios":[1.6,1,1.3]},sharey=True)
    ax=axes[0];im=ax.imshow(matrices,aspect="auto",cmap=ListedColormap(["#F4F5F5","#AACCD0","#5E9DAB","#215D75"]),vmin=-.5,vmax=3.5,interpolation="nearest")
    ax.set_xticks(range(len(FAMS)),FAMS,rotation=48,ha="right")
    ax.set_yticks(range(0,200,10),[f"{i+1:03d} · {p.iloc[i].p_slot}" for i in range(0,200,10)],fontsize=8)
    ax.set_title("A  Parameter levels by family");ax.set_ylabel("Unique P ranked by best Tiny AP")
    cb=fig.colorbar(im,ax=ax,pad=.01,ticks=[0,1,2,3],fraction=.045);cb.ax.set_yticklabels(["Absent","Level 1","Level 2","Level 3"])
    a=axes[1];a.plot(p.tiny_ap_pct,np.arange(len(p)),c="#215D75",lw=1.5);a.axvline(7,color="#A66D32",ls="--",lw=1.2);a.axvline(10,color="#AD5442",ls=":",lw=1.3);a.set(xlabel="Best Tiny AP (%)",title="B  Empirical boundary");a.grid(axis="x",alpha=.2)
    b=axes[2];vs=p[[f"{a}_ap_pct" for a in ["all","small","medium","large"]]].to_numpy();im=b.imshow(vs,aspect="auto",cmap="YlGnBu",vmin=0,vmax=max(40,vs.max()),interpolation="nearest");b.set_xticks(range(4),["Overall","Small","Medium","Large"],rotation=30);b.set_title("C  Other AP at the same D");fig.colorbar(im,ax=b,label="AP50:95 (%)",fraction=.045)
    for ax in axes:
        for i in range(1,len(p)):
            if p.iloc[i-1].grade!=p.iloc[i].grade:ax.axhline(i-.5,color="#597584",lw=.55,alpha=.65)
    fig.suptitle("Measured performance boundary across 200 degradation configurations",fontweight="bold",fontsize=17)
    save(fig,"01_parameter_performance_boundary",out,"VisDrone Test-dev · 1,610 images/cell · best Tiny D among 20 measured D · within-family ordinal levels only; not a common physical severity scale.")
    # Counts and threshold coverage: point grades not oracle grades.
    fig,axes=plt.subplots(1,2,figsize=(12,5));a,b=axes
    x=np.arange(7);a.bar(x-.17,counts.PD_cells,.34,color="#376D89",label="P–D cells")
    a.set_xticks(x,LEVELS);a.set(ylabel="Measured P–D cells",xlabel="Tiny AP (%)",title="A  All 4,000 cells");a.bar_label(a.containers[0],fontsize=9);a.grid(axis="y",alpha=.15)
    stat=pd.DataFrame(th);bottom=np.zeros(len(stat));cols={"COVERED":"#398D79","GAP":"#B86450","UNCERTAIN":"#D6AF5C"}
    for k in cols:
        b.bar(stat.threshold_pct.astype(str),stat[k],bottom=bottom,color=cols[k],label=k)
        for i,v in enumerate(stat[k]):
            if v:b.text(i,bottom[i]+v/2,str(v),ha="center",va="center",fontsize=10)
        bottom+=stat[k]
    b.set(xlabel="Tiny threshold (%)",ylabel="P configurations",title="B  Measured joint oracle, 20 D");b.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.18),ncols=3)
    fig.suptitle("Tiny AP performance grades and measured coverage",fontsize=17,fontweight="bold")
    save(fig,"02_grade_and_coverage",out,"Point-estimate grades (A); 95% image AP and recorded latency bounds, L=100 ms (B). Historical mixed hardware/cache timings.")
    # Family-specific parameter reference, with co-occurrence uncertainty visible.
    fs=pd.DataFrame(features)
    ref=fs.groupby(["family","level","feature","parameter"],sort=False).agg(n_P=("P","nunique"),median_best_tiny_pct=("best_tiny_pct","median"),q25_best_tiny=("best_tiny_pct",lambda v:v.quantile(.25)),q75_best_tiny=("best_tiny_pct",lambda v:v.quantile(.75)),median_Overall_at_best_tiny_D=("best_all_pct","median")).reset_index()
    ref["family_order"]=ref.family.map({f:i for i,f in enumerate(FAMS)})
    ref=ref.sort_values(["family_order","level"])
    ref.to_csv(out/"parameter_level_reference.csv",index=False)
    fig,ax=plt.subplots(figsize=(12,11));v=ref.iloc[::-1];yy=np.arange(len(v))
    ax.errorbar(v.median_best_tiny_pct,yy,xerr=[v.median_best_tiny_pct-v.q25_best_tiny,v.q75_best_tiny-v.median_best_tiny_pct],fmt="o",color="#236E8A",ecolor="#92B7C2",capsize=3)
    ax.set_yticks(yy,[f"{a} · L{l} | {b} (n={n})" for a,l,b,n in zip(v.family,v.level,v.parameter,v.n_P)],fontsize=9)
    ax.axvline(7,color="#B07A3D",ls="--");ax.set(xlabel="Median best Tiny AP50:95 (%)",title="Measured parameter-level performance reference");ax.grid(axis="x",alpha=.2)
    save(fig,"03_parameter_level_reference",out,"Each level summarizes measured configurations containing that feature (median and IQR across P). Co-occurring degradations are not controlled.")
    drows=[]
    for key,g in q.groupby("D"):
        r=g.iloc[0];drows.append(dict(D=key,detector=detector_label(r),mean_tiny_pct=g.tiny_ap_pct.mean(),median_tiny_pct=g.tiny_ap_pct.median(),point7_count=int((g.tiny_ap_pct>=7).sum()),joint7_PASS=int((g.decision_tiny7=="PASS").sum()),joint7_FAIL=int((g.decision_tiny7=="FAIL").sum()),joint7_UNCERTAIN=int((g.decision_tiny7=="UNCERTAIN").sum()),mean_all_pct=g.all_ap_pct.mean(),mean_small_pct=g.small_ap_pct.mean(),mean_medium_pct=g.medium_ap_pct.mean(),mean_large_pct=g.large_ap_pct.mean(),latency_median_ms=g.latency_ms.median()))
    dr=pd.DataFrame(drows).sort_values(["mean_tiny_pct","joint7_PASS"],ascending=False)
    dr.to_csv(out/"detector_7pct_reference.csv",index=False)
    read("matched_severity_summary.csv").to_csv(out/"matched_severity_summary.csv",index=False)
    contrasts=read("matched_detector_effects.csv")
    contrasts.to_csv(out/"matched_detector_effects.csv",index=False)
    fig,(a,b)=plt.subplots(1,2,figsize=(17,10),gridspec_kw={"width_ratios":[1.2,1]})
    v=dr.iloc[::-1];y=np.arange(len(v));a.barh(y,v.mean_tiny_pct,color="#397E94",height=.65)
    a.set_yticks(y,v.detector,fontsize=9);a.set(xlabel="Mean Tiny AP (%) over 200 P",title="A  Detector configurations ranked by Tiny AP");a.grid(axis="x",alpha=.15)
    for i,r in enumerate(v.itertuples()):a.text(r.mean_tiny_pct+.025,i,f"{r.mean_tiny_pct:.2f} | PASS {r.joint7_PASS}",va="center",fontsize=8)
    a.set_xlim(0,dr.mean_tiny_pct.max()*1.52)
    v=contrasts.sort_values("mean_delta_tiny_pp");vals=v[[f"mean_delta_{k}_pp" for k in AREAS]].to_numpy();lim=max(abs(vals.min()),abs(vals.max()))
    im=b.imshow(vals,aspect="auto",cmap="RdBu",vmin=-lim,vmax=lim);b.set_yticks(range(len(v)),[f"{r.contrast} ({r.D_from}→{r.D_to})" for r in v.itertuples()],fontsize=9);b.set_xticks(range(5),["Overall","Tiny","Small","Medium","Large"],rotation=35);b.set_title("B  Matched D changes across the same P")
    for i in range(len(v)):
        for j in range(5):
            z=vals[i,j];b.text(j,i,f"{z:+.2f}",ha="center",va="center",fontsize=8,color="white" if abs(z)>.6*lim else "#243B4D")
    fig.colorbar(im,ax=b,label="Mean AP change (pp)")
    fig.suptitle("Detector configuration effects and 7% coverage",fontsize=17,fontweight="bold")
    save(fig,"04_detector_parameter_effects",out,"A: observed mean and recorded joint PASS count. B: matched detector settings; same P. AP only, no universal timing comparison.")
    # Direct verification of the old vs refined predictions on known diagnostics.
    v=pd.read_csv(out/"unseen_recomparison.csv")
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
    for ax,(key,g) in zip(axes,v.groupby("D",sort=True)):
        g=g.sort_values("validation_P");y=np.arange(len(g))
        ax.hlines(y,g.actual_tiny_pct,g.old_prediction_pct,color="#B8C1C8",lw=2)
        ax.scatter(g.old_prediction_pct,y,color="#AD6248",marker="x",s=58,label="Frozen RF")
        ax.scatter(g.new_prediction_pct,y,color="#377E97",marker="D",s=37,label="Refined AP")
        ax.errorbar(g.actual_tiny_pct,y,xerr=[np.maximum(0,g.actual_tiny_pct-g.actual_ci_low_pct),np.maximum(0,g.actual_ci_high_pct-g.actual_tiny_pct)],fmt="o",color="#24394D",capsize=3,label="Measured")
        ax.axvline(7,ls="--",color="#B18442");ax.axvline(10,ls=":",color="#B18442");ax.set(xlim=(-.2,11),xlabel="Tiny AP50:95 (%)",title=key+" · "+str(q[q.D==key].iloc[0].model)+" / I"+str(q[q.D==key].iloc[0].infer_px))
        ax.set_yticks(y,g.validation_P);ax.set_ylim(len(g)-.5,-.5);ax.grid(axis="x",alpha=.15);ax.legend(loc="lower right",frameon=False)
    fig.suptitle("Prediction comparison on previously evaluated unseen configurations",fontsize=16,fontweight="bold")
    save(fig,"05_prediction_refinement_diagnostic",out,"Post-hoc diagnosis of U01–U08, same previously exposed Test-dev images. Not independent confirmation of the revised predictor.")
    # Historical feature support and frozen leaf support compact forensic table.
    sup=read("prediction_feature_support.csv")
    s=read("prediction_training_support.csv")
    evidence=[]
    for u in ("U04","U05","U06"):
        z=v[v.validation_P.eq(u)].iloc[0];f=set(z.p_features.split("|"))
        zall=p[p.p_features.map(lambda v:f<=set(v.split("|")))]
        exact=int(p.p_features.map(lambda v:f==set(v.split("|"))).sum())
        same_count=int(p.degradation_count.eq(len(f-{"Normal"})).sum())
        for d in ("D04","D19"):
            cell=s[(s.validation_P==u)&(s.D==d)]
            assert abs(cell.weight.sum()-1)<1e-7
            lead=cell.nlargest(3,"weight")
            rr=v[(v.validation_P==u)&(v.D==d)].iloc[0]
            evidence.append(dict(validation_P=u,D=d,parameters=label(rr.numeric_recipe_json),historical_exact_P=exact,historical_containing_P=len(zall),historical_same_active_count_P=same_count,old_prediction_pct=rr.old_prediction_pct,refined_prediction_pct=rr.new_prediction_pct,screen_prediction_pct=rr.screen_prediction_pct,actual_pct=rr.actual_tiny_pct,old_error_pp=rr.old_error_pp,new_error_pp=rr.new_error_pp,weighted_source_P="; ".join(f"{r.historical_P} ({r.weight*100:.1f}%)" for r in lead.itertuples()),scope="POST_HOC_DIAGNOSTIC"))
    pd.DataFrame(evidence).to_csv(out/"U04_U06_error_sources.csv",index=False)
    # Frozen group result and readable summary snapshot; no model or image upload.
    cv=pd.read_csv(out/"group_cv_comparison.csv");new=cv[cv.method.isin(["frozen_RF","nested_selected","nested_7_screen"])]
    fig,axes=plt.subplots(1,3,figsize=(12,5));names=["Frozen RF","AP refinement","7% screen"];c=["#8A9BA7","#367A92","#459985"]
    for ax,k,t,scale in zip(axes,["MAE_pp","band_accuracy","point7_precision"],["Tiny AP MAE (pp)","Grade accuracy (%)","≥7% precision (%)"],[1,100,100]):
        val=new[k].to_numpy()*scale
        ax.bar(range(3),val,color=c);ax.set_xticks(range(3),names,rotation=25,ha="right");ax.set_title(t);ax.bar_label(ax.containers[0],fmt="%.2f");ax.set_ylim(0,max(val)*1.22);ax.grid(axis="y",alpha=.15)
    fig.suptitle("Full-P grouped cross-validation across the historical 4,000 cells",fontsize=16,fontweight="bold")
    save(fig,"06_group_cv_comparison",out,"All 20 D for a P are in the same outer fold. Candidate selection uses only inner training groups; 7% precision refers to AP point estimates.")
    oo=pd.read_csv(out/"group_oof_predictions.csv")
    assert len(oo)==4000 and oo.groupby("P").fold.nunique().eq(1).all()
    actual=np.digitize(oo.actual_tiny_pct,CUTS)
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    cmrows=[]
    for ax,method,name in zip(axes,["frozen_RF","nested_selected","nested_7_screen"],["Frozen RF","AP refinement","7% screen"]):
        pred=np.digitize(oo[method],CUTS)
        count=np.zeros((7,7),dtype=int)
        np.add.at(count,(actual,pred),1)
        norm=count/count.sum(axis=1,keepdims=True)
        im=ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
        for a in range(7):
            for b in range(7):
                cmrows.append(dict(method=method,actual_grade=a,predicted_grade=b,count=int(count[a,b]),fraction_within_actual_grade=norm[a,b]))
                ax.text(b,a,str(count[a,b]),ha="center",va="center",fontsize=8,color="white" if norm[a,b]>.58 else "#20364A")
        ax.set_xticks(range(7),LEVELS,rotation=45,ha="right")
        ax.set_yticks(range(7),LEVELS)
        ax.set(xlabel="Predicted Tiny AP grade (%)",title=name)
    axes[0].set_ylabel("Actual Tiny AP grade (%)")
    fig.suptitle("Seven-grade Tiny AP prediction: full-P grouped validation",fontsize=16,fontweight="bold")
    save(fig,"07_grade_prediction_confusion",out,"Cells show the number of measured P–D pairs; color is normalized separately by each actual grade.")
    pd.DataFrame(cmrows).to_csv(out/"group_grade_confusion.csv",index=False)
    provenance=json.loads((out/"source_manifest.json").read_text())
    provenance["public_inputs"]={n:sha(PUBLIC/n) for n in ["base_4000_summary.csv","matched_detector_effects.csv","matched_severity_summary.csv","prediction_feature_support.csv","prediction_training_support.csv"]}
    provenance["figure_generator_sha256"]=sha(Path(__file__))
    (out/"source_manifest.json").write_text(json.dumps(provenance,indent=2))
    snapshot={"ExperimentID":"uav_08_failure_prediction","RunID":out.name,"status":"POST_HOC_CPU_ANALYSIS","files":{"summary.json":{"images_per_condition":1610,"cells":4000,"measured_P":200,"measured_D":20,"new_GPU_cells":0,"primary_original_threshold_pct":10,"focus_threshold_pct":7,"threshold_coverage":pd.DataFrame(th).to_dict("records"),"scope":"Limited historical Test-dev; previously exposed U configurations; mixed timing; no independent validation of refined model."}}}
    (out/"snapshot.json").write_text(json.dumps(snapshot,indent=2,default=lambda v:int(v) if isinstance(v,np.integer) else float(v)))
    files={p.name:sha(p) for p in sorted(out.glob("*.csv")) if p.stat().st_size<=1_000_000}
    files["snapshot.json"]=sha(out/"snapshot.json")
    manifest=dict(ExperimentID="uav_08_failure_prediction",RunID=out.name,status="POST_HOC_CPU_ANALYSIS",scope="LIMITED_TEST_DEV_BENCHMARK",mode="PAPER_EVIDENCE",schema=2,bundle="snapshot.json",SHA256=files["snapshot.json"],files=files,artifact_files={p.name:{"sha256":sha(p),"size":p.stat().st_size} for p in out.iterdir() if p.is_file() and p.name not in ("manifest.json","SHA256SUMS.txt")},source_sha256=provenance["sources"])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS.txt"))
    print("Figures and source-linked evidence generated:",len(th),"thresholds",len(p),"P")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);main(p.parse_args().out)


