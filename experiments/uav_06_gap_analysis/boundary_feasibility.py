"""CPU-only boundary analysis of the sealed 200-P, 20-D campaign."""
from pathlib import Path
import argparse, hashlib, itertools, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"datasets/local_runs"
SOURCE=BASE/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
AREAS=["all","tiny","small","medium","large"]
T=[3,5,7,10]
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def verify(p):
    for line in (p/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        h,n=line.split(maxsplit=1)
        f=Path(n.strip())
        if not f.is_absolute(): f=p/f
        if not f.is_file() or digest(f)!=h: raise ValueError(f"Checksum mismatch: {f}")
def save(x,out,n): x.to_csv(out/n,index=False,encoding="utf-8-sig")
def main(out):
    verify(SOURCE)
    x=pd.read_csv(SOURCE/"verified_measured_matrix.csv",keep_default_na=False)
    assert len(x)==x.pair_id.nunique()==4000 and (x.groupby("p_slot").D.nunique()==20).all()
    out.mkdir(parents=True,exist_ok=False)
    ds=sorted(x.D.unique()); ps=sorted(x.p_slot.unique())
    ap={a:x.pivot(index="p_slot",columns="D",values=a+"_map50_95").loc[ps,ds].to_numpy()*100 for a in AREAS}
    pas={t:x.pivot(index="p_slot",columns="D",values=f"decision_tiny{t}").loc[ps,ds].to_numpy()=="PASS" for t in T}
    lat=x.pivot(index="p_slot",columns="D",values="latency_ms").loc[ps,ds].to_numpy()
    bits=[sum(1<<(k*200+int(i)) for k,t in enumerate(T) for i in np.flatnonzero(pas[t][:,j])) for j in range(20)]
    # Exact coverage optimum at each size; tie-break by larger mean best Tiny AP.
    opt={}
    for n in range(1,21):
        best=-1; best_ap=-1; chosen=None
        for c in itertools.combinations(range(20),n):
            b=0
            for j in c: b|=bits[j]
            score=b.bit_count()
            if score<best: continue
            q=ap["tiny"][:,c].max(axis=1).mean()
            if score>best or q>best_ap:
                best,best_ap,chosen=score,q,c
        opt[n]=chosen
    fullmask=0
    for b in bits: fullmask|=b
    minsize=next(n for n,c in opt.items() if np.array_equal(np.concatenate([pas[t][:,c].any(1) for t in T]),np.concatenate([pas[t].any(1) for t in T])))
    opt={n:opt[n] for n in sorted(set([1,2,3,5,10,20,minsize]))}
    pruning=[]
    for n,c in opt.items():
        r=dict(retained_D=n,detectors="|".join(ds[j] for j in c),evaluation_cells=n*200,image_evaluations=n*200*1610,
               evaluation_cell_saving_pct=100*(1-n/20),cached_pipeline_seconds_proxy=float(lat[:,c].sum()*1.61),
               timing_scope="mixed recorded hardware/cache; excludes generation and scoring")
        for t in T:
            full=pas[t].any(axis=1); sub=pas[t][:,c].any(axis=1)
            r[f"covered_tiny{t}"]=int(sub.sum()); r[f"coverage_loss_tiny{t}_P"]=int((full&~sub).sum())
        for a in AREAS:
            r[f"mean_best_{a}_pct"]=ap[a][:,c].max(axis=1).mean()
            r[f"mean_best_{a}_loss_pp"]=(ap[a].max(axis=1)-ap[a][:,c].max(axis=1)).mean()
        pruning.append(r)
    pruning=pd.DataFrame(pruning); save(pruning,out,"DETECTOR_PRUNING.csv")
    drows=[]
    for j,d in enumerate(ds):
        g=x[x.D==d]; r=dict(D=d,model=g.model.iloc[0],infer_px=g.infer_px.iloc[0],precision=g.precision.iloc[0],mode=g["mode"].iloc[0],median_latency_ms=g.latency_ms.median())
        for a in AREAS:
            r[f"mean_{a}_ap_pct"]=ap[a][:,j].mean()
            r[f"best_{a}_P_including_ties"]=int(np.isclose(ap[a][:,j],ap[a].max(1),atol=1e-12,rtol=0).sum())
        for t in T:
            r[f"pass_{t}"]=int(pas[t][:,j].sum()); r[f"exclusive_pass_{t}"]=int((pas[t][:,j]&(pas[t].sum(1)==1)).sum())
        drows.append(r)
    dtable=pd.DataFrame(drows); save(dtable,out,"DETECTOR_DETAIL.csv")
    p=x.drop_duplicates("p_slot").set_index("p_slot").loc[ps].reset_index()
    for t in T:
        z=x.pivot(index="p_slot",columns="D",values=f"decision_tiny{t}").loc[ps,ds]
        p[f"state_{t}"]=np.where((z=="PASS").any(axis=1),"COVERED",np.where((z=="FAIL").all(axis=1),"GAP","UNCERTAIN"))
    for a in AREAS: p[f"best_{a}_pct"]=ap[a].max(1);p[f"best_{a}_D"]=[ds[j] for j in ap[a].argmax(1)]
    rows=[]
    for feat in sorted(set().union(*(set(s.split("|")) for s in p.p_features))):
        g=p[p.p_features.map(lambda s:feat in s.split("|"))]
        for t in T:
            c=g[f"state_{t}"].value_counts()
            rows.append(dict(feature=feat,threshold_pct=t,P_count=len(g),covered=c.get("COVERED",0),gap=c.get("GAP",0),uncertain=c.get("UNCERTAIN",0),
              median_best_tiny_pct=g.best_tiny_pct.median(),max_best_tiny_pct=g.best_tiny_pct.max(),median_best_all_pct=g.best_all_pct.median(),
              interpretation="observational feature co-occurrence; not isolated effect"))
    boundary=pd.DataFrame(rows);save(boundary,out,"DEGRADATION_FAILURE_BOUNDARY.csv")
    # Fixed checkpoint, P and inference method: only the input resolution changes.
    resolver=[("D01","D09"),("D01","D05"),("D05","D15"),("D03","D17"),("D06","D20"),("D12","D18"),("D18","D19")]
    dr=[]
    one=pd.read_csv(SOURCE/"one_factor_P_contrasts.csv")
    for a,b in resolver:
        u=x[x.D==a].set_index("p_slot");v=x[x.D==b].set_index("p_slot")
        assert u.checkpoint_sha256.iloc[0]==v.checkpoint_sha256.iloc[0]
        for key in ps:
            r=dict(P=key,P_features=u.loc[key,"p_features"],D_from=a,D_to=b,kind="MATCHED_RESOLUTION",same_hardware_cache=bool(u.loc[key,"hardware_label"]==v.loc[key,"hardware_label"] and u.loc[key,"latency_cache"]==v.loc[key,"latency_cache"]))
            for area in AREAS:
                m=area+"_map50_95";r[f"before_{area}_pct"]=100*u.loc[key,m];r[f"after_{area}_pct"]=100*v.loc[key,m];r[f"delta_{area}_pp"]=100*(v.loc[key,m]-u.loc[key,m])
            dr.append(r)
    res=pd.DataFrame(dr);save(res,out,"RESOLUTION_BENEFIT_BOUNDARY.csv")
    save(one,out,"MATCHED_DEGRADATION_CONTRASTS.csv")
    # Difference-in-differences across matched resolution settings and exact P contrasts.
    ii=[]
    for a,b in resolver:
        q=one[one.D==a].merge(one[one.D==b],on=["P_from","P_to","from_feature","to_feature"],suffixes=("_a","_b"))
        for r in q.to_dict("records"):
            ii.append(dict(P_from=r["P_from"],P_to=r["P_to"],feature_from=r["from_feature"],feature_to=r["to_feature"],D_low=a,D_high=b,same_hardware_cache=bool(r["same_hardware_cache_a"] and r["same_hardware_cache_b"]),**{f"DID_{z}_pp":r[f"delta_{z}_pp_b"]-r[f"delta_{z}_pp_a"] for z in AREAS}))
    save(pd.DataFrame(ii),out,"RESOLUTION_DEGRADATION_INTERACTIONS.csv")
    # Model-family contrasts use matched P, inference size, precision and mode, not causal architecture effects.
    mc=[]
    for a,b in [("D02","D04"),("D02","D18"),("D04","D18")]:
        u=x[x.D==a].set_index("p_slot");v=x[x.D==b].set_index("p_slot")
        for k in ps:
            mc.append(dict(P=k,features=u.loc[k,"p_features"],D_from=a,D_to=b,scope="different trained checkpoints",**{f"delta_{z}_pp":100*(v.loc[k,z+"_map50_95"]-u.loc[k,z+"_map50_95"]) for z in AREAS}))
    save(pd.DataFrame(mc),out,"MATCHED_MODEL_CONTRASTS.csv")
    # Historical training comparisons retain split, seed, schedule and comparator identity.
    sources={
      "Gaussian":BASE/"vm39_multi_seed_confirmation/vm39_multi_seed_confirmation_confirmation_20261115T095834_9623ace0",
      "ALL_FIVE":BASE/"vm37_yolo26_rq4/vm37_yolo26_rq4_pilot960_summary_cpu_20261114T202754_a23c920f",
      "Motion":BASE/"vm48_formal_rq4/motion_targeted_seed45_execution_20261118T210143_5ada2476",
      "Noise_JPEG":BASE/"vm48_formal_rq4/vm48_formal_rq4_d4_noise_jpeg_epoch1_testdev_20261128T092251_4067fe9d",
      "Noise_JPEG_10":BASE/"vm48_formal_rq4/vm48_formal_rq4_p69_epoch10_testdev_20261129T064346_7ddc3e24"}
    historical_hashes={}
    for name,folder in sources.items():
        filename="paired_metrics.csv" if name=="Noise_JPEG" else "epoch10_comparison.csv" if name=="Noise_JPEG_10" else "configuration_metrics.csv"
        f=folder/filename; h=digest(f)
        matches=[line.split(maxsplit=1)[0] for line in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if Path(line.split(maxsplit=1)[-1].strip()).name==filename]
        if h not in matches: raise ValueError(f"Historical source checksum mismatch: {f}")
        historical_hashes[name]=h
    tr=[]
    def row(strategy,seed,split,epochs,infer,cond,area,before,after,state0="UNKNOWN",state1="UNKNOWN",comparator="MATCHED_CONTROL"):
        r=dict(strategy=strategy,seed=seed,split=split,epochs=epochs,infer_px=infer,condition=cond,area=area,before_AP_pct=before,after_AP_pct=after,delta_AP_pp=after-before,
                state_before=state0,state_after=state1,comparator=comparator)
        for t in T:
            gap0=max(t-before,0);gap1=max(t-after,0)
            r[f"shortfall_reduction_rate_tau{t}"]=((gap0-gap1)/gap0 if gap0>0 else np.nan) if area=="tiny" else np.nan
        r["confirmed_closure"]=state0=="FAIL" and state1=="PASS"
        r["point_crosses_tiny10"]=bool(area=="tiny" and before<10<=after)
        r["closure_evidence"]= "MATCHED_ORACLE" if state0 in ("PASS","FAIL","UNCERTAIN") and state1 in ("PASS","FAIL","UNCERTAIN") else "NOT_ESTABLISHED"
        tr.append(r)
    for strategy,target in [("Gaussian","VARIABILITY_GUIDED"),("ALL_FIVE","ALL_FIVE")]:
        f=pd.read_csv(sources[strategy]/"configuration_metrics.csv")
        if "seed" not in f: f["seed"]=42
        for key,g in f.groupby(["seed","resolution","condition","size"]):
            if key[3] not in AREAS: continue
            a=g[g.arm=="CONTROL"];b=g[g.arm==target]
            if len(a)==len(b)==1:row(strategy,key[0],"Val548",10,key[1],key[2],key[3],100*a.map50_95.iloc[0],100*b.map50_95.iloc[0])
    f=pd.read_csv(sources["Motion"]/"configuration_metrics.csv"); cols=dict(all="AP50_95",tiny="Tiny_AP50_95",small="Small_AP50_95",medium="Medium_AP50_95",large="Large_AP50_95")
    for k,g in f.groupby("condition"):
        a=g[g.strategy=="CONTROL"].iloc[0];b=g[g.strategy=="MOTION_TARGETED"].iloc[0]
        for area,c in cols.items():row("Motion",45,"Val548",10,1280,k,area,100*a[c],100*b[c],a.state if area=="tiny" else "NA",b.state if area=="tiny" else "NA")
    f=pd.read_csv(sources["Noise_JPEG"]/"paired_metrics.csv")
    for r in f.itertuples():
        if r.size in AREAS:row("Noise_JPEG",42,"Test-dev1610",1,1280,r.P,r.size,r.control_map50_95_pct,r.noise_jpeg_map50_95_pct,r.control_decision if r.size=="tiny" else "NA",r.noise_jpeg_decision if r.size=="tiny" else "NA")
    f=pd.read_csv(sources["Noise_JPEG_10"]/"epoch10_comparison.csv")
    for r in f.itertuples():
        if r.size in AREAS:row("Noise_JPEG_10","recorded","Test-dev1610",10,1280,r.P,r.size,r.original_ap_pct,r.targeted_ep10_ap_pct,"UNKNOWN",r.decision if r.size=="tiny" else "NA","HISTORICAL_ORIGINAL_NOT_MATCHED_EPOCH10_CONTROL")
    tr=pd.DataFrame(tr);save(tr,out,"RETRAINING_BENEFIT_BOUNDARY.csv")
    # Rank observed failure boundaries without predicting training gains.
    p["shortfall10_pp"]=(10-p.best_tiny_pct).clip(lower=0)
    p["feasibility"]=np.select([p.state_10=="COVERED",p.state_10=="UNCERTAIN",p.best_tiny_pct>=7,p.best_tiny_pct>=5,p.best_tiny_pct>=3,p.best_tiny_pct<.1],
        ["MEASURED_COVERED","CI_OR_LATENCY_BOUNDARY","HIGH_PRIORITY_BOUNDARY","MODERATE_SHORTFALL","LARGER_SHORTFALL","NEAR_ZERO_NEGATIVE_CONTROL"],default="LOW_AP")
    p["candidate_training"]="NO_GAIN_PREDICTION"
    p["historical_exact_P_evidence"]=p.p_slot.map({"PSET069":"Noise+JPEG epoch1/10; no confirmed closure","PSET038":"Noise+JPEG epoch1/10; no confirmed closure","PSET101":"Normal clean reference"}).fillna("UNTESTED_TRAINING")
    save(p[["p_slot","p_id","p_features","phase","static_label","state_3","state_5","state_7","state_10","best_tiny_pct","best_tiny_D","best_all_pct","best_small_pct","best_medium_pct","best_large_pct","shortfall10_pp","feasibility","candidate_training","historical_exact_P_evidence"]],out,"GAP_CLOSURE_FEASIBILITY.csv")
    chosen={"PSET101":"clean anchor","PSET162":"mild measured cover","PSET181":"CI boundary","PSET189":"near-gap JPEG + downscale","PSET161":"Gaussian single","PSET167":"JPEG single","PSET069":"historical Noise+JPEG","PSET038":"historical transfer","PSET185":"Motion single","PSET066":"near-zero severe control"}
    plan=[]
    for slot,reason in chosen.items():
        r=p[p.p_slot==slot].iloc[0]
        for d in ["D02","D04"]:
            v=x[(x.p_slot==slot)&(x.D==d)].iloc[0]
            plan.append(dict(P=slot,p_id=r.p_id,features=r.p_features,reason=reason,D=d,model=v.model,checkpoint_sha256=v.checkpoint_sha256,images=1610,baseline_pair=v.pair_id,baseline_state=v.decision_tiny10,baseline_tiny_pct=100*v.tiny_map50_95,numeric_recipe_json=v.numeric_recipe_json,recipe_sha256=v.p_recipe_sha256,render_seed=v.render_seed,annotation_mode=v.annotation_mode,dataset_sha256=v.dataset_sha256,member_sha256=v.test_dev_members_sha256,
                             policy="Reuse baseline; evaluate matched epoch1 CONTROL and targeted arms, seeds 42/43/44; five YOLOv8s ablations; no GPU authorization",status="FROZEN_CANDIDATE_NOT_EXECUTED"))
    save(pd.DataFrame(plan),out,"MINIMAL_EVALUATION_PLAN.csv")
    arms=[]
    for q in plan:
        for seed in (42,43,44):
            for strategy in ("CONTROL","ALL_FIVE_TARGETED"):
                arms.append({**q,"seed":seed,"epochs":1,"strategy":strategy,"stage":1 if seed==42 else 2,"inference_px":1280,"precision":"FP32","batch":1,"training_status":"PLANNED_NOT_AUTHORIZED"})
        if q["D"]=="D02":
            for strategy in ("NoiseAug","MotionBlurAug","ExposureAug","JPEGAug","HazeAug"):
                arms.append({**q,"seed":42,"epochs":1,"strategy":strategy,"stage":3,"inference_px":1280,"precision":"FP32","batch":1,"training_status":"PLANNED_NOT_AUTHORIZED"})
    save(pd.DataFrame(arms),out,"ARM_EVALUATION_MATRIX.csv")
    fig,ax=plt.subplots(figsize=(8,5))
    for t in T:ax.plot(pruning.retained_D,pruning[f"covered_tiny{t}"],marker="o",label=f"Tiny {t}%")
    ax.set(xlabel="Retained D",ylabel="Confirmed covered P",title="Retrospective detector subset coverage");ax.legend();fig.tight_layout();fig.savefig(out/"detector_pruning.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));q=p.sort_values("best_tiny_pct",ascending=False);ax.scatter(range(1,201),q.best_tiny_pct,s=12)
    for t in T:ax.axhline(t,ls="--",lw=.7)
    ax.set(xlabel="P rank",ylabel="Best Tiny AP (%)",title="Measured performance boundary");fig.tight_layout();fig.savefig(out/"failure_boundary.png",dpi=200);plt.close(fig)
    q=tr[(tr.area=="tiny")&(tr.infer_px==1280)].groupby(["strategy","split","condition"]).delta_AP_pp.mean().reset_index()
    z=q.pivot(index=["strategy","split"],columns="condition",values="delta_AP_pp")
    fig,ax=plt.subplots(figsize=(12,5));im=ax.imshow(z,cmap="RdBu",vmin=-max(1,np.nanmax(abs(z.values))),vmax=max(1,np.nanmax(abs(z.values))),aspect="auto")
    ax.set_xticks(range(len(z.columns)),z.columns,rotation=45,ha="right");ax.set_yticks(range(len(z)),[" / ".join(i) for i in z.index]);fig.colorbar(im,ax=ax,label="Tiny AP change (pp)");fig.tight_layout();fig.savefig(out/"training_benefit_matrix.png",dpi=200);plt.close(fig)
    manifest={"source_matrix_sha256":digest(SOURCE/"verified_measured_matrix.csv"),"source_manifest_sha256":digest(SOURCE/"SHA256SUMS.txt"),"historical_sources":{k:str(v) for k,v in sources.items()},"historical_selected_csv_sha256":historical_hashes, "minimum_full_coverage_D":minsize,"scope":"retrospective limited Test-dev; historical data distinct; no GPU"}
    (out/"source_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("".join(f"{digest(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file()),encoding="utf-8")
    print(pruning.to_string(index=False))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",required=True,type=Path);main(a.parse_args().out)



