"""CPU-only analysis using frozen A/B outcomes (no fitting) and exact matched historical backgrounds."""
import argparse,itertools,gzip,json,hashlib,shutil,sys
from pathlib import Path
import numpy as np,pandas as pd
from audit import ROOT,R,V50,V52,PRE,sha,load,check_seal
from rounds import read,save,T,LABELS,oracle
MET=[("tiny","map50_95","tiny"),("small","map50_95","small"),("medium","map50_95","medium"),("large","map50_95","large"),("all","map50","AP50"),("all","map50_95","AP"),("all","ar50_95","AR")]
def ci(v):return np.quantile(v,[.025,.975])
def clsstats(a,p):
    m=np.array([[np.sum((a==x)&(p==y)) for y in LABELS] for x in LABELS]);t=np.diag(m);act=m.sum(1);pred=m.sum(0);rec=np.divide(t,act,out=np.full(3,np.nan),where=act>0);pr=np.divide(t,pred,out=np.full(3,np.nan),where=pred>0);f=np.divide(2*t,act+pred,out=np.full(3,np.nan),where=act+pred>0)
    return dict(n=len(a),accuracy=t.sum()/len(a),balanced_accuracy=np.nanmean(rec),macro_F1=np.nanmean(f),PASS_precision=pr[1],PASS_recall=rec[1],FAIL_recall=rec[0],UNCERTAIN_recall=rec[2],false_PASS=int(m[0,1]),unsafe_PASS=int(m[0,1]+m[2,1]),actual_FAIL=act[0],actual_PASS=act[1],actual_UNCERTAIN=act[2],predicted_UNCERTAIN=pred[2]),m
def prediction(out):
    combined=[];metrics=[];cm=[];near=[];aps=[]
    for rnd in ("A","B"):
        if not (out/f"round_{rnd}_results.csv").exists():continue
        real=pd.read_csv(out/f"round_{rnd}_results.csv")
        preds=pd.read_csv(out/f"round_{rnd}_predictions.csv")
        j=preds.merge(real,on=["round","P","D","p_features"],validate="many_to_one")
        combined.append(j)
        rng=np.random.default_rng(20261208+(rnd=="B"));idx=rng.integers(0,len(real),(1000,len(real)))
        for (version,model,est,target),g in j.groupby(["version","model","estimator","target"]):
            if target=="Tiny_AP":
                g=g.sort_values("P");err=(g.prediction-g.tiny_map50_95_pct).to_numpy();coverage=((g.lower90<=g.tiny_map50_95_pct)&(g.upper90>=g.tiny_map50_95_pct)).to_numpy();width=(g.upper90-g.lower90).to_numpy()
                ap=dict(round=rnd,version=version,model=model,estimator=est,n=len(g),MAE_pp=np.mean(abs(err)),RMSE_pp=np.sqrt(np.mean(err**2)),max_error_pp=np.max(abs(err)),coverage90=np.mean(coverage),mean_width_pp=np.mean(width),scope="Purposeful P holdout; descriptive P bootstrap; same Test-dev images")
                for k,v in [("MAE",abs(err)),("coverage",coverage),("width",width)]:ap[k+"_low"],ap[k+"_high"]=ci(v[idx].mean(1))
                aps.append(ap)
                for q in (.1,1.):
                    a=(g.tiny_map50_95_pct<q).to_numpy();p=(g.prediction<q).to_numpy()
                    near.append(dict(round=rnd,version=version,model=model,estimator=est,threshold=q,n=len(a),actual_near_zero=int(a.sum()),pred_near_zero=int(p.sum()),accuracy=np.mean(a==p),recall=float(np.sum(a&p)/sum(a)) if sum(a) else np.nan,precision=float(np.sum(a&p)/sum(p)) if sum(p) else np.nan,point_predicted_correct=int(np.sum(a==p)),confirmed_actual_upper_below=int((g.tiny_map50_95_high_pct<q).sum()),definition="Point Tiny AP < threshold; confirmed AP upper CI count separate"))
            else:
                for tt,q in g.groupby("threshold"):
                    q=q.sort_values("P");a=q[f"{target}_{int(tt)}"].to_numpy();p=q.predicted.to_numpy();v,m=clsstats(a,p);probs=q[["prob_"+l for l in LABELS]].to_numpy(float);actual=np.column_stack([a==l for l in LABELS]);v["multiclass_brier"]=np.mean(np.sum((probs-actual)**2,axis=1));v["accuracy_low"],v["accuracy_high"]=ci((a==p)[idx].mean(1));v["balanced_low"],v["balanced_high"]=ci(np.array([clsstats(a[x],p[x])[0]["balanced_accuracy"] for x in idx]));meta=dict(round=rnd,version=version,model=model,estimator=est,target=target,threshold=int(tt),scope="100 or accepted subset of new P only; fixed 95% image oracle + P-cluster descriptive CI")
                    metrics.append({**meta,**v})
                    cm.extend({**meta,"actual":x,"predicted":y,"n":int(m[i,k])} for i,x in enumerate(LABELS) for k,y in enumerate(LABELS))
        for tt in T:
            for target in ("AP","JOINT"):
                a=real.sort_values("P")[f"{target}_{tt}"].to_numpy();p=np.array(["FAIL"]*len(a));v,m=clsstats(a,p);v["accuracy_low"],v["accuracy_high"]=ci((a==p)[idx].mean(1));v["balanced_low"],v["balanced_high"]=ci(np.array([clsstats(a[x],p[x])[0]["balanced_accuracy"] for x in idx]))
                meta=dict(round=rnd,version="BASELINE",model="Always_FAIL",estimator="Rule",target=target,threshold=tt,scope="Same P holdout")
                metrics.append({**meta,**v});cm.extend({**meta,"actual":x,"predicted":y,"n":int(m[i,k])} for i,x in enumerate(LABELS) for k,y in enumerate(LABELS))
    if combined:
        save(out/"ap_prediction_intervals.csv",pd.concat([g[g.target=="Tiny_AP"] for g in combined],ignore_index=True)[["round","P","D","p_features","stratum","version","model","estimator","prediction","lower90","upper90","tiny_map50_95_pct","tiny_map50_95_low_pct","tiny_map50_95_high_pct","receipt_sha256"]])
        save(out/"prediction_classification_metrics.csv",metrics);save(out/"prediction_confusion_matrices.csv",cm);save(out/"prediction_regression_metrics.csv",aps);save(out/"prediction_near_zero_metrics.csv",near)
def contrasts(out):
    history=read(PRE/"ADMITTED_CONTRAST_POOL.csv");hq=history[history.D=="D04"];assert len(hq)==268 and hq.p_features.nunique()==268
    draw=np.load(PRE/"BOOTSTRAP_DRAWS.npz");assert list(draw["metrics"])==[m[2] for m in MET]
    d0=draw["draws"]; mp={}
    def fs(x):return frozenset(x.split("|"))
    def nam(x):return "|".join(sorted(x))
    for r in hq.itertuples():
        y={m[2]:float(getattr(r,m[2]+"_pct")) for m in MET};state={t:getattr(r,f"JOINT_{t}") for t in T}
        mp[fs(r.p_features)]=dict(P=r.P,cohort="historical",y=y,draw=d0[int(r.draw_row)],bootstrap=r.bootstrap_index_content_sha256,source=r.source_receipt_sha256,state=state,runtime=r.runtime,device=r.device,recipe=r.p_recipe_sha256,images=r.images,dataset=r.dataset_sha256,members=r.members_sha256,render=str(r.render_seed))
    for rnd in ("A","B"):
        if not (out/f"round_{rnd}_results.csv").exists():continue
        for r in read(out/f"round_{rnd}_results.csv").itertuples():
            d=ROOT/r.source_pair;rec=load(d/"COMPLETE.json");assert sha(d/"COMPLETE.json")==r.receipt_sha256
            cfg=load(d/"configuration.json");b=load(d/"bootstrap.json");ix=np.load(gzip.open(d/"bootstrap_indices.npy.gz","rb"),allow_pickle=False).astype(np.int32)
            hh=hashlib.sha256(ix.tobytes()).hexdigest();dd=np.stack([100*np.array(b["draws"]["values"][area][key],float) for area,key,_ in MET]);assert dd.shape==(7,200)
            key=fs(r.p_features);assert key not in mp
            mp[key]=dict(P=r.P,cohort=rnd,y={m[2]:float(getattr(r,f"{m[0]}_{m[1]}_pct")) for m in MET},draw=dd,bootstrap=hh,source=r.receipt_sha256,state={t:getattr(r,f"JOINT_{t}") for t in T},runtime=hashlib.sha256(json.dumps(cfg["runtime"],sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest(),device=cfg["gpu_uuid"],recipe=cfg["pair"]["p_recipe_sha256"],images=r.images,dataset=cfg["dataset_sha256"],members=cfg["members_sha256"],render=str(cfg["pair"]["render_seed"]))
    def compatible(*r):return len({(x["bootstrap"],x["dataset"],x["members"],x["render"],x["images"]) for x in r})==1
    def remove(k,f):
        k=k-{f}
        if f.startswith(("Overexposed","Underexposed")) or f=="LowLight":k=k|{"Normal"}
        return k
    detail=[];pairs=[];fxdraw={};pairdraw={};triple=[];threshold=[]
    for k,r in mp.items():
        for f in sorted(k-{"Normal"}):
            base=mp.get(remove(k,f))
            if base is None or not compatible(base,r):continue
            for mi,(_,_,m) in enumerate(MET):
                y0=base["y"][m];y1=r["y"][m];v=r["draw"][mi]-base["draw"][mi];lo,hi=ci(v);uid=f"{r['P']}/{f}/{m}";fxdraw[uid]=v
                detail.append(dict(id=uid,leaf=f,background=nam(remove(k,f)),P0=base["P"],P1=r["P"],cohort0=base["cohort"],cohort1=r["cohort"],metric=m,AP0=y0,AP1=y1,delta_pp=y1-y0,retention=y1/y0 if y0 else np.nan,CI_low=lo,CI_high=hi,same_runtime_device=base["device"]==r["device"] and base["runtime"]==r["runtime"],receipt0=base["source"],receipt1=r["source"]))
            for tt in T:threshold.append(dict(leaf=f,P0=base["P"],P1=r["P"],threshold=tt,before=base["state"][tt],after=r["state"][tt],near_zero=r["y"]["tiny"]<1))
        for a,b in itertools.combinations(sorted(k-{"Normal"}),2):
            ka,kb=remove(k,b),remove(k,a)
            if a not in ka or b not in kb:continue
            k0=remove(ka,a)
            if not all(x in mp for x in (k0,ka,kb)):continue
            v0,va,vb=mp[k0],mp[ka],mp[kb]
            if not compatible(v0,va,vb,r):continue
            for mi,(_,_,m) in enumerate(MET):
                y0,ya,yb,yab=[q["y"][m] for q in (v0,va,vb,r)];v=r["draw"][mi]-va["draw"][mi]-vb["draw"][mi]+v0["draw"][mi];lo,hi=ci(v);u=f"{r['P']}/{a}/{b}/{m}";pairdraw[u]=v
                dom=r["draw"][mi]-np.minimum(va["draw"][mi],vb["draw"][mi]);dl,dh=ci(dom)
                pairs.append(dict(id=u,A=a,B=b,background=nam(k0),metric=m,P0=v0["P"],PA=va["P"],PB=vb["P"],PAB=r["P"],AP0=y0,APA=ya,APB=yb,APAB=yab,DID=yab-ya-yb+y0,CI_low=lo,CI_high=hi,dominance=yab-min(ya,yb),dominance_low=dl,dominance_high=dh,floor=(min(ya,yb)<=.1 and yab<=.1),interaction_class="ADDITIVE_WITHIN_0.5PP" if lo>=-.5 and hi<=.5 else "SYNERGISTIC_LOSS" if hi<0 else "SUB_ADDITIVE" if lo>0 else "UNCERTAIN",same_runtime_device=len({(q["device"],q["runtime"]) for q in (v0,va,vb,r)})==1,source_receipts=";".join(q["source"] for q in (v0,va,vb,r))))
    for row in read(out/"MATCHED_TRIPLE_PLAN.csv").itertuples():
        cs=[fs(s) for s in json.loads(row.corners_json)]
        if not all(x in mp for x in cs):continue
        vs=[mp[x] for x in cs]
        if not compatible(*vs):continue
        for mi,(_,_,m) in enumerate(MET):
            y=np.array([v["y"][m] for v in vs]);d=np.stack([v["draw"][mi] for v in vs]);sign=np.array([-1,1,1,-1,1,-1,-1,1]);c=float(sign@y);lo,hi=ci(sign@d)
            z=dict(round=row.round,background=row.background,A=row.A,B=row.B,C=row.C,metric=m,third_order_DID=c,CI_low=lo,CI_high=hi,AB_DID=y[6]-y[4]-y[2]+y[0],AC_DID=y[5]-y[4]-y[1]+y[0],BC_DID=y[3]-y[2]-y[1]+y[0],additional_loss_vs_worst_single=y[7]-min(y[1],y[2],y[4]),floor=(min(y[1],y[2],y[4])<.1 and y[7]<.1),P_ids=";".join(v["P"] for v in vs),receipt_ids=";".join(v["source"] for v in vs))
            z.update({f"AP_{i:03b}":q for i,q in enumerate(y)});triple.append(z)
    df=pd.DataFrame(detail);p=pd.DataFrame(pairs);save(out/"matched_factor_details.csv",df);save(out/"matched_pair_interactions.csv",p);save(out/"matched_triple_interactions.csv",pd.DataFrame(triple) if triple else pd.DataFrame(columns=["round","background","A","B","C","metric","third_order_DID","CI_low","CI_high"]));save(out/"factor_oracle_transitions.csv",threshold)
    agg=[]
    for (leaf,m),g in df.groupby(["leaf","metric"]):
        lo,hi=ci(np.stack([fxdraw[x] for x in g.id]).mean(0));n=g.background.nunique()
        agg.append(dict(leaf=leaf,metric=m,contexts=n,baseline_mean=g.AP0.mean(),degraded_mean=g.AP1.mean(),mean_delta_pp=g.delta_pp.mean(),median_delta_pp=g.delta_pp.median(),sd_delta_pp=g.delta_pp.std(),mean_retention=g.retention.mean(),CI_low=lo,CI_high=hi,new_context_pairs=int(((g.cohort0!="historical")|(g.cohort1!="historical")).sum()),evidence="PREFERRED" if n>=8 else "EXPLORATORY" if n>=5 else "INSUFFICIENT",CI_scope="200 paired image draws conditional on observed matched P; no P population inference"))
    sev=pd.DataFrame(agg).merge(read(out/"parameter_severity_mapping.csv"),on="leaf",validate="many_to_one");save(out/"severity_effects.csv",sev)
    inter=[]
    for (a,b,m),g in p.groupby(["A","B","metric"]):
        lo,hi=ci(np.stack([pairdraw[x] for x in g.id]).mean(0));n=g.background.nunique()
        inter.append(dict(A=a,B=b,metric=m,contexts=n,DID_mean=g.DID.mean(),CI_low=lo,CI_high=hi,mean_dominance_pp=g.dominance.mean(),combined_AP_mean=g.APAB.mean(),floor_contexts=int(g.floor.sum()),evidence="PREFERRED" if n>=8 else "EXPLORATORY" if n>=5 else "INSUFFICIENT"))
    save(out/"interaction_model.csv",inter)
    boundaries=[]
    for k,v in mp.items():boundaries.append(dict(P=v["P"],p_features=nam(k),cohort=v["cohort"],tiny_pct=v["y"]["tiny"],overall_pct=v["y"]["AP"],small_pct=v["y"]["small"],medium_pct=v["y"]["medium"],large_pct=v["y"]["large"],active_factors=len(k-{"Normal"}),near_zero=v["y"]["tiny"]<1,**{f"JOINT_{t}":v["state"][t] for t in T}))
    save(out/"severity_failure_boundary.csv",boundaries);save(out/"PAIRING_ACCEPTANCE.csv",[dict(D="D04",historical_P=268,new_A=sum(v["cohort"]=="A" for v in mp.values()),new_B=sum(v["cohort"]=="B" for v in mp.values()),total_P=len(mp),new_matched_pair_count=len(df[df.metric=="tiny"]),complete_triple_blocks=len(triple)//7)])
def reuse(out):
    for n in ["FINAL_AUGMENTATION_MATCHED_EFFECTS.csv","RQ4_NORMAL_COST.csv","RQ4_GAP_PORTFOLIO_COUNTS.csv","RQ4_GAP_TRANSITION.csv","FINAL_TRAINING_AUDIT.csv","TARGETED_AUGMENTATION_RECIPES.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv"]:
        p=check_seal(V50,n);shutil.copy2(p,out/n)
    for n in ["UAVDT_CONDITION_PERFORMANCE.csv","UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv","UAVDT_CONDITION_CONFOUNDING.csv","UAVDT_DATASET_AUDIT.csv","UAVDT_SEQUENCE_SPLIT_AUDIT.csv","UAVDT_CLASS_MAPPING.md","NORMALIZED_SIZE_THRESHOLDS.json","UAVDT_EXTERNAL_VALIDATION_CN.md","UAVDT_EXTERNAL_VALIDATION_EN.md","FINAL_AUGMENTATION_RECOMMENDATIONS.csv","FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv","FINAL_RQ4_GAP_TRANSITIONS.csv","FINAL_D_MEASURED_ATTRIBUTES.csv","FINAL_LOGICAL_MODEL_AUDIT.csv","FINAL_STATIC_LOGICAL_COUNTS.csv","FINAL_PASS_FAIL_UNCERTAIN_RESULTS.csv"]:
        p=check_seal(V52,n);shutil.copy2(p,out/n)
    mapping=read(out/"UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv");mapping["mapping_status"]=np.where(mapping.real_group=="external_nuisance","UNMAPPABLE","APPROXIMATE_ONLY");mapping["exact_numeric_mapping"]="NO";mapping["prediction_state"]="ABSTAIN";mapping["actual_VM52_metric"]="Vehicle AP70; not native10 Oracle";save(out/"uavdt_condition_mapping.csv",mapping);save(out/"uavdt_rule_transfer.csv",mapping);save(out/"uavdt_predictions.csv",mapping[["real_condition","reference","related_VD_factor","mapping_status","exact_numeric_mapping","prediction_state"]])
    (out/"uavdt_data_audit.md").write_text((V52/"UAVDT_EXTERNAL_VALIDATION_CN.md").read_text("utf-8"),encoding="utf-8")
def main(out):
    reuse(out);prediction(out);contrasts(out)
    print("CPU analysis generated from verified receipts; no ML tuning on B.",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out)
