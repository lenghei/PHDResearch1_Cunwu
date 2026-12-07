"""Compare actual detector configuration contrasts and P-specific benefit boundaries."""
import argparse,itertools
import pandas as pd
import numpy as np
from inventory import *
from contrasts import ci,effect_summary,baseline,loadpool
DETECTOR_PAIRS=[
("D01","D09","InferResolution"),("D01","D05","InferResolution"),("D01","D15","InferResolution"),("D09","D05","InferResolution"),("D05","D15","InferResolution"),("D03","D17","InferResolution"),("D06","D20","InferResolution"),("D12","D18","InferResolution"),("D18","D19","InferResolution"),("D12","D19","InferResolution"),
("D09","D10","FP32_to_FP16"),("D09","D11","FP32_to_INT8_engine_bundle"),("D01","D13","FullFrame_to_SAHI_bundle"),("D06","D07","NMS_to_EndToEnd"),("D12","D14","TTA"),("D12","D16","CLAHE_Pre"),
("D02","D04","architecture_checkpoint_bundle"),("D02","D18","architecture_checkpoint_bundle"),("D04","D18","architecture_checkpoint_bundle"),("D05","D02","training_resolution_checkpoint_bundle"),("D01","D03","model_scale_checkpoint_bundle"),("D05","D17","model_scale_checkpoint_bundle")]
def main(out):
    pool,draw=loadpool(out);df=pool[pool.cohort=="BASE4000"].copy();dmap=df.drop_duplicates("D").set_index("D");maps={d:{r.canonical_P:r for r in g.itertuples()} for d,g in df.groupby("D")}
    f=read(out/"P_MATCHED_CONTRAST_AUDIT.csv");f=f[(f.metric=="tiny") & (f.P0.str.startswith("PSET")) & (f.P1.str.startswith("PSET"))]
    dic=read(out/"P_SEVERITY_DICTIONARY.csv");data=[];summ=[];cov=[];inter=[];ids={};groupdraw={}
    for D0,D1,kind in DETECTOR_PAIRS:
        a=dmap.loc[D0];b=dmap.loc[D1]
        equal=a.checkpoint_sha256==b.checkpoint_sha256
        dif=[k for k in ("checkpoint_sha256","train_px","infer_px","precision","strategy","postprocessing","preprocessing","tta","backend","d_features") if str(a[k])!=str(b[k])]
        if kind in ("InferResolution","FP32_to_FP16","TTA","CLAHE_Pre","NMS_to_EndToEnd"):assert equal
        label=f"{D0} -> {D1}"
        A=maps[D0];B=maps[D1]
        by_delta={}
        for p,x in A.items():
            y=B[p];assert x.image_ID_order_sha256==y.image_ID_order_sha256 and x.bootstrap_index_content_sha256==y.bootstrap_index_content_sha256 and x.p_recipe_sha256==y.p_recipe_sha256 and x.gt_sha256==y.gt_sha256
            latency=(float(y.latency_ms)-float(x.latency_ms)) if x.device_label==y.device_label and x.latency_cache==y.latency_cache and x.runtime==y.runtime else np.nan
            bs=draw[int(y.draw_row)]-draw[int(x.draw_row)]
            by_delta[x.p_features]=(x,y,bs)
            for mi,(_,_,metric) in enumerate(METRICS):
                xval=float(getattr(x,metric+"_pct"));yval=float(getattr(y,metric+"_pct"));lo,hi=ci(bs[mi])
                eid=f"{D0}/{D1}/{p}/{metric}";ids[eid]=bs[mi]
                r=dict(effect_id=eid,D0=D0,D1=D1,D=label,contrast=kind,changed_fields="|".join(dif),same_checkpoint=equal,context=x.canonical_P,P=x.P,P_members=x.canonical_P,p_features=x.p_features,metric=metric,before_pct=xval,after_pct=yval,delta_pp=yval-xval,ci_low_pp=lo,ci_high_pp=hi,latency_change_ms=latency,latency_comparable=np.isfinite(latency),receipt0=x.source_receipt_sha256,receipt1=y.source_receipt_sha256)
                for t in (3,5,7,10):
                    for o in ("AP","JOINT"):
                        r[f"{o}_{t}_from"]=getattr(x,f"{o}_{t}");r[f"{o}_{t}_to"]=getattr(y,f"{o}_{t}")
                data.append(r)
        # Exact P-specific difference in detector benefit, not regression association.
        for q in f[f.D==D0].itertuples():
            if q.P0_features not in by_delta or q.P1_features not in by_delta:continue
            u0,u1,z0=by_delta[q.P0_features];v0,v1,z1=by_delta[q.P1_features]
            for mi,(_,_,metric) in enumerate(METRICS):
                before=float(getattr(u1,metric+"_pct"))-float(getattr(u0,metric+"_pct"))
                after=float(getattr(v1,metric+"_pct"))-float(getattr(v0,metric+"_pct"))
                zz=z1[mi]-z0[mi];eid=f"{label}/{q.leaf}/{q.context}/{metric}";groupdraw[eid]=zz
                l,h=ci(zz);inter.append(dict(effect_id=eid,D=label,D0=D0,D1=D1,contrast=kind,leaf=q.leaf,metric=metric,context=q.context,P0=q.P0,P1=q.P1,P_members=u0.canonical_P+";"+v0.canonical_P,benefit_baseline_pp=before,benefit_degraded_pp=after,interaction_pp=after-before,ci_low_pp=l,ci_high_pp=h,same_checkpoint=equal,receipts=";".join(z.source_receipt_sha256 for z in (u0,u1,v0,v1))))
    a=pd.DataFrame(data);b=pd.DataFrame(inter);save(a,out/"D_MATCHED_COMPARISON_AUDIT.csv")
    s=effect_summary(a,["D","D0","D1","contrast","metric"],"delta_pp",ids);save(s,out/"D_PARAMETER_EFFECTS.csv")
    save(b,out/"P_D_INTERACTION_DETAIL.csv");z=effect_summary(b,["D","D0","D1","contrast","leaf","metric"],"interaction_pp",groupdraw);save(z,out/"P_D_INTERACTION_EFFECTS.csv")
    for (x,y,kind),g in a[a.metric=="tiny"].groupby(["D0","D1","contrast"]):
        normal=g[g.p_features=="Normal"].iloc[0];gg=a[(a.D0==x)&(a.D1==y)&(a.metric=="AP")];normAP=gg[gg.p_features=="Normal"].iloc[0]
        for t in (3,5,7,10):
            for o in ("AP","JOINT"):
                p=g[f"{o}_{t}_from"];q=g[f"{o}_{t}_to"];same=g.latency_comparable==True
                cov.append(dict(D0=x,D1=y,contrast=kind,threshold=t,oracle=o,P=200,D=2,mean_tiny_gain_pp=g.delta_pp.mean(),mean_AP_gain_pp=gg.delta_pp.mean(),normal_tiny_gain_pp=normal.delta_pp,normal_AP_gain_pp=normAP.delta_pp,FAIL_to_PASS=int(((p=="FAIL")&(q=="PASS")).sum()),FAIL_to_FAIL=int(((p=="FAIL")&(q=="FAIL")).sum()),PASS_to_FAIL=int(((p=="PASS")&(q=="FAIL")).sum()),UNCERTAIN_to_PASS=int(((p=="UNCERTAIN")&(q=="PASS")).sum()),FAIL_to_UNCERTAIN=int(((p=="FAIL")&(q=="UNCERTAIN")).sum()),same_timing_n=int(same.sum()),median_latency_change_ms=g.loc[same,"latency_change_ms"].median(),timing_scope="Only same GPU label/cache/runtime; joint historical state device-specific"))
    save(cov,out/"D_CONFIGURATION_BENEFITS.csv")
    # Accuracy/coverage Pareto computed for all 200 P, and latency Pareto only on common same-timing P.
    timing=df.groupby("canonical_P").apply(lambda x:len(set(zip(x.device_label,x.latency_cache,x.runtime)))==1,include_groups=False)
    pc=[]
    for D,g in df.groupby("D"):
        c=g[g.canonical_P.isin(timing[timing].index)]
        pc.append(dict(D=D,model=g.model.iloc[0],mean_tiny_pct=g.tiny_pct.mean(),mean_AP_pct=g.AP_pct.mean(),AP_PASS10=int((g.AP_10=="PASS").sum()),AP_PASS7=int((g.AP_7=="PASS").sum()),common_same_timing_P=len(c),common_tiny_pct=c.tiny_pct.mean(),common_AP_PASS7=int((c.AP_7=="PASS").sum()),common_latency_ms=c.latency_ms.median() if len(c) else np.nan))
    p=pd.DataFrame(pc)
    def pareto(df,keys,sign):
        arr=df[keys].to_numpy(float)*np.asarray(sign);return [not any(np.all(r>=v) and np.any(r>v) for r in arr) if np.isfinite(v).all() else False for v in arr]
    p["accuracy_coverage_nondominated"]=pareto(p,["mean_tiny_pct","mean_AP_pct","AP_PASS10","AP_PASS7"],[1,1,1,1])
    p["common_timing_nondominated"]=pareto(p,["common_tiny_pct","common_AP_PASS7","common_latency_ms"],[1,1,-1]);save(p,out/"D_PARETO_ANALYSIS.csv")
    # An observed best-of-D empirical envelope, with a separate pointwise CI for the post-selected winner.
    env=[];gap=[]
    for P,g in df.groupby("P"):
        w=g.loc[g.tiny_pct.idxmax()]
        for t in (3,5,7,10):
            for o in ("AP","JOINT"):
                states=g[f"{o}_{t}"];st="COVERED" if "PASS" in set(states) else "GAP" if set(states)=={"FAIL"} else "UNCERTAIN"
                gap.append(dict(P=P,canonical_P=w.canonical_P,p_features=w.p_features,threshold=t,oracle=o,D=20,state=st,pass_D=int((states=="PASS").sum()),fail_D=int((states=="FAIL").sum()),uncertain_D=int((states=="UNCERTAIN").sum()),best_D=w.D,best_tiny_pct=w.tiny_pct))
        maxdraw=np.max(draw[g.draw_row.astype(int),0,:],axis=0);l,h=ci(maxdraw)
        env.append(dict(P=P,p_features=w.p_features,canonical_P=w.canonical_P,best_D=w.D,best_tiny_pct=w.tiny_pct,winner_image_CI_low_pct=w.tiny_low_pct,winner_image_CI_high_pct=w.tiny_high_pct,max_per_draw_low_pct=l,max_per_draw_high_pct=h,min_tiny_pct=g.tiny_pct.min(),median_tiny_pct=g.tiny_pct.median(),D=20,scope="Observed envelope; winner selected on same data; pointwise image CI, not simultaneous coverage"))
    save(env,out/"BEST_DETECTOR_AP_ENVELOPE.csv");save(gap,out/"GAP_BOUNDARY_RESULTS.csv")
    gg=pd.DataFrame(gap).groupby(["threshold","oracle","state"],as_index=False).size();save(gg,out/"GAP_PASS_FAIL_UNCERTAIN.csv")
    print("D comparison records",len(a),"P-D interaction rows",len(b), "common timing P",sum(timing),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
