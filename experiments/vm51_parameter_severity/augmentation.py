"""Connect existing matched augmentation evidence to actual UVL severity; never retrain."""
import argparse,shutil
from inventory import *
from contrasts import ci
FAMILY={"NoiseAug":{"GaussianNoise","ShotNoise"},"MotionBlurAug":{"MotionBlur"},"ExposureAug":{"Illumination"},"JPEGAug":{"JPEG"},"HazeAug":{"Haze"}}
def main(out):
    d=read(out/"P_SEVERITY_DICTIONARY.csv").set_index("leaf")
    master=read(out/"MASTER_EVIDENCE_INDEX.csv");mp={r.source_receipt_sha256:r for r in master.itertuples()}
    ar=np.load(out/"BOOTSTRAP_DRAWS.npz")["draws"]
    old=read(U10/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv");old=old[(old.comparison=="CONTROL_TO_GUIDED") & (old.metric=="map50_95")]
    metnames=[x[2] for x in METRICS];row=[];draws={}
    for q in old.itertuples():
        if q.control_receipt_sha not in mp or q.guided_receipt_sha not in mp:raise RuntimeError("Missing matched augmentation source receipts")
        b=mp[q.control_receipt_sha];g=mp[q.guided_receipt_sha];assert b.canonical_P==g.canonical_P and b.image_ID_order_sha256==g.image_ID_order_sha256 and b.bootstrap_index_content_sha256==g.bootstrap_index_content_sha256
        feat=fs(b.p_features);family=q.strategy.removeprefix("SINGLE_");leaves=[x for x in feat if x!="Normal" and (family=="ALL_FIVE_TARGETED" or d.loc[x,"factor"] in FAMILY[family])]
        if feat=={"Normal"}:leaves=["Normal"]
        if not leaves:leaves=["NOT_TARGET_FACTOR_PRESENT"]
        metric="AP" if q.area=="all" else q.area;mi=metnames.index(metric)
        dd=ar[int(g.draw_row),mi]-ar[int(b.draw_row),mi];lo,hi=ci(dd)
        assert abs(q.delta_pp-(float(getattr(g,metric+"_pct"))-float(getattr(b,metric+"_pct"))))<1e-6
        assert abs(lo-float(q.ci_low_pp))<1e-4 and abs(hi-float(q.ci_high_pp))<1e-4
        eid=f"{q.P}/{q.D}/{q.seed}/{q.strategy}/{metric}";draws[eid]=dd
        for leaf in leaves:
            sev=d.loc[leaf,"severity_label"] if leaf in d.index else "not_applicable"
            r=dict(comparison_id=eid,P=q.P,D=q.D,seed=q.seed,strategy=q.strategy,leaf=leaf,factor=d.loc[leaf,"factor"] if leaf in d.index else "none",severity_label=sev,p_features=b.p_features,area=q.area,before_pct=q.before_pct,after_pct=q.after_pct,delta_pp=q.delta_pp,ci_low_pp=lo,ci_high_pp=hi,control_sha=q.control_receipt_sha,guided_sha=q.guided_receipt_sha,scope="Matched single-epoch continuation; overlapping leaves, not a causal factor-specific decomposition")
            for t in (3,5,7,10):r[f"state_{t}_before"]=getattr(b,f"JOINT_{t}");r[f"state_{t}_after"]=getattr(g,f"JOINT_{t}")
            row.append(r)
    detail=pd.DataFrame(row);save(detail,out/"TARGETED_AUGMENTATION_SEVERITY_DETAIL.csv")
    agg=[]
    for keys,h in detail.groupby(["D","strategy","leaf","factor","severity_label","area"]):
        D,strategy,leaf,factor,sev,area=keys
        dd=np.array([draws[x] for x in h.comparison_id]);l,u=ci(dd.mean(axis=0));b=h.delta_pp.to_numpy()
        agg.append(dict(D=D,strategy=strategy,leaf=leaf,factor=factor,severity_label=sev,area=area,P=h.P.nunique(),seeds=h.seed.nunique(),matched_pairs=len(h),mean_gain_pp=b.mean(),median_gain_pp=np.median(b),min_gain_pp=b.min(),max_gain_pp=b.max(),ci_image_low_pp=l,ci_image_high_pp=u,positive_image_CI=int((h.ci_low_pp>0).sum()),negative_image_CI=int((h.ci_high_pp<0).sum()),FAIL_to_PASS_10=int(((h.state_10_before=="FAIL")&(h.state_10_after=="PASS")).sum()),FAIL_to_UNCERTAIN_10=int(((h.state_10_before=="FAIL")&(h.state_10_after=="UNCERTAIN")).sum()),scope="Descriptive across available P and seeds; conditional paired image CI; NOT training-seed or P population inference"))
    save(agg,out/"TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv")
    # At exact P level, a positive paired CI is a candidate intervention, not an automatic prescription.
    recs=[]
    for q in detail[(detail.area=="tiny") & ~detail.leaf.isin(["Normal","NOT_TARGET_FACTOR_PRESENT"])].itertuples():
        if q.ci_low_pp<=0:continue
        recs.append(dict(P=q.P,D=q.D,p_features=q.p_features,seed=q.seed,leaf=q.leaf,target=q.strategy,measured_tiny_gain_pp=q.delta_pp,CI_low_pp=q.ci_low_pp,CI_high_pp=q.ci_high_pp,original_state10=q.state_10_before,after_state10=q.state_10_after,evidence="Measured matched benefit on exact tested P only; dominant factor not established by augmentation alone",recommendation="CANDIDATE_VALIDATE_NOT_DEPLOY"))
    unknown=read(U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv")
    old_hold=read(U8EXEC/"FINAL_20_CELL_RESULTS.csv")
    for q in unknown[(unknown.area=="tiny")&(unknown.threshold==10)].itertuples():
        feat=old_hold[old_hold.validation_P==q.P].p_features.iloc[0]
        matched_leaves="|".join(x for x in sorted(fs(feat)) if x!="Normal" and d.loc[x,"factor"] in FAMILY[q.strategy])
        recs.append(dict(P=q.P,D="D02 training intervention",p_features=feat,seed="42",leaf=matched_leaves,target=q.strategy,measured_tiny_gain_pp=q.delta_pp,CI_low_pp=q.ci_low_pp,CI_high_pp=q.ci_high_pp,original_state10=q.before_state,after_state10=q.after_state,evidence="Configuration holdout; same Test-dev images",recommendation="CANDIDATE_VALIDATE_NOT_DEPLOY"))
    save(recs,out/"TARGETED_AUGMENTATION_RECOMMENDATIONS.csv")
    shutil.copy2(VM50/"FINAL_GAP_TRANSITIONS.csv",out/"RQ4_GAP_TRANSITION_FINAL.csv")
    shutil.copy2(U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv",out/"INDEPENDENT_AUGMENTATION_EVIDENCE.csv")
    # Preserve the actual real-data admission decision from VM50 rather than invent native10 metrics.
    ud=load(VM50/"UAVDT_ADMISSION.json");assert ud["actual_GPU"]==0
    tags=read(VM50/"UAVDT_CONDITION_INVENTORY.csv");rows=[]
    for q in tags.itertuples():
        if q.condition_tag in ("daylight","night","fog","high alt","medium alt","low alt"):
            candidate={"daylight":"Illumination (not necessarily Normal)","night":"Illumination (not calibrated gain/bias)","fog":"Atmosphere (not calibrated beta)","high alt":"Altitude (not pixel-scale mapping)","medium alt":"Altitude (not pixel-scale mapping)","low alt":"Altitude (not pixel-scale mapping)"}[q.condition_tag]
            rows.append(dict(split=q.split,condition=q.condition_tag,frames=q.frames,sequences=q.sequence_count,mappable_family=candidate,numeric_level="UNAVAILABLE",admission="BLOCKED_NATIVE10_MISMATCH"))
    save(rows,out/"UAVDT_SEVERITY_MAPPING.csv")
    save([dict(status="BLOCKED",dataset="UAVDT",actual_GPU_images=0,Tiny_AP="Unavailable",Recall="Unavailable",predicted_risk="Not evaluated",reason=ud["reason"])],out/"UAVDT_PREDICTION_VS_OBSERVATION.csv")
    jsonout(out/"UAVDT_ADMISSION.json",ud)
    print("Augmentation matched severity rows",len(detail),"recommendations",len(recs),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
