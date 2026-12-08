"""Consolidate measured severity profiles, prospective supplement scoring and frozen evidence."""
import argparse,json,shutil
from inventory import *
from contrasts import PRIORITY
def main(out,execution_source=None):
    pool=read(out/"ADMITTED_CONTRAST_POOL.csv");master=read(out/"MASTER_EVIDENCE_INDEX.csv");dic=read(out/"P_SEVERITY_DICTIONARY.csv").set_index("leaf")
    base=pool[pool.cohort=="BASE4000"];supp=pool[pool.cohort=="SUPPLEMENTAL_D04"]
    table=read(out/"GAP_BOUNDARY_RESULTS.csv");pr=read(out/"P_MATCHED_CONTRAST_AUDIT.csv");pt=pr[pr.metric=="tiny"].copy()
    prof=[]
    for P,df in pool.groupby("canonical_P"):
        primary=df[df.cohort=="BASE4000"];g=primary if len(primary) else df
        r=g.loc[g.tiny_pct.idxmax()];features=fs(r.p_features)
        row=dict(canonical_P=P,P=r.P,p_features=r.p_features,levels_json=json.dumps({x:dict(factor=dic.loc[x,"factor"],branch=dic.loc[x,"branch"],ordinal=int(dic.loc[x,"ordinal"]),attributes=json.loads(dic.loc[x,"uvl_attributes"])) for x in sorted(features)},sort_keys=True),number_active_degradations=len(features-{"Normal"}),measured_D=len(g),best_D=r.D,best_tiny_pct=r.tiny_pct,min_observed_tiny_pct=g.tiny_pct.min(),median_observed_tiny_pct=g.tiny_pct.median(),scope="PRIMARY20" if len(primary) else "D04_ONLY_NO_PORTFOLIO_GAP_CLAIM")
        for t in (3,5,7,10):
            for o in ("AP","JOINT"):
                ss=g[f"{o}_{t}"];row[f"{o}_{t}"]="COVERED" if "PASS" in set(ss) else "GAP" if set(ss)=={"FAIL"} else "UNCERTAIN"
        prof.append(row)
    p=pd.DataFrame(prof);save(p,out/"P_SEVERITY_PROFILE.csv")
    z=[]
    for scope,g in p.groupby("scope"):
        for leaf in dic.index:
            h=g[g.p_features.map(lambda x:leaf in fs(x))]
            if h.empty:continue
            for t in (3,5,7,10):
                for o in ("AP","JOINT"):
                    s=h[f"{o}_{t}"].value_counts()
                    z.append(dict(scope=scope,leaf=leaf,factor=dic.loc[leaf,"factor"],ordinal=dic.loc[leaf,"ordinal"],P=len(h),D_scope="20D" if scope=="PRIMARY20" else "D04 only",threshold=t,oracle=o,COVERED=s.get("COVERED",0),GAP=s.get("GAP",0),UNCERTAIN=s.get("UNCERTAIN",0),best_tiny_min=h.best_tiny_pct.min(),best_tiny_q25=h.best_tiny_pct.quantile(.25),best_tiny_median=h.best_tiny_pct.median(),best_tiny_q75=h.best_tiny_pct.quantile(.75),best_tiny_max=h.best_tiny_pct.max(),scope_note="Descriptive feature presence, co-occurrence confounded; no physical causality"))
    save(z,out/"GAP_BOUNDARY_BY_LEAF.csv")
    # P-specific removal tests: rank only available exact single-factor removals; missing alternatives remain unknown.
    top=[]
    for (D,P),g in pt.groupby(["D","P1"]):
        x=g.sort_values("delta_pp").iloc[0];features=fs(x.P1_features)-{"Normal"}
        top.append(dict(D=D,P=P,p_features=x.P1_features,observed_active_factor_removals=len(g),active_degradations=len(features),candidate_largest_loss_factor=x.leaf,delta_pp=x.delta_pp,ci_low_pp=x.ci_low_pp,ci_high_pp=x.ci_high_pp,complete_alternative_removal_coverage=set(g.leaf)==features,source0=x.baseline_receipt,source1=x.factor_receipt,scope="Candidate among observed exact conditional removal contrasts; not a physical causal ranking of untested factors"))
    save(top,out/"P_DOMINANT_FACTOR_BY_CONFIGURATION.csv")
    rec=read(out/"TARGETED_AUGMENTATION_RECOMMENDATIONS.csv");td=pd.DataFrame(top)
    rec=rec.merge(td[["D","P","candidate_largest_loss_factor","delta_pp","complete_alternative_removal_coverage"]].rename(columns={"delta_pp":"matched_factor_delta_pp"}),on=["D","P"],how="left")
    rec["dominance_relation"]=rec.apply(lambda r:"MATCHED_DOMINANCE_CANDIDATE" if isinstance(r.candidate_largest_loss_factor,str) and r.candidate_largest_loss_factor in str(r.leaf).split("|") else "NO_MATCHED_DOMINANCE_EVIDENCE_OR_OTHER_FACTOR",axis=1)
    save(rec,out/"DOMINANCE_TO_AUGMENTATION_GUIDANCE.csv")
    # Actual supplement completion, no model refit from results.
    execution=execution_source or out/"supplemental_execution";plan=read(out/"supplemental_freeze"/"FROZEN_MATCHED_PLAN.csv")
    ids=set(supp.P);receipt=load(execution/"supervisor.json") if (execution/"supervisor.json").exists() else {"stop_reason":"NO_FINAL_SUPERVISOR_RECEIPT"}
    pred=read(out/"secondary_predictions"/"FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv") if (out/"secondary_predictions"/"FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv").is_file() else pd.DataFrame()
    if len(supp) and len(pred):
        joined=pred.merge(supp[["P","D","tiny_pct","tiny_low_pct","tiny_high_pct","AP_7","AP_10","JOINT_7","JOINT_10","source_receipt_sha256"]],on=["P","D"],validate="many_to_one")
        joined["abs_error_pp"]=abs(joined.predicted_tiny_pct-joined.tiny_pct);joined["interval_covered"]=(joined.tiny_pct>=joined.prediction_low90_pct)&(joined.tiny_pct<=joined.prediction_high90_pct);save(joined,out/"SUPPLEMENTAL_FROZEN_PREDICTION_RESULTS.csv")
        stats=[]
        for (m,e),g in joined.groupby(["model","estimator"]):
            stats.append(dict(model=m,estimator=e,P=len(g),MAE_pp=g.abs_error_pp.mean(),RMSE_pp=np.sqrt((g.abs_error_pp**2).mean()),interval_coverage=g.interval_covered.mean(),interval_width_pp=(g.prediction_high90_pct-g.prediction_low90_pct).mean(),scope="Coverage-selected D04 supplement, not random independent-image validation; predictions frozen without outcome access"))
        save(stats,out/"SUPPLEMENTAL_PREDICTION_SUMMARY.csv")
    save([dict(P=r.validation_P,p_features=r.p_features,D=r.D,status="COMPLETE" if r.validation_P in ids else "NOT_COMPLETED",checkpoint_sha256=r.checkpoint_sha256,p_recipe_sha256=r.p_recipe_sha256) for r in plan.itertuples()],out/"SUPPLEMENTAL_MEASURED_STATUS.csv")
    jsonout(out/"SUPPLEMENTAL_ACCEPTANCE.json",dict(planned=len(plan),accepted=len(supp),image_evaluations=int(len(supp)*1610),scope="D04 single-detector matched-corner completion; not new 20D Gap study or independent images",supervisor=receipt,no_retry=True))
    # Source status and portfolio transitions already independently sealed; retain exact historical 10% oracle.
    print("Severity profile",len(p),"supplement",len(supp),flush=True)
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--execution-source",type=Path);a=q.parse_args();main(a.out,a.execution_source)
