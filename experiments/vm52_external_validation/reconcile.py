"""Reconcile actual sealed VisDrone and VM51 evidence; no new synthetic work or learning."""
import argparse,json,shutil
from pathlib import Path
import pandas as pd,numpy as np
from uavdt_data import *
VM50=RUN/"vm50_final_research_closeout/final_closeout_20261207"
BASE=RUN/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
E7=RUN/"uav_07_static_gap_targeted_retraining/epoch1_combined_20261206/analysis/20261206T063138821305Z"
def read(p):return pd.read_csv(p)
def main(out):
    inv=[];seals={}
    def evidence(p,scope,role,seal=None):
        p=Path(p);h=sha(p);expected=""
        if seal:
            if seal not in seals:seals[seal]={n.strip().lstrip("*"):v for v,n in (x.split(maxsplit=1) for x in (seal/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if x.strip())}
            expected=seals[seal].get(p.relative_to(seal).as_posix(),"")
            assert expected==h,(p,expected,h)
        inv.append(dict(file=p.relative_to(ROOT).as_posix(),source_run=seal.name if seal else p.parent.name,scope=scope,evidence_role=role,sha256=h,bytes=p.stat().st_size,mtime_utc=pd.Timestamp(p.stat().st_mtime,unit="s",tz="UTC").isoformat(),sealed_expected=expected,status="SHA_MATCH" if expected else "SOURCE_HASHED"))
        return p
    def cp(folder,n,dest,scope):
        p=evidence(folder/n,scope,dest,folder);shutil.copy2(p,out/dest)
    a=load(PARENT/"FINAL_ACCEPTANCE.json");b=load(CORRECTED/"FINAL_ACCEPTANCE.json")
    assert b["analysis_revision"]=="V2_CANONICAL_UNORDERED_PAIR_JOIN" and b["cumulative_P"]==40 and b["followup_P"]==10 and a["additional_P"]==30
    for folder in (PARENT,PRE,CORRECTED,VM50):
        evidence(folder/"FINAL_ACCEPTANCE.json","historical_run","acceptance",folder)
    for n in ("FINAL_FOLLOWUP_REPORT_CN.md","FINAL_PRIORITY_INTERACTION_UPDATE.csv","FINAL_SEVERE_LEVEL_EFFECT_UPDATE.csv","FINAL_40P_PREDICTION_COMPARISON.csv"):
        evidence(CORRECTED/n,"VM51_D04_ONLY","corrected derived analysis",CORRECTED)
    q=read(evidence(BASE/"verified_measured_matrix.csv","VisDrone Test-dev primary20D","original 4000 matrix"))
    assert len(q)==4000 and q.groupby("p_slot").D.nunique().eq(20).all() and q.p_slot.nunique()==200 and q.D.nunique()==20 and q.images.eq(1610).all()
    vm50=load(VM50/"MATRIX_METRIC_BINDING.json");assert vm50["verified"]==4000
    raw=read(evidence(PRE/"MASTER_EVIDENCE_INDEX.csv","VisDrone Test-dev; multiple historical cohorts","receipt-level master ledger",PRE))
    assert len(raw)==4555 and len(raw[raw.cohort=="SUPPLEMENTAL_D04"])==40 and raw[raw.cohort=="SUPPLEMENTAL_D04"].D.eq("D04").all()
    valid=read(evidence(U10/"FINAL_60_CELL_RESULTS.csv","VisDrone Test-dev held configuration","original independent 60",U10));assert len(valid)==60 and valid.images.eq(1610).all()
    duo=read(evidence(U10/"COMBINED_40_CELL_PREDICTION_RESULTS.csv","VisDrone Test-dev held configuration","UAV08+10 dual-D primary 40",U10));assert len(duo)==40
    # Actual source model/UVL identities bound to historical evidence.
    for n,h in [("fm_p.uvl",a.get("p_uvl_sha")),("fm_d.uvl",a.get("d_uvl_sha"))]:
        path=ROOT/"main/experiments"/("uav_02_fmp" if n=="fm_p.uvl" else "uav_03_fmd_static_gap")/n;evidence(path,"logical","original UVL")
    for n in ("freeze_secondary_predictions.py","contrasts.py","inventory.py","augmentation.py","figures.py","consolidate.py","followup_report_v2.py"):
        evidence(ROOT/"main/experiments/vm51_parameter_severity"/n,"code","source implementation")
    for n in ("FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv","FREEZE_RECEIPT.json","MODEL_BUNDLE.joblib"):
        evidence(PARENT/"secondary_predictions"/n,"VM51 FIRST30","frozen before outcome access",PARENT)
    for n in ("FROZEN_FOLLOWUP_PREDICTIONS.csv","FOLLOWUP_PREDICTION_FREEZE.json"):
        evidence(PRE/n,"VM51 FOLLOWUP10","frozen before GPU start",PRE)
    fr=load(PARENT/"secondary_predictions/FREEZE_RECEIPT.json");assert sha(PARENT/"secondary_predictions/MODEL_BUNDLE.joblib")==fr["model_bundle_sha256"]
    assert sha(PARENT/"secondary_predictions/FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv")==fr["prediction_sha256"]
    ff=load(PRE/"FOLLOWUP_PREDICTION_FREEZE.json");assert ff["source_model_bundle_sha256"]==fr["model_bundle_sha256"] and not ff["refit"]
    assert sha(PRE/"FROZEN_FOLLOWUP_PREDICTIONS.csv")==ff["prediction_sha256"]
    arm=read(evidence(VM50/"FINAL_TRAINING_AUDIT.csv","VisDrone Train6471/various training devices","17 one-epoch training arms",VM50));assert len(arm)==17 and arm.actual_epochs.eq(1).all()
    trained=read(evidence(E7/"EPOCH01_RESULTS_WITH_DEVICE.csv","VisDrone Test-dev post-training","189 trained evaluations and 5 baseline",None));assert len(trained[trained.strategy!="ORIGINAL"])==189
    evidence(ROOT/"datasets/VisDrone/VisDrone2019-DET-val.zip","VisDrone validation only","normalized vehicle size cutoffs; not performance test")
    evidence(ZIP,"UAVDT official toolkit","DET GT/ignore/evaluator source")
    for n in ("UAVDT_FRAME_MANIFEST.csv","UAVDT_DATA_ADMISSION.json","OFFICIAL_EVALUATOR_PARITY.json","NORMALIZED_SIZE_THRESHOLDS.json","UAVDT_SEQUENCE_SPLIT_AUDIT.csv"):
        evidence(out/n,"UAVDT external DET test only","current frozen input")
    aliases=[
    (PRE,"P_SEVERITY_DICTIONARY.csv","FINAL_FACTOR_SEVERITY.csv"),(PRE,"P_FACTOR_EFFECTS.csv","FINAL_FACTOR_AP_EFFECTS.csv"),(PRE,"P_SEVERITY_RESPONSE_CURVES.csv","FINAL_SEVERITY_RESPONSE_CURVES.csv"),(PRE,"P_MONOTONICITY_AUDIT.csv","FINAL_MONOTONICITY_AUDIT.csv"),
    (PRE,"P_PAIR_INTERACTION_EFFECTS.csv","FINAL_P_PAIR_INTERACTIONS.csv"),(PRE,"P_DOMINANT_FACTOR_ANALYSIS.csv","FINAL_P_DOMINANT_FACTOR_RESULTS.csv"),(PRE,"P_INTERACTION_COVERAGE_AUDIT.csv","FINAL_INTERACTION_COVERAGE.csv"),(PRE,"P_INTERACTION_HEATMAP_DATA.csv","FINAL_INTERACTION_HEATMAP_DATA.csv"),
    (CORRECTED,"FINAL_PRIORITY_INTERACTION_UPDATE.csv","FINAL_PRIORITY_INTERACTION_UPDATE.csv"),
    (PARENT,"D_PARAMETER_EFFECTS.csv","FINAL_D_PARAMETER_EFFECTS.csv"),(PARENT,"P_D_INTERACTION_EFFECTS.csv","FINAL_P_D_INTERACTIONS.csv"),(PARENT,"D_PARETO_ANALYSIS.csv","FINAL_D_PARETO_RESULTS.csv"),
    (PARENT,"TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv","FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv"),(PARENT,"DOMINANCE_TO_AUGMENTATION_GUIDANCE.csv","FINAL_AUGMENTATION_RECOMMENDATIONS.csv"),(PARENT,"RQ4_GAP_TRANSITION_FINAL.csv","FINAL_RQ4_GAP_TRANSITIONS.csv"),(PARENT,"INDEPENDENT_AUGMENTATION_EVIDENCE.csv","FINAL_INDEPENDENT_AUGMENTATION_EVIDENCE.csv"),
    (PARENT,"GAP_BOUNDARY_RESULTS.csv","FINAL_GAP_BOUNDARY_RESULTS.csv"),(PARENT,"GAP_PASS_FAIL_UNCERTAIN.csv","FINAL_PASS_FAIL_UNCERTAIN_RESULTS.csv"),(PARENT,"BEST_DETECTOR_AP_ENVELOPE.csv","FINAL_BEST_DETECTOR_AP_ENVELOPE.csv")]
    for folder,n,to in aliases:cp(folder,n,to,"VisDrone Test-dev; see measured D scope")
    # Validate the exact interaction sign and coverage (unordered pair identity).
    detail=read(evidence(PRE/"P_PAIR_INTERACTION_DETAIL.csv","VisDrone Test-dev","complete four-corner raw effects",PRE))
    assert np.allclose(detail.interaction_pp,detail.APAB_pct-detail.APA_pct-detail.APB_pct+detail.AP0_pct,atol=1e-8)
    assert np.allclose(detail.dominance_pp,detail.APAB_pct-np.minimum(detail.APA_pct,detail.APB_pct),atol=1e-8)
    corrected=read(out/"FINAL_PRIORITY_INTERACTION_UPDATE.csv");assert len(corrected)==8 and corrected[["mean","CI_low","CI_high"]].notna().all().all() and corrected.target5_reached.sum()==5
    # Derive PASS retention counts on identical original 200P pair rows, no D expansion.
    d=read(evidence(PARENT/"D_MATCHED_COMPARISON_AUDIT.csv","VisDrone Test-dev 200P","controlled D comparison",PARENT));d=d[d.metric=="tiny"]
    ben=read(evidence(PARENT/"D_CONFIGURATION_BENEFITS.csv","VisDrone Test-dev 200P","historical matched D outcomes",PARENT));ret=[]
    for r in ben.itertuples():
        g=d[(d.D0==r.D0)&(d.D1==r.D1)];x=g[f"{r.oracle}_{r.threshold}_from"];y=g[f"{r.oracle}_{r.threshold}_to"]
        n=int((x=="PASS").sum());k=int(((x=="PASS")&(y=="PASS")).sum())
        ret.append((n,k,k/n if n else np.nan))
    ben[["before_PASS","PASS_retained","PASS_retention"]]=ret;save(ben,out/"FINAL_D_CONFIGURATION_BENEFITS.csv")
    # Separate primary 20D population and the D04-only targeted supplement.
    pool=read(evidence(PRE/"ADMITTED_CONTRAST_POOL.csv","VisDrone Test-dev","cumulative admitted matched pool",PRE))
    prim=pool[pool.cohort=="BASE4000"];supp=pool[pool.cohort!="BASE4000"];assert len(prim)==4000 and len(supp)==68 and supp.D.eq("D04").all()
    gap=read(out/"FINAL_GAP_BOUNDARY_RESULTS.csv");gap["evidence_scope"]="PRIMARY_200P_20D"
    rows=[]
    for r in supp.itertuples():
        for t in (3,5,7,10):
            for o in ("AP","JOINT"):
                rows.append(dict(P=r.P,canonical_P=r.canonical_P,p_features=r.p_features,threshold=t,oracle=o,D=1,state="D04_"+getattr(r,f"{o}_{t}"),best_D="D04",best_tiny_pct=r.tiny_pct,evidence_scope="D04_ONLY_NOT_PORTFOLIO_GAP"))
    save(pd.DataFrame(rows),out/"D04_ONLY_ORACLE_RESULTS.csv")
    severity=read(out/"FINAL_FACTOR_SEVERITY.csv");bounds=[]
    for scope,g in [("PRIMARY_200P_20D",gap),("D04_ONLY_TARGETED",pd.DataFrame(rows))]:
        for leaf in severity.leaf:
            h=g[g.p_features.str.split("|",regex=False).apply(lambda x:leaf in x)]
            for (t,o),p in h.groupby(["threshold","oracle"]):
                st=p.state.value_counts();bounds.append(dict(scope=scope,leaf=leaf,threshold=t,oracle=o,P=p.canonical_P.nunique(),D_scope=20 if scope.startswith("PRIMARY") else 1,COVERED=st.get("COVERED",0) if scope.startswith("PRIMARY") else np.nan,GAP=st.get("GAP",0) if scope.startswith("PRIMARY") else np.nan,UNCERTAIN=st.get("UNCERTAIN",0) if scope.startswith("PRIMARY") else np.nan,D04_PASS=st.get("D04_PASS",0) if scope.startswith("D04") else np.nan,D04_FAIL=st.get("D04_FAIL",0) if scope.startswith("D04") else np.nan,D04_UNCERTAIN=st.get("D04_UNCERTAIN",0) if scope.startswith("D04") else np.nan,best_tiny_q25=p.best_tiny_pct.quantile(.25),best_tiny_median=p.best_tiny_pct.median(),best_tiny_q75=p.best_tiny_pct.quantile(.75),scope_limit="Co-occurrence descriptive, not causal or full-space prevalence"))
    save(bounds,out/"FINAL_FAILURE_BOUNDARIES.csv")
    cv=read(evidence(PARENT/"MODEL_M0_M1_M2_COMPARISON.csv","VisDrone Test-dev primary","five-fold group evaluation",PARENT));cv["cohort"]="PRIMARY_4000_GROUP_CV"
    h=read(evidence(CORRECTED/"FINAL_40P_PREDICTION_COMPARISON.csv","VM51 D04-only","frozen point and interval outcomes",CORRECTED));h["target"]="Tiny_AP";h["threshold"]=np.nan
    save(pd.concat([cv,h],ignore_index=True),out/"FINAL_M0_M1_M2_COMPARISON.csv")
    calib=read(evidence(PARENT/"MODEL_PREDICTION_INTERVAL_AUDIT.csv","VisDrone Test-dev primary groups","inner calibration 32 P",PARENT));calib["cohort"]="PRIMARY_CV_CALIBRATION";h["calibration_role"]="OUTCOME_ONLY_NOT_CALIBRATION"
    save(pd.concat([calib,h],ignore_index=True),out/"FINAL_PREDICTION_INTERVAL_CALIBRATION.csv")
    g1=read(evidence(VM50/"FINAL_FAILURE_RULES.csv","VisDrone Test-dev","original frozen learned UVL scope",VM50));g1["rule_source"]="Original frozen UAV08"
    g2=read(evidence(PARENT/"MODEL_TREE_RULES.csv","VisDrone Test-dev 4000","M0/M1/M2 fold-local rules",PARENT));g2["rule_source"]="VM51 fold-local held P"
    save(pd.concat([g1,g2],ignore_index=True),out/"FINAL_GAP_RULES.csv")
    save(inv,out/"FINAL_EVIDENCE_INVENTORY.csv")
    dump(out/"VISDRONE_RECONCILIATION.json",dict(primary_pairs=len(prim),primary_P=prim.P.nunique(),primary_D=prim.D.nunique(),original_60=len(valid),dual_40=len(duo),cumulative_VM51_new_P=40,static_extra=28,raw_receipts=len(raw),training_arms=len(arm),trained_cells=len(trained[trained.strategy!="ORIGINAL"]),matched_4corner_D_contexts=len(detail[detail.metric=="tiny"]),eight_priority_ge5=int(corrected.target5_reached.sum()),prior_40_calibration_role="Neither FIRST30 nor FOLLOWUP10 used for calibration; 160 main P fitted, original fold5 40 main P calibrated for shared frozen RF/Ridge bundle. FIRST30 freeze after GPU launch but before scored results; FOLLOWUP10 predictions frozen before launch; same test images, coverage-selected.",new_synthetic_GPU=0,new_YOLO_training=0,source_status="All used sealed source table hashes verified; source code inspected"))
    print("VisDrone reconciled",len(inv),"sources",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
