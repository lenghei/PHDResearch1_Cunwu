"""Historical-only design; choose both 100-P rounds before any new outcome."""
import sys, json, itertools, hashlib, csv, random, argparse
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,joblib
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import RandomForestClassifier
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/"datasets/local_runs";VM51=RUN/"vm51_parameter_severity";PARENT=VM51/"final_severity_20261208";PRE=VM51/"followup_20261208T123400";VM52=RUN/"vm52_external_validation/closeout_v2_20261208T133400";U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
sys.path.insert(0,str(ROOT/"main/experiments/vm51_parameter_severity"))
import models as old
import inventory as inv
from inventory import sha,load,fs,name,recipe,dictionary
SEED=20261208; T=(3,5,7,10); LABELS=["FAIL","PASS","UNCERTAIN"]; FMP=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding="utf-8")
def save(p,x):pd.DataFrame(x).to_csv(p,index=False,encoding="utf-8-sig")
def read(p):return pd.read_csv(p,keep_default_na=False)
def canonical(f):return hashlib.sha256(json.dumps(sorted(f),separators=(",",":")).encode()).hexdigest()
def ident(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def severity(row):
    # No cross-factor fabricated total: report max ordinal + list, rank is local to each branch.
    return ";".join(f"{f}:{dicmap[f]['severity_label']}" for f in sorted(row) if f!="Normal")
def raw_design(out):
    global dicmap
    dic=dictionary();dicmap=dic.set_index("leaf").to_dict("index")
    save(out/"parameter_severity_mapping.csv",dic)
    h=read(U8/"HISTORICAL_EXPERIMENT_INDEX.csv");m=read(PRE/"MASTER_EVIDENCE_INDEX.csv");known={fs(x) for x in h.P_features}|{fs(x) for x in m.p_features};legal={frozenset(x) for x in load(U8/"FMP_BDD_CATALOG.json")["catalog"]}
    catalog=load(U8/"FMP_BDD_CATALOG.json");assert catalog["uvl_sha256"]==sha(FMP) and len(legal)==46368
    primary=[r for r in old.read(PARENT/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"];assert len(primary)==4000 and len(set(r["P"] for r in primary))==200
    template=next(r for r in old.read(PRE/"supplemental_freeze/FROZEN_MATCHED_PLAN.csv") if r["D"]=="D04")
    assert sha(Path(template["weight_path"]))==template["checkpoint_sha256"]
    all_cand=sorted(legal-known,key=name)
    cand=[dict(P=canonical(f),D="D04",p_features=name(f),d_features=template["d_features"],infer_px=template["infer_px"],train_px=template["train_px"]) for f in all_cand]
    features=old.design(primary+cand,dic.to_dict("records"))
    bundle=PARENT/"secondary_predictions/MODEL_BUNDLE.joblib";receipt=load(PARENT/"secondary_predictions/FREEZE_RECEIPT.json");assert sha(bundle)==receipt["model_bundle_sha256"];reg=joblib.load(bundle)
    # Original regressor bundle remains immutable. Historical-only classifiers use same group split.
    fold={r["p_slot"]:int(r["fold"]) for r in old.read(old.FOLD)};p=np.array([r["P"] for r in primary]);fit=np.array([i for i,r in enumerate(primary) if fold[r["P"]]!=5]);cal=np.array([i for i,r in enumerate(primary) if fold[r["P"]]==5]);assert set(p[fit]).isdisjoint(set(p[cal]))
    pred=reg["M2/RF"]["model"].predict(features["M2"][0][len(primary):]);predmap={f:float(np.clip(v,0,100)) for f,v in zip(all_cand,pred)}
    # Build frozen cubes for three-factor combinations; use only known D04s already admitted (not AP-based).
    d04={fs(x) for x in read(PRE/"ADMITTED_CONTRAST_POOL.csv").query("D=='D04'").p_features};available=set(all_cand)
    factors=[("Motion_k7","Gauss_s15","JPEG_q75"),("Motion_k21","Haze_dense","JPEG_q25"),("Defocus_r3","Gauss_s5","JPEG_q50"),("Downscale_x1_5","Gauss_s15","JPEG_q75"),("Motion_k15","Haze_light","Gauss_s5"),("Defocus_r6","Gauss_s30","JPEG_q25"),("Motion_k7","Haze_light","JPEG_q75"),("Downscale_x2","Gauss_s5","JPEG_q50")]
    rng=np.random.default_rng(SEED); plans=[];cube_rows=[];assigned=set();strata=[]
    def shuffle(rs):return [rs[i] for i in rng.permutation(len(rs))]
    for rnd in ("A","B"):
        selection={}
        for triple in factors:
            candidates=[]
            for f in sorted(legal,key=name):
                if not set(triple)<=f:continue
                bg=f-set(triple);corners=[bg|frozenset(t for t,on in zip(triple,mask) if on) for mask in itertools.product([0,1],repeat=3)]
                missing=set(corners)-d04
                if all(x in legal for x in corners) and missing and missing<=available and not (missing&assigned) and len(missing)<=8:
                    # prefer simpler context, then fewer new cells, deterministic tie-break.
                    candidates.append((len(bg),len(missing),name(bg),bg,corners,missing))
            if not candidates:continue
            ordered=sorted(candidates,key=lambda x:x[:3]);best=ordered[min(2,len(ordered)-1)] if rnd=="B" else ordered[0]
            _,_,_,bg,corners,missing=best
            if len(set(selection)|missing)>45:continue
            for f in sorted(missing,key=name):selection[f]="MATCHED_3_FACTOR_CUBE"
            cube_rows.append(dict(round=rnd,background=name(bg),A=triple[0],B=triple[1],C=triple[2],corners_json=json.dumps([name(x) for x in corners]),new_corners=len(missing)))
        def count(f):return sum(x!="Normal" for x in f)
        def add(pool,n,label):
            src=sorted((f for f in pool if f not in assigned and f not in selection),key=name)
            # deterministic coverage-first sampling: choose least represented leaf, then fixed seeded order
            for f in shuffle(src)[:min(n,len(src),100-len(selection))]:selection[f]=label
        add([f for f in available if count(f)==2],max(0,25-sum(count(f)==2 for f in selection)),"TWO_FACTOR")
        add([f for f in available if 3<=count(f)<=4],max(0,40-sum(3<=count(f)<=4 for f in selection)),"THREE_FOUR_FACTOR")
        # Prior boundary target on original frozen M2 predictions, no new actual results.
        border=sorted((f for f in available if f not in assigned and f not in selection),key=lambda f:(min(abs(predmap[f]-t) for t in (3,5,7,10)),name(f)))
        for f in border[:min(20,100-len(selection))]:selection[f]="PREDICTED_BOUNDARY"
        add([f for f in available if count(f)>=5],100-len(selection),"MULTI_FACTOR")
        assert len(selection)==100 and not (set(selection)&assigned)
        assigned|=set(selection)
        for i,(f,stratum) in enumerate(selection.items(),1):
            rid=f"{rnd}{i:03}";rec=recipe(f,dic);r=dict(template);r.update(validation_P=rid,p_slot=rid,p_id="p_"+canonical(f)[:16],Canonical_P_ID="P_"+canonical(f)[:16],p_features=name(f),numeric_recipe_json=json.dumps(rec,sort_keys=True,separators=(",",":")),p_recipe_sha256=ident(rec),render_seed="20261207",annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum=stratum,selection_reason="Predeclared stratified design using historical-only model and matched cube coverage",exposure_admission="ABSENT_FROM_COMBINED_KNOWN_HISTORY; SAME_TESTDEV_IMAGES",experiment=rnd,scope="VM53_PROSPECTIVE_D04_CONFIG_HOLDOUT",cell_id=rid+"__D04",pair_id=rid+"__D04")
            plans.append(r);strata.append(dict(round=rnd,P=rid,p_features=name(f),stratum=stratum,active_factors=count(f),parameter_levels=severity(f),predicted_M2_RF_tiny_pct=predmap[f]))
    assert len(assigned)==200 and assigned.isdisjoint(known)
    save(out/"ALL_200_FROZEN_DESIGN.csv",plans);save(out/"SELECTION_STRATA.csv",strata);save(out/"MATCHED_TRIPLE_PLAN.csv",cube_rows)
    dump(out/"DESIGN_RECEIPT.json",dict(status="DESIGN_FROZEN_BEFORE_NEW_OUTCOMES",utc=datetime.now(timezone.utc).isoformat(),seed=SEED,legal_space=len(legal),known_unique_P=len(known),unseen_valid=len(all_cand),unseen_single_factor=sum(sum(x!="Normal" for x in f)==1 for f in all_cand),rounds={"A":100,"B":100},historical_index_sha=sha(U8/"HISTORICAL_EXPERIMENT_INDEX.csv"),master_sha=sha(PRE/"MASTER_EVIDENCE_INDEX.csv"),uvl_sha=sha(FMP),selection_sha=sha(out/"ALL_200_FROZEN_DESIGN.csv"),cube_plan_sha=sha(out/"MATCHED_TRIPLE_PLAN.csv"),original_bundle_sha=sha(bundle),scope="Distinct previously unseen known P on reused Test-dev images; no unseen singleton remains; use historical singleton contrasts; both selection cohorts frozen before A GPU"))
    # Original frozen regressors + historic-only classifiers, selected feature model definitions unchanged.
    sel=[dict(P=r["validation_P"],D="D04",p_features=r["p_features"],d_features=r["d_features"],infer_px=r["infer_px"],train_px=r["train_px"]) for r in plans]
    data=old.design(primary+sel,dic.to_dict("records"));pred_rows=[];clsmodels={};rules=[]
    for m,(X,names) in data.items():
        for est in ("Ridge","RF"):
            q=reg[m+"/"+est];assert q["feature_names"]==names
            y=np.clip(q["model"].predict(X[len(primary):]),0,100);rad=q["group_radius"]
            for r,v in zip(plans,y):pred_rows.append(dict(round=r["experiment"],P=r["validation_P"],D="D04",p_features=r["p_features"],model=m,estimator=est,target="Tiny_AP",prediction=float(v),lower90=max(0,float(v)-rad),upper90=min(100,float(v)+rad),radius90=rad))
        for t in T:
            for target in ["AP","JOINT"]:
                y=np.array([r[f"{target}_{t}"] for r in primary])
                for est in ("Tree","RF"):
                    cls=DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,class_weight="balanced",random_state=SEED) if est=="Tree" else RandomForestClassifier(n_estimators=60,max_depth=10,min_samples_leaf=5,class_weight="balanced_subsample",random_state=SEED,n_jobs=4)
                    cls.fit(X[fit],y[fit]);key=(m,est,target,t);clsmodels[key]=dict(model=cls,feature_names=names)
                    prob=cls.predict_proba(X[len(primary):]);leaf=cls.apply(X[len(primary):]) if est=="Tree" else np.full(len(plans),-1)
                    for r,pp,lf in zip(plans,prob,leaf):
                        ps={k:float(pp[list(cls.classes_).index(k)]) if k in cls.classes_ else 0. for k in LABELS};pred_rows.append(dict(round=r["experiment"],P=r["validation_P"],D="D04",p_features=r["p_features"],model=m,estimator=est,target=target,threshold=t,predicted=max(LABELS,key=lambda k:ps[k]),prob_FAIL=ps["FAIL"],prob_PASS=ps["PASS"],prob_UNCERTAIN=ps["UNCERTAIN"],rule_leaf_id=int(lf)))
                    if est=="Tree":
                        rules.append(dict(model=m,threshold=t,oracle=target,fit_P=160,rule=export_text(cls,feature_names=names),scope="Historic primary fit P only; not tuned on A or B"))
    joblib.dump(clsmodels,out/"historical_classifiers.joblib");save(out/"failure_rules.csv",rules);save(out/"original_predictions_all200.csv",pred_rows)
    dump(out/"MODEL_FREEZE.json",dict(utc=datetime.now(timezone.utc).isoformat(),source_original_model_sha=sha(bundle),new_classifier_bundle_sha=sha(out/"historical_classifiers.joblib"),predictions_sha=sha(out/"original_predictions_all200.csv"),fit_P=160,prior_calibration_P=40,fit_split_sha=sha(old.FOLD),no_new_outcomes=True))
    print("Design frozen",len(plans),"predictions",len(pred_rows),"cubes",len(cube_rows),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);raw_design(a.parse_args().out)
