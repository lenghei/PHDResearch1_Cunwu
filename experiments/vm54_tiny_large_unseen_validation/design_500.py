"""Freeze 500 new canonical P and both size-specific predictors before any GPU.
All AP forecasts come from original 160 P/40 P split. Large A-only interval
calibration mirrors Tiny; B/C/500 outcomes not used for fitting, calibrating or selection."""
import sys,argparse,json,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/"main/experiments/vm53_final_severity_validation"))
from rounds import T,LABELS,sha,load,dump,save,read,now
from audit import check_seal
import design as d
from round_c import history
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
V53=ROOT/"datasets/local_runs/vm53_final_severity_validation"
AB=V53/"final_validation_20261208T190000";C=V53/"round_C_unseen_20261209T151600";ORIG=d.PARENT
SEED=20261209500
def conformal(x,q=.9):
    x=np.asarray(x,float);n=len(x);assert n>0 and np.isfinite(x).all();return float(np.sort(x)[min(n,math.ceil((n+1)*q))-1])
def main(out):
    auth=load(out/"PROJECT_AUTHORIZATION.json");assert auth["status"]=="AUTHORIZATION_RECORDED" and auth["max_new_cells"]==500
    for f in ("ALL_200_FROZEN_DESIGN.csv","MODEL_FREEZE.json","CALIBRATION_RECEIPT.json","historical_classifiers.joblib","A_calibrators.joblib","calibration_diagnostics.csv","round_A_results.csv","round_A_acceptance.json","round_B_acceptance.json"):check_seal(AB,f)
    for f in ("ALL_100_FROZEN_DESIGN.csv","FINAL_C_ACCEPTANCE.json","round_C_results.csv"):check_seal(C,f)
    catalog=load(d.U8/"FMP_BDD_CATALOG.json");legal={frozenset(x) for x in catalog["catalog"]};assert len(legal)==46368 and catalog["uvl_sha256"]==sha(d.FMP)
    known=history(out,legal)
    old_ab={d.fs(v) for v in read(AB/"ALL_200_FROZEN_DESIGN.csv").p_features};old_c={d.fs(v) for v in read(C/"ALL_100_FROZEN_DESIGN.csv").p_features};assert len(old_ab)==200 and len(old_c)==100 and not(old_ab&old_c) and (old_ab|old_c)<=known
    dic=d.dictionary();save(out/"parameter_severity_mapping.csv",dic)
    base=[x for x in d.old.read(ORIG/"ADMITTED_CONTRAST_POOL.csv") if x["cohort"]=="BASE4000"];assert len(base)==4000
    template=next(x for x in d.old.read(AB/"ALL_200_FROZEN_DESIGN.csv") if x["D"]=="D04");assert sha(Path(template["weight_path"]))==template["checkpoint_sha256"]
    m=load(AB/"MODEL_FREEZE.json");receipt=load(AB/"CALIBRATION_RECEIPT.json");bundle=ORIG/"secondary_predictions/MODEL_BUNDLE.joblib";assert sha(bundle)==m["source_original_model_sha"]
    regtiny=joblib.load(bundle);assert sha(AB/"historical_classifiers.joblib")==m["new_classifier_bundle_sha"] and sha(AB/"A_calibrators.joblib")==receipt["calibrator_sha"]
    classes=joblib.load(AB/"historical_classifiers.joblib");cal=joblib.load(AB/"A_calibrators.joblib");diag=pd.read_csv(AB/"calibration_diagnostics.csv")
    # A is only additional calibration cohort, not fit. Do not read B/C outcome labels.
    aa=read(AB/"round_A_results.csv");assert len(aa)==100 and aa.P.nunique()==100
    ap=read(AB/"ALL_200_FROZEN_DESIGN.csv");ap=ap[ap.experiment=="A"].merge(aa[["P","large_map50_95_pct"]],left_on="validation_P",right_on="P",validate="one_to_one")
    a=[dict(P=r.P,D="D04",p_features=r.p_features,d_features=r.d_features,infer_px=r.infer_px,train_px=r.train_px) for r in ap.itertuples()]
    a_y=ap.large_map50_95_pct.astype(float).to_numpy()
    fold={r["p_slot"]:int(r["fold"]) for r in d.old.read(d.old.FOLD)};groups=np.array([r["P"] for r in base]);fit=np.flatnonzero(np.array([fold[r["P"]]!=5 for r in base]));prior=np.flatnonzero(np.array([fold[r["P"]]==5 for r in base]))
    assert len(set(groups[fit]))==160 and len(set(groups[prior]))==40 and set(groups[fit]).isdisjoint(set(groups[prior]))
    y=np.array([float(r["large_pct"]) for r in base]);assert np.isfinite(y).all()
    cand=sorted(legal-known,key=d.name);cand_rows=[dict(P=d.canonical(f),D="D04",p_features=d.name(f),d_features=template["d_features"],infer_px=template["infer_px"],train_px=template["train_px"]) for f in cand]
    features=d.old.design(base+a+cand_rows,dic.to_dict("records"));large={};fit_rows=[];allpred={}
    # Same model family/hyperparameters and group split as historical Tiny. No AP-driven model selection.
    for model,(X,names) in features.items():
        for est in ("RF","Ridge"):
            reg=RandomForestRegressor(n_estimators=80,min_samples_leaf=5,max_depth=12,random_state=d.old.SEED,n_jobs=3) if est=="RF" else make_pipeline(StandardScaler(),Ridge(alpha=10))
            reg.fit(X[fit],y[fit]);v=np.clip(reg.predict(X[prior]),0,100);res=abs(y[prior]-v);r0=conformal([max(res[groups[prior]==g]) for g in sorted(set(groups[prior]))])
            av=np.clip(reg.predict(X[len(base):len(base)+len(a)]),0,100);rA=conformal(abs(a_y-av))
            large[model+"/"+est]=dict(model=reg,feature_names=names,group_radius=r0,A_radius=rA)
            fit_rows.append(dict(size="large",model=model,estimator=est,fit_P=160,original_calibration_P=40,A_calibration_P=100,original_radius90=r0,A_radius90=rA,scope="A-only D04 interval calibration; not B/C/500"))
        # prediction on unlabeled space for the preregistered boundary sample only
        if model=="M1":
            q=regtiny[model+"/RF"];assert names==q["feature_names"];allpred["tiny"]=np.clip(q["model"].predict(X[len(base)+len(a):]),0,100)
            allpred["large"]=np.clip(large[model+"/RF"]["model"].predict(X[len(base)+len(a):]),0,100)
    joblib.dump(large,out/"LARGE_FROZEN_MODEL_BUNDLE.joblib");save(out/"LARGE_MODEL_CALIBRATION.csv",fit_rows)
    rng=np.random.default_rng(SEED);sel={}
    for i in rng.choice(len(cand),250,replace=False):sel[cand[i]]="UNIFORM_UNSEEN"
    low=[f for f in cand if f not in sel and 2<=sum(x!="Normal" for x in f)<=4];assert len(low)>=125
    for i in rng.choice(len(low),125,replace=False):sel[low[i]]="LOWER_COMPLEXITY"
    tiny=dict(zip(cand,allpred["tiny"]));lrg=dict(zip(cand,allpred["large"]))
    for t,n in ((3,20),(5,20),(7,20),(10,15)):
        opts=sorted([f for f in cand if f not in sel],key=lambda f:(abs(tiny[f]-t),d.name(f)))
        for f in opts[:n]:sel[f]=f"TINY_BOUNDARY_{t}"
    # An independent set of 50 from five predicted Large quintiles of the remaining space
    remaining=sorted([f for f in cand if f not in sel],key=lambda f:(lrg[f],d.name(f)))
    for i,ids in enumerate(np.array_split(np.arange(len(remaining)),5),1):
        for k in rng.choice(ids,10,replace=False):sel[remaining[int(k)]]=f"LARGE_PREDICTED_QUINTILE_{i}"
    assert len(sel)==500 and set(sel).isdisjoint(known) and all(f in legal for f in sel)
    rows=[];meta=[];dictmap=dic.set_index("leaf").to_dict("index")
    for i,(f,st) in enumerate(sel.items(),1):
        p=f"N{i:03}";recipe=d.recipe(f,dic);a0=dict(template);a0.update(validation_P=p,p_slot=p,p_id="p_"+d.canonical(f)[:16],Canonical_P_ID="P_"+d.canonical(f)[:16],p_features=d.name(f),numeric_recipe_json=json.dumps(recipe,sort_keys=True,separators=(",",":")),p_recipe_sha256=d.ident(recipe),render_seed="20261207",annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum=st,selection_reason="Frozen 250 uniform /125 lower complexity /75 Tiny boundary /50 Large predicted quintiles",exposure_admission="EXCLUDED_ALL_KNOWN_HISTORY_INCLUDING_300_ABC",experiment="D",scope="VM54_PROSPECTIVE_500_UNKNOWN",cell_id=p+"__D04",pair_id=p+"__D04");rows.append(a0)
        meta.append(dict(round="D",P=p,p_features=d.name(f),stratum=st,active_factors=sum(x!="Normal" for x in f),parameter_levels=";".join(f"{k}:{dictmap[k]['severity_label']}" for k in sorted(f) if k!="Normal"),M1_RF_tiny_original=float(tiny[f]),M1_RF_large_original=float(lrg[f])))
    save(out/"ALL_500_FROZEN_DESIGN.csv",rows);save(out/"SELECTION_STRATA.csv",meta)
    dump(out/"DESIGN_RECEIPT.json",dict(status="FROZEN_BEFORE_GPU",utc=now().isoformat(),seed=SEED,uvl_sha=sha(d.FMP),known_unique_P=len(known),unseen_space=len(cand),selection_sha=sha(out/"ALL_500_FROZEN_DESIGN.csv"),known_exclusion_sha=sha(out/"KNOWN_P_EXCLUSION.csv"),excluded_AB=200,excluded_C=100,new_P=500,source_tiny_bundle_sha=sha(bundle),source_large_bundle_sha=sha(out/"LARGE_FROZEN_MODEL_BUNDLE.joblib"),source_A_results_sha=sha(AB/"round_A_results.csv"),source_A_calibrator_sha=sha(AB/"A_calibrators.joblib"),source_primary_sha=sha(ORIG/"ADMITTED_CONTRAST_POOL.csv"),source_group_folds_sha=sha(d.old.FOLD),no_B_C_new_labels_used=True))
    candidate_idx={f:i for i,f in enumerate(cand)};select_index=np.array([len(base)+len(a)+candidate_idx[f] for f in sel])
    output=[];classification=[]
    for model,(X,names) in features.items():
        x=X[select_index]
        for est in ("RF","Ridge"):
            for size,pack in (("tiny",regtiny),("large",large)):
                obj=pack[model+"/"+est];assert names==obj["feature_names"];v=np.clip(obj["model"].predict(x),0,100)
                old_r=obj["group_radius"]
                new_r=float(diag[(diag.model==model)&(diag.estimator==est)&(diag.target=="Tiny_AP")].radius90.iloc[0]) if size=="tiny" else obj["A_radius"]
                for ver,rad in (("ORIGINAL",old_r),("A_CALIBRATED",new_r)):
                    for z,w in zip(meta,v):output.append(dict(**z,size=size,model=model,estimator=est,version=ver,predicted_AP_pct=float(w),lower90_pct=max(0,float(w)-rad),upper90_pct=min(100,float(w)+rad),radius90=rad,source_model_sha=sha(bundle) if size=="tiny" else sha(out/"LARGE_FROZEN_MODEL_BUNDLE.joblib")))
        # Tiny Oracle classification remains unchanged; Large no new arbitrary AP threshold.
        for target in ("AP","JOINT"):
            for t in T:
                for est in ("Tree","RF"):
                    cl=classes[(model,est,target,t)];cls=cl["model"];assert cl["feature_names"]==names
                    v=cls.predict_proba(x);p=np.column_stack([v[:,list(cls.classes_).index(z)] if z in cls.classes_ else np.zeros(len(v)) for z in LABELS]);xx=np.log(np.clip(p,1e-6,1));qq=[]
                    for label in LABELS:
                        f=cal[(model,est,target,t,label)];qq.append(np.full(len(p),float(f)) if isinstance(f,(int,float)) else f.predict_proba(xx)[:,1])
                    cp=np.column_stack(qq);cp/=cp.sum(1,keepdims=True)
                    for ver,vv in (("ORIGINAL",p),("A_CALIBRATED",cp)):
                        for z,w in zip(meta,vv):classification.append(dict(P=z["P"],stratum=z["stratum"],model=model,estimator=est,target=target,threshold=t,version=ver,predicted=LABELS[int(w.argmax())],prob_FAIL=w[0],prob_PASS=w[1],prob_UNCERTAIN=w[2]))
    save(out/"FROZEN_TINY_LARGE_AP_PREDICTIONS.csv",output);save(out/"FROZEN_TINY_ORACLE_PREDICTIONS.csv",classification)
    dump(out/"MODEL_FREEZE.json",dict(status="FROZEN_ALL_500_BEFORE_GPU",utc=now().isoformat(),AP_predictions_sha=sha(out/"FROZEN_TINY_LARGE_AP_PREDICTIONS.csv"),Tiny_oracle_predictions_sha=sha(out/"FROZEN_TINY_ORACLE_PREDICTIONS.csv"),tiny_original_bundle_sha=sha(bundle),large_bundle_sha=sha(out/"LARGE_FROZEN_MODEL_BUNDLE.joblib"),A_calibrator_sha=sha(AB/"A_calibrators.joblib"),no_new_outcomes=True))
    print("500 P and",len(output),"size AP predictions frozen; known excluded",len(known),"including prior 300",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
