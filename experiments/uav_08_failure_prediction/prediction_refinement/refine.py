"""CPU-only comparison of severity-aware Tiny AP predictors, with grouped validation.
Never fits or selects models on the previously exposed U01–U08 outcomes.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[4]
CPU=ROOT/"datasets/local_runs/uav_08_failure_prediction/final_prediction_20261206"
BASE=ROOT/"datasets/local_runs/uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
VAL=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
PUBLIC=ROOT/"main/reports/results/uav_08_failure_prediction/final_paper_figures_20261206"
OUT=ROOT/"main/reports/results/uav_08_failure_prediction/prediction_refinement_20261207"
FAMILIES=("motion","defocus","gaussian","shot","jpeg","haze","rain","downscale","overexposure","underexposure","rolling")
CUTS=np.array([.1,1,3,5,7,10])
METHODS=("attenuation_ridge","family_log_RF","family_HGB","family_log_HGB","blend")
SEED=20261207
SOURCE={}

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def checked(folder,name):
    hashes={n.strip().lstrip("*"):h for h,n in (s.split(maxsplit=1) for s in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    p=folder/name
    assert sha(p)==hashes[name],name
    SOURCE[name]={"RunID":folder.name,"sha256":sha(p)}
    return p

def write(p,rows):
    rows=list(rows)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def features(s):return frozenset(s.split("|"))

def severity(recipe):
    """Dimension-specific parameter scaling; not a calibrated common physical scale."""
    r=json.loads(recipe) if isinstance(recipe,str) else recipe
    v=dict.fromkeys(FAMILIES,0.)
    for k,p in r.items():
        if k.startswith("Motion_"):v["motion"]=p["kernel"]/21
        elif k.startswith("Defocus_"):v["defocus"]=p["radius"]/6
        elif k.startswith("Gauss_"):v["gaussian"]=p["sigma"]/30
        elif k.startswith("Shot_"):v["shot"]=20/p["photons"]
        elif k.startswith("JPEG_"):v["jpeg"]=(100-p["quality"])/75
        elif k.startswith("Haze_"):v["haze"]=p["beta"]/1.5
        elif k=="Rain":v["rain"]=1
        elif k.startswith("Downscale_"):v["downscale"]=p["factor"]-1
        elif k.startswith("Overexposed_"):v["overexposure"]=max((p["gain"]-1)/.3,p["bias"]/80)
        elif k.startswith("Underexposed_") or k=="LowLight":v["underexposure"]=max((1-p["gain"])/.6,-p["bias"]/50)
        elif k=="RollingShutter":v["rolling"]=1
        elif k!="Normal":raise ValueError(k)
    return np.array([v[k] for k in FAMILIES])

def design(rows,dlevels):
    plain=[];cross=[]
    for r in rows:
        s=severity(r["numeric_recipe_json"]); ds=features(r["d_features"])
        d=np.array([float(k in ds) for k in dlevels]+[float(r["infer_px"])/1536])
        z=np.r_[s,s>0,np.sum(s>0),np.max(s),d]
        # Penalized interactions, no inferred physical cross-family severity equivalence.
        pair=np.array([s[i]*s[j] for i,j in itertools.combinations(range(len(s)),2)])
        plain.append(z);cross.append(np.r_[z,pair,np.outer(s,d).ravel()])
    return np.array(plain),np.array(cross)

def fit_predictions(x,z,y,a,b,method):
    if method=="attenuation_ridge":
        m=Ridge(alpha=2.).fit(z[a],np.log1p(y[a]/.05))
        return np.clip(.05*np.expm1(m.predict(z[b])),0,100)
    if method=="family_log_RF":
        m=RandomForestRegressor(n_estimators=100,max_depth=14,min_samples_leaf=3,n_jobs=4,random_state=SEED)
        return np.clip(.05*np.expm1(m.fit(x[a],np.log1p(y[a]/.05)).predict(x[b])),0,100)
    if method in ("family_HGB","family_log_HGB"):
        log=method.endswith("log_HGB");target=np.log1p(y[a]/.05) if log else y[a]
        m=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=2,learning_rate=.07,random_state=SEED)
        q=m.fit(x[a],target).predict(x[b])
        return np.clip(.05*np.expm1(q) if log else q,0,100)
    raise ValueError(method)

def all_predictions(x,z,y,a,b):
    p={m:fit_predictions(x,z,y,a,b,m) for m in METHODS[:-1]}
    p["blend"]=(p["attenuation_ridge"]+p["family_HGB"]+p["family_log_HGB"])/3
    return p

def inner_choose(x,z,y,train,groups):
    scores={m:[] for m in METHODS}
    costs={m:[] for m in METHODS}
    for a,b in GroupKFold(3).split(x[train],groups=groups[train]):
        tr,te=train[a],train[b]
        assert not set(groups[tr])&set(groups[te])
        for m,v in all_predictions(x,z,y,tr,te).items():
            scores[m].extend(np.abs(y[te]-v))
            # Author focus: false high-AP recommendations cost four times a missed high AP.
            costs[m].extend(4*((y[te]<7)&(v>=7))+((y[te]>=7)&(v<7)))
    scores={m:float(np.mean(v)) for m,v in scores.items()}
    costs={m:float(np.mean(v)) for m,v in costs.items()}
    return min(METHODS,key=lambda m:(scores[m],m)),scores,min(METHODS,key=lambda m:(costs[m],scores[m],m)),costs

def metric(y,p):
    ap=y>=7;pred=p>=7
    tp=int((ap&pred).sum());tn=int((~ap&~pred).sum());fp=int((~ap&pred).sum());fn=int((ap&~pred).sum())
    safe=lambda a,b:float(a/b) if b else None
    return dict(n=len(y),MAE_pp=float(np.mean(abs(y-p))),RMSE_pp=float(np.sqrt(np.mean((y-p)**2))),
                band_accuracy=float(np.mean(np.digitize(y,CUTS)==np.digitize(p,CUTS))),
                point7_accuracy=(tp+tn)/len(y),point7_TP=tp,point7_TN=tn,point7_FP=fp,point7_FN=fn,
                point7_precision=safe(tp,tp+fp),point7_recall=safe(tp,tp+fn),point7_false_alarm=safe(fp,fp+tn),
                point7_balanced_accuracy=(safe(tp,tp+fn)+safe(tn,tn+fp))/2 if tp+fn and tn+fp else None,
                actual_lt1=int((y<1).sum()),lt1_recall=safe(((y<1)&(p<1)).sum(),(y<1).sum()))

def main(out):
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    raw=read(checked(BASE,"verified_measured_matrix.csv"))
    assert len(raw)==4000 and all(r["analysis_admitted"]=="True" and r["images"]=="1610" for r in raw)
    assert len({(r["p_slot"],r["D"]) for r in raw})==4000
    folds={r["p_slot"]:int(r["fold"]) for r in read(checked(CPU,"GROUP_FOLDS.csv"))}
    groups=np.array([r["p_slot"] for r in raw]);fl=np.array([folds[g] for g in groups])
    assert len(folds)==200 and all((groups==g).sum()==20 for g in folds)
    y=np.array([float(r["tiny_map50_95"])*100 for r in raw])
    prior={(r["p_slot"],r["D"]):r for r in read(checked(CPU,"AP_PREDICTION_INTERVALS.csv")) if r["feature_set"]=="M5" and r["method"]=="RF" and r["area"]=="tiny"}
    assert len(prior)==4000
    old=np.array([float(prior[r["p_slot"],r["D"]]["predicted_AP_pct"]) for r in raw])
    assert all(abs(float(prior[r["p_slot"],r["D"]]["actual_AP_pct"])-v)<1e-8 for r,v in zip(raw,y))
    assert all(int(prior[r["p_slot"],r["D"]]["fold"])==f for r,f in zip(raw,fl))
    dlevels=sorted({k for r in raw for k in features(r["d_features"])})
    x,z=design(raw,dlevels)
    oof={m:np.zeros(len(y)) for m in METHODS+("nested_selected","nested_7_screen",)}
    choices=[];by_fold=[]
    with threadpool_limits(limits=4):
        for j in sorted(set(fl)):
            tr=np.flatnonzero(fl!=j);te=np.flatnonzero(fl==j)
            assert not set(groups[tr])&set(groups[te])
            selected,scores,screen,scost=inner_choose(x,z,y,tr,groups)
            choices.extend(dict(fold=int(j),candidate=m,inner_MAE_pp=v,selected=m==selected,inner_7_cost=scost[m],selected_for_7_screen=m==screen) for m,v in scores.items())
            pp=all_predictions(x,z,y,tr,te);pp["nested_selected"]=pp[selected];pp["nested_7_screen"]=pp[screen]
            for m,v in pp.items():
                oof[m][te]=v;by_fold.append(dict(fold=int(j),method=m,**metric(y[te],v)))
            by_fold.append(dict(fold=int(j),method="frozen_RF",**metric(y[te],old[te])))
            print("Outer fold",j,"selected",selected,flush=True)
        final_choice,scores,screen_choice,scost=inner_choose(x,z,y,np.arange(len(y)),groups)
        choices.extend(dict(fold="FINAL_FULL_MATRIX",candidate=m,inner_MAE_pp=v,selected=m==final_choice,inner_7_cost=scost[m],selected_for_7_screen=m==screen_choice) for m,v in scores.items())
        # Freeze final choice and input provenance before reading the historical U outcomes.
        frozen=read(checked(CPU,"FROZEN_PREDICTIONS.csv"))
        fm={r["validation_P"]:r for r in read(checked(CPU,"FROZEN_UNSEEN_P_MANIFEST.csv"))}
        unseen=[{**r,"numeric_recipe_json":fm[r["validation_P"]]["numeric_recipe_json"]} for r in frozen if r["experiment"]=="A"]
        assert len(unseen)==16 and not set(features(r["p_features"]) for r in unseen)&set(features(r["p_features"]) for r in raw)
        xx,zz=design(unseen,dlevels);a=np.arange(len(y));b=np.arange(len(y),len(y)+len(unseen))
        fitted=all_predictions(np.vstack([x,xx]),np.vstack([z,zz]),y,a,b)
        final=fitted[final_choice]
        new_records=[dict(cell_id=r["cell_id"],validation_P=r["validation_P"],D=r["D"],p_features=r["p_features"],numeric_recipe_json=r["numeric_recipe_json"],old_prediction_pct=float(r["prediction_tiny_pct"]),new_prediction_pct=float(v),method=final_choice,screen_prediction_pct=float(w),screen_method=screen_choice) for r,v,w in zip(unseen,final,fitted[screen_choice])]
        write(out/"refined_predictions_before_comparison.csv",new_records)
        dump(out/"model_selection.json",dict(scope="POST_HOC_REFINEMENT; not new independent evaluation",seed=SEED,selection_metric="inner group MAE; historical 200 P only",final_choice=final_choice,screen_choice=screen_choice,screen_selection_objective="inner groups: 4*false_high + missed_high; exploratory; NOT joint oracle",candidate_inner_7_cost=scost,candidate_inner_MAE_pp=scores,features=list(FAMILIES),detector_features=dlevels,sources=SOURCE.copy(),sklearn=sklearn.__version__,script_sha256=sha(Path(__file__))))
    actual={r["cell_id"]:r for r in read(checked(VAL,"INDEPENDENT_PREDICTION_VALIDATION.csv"))}
    records=[]
    for r in new_records:
        a=actual[r["cell_id"]];v=float(a["tiny_map50_95_pct"])
        records.append({**r,"actual_tiny_pct":v,"actual_ci_low_pct":float(a["actual_tiny_low_pct"]),"actual_ci_high_pct":float(a["actual_tiny_high_pct"]),"old_error_pp":r["old_prediction_pct"]-v,"new_error_pp":r["new_prediction_pct"]-v,"scope":"POST_HOC_DIAGNOSTIC_SAME_IMAGES"})
    write(out/"unseen_recomparison.csv",records)
    pp={"frozen_RF":old,**oof}
    write(out/"group_cv_comparison.csv",[dict(method=m,scope="FULL_P_GROUP_OOF",**metric(y,v)) for m,v in pp.items()])
    write(out/"group_cv_by_fold.csv",by_fold)
    write(out/"inner_model_selection.csv",choices)
    write(out/"group_oof_predictions.csv",[dict(P=r["p_slot"],D=r["D"],fold=int(fl[i]),actual_tiny_pct=y[i],**{m:float(v[i]) for m,v in pp.items()}) for i,r in enumerate(raw)])
    grades=[]
    for k in range(len(CUTS)+1):
        subset=np.digitize(y,CUTS)==k
        if subset.any():
            grades.extend(dict(method=m,actual_grade=k,**metric(y[subset],v[subset])) for m,v in pp.items())
    write(out/"group_cv_by_grade.csv",grades)
    v=np.array([r["actual_tiny_pct"] for r in records])
    write(out/"unseen_diagnostic_metrics.csv",[dict(method=m,scope="POST_HOC_DIAGNOSTIC_SAME_IMAGES",**metric(v,np.array([r[c] for r in records]))) for m,c in [("frozen_RF","old_prediction_pct"),(final_choice,"new_prediction_pct"),(screen_choice+"_7_screen","screen_prediction_pct")]])
    dump(out/"source_manifest.json",dict(sources=SOURCE,elapsed_seconds=time.monotonic()-start,scope="No new inference; no retraining of YOLO; only regression models",primary_original_threshold_pct=10,author_focus_threshold_pct=7,threshold_rule="Measured joint oracle: 95% image CI low >= threshold and latency CI high <=100 ms; model point predictions never authorize PASS",generator_sha256=sha(Path(__file__))))
    print("Completed",final_choice,"seconds",time.monotonic()-start,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);main(p.parse_args().out)

