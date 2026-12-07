"""Frozen nested group validation for new severity models. No YOLO training or old-model refit."""
import argparse,csv,json,hashlib,math,itertools,os
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
ROOT=Path(__file__).resolve().parents[3]; RUN=ROOT/"datasets/local_runs"
FOLD=RUN/"uav_08_failure_prediction/final_prediction_20261206/GROUP_FOLDS.csv"
TT=(3,5,7,10);LABELS=["FAIL","PASS","UNCERTAIN"];SEED=20261208
PRIORITY=[("Gauss_s15","JPEG_q75"),("Gauss_s15","JPEG_q25"),("Motion_k7","Gauss_s5"),("Motion_k21","Haze_dense"),("Defocus_r3","Overexposed_mild"),("Downscale_x1_5","Underexposed_mild"),("Haze_light","JPEG_q75"),("Shot_low","Underexposed_strong")]
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(p,rows):
    if not rows:raise ValueError(p)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def confmetrics(y,p):
    m=np.array([[sum((y==a)&(p==b)) for b in LABELS] for a in LABELS]);act=m.sum(1);pred=m.sum(0);tp=np.diag(m);rec=np.divide(tp,act,out=np.full(3,np.nan),where=act!=0);pr=np.divide(tp,pred,out=np.full(3,np.nan),where=pred!=0);f=np.divide(2*tp,act+pred,out=np.full(3,np.nan),where=act+pred!=0)
    return dict(n=len(y),accuracy=float(tp.sum()/len(y)),balanced_accuracy=float(np.nanmean(rec)),macro_f1=float(np.nanmean(f)),PASS_precision=float(pr[1]),PASS_recall=float(rec[1]),FAIL_recall=float(rec[0]),actual_PASS=int(act[1]),actual_FAIL=int(act[0]),actual_UNCERTAIN=int(act[2]),false_PASS=int(m[0,1]),predicted_PASS=int(pred[1])),m
def design(rows,dic):
    ps=[set(r["p_features"].split("|")) for r in rows];ds=[set(r["d_features"].split("|")) for r in rows]
    pl=sorted(x["leaf"] for x in dic);dl=sorted(set().union(*ds))
    names=["P:"+x for x in pl]+["D:"+x for x in dl]
    X=np.array([[int(x in p) for x in pl]+[int(x in d) for x in dl] for p,d in zip(ps,ds)],dtype=float)
    fgroups=defaultdict(list)
    for r in dic:
        if r["leaf"]=="Normal":continue
        fam=r["branch"] if r["factor"]=="Illumination" else r["factor"]
        fgroups[fam].append((r["leaf"],int(r["ordinal"])))
    sNames=[];cols=[]
    for k,lev in sorted(fgroups.items()):
        col=np.array([sum(rank for leaf,rank in lev if leaf in p) for p in ps]);cols.append(col);sNames.append("S:"+k)
    for attr,leaves in [("gain",["Normal","Overexposed_mild","Overexposed_strong","Underexposed_mild","Underexposed_strong","LowLight"]),("bias",["Normal","Overexposed_mild","Overexposed_strong","Underexposed_mild","Underexposed_strong","LowLight"])]:
        lookup={r["leaf"]:json.loads(r["uvl_attributes"]).get(attr,0) for r in dic}
        cols.append(np.array([sum(lookup[x] for x in leaves if x in p) for p in ps]));sNames.append("Param:"+attr)
    for fam,key in [("MotionBlur","kernel"),("Defocus","radius"),("GaussianNoise","sigma"),("ShotNoise","photons"),("JPEG","quality"),("Haze","beta"),("Downscale","factor"),("Rain","streaks")]:
        lookup={r["leaf"]:json.loads(r["uvl_attributes"]).get(key,0) for r in dic if r["factor"]==fam}
        # absent is explicit zero, with independent one-hot flags; quality/photons reverse monotonicity captured by ordinal.
        cols.append(np.array([sum(lookup[x] for x in p if x in lookup) for p in ps]));sNames.append("Param:"+key)
    cols += [np.array([sum(f!="Normal" for f in p) for p in ps]),np.array([int(r["infer_px"])/640 for r in rows]),np.array([int(r["train_px"])/640 for r in rows])]
    sNames += ["P:degradation_count","D:infer_size_numeric","D:train_size_numeric"]
    X1=np.column_stack([X,*cols]);names1=names+sNames
    inter=[];inames=[]
    for a,b in PRIORITY:inter.append(np.array([int(a in p and b in p) for p in ps]));inames.append("PP:"+a+"*"+b)
    # Fixed severity-by-architecture/inference parameters, not selected using holdout outcomes.
    d_inter=["D:infer_size_numeric"]+["D:"+x for x in ("YOLOv8","YOLO26","YOLO11","Nano","SAHI_Slicing","FP16","INT8","CLAHE_Pre","TTA") if "D:"+x in names1]
    for s in [x for x in sNames if x.startswith("S:")]:
        for d in d_inter:
            inter.append(X1[:,names1.index(s)]*X1[:,names1.index(d)]);inames.append("PD:"+s+"*"+d)
    X2=np.column_stack([X1,*inter])
    return {"M0":(X,names),"M1":(X1,names1),"M2":(X2,names1+inames)}
def qconformal(group_errors):
    # For 90% simultaneous coverage over 20 measured D per exchangeable P group.
    n=len(group_errors);rank=min(n,math.ceil((n+1)*.9));return float(np.sort(group_errors)[rank-1])
def main(out):
    rows=[r for r in read(out/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"];assert len(rows)==4000
    dic=read(out/"P_SEVERITY_DICTIONARY.csv");foldmap={r["p_slot"]:int(r["fold"]) for r in read(FOLD)}
    p=np.array([r["P"] for r in rows]);D=np.array([r["D"] for r in rows]);fold=np.array([foldmap[x] for x in p]);y=np.array([float(r["tiny_pct"]) for r in rows]);assert len(set(p))==200
    data=design(rows,dic);cv=[];predicted=[];class_rows=[];classpred=defaultdict(list);feature=[];calrows=[];frozen=[]
    for modelset,(X,names) in data.items():
        for k in sorted(set(fold)):
            te=np.flatnonzero(fold==k);outer=np.flatnonzero(fold!=k)
            rng=np.random.default_rng(SEED+int(k));groups=sorted(set(p[outer]));rng.shuffle(groups)
            cg=set(groups[:32]);fit=np.array([i for i in outer if p[i] not in cg]);cal=np.array([i for i in outer if p[i] in cg])
            assert not(set(p[fit])&set(p[cal]) or set(p[fit])&set(p[te]) or set(p[cal])&set(p[te]))
            frozen.extend(dict(model=modelset,fold=int(k),P=x,role="EVAL" if x in p[te] else "CALIBRATION" if x in cg else "FIT") for x in sorted(set(p)))
            for estimator in ("Ridge","RF"):
                reg=make_pipeline(StandardScaler(),Ridge(alpha=10.0)) if estimator=="Ridge" else RandomForestRegressor(n_estimators=80,min_samples_leaf=5,max_depth=12,random_state=SEED+int(k),n_jobs=4)
                reg.fit(X[fit],y[fit]);yp=np.clip(reg.predict(X[te]),0,100);cp=np.clip(reg.predict(X[cal]),0,100);res=y[cal]-cp
                maxerr=[max(abs(res[p[cal]==g])) for g in sorted(cg)];q=qconformal(maxerr)
                lo=np.maximum(0,yp-q);hi=np.minimum(100,yp+q);cover=(y[te]>=lo)&(y[te]<=hi)
                w=reg[-1].coef_/reg[0].scale_ if estimator=="Ridge" else reg.feature_importances_
                for n,val in zip(names,w):feature.append(dict(model=modelset,estimator=estimator,fold=int(k),feature=n,value=float(val),scope="Ridge slope on unscaled input; RF importance not signed or causal"))
                for j,i in enumerate(te):
                    # Empirical conditional residual distribution per D; severity-count bins with fixed backoff.
                    cnt=sum(f!="Normal" for f in rows[i]["p_features"].split("|"));bucket=lambda c:0 if c<=1 else 1 if c<=3 else 2
                    mask=np.array([(D[h]==D[i]) and bucket(sum(f!="Normal" for f in rows[h]["p_features"].split("|")))==bucket(cnt) for h in cal])
                    use="D_and_count_band"
                    if np.sum(mask)<8:mask=D[cal]==D[i];use="D_only"
                    er=res[mask] if mask.any() else res
                    rhat=np.clip(yp[j]+er,0,100)
                    ix=np.flatnonzero(X[i]!=0)
                    active=[a for a in ix if names[a].startswith(("P:","S:","Param:")) and names[a]!="P:Normal"]
                    ixinter=[a for a in ix if names[a].startswith(("PP:","PD:"))]
                    term=lambda a:abs(w[a]*X[i,a]) if estimator=="Ridge" else w[a]
                    top=max(active,key=term) if active else None;topi=max(ixinter,key=term) if ixinter else None
                    rr=dict(model=modelset,estimator=estimator,fold=int(k),P=p[i],D=D[i],p_features=rows[i]["p_features"],actual_tiny_pct=y[i],predicted_tiny_pct=float(yp[j]),prediction_low90_pct=float(lo[j]),prediction_high90_pct=float(hi[j]),covered=bool(cover[j]),group_max_radius_pp=q,conditional_q05_pct=float(np.quantile(rhat,.05)),conditional_q95_pct=float(np.quantile(rhat,.95)),risk_calibration_n=int(len(er)),risk_calibration_scope=use,top_active_model_term=names[top] if top is not None else "",top_active_interaction_term=names[topi] if topi is not None else "",attribution_scope="Associational active coefficient/importance, not physical causal effect")
                    for t in (1,3,5,7,10):rr[f"prob_below_{t}"]=(float(np.sum(rhat<t))+.5)/(len(rhat)+1)
                    predicted.append(rr)
                err=yp-y[te];gc=[bool(cover[p[te]==g].all()) for g in sorted(set(p[te]))]
                cv.append(dict(model=modelset,estimator=estimator,target="Tiny_AP",fold=int(k),scope="P-grouped outer fold; 128 fit P,32 calibration P,40 test P",n=len(te),P=len(set(p[te])),MAE_pp=float(np.mean(abs(err))),RMSE_pp=float(np.sqrt(np.mean(err**2))),interval_coverage=float(np.mean(cover)),group_simultaneous_coverage=float(np.mean(gc)),interval_width_pp=float(np.mean(hi-lo)),calibration_radius_pp=q))
                calrows.append(dict(model=modelset,estimator=estimator,fold=int(k),fit_P=len(set(p[fit])),calibration_P=len(cg),test_P=len(set(p[te])),calibration_radius_pp=q,coverage_target=.90,scope="Finite-sample group max split conformal; assumes exchangeable P groups, purposeful sample limits guarantee"))
            for t in TT:
                for oracle in ("AP","JOINT"):
                    actual=np.array([r[f"{oracle}_{t}"] for r in rows])
                    for est in ("Tree","RF"):
                        cls=DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,class_weight="balanced",random_state=SEED+int(k)) if est=="Tree" else RandomForestClassifier(n_estimators=60,max_depth=10,min_samples_leaf=5,class_weight="balanced_subsample",random_state=SEED+int(k),n_jobs=4)
                        cls.fit(X[outer],actual[outer]);yp=cls.predict(X[te]);v,m=confmetrics(actual[te],yp);cv.append(dict(model=modelset,estimator=est,target=oracle,threshold=t,fold=int(k),scope="P-grouped; 160 training P; 40 held-out P",**v))
                        for i,val in zip(te,yp):classpred[(modelset,est,t,oracle)].append((i,val))
            print(modelset,"fold",k,"complete",flush=True)
    save(out/"MODEL_PREDICTION_INTERVAL_AUDIT.csv",calrows);save(out/"AP_PREDICTION_INTERVALS.csv",predicted);save(out/"MODEL_FEATURE_EFFECTS.csv",feature);save(out/"MODEL_GROUPED_CV_RESULTS.csv",cv);save(out/"MODEL_GROUP_SPLITS.csv",frozen)
    comp=[];conf=[];joined=[]
    for (modelset,est,t,oracle),pairs in sorted(classpred.items()):
        pairs=sorted(pairs);assert [i for i,_ in pairs]==list(range(len(rows)));yact=np.array([r[f"{oracle}_{t}"] for r in rows]);yp=np.array([v for _,v in pairs]);v,m=confmetrics(yact,yp)
        comp.append(dict(model=modelset,estimator=est,target=oracle,threshold=t,**v))
        for a,b in itertools.product(range(3),repeat=2):conf.append(dict(model=modelset,estimator=est,target=oracle,threshold=t,actual=LABELS[a],predicted=LABELS[b],n=int(m[a,b])))
        joined.extend(dict(model=modelset,estimator=est,threshold=t,oracle=oracle,P=p[i],D=D[i],actual=yact[i],predicted=yp[i]) for i in range(len(rows)))
    for t in TT:
        for oracle in ("AP","JOINT"):
            ya=np.array([r[f"{oracle}_{t}"] for r in rows]);v,m=confmetrics(ya,np.array(["FAIL"]*len(rows)));comp.append(dict(model="Baseline",estimator="Always_FAIL",target=oracle,threshold=t,**v))
            for a,b in itertools.product(range(3),repeat=2):conf.append(dict(model="Baseline",estimator="Always_FAIL",target=oracle,threshold=t,actual=LABELS[a],predicted=LABELS[b],n=int(m[a,b])))
    for modelset in data:
        for est in ("Ridge","RF"):
            rr=[r for r in predicted if r["model"]==modelset and r["estimator"]==est];e=np.array([r["predicted_tiny_pct"]-r["actual_tiny_pct"] for r in rr]);byP=defaultdict(list)
            for r in rr:byP[r["P"]].append(r)
            comp.append(dict(model=modelset,estimator=est,target="Tiny_AP",n=len(rr),MAE_pp=float(np.mean(abs(e))),RMSE_pp=float(np.sqrt(np.mean(e**2))),interval_coverage=float(np.mean([r["covered"] for r in rr])),group_simultaneous_coverage=float(np.mean([all(r["covered"] for r in g) for g in byP.values()])),interval_width_pp=float(np.mean([r["prediction_high90_pct"]-r["prediction_low90_pct"] for r in rr])),**{f"Brier_below_{t}":float(np.mean([(r[f"prob_below_{t}"]-float(r["actual_tiny_pct"]<t))**2 for r in rr])) for t in (1,3,5,7,10)}))
    save(out/"MODEL_M0_M1_M2_COMPARISON.csv",comp)
    (out/"MODEL_CONFUSION_MATRICES").mkdir(exist_ok=True);save(out/"MODEL_CONFUSION_MATRICES/OOF_CONFUSIONS.csv",conf);save(out/"MODEL_OOF_CLASSIFICATIONS.csv",joined)
    envelopes=[]
    for (modelset,est) in itertools.product(data,("Ridge","RF")):
        byP=defaultdict(list)
        for r in predicted:
            if r["model"]==modelset and r["estimator"]==est:byP[r["P"]].append(r)
        for P,g in byP.items():
            q=max(g,key=lambda r:r["predicted_tiny_pct"]);re=max(g,key=lambda r:r["actual_tiny_pct"])
            envelopes.append(dict(model=modelset,estimator=est,P=P,p_features=q["p_features"],D_count=len(g),pred_best_D=q["D"],pred_best_tiny_pct=q["predicted_tiny_pct"],max_lower_pct=max(r["prediction_low90_pct"] for r in g),max_upper_pct=max(r["prediction_high90_pct"] for r in g),actual_best_D=re["D"],actual_best_pct=re["actual_tiny_pct"],regret_pp=re["actual_tiny_pct"]-q["actual_tiny_pct"],scope="OOF best over fixed20D only; group simultaneous interval from max-error calibration"))
    save(out/"PREDICTED_BEST_D_ENVELOPE.csv",envelopes)
    print("M0-M2 grouped models complete",len(predicted),len(comp),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
