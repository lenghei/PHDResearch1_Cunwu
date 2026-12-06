"""Grouped prediction from the accepted 200 x 20 Test-dev matrix."""
import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "datasets/local_runs"
BASE = RUNS / "uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
W2 = ROOT / "main/experiments/uav_02_fmp"
W3 = ROOT / "main/experiments/uav_03_fmd_static_gap"
TH = (3, 5, 7, 10)
AREAS = ("all", "tiny", "small", "medium", "large")
SEED = 20261206
MODELS = ("Majority", "Tree", "RF")
REG = ("Median", "Tree", "RF")
BANDS = np.array([.1, 1, 3, 5, 7, 10])
LABELS = ("FAIL", "PASS", "UNCERTAIN")
STATIC = json.loads((W3 / "coverage_rules.json").read_text(encoding="utf-8-sig"))
COVERED = set(sum(STATIC["covered_levels"].values(), []))
WEAK = COVERED - {"Normal"}
FAMILIES = {
    "NoiseAug": ("Gauss_", "Shot_"), "MotionBlurAug": ("Motion_",),
    "ExposureAug": ("Overexposed_", "Underexposed_", "LowLight"),
    "JPEGAug": ("JPEG_",), "HazeAug": ("Haze_",)
}
def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def write(p, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows: {p}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
def verify(folder):
    for s in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        expected, name = s.split(maxsplit=1)
        if sha(folder / name.strip().lstrip("*")) != expected:
            raise RuntimeError(f"Checksum mismatch: {folder / name}")
def cfg(s):
    return tuple(sorted(set(x.strip() for x in s.replace(" / ", "|").split("|") if x.strip())))
def pid(f):
    return "P_" + hashlib.sha256("|".join(f).encode()).hexdigest()[:16]
def oracle(r, t):
    if float(r["tiny_ci_high"])*100 < t or float(r["latency_ci_low_ms"]) > 100:
        return 0
    if float(r["tiny_ci_low"])*100 >= t and float(r["latency_ci_high_ms"]) <= 100:
        return 1
    return 2
def ap_oracle(r,t):
    return 0 if float(r["tiny_ci_high"])*100<t else 1 if float(r["tiny_ci_low"])*100>=t else 2
def pstate(s):
    return "COVERED" if 1 in s else "GAP" if len(s) and all(x == 0 for x in s) else "UNCERTAIN"
def safe(n,d):
    return float(n/d) if d else None
def classification(y,z,labels):
    y,z=np.asarray(y),np.asarray(z)
    vals={}
    recall=[]; f1=[]
    for i in labels:
        tp=int(np.sum((y==i)&(z==i))); n=int(np.sum(y==i)); pred=int(np.sum(z==i))
        name=LABELS[i]
        vals.update({f"actual_{name}":n,f"predicted_{name}":pred,f"{name}_precision":safe(tp,pred),f"{name}_recall":safe(tp,n)})
        recall.append(safe(tp,n)); f1.append(safe(2*tp,n+pred))
    return dict(n=len(y),accuracy=safe(np.sum(y==z),len(y)),
        balanced_accuracy=float(np.mean(recall)) if all(x is not None for x in recall) else None,
        macro_f1=float(np.mean(f1)) if all(x is not None for x in f1) and all(x is not None for x in recall) else None,
        actual_FAIL_pred_PASS=int(np.sum((y==0)&(z==1))),
        false_PASS_rate=safe(np.sum((y==0)&(z==1)),np.sum(y==0)),**vals)
def risk(y,z,threshold):
    a=y<threshold; b=z<threshold
    return dict(n=len(y),actual_risk=int(a.sum()),predicted_risk=int(b.sum()),tp=int((a&b).sum()),fp=int((~a&b).sum()),fn=int((a&~b).sum()),tn=int((~a&~b).sum()),precision=safe((a&b).sum(),b.sum()),recall=safe((a&b).sum(),a.sum()))
def regression(y,z,lo=None,hi=None):
    y,z=np.asarray(y),np.asarray(z)
    err=y-z
    return dict(n=len(y),MAE_pp=float(np.mean(abs(err))),RMSE_pp=float(np.sqrt(np.mean(err**2))),
        R2=1-float(np.sum(err**2)/np.sum((y-y.mean())**2)) if len(y)>1 and np.var(y)>0 else None,
        band_accuracy=float(np.mean(np.digitize(y,BANDS)==np.digitize(z,BANDS))),
        max_error_pp=float(np.max(abs(err))),
        interval_coverage=float(np.mean((lo<=y)&(hi>=y))) if lo is not None else None,
        mean_width_pp=float(np.mean(hi-lo)) if lo is not None else None)
def clf(name):
    if name == "Majority": return DummyClassifier(strategy="most_frequent")
    if name == "Tree": return DecisionTreeClassifier(max_depth=5,min_samples_leaf=10,class_weight="balanced",random_state=SEED)
    return RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=5,class_weight="balanced_subsample",n_jobs=6,random_state=SEED)
def reg(name):
    if name == "Median": return DummyRegressor(strategy="median")
    if name == "Tree": return DecisionTreeRegressor(max_depth=8,min_samples_leaf=8,random_state=SEED)
    return RandomForestRegressor(n_estimators=100,max_depth=14,min_samples_leaf=3,n_jobs=6,random_state=SEED)
def calibrate(name,x,y,g):
    """Group-maximum absolute residual quantile on training-only group folds."""
    errs=[]
    for train,test in GroupKFold(3).split(x,y,g):
        z=reg(name).fit(x[train],y[train]).predict(x[test])
        ae=np.abs(y[test]-z)
        for group in np.unique(g[test]):
            errs.append(float(ae[g[test]==group].max()))
    q=min(len(errs)-1, math.ceil(.90*(len(errs)+1))-1)
    return sorted(errs)[q]
def numeric_attributes():
    result={}
    for line in (W2/"fm_p.uvl").read_text(encoding="utf-8-sig").splitlines():
        m=re.match(r"\s*(\w+)\s+\{([^}]+)\}",line)
        if m:
            nums=re.findall(r"(\w+)\s+(-?\d+(?:\.\d+)?)",m[2])
            if nums: result[m[1]]={k:float(v) for k,v in nums}
    return result
ATTR=numeric_attributes()
def pnum(f):
    x={f"{k}_{n}":v for k in f for n,v in ATTR.get(k,{}).items()}
    return x
def static_values(f,d):
    active=set(d)
    covered=set(COVERED)
    for a,prefix in FAMILIES.items():
        if a in active: covered.update(x for x in f if x.startswith(prefix))
    uncovered=set(f)-covered
    return [int(not uncovered),len(uncovered),len(set(f)&WEAK),
            *[int(any(x.startswith(p) for x in uncovered)) for p in FAMILIES.values()],
            int(any(x.startswith("Defocus_") for x in uncovered)),int("Rain" in uncovered),int("RollingShutter" in uncovered)]
def design(p,d,leaves,dleaves,attrs):
    pset=set(p); dset=set(d); n=pnum(p)
    return [int(s in pset) for s in leaves]+[n.get(s,0) for s in attrs]+[len(pset-{"Normal"})]+[int(s in dset) for s in dleaves]+static_values(p,d)
def leaf_paths(model,names):
    t=model.tree_; out=[]
    def walk(i,terms):
        if t.children_left[i]==t.children_right[i]:
            out.append((i,terms)); return
        key=names[t.feature[i]]; v=float(t.threshold[i])
        walk(t.children_left[i],terms+[(key,"<=",v)])
        walk(t.children_right[i],terms+[(key,">",v)])
    walk(0,[])
    return out
def run(out):
    start=time.monotonic()
    verify(BASE)
    rows=read(BASE/"verified_measured_matrix.csv")
    assert len(rows)==4000 and all(r["analysis_admitted"]=="True" and r["images"]=="1610" and r["split"]=="VisDrone2019-DET-test-dev" for r in rows)
    assert len({(cfg(r["p_features"]),r["D"]) for r in rows})==4000
    assert len({r["dataset_sha256"] for r in rows})==len({r["test_dev_members_sha256"] for r in rows})==1
    groups=np.array([pid(cfg(r["p_features"])) for r in rows])
    assert len(set(groups))==200
    D={r["D"]:r for r in rows}
    for name in D:
        assert len({(r["checkpoint_sha256"],r["d_features"]) for r in rows if r["D"]==name})==1
    catalog=json.loads((out/"FMP_BDD_CATALOG.json").read_text())
    assert len(catalog["catalog"])==catalog["population"]==46368
    leaves=catalog["leaf_features"]
    dleaves=sorted({s for r in D.values() for s in cfg(r["d_features"])})
    attrs=sorted({f"{k}_{n}" for k,v in ATTR.items() for n in v})
    names=["P:"+s for s in leaves]+["Pnum:"+s for s in attrs]+["P:degradation_count"]+["D:"+s for s in dleaves]+["Static:covered","Static:uncovered_count","Static:weak_proxy_count"]+["Static:missing_"+s for s in FAMILIES]+["Static:missing_defocus","Static:missing_rain","Static:missing_rolling"]
    X=np.array([design(cfg(r["p_features"]),cfg(r["d_features"]),leaves,dleaves,attrs) for r in rows],dtype=np.float32)
    sets={"M1":[i for i,k in enumerate(names) if k.startswith("Static:") and k in {"Static:covered","Static:uncovered_count","Static:weak_proxy_count"}],
          "M2":[i for i,k in enumerate(names) if k.startswith(("P:","Pnum:"))],
          "M3":[i for i,k in enumerate(names) if k.startswith("D:")],
          "M4":[i for i,k in enumerate(names) if not k.startswith("Static:")],
          "M5":list(range(len(names)))}
    labels={t:np.array([oracle(r,t) for r in rows]) for t in TH}
    for t in TH: assert all(LABELS[i]==r[f"decision_tiny{t}"] for i,r in zip(labels[t],rows))
    splits=list(GroupKFold(5).split(X,groups=groups))
    fold=np.zeros(len(rows),dtype=int)
    for i,(a,b) in enumerate(splits,1):
        assert not set(groups[a])&set(groups[b]); fold[b]=i
    assert np.all(fold)
    write(out/"GROUP_FOLDS.csv",[dict(Canonical_P_ID=g,p_slot=rows[np.flatnonzero(groups==g)[0]]["p_slot"],fold=int(fold[np.flatnonzero(groups==g)[0]])) for g in sorted(set(groups))])
    write(out/"PREDICTION_FEATURE_MATRIX.csv",[dict(P_slot=r["p_slot"],Canonical_P_ID=groups[i],D=r["D"],fold=int(fold[i]),**{k:float(v) for k,v in zip(names,X[i])}) for i,r in enumerate(rows)])
    detail=[]; cls_metrics=[]; oof=[]; conf=[]; yp={}
    for m,ix in sets.items():
        x=X[:,ix]
        for t in TH:
            y=labels[t]
            for mode in ["binary","three_state"]:
                pool=np.flatnonzero(y!=2) if mode=="binary" else np.arange(len(y))
                labs=(0,1) if mode=="binary" else (0,1,2)
                for method in MODELS:
                    z=np.full(len(y),-1)
                    for j,(tr,te) in enumerate(splits,1):
                        a=np.intersect1d(tr,pool); b=np.intersect1d(te,pool)
                        model=clf(method).fit(x[a],y[a])
                        z[b]=model.predict(x[b])
                        cls_metrics.append(dict(feature_set=m,method=method,threshold=t,mode=mode,fold=j,train_P=len(set(groups[a])),test_P=len(set(groups[b])),unknown_test=int(np.sum(y[te]==2)),**classification(y[b],z[b],labs)))
                    cls_metrics.append(dict(feature_set=m,method=method,threshold=t,mode=mode,fold="OOF",train_P="",test_P=len(set(groups[pool])),unknown_test=int(np.sum(y==2)),**classification(y[pool],z[pool],labs)))
                    for actual in labs:
                        for predicted in labs:
                            conf.append(dict(feature_set=m,method=method,threshold=t,mode=mode,actual=LABELS[actual],predicted=LABELS[predicted],n=int(np.sum((y[pool]==actual)&(z[pool]==predicted)))))
                    if m in ("M4","M5"):
                        yp[(m,t,mode,method)]=z.copy()
                    oof.extend(dict(feature_set=m,method=method,threshold=t,mode=mode,fold=int(fold[i]),Canonical_P_ID=groups[i],p_slot=rows[i]["p_slot"],D=rows[i]["D"],actual=LABELS[y[i]],predicted=LABELS[z[i]] if z[i]>=0 else "NOT_SCORED_UNCERTAIN") for i in range(len(y)))
        print("Classification",m,flush=True)
    write(out/"GROUP_CV_METRICS.csv",cls_metrics); write(out/"OUT_OF_FOLD_PREDICTIONS.csv",oof); write(out/"CONFUSION_MATRICES.csv",conf)
    # AP-only sensitivity avoids mixed-device latency interpretation.
    ap_sens=[]
    for t in TH:
        y=np.array([ap_oracle(r,t) for r in rows])
        z=np.zeros(len(y),dtype=int)
        for tr,te in splits: z[te]=clf("RF").fit(X[tr],y[tr]).predict(X[te])
        ap_sens.append(dict(threshold=t,scope="AP_ONLY",**classification(y,z,(0,1,2))))
    write(out/"AP_ONLY_STATE_SENSITIVITY.csv",ap_sens)
    reg_metrics=[]; intervals=[]; risks=[]; regout={}; bands=[]
    for m,ix in sets.items():
        x=X[:,ix]
        for area in AREAS:
            if area!="tiny" and m!="M5": continue
            y=np.array([100*float(r[area+"_map50_95"]) for r in rows])
            for method in REG if area=="tiny" else ("RF",):
                z=np.zeros(len(y)); lo=z.copy(); hi=z.copy()
                for j,(tr,te) in enumerate(splits,1):
                    q=calibrate(method,x[tr],y[tr],groups[tr])
                    z[te]=reg(method).fit(x[tr],y[tr]).predict(x[te])
                    lo[te]=np.maximum(0,z[te]-q); hi[te]=np.minimum(100,z[te]+q)
                    reg_metrics.append(dict(feature_set=m,area=area,method=method,fold=j,calibration_group_max_residual_pp=q,**regression(y[te],z[te],lo[te],hi[te])))
                groupcov=float(np.mean([np.all((lo[groups==g]<=y[groups==g])&(hi[groups==g]>=y[groups==g])) for g in np.unique(groups)]))
                reg_metrics.append(dict(feature_set=m,area=area,method=method,fold="OOF",group_interval_coverage=groupcov,**regression(y,z,lo,hi)))
                if area=="tiny":
                    for threshold in (.1,1):
                        risks.append(dict(feature_set=m,method=method,threshold_pct=threshold,**risk(y,z,threshold)))
                    for k in range(7):
                        a=np.digitize(y,BANDS)==k
                        if a.any(): bands.append(dict(feature_set=m,method=method,actual_band="L"+str(k),**regression(y[a],z[a],lo[a],hi[a])))
                regout[(m,area,method)]=(y,z,lo,hi)
                intervals.extend(dict(feature_set=m,area=area,method=method,fold=int(fold[i]),Canonical_P_ID=groups[i],p_slot=r["p_slot"],D=r["D"],actual_AP_pct=y[i],predicted_AP_pct=z[i],lower90_pct=lo[i],upper90_pct=hi[i],actual_band="L"+str(np.digitize(y[i],BANDS)),predicted_band="L"+str(np.digitize(z[i],BANDS))) for i,r in enumerate(rows))
        print("Regression",m,flush=True)
    write(out/"AP_REGRESSION_METRICS.csv",reg_metrics); write(out/"AP_PREDICTION_INTERVALS.csv",intervals); write(out/"NEAR_ZERO_PREDICTION_RESULTS.csv",risks); write(out/"AP_BAND_ERRORS.csv",bands)
    stat=[]
    for m in sets:
        for c in cls_metrics:
            if c["feature_set"]==m and c["fold"]=="OOF": stat.append(dict(kind="classification",**c))
        for c in reg_metrics:
            if c["feature_set"]==m and c["fold"]=="OOF": stat.append(dict(kind="regression",**c))
        for c in risks:
            if c["feature_set"]==m: stat.append(dict(kind="near_zero",**c))
    write(out/"STATIC_GAP_PREDICTIVE_VALUE.csv",stat)
    # Primary three-state RF; predictions do not authorize deployment.
    state_rows=[]; pgap=[]
    for t in TH:
        pred=yp[("M5",t,"three_state","RF")]
        for g in np.unique(groups):
            idx=np.flatnonzero(groups==g); r=rows[idx[0]]
            for scope in ("20D","4D"):
                k=idx if scope=="20D" else np.array([i for i in idx if rows[i]["D"] in {"D04","D09","D11","D19"}])
                state_rows.append(dict(threshold=t,scope=scope,Canonical_P_ID=g,p_slot=r["p_slot"],phase=r["phase"],actual=pstate(labels[t][k].tolist()),predicted=pstate(pred[k].tolist())))
    write(out/"P_LEVEL_OOF.csv",state_rows)
    for t in TH:
        for scope in ("20D","4D"):
            sub=[r for r in state_rows if r["threshold"]==t and r["scope"]==scope]
            for a in ("COVERED","GAP","UNCERTAIN"):
                for b in ("COVERED","GAP","UNCERTAIN"):
                    pgap.append(dict(threshold=t,scope=scope,actual=a,predicted=b,n=sum(r["actual"]==a and r["predicted"]==b for r in sub)))
    write(out/"P_LEVEL_OOF_CONFUSION.csv",pgap)
    uniform=[dict(threshold=t,scope=s,P_count=sum(r["threshold"]==t and r["scope"]==s and r["phase"]=="R1" for r in state_rows),**{a:sum(r["threshold"]==t and r["scope"]==s and r["phase"]=="R1" and r["actual"]==a for r in state_rows) for a in ("COVERED","GAP","UNCERTAIN")}) for t in TH for s in ("20D","4D")]
    write(out/"UNIFORM_BDD_MEASURED.csv",uniform)
    # Full-data models frozen before new configurations are selected.
    final_cls={t:clf("RF").fit(X,labels[t]) for t in TH}
    tree=clf("Tree").fit(X,labels[10])
    tree_pred=tree.predict(X)
    yt=np.array([100*float(r["tiny_map50_95"]) for r in rows])
    final_reg=reg("RF").fit(X,yt)
    q=calibrate("RF",X,yt,groups)
    bundle={"feature_names":names,"P_leaves":leaves,"D_leaves":dleaves,"numeric_names":attrs,
        "classifiers":final_cls,"tree":tree,"tiny_regressor":final_reg,"interval_radius_pp":q,"thresholds":TH,"version":sklearn_version}
    joblib.dump(bundle,out/"FROZEN_MODEL.joblib",compress=3)
    model_sha=sha(out/"FROZEN_MODEL.joblib")
    rules=[]; countrows=[]
    paths=leaf_paths(tree,names)
    dnames=sorted(D)
    indexed={n:i for i,n in enumerate(names)}
    training_leaves=tree.apply(X)
    leaf_ids={i:"R"+str(i) for i,_ in paths}
    # Full enumeration in chunks, with each FM_P once and all 20 frozen D.
    fs=[tuple(c) for c in catalog["catalog"]]; pred_by_p=[]; picked=[]
    counts=Counter(); rule_count=Counter(); rule_union=set(); rule_ps={i:set() for i,_ in paths}
    known=set(groups)
    for start_i in range(0,len(fs),512):
        chunk=fs[start_i:start_i+512]
        xx=np.array([design(f,cfg(D[d]["d_features"]),leaves,dleaves,attrs) for f in chunk for d in dnames],dtype=np.float32)
        zz=final_reg.predict(xx).reshape(-1,20)
        states={t:final_cls[t].predict(xx).reshape(-1,20) for t in TH}
        lid=tree.apply(xx).reshape(-1,20); trstate=tree.predict(xx).reshape(-1,20)
        for i,f in enumerate(chunk):
            g=pid(f); r=dict(Canonical_P_ID=g,p_features="|".join(f),historically_in_BASE=int(g in known),static_covered=int(set(f)<=COVERED))
            for j,d in enumerate(dnames):
                v=float(zz[i,j]); r.update({f"{d}_tiny_pct":round(v,6),f"{d}_lower90_pct":round(max(0,v-q),6),f"{d}_upper90_pct":round(min(100,v+q),6),f"{d}_state10":LABELS[states[10][i,j]],f"{d}_rule":leaf_ids[lid[i,j]]})
                rule_count[(int(lid[i,j]),d)]+=1
                rule_ps[int(lid[i,j])].add(g)
                if trstate[i,j]==0: rule_union.add(g)
            for scope,idx in [("20D",list(range(20))),("4D",[dnames.index(d) for d in ("D04","D09","D11","D19")])]:
                best=max(idx,key=lambda j:zz[i,j]); v=float(zz[i,best])
                r.update({f"{scope}_best_D":dnames[best],f"{scope}_best_tiny_pct":round(v,6),f"{scope}_band":"L"+str(np.digitize(v,BANDS)),f"{scope}_shortfall_pp":round(max(0,10-v),6)})
                for t in TH:
                    s=pstate(states[t][i,idx].tolist()); r[f"{scope}_predicted_{t}"]=s
                    counts[(scope,t,s)]+=1
                counts[(scope,"band",r[f"{scope}_band"])]+=1
            r["deployment_decision"]="ABSTAIN_UNMEASURED" if g not in known else "REFER_TO_MEASURED_ORACLE"
            pred_by_p.append(r)
    for i,terms in paths:
        mask=training_leaves==i; label=LABELS[tree.predict(X[mask][:1])[0]]
        rules.append(dict(rule_id=leaf_ids[i],predicted_state=label,query=json.dumps(terms),predicate=" AND ".join(f"{k} {op} {v:g}" for k,op,v in terms) or "TRUE",
            measured_cells=int(mask.sum()),measured_P=len(set(groups[mask])),actual_FAIL=int(np.sum(labels[10][mask]==0)),actual_PASS=int(np.sum(labels[10][mask]==1)),actual_UNCERTAIN=int(np.sum(labels[10][mask]==2)),logical_P_union=len(rule_ps[i]),logical_PD_pairs=sum(rule_count[i,d] for d in dnames),scope="FITTED_FULL_DATA_DESCRIPTIVE_NOT_HELDOUT_RULE_ACCURACY"))
        for d in dnames: countrows.append(dict(rule_id=leaf_ids[i],D=d,valid_P_count=rule_count[i,d],scope="BDD_ENUMERATED_QUERY_NOT_MEASURED_GAP"))
    write(out/"FAILURE_RULES.csv",rules); write(out/"UVL_RULE_COUNTS.csv",countrows)
    overlap=[]
    failids=[int(r["rule_id"][1:]) for r in rules if r["predicted_state"]=="FAIL"]
    for i in failids:
        for j in failids:
            if i<=j: overlap.append(dict(rule_a=leaf_ids[i],rule_b=leaf_ids[j],P_overlap=len(rule_ps[i]&rule_ps[j])))
    if overlap: write(out/"UVL_RULE_OVERLAPS.csv",overlap)
    write(out/"FULL_FMP_PREDICTIONS.csv",pred_by_p)
    write(out/"PREDICTED_REGION_COUNTS.csv",[dict(scope=s,threshold=t,region=k,P_count=n) for (s,t,k),n in counts.items()])
    dump(out/"prediction_summary.json",dict(status="CPU_PREDICTIONS_COMPLETE",base_cells=len(rows),P_groups=len(set(groups)),D=len(D),legal_P=len(fs),predicted_PD=len(fs)*20,policy="RF M5 fixed before outcome; candidate only",static_covered=sum(set(f)<=COVERED for f in fs),fail_rule_P_union=len(rule_union),interval_radius_pp=q,model_sha256=model_sha,source_matrix_sha256=sha(BASE/"verified_measured_matrix.csv"),uvl_sha256=sha(W2/"fm_p.uvl"),source_code_sha256=sha(Path(__file__)),sklearn=sklearn_version,seed=SEED,cpu_wall_seconds=time.monotonic()-start))
    print("Complete",out,flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
