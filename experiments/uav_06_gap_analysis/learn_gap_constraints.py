"""Explainable Gap prediction with P-group holdout and frozen classifier settings."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

THRESHOLDS = [3, 5, 7, 10]
SEED = 20261204

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def leaves(row):
    return {f"P:{v}" for v in row["p_features"].split("|") if v} | {f"D:{v}" for v in row["d_features"].split("|") if v}

def scores(y,pred):
    tp=int(((y==1)&(pred==1)).sum())
    fn=int(((y==1)&(pred==0)).sum())
    fp=int(((y==0)&(pred==1)).sum())
    tn=int(((y==0)&(pred==0)).sum())
    ratio=lambda a,b: a/b if b else None
    recall=ratio(tp,tp+fn)
    specificity=ratio(tn,tn+fp)
    ba=(recall+specificity)/2 if recall is not None and specificity is not None else None
    return dict(known_cells=len(y),actual_PASS=tp+fn,actual_FAIL=tn+fp,predicted_PASS=tp+fp,
                true_PASS=tp,false_PASS=fp,false_FAIL=fn,true_FAIL=tn,accuracy=ratio(tp+tn,len(y)),
                balanced_accuracy=ba,PASS_precision=ratio(tp,tp+fp),PASS_recall=recall,
                FAIL_recall=specificity,false_PASS_rate=ratio(fp,fp+tn))

def tree_paths(model,names):
    t=model.tree_
    result={}
    def walk(node,terms):
        if t.children_left[node]==t.children_right[node]:
            result[node]=terms
            return
        f=names[t.feature[node]]
        walk(t.children_left[node],terms+[(f,False)])
        walk(t.children_right[node],terms+[(f,True)])
    walk(0,[])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scope",choices=["common19","full20"],default="common19")
    a=p.parse_args()
    rows=read(a.matrix)
    if a.scope=="common19":
        rows=[r for r in rows if r["D"]!="D11"]
    else:
        if len(rows)!=4000 or len({r["pair_id"] for r in rows})!=4000:
            raise ValueError("Full20 requires all 4000 admitted cells.")
    if not rows or len(rows)!=len({r["pair_id"] for r in rows}):
        raise ValueError("Empty or duplicate data")
    P=sorted({r["p_slot"] for r in rows})
    if len(P)!=200:
        raise ValueError("Expected 200 P groups")
    index={v:i for i,v in enumerate(P)}
    groups=np.array([index[r["p_slot"]] for r in rows])
    feature_names=sorted(set().union(*(leaves(r) for r in rows)))
    if any(not r["d_features"] for r in rows):
        raise ValueError("Missing detector UVL leaves")
    X=np.array([[int(n in leaves(r)) for n in feature_names] for r in rows],dtype=np.uint8)
    Y={t:np.array([1 if r[f"decision_tiny{t}"]=="PASS" else 0 if r[f"decision_tiny{t}"]=="FAIL" else -1 for r in rows]) for t in THRESHOLDS}
    strata=[]
    for i in range(len(P)):
        strata.append(max([t for t in THRESHOLDS if (Y[t][groups==i]==1).any()] or [0]))
    strat_counts={str(v):strata.count(v) for v in set(strata)}
    if min(strat_counts.values())<3:
        raise ValueError("Three-fold P stratification has insufficient groups.")
    splits=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED).split(np.zeros(len(P)),strata))
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    predrows=[]; metricrows=[]; rules=[]; fold_rows=[]
    for fold,(trainP,testP) in enumerate(splits,1):
        assert not set(trainP)&set(testP)
        fold_rows.extend(dict(p_slot=P[i],fold=fold,has_pass_band=strata[i]) for i in testP)
    for threshold in THRESHOLDS:
        y=Y[threshold]
        pooled={name:[[],[]] for name in ("AlwaysFail","DecisionTree","RandomForest")}
        for fold,(trainP,testP) in enumerate(splits,1):
            train=np.where(np.isin(groups,trainP)&(y>=0))[0]
            test=np.where(np.isin(groups,testP)&(y>=0))[0]
            unknown=int((np.isin(groups,testP)&(y<0)).sum())
            if len(set(y[train]))!=2:
                raise ValueError("Training fold has no class diversity")
            tree=DecisionTreeClassifier(max_depth=4,min_samples_leaf=20,class_weight="balanced",random_state=SEED)
            forest=RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=10,class_weight="balanced_subsample",n_jobs=1,random_state=SEED)
            for name,model in [("AlwaysFail",None),("DecisionTree",tree),("RandomForest",forest)]:
                if model is None:
                    z=np.zeros(len(test),dtype=int)
                else:
                    model.fit(X[train],y[train])
                    z=model.predict(X[test])
                metricrows.append(dict(threshold=threshold,fold=fold,model=name,train_P=len(trainP),test_P=len(testP),unknown_test=unknown,**scores(y[test],z)))
                pooled[name][0].extend(y[test].tolist()); pooled[name][1].extend(z.tolist())
                for i,yp in zip(test,z):
                    row=rows[i]
                    predrows.append(dict(threshold=threshold,fold=fold,model=name,p_slot=row["p_slot"],D=row["D"],pair_id=row["pair_id"],actual="PASS" if y[i] else "FAIL",predicted="PASS" if yp else "FAIL"))
            (out/f"tree_tau{threshold}_fold{fold}.txt").write_text(export_text(tree,feature_names=feature_names),encoding="utf-8")
            test_leaf=tree.apply(X[test])
            train_leaf=tree.apply(X[train])
            for node,terms in tree_paths(tree,feature_names).items():
                u=train[train_leaf==node]; v=test[test_leaf==node]
                decision=int(tree.predict(X[u[:1]])[0])
                expression=" & ".join(("" if active else "!")+f for f,active in terms)
                rules.append(dict(threshold=threshold,fold=fold,node=node,antecedent=expression,prediction="PASS" if decision else "FAIL",
                    train_cells=len(u),train_P=len(set(groups[u])),train_PASS=int(y[u].sum()),test_cells=len(v),test_P=len(set(groups[v])),
                    test_PASS=int(y[v].sum()),test_FAIL=int((y[v]==0).sum()),deployment_status="CANDIDATE_ONLY"))
        for name,(y0,z0) in pooled.items():
            metricrows.append(dict(threshold=threshold,fold="POOLED",model=name,train_P="",test_P=len(P),unknown_test=int((y<0).sum()),**scores(np.array(y0),np.array(z0))))
        print("threshold",threshold,[(r["model"],round(r["balanced_accuracy"],3),r["false_PASS"],r["true_PASS"]) for r in metricrows if r["threshold"]==threshold and r["fold"]=="POOLED"],flush=True)
    write(out/"group_folds.csv",fold_rows)
    write(out/"group_heldout_metrics.csv",metricrows)
    write(out/"heldout_predictions.csv",predrows)
    write(out/"tree_leaf_rules.csv",rules)
    spec=dict(scope="RETROSPECTIVE_P_GROUP_CV_NOT_INDEPENDENT_IMAGES",measurement_scope=a.scope,
              measured_cells=len(rows),P_groups=len(P),matrix=str(a.matrix.resolve()),matrix_sha256=sha(a.matrix),
              seed=SEED,features=feature_names,stratification_counts=strat_counts,
              sklearn=sklearn_version,uncertain_policy="Excluded from binary fitting and scoring, counted explicitly",
              decision_tree={"max_depth":4,"min_samples_leaf":20,"class_weight":"balanced"},
              random_forest={"n_estimators":100,"max_depth":8,"min_samples_leaf":10,"class_weight":"balanced_subsample","n_jobs":1},
              rule_policy="No deployment admission or empirical full-space counting from these retrospective folds.")
    (out/"protocol.json").write_text(json.dumps(spec,indent=2),encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file()),encoding="utf-8")

if __name__=="__main__":
    main()
