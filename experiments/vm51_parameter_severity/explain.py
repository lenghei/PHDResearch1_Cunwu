"""Reproduce existing exact tree fits and export interpretable held-P leaf rules."""
import argparse
from models import *
def main(out):
    rows=[r for r in read(out/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"];p=np.array([r["P"] for r in rows]);d=np.array([r["D"] for r in rows])
    fmap={r["p_slot"]:int(r["fold"]) for r in read(FOLD)};fold=np.array([fmap[x] for x in p]);record={(r["model"],int(r["threshold"]),r["oracle"],r["P"],r["D"]):r["predicted"] for r in read(out/"MODEL_OOF_CLASSIFICATIONS.csv") if r["estimator"]=="Tree"}
    result=[];designs=design(rows,read(out/"P_SEVERITY_DICTIONARY.csv"))
    for which,(X,names) in designs.items():
        for k in sorted(set(fold)):
            train=np.flatnonzero(fold!=k);test=np.flatnonzero(fold==k)
            for t in TT:
                for scope in ("AP","JOINT"):
                    y=np.array([r[f"{scope}_{t}"] for r in rows]);model=DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,class_weight="balanced",random_state=SEED+int(k))
                    model.fit(X[train],y[train]);pred=model.predict(X[test]);assert all(v==record[which,t,scope,p[i],d[i]] for i,v in zip(test,pred))
                    a=model.apply(X[train]);b=model.apply(X[test]);tree=model.tree_
                    def visit(node,path):
                        l=tree.children_left[node];r=tree.children_right[node]
                        if l==r:
                            tr=train[a==node];te=test[b==node];state=model.predict(X[tr[:1]])[0]
                            ans=dict(model=which,fold=int(k),threshold=t,oracle=scope,rule_id=f"{which}_F{k}_{scope}{t}_LEAF{node}",predicate=" AND ".join(path) or "TRUE",predicted_state=state,train_cells=len(tr),train_P=len(set(p[tr])),test_cells=len(te),test_P=len(set(p[te])),held_P_accuracy=float(np.mean(y[te]==state)) if len(te) else "",held_PASS=int(sum(y[te]=="PASS")),held_FAIL=int(sum(y[te]=="FAIL")),held_UNCERTAIN=int(sum(y[te]=="UNCERTAIN")),false_PASS=int(sum(y[te]=="FAIL")) if state=="PASS" else 0,scope="Exact original fold tree, reverified OOF labels; no global rule deployment or physical cause")
                            result.append(ans);return
                        feat=names[tree.feature[node]];thr=tree.threshold[node];visit(l,path+[f"{feat} <= {thr:.8g}"]);visit(r,path+[f"{feat} > {thr:.8g}"])
                    visit(0,[])
    save(out/"MODEL_TREE_RULES.csv",result);print("Exported cross-validated tree leaves",len(result))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
