"""Trace frozen random-forest leaf support without refitting the model."""
import argparse,csv,hashlib,sys,json
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import joblib

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from predict import BASE,read,write,sha,cfg,design
CPU=ROOT/"datasets/local_runs/uav_08_failure_prediction/final_prediction_20261206"
VAL=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
OUT=ROOT/"main/reports/results/uav_08_failure_prediction/final_paper_figures_20261206"
def main(out):
    b=joblib.load(CPU/"FROZEN_MODEL.joblib")
    spec=json.loads((CPU/"prediction_summary.json").read_text())
    assert sha(CPU/"FROZEN_MODEL.joblib")==spec["model_sha256"]
    model=b["tiny_regressor"]; assert model.n_estimators==100
    rows=read(BASE/"verified_measured_matrix.csv")
    x=np.array([design(cfg(r["p_features"]),cfg(r["d_features"]),b["P_leaves"],b["D_leaves"],b["numeric_names"]) for r in rows],dtype=np.float32)
    y=np.array([100*float(r["tiny_map50_95"]) for r in rows])
    assert len(rows)==4000
    actual=[r for r in read(VAL/"INDEPENDENT_PREDICTION_VALIDATION.csv") if r["validation_P"] in {"U04","U05","U06"}]
    ps={r["p_slot"]:cfg(r["p_features"]) for r in rows};by={(r["p_slot"],r["D"]):r for r in rows}
    support=[]; neighbors=[];co=[]
    training_leaves=model.apply(x)
    for r in actual:
        f=cfg(r["p_features"]);fset=set(f)
        q=np.array([design(f,cfg(r["d_features"]),b["P_leaves"],b["D_leaves"],b["numeric_names"])],dtype=np.float32)
        z=float(model.predict(q)[0]);assert abs(z-float(r["prediction_tiny_pct"]))<1e-6
        leaves=model.apply(q)[0];weights=np.zeros(len(rows),dtype=float)
        for j,boot in enumerate(model.estimators_samples_):
            same=boot[training_leaves[boot,j]==leaves[j]]
            counts=np.bincount(same,minlength=len(rows))
            weights+=counts/(len(same)*model.n_estimators)
        assert abs(weights.sum()-1)<1e-8 and abs(float(weights@y)-z)<1e-6
        idx=np.flatnonzero(weights>0)
        byp=defaultdict(list)
        for i in idx:byp[rows[i]["p_slot"]].append(i)
        for p,ii in byp.items():
            w=float(sum(weights[ii]));vv=float(weights[ii]@y[ii]/w)
            support.append(dict(cell=r["cell_id"],validation_P=r["validation_P"],D=r["D"],historical_P=p,historical_features="|".join(ps[p]),weight=w,weighted_support_tiny_pct=vv,contribution_pp=w*vv,training_rows=len(ii),same_D_weight=float(sum(weights[i] for i in ii if rows[i]["D"]==r["D"])),shared_target_leaves=len(fset&set(ps[p])),extra_leaves=len(set(ps[p])-fset),missing_leaves=len(fset-set(ps[p])),measured_target_tiny_pct=r["tiny_map50_95_pct"],frozen_prediction_pct=z))
        for p,fs in ps.items():
            diff=len(set(fs)^fset)
            neighbors.append(dict(validation_P=r["validation_P"],D=r["D"],historical_P=p,historical_features="|".join(fs),symmetric_leaf_distance=diff,target_subset=fset<=set(fs),active_leaf_count=len(set(fs)-{"Normal"}),tiny_AP_pct=100*float(by[p,r["D"]]["tiny_map50_95"]),target_active_leaf_count=len(fset-{"Normal"})))
        if r["D"]=="D04":
            for n in range(1,len(f)+1):
                for subset in combinations(f,n):
                    pp=[p for p,fs in ps.items() if set(subset)<=set(fs)]
                    co.append(dict(validation_P=r["validation_P"],leaves="|".join(subset),n_leaves=n,matching_historical_P=len(pp),matching_same_exact_P=sum(set(ps[p])==set(subset) for p in pp),same_active_leaf_count=sum(len(set(ps[p])-{"Normal"})==len(fset-{"Normal"}) for p in pp),median_D04_tiny_pct=float(np.median([100*float(by[p,"D04"]["tiny_map50_95"]) for p in pp])) if pp else "",median_D19_tiny_pct=float(np.median([100*float(by[p,"D19"]["tiny_map50_95"]) for p in pp])) if pp else ""))
    write(out/"prediction_training_support.csv",sorted(support,key=lambda r:(r["cell"],-r["weight"])))
    write(out/"prediction_neighborhood.csv",sorted(neighbors,key=lambda r:(r["validation_P"],r["D"],r["symmetric_leaf_distance"],r["historical_P"])))
    write(out/"prediction_feature_support.csv",co)
    print("Frozen RF support verified:",len(actual),"cells",len(support),"P-support records")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);main(p.parse_args().out)
