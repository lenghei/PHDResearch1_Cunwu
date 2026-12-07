"""Freeze secondary D04 predictions from primary-only training before scored supplements exist."""
import argparse,datetime,json,hashlib,joblib
from models import *
from pathlib import Path
def main(out):
    assert not list((out/"supplemental_execution"/"pairs").glob("*/COMPLETE.json")), "Already scored: do not call prospective"
    base=[r for r in read(out/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"];spec=read(out/"supplemental_freeze"/"FROZEN_MATCHED_PLAN.csv")
    extra=[dict(P=r["validation_P"],D=r["D"],p_features=r["p_features"],d_features=r["d_features"],infer_px=r["infer_px"],train_px=r["train_px"]) for r in spec]
    dic=read(out/"P_SEVERITY_DICTIONARY.csv");models=design(base+extra,dic)
    fold={r["p_slot"]:int(r["fold"]) for r in read(FOLD)};p=np.array([r["P"] for r in base]);ds=np.array([r["D"] for r in base]);y=np.array([float(r["tiny_pct"]) for r in base]);ca=np.array([i for i,r in enumerate(base) if fold[r["P"]]==5]);fi=np.array([i for i,r in enumerate(base) if fold[r["P"]]!=5]);saved={};rr=[]
    for nm,(X,names) in models.items():
        for typ in ("Ridge","RF"):
            reg=make_pipeline(StandardScaler(),Ridge(alpha=10)) if typ=="Ridge" else RandomForestRegressor(n_estimators=80,min_samples_leaf=5,max_depth=12,random_state=SEED,n_jobs=3)
            reg.fit(X[fi],y[fi]);res=y[ca]-np.clip(reg.predict(X[ca]),0,100);q=qconformal([max(abs(res[p[ca]==g])) for g in sorted(set(p[ca]))]);pr=np.clip(reg.predict(X[len(base):]),0,100);e=res[ds[ca]=="D04"]
            for x,v in zip(extra,pr):
                r=dict(model=nm,estimator=typ,P=x["P"],D="D04",p_features=x["p_features"],predicted_tiny_pct=float(v),prediction_low90_pct=max(0,float(v)-q),prediction_high90_pct=min(100,float(v)+q),calibration_P=40,scope="Coverage-selected P, predictions frozen without outcome access; not random or independent images")
                for t in (1,3,5,7,10):r[f"prob_below_{t}"]=(sum(np.clip(v+e,0,100)<t)+.5)/(len(e)+1)
                rr.append(r)
            saved[nm+"/"+typ]=dict(model=reg,feature_names=names,group_radius=q)
    folder=out/"secondary_predictions";folder.mkdir(exist_ok=False)
    # Check again before publishing, then record if GPU had already completed inference (not outcome-read).
    complete=list((out/"supplemental_execution"/"pairs").glob("*/COMPLETE.json"))
    save(folder/"FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv",rr);joblib.dump(saved,folder/"MODEL_BUNDLE.joblib")
    (folder/"FREEZE_RECEIPT.json").write_text(json.dumps(dict(status="FROZEN_WITHOUT_READING_SUPPLEMENTAL_OUTCOMES",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_at_freeze=len(complete),primary_only=True,model_bundle_sha256=hashlib.sha256((folder/"MODEL_BUNDLE.joblib").read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256((folder/"FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv").read_bytes()).hexdigest(),scope="After GPU launch; before reading any new AP outcomes; not preregistered independent random validation"),indent=2))
    print("Frozen secondary predictions",len(rr),"scored at save",len(complete),flush=True)
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);main(q.parse_args().out)
