"""Apply the previously frozen VM51 models to coverage-only followup P; no refitting."""
import argparse,hashlib,json,joblib
from datetime import datetime,timezone
from models import *
def main(out,parent):
    assert not (out/"supplemental_execution").exists()
    bundle=parent/"secondary_predictions/MODEL_BUNDLE.joblib";receipt=json.loads((parent/"secondary_predictions/FREEZE_RECEIPT.json").read_text())
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==receipt["model_bundle_sha256"]
    pack=joblib.load(bundle)
    b=[r for r in read(parent/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"]
    candidates=read(out/"supplemental_freeze/FROZEN_MATCHED_PLAN.csv")
    c=[dict(P=r["validation_P"],D=r["D"],p_features=r["p_features"],d_features=r["d_features"],infer_px=r["infer_px"],train_px=r["train_px"]) for r in candidates]
    features=design(b+c,read(parent/"P_SEVERITY_DICTIONARY.csv"));result=[]
    for key,q in pack.items():
        m,e=key.split("/");X,names=features[m];assert names==q["feature_names"];pred=np.clip(q["model"].predict(X[len(b):]),0,100);rad=q["group_radius"]
        for row,v in zip(c,pred):
            result.append(dict(model=m,estimator=e,P=row["P"],D=row["D"],p_features=row["p_features"],predicted_tiny_pct=float(v),prediction_low90_pct=max(0,float(v)-rad),prediction_high90_pct=min(100,float(v)+rad),source_model_bundle_sha256=receipt["model_bundle_sha256"],scope="Coverage-only P, frozen before followup GPU launch; same Test-dev images"))
    save(out/"FROZEN_FOLLOWUP_PREDICTIONS.csv",result)
    (out/"FOLLOWUP_PREDICTION_FREEZE.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),prediction_sha256=hashlib.sha256((out/"FROZEN_FOLLOWUP_PREDICTIONS.csv").read_bytes()).hexdigest(),source_model_bundle_sha256=receipt["model_bundle_sha256"],source_run=parent.name,refit=False),indent=2))
    print("Frozen predictions",len(result))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);a=p.parse_args();main(a.out,a.parent)
