"""Freeze sensitivity predictions before evaluating new configurations."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from predict import read,write,sha,cfg,design,LABELS
def main(frozen,execution):
    model=frozen/"FROZEN_MODEL.joblib"
    b=joblib.load(model)
    rows=[r for r in read(frozen/"FROZEN_PREDICTIONS.csv") if r["experiment"]=="A"]
    x=np.array([design(cfg(r["p_features"]),cfg(r["d_features"]),b["P_leaves"],b["D_leaves"],b["numeric_names"]) for r in rows],dtype=np.float32)
    output=[]
    for t in b["thresholds"]:
        z=b["classifiers"][t].predict(x)
        for r,y in zip(rows,z):
            if t==10:assert LABELS[y]==r["prediction_state10"]
            output.append(dict(cell_id=r["cell_id"],validation_P=r["validation_P"],D=r["D"],threshold_pct=t,predicted_state=LABELS[y],model_sha256=sha(model),frozen_predictions_sha256=sha(frozen/"FROZEN_PREDICTIONS.csv")))
    assert len(output)==64
    target=execution/"FROZEN_THRESHOLD_SENSITIVITY.csv"
    assert not target.exists() and not list((execution/"pairs").glob("*/COMPLETE.json"))
    write(target,output)
    print("Frozen 64 sensitivity state predictions",sha(target))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--execution",type=Path,required=True);a=p.parse_args();main(a.frozen,a.execution)
