"""Additional checks on the already-sealed UAV-08 validation only."""
import argparse,json,hashlib,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
OLD_FREEZE=OLD.parent/"final_prediction_20261206"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def main(out):
    all_checks=[];raw=0
    for row in read(OLD/"FINAL_20_CELL_RESULTS.csv"):
        p=OLD/"pairs"/row["cell_id"]
        r=load(p/"COMPLETE.json")
        assert sha(p/"COMPLETE.json")==row["receipt_sha256"] and r["images"]==1610 and r["status"]=="COMPLETE"
        for name,h in r["sha256"].items():
            assert (p/name).is_file() and sha(p/name)==h,name;raw+=1
        conf=load(p/"configuration.json")
        assert conf["pair"]["checkpoint_sha256"]==row["checkpoint_sha256"]
        all_checks.append(dict(cell=row["cell_id"],receipt_sha256=row["receipt_sha256"],images=1610,files_verified=len(r["sha256"]),status="VERIFIED"))
    assert len(all_checks)==20 and raw==160
    a=load(OLD/"final_acceptance.json");f=load(OLD_FREEZE/"FROZEN_VALIDATION_PROTOCOL.json")
    assert a["threshold_focus_pct"]==7 and a["reference_threshold_pct"]==10 and f["status"]=="FROZEN_NO_GPU_RESULTS"
    old_pred=read(OLD/"FROZEN_THRESHOLD_SENSITIVITY.csv");assert len(old_pred)==64
    bound=load(OLD/"authorization.json")["frozen_predictions_sha256"]
    assert all(x["frozen_predictions_sha256"]==bound for x in old_pred)
    assert sha(OLD_FREEZE/"FROZEN_PREDICTIONS.csv")==bound
    summary=load(OLD_FREEZE/"prediction_summary.json")
    actual=sha(ROOT/"main/experiments/uav_08_failure_prediction/predict.py")
    assert actual==summary["source_code_sha256"]
    with (out/"UAV08_RAW_VERIFICATION.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=all_checks[0]);w.writeheader();w.writerows(all_checks)
    (out/"UAV08_FOCUS_AND_FREEZE_AUDIT.json").write_text(json.dumps(dict(verified_cells=20,verified_files=160,frozen_model_sha256=summary["model_sha256"],frozen_prediction_sha256=bound,original_threshold=10,sensitivity_thresholds=[3,5,7],focus_threshold=7,focus_source="UAV08 final acceptance and recorded author focus; not substitution of primary threshold",prior_frozen_class_predictions_sha256=sha(OLD/"FROZEN_THRESHOLD_SENSITIVITY.csv"),source_code_verified=actual),indent=2))
    print("UAV08 raw and original frozen prediction receipts verified",raw)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
