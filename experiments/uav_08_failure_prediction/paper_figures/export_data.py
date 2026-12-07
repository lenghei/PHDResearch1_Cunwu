"""Export only compact, verified public evidence; no predictions or image data."""
import argparse
from pathlib import Path
import hashlib,json
import pandas as pd
from parameter_labels import label

ROOT=Path(__file__).resolve().parents[4]
RUNS=ROOT/"datasets/local_runs"
BASE=RUNS/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
VAL=RUNS/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
CPU=RUNS/"uav_08_failure_prediction/final_prediction_20261206"
OUT=ROOT/"main/reports/results/uav_08_failure_prediction/final_paper_figures_20261206"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def checked(folder,name):
    hashes={n.strip():h for h,n in (s.split(maxsplit=1) for s in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    p=folder/name
    assert sha(p)==hashes[name],name
    return p
def main(out):
    provenance={}
    def load(folder,name):
        p=checked(folder,name);provenance[name]={"run_id":folder.name,"file":name,"sha256":sha(p)}
        return pd.read_csv(p)
    x=load(BASE,"verified_measured_matrix.csv")
    assert len(x)==4000 and x.groupby("p_slot").D.nunique().eq(20).all() and x.images.eq(1610).all()
    areas=["all","tiny","small","medium","large"]
    q=x[["p_slot","p_id","p_features","p_source","phase","D","model","train_px","infer_px","precision","strategy","postprocessing","preprocessing","tta","d_features","checkpoint_sha256","images","hardware_label","latency_cache","latency_ms","latency_ci_low_ms","latency_ci_high_ms","source_run","source_receipt_sha256","predictions_sha256","ground_truth_sha256","p_recipe_sha256",*[f"decision_tiny{t}" for t in (3,5,7,10)]]].copy()
    for a in areas:q[a+"_ap_pct"]=100*x[a+"_map50_95"]
    q["tiny_ci_low_pct"]=100*x.tiny_ci_low;q["tiny_ci_high_pct"]=100*x.tiny_ci_high
    q["degradation_count"]=q.p_features.str.split("|").map(lambda f:len(set(f)-{"Normal"}))
    q["numeric_recipe_json"]=x.numeric_recipe_json
    q["p_parameters"]=x.numeric_recipe_json.map(label)
    q.to_csv(out/"base_4000_summary.csv",index=False)
    q.nlargest(20,"tiny_ap_pct").to_csv(out/"tiny_top20.csv",index=False)
    d=q.drop_duplicates("D")[["D","model","train_px","infer_px","precision","strategy","postprocessing","preprocessing","tta","checkpoint_sha256","d_features"]]
    d.to_csv(out/"detectors_20.csv",index=False)
    f=load(BASE,"matched_D_summary.csv"); f.to_csv(out/"matched_detector_effects.csv",index=False)
    match=load(BASE,"matched_D_contrasts.csv");match[["contrast","P","features","D_from","D_to",*[f"delta_{a}_pp" for a in areas]]].to_csv(out/"matched_detector_pairs.csv",index=False)
    z=load(VAL,"INDEPENDENT_PREDICTION_VALIDATION.csv")
    assert len(z)==16
    fields=["cell_id","validation_P","p_features","D","model","infer_px","checkpoint_sha256","model_sha256","images","prediction_tiny_pct","prediction_lower90_pct","prediction_upper90_pct","prediction_state10","prediction_band","tiny_map50_95_pct","actual_tiny_low_pct","actual_tiny_high_pct","actual_tiny_band","actual_AP_only_state10","actual_device_joint_state10","error_pp","interval_contains","predictions_sha256","receipt_sha256"]
    m=load(CPU,"FROZEN_UNSEEN_P_MANIFEST.csv")[["validation_P","numeric_recipe_json"]]
    v=z[fields].merge(m,on="validation_P",validate="many_to_one")
    v["p_parameters"]=v.numeric_recipe_json.map(label)
    v.to_csv(out/"unseen_prediction_validation.csv",index=False)
    a=load(VAL,"GUIDED_AUGMENTATION_VALIDATION.csv")
    assert len(a)==2
    col=["validation_P","features","recommendation","control_cell","guided_cell","bootstrap_indices_sha256","state_before","state_after","latency_before_ms","latency_after_ms",*[f"{s}_{k}" for s in areas for k in ("before_pct","after_pct","delta_pp","ci_low_pp","ci_high_pp")]]
    a[col].to_csv(out/"guided_augmentation.csv",index=False)
    load(VAL,"THRESHOLD_SENSITIVITY_SUMMARY.csv").to_csv(out/"threshold_sensitivity.csv",index=False)
    load(VAL,"GUIDED_AUGMENTATION_THRESHOLD_TRANSITIONS.csv").to_csv(out/"augmentation_threshold_transitions.csv",index=False)
    (out/"manifest.json").write_text(json.dumps(dict(schema=1,scope="Limited Test-dev benchmark; same images, held P configurations only",images_per_cell=1610,source_runs=[BASE.name,VAL.name],source_sha256=provenance,units={"AP":"percent","delta":"percentage points"},primary_threshold_pct=10,sensitivity_pct=[3,5,7],latency="Recorded hardware/cache-specific; no fixed-hardware claim",files={p.name:{"sha256":sha(p),"size":p.stat().st_size} for p in sorted(out.glob("*.csv"))}),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);main(a.out)

