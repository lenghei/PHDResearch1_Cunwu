"""Validate saved CPU results without fitting or running a detector."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from predict import read,sha,verify,cfg,pid,BASE,TH,oracle,LABELS
import json
from guide import native_recipe,identity

def main(out):
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    base=read(BASE/"verified_measured_matrix.csv")
    check("complete base matrix",len(base)==len({(pid(cfg(r["p_features"])),r["D"]) for r in base})==4000)
    check("oracle arithmetic",all(LABELS[oracle(r,t)]==r[f"decision_tiny{t}"] for t in TH for r in base))
    check("recipe identity",all(identity(native_recipe(cfg(r["p_features"])))==r["p_recipe_sha256"] for r in base))
    folds=read(out/"GROUP_FOLDS.csv")
    check("canonical P disjoint folds",len(folds)==len({r["Canonical_P_ID"] for r in folds})==200 and Counter(r["fold"] for r in folds)=={str(i):40 for i in range(1,6)})
    oof=read(out/"OUT_OF_FOLD_PREDICTIONS.csv")
    check("complete OOF grid",len(oof)==5*4*2*3*4000)
    check("all rows in canonical fold",all(r["fold"]=={x["Canonical_P_ID"]:x["fold"] for x in folds}[r["Canonical_P_ID"]] for r in oof[:4000]))
    check("uncertain not treated as fail in binary",all(r["predicted"]=="NOT_SCORED_UNCERTAIN" for r in oof if r["mode"]=="binary" and r["actual"]=="UNCERTAIN"))
    metrics=read(out/"GROUP_CV_METRICS.csv")
    check("rare-class metrics preserved",any(r["threshold"]=="10" and r["fold"]!="OOF" and r["actual_PASS"]=="0" and not r["balanced_accuracy"] for r in metrics))
    full=read(out/"FULL_FMP_PREDICTIONS.csv")
    check("BDD prediction population",len(full)==len({r["Canonical_P_ID"] for r in full})==46368)
    counts=read(out/"PREDICTED_REGION_COUNTS.csv")
    check("full-space partitions",all(sum(int(r["P_count"]) for r in counts if r["scope"]==s and r["threshold"]==str(t))==46368 for t in TH for s in ("4D","20D")))
    frozen=read(out/"FROZEN_UNSEEN_P_MANIFEST.csv");cells=read(out/"FROZEN_PREDICTIONS.csv")
    observed={r["Canonical_P_ID"] for r in read(out/"HISTORICAL_EXPOSURE_CANDIDATES.csv")}
    check("unseen P exclusion",len(frozen)==8 and not observed & {r["Canonical_P_ID"] for r in frozen})
    check("bounded frozen grid",len(cells)==20 and Counter(r["experiment"] for r in cells)=={"A":16,"B":4})
    check("matched recommendation groups",len({r["validation_P"] for r in cells if r["experiment"]=="B"})==2)
    check("recipe frozen equality",all(identity(native_recipe(cfg(r["p_features"])))==r["recipe_sha256"] for r in frozen))
    check("weights unchanged",all(sha(Path(r["weight_path"]))==r["checkpoint_sha256"] for r in {r["weight_path"]:r for r in cells}.values()))
    spec=json.loads((out/"FROZEN_VALIDATION_PROTOCOL.json").read_text())
    check("frozen predictions hash",sha(out/"FROZEN_PREDICTIONS.csv")==spec["predictions_sha256"] and sha(out/"FROZEN_MODEL.joblib")==spec["model_sha256"])
    pre=json.loads((out/"GPU_CPU_PREFLIGHT.json").read_text())
    check("CPU-only preflight",pre["status"]=="CPU_PREFLIGHT_PASS" and not pre["gpu_executed"] and pre["ultralytics"]=="8.4.210" and len(pre["pixel_checks"])==24 and len(pre["model_health"])==5)
    check("no manufactured validation metrics",not any((out/name).exists() for name in ("FINAL_20_CELL_RESULTS.csv","INDEPENDENT_PREDICTION_VALIDATION.csv","GUIDED_AUGMENTATION_VALIDATION.csv")))
    (out/"CPU_TEST_RESULTS.json").write_text(json.dumps({"passed":len(checks),"checks":checks,"gpu_executed":False},indent=2))
    print(f"{len(checks)} checks passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
