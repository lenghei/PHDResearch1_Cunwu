"""Index accepted measurements and keep historical protocol variants separate."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

from predict import ROOT,RUNS,BASE,AREAS,TH,COVERED,read,write,dump,sha,verify,cfg,pid,oracle,LABELS

E5=RUNS/"uav_05_evaluation"
E7=RUNS/"uav_07_static_gap_targeted_retraining"
MERGE=E7/"epoch1_combined_20261206"
AN=MERGE/"analysis/20261206T063138821305Z"
PLAN=E7/"epoch1_diagnostic_20261205"
STATIC_C=E5/"uav_05_evaluation_testdev_static_cover_d4_20261128T134108_5fb303c5"
STATIC_G=E5/"static_gap_d04_execution_20261203T095053Z_040d30fb/acceptance_20261203T102934Z"
MODEL=ROOT/"main/code/models/model_library.csv"
SOURCES=ROOT/"datasets/research_archive"
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def number(x):
    try:return float(x)
    except (TypeError,ValueError):return None
def basic(row,group,source):
    f=cfg(row["p_features"])
    keys=("p_slot","p_id","D","d_id","d_features","model","model_id","checkpoint_sha256","train_px","infer_px","precision","strategy","postprocessing","preprocessing","tta","dataset_sha256","test_dev_members_sha256","p_recipe_sha256","render_seed","annotation_mode","ground_truth_sha256","predictions_sha256","bootstrap_indices_sha256","cache_manifest_sha256","hardware_label","latency_cache","measurement_protocol","source_run","source_pair","source_receipt_sha256","images","split")
    v=dict(dataset_group=group,Experiment_ID=row.get("source_run",source.parent.name),Canonical_P_ID=pid(f),P_features="|".join(f),**{k:row.get(k,"") for k in keys},source_file=str(source),source_file_sha256="")
    v.update({a+"_AP_pct":100*float(row[a+"_map50_95"]) for a in AREAS if row.get(a+"_map50_95") not in (None,"")})
    v.update(tiny_low_pct=100*float(row["tiny_ci_low"]),tiny_high_pct=100*float(row["tiny_ci_high"]),latency_ms=row["latency_ms"],latency_low_ms=row["latency_ci_low_ms"],latency_high_ms=row["latency_ci_high_ms"])
    for t in TH:v[f"state_{t}"]=LABELS[oracle(row,t)]
    return v
def key(v):
    # Recipe, seed, checkpoint, features, dataset, annotation and exact prediction identity.
    return tuple(v.get(k,"") for k in ("Canonical_P_ID","p_recipe_sha256","render_seed","d_features","checkpoint_sha256","dataset_sha256","test_dev_members_sha256","annotation_mode","ground_truth_sha256","predictions_sha256"))
def condition(text):
    aliases={"Gaussian_s5":"Gauss_s5","Gaussian_s15":"Gauss_s15","Gaussian_s30":"Gauss_s30","Motion_Haze":"Motion_k21|Haze_dense","Composite":"Motion_k21|Haze_dense"}
    f=cfg(aliases.get(text,text).replace(" + ","|"))
    f=tuple(sorted(aliases.get(x,x) for x in f))
    if f and not any(x=="Normal" or x=="LowLight" or x.startswith(("Overexposed_","Underexposed_")) for x in f):f=tuple(sorted((*f,"Normal")))
    return f
def main(out):
    verify(BASE); verify(MERGE)
    rows=read(BASE/"verified_measured_matrix.csv")
    catalog={x["weight_sha256"]:x for x in read(MODEL)}
    byD={r["D"]:r for r in rows}; byP={r["p_slot"]:r for r in rows}
    source=BASE/"verified_measured_matrix.csv"; digest=sha(source)
    index=[]; audit=[]; dup=[]; historical=[]; errors=[]
    raw_keys={}; base_pd={(pid(cfg(r["p_features"])),r["checkpoint_sha256"],r["d_features"]):r for r in rows}
    for r in rows:
        v=basic(r,"BASE_4000",source); v["source_file_sha256"]=digest;v["admission"]="PRIMARY_GROUP_CV";v["raw_evidence"]="PREVIOUSLY_SEALED_ACCEPTED_MATRIX"
        v["evaluation_environment"]="SEE_SOURCE_RECEIPT; MIXED_GPU/CACHE"
        info=catalog.get(v["checkpoint_sha256"],{})
        v.update(training_epoch=info.get("recorded_epochs","UNKNOWN"),training_seed=info.get("seed","UNKNOWN"),training_strategy="HISTORICAL_DEFAULT_OR_SOURCE_RECORD",initialization_sha256="UNKNOWN",training_record=info.get("training_record",""))
        index.append(v);raw_keys[key(v)]=v
    # Verify the original 505-cell study against individual sealed configurations and metrics.
    legacy=E5/"testdev_101p_5d"
    for folder in sorted((legacy/"pairs").iterdir()):
        if not folder.is_dir():continue
        try:
            receipt=load(folder/"COMPLETE.json"); config=load(folder/"configuration.json");pair=config["pair"]
            if receipt["status"]!="COMPLETE" or receipt["images"]!=1610:raise ValueError("not complete")
            for name in ("configuration.json","metrics.json","bootstrap.json"):
                if sha(folder/name)!=receipt["sha256"][name]:raise ValueError("sha mismatch "+name)
            for name in ("predictions.jsonl.gz","ground_truth.json","image_manifest.jsonl","bootstrap_indices.npy.gz"):
                if not (folder/name).is_file():raise ValueError("missing "+name)
            metrics=load(folder/"metrics.json")
            boot=load(folder/"bootstrap.json")
            timing=load(folder/"timing.json")
            area={a["size"]:a for a in metrics["per_area"]}
            ci=next(x["ci95"] for x in boot["metrics"] if x.get("size")=="tiny" and x.get("metric")=="map50_95")
            r=dict(pair,source_run=legacy.name,source_pair=folder.name,source_receipt_sha256=sha(folder/"COMPLETE.json"),
                predictions_sha256=receipt["sha256"]["predictions.jsonl.gz"],ground_truth_sha256=receipt["sha256"]["ground_truth.json"],
                bootstrap_indices_sha256=receipt["sha256"]["bootstrap_indices.npy.gz"],cache_manifest_sha256=config.get("cache_manifest_sha256"),
                hardware_label=config.get("gpu_uuid"),measurement_protocol=config["protocol"],latency_cache="PNG",
                tiny_ci_low=ci[0],tiny_ci_high=ci[1],latency_ms=timing["cached_pipeline_mean_ms"],latency_ci_low_ms=timing["cached_pipeline_mean_ci95_ms"][0],latency_ci_high_ms=timing["cached_pipeline_mean_ci95_ms"][1],
                D="legacy_"+pair["d_order"],model=pair["checkpoint"],model_id=pair["checkpoint"],**{a+"_map50_95":area[a]["map50_95"] for a in AREAS})
            v=basic(r,"HISTORICAL_TESTDEV",folder/"metrics.json");v["source_file_sha256"]=receipt["sha256"]["metrics.json"];v["raw_evidence"]="SEALED_RECEIPT_METRICS_CONFIG_BOOTSTRAP_REHASHED_RAW_PRESENT"
            v["evaluation_environment"]=json.dumps(config.get("runtime",{}),sort_keys=True)
            info=catalog.get(v["checkpoint_sha256"],{}); v.update(training_epoch=info.get("recorded_epochs","UNKNOWN"),training_seed=info.get("seed","UNKNOWN"),training_strategy="HISTORICAL_DEFAULT_OR_SOURCE_RECORD",initialization_sha256="UNKNOWN",training_record=info.get("training_record",""))
            old=raw_keys.get(key(v))
            if old:
                v["admission"]="EXACT_DUPLICATE_BASE";dup.append(dict(source=str(folder),Canonical_P_ID=v["Canonical_P_ID"],base_pair=old["source_pair"],reason="same P/recipe/seed/D/checkpoint/dataset/GT/predictions SHA"))
            else:
                match=base_pd.get((v["Canonical_P_ID"],v["checkpoint_sha256"],v["d_features"]))
                v["admission"]="OVERLAPPING_P_D_PROTOCOL_VARIANT" if match else "HISTORICAL_REFERENCE_NOT_MODEL_FITTING"
                if match:dup.append(dict(source=str(folder),Canonical_P_ID=v["Canonical_P_ID"],base_pair=match["source_pair"],reason="same logical P/D/checkpoint; retain as repeat or protocol variant, no extra learning sample"))
            index.append(v);historical.append(v)
        except Exception as e:errors.append(dict(source=str(folder),reason=str(e)))
    # Static dose and cover tables are sealed historical evidence, not extra training samples.
    static=[]
    for source,typ,features in [(STATIC_C/"static_testdev_d4_metrics.csv","COVERED_PROXY","P"),(STATIC_G/"static_gap_d04_metrics.csv","STATIC_GAP","features")]:
        for r in read(source):
            f=cfg(r[features])
            v=dict(dataset_group="HISTORICAL_TESTDEV",Experiment_ID=source.parent.name,Canonical_P_ID=pid(f),P_features="|".join(f),p_id=r["p_id"],D="D04",d_features=byD["D04"]["d_features"],model=byD["D04"]["model"],checkpoint_sha256=r.get("checkpoint_sha256",byD["D04"]["checkpoint_sha256"]),train_px=1280,infer_px=1280,precision="FP32",strategy="FullFrame",postprocessing="NMS",split="VisDrone2019-DET-test-dev",images=r["images"],source_file=str(source),source_file_sha256=sha(source),source_pair=r.get("source_pair",""),source_receipt_sha256=r.get("source_receipt_sha256",r.get("sealed_cell_sha256","")),admission="STATIC_SPECIALIZED_REFERENCE_NOT_MODEL_FITTING",raw_evidence=r.get("evidence",""))
            v.update({a+"_AP_pct":r[a+"_map50_95_pct"] for a in AREAS})
            v.update(tiny_low_pct=r["tiny_low_pct"],tiny_high_pct=r["tiny_high_pct"],latency_ms=r["latency_ms"],latency_low_ms=r["latency_low_ms"],latency_high_ms=r["latency_high_ms"])
            for t in TH:v[f"state_{t}"]=r[f"tiny_{t}_decision"]
            index.append(v);static.append(dict(static_group=typ,Canonical_P_ID=v["Canonical_P_ID"],features=v["P_features"],evidence=r.get("evidence"),**{f"state_{t}":v[f"state_{t}"] for t in TH},tiny_AP_pct=v["tiny_AP_pct"],latency_ms=v["latency_ms"],source=str(source)))
    write(out/"STATIC_SPECIALIZED_CELLS.csv",static)
    c=[]
    for t in TH:
        for scope in ("BASE_4000","STATIC_D04_SPECIALIZED"):
            sub=([dict(static_group="COVERED_PROXY" if set(cfg(r["p_features"]))<=COVERED else "STATIC_GAP",**{f"state_{t}":r[f"decision_tiny{t}"]}) for r in rows] if scope=="BASE_4000" else static)
            for grp in ("COVERED_PROXY","STATIC_GAP"):
                ss=[r for r in sub if r["static_group"]==grp]
                for status in ("PASS","FAIL","UNCERTAIN"):c.append(dict(threshold=t,scope=scope,static_group=grp,state=status,count=sum(r[f"state_{t}"]==status for r in ss),n=len(ss)))
    write(out/"STATIC_VS_EMPIRICAL_COUNTS.csv",c)
    # Preserve merged retraining cohort and original D references separately.
    manifests={r["P"]:r for r in read(PLAN/"P_MANIFEST.csv")}
    train={r["arm_id"]:r for r in read(PLAN/"TRAINING_MANIFEST.csv")}
    mergeprov={r["pair_id"]:r for r in read(MERGE/"MERGED_CELL_PROVENANCE.csv")}
    for r in read(AN/"EPOCH01_RESULTS_WITH_DEVICE.csv"):
        f=cfg(manifests[r["P"]]["features"]); a=train.get(r["arm_id"],{}); b=byD[r["D"]]; src=AN/"EPOCH01_RESULTS_WITH_DEVICE.csv"
        v=dict(dataset_group="RETRAINING_TESTDEV" if r["arm_id"] in train else "HISTORICAL_TESTDEV",Experiment_ID=MERGE.name,Canonical_P_ID=pid(f),P_features="|".join(f),p_slot=r["P"],D=r["D"],d_features=b["d_features"]+"|"+r["strategy"],model=b["model"],checkpoint_sha256=r["checkpoint_sha256"],train_px=1280,infer_px=1280,precision="FP32",strategy="FullFrame",postprocessing="NMS",split="VisDrone2019-DET-test-dev",images=r["images"],ground_truth_sha256=r["gt_sha256"],bootstrap_indices_sha256=r["boot_indices_sha256"],p_recipe_sha256=manifests[r["P"]]["recipe_sha256"],render_seed=manifests[r["P"]]["render_seed"],dataset_sha256=manifests[r["P"]]["dataset_sha256"],test_dev_members_sha256=manifests[r["P"]]["member_sha256"],source_file=str(src),source_file_sha256=sha(src),source_pair=r["source_path"],source_receipt_sha256=r["receipt_sha256"],training_epoch=a.get("epochs","ORIGINAL"),training_seed=r["seed"],training_strategy=r["strategy"],initialization_sha256=a.get("initialization_sha256","UNKNOWN"),evaluation_environment=r["evaluation_torch"],training_environment=r["training_ultralytics"],hardware_label=r["evaluation_device"],latency_cache=r["cache"],admission="MATCHED_INTERVENTION_ONLY",raw_evidence="MERGED_SHA_VERIFIED")
        v.update({x+"_AP_pct":r[x+"_map50_95_pct"] for x in AREAS});v.update({x:r[x] for x in ["tiny_ci_low_pct","tiny_ci_high_pct","latency_ms","latency_low_ms","latency_high_ms",*[f"state_{t}" for t in TH]]})
        v["tiny_low_pct"]=v.pop("tiny_ci_low_pct");v["tiny_high_pct"]=v.pop("tiny_ci_high_pct")
        if r["arm_id"] not in train and (v["Canonical_P_ID"],v["checkpoint_sha256"],b["d_features"]) in base_pd:
            v["admission"]="REUSED_BASELINE_REFERENCE";dup.append(dict(source=str(src),Canonical_P_ID=v["Canonical_P_ID"],base_pair=base_pd[(v["Canonical_P_ID"],v["checkpoint_sha256"],b["d_features"])]["source_pair"],reason="original baseline reused by retraining analysis"))
        index.append(v)
    # Discover older files without reading raw images, weights, cache or massive prediction arrays.
    inventory=[]; seen=set(); known_cfg=set(v["Canonical_P_ID"] for v in index); extra_rows=[]
    known_leaves=set(json.loads((out/"FMP_BDD_CATALOG.json").read_text())["leaf_features"])
    legal={tuple(c) for c in json.loads((out/"FMP_BDD_CATALOG.json").read_text())["catalog"]}
    skips={"pixel_cache","cache","runtime","images","labels","weights","node_modules",".git","__pycache__","figures","plots","train","val","test-dev","train2017","val2017","predictions","annotations","raw_cache"}
    candidates={"configuration_metrics.csv","matched_evaluation_metrics.csv","metrics.csv","pair_metrics.csv","static_testdev_d4_metrics.csv","static_gap_d04_metrics.csv","clean_testdev_metrics.csv","epoch10_comparison.csv","paired_metrics.csv","paired_comparisons.csv","metrics_by_class.csv","configuration_validation.csv","frozen_pairs.csv","P_MANIFEST.csv","degradations_200_slots.csv","protocol.json","study.json","evaluation_plan.json","run.json"}
    for base in (RUNS,SOURCES):
        for parent,dirs,files in os.walk(base):
            dirs[:]=[d for d in dirs if d not in skips and not d.startswith("cache_")]
            for name in files:
                if name not in candidates:continue
                path=Path(parent)/name
                if path.stat().st_size>30_000_000:continue
                if path in seen:continue
                seen.add(path)
                try:
                    if name.endswith(".csv"):
                        rr=read(path); cols=set(rr[0]) if rr else set()
                        splits={str(r.get("split",r.get("dataset",r.get("Dataset_Split",""))) ) for r in rr}
                        nums=Counter(str(r.get("images",r.get("image_count",r.get("n_images","")))) for r in rr)
                        exposure=0
                        for r in rr:
                            for k in ("p_features","features","condition","P","p_label","selected_leaves","degradation","p_config"):
                                if r.get(k):
                                    f=condition(r[k])
                                    if f in legal:
                                        exposure+=1
                                        if name not in {"configuration_validation.csv","frozen_pairs.csv","P_MANIFEST.csv","degradations_200_slots.csv"} and ("1610" in nums or "548" in nums or any("test" in s.lower() for s in splits)):known_cfg.add(pid(f))
                                        break
                        hint="TESTDEV" if any("test" in s.lower() for s in splits) or "1610" in nums else "VAL548" if "548" in nums else "UNKNOWN"
                        if name in ("configuration_metrics.csv","matched_evaluation_metrics.csv") and hint in ("TESTDEV","VAL548"):
                            cells={}
                            for r in rr:
                                if r.get("size","") not in AREAS:continue
                                f=condition(r.get("condition",r.get("p_features",""))); cell=r.get("cell_id",r.get("configuration_id",r.get("configuration",r.get("config_id","")))) or "|".join(str(r.get(k,"")) for k in ("architecture","detector","seed","arm","strategy","resolution","condition"))
                                if f not in legal or not cell:continue
                                v=cells.setdefault(cell,dict(dataset_group="EXPLORATORY_VAL" if hint=="VAL548" else "RETRAINING_TESTDEV",Experiment_ID=path.parent.name,Canonical_P_ID=pid(f),P_features="|".join(f),source_pair=cell,source_file=str(path),source_file_sha256=sha(path),images=r.get("image_count",r.get("images","")),split=hint,model=r.get("architecture",r.get("model",r.get("detector",""))),training_strategy=r.get("strategy",r.get("arm","")),training_seed=r.get("seed","UNKNOWN"),infer_px=r.get("infer_px",r.get("resolution",r.get("imgsz",""))),admission="HISTORICAL_METRIC_SOURCE_ONLY_NOT_LEARNING",raw_evidence="SOURCE_CSV; CHECKPOINT/RAW_PROTOCOL_AUDIT_REQUIRED"))
                                v[r["size"]+"_AP_pct"]=100*float(r["map50_95"]) if r.get("map50_95") not in (None,"") else ""
                            extra_rows.extend(cells.values())
                        inventory.append(dict(source=str(path),sha256=sha(path),rows=len(rr),split_hint=hint,matching_legal_P_rows=exposure,decision="SOURCE_INVENTORY_NOT_ADMITTED_UNLESS_INDEXED"))
                    else:
                        obj=load(path)
                        # JSON can document prior configuration exposure; never promote planned records to measured cells.
                        if not isinstance(obj,dict):continue
                        inventory.append(dict(source=str(path),sha256=sha(path),rows="",split_hint=str(obj.get("split",obj.get("dataset","")))[:120],matching_legal_P_rows="",decision="PROTOCOL_OR_RUN_METADATA"))
                except Exception as e: errors.append(dict(source=str(path),reason=str(e)))
    write(out/"HISTORICAL_SOURCE_INVENTORY.csv",inventory)
    write(out/"HISTORICAL_EXPOSURE_CANDIDATES.csv",[dict(Canonical_P_ID=x,scope="KNOWN_OR_POSSIBLE_PRIOR_EXPOSURE") for x in sorted(known_cfg)])
    # Original clean references plus other historical sources are indexed without implying protocol equivalence.
    refs=[]
    src=E5/"uav_05_evaluation_testdev_clean_checkpoint_reference_20261128T155552_eae4956c/clean_testdev_metrics.csv"
    if src.exists():
        for r in read(src):
            v=dict(dataset_group="HISTORICAL_TESTDEV",Experiment_ID=src.parent.name,Canonical_P_ID=pid(("Normal",)),P_features="Normal",model=r["model"],model_id=r["model_id"],checkpoint_sha256=r["checkpoint_sha256"],training_epoch=r["epochs"],train_px=r["train_px"],infer_px=r["infer_px"],split=r["dataset"],images=r["images"],source_file=str(src),source_file_sha256=sha(src),source_pair=r["metrics_file"],admission="CLEAN_REFERENCE_NOT_LEARNING",raw_evidence="METRICS_SHA")
            v.update({a+"_AP_pct":r[a+"_ap50_95_pct"] for a in AREAS});index.append(v)
    index.extend(extra_rows)
    write(out/"HISTORICAL_EXPERIMENT_INDEX.csv",index)
    write(out/"DATA_REUSE_AUDIT.csv",[dict(dataset_group=g,admission=a,n=n) for (g,a),n in Counter((v["dataset_group"],v["admission"]) for v in index).items()])
    if dup:write(out/"DUPLICATE_AUDIT.csv",dup)
    if errors:write(out/"HISTORICAL_AUDIT_EXCEPTIONS.csv",errors)
    dump(out/"historical_summary.json",dict(indexed_rows=len(index),primary_unique=4000,exact_legacy_duplicates=sum(v["admission"]=="EXACT_DUPLICATE_BASE" for v in historical),legacy_indexed=len(historical),historical_source_files=len(inventory),potential_exposed_P=len(known_cfg),audit_exceptions=len(errors),limitations="Inventory not independent proof; only BASE_4000 trains models. Historical receipt raw files present, not rehashed in full. Protocol variants not pooled. VAL excluded."))
    print((out/"historical_summary.json").read_text())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)



