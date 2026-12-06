"""Freeze unseen configurations and evidence-based optimization guidance."""
import argparse
import sys
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from predict import ROOT,RUNS,BASE,W2,ATTR,FAMILIES,TH,COVERED,read,write,dump,sha,verify,cfg,pid

E5=RUNS/"uav_05_evaluation"
E7=RUNS/"uav_07_static_gap_targeted_retraining"
MERGE=E7/"epoch1_combined_20261206"
AN=MERGE/"analysis/20261206T063138821305Z"
PLAN=E7/"epoch1_diagnostic_20261205"
SEED=20261206
ROSTER=E5/"testdev_101p_5d/plans/200p20d_design_v5_two1536/detectors_20.csv"
def identity(x):
    import hashlib
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def native_recipe(f):
    import re
    attrs={}
    for line in (W2/"fm_p.uvl").read_text(encoding="utf-8-sig").splitlines():
        match=re.match(r"\s*(\w+)\s+\{([^}]+)\}",line)
        if match:attrs[match[1]]={k:float(v) if "." in v else int(v) for k,v in re.findall(r"(\w+)\s+(-?\d+(?:\.\d+)?)",match[2])}
    bindings=json.loads((W2/"render_bindings.json").read_text())
    recipe={}
    # Existing canonical recipe uses integer literals for integral UVL parameters, except factor/gain.
    for k in f:
        v=dict(attrs.get(k,{}))
        if k in bindings:v.update(bindings[k])
        if k!="Normal" and not v:raise ValueError(k)
        recipe[k]=v
    return recipe
def average(a):
    return statistics.mean(a) if a else None
def main(out):
    base=read(BASE/"verified_measured_matrix.csv")
    byP={r["p_slot"]:r for r in base}
    by_canonical={pid(cfg(r["p_features"])) for r in base}
    dbase={r["D"]:r for r in base}
    frozen_model=sha(out/"FROZEN_MODEL.joblib")
    assert frozen_model==json.loads((out/"prediction_summary.json").read_text())["model_sha256"]
    roster={r["D"]:r for r in read(ROSTER)}
    arms={r["arm_id"]:r for r in read(MERGE/"MERGED_ARM_PROVENANCE.csv")}
    pmanifest={r["P"]:r for r in read(PLAN/"P_MANIFEST.csv")}
    pd={r["p_id"]:r for r in pmanifest.values()}
    pairs=read(AN/"PAIRED_AP_COMPARISONS.csv")
    contrast=read(BASE/"matched_D_contrasts.csv")
    resolution=[r for r in contrast if r["contrast"].startswith("Resolution")]
    write(out/"MATCHED_RESOLUTION_EVIDENCE.csv",resolution)
    summary=[]
    grp=defaultdict(list)
    for r in resolution:
        group="CLEAN" if r["features"]=="Normal" else str(len(cfg(r["features"]))-int("Normal" in cfg(r["features"])))
        grp[r["contrast"],r["D_from"],r["D_to"],group].append(r)
    for (c,a,b,g),rr in sorted(grp.items()):
        same=[float(r["latency_delta_ms"]) for r in rr if r["same_hardware_cache"]=="True"]
        summary.append(dict(contrast=c,D_from=a,D_to=b,selected_degradation_count=g,n=len(rr),
            **{f"mean_{x}_pp":average([float(r[f"delta_{x}_pp"]) for r in rr]) for x in ("all","tiny","small","medium","large")},
            positive_tiny=sum(float(r["delta_tiny_pp"])>0 for r in rr),negative_tiny=sum(float(r["delta_tiny_pp"])<0 for r in rr),
            median_latency_delta_ms_same_hardware_cache=statistics.median(same) if same else "",same_hardware_cache_n=len(same),source=str(BASE/"matched_D_contrasts.csv")))
    write(out/"CONFIGURATION_BENEFIT_RULES.csv",summary)
    transitions={(r["P"],r["D"],r["seed"],r["strategy"],r["comparison"]):r for r in read(AN/"PAIR_STATE_TRANSITIONS.csv") if r["threshold"]=="10"}
    targeted=[r for r in pairs if r["comparison"]=="CONTROL_TO_GUIDED" and r["metric"]=="map50_95"]
    guidance_rows=[]; evidence=[]
    for r in targeted:
        f=cfg(pmanifest[r["P"]]["features"]); strategy=r["strategy"]; fam=strategy.replace("SINGLE_","")
        relevant=any(x.startswith(FAMILIES.get(fam,())) for x in f) if fam in FAMILIES else strategy=="ALL_FIVE_TARGETED"
        t=transitions.get((r["P"],r["D"],r["seed"],strategy,"CONTROL_TO_GUIDED"),{})
        evidence.append(dict(**r,features="|".join(f),feature_match=relevant,scope="TESTDEV_MATCHED_ONE_EPOCH",
            shortfall_reduction_pp=max(0,10-float(r["before_pct"]))-max(0,10-float(r["after_pct"])) if r["area"]=="tiny" else "",
            state_before=t.get("before",""),state_after=t.get("after",""),source=str(AN/"PAIRED_AP_COMPARISONS.csv")))
    write(out/"AUGMENTATION_PAIRED_EVIDENCE.csv",evidence)
    for strategy in sorted(set(r["strategy"] for r in targeted)):
        same=[r for r in evidence if r["strategy"]==strategy and r["area"]=="tiny" and r["feature_match"] and r["P"]!="PSET101"]
        clean=[r for r in evidence if r["strategy"]==strategy and r["area"]=="tiny" and r["P"]=="PSET101"]
        for d in sorted(set(r["D"] for r in same)):
            v=[r for r in same if r["D"]==d]; c=[r for r in clean if r["D"]==d];vals=[float(r["delta_pp"]) for r in v]
            q=[float(r["delta_pp"]) for r in evidence if r["strategy"]==strategy and r["D"]==d and r["P"]=="PSET101" and r["area"]=="all"]
            guidance_rows.append(dict(strategy=strategy,D=d,n_pairs=len(v),unique_P=len({r["P"] for r in v}),mean_tiny_delta_pp=average(vals),median_tiny_delta_pp=statistics.median(vals),min_tiny_delta_pp=min(vals),max_tiny_delta_pp=max(vals),positive_CI=sum(float(r["ci_low_pp"])>0 for r in v),negative_CI=sum(float(r["ci_high_pp"])<0 for r in v),
                clean_tiny_delta_pp=average([float(r["delta_pp"]) for r in c]),clean_all_delta_pp=average(q),
                candidate_pass_transitions=sum(r["state_before"]=="FAIL" and r["state_after"]=="PASS" for r in v),
                mean_shortfall_reduction_pp=average([float(r["shortfall_reduction_pp"]) for r in v]),reference="Matched one-epoch studies; range is observed not prediction interval"))
    write(out/"AUGMENTATION_SELECTION_RULES.csv",guidance_rows)
    singles={r["strategy"].removeprefix("SINGLE_"):r for r in guidance_rows if r["strategy"].startswith("SINGLE_") and r["D"]=="D02"}
    # Historical intervention evidence remains separate: different epochs, datasets and schedules.
    older=RUNS/"uav_06_gap_analysis/boundary_feasibility_20261205_final/RETRAINING_BENEFIT_BOUNDARY.csv"
    write(out/"HISTORICAL_AUGMENTATION_REFERENCES.csv",read(older))
    # A held-out historical check uses only prior raw-sealed cells with exact D and an unseen P.
    hist=read(out/"HISTORICAL_EXPERIMENT_INDEX.csv")
    dmatch={(r["checkpoint_sha256"],r["d_features"]):d for d,r in dbase.items()}
    full=read(out/"FULL_FMP_PREDICTIONS.csv")
    fullmap={r["Canonical_P_ID"]:r for r in full}
    hrows=[]
    for r in hist:
        if r["admission"]!="HISTORICAL_REFERENCE_NOT_MODEL_FITTING" or r["Canonical_P_ID"] in by_canonical:continue
        d=dmatch.get((r["checkpoint_sha256"],r["d_features"]))
        if not d or r["Canonical_P_ID"] not in fullmap:continue
        if r["dataset_sha256"]!=base[0]["dataset_sha256"] or r["test_dev_members_sha256"]!=base[0]["test_dev_members_sha256"] or r["render_seed"]!="20261207":continue
        p=fullmap[r["Canonical_P_ID"]]; actual=float(r["tiny_AP_pct"]); pred=float(p[d+"_tiny_pct"])
        hrows.append(dict(Canonical_P_ID=r["Canonical_P_ID"],features=r["P_features"],D=d,actual_tiny_pct=actual,predicted_tiny_pct=pred,error_pp=pred-actual,interval_contains=float(p[d+"_lower90_pct"])<=actual<=float(p[d+"_upper90_pct"]),source_pair=r["source_pair"],scope="RETROSPECTIVE_UNSEEN_TO_BASE_NOT_INDEPENDENT"))
    if hrows:write(out/"HISTORICAL_HELDOUT_CHECK.csv",hrows)
    # Predict optimization classes without treating candidate states as actual PASS.
    measured_pass=defaultdict(list)
    for r in base:
        if r["decision_tiny10"]=="PASS":measured_pass[pid(cfg(r["p_features"]))].append(r["D"])
    recommendations=[]
    for r in full:
        f=cfg(r["p_features"]);best=float(r["20D_best_tiny_pct"]);short=max(0,10-best)
        recommend=sorted([k for k,prefix in FAMILIES.items() if any(x.startswith(prefix) for x in f) and k in singles],key=lambda k:(-singles[k]["median_tiny_delta_pp"],k))
        aug=recommend[0] if recommend else ""
        e=singles.get(aug,{})
        alt=float(r["D19_tiny_pct"])-float(r["D18_tiny_pct"])
        if r["Canonical_P_ID"] in measured_pass:category="A";reason="At least one original measured PASS."
        elif float(r["D19_tiny_pct"])>=10 and alt>0:category="B";reason="Same-weight I1536 vs I1280 candidate: prediction only."
        elif e and best>=1 and e["max_tiny_delta_pp"]>=short:category="C";reason="Observed matching augmentation range spans predicted shortfall; not a forecast."
        elif e and best>=1:category="D";reason="Positive matched historical median but largest observed gain below predicted shortfall."
        elif e and best<1:category="E";reason="Near-zero prediction and limited observed gains; severe domain shift."
        else:category="U";reason="No matching targeted evidence."
        recommendations.append(dict(Canonical_P_ID=r["Canonical_P_ID"],p_features=r["p_features"],best_D=r["20D_best_D"],predicted_best_tiny_pct=best,shortfall_pp=short,near_zero_risk=best<1,category=category,reason=reason,recommended_augmentation=aug,historical_matched_n=e.get("n_pairs",""),historical_median_delta_pp=e.get("median_tiny_delta_pp",""),observed_range_low_pp=e.get("min_tiny_delta_pp",""),observed_range_high_pp=e.get("max_tiny_delta_pp",""),matched_highres_delta_predicted_pp=alt,scope="MEASURED_A_OR_CANDIDATE_ONLY",deployment="REFER_TO_MEASURED" if category=="A" else "ABSTAIN"))
    write(out/"OPTIMIZATION_GUIDANCE.csv",recommendations)
    # Deterministic selection before any new metrics. Diversity: different active leaf families where possible.
    exposed={r["Canonical_P_ID"] for r in read(out/"HISTORICAL_EXPOSURE_CANDIDATES.csv")}
    candidates=[r for r in full if r["Canonical_P_ID"] not in exposed and r["historically_in_BASE"]=="0"]
    def best(r):return max(float(r["D04_tiny_pct"]),float(r["D19_tiny_pct"]))
    rec={r["Canonical_P_ID"]:r for r in recommendations}
    rng=random.Random(SEED); chosen=[]; used=set()
    def choose(pool,score,band):
        pool=[r for r in pool if r["Canonical_P_ID"] not in used]
        # Prefer two different covered augmentation types when otherwise near targeting bands.
        pool=sorted(pool,key=lambda r:(score(r),r["Canonical_P_ID"]))
        if len(pool)<2:raise RuntimeError(f"Insufficient candidates for {band}")
        first=pool[0]
        f1=set(cfg(first["p_features"]))
        second=min(pool[1:min(len(pool),100)],key=lambda r:(len(f1&set(cfg(r["p_features"]))) / len(f1|set(cfg(r["p_features"]))),score(r),r["Canonical_P_ID"]))
        for r in (first,second):
            used.add(r["Canonical_P_ID"]);chosen.append((band,r))
    choose([r for r in candidates if best(r)<1],lambda r:(abs(best(r)-.2),-len(cfg(r["p_features"]))),"LOW_LT1")
    choose([r for r in candidates if 1<=best(r)<7],lambda r:(abs(best(r)-4),len(cfg(r["p_features"]))),"MID_1_TO7")
    choose([r for r in candidates if 7<=best(r)<=13],lambda r:(abs(best(r)-10),0 if rec[r["Canonical_P_ID"]]["recommended_augmentation"] else 1),"BOUNDARY_NEAR10")
    pool=[r for r in candidates if r["Canonical_P_ID"] not in used]
    for r in rng.sample(pool,2):
        used.add(r["Canonical_P_ID"]);chosen.append(("UNIFORM_UNSEEN",r))
    # Choose two different targeted augmentation types from the preselected P, prioritizing near-boundary evidence.
    choices=[]
    for band,r in chosen:
        v=rec[r["Canonical_P_ID"]]
        k=v["recommended_augmentation"]
        if k and v["category"] in ("B","C","D"):
            choices.append((abs(10-best(r)), -float(singles[k]["median_tiny_delta_pp"]), k, r))
    choices.sort(key=lambda x:(x[0],x[1],x[2],x[3]["Canonical_P_ID"]))
    aug={}
    for _,__,k,r in choices:
        if k not in aug.values() and len(aug)<2:aug[r["Canonical_P_ID"]]=k
    if len(aug)!=2:raise RuntimeError("Not enough diverse matched augmentation recommendations")
    manifest=[]; frozen=[]; augpred=[]
    for i,(band,r) in enumerate(chosen,1):
        f=cfg(r["p_features"]); recipe=native_recipe(f)
        # Match recipe construction to the accepted generator using numeric semantics and canonical JSON.
        psid="U"+str(i).zfill(2); source_id=r["Canonical_P_ID"]
        p_actual_id="p_"+__import__("hashlib").sha256(json.dumps(sorted(f),separators=(",",":"),ensure_ascii=True).encode()).hexdigest()[:16]
        manifest.append(dict(validation_P=psid,Canonical_P_ID=source_id,p_id=p_actual_id,p_features=r["p_features"],numeric_recipe_json=json.dumps(recipe,sort_keys=True,separators=(",",":")),recipe_sha256=identity(recipe),render_seed=20261207,annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum=band,selection_score=best(r),exposure_admission="NOT_FOUND_IN_INDEXED_MEASURED_CONFIGS; NOT INDEPENDENT IMAGES",selected_augmentation=aug.get(source_id,""),model_sha256=frozen_model))
        for d in ("D04","D19"):
            v=roster[d]; b=dbase[d]
            weight=ROOT/v["weight_path"]; assert sha(weight)==b["checkpoint_sha256"]
            frozen.append(dict(experiment="A",cell_id=psid+"__"+d,validation_P=psid,Canonical_P_ID=source_id,p_features=r["p_features"],D=d,checkpoint_sha256=b["checkpoint_sha256"],weight_path=str(weight),model=v["model"],d_features=b["d_features"],infer_px=b["infer_px"],precision=b["precision"],strategy=b["strategy"],postprocessing=b["postprocessing"],prediction_tiny_pct=r[d+"_tiny_pct"],prediction_lower90_pct=r[d+"_lower90_pct"],prediction_upper90_pct=r[d+"_upper90_pct"],prediction_state10=r[d+"_state10"],prediction_band="L"+str(np.digitize(float(r[d+"_tiny_pct"]),[.1,1,3,5,7,10])),candidate_rule=r[d+"_rule"],model_sha256=frozen_model,images=1610,bootstrap_draws=200,scope="LIMITED_TESTDEV_NEW_CONFIGURATION"))
        if source_id in aug:
            k=aug[source_id]; e=singles[k]
            selected=[a for a in arms.values() if a["model"]=="YOLOv8s T1280" and a["seed"]=="42" and a["strategy"] in ("CONTROL","SINGLE_"+k)]
            assert len(selected)==2
            for a in selected:
                weight=Path(a["checkpoint_path"]);assert sha(weight)==a["checkpoint_sha256"]
                frozen.append(dict(experiment="B",cell_id=psid+"__"+a["arm_id"],validation_P=psid,Canonical_P_ID=source_id,p_features=r["p_features"],D="D02_"+a["strategy"],checkpoint_sha256=a["checkpoint_sha256"],weight_path=str(weight),model=a["model"],d_features=dbase["D02"]["d_features"]+"|"+a["strategy"],infer_px=1280,precision="FP32",strategy="FullFrame",postprocessing="NMS",prediction_tiny_pct="",prediction_lower90_pct="",prediction_upper90_pct="",prediction_state10="",prediction_band="",candidate_rule="HISTORICAL_FEATURE_MATCH",model_sha256=frozen_model,images=1610,bootstrap_draws=200,scope="MATCHED_ONE_EPOCH_CONTROL_GUIDED"))
            augpred.append(dict(validation_P=psid,features=r["p_features"],recommendation=k,direction="POSITIVE_TINY_DELTA_VS_CONTROL",historical_n=e["n_pairs"],historical_median_pp=e["median_tiny_delta_pp"],observed_min_pp=e["min_tiny_delta_pp"],observed_max_pp=e["max_tiny_delta_pp"],scope="HYPOTHESIS_NOT_GUARANTEE"))
    assert len(manifest)==8 and len(frozen)==20 and sum(r["experiment"]=="A" for r in frozen)==16 and len(augpred)==2
    write(out/"FROZEN_UNSEEN_P_MANIFEST.csv",manifest);write(out/"FROZEN_PREDICTIONS.csv",frozen);write(out/"FROZEN_AUGMENTATION_HYPOTHESES.csv",augpred)
    dump(out/"FROZEN_VALIDATION_PROTOCOL.json",dict(status="FROZEN_NO_GPU_RESULTS",seed=SEED,candidates=len(candidates),prior_exposure_candidates=len(exposed),strata=["LOW_LT1","MID_1_TO7","BOUNDARY_NEAR10","UNIFORM_UNSEEN"],cells=20,images_per_cell=1610,image_evaluations=32200,selection="Fixed target scores plus Jaccard diversity; no outcome-based substitution",precision="FP32",batch=1,conf=.001,nms_iou=.7,max_det=3000,bootstrap_draws=200,bootstrap_seed=20261207,scope="Configuration holdout only, same Test-dev images previously used",model_sha256=frozen_model,manifest_sha256=sha(out/"FROZEN_UNSEEN_P_MANIFEST.csv"),predictions_sha256=sha(out/"FROZEN_PREDICTIONS.csv"),augmentation_hypotheses_sha256=sha(out/"FROZEN_AUGMENTATION_HYPOTHESES.csv"),training_version="Ultralytics 8.4.210 for local future training, historical training versions preserved",timing="No cross-device latency substitution"))
    print(json.dumps({"frozen_P":len(manifest),"frozen_cells":len(frozen),"historical_reference_cells":len(hrows),"recommendations":augpred},ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)


