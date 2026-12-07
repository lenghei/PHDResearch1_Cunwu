"""Freeze the final configuration-holdout study using only the original UAV-08 model."""
import argparse,csv,json,random,sys,hashlib,datetime
from collections import Counter,defaultdict
from pathlib import Path
import joblib
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/experiments/uav_08_failure_prediction"))
from predict import BASE,RUNS,W2,TH,COVERED,cfg,pid,design,oracle,pstate,LABELS,classification,regression,read,write,dump,sha,verify
from guide import native_recipe,identity,ROSTER
CPU=RUNS/"uav_08_failure_prediction/final_prediction_20261206"
OLD=RUNS/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
CLOSE=RUNS/"uav_08_failure_prediction/final_closeout_20261206"
SEED=20261208
DS=[f"D{i:02d}" for i in range(1,21)]
PRIMARY=10
FOCUS=7
D4=("D04","D09","D11","D19")
SOURCE={}
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def checked(folder,name):
    h={n.strip().lstrip("*"):v for v,n in (s.split(maxsplit=1) for s in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    p=folder/name
    assert sha(p)==h[name],name
    SOURCE[f"{folder.name}/{name}"]=sha(p)
    return p

def baseline(out,base,folds):
    preds=read(checked(CPU,"OUT_OF_FOLD_PREDICTIONS.csv"))
    by={(r["p_slot"],r["D"]):r for r in base}
    allp=defaultdict(dict)
    for r in preds:
        if r["mode"] not in ("three_state","binary") or r["feature_set"] not in ("M1","M2","M3","M4","M5") or r["method"] not in ("Tree","RF"):continue
        k=(r["p_slot"],r["D"])
        assert k in by and r["Canonical_P_ID"]==pid(cfg(by[k]["p_features"])) and int(r["fold"])==folds[r["p_slot"]]
        assert r["actual"]==by[k]["decision_tiny"+r["threshold"]]
        key=(r["threshold"],r["mode"],r["feature_set"]+"_"+r["method"])
        assert k not in allp[key]
        allp[key][k]=r["predicted"]
    ymap={name:i for i,name in enumerate(LABELS)}
    metrics=[];conf=[];static=[]
    for t in TH:
        for mode in ("binary","three_state"):
            keys=[k for k,r in by.items() if mode=="three_state" or r[f"decision_tiny{t}"]!="UNCERTAIN"]
            y=np.array([ymap[by[k][f"decision_tiny{t}"]] for k in keys])
            labs=(0,1) if mode=="binary" else (0,1,2)
            candidates={"Always_FAIL":np.zeros(len(y),dtype=int),"Static_Coverage":np.array([int(set(cfg(by[k]["p_features"]))<=COVERED) for k in keys])}
            for fs in ("M1","M2","M3","M4","M5"):
                for model in ("Tree","RF"):
                    tab=allp[str(t),mode,fs+"_"+model]
                    assert len(tab)==4000
                    candidates[fs+"_"+model]=np.array([ymap[tab[k]] for k in keys])
            for k,p in candidates.items():
                row=classification(y,p,labs)
                metrics.append(dict(threshold=t,mode=mode,method=k,scope="Identical BASE4000 full-P 5-fold OOF; binary excludes UNCERTAIN",**row))
                for a in labs:
                    for b in labs:conf.append(dict(threshold=t,mode=mode,method=k,actual=LABELS[a],predicted=LABELS[b],cells=int(((y==a)&(p==b)).sum())))
        for grp in ("STATIC_COVERED","STATIC_GAP"):
            rr=[r for r in base if (set(cfg(r["p_features"]))<=COVERED)==(grp=="STATIC_COVERED")]
            for state in LABELS:static.append(dict(threshold=t,scope="BASE4000",static_group=grp,state=state,n=sum(r[f"decision_tiny{t}"]==state for r in rr),total=len(rr)))
    for r in read(checked(CPU,"STATIC_SPECIALIZED_CELLS.csv")):
        assert r["static_group"] in ("COVERED_PROXY","STATIC_GAP")
    specialized=read(CPU/"STATIC_SPECIALIZED_CELLS.csv")
    for t in TH:
        for grp in ("COVERED_PROXY","STATIC_GAP"):
            rr=[r for r in specialized if r["static_group"]==grp]
            for state in LABELS:static.append(dict(threshold=t,scope="SPECIALIZED_D04",static_group=grp,state=state,n=sum(r[f"state_{t}"]==state for r in rr),total=len(rr)))
    write(out/"BASELINE_PREDICTIVE_COMPARISON.csv",metrics);write(out/"BASELINE_CONFUSION_MATRICES.csv",conf);write(out/"STATIC_GAP_FINAL_AUDIT.csv",static)

def select(pool,full,seed):
    rng=random.Random(seed)
    ids=sorted(pool)
    chosen=[];used=set()
    def score(g):return max(float(full[g][d+"_tiny_pct"]) for d in ("D04","D19"))
    def add(g,band,reason):
        chosen.append((g,band,reason));used.add(g)
    for g in rng.sample(ids,6):add(g,"UNIFORM_RANDOM","Uniform without replacement from known-unexposed legal BDD pool")
    def choose_two(band,eligible,target,backup):
        for _ in range(2):
            rr=[g for g in ids if g not in used and eligible(g)]
            replacement=not rr
            if replacement:rr=[g for g in ids if g not in used and backup(g)]
            if not rr:rr=[g for g in ids if g not in used]
            # Fixed numerical target, then diverse feature types within closest 100, seeded tie-break.
            rank=sorted(rr,key=lambda g:(abs(score(g)-target),g))[:100]
            if any(b==band for _,b,_ in chosen):
                first=next(g for g,b,_ in chosen if b==band)
                f=set(cfg(full[first]["p_features"]))
                g=min(rank,key=lambda g:(len(f&set(cfg(full[g]["p_features"])))/len(f|set(cfg(full[g]["p_features"]))),abs(score(g)-target),g))
            else:g=rank[0]
            add(g,band,"Predefined fallback: nearest available threshold candidate" if replacement else "Eligible stratum; deterministic target and diversity")
    choose_two("LOW_LT1",lambda g:score(g)<1,.5,lambda g:True)
    choose_two("NEAR_7_TO_10",lambda g:7<=score(g)<10,8.5,lambda g:True)
    choose_two("PASS_OR_UNCERTAIN_AT10",lambda g:any(full[g][d+"_state10"]!="FAIL" for d in ("D04","D19")),10,lambda g:True)
    assert len(chosen)==len(used)==12
    fail=[g for g,_,_ in chosen if full[g]["20D_predicted_10"]=="GAP"]
    boundary=[g for g,_,_ in chosen if full[g]["20D_predicted_10"]!="GAP"]
    assert fail
    # One severe case, one boundary; no actual outcomes consulted.
    a=min(fail,key=lambda g:(float(full[g]["20D_best_tiny_pct"]),g))
    if boundary:b=min(boundary,key=lambda g:(abs(float(full[g]["20D_best_tiny_pct"])-10),g));reason="20D predicted COVERED/UNCERTAIN at original 10%"
    else:
        b=min((g for g,_,_ in chosen if g!=a),key=lambda g:(abs(float(full[g]["20D_best_tiny_pct"])-10),g));reason="Fallback: no non-GAP at10; closest predicted best Tiny to10"
    return chosen,{a:"PREDICTED_ALL_FAIL",b:reason}

def prepare(out):
    assert not out.exists()
    out.mkdir(parents=True)
    base=read(checked(BASE,"verified_measured_matrix.csv"))
    assert len(base)==4000 and all(r["analysis_admitted"]=="True" and r["images"]=="1610" and r["split"]=="VisDrone2019-DET-test-dev" for r in base)
    assert len({(pid(cfg(r["p_features"])),r["D"]) for r in base})==4000
    pp=defaultdict(set)
    for r in base:pp[pid(cfg(r["p_features"]))].add(r["D"])
    assert len(pp)==200 and all(v==set(DS) for v in pp.values())
    folds={r["p_slot"]:int(r["fold"]) for r in read(checked(CPU,"GROUP_FOLDS.csv"))}
    canon={r["p_slot"]:pid(cfg(r["p_features"])) for r in base}
    assert len(folds)==len(canon)==200 and len(set(canon.values()))==200 and Counter(folds.values())=={i:40 for i in range(1,6)}
    modelpath=checked(CPU,"FROZEN_MODEL.joblib");model_sha=sha(modelpath)
    summary=load(checked(CPU,"prediction_summary.json"))
    protocol=load(checked(CPU,"FROZEN_VALIDATION_PROTOCOL.json"))
    oldauth=load(checked(OLD,"authorization.json"))
    assert model_sha==summary["model_sha256"]==protocol["model_sha256"]
    assert sha(checked(CPU,"FROZEN_PREDICTIONS.csv"))==protocol["predictions_sha256"]==oldauth["frozen_predictions_sha256"]
    assert sha(checked(CPU,"FROZEN_UNSEEN_P_MANIFEST.csv"))==protocol["manifest_sha256"]
    oldresults=read(checked(OLD,"INDEPENDENT_PREDICTION_VALIDATION.csv"));assert len(oldresults)==16
    old_manifest=read(CPU/"FROZEN_UNSEEN_P_MANIFEST.csv")
    old20=read(checked(OLD,"FINAL_20_CELL_RESULTS.csv"));assert len(old20)==20
    assert all(x["model_sha256"]==model_sha for x in oldresults)
    # Check every prior verified receipt still has the same COMPLETE hash. Raw payloads
    # were fully rehashed in the sealed 20261206 closeout; do not repeat 204 GB here.
    raw=read(checked(CLOSE,"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv"))
    assert len(raw)==4435 and all(r["status"]=="VERIFIED" and int(r["files_verified"])==8 for r in raw)
    receipt_ok=0;receipt_issues=[];unbound_rehashed=0
    for r in raw:
        p=Path(r["path"])/"COMPLETE.json"
        if not p.is_file():receipt_issues.append(r["path"]);continue
        expected=r["expected_receipt"].split("|") if r["expected_receipt"] else []
        if expected:
            if sha(p) in expected:receipt_ok+=1
            else:receipt_issues.append(r["path"])
        else:
            obj=load(p)
            if obj["status"]=="COMPLETE" and obj["images"]==1610 and len(obj["sha256"])==8 and all((p.parent/n).is_file() and sha(p.parent/n)==h for n,h in obj["sha256"].items()):
                receipt_ok+=1;unbound_rehashed+=1
            else:receipt_issues.append(r["path"])
    assert not receipt_issues,receipt_issues[:5]
    hist=read(checked(CPU,"HISTORICAL_EXPERIMENT_INDEX.csv"))
    assert len(hist)==4823 and sum(r["admission"]=="EXACT_DUPLICATE_BASE" for r in hist)==300
    assert all(pid(cfg(r["P_features"]))==r["Canonical_P_ID"] for r in hist if r["P_features"])
    checked(CLOSE,"FINAL_HISTORY_DEDUP.csv")
    checked(CLOSE,"FINAL_TRAINING_ARM_VERIFICATION.csv")
    arms=read(CLOSE/"FINAL_TRAINING_ARM_VERIFICATION.csv");assert len(arms)==17 and all(r["WeightSHAOK"]=="True" and r["ReceiptSHAOK"]=="True" for r in arms)
    srcs=read(checked(CLOSE,"HISTORICAL_SOURCE_SHA_VERIFICATION.csv"))
    assert len(srcs)==1005 and all(r["match"]=="True" for r in srcs)
    # Listing has already undergone full content hash; compare current file hashes.
    src_match=sum(Path(r["source"]).is_file() and sha(Path(r["source"]))==r["expected"] for r in srcs)
    assert src_match==len(srcs),(src_match,len(srcs))
    exposures={r["Canonical_P_ID"] for r in read(checked(CPU,"HISTORICAL_EXPOSURE_CANDIDATES.csv"))}
    exposures.update(r["Canonical_P_ID"] for r in hist if r["Canonical_P_ID"])
    exposures.update(r["Canonical_P_ID"] for r in old_manifest)
    exposures.update(pp)
    catalog=load(checked(CPU,"FMP_BDD_CATALOG.json"))
    assert catalog["population"]==len(catalog["catalog"])==46368 and catalog["uvl_sha256"]==sha(W2/"fm_p.uvl")
    legal={pid(cfg("|".join(c))):cfg("|".join(c)) for c in catalog["catalog"]};assert len(legal)==46368
    full={r["Canonical_P_ID"]:r for r in read(checked(CPU,"FULL_FMP_PREDICTIONS.csv"))}
    assert set(full)==set(legal) and all(cfg(r["p_features"])==legal[g] for g,r in full.items())
    pool=set(legal)-exposures
    chosen,full_cases=select(pool,full,SEED)
    b=joblib.load(modelpath)
    assert b["thresholds"]==TH or tuple(b["thresholds"])==TH
    templates={r["D"]:r for r in base}; roster={r["D"]:r for r in read(ROSTER)}
    manifests=[];predictions=[];execution=[];weights=[]
    for d in DS:
        r=roster[d];t=templates[d]
        assert r["checkpoint_sha256"]==t["checkpoint_sha256"] and r["D_ID"]==t["d_id"] and cfg(r["declared_leaves"])==cfg(t["d_features"])
        path=ROOT/r["weight_path"]
        match=path.is_file() and sha(path)==t["checkpoint_sha256"]
        weights.append(dict(D=d,model=r["model"],checkpoint_sha256=t["checkpoint_sha256"],exists=path.is_file(),SHA_match=match,status="CHECKPOINT_SHA_PASS" if match else "BLOCKED_NO_SUBSTITUTION"))
    for i,(g,stratum,reason) in enumerate(chosen,1):
        f=legal[g];pname=f"V{i:02d}";r=full[g];recipe=native_recipe(f)
        best=max(float(r[d+"_tiny_pct"]) for d in ("D04","D19"))
        p_actual="p_"+hashlib.sha256(json.dumps(sorted(f),separators=(",",":"),ensure_ascii=True).encode()).hexdigest()[:16]
        m=dict(validation_P=pname,Canonical_P_ID=g,p_id=p_actual,p_features="|".join(f),numeric_recipe_json=json.dumps(recipe,sort_keys=True,separators=(",",":")),p_recipe_sha256=identity(recipe),render_seed=20261207,annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum=stratum,selection_reason=reason,predicted_best_D04_D19_pct=best,complete20_case=g in full_cases,case_reason=full_cases.get(g,""),exposure_admission="NOT_FOUND_IN_SEALED_HISTORY; SAME TESTDEV IMAGES",model_sha256=model_sha)
        manifests.append(m)
        dlist=DS if g in full_cases else ["D04","D19"]
        for d in dlist:
            t=templates[d];ro=roster[d];x=np.array([design(f,cfg(t["d_features"]),b["P_leaves"],b["D_leaves"],b["numeric_names"])],dtype=np.float32)
            y=float(b["tiny_regressor"].predict(x)[0]);assert abs(y-float(r[d+"_tiny_pct"]))<1e-6
            states={f"prediction_state{k}":LABELS[int(b["classifiers"][k].predict(x)[0])] for k in TH}
            assert states["prediction_state10"]==r[d+"_state10"]
            assert "R"+str(int(b["tree"].apply(x)[0]))==r[d+"_rule"]
            pred=dict(**m,experiment="A" if d in ("D04","D19") else "B",cell_id=pname+"__"+d,D=d,model=t["model"],train_px=t["train_px"],infer_px=t["infer_px"],precision=t["precision"],strategy=t["strategy"],postprocessing=t["postprocessing"],preprocessing=t["preprocessing"],tta=t["tta"],d_features=t["d_features"],checkpoint_sha256=t["checkpoint_sha256"],prediction_tiny_pct=y,prediction_lower90_pct=max(0,y-b["interval_radius_pp"]),prediction_upper90_pct=min(100,y+b["interval_radius_pp"]),prediction_band="L"+str(np.digitize(y,[.1,1,3,5,7,10])),candidate_rule=r[d+"_rule"],**states,images=1610,bootstrap_draws=200,scope="CONFIGURATION_HOLDOUT_NOT_INDEPENDENT_IMAGES")
            predictions.append(pred)
            row={**pred,"p_slot":pname,"pair_id":pred["cell_id"],"d_id":t["d_id"],"model_id":t["model_id"],"mode":t["mode"],"backend":t["backend"],"weight_path":str(ROOT/ro["weight_path"]),"checkpoint":str(ROOT/ro["weight_path"]),"batch":"1","conf":".001","nms_iou":".7","max_det":"3000","class_scope":"native10","bootstrap_seed":"20261207","split":t["split"],"dataset_sha256":t["dataset_sha256"],"test_dev_members_sha256":t["test_dev_members_sha256"],"tiny_ap_threshold":".10","cached_latency_limit_ms":"100","preprocessing":t["preprocessing"] or "None"}
            execution.append(row)
    assert len(manifests)==12 and len(predictions)==60 and sum(r["experiment"]=="A" for r in predictions)==24
    write(out/"FINAL_VALIDATION_MANIFEST.csv",manifests);write(out/"FROZEN_PREDICTIONS.csv",predictions);write(out/"EXECUTION_PAIRS_LOCAL.csv",execution);write(out/"CHECKPOINT_ADMISSION.csv",weights)
    write(out/"EXPOSURE_EXCLUSION.csv",[dict(Canonical_P_ID=g,scope="Known or possible prior exposure") for g in sorted(exposures&set(legal))])
    # Freeze old + new provenance before execution; no GPU result has been read.
    freeze=dict(status="FROZEN_CPU_ONLY",model_sha256=model_sha,original_primary_threshold=10,sensitivity=[3,5,7],focus_pct=7,focus_provenance="UAV08 author focus recorded in final acceptance; 10 pct original primary retained",seed=SEED,render_seed=20261207,bootstrap_draws=200,legal_P=46368,excluded_legal_P=len(exposures&set(legal)),uniform_pool=len(pool),uniform_n=6,p_count=12,planned_cells=60,images_per_cell=1610,image_evaluations=96600,original_model_selection="No refit or UAV08 error-based changes",selection_policy="Uniform first; strata deterministic best D04/D19 target and diversity; fallback fixed nearest target. Full20: min predicted GAP, closest to 10 nonGAP or closest remaining.",scope="Known-exposure exclusion, not proof of unavailable historical records or independent images",frozen_sha256={n:sha(out/n) for n in ("FINAL_VALIDATION_MANIFEST.csv","FROZEN_PREDICTIONS.csv","EXECUTION_PAIRS_LOCAL.csv","CHECKPOINT_ADMISSION.csv")})
    dump(out/"FROZEN_PROTOCOL.json",freeze)
    baseline(out,base,folds)
    write(out/"HISTORY_REUSE_COUNTS.csv",[dict(admission=k,records=v) for k,v in Counter(r["admission"] for r in hist).items()])
    # Copy verifiable original failure rule facts; do not assign untested rule accuracy.
    write(out/"FROZEN_FAILURE_RULES.csv",read(checked(CPU,"FAILURE_RULES.csv")))
    oldthreshold=read(checked(OLD,"THRESHOLD_SENSITIVITY_RESULTS.csv"))
    write(out/"UAV08_ORIGINAL_THRESHOLD_RESULTS.csv",oldthreshold)
    oldpred=[{k:v for k,v in r.items() if k!="weight_path"} for r in oldresults]
    write(out/"UAV08_ORIGINAL_PREDICTION_RESULTS.csv",oldpred)
    write(out/"UAV08_AUGMENTATION_TRANSITIONS.csv",read(checked(OLD,"GUIDED_AUGMENTATION_THRESHOLD_TRANSITIONS.csv")))
    write(out/"UAV08_AUGMENTATION_EVIDENCE.csv",read(checked(OLD,"GUIDED_AUGMENTATION_VALIDATION.csv")))
    write(out/"UAV07_MATCHED_AUGMENTATION_EVIDENCE.csv",[{k:v for k,v in r.items() if k!="source"} for r in read(checked(CPU,"AUGMENTATION_PAIRED_EVIDENCE.csv"))])
    rq=read(checked(CLOSE,"FINAL_RQ1_RQ4_EVIDENCE.csv"))
    write(out/"FINAL_RQ1_RQ4_EVIDENCE.csv",[{**{k:v for k,v in r.items() if k!="source_path"},"uav10_status":"CPU_FROZEN_GPU_NOT_YET_MEASURED"} for r in rq])
    dump(out/"CPU_ACCEPTANCE.json",dict(status="CPU_FROZEN_NO_GPU",primary=4000,legacy=505,exact_duplicates=300,historical_index_records=4823,prior_raw_files=35480,prior_raw_bytes=204381259043,receipt_rechecks=receipt_ok,unbound_receipts_raw_rehashed=unbound_rehashed,historical_sources_rehashed=src_match,folds=5,training_arms_verified=17,old_validation_cells=20,old_prediction_cells=16,new_cells=0,weight_sha_pass=sum(x["SHA_match"] for x in weights),sources=SOURCE,exposure_limit="Previous audit had one unreadable run.json; no absolute independence proof",previous_authorization_expired=oldauth["expires_utc"]))
    print(json.dumps(freeze,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);prepare(p.parse_args().out)

