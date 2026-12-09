"""Third-round unseen configuration validation, unchanged A-only calibration.
Never accesses prior B labels for modeling or selection. Fixed original GPU/deadline.
"""
import argparse,os,sys,csv,json,subprocess,itertools,hashlib,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np,pandas as pd
from rounds import ROOT,CODE,T,LABELS,sha,load,dump,save,read,now,collect
import design as d
import joblib
from audit import check_seal
OLD=ROOT/"datasets/local_runs/vm53_final_severity_validation/final_validation_20261208T190000"
PARENT=d.PARENT
SEED=202612091
def parse_features(v,legal):
    if isinstance(v,str):
        v=v.replace("Gaussian_s","Gauss_s").replace("JPEG_Q","JPEG_q")
        bits=[t.strip() for t in v.replace("+","|").split("|") if t.strip()]
    elif isinstance(v,list) and all(isinstance(i,str) for i in v):bits=v
    else:return None
    f=frozenset(bits)
    if f in legal:return f
    if f|{"Normal"} in legal:return f|{"Normal"}
    return None
def history(out,legal):
    sources={}
    hist=read(d.U8/"HISTORICAL_EXPERIMENT_INDEX.csv");primary=read(d.PRE/"MASTER_EVIDENCE_INDEX.csv");ab=read(OLD/"ALL_200_FROZEN_DESIGN.csv")
    for df,col,p in [(hist,"P_features",d.U8/"HISTORICAL_EXPERIMENT_INDEX.csv"),(primary,"p_features",d.PRE/"MASTER_EVIDENCE_INDEX.csv"),(ab,"p_features",OLD/"ALL_200_FROZEN_DESIGN.csv")]:
        for v in df[col]:
            k=parse_features(v,legal)
            if k:sources.setdefault(k,set()).add(p.relative_to(ROOT).as_posix())
    # Supplement canonical index with every locally available accepted pair configuration
    # (including transferred new-PC receipts); no metric labels are accessed.
    checked=0;found=0
    def record(x,path):
        nonlocal found
        if not isinstance(x,dict):return
        for key,value in x.items():
            if key.lower() in ("p_features","p_leaves","selected_p_features","degradation_features","features","leaves"):
                k=parse_features(value,legal)
                if k:
                    found+=1;sources.setdefault(k,set()).add(str(path))
            if isinstance(value,dict):record(value,path)
    folders=[ROOT/"datasets/local_runs",ROOT.parent/"uavgap2"/"datasets/local_runs"]
    prune={"images","cache","caches","raw_cache","cache_png","__pycache__","labels","runtime","weights","figures","plots","FINAL_PAPER_FIGURES","FINAL_PAPER_TABLES"}
    for base in folders:
        if not base.is_dir():continue
        for directory,dirs,files in os.walk(base):
            dirs[:]=[x for x in dirs if x not in prune and not x.startswith(("vm51-cache-","vm53-cache-"))]
            if "configuration.json" not in files or not ("COMPLETE.json" in files or "metrics.json" in files):continue
            p=Path(directory)/"configuration.json"
            if out in p.parents:continue
            try:
                cfg=load(p);checked+=1;record(cfg,p)
            except (OSError,ValueError):continue
    rows=[dict(P_features=d.name(k),canonical_sha256=d.canonical(k),evidence_count=len(v),first_source=sorted(v)[0]) for k,v in sorted(sources.items(),key=lambda x:d.name(x[0]))]
    save(out/"KNOWN_P_EXCLUSION.csv",rows)
    dump(out/"KNOWN_P_EXCLUSION_RECEIPT.json",dict(status="COMPLETE_KNOWN_HISTORICAL_EXCLUSION",known_unique_P=len(sources),configuration_receipts_checked=checked,configuration_feature_records_found=found,source_AB_manifest_sha=sha(OLD/"ALL_200_FROZEN_DESIGN.csv"),source_history_sha=sha(d.U8/"HISTORICAL_EXPERIMENT_INDEX.csv"),source_VM51_master_sha=sha(d.PRE/"MASTER_EVIDENCE_INDEX.csv"),scope="All available indexed and locally completed/metric-bearing pair configuration records; includes A/B, both development and test-dev where known; no claim about unrecorded historical activity"))
    return set(sources)
def design_c(out):
    assert load(check_seal(OLD,"GPU_CAMPAIGN_COMPLETE.json"))["status"]=="COMPLETE"
    for n in ("ALL_200_FROZEN_DESIGN.csv","MODEL_FREEZE.json","CALIBRATION_RECEIPT.json","historical_classifiers.joblib","A_calibrators.joblib","calibration_diagnostics.csv","round_A_acceptance.json","round_B_acceptance.json","original_predictions_all200.csv"):check_seal(OLD,n)
    catalog=load(d.U8/"FMP_BDD_CATALOG.json");legal={frozenset(x) for x in catalog["catalog"]};assert len(legal)==46368 and catalog["uvl_sha256"]==sha(d.FMP)
    known=history(out,legal);dic=d.dictionary();save(out/"parameter_severity_mapping.csv",dic)
    primary=[r for r in d.old.read(PARENT/"ADMITTED_CONTRAST_POOL.csv") if r["cohort"]=="BASE4000"]
    template=next(r for r in d.old.read(OLD/"ALL_200_FROZEN_DESIGN.csv") if r["D"]=="D04")
    assert sha(Path(template["weight_path"]))==template["checkpoint_sha256"]
    oldfreeze=load(OLD/"MODEL_FREEZE.json");ca=load(OLD/"CALIBRATION_RECEIPT.json");bundle=PARENT/"secondary_predictions/MODEL_BUNDLE.joblib";assert sha(bundle)==oldfreeze["source_original_model_sha"]
    assert sha(OLD/"historical_classifiers.joblib")==oldfreeze["new_classifier_bundle_sha"] and sha(OLD/"A_calibrators.joblib")==ca["calibrator_sha"]
    reg=joblib.load(bundle);classes=joblib.load(OLD/"historical_classifiers.joblib");cal=joblib.load(OLD/"A_calibrators.joblib");diag=pd.read_csv(OLD/"calibration_diagnostics.csv")
    cand=sorted(legal-known,key=d.name);rng=np.random.default_rng(SEED)
    # Random 50 first from whole remaining legal population. Purposeful arms are reported separately.
    random_ix=rng.choice(len(cand),50,replace=False);selected={cand[i]:"UNIFORM_UNSEEN" for i in random_ix}
    simple=sorted([f for f in cand if f not in selected and 2<=sum(a!="Normal" for a in f)<=4],key=d.name);assert len(simple)>=25
    for i in rng.choice(len(simple),25,replace=False):selected[simple[i]]="LOWER_COMPLEXITY"
    candidates=[dict(P=d.canonical(f),D="D04",p_features=d.name(f),d_features=template["d_features"],infer_px=template["infer_px"],train_px=template["train_px"]) for f in cand]
    feats=d.old.design(primary+candidates,dic.to_dict("records"));x,names=feats["M2"];q=reg["M2/RF"];assert names==q["feature_names"];pred=np.clip(q["model"].predict(x[len(primary):]),0,100);predmap={f:float(v) for f,v in zip(cand,pred)}
    # 25 pre-outcome boundary P, round-robin among 3/5/7/10, with fixed count: 5,5,8,7.
    for t,k in [(3,5),(5,5),(7,8),(10,7)]:
        opts=sorted([f for f in cand if f not in selected],key=lambda f:(abs(predmap[f]-t),d.name(f)))
        for f in opts[:k]:selected[f]=f"BOUNDARY_{t}"
    assert len(selected)==100 and set(selected).isdisjoint(known)
    for f in selected:assert f in legal
    rows=[];meta=[]
    for i,(f,st) in enumerate(selected.items(),1):
        p=f"C{i:03}";rec=d.recipe(f,dic);a=dict(template);a.update(validation_P=p,p_slot=p,p_id="p_"+d.canonical(f)[:16],Canonical_P_ID="P_"+d.canonical(f)[:16],p_features=d.name(f),numeric_recipe_json=json.dumps(rec,sort_keys=True,separators=(",",":")),p_recipe_sha256=d.ident(rec),render_seed="20261207",annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum=st,selection_reason="Frozen C: 50 uniform, 25 low complexity, 25 historical-only predicted boundary",exposure_admission="EXCLUDED_ALL_KNOWN_INDEX_AND_LOCAL_RECEIPTS_INCLUDING_VM53_A_B",experiment="C",scope="VM53_PROSPECTIVE_THIRD_ROUND_UNSEEN",cell_id=p+"__D04",pair_id=p+"__D04")
        rows.append(a);meta.append(dict(round="C",P=p,stratum=st,p_features=d.name(f),active_factors=sum(x!="Normal" for x in f),old_model_prediction=predmap[f],parameter_levels=";".join(f"{k}:{dic.set_index('leaf').loc[k,'severity_label']}" for k in sorted(f) if k!="Normal")))
    save(out/"ALL_100_FROZEN_DESIGN.csv",rows);save(out/"SELECTION_STRATA.csv",meta)
    dump(out/"DESIGN_RECEIPT.json",dict(status="DESIGN_FROZEN",utc=now().isoformat(),seed=SEED,uvl_sha=sha(d.FMP),known_unique_P=len(known),unseen_space=len(cand),selection_sha=sha(out/"ALL_100_FROZEN_DESIGN.csv"),known_exclusion_sha=sha(out/"KNOWN_P_EXCLUSION.csv"),source_model_sha=sha(bundle),source_classifier_sha=sha(OLD/"historical_classifiers.joblib"),source_A_calibrator_sha=sha(OLD/"A_calibrators.joblib"),B_labels_used=False,scope="50 uniform from remaining known valid population, 25 lower-complexity, 25 old frozen-model boundary; no reuse or retrain"))
    sel=[dict(P=r["validation_P"],D="D04",p_features=r["p_features"],d_features=r["d_features"],infer_px=r["infer_px"],train_px=r["train_px"]) for r in rows]
    features=d.old.design(primary+sel,dic.to_dict("records"));predrows=[]
    def common(r,model,est,target,version):return dict(round="C",P=r["validation_P"],D="D04",p_features=r["p_features"],stratum=r["stratum"],model=model,estimator=est,target=target,version=version)
    for model,(X,names) in features.items():
        X=X[len(primary):]
        for est in ("Ridge","RF"):
            q=reg[model+"/"+est];assert names==q["feature_names"];v=np.clip(q["model"].predict(X),0,100)
            rad=float(diag[(diag.model==model)&(diag.estimator==est)&(diag.target=="Tiny_AP")].radius90.iloc[0])
            for ver,radius,source in [("ORIGINAL",q["group_radius"],sha(bundle)),("A_CALIBRATED",rad,sha(OLD/"CALIBRATION_RECEIPT.json"))]:
                for r,y in zip(rows,v):predrows.append(dict(**common(r,model,est,"Tiny_AP",ver),prediction=float(y),lower90=max(0,float(y)-radius),upper90=min(100,float(y)+radius),radius90=radius,source_model_sha256=source))
        for t in T:
            for target in ("AP","JOINT"):
                for est in ("Tree","RF"):
                    obj=classes[(model,est,target,t)];cls=obj["model"];assert obj["feature_names"]==names
                    v=cls.predict_proba(X);p=np.column_stack([v[:,list(cls.classes_).index(z)] if z in cls.classes_ else np.zeros(len(v)) for z in LABELS])
                    x=np.log(np.clip(p,1e-6,1));prob=[]
                    for label in LABELS:
                        m=cal[(model,est,target,t,label)]
                        prob.append(np.full(len(p),float(m)) if isinstance(m,(int,float)) else m.predict_proba(x)[:,1])
                    cp=np.column_stack(prob);cp/=cp.sum(1,keepdims=True)
                    for ver,pp,source in [("ORIGINAL",p,sha(OLD/"historical_classifiers.joblib")),("A_CALIBRATED",cp,sha(OLD/"A_calibrators.joblib"))]:
                        for r,y in zip(rows,pp):predrows.append(dict(**common(r,model,est,target,ver),threshold=t,predicted=LABELS[int(y.argmax())],prob_FAIL=float(y[0]),prob_PASS=float(y[1]),prob_UNCERTAIN=float(y[2]),source_model_sha256=source))
    preds=pd.DataFrame(predrows).merge(pd.DataFrame(meta)[["P","active_factors","parameter_levels"]],on="P",validate="many_to_one")
    save(out/"round_C_predictions.csv",preds)
    print("C 100 fresh P frozen, known excluded",len(known),"predictions",len(preds),flush=True)
def prepare_c(out):
    d0=out/"round_C_freeze";d0.mkdir(exist_ok=False);rows=read(out/"ALL_100_FROZEN_DESIGN.csv");sat=read(out/"P_SAT_ADMISSION.csv");assert len(rows)==len(sat)==100
    assert set(rows.validation_P)==set(sat.P)
    for n in ("FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv"):save(d0/n,rows)
    save(d0/"P_SAT_ADMISSION.csv",sat);save(d0/"predictions.csv",pd.read_csv(out/"round_C_predictions.csv"))
    names=("FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv","P_SAT_ADMISSION.csv")
    dump(d0/"FROZEN_PROTOCOL.json",dict(status="FROZEN_PROSPECTIVE",p_count=100,planned_cells=100,images_per_cell=1610,bootstrap_draws=200,bootstrap_seed=20261207,original_threshold=10,sensitivity=[3,5,7],frozen_sha256={n:sha(d0/n) for n in names},round="C",design_sha=sha(out/"ALL_100_FROZEN_DESIGN.csv")))
    dump(d0/"PREDICTION_FREEZE.json",dict(status="FROZEN_BEFORE_GPU",round="C",utc=now().isoformat(),sha256=sha(d0/"predictions.csv"),selection_sha256=sha(d0/"FROZEN_MATCHED_PLAN.csv"),model_bundle_sha256=load(OLD/"MODEL_FREEZE.json")["source_original_model_sha"],calibrator_bundle_sha256=sha(OLD/"A_calibrators.joblib"),no_B_or_C_refit=True))
def execute_c(out):
    d0=out/"round_C_freeze";oldb=load(OLD/"PIPELINE_BUDGET.json");orig=load(OLD/"GPU_CAMPAIGN_COMPLETE.json");deadline=datetime.fromisoformat(oldb["deadline_utc"]);available=float(oldb["gpu_budget_seconds"])-orig["GPU_seconds"]
    assert available>0 and now()<deadline
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1");env.pop("PYTHONPATH",None)
    subprocess.run([sys.executable,"-B",str(CODE/"execute_round_c.py"),"--frozen",str(d0),"--preflight"],env=env,check=True)
    pre=load(d0/"GPU_CPU_PREFLIGHT.json");cost=pre["cost"]["conservative_seconds"];cap=min(available,(deadline-now()).total_seconds(),cost*1.25+600)
    assert cap>=cost,("Conservative C admission blocked",cost,cap)
    a=dict(status="APPROVED",scope="VM53_ROUND_C_UNSEEN_100P",budget_seconds=cap,prior_cooling_confirmation="Prior C author request and completed VM53 A/B 82C peak; live safety admission",power_confirmation="Live AC required",frozen_plan_sha256=sha(d0/"FROZEN_MATCHED_PLAN.csv"),prediction_sha256=sha(d0/"predictions.csv"),freeze_receipt_sha256=sha(d0/"PREDICTION_FREEZE.json"),cell_limit=100,no_retry=True,expires_utc=min(deadline,now()+timedelta(seconds=cap+30)).isoformat(),total_GPU_seconds_cap=oldb["gpu_budget_seconds"],cumulative_GPU_seconds_before=orig["GPU_seconds"],source="User requested 再加一轮 验证一下；要未知 以前从未测过的p; scope only 100 new P")
    dump(d0/"AUTHORIZATION.json",a);dump(out/"ROUND_C_ADMISSION.json",dict(status="PASS",prior_GPU_seconds=orig["GPU_seconds"],available_before=available,cost_seconds=cost,cap_seconds=cap,original_deadline_utc=deadline.isoformat(),scope="No budget reset, +100 P only"))
    e=out/"round_C_execution";print("Launching C once, cost cap",cap,"conservative",cost,flush=True)
    proc=subprocess.run([sys.executable,"-B",str(CODE/"execute_round_c.py"),"--frozen",str(d0),"--out",str(e),"--authorization",str(d0/"AUTHORIZATION.json")],env=env,check=False,timeout=cap+180)
    if not (e/"supervisor.json").exists():raise RuntimeError(f"C terminated before supervisor result: {proc.returncode}")
    sup=load(e/"supervisor.json");assert orig["GPU_seconds"]+sup["worker_wall_seconds"]<=oldb["gpu_budget_seconds"]
    good=collect(out,"C")
    dump(out/"ROUND_C_GPU_COMPLETE.json",dict(status="COMPLETE" if good else "PARTIAL_NO_RETRY",new_cells=load(out/"round_C_acceptance.json")["completed"],GPU_seconds=sup["worker_wall_seconds"],cumulative_GPU_seconds=orig["GPU_seconds"]+sup["worker_wall_seconds"],remaining_GPU_seconds=available-sup["worker_wall_seconds"],original_deadline_utc=deadline.isoformat(),no_retry=True))
    return good
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--design",action="store_true");p.add_argument("--prepare",action="store_true");p.add_argument("--execute",action="store_true");a=p.parse_args()
    try:
        if a.design:design_c(a.out)
        elif a.prepare:prepare_c(a.out)
        elif a.execute:execute_c(a.out)
    except BaseException as e:
        dump(a.out/"ROUND_C_STOP.json",dict(status="STOP_NO_RETRY",utc=now().isoformat(),reason=repr(e)));raise
