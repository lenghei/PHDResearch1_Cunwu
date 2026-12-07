"""Produce traceable final model, oracle, prediction and empirical Gap tables."""
import argparse,ast,csv,hashlib,json,re,subprocess,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
import yaml
from raw_audit import ROOT,RUN,BASE,read,write,sha,load
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
CLOSE=RUN/"uav_08_failure_prediction/final_closeout_20261206"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
FROZEN=RUN/"uav_10_final_validation/frozen_20261207_v3"
EXEC=RUN/"uav_10_final_validation/execution_20261207_60cell"
P=ROOT/"main/experiments/uav_02_fmp";D=ROOT/"main/experiments/uav_03_fmd_static_gap"
W3=ROOT/"main/reports/results/uav_03_fmd_static_gap"
ROSTER=RUN/"uav_05_evaluation/testdev_101p_5d/plans/200p20d_design_v5_two1536/detectors_20.csv"
PRUNE=RUN/"uav_06_gap_analysis/boundary_feasibility_20261205_final"
PLAN=RUN/"uav_07_static_gap_targeted_retraining/epoch1_diagnostic_20261205"
TH=(3,5,7,10)
D4={"D04","D09","D11","D19"}
def write_df(p,df):df.to_csv(p,index=False)
def verified_public(folder,n):
    p=folder/n;manifest=load(folder/"manifest.json")
    assert sha(p)==manifest["files"][n],n
    return pd.read_csv(p)
def feature_map(out):
    cfg=load(P/"render_bindings.json")
    text=(P/"fm_p.uvl").read_text(encoding="utf-8-sig");leaves=load(U8/"FMP_BDD_CATALOG.json")["leaf_features"]
    gen=ROOT/"main/experiments/experiments_test/cv261109/generator.py";a=ast.parse(gen.read_text(encoding="utf-8-sig"))
    funcs={n.name for n in a.body if isinstance(n,ast.FunctionDef)}
    source=RUN/"uav_02_fmp/fmp_full_space_20261125084251"
    receipt=load(source/"space_validation.json");assert receipt["passed"]==receipt["checked"]==46368 and receipt["failed"]==0
    assert sha(source/"configuration_validation.csv")==receipt["configuration_csv_sha256"]
    for p in (P/"fm_p.uvl",P/"render_bindings.json",P/"geometry.py",gen):
        assert sha(p)==receipt["source_sha256"][p.name],p
    rows=[]
    for name in leaves:
        m=re.search(r"(?m)^\s*"+name+r"\s*(?:\{([^}]+)\})?\s*$",text)
        assert m and "leaf_"+name in funcs
        at={k:float(v) for k,v in re.findall(r"(\w+)\s+(-?\d+(?:\.\d+)?)",m[1] or "")}
        rows.append(dict(feature=name,UVL_attributes=json.dumps(at,sort_keys=True),implementation_binding=json.dumps(cfg.get(name,{}),sort_keys=True),generator="leaf_"+name,renderer_sha256=sha(gen),binding_sha256=sha(P/"render_bindings.json"),render_order="atmosphere > illumination > blur > rolling_shutter > noise > downscale > compression",seed_rule="SHA256(master_seed|image_stem|feature), first 8 bytes; NumPy RNG",validation="All 46368 configurations on single annotated synthetic fixture; not calibrated real conditions"))
    write(out/"FMP_FEATURE_GENERATOR_AUDIT.csv",rows)
    default=load(D/"coverage_rules.json");covered={x for y in default["covered_levels"].values() for x in y}
    rules=verified_public(W3/"review","static_rules_by_leaf.csv")
    write_df(out/"STATIC_COVERAGE_RULES_BY_LEAF.csv",rules)
    def transform(p):
        text=p.read_text(encoding="utf-8-sig");node=ast.parse(text)
        cls={c.name:c for c in node.body if isinstance(c,ast.ClassDef)}
        albu=cls["Albumentations"];types={}
        for c in ast.walk(albu):
            if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and isinstance(c.func.value,ast.Name) and c.func.value.id=="A":
                for k in c.keywords:
                    if k.arg=="p":
                        try:types[c.func.attr]=ast.literal_eval(k.value)
                        except (ValueError,TypeError):pass
        hsv=ast.unparse(cls["RandomHSV"])
        return dict(sha256=sha(p),transforms=types,hsv_value_multiplier="lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(dtype)" in hsv,hsv_uniform_draw="np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain]" in hsv)
    paths={"8.4.33":RUN/"cv261207/cv261207_supervisor_compliance_20261109T121122_70d953f1/sources/ultralytics_8.4.33_augment.py","8.4.61":ROOT/".venv/Lib/site-packages/ultralytics/data/augment.py","8.4.210":ROOT/".venv_rq4/Lib/site-packages/ultralytics/data/augment.py"}
    results={k:transform(p) for k,p in paths.items()}
    required={"Blur":.01,"MedianBlur":.01,"ToGray":.01,"CLAHE":.01,"RandomBrightnessContrast":0.,"RandomGamma":0.,"ImageCompression":0.}
    a=[]
    for version,r in results.items():
        for k in sorted(required):
            a.append(dict(version=version,attribute=k,observed=r["transforms"].get(k,"Unavailable"),plan_value=required[k],source_sha256=r["sha256"],scope="Source default only; actual historical Albumentations activation unverified"))
        a.append(dict(version=version,attribute="HSV value multiplier without additive offset",observed=r["hsv_value_multiplier"] and r["hsv_uniform_draw"],plan_value=True,source_sha256=r["sha256"],scope="Code semantics"))
    for v,env in [("8.4.61",".venv"),("8.4.210",".venv_rq4")]:
        p=ROOT/env/"Lib/site-packages/ultralytics/cfg/default.yaml";cfg=yaml.safe_load(p.read_text(encoding="utf-8"))
        for k in ("hsv_v","scale","mosaic","shear","perspective","mixup","copy_paste"):a.append(dict(version=v,attribute=k,observed=cfg.get(k,"Unavailable"),plan_value={"hsv_v":.4,"scale":.5,"shear":0,"perspective":0}.get(k,""),source_sha256=sha(p),scope="Installed default; not execution log"))
    write(out/"AUGMENTATION_SOURCE_COMPARISON.csv",a)
    recipes=load(PLAN/"frozen_recipe_sources.json")["ALL_FIVE_TARGETED"];rr=[]
    for k,v in recipes["families"].items():rr.append(dict(augmentation=k,recipe_json=json.dumps(v,sort_keys=True),selection_order=recipes["order"].index(k)+1,scope="Executed stochastic static-gap strategy; not learned adaptive policy",source_sha256=sha(PLAN/"frozen_recipe_sources.json")))
    write(out/"TARGETED_AUGMENTATION_RECIPES.csv",rr)
def detector_audit(out,q,v):
    p=verified_public(W3/"review","full_validation_profiles.csv")
    v548=verified_public(W3/"reproduce_20261125T134035_61c7c6f2","validation_metrics.csv")
    option=verified_public(W3/"reproduce_20261125T142040_7a322c8d","inference_options.csv")
    review_manifest=W3/"review"
    rr=[];roster={r["D"]:r for r in read(ROSTER)}
    for d,g in q.groupby("D"):
        r=g.iloc[0];assert len(g)==200 and g.checkpoint_sha256.nunique()==1
        wt=ROOT/roster[d]["weight_path"];assert sha(wt)==r.checkpoint_sha256
        param=v548[v548.checkpoint_sha256==r.checkpoint_sha256]
        params=int(param.parameters.iloc[0]) if len(param) else "Unavailable"
        assert not len(param) or param.parameters.nunique()==1
        c=option[(option.checkpoint_sha256==r.checkpoint_sha256)&(option.resolution==r.infer_px)&(option.precision==r.precision)&(option.strategy==r.strategy)&(option.postprocessing==r.postprocessing)&(option.preprocessing.fillna("None")==str(r.preprocessing if pd.notna(r.preprocessing) else "None"))&(option.TTA==bool(r.tta))]
        source="Unavailable";gflops="Unavailable";scope="No exact matching compute profile; no GPU rerun"
        if len(c):
            gflops=float(c.mean_GFLOPs_2xMAC.iloc[0]);source="inference_options.csv";scope="Val548 exact setting measured/profiler; image-dependent SAHI mean"
        elif r.precision=="FP32" and r.strategy=="FullFrame" and r.postprocessing=="NMS" and not bool(r.tta) and pd.isna(r.preprocessing):
            m=v548[(v548.checkpoint_sha256==r.checkpoint_sha256)&(v548.resolution==r.infer_px)]
            if len(m):gflops=float(m.GFLOPs_2xMAC.iloc[0]);source="validation_metrics.csv";scope="Val548 same checkpoint and inference setting"
        if source=="Unavailable" and r.strategy=="FullFrame" and r.postprocessing=="NMS" and not bool(r.tta) and pd.isna(r.preprocessing):
            m=p[(p.checkpoint_sha256==r.checkpoint_sha256)&(p.resolution==r.infer_px)&(p.precision==r.precision)]
            if len(m):gflops=float(m.gflops_2xmac.iloc[0]);source="full_validation_profiles.csv";scope="Val548 fixed setting"
        # Full 20 D cases evaluated on the same 4060 raw-BGR protocol.
        x=v[(v.D==d)&v.validation_P.isin(["V05","V11"])]
        assert len(x)==2
        memory=[];reserve=[];receipts=[]
        for a in x.itertuples():
            t=load(EXEC/"pairs"/a.cell_id/"timing.json")
            if "peak_allocated_bytes" in t:memory.append(float(t["peak_allocated_bytes"])/2**20)
            if "peak_reserved_bytes" in t:reserve.append(float(t["peak_reserved_bytes"])/2**20)
            receipts.append(a.receipt_sha256)
        rr.append(dict(D=d,model=r.model,model_id=r.model_id,checkpoint_sha256=r.checkpoint_sha256,train_px=int(r.train_px),infer_px=int(r.infer_px),precision=r.precision,strategy=r.strategy,postprocessing=r.postprocessing,preprocessing=r.preprocessing if pd.notna(r.preprocessing) else "None",tta=bool(r.tta),actual_base_cells=len(g),actual_UAV10_full20_cells=len(x),checkpoint_parameters=params,parameter_source="validation_metrics.csv" if len(param) else "Unavailable",GFLOPs_2xMAC=gflops,GFLOPs_source=source,GFLOPs_scope=scope,RTX4060_mean_cached_latency_V05_ms=float(x[x.validation_P=="V05"].latency_ms.iloc[0]),RTX4060_mean_cached_latency_V11_ms=float(x[x.validation_P=="V11"].latency_ms.iloc[0]),max_PyTorch_allocated_MiB=max(memory) if memory else "Unavailable",max_PyTorch_reserved_MiB=max(reserve) if reserve else "Unavailable",native_TensorRT_memory="Unavailable" if d=="D11" else "Not applicable",receipt_sha256_pair="|".join(receipts),memory_scope="PyTorch allocator only; excludes other/native GPU allocations",runtime_scope="UAV10 RTX4060 BGR, two P; historical mixed timings not pooled"))
    write(out/"FINAL_MODEL_AUDIT.csv",rr);write(out/"RQ1_MODEL_AUDIT.csv",rr)
def oracle_counts(out,q,v):
    for t in TH:
        lo=q.tiny_ci_low*100;hi=q.tiny_ci_high*100;ll=q.latency_ci_low_ms;lh=q.latency_ci_high_ms
        a=np.where(hi<t,"FAIL",np.where(lo>=t,"PASS","UNCERTAIN"))
        j=np.where((hi<t)|(ll>100),"FAIL",np.where((lo>=t)&(lh<=100),"PASS","UNCERTAIN"))
        assert (a==q[f"ap_only_tiny{t}"]).all() and (j==q[f"decision_tiny{t}"]).all()
        q[f"AP_{t}"]=a;q[f"JOINT_{t}"]=j
        v[f"AP_{t}"]=np.where(v.actual_tiny_high_pct<t,"FAIL",np.where(v.actual_tiny_low_pct>=t,"PASS","UNCERTAIN"))
        v[f"JOINT_{t}"]=np.where((v.actual_tiny_high_pct<t)|(v.latency_ci_low_ms>100),"FAIL",np.where((v.actual_tiny_low_pct>=t)&(v.latency_ci_high_ms<=100),"PASS","UNCERTAIN"))
        assert (v[f"AP_{t}"]==v[f"actual_AP_only_state{t}"]).all() and (v[f"JOINT_{t}"]==v[f"actual_device_joint_state{t}"]).all()
    rows=[];gaps=[]
    def count(scope,df,P,expected):
        for t in TH:
            for method in ("AP","JOINT"):
                st=df[f"{method}_{t}"];c=Counter(st)
                rows.append(dict(scope=scope,threshold=t,oracle=method,cells=len(df),PASS=c["PASS"],FAIL=c["FAIL"],UNCERTAIN=c["UNCERTAIN"],latency_only_FAIL=int(((df[f"AP_{t}"]!="FAIL")&(df[f"JOINT_{t}"]=="FAIL")).sum()) if method=="JOINT" else "",timing_scope="BASE mixed hardware/cache descriptive" if scope.startswith("BASE") else "UAV10 same RTX4060 BGR"))
                states=[]
                for _,g in df.groupby(P):
                    s=g[f"{method}_{t}"]
                    assert len(s)==expected
                    states.append("COVERED" if (s=="PASS").any() else "GAP" if (s=="FAIL").all() else "UNCERTAIN")
                z=Counter(states)
                gaps.append(dict(scope=scope,threshold=t,oracle=method,P=len(states),D=expected,COVERED=z["COVERED"],GAP=z["GAP"],UNCERTAIN=z["UNCERTAIN"],scope_limit="Observed D subset; no full FM_D population prevalence"))
    count("BASE200P_20D",q,"p_slot",20);count("BASE200P_4D",q[q.D.isin(D4)],"p_slot",4)
    u=q[q.prevalence_sample==True];assert u.p_slot.nunique()==100
    count("BASE_UNIFORM100P_20D",u,"p_slot",20)
    count("UAV10_12P_DUAL",v[v.experiment=="A"],"validation_P",2)
    count("UAV10_FULL20_TWO_CASES",v[v.validation_P.isin(["V05","V11"])],"validation_P",20)
    write(out/"FINAL_ORACLE_AUDIT.csv",rows);write(out/"FINAL_GAP_COUNT.csv",gaps)
    cols=["p_slot","p_features","D","model","infer_px","precision","strategy","checkpoint_sha256","source_receipt_sha256","predictions_sha256","tiny_map50_95","all_map50_95","small_map50_95","medium_map50_95","large_map50_95","tiny_ci_low","tiny_ci_high","latency_ms",*[f"{m}_{t}" for m in ("AP","JOINT") for t in TH]]
    q[cols].to_csv(out/"BASE_4000_AUDITED_METRICS.csv",index=False)
    # Static conditional counts separated from measured state per pair.
    covered={x for y in load(D/"coverage_rules.json")["covered_levels"].values() for x in y}
    q["static_group"]=q.p_features.map(lambda x:"STATIC_COVERED" if set(x.split("|"))<=covered else "STATIC_GAP")
    vals=[]
    for t in TH:
        for method in ("AP","JOINT"):
            for label,g in q.groupby("static_group"):
                c=Counter(g[f"{method}_{t}"])
                vals.append(dict(threshold=t,oracle=method,static_group=label,n=len(g),PASS=c["PASS"],FAIL=c["FAIL"],UNCERTAIN=c["UNCERTAIN"]))
    write(out/"STATIC_EMPIRICAL_RELATION.csv",vals)
def prediction(out,q,v):
    folds=pd.read_csv(U8/"GROUP_FOLDS.csv");assert len(folds)==200 and folds.groupby("fold").size().eq(40).all()
    assert set(folds.p_slot)==set(q.p_slot)
    oof=pd.read_csv(U8/"OUT_OF_FOLD_PREDICTIONS.csv")
    m=oof.merge(folds[["p_slot","fold"]],on="p_slot",suffixes=("","_check"))
    assert (m.fold==m.fold_check).all() and m.groupby("p_slot").fold.nunique().eq(1).all()
    frozen_model=load(U8/"prediction_summary.json")["model_sha256"]
    assert sha(U8/"FROZEN_MODEL.joblib")==frozen_model and v.model_sha256.eq(frozen_model).all()
    # The original checked OOF baseline table from UAV-10 is retained verbatim.
    source=FROZEN/"BASELINE_PREDICTIVE_COMPARISON.csv";cv=pd.read_csv(source)
    cv["source_sha256"]=sha(source)
    cv.to_csv(out/"RQ2_PREDICTION_AUDIT.csv",index=False);cv.to_csv(out/"FINAL_PREDICTION_AUDIT.csv",index=False)
    conf=out/"RQ2_CONFUSION_MATRICES";conf.mkdir(exist_ok=True)
    for n in ("BASELINE_CONFUSION_MATRICES.csv",):
        pd.read_csv(FROZEN/n).to_csv(conf/n,index=False)
    pd.read_csv(U10/"CONFUSION_MATRICES.csv").to_csv(conf/"UAV08_UAV10_CONFUSION_MATRICES.csv",index=False)
    for n in ("PREDICTION_METRICS.csv","THRESHOLD_CONFUSIONS_SUMMARY.csv","NEAR_ZERO_PREDICTION.csv","FULL20D_GAP_VALIDATION.csv","PRUNING_INDEPENDENT_CHECK.csv","DETECTOR_RECOMMENDATION_REGRET.csv","FINAL_PREDICTION_ERRORS.csv"):
        pd.read_csv(U10/n).to_csv(out/n,index=False)
    # Fitted leaf IDs are not fold-specific rules: only score the frozen tree on held-out configurations.
    rules=pd.read_csv(out/"RQ2_FAILURE_RULES.csv");combined=pd.read_csv(U10/"COMBINED_40_CELL_PREDICTION_RESULTS.csv")
    evidence=[]
    for r in rules.itertuples():
        for cohort,g in [("UAV08_UAV10_dual40",combined),("UAV10_60_including_case_cells",v)]:
            h=g[g.candidate_rule==r.rule_id]
            evidence.append(dict(rule_id=r.rule_id,cohort=cohort,predicted_state=r.predicted_state,n_cells=len(h),n_P=h.validation_P.nunique(),correct=int((h.actual_device_joint_state10==r.predicted_state).sum()),accuracy=float((h.actual_device_joint_state10==r.predicted_state).mean()) if len(h) else "Unavailable",actual_PASS=int((h.actual_device_joint_state10=="PASS").sum()),actual_FAIL=int((h.actual_device_joint_state10=="FAIL").sum()),actual_UNCERTAIN=int((h.actual_device_joint_state10=="UNCERTAIN").sum()),scope="Frozen full-training tree; held configuration only; 60 and 40 overlap and must not be pooled"))
    write(out/"FAILURE_RULE_HELDOUT_SUPPORT.csv",evidence)
    r=rules.merge(pd.DataFrame(evidence).query("cohort=='UAV08_UAV10_dual40'")[["rule_id","n_cells","n_P","correct","accuracy"]],on="rule_id",how="left")
    r.to_csv(out/"FINAL_FAILURE_RULES.csv",index=False)
    dump=dict(folds=5,unique_P=len(folds),P_each_fold=40,OOF_rows_checked=len(m),original_model_sha256=frozen_model,model_changed=False,training_set="BASE4000 only",scope="Frozen tree/rules and classifier checked; no new training")
    (out/"PREDICTION_ACCEPTANCE.json").write_text(json.dumps(dump,indent=2))
def main(out):
    q=pd.read_csv(BASE/"verified_measured_matrix.csv");v=pd.read_csv(U10/"FINAL_60_CELL_RESULTS.csv")
    assert len(q)==4000 and len(v)==60 and q.groupby("p_slot").D.nunique().eq(20).all()
    feature_map(out);detector_audit(out,q,v);oracle_counts(out,q,v);prediction(out,q,v)
    head=subprocess.check_output(["git","-C",str(ROOT/"main"),"rev-parse","HEAD"],text=True).strip()
    porcelain=subprocess.check_output(["git","-C",str(ROOT/"main"),"status","--porcelain"],text=True)
    (out/"GIT_PROVENANCE.json").write_text(json.dumps(dict(HEAD=head,dirty=bool(porcelain.strip()),tracked_source_commit="HEAD; uncommitted experiment files are separately SHA-bound",push_performed=False),indent=2))
    print("Final model/oracle/prediction data audit completed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
