"""Read-only planning and reuse admission for a genuine one-epoch study."""
import argparse,csv,hashlib,json,zipfile,shutil
from pathlib import Path
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader
from flamapy.metamodels.bdd_metamodel.transformations.fm_to_bdd import FmToBDD
from flamapy.metamodels.bdd_metamodel.operations.bdd_configurations import BDDConfigurations
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"datasets/local_runs"
W5=BASE/"uav_05_evaluation"
MATRIX=W5/"campaign_4000_complete_20261204T163459Z/verified_measured_matrix.csv"
BOUND=BASE/"uav_06_gap_analysis/boundary_feasibility_20261205_accepted"
VM=BASE/"vm48_formal_rq4"
PKG=VM/"vm48_formal_rq4_package_cpu_20261117T210445_36001a64"
T=(3,5,7,10)
FAMILIES=("NoiseAug","MotionBlurAug","ExposureAug","JPEGAug","HazeAug")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,rows):
    with p.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify(p):
    for line in (p/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        h,n=line.split(maxsplit=1)
        assert sha(p/n.strip())==h,(p,n)
def main(out):
    verify(MATRIX.parent);verify(BOUND)
    out.mkdir(parents=True,exist_ok=False)
    rows=read(MATRIX);assert len(rows)==len(set(r["pair_id"] for r in rows))==4000
    by={(r["p_slot"],r["D"]):r for r in rows}
    weights={r["D"]:r for r in read(W5/"testdev_101p_5d/plans/200p20d_design_v5_two1536/detectors_20.csv")}
    for D in ("D02","D04"):assert sha(ROOT/weights[D]["weight_path"])==weights[D]["checkpoint_sha256"]
    control=VM/"vm48_formal_rq4_d4_noise_jpeg_epoch1_20261128T052031_fd10a390/CONTROL"
    guided=VM/"vm48_formal_rq4_d4_noise_jpeg_epoch1_testdev_20261128T092251_4067fe9d/NOISE_JPEG"
    audit=[]
    for folder in (control,guided):
        protocol=obj(folder/"protocol.json");rec=obj(folder/"training_acceptance.json")
        ck=rec["selected_checkpoint"];assert sha(Path(ck["path"]))==ck["sha256"]
        init=protocol["initialization"];assert sha(Path(init["path"]))==init["sha256"]
        args=protocol["args"]
        assert rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471
        audit.append(dict(source=str(folder),model=protocol["architecture"],train_px=args["imgsz"],completed_epochs=rec["completed_epochs"],planned_schedule_epochs=args["epochs"],seed=args["seed"],strategy=protocol["arm"],checkpoint_sha256=ck["sha256"],init_sha256=init["sha256"],lr0=args["lr0"],warmup_epochs=args["warmup_epochs"],train_count=len(protocol["train"]),val_count=len(protocol["development"]),decision="REFERENCE_ONLY",reason="100-epoch schedule stopped at epoch 1; not genuine one-epoch schedule; Noise+JPEG also outside requested single/five arms"))
    historical=[
        ("VM37","YOLO26s",960,10,42,"CONTROL/ALL_FIVE",BASE/"vm37_yolo26_rq4/vm37_yolo26_rq4_pilot960_summary_cpu_20261114T202754_a23c920f/configuration_metrics.csv"),
        ("VM39","YOLO26s",960,10,"42/43/44","CONTROL/Gaussian",BASE/"vm39_multi_seed_confirmation/vm39_multi_seed_confirmation_confirmation_20261115T095834_9623ace0/configuration_metrics.csv"),
        ("VM43","YOLO26s",960,10,42,"limited external evaluation",BASE/"vm43_external_pilot/vm43_external_pilot_execution_20261116T222929_46c7e0ba/final_acceptance.json"),
        ("VM48 Motion","YOLO26s",960,10,45,"CONTROL/MOTION_TARGETED",VM/"motion_targeted_seed45_execution_20261118T210143_5ada2476/configuration_metrics.csv"),
        ("P69 epoch10","YOLO26s",1280,10,42,"Noise+JPEG continuation",VM/"vm48_formal_rq4_p69_epoch10_testdev_20261129T064346_7ddc3e24/epoch10_comparison.csv")]
    for name,model,res,ep,seed,strategy,path in historical:
        assert path.is_file()
        audit.append(dict(source=str(path),model=model,train_px=res,completed_epochs=ep,planned_schedule_epochs="SEE_SOURCE",seed=seed,strategy=strategy,checkpoint_sha256="SEE_SOURCE",init_sha256="SEE_SOURCE",lr0="SEE_SOURCE",warmup_epochs="SEE_SOURCE",train_count=6471,val_count=548,decision="REFERENCE_ONLY",reason="Different training resolution, epoch count, strategy or evaluation scope; source SHA256="+sha(path)))
    for D in ("D02","D04"):
        w=weights[D]
        audit.append(dict(source=str(ROOT/w["weight_path"]),model=w["model"],train_px=1280,completed_epochs="HISTORICAL",planned_schedule_epochs="SEE_CATALOG",seed="SEE_CATALOG",strategy="ORIGINAL",checkpoint_sha256=w["checkpoint_sha256"],init_sha256="SEE_CATALOG",lr0="SEE_CATALOG",warmup_epochs="SEE_CATALOG",train_count=6471,val_count=548,decision="REUSE_INITIALIZATION_AND_BASELINE",reason="Verified checkpoint matches 4000-cell baseline, not a new epoch1 arm"))
    write(out/"HISTORICAL_REUSE_AUDIT.csv",audit)
    archive=PKG/"VM48_formal_rq4_package.zip"
    recipe={}
    with zipfile.ZipFile(archive) as z:
        for strategy in ("ALL_FIVE_TARGETED",*("SINGLE_"+v for v in FAMILIES)):
            name="vm48_recipes/"+strategy+".json";recipe[strategy]=json.loads(z.read(name))
    (out/"frozen_recipe_sources.json").write_text(json.dumps(recipe,indent=2))
    uv=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
    fm=UVLReader(str(uv)).transform();leaves={f.name for f in fm.get_features() if not f.relations}
    catalog=[{k for k,v in c.elements.items() if v and k in leaves} for c in BDDConfigurations().execute(FmToBDD(fm).transform()).get_result()]
    assert len(catalog)==46368
    base=set(sum(obj(ROOT/"main/experiments/uav_03_fmd_static_gap/coverage_rules.json")["covered_levels"].values(),[]))
    rules=[]
    for leaf in sorted(leaves):
        fam=("NoiseAug" if leaf.startswith(("Gauss_","Shot_")) else "MotionBlurAug" if leaf.startswith("Motion_") else "ExposureAug" if leaf in {"Overexposed_strong","Underexposed_strong","LowLight"} else "JPEGAug" if leaf.startswith("JPEG_") else "HazeAug" if leaf.startswith("Haze_") else "")
        rules.append(dict(leaf=leaf,static_before="COVERED_PROXY" if leaf in base else "GAP",target_family=fam or "NONE",static_after="COVERED_CAPABILITY_PROXY" if leaf in base or fam else "GAP",scope="parameter hull capability, not pixel equivalence or empirical PASS"))
    write(out/"STATIC_GAP_MAPPING.csv",rules)
    cov=[]
    for s in ("CONTROL","ALL_FIVE_TARGETED",*("SINGLE_"+v for v in FAMILIES)):
        active=set() if s=="CONTROL" else set(FAMILIES) if s=="ALL_FIVE_TARGETED" else {s.removeprefix("SINGLE_")}
        eligible=base|{r["leaf"] for r in rules if r["target_family"] in active}
        n=sum(c<=eligible for c in catalog)
        cov.append(dict(strategy=s,legal_P=46368,static_covered_proxy=n,static_gap_proxy=46368-n,empirical_gap="NOT_MEASURED",coverage_definition="capability proxy; exact test strengths excluded; haze airlight differs"))
    write(out/"STATIC_COVERAGE_BEFORE_AFTER.csv",cov)
    groups={"Normal":[101],"mild":[162,166,181,182,186],"configuration_boundary":[163,183,187,188,191,189],"closure_candidate":[161,167,69,38,176,164],"severe_or_transfer_control":[185,66,200,198]}
    selected={f"PSET{i:03d}":g for g,items in groups.items() for i in items};assert len(selected)==22
    pmanifest=[]
    for p,g in selected.items():
        a=by[p,"D04"];b=by[p,"D02"]
        pmanifest.append(dict(P=p,group=g,p_id=a["p_id"],features=a["p_features"],recipe_json=a["numeric_recipe_json"],recipe_sha256=a["p_recipe_sha256"],render_seed=a["render_seed"],annotation_mode=a["annotation_mode"],dataset_sha256=a["dataset_sha256"],members_sha256=a["test_dev_members_sha256"],D02_original_AP_pct=100*float(b["all_map50_95"]),D02_original_Tiny_pct=100*float(b["tiny_map50_95"]),D04_original_AP_pct=100*float(a["all_map50_95"]),D04_original_Tiny_pct=100*float(a["tiny_map50_95"]),D02_pair_id=b["pair_id"],D04_pair_id=a["pair_id"],selection_status="RETROSPECTIVE_FROZEN_BEFORE_NEW_OUTCOMES"))
    write(out/"BOUNDARY_P_MANIFEST.csv",pmanifest)
    ab={"NoiseAug":[101,166,161,69,38,198],"MotionBlurAug":[101,185,66,200,186,189],"ExposureAug":[101,181,182,176,198,188],"JPEGAug":[101,162,167,69,189,185],"HazeAug":[101,186,191,66,200,162]}
    train=[];evalrows=[]
    # Epoch-one schedule is a separate proposed contract, not the old formal100 benchmark.
    old=obj(control/"protocol.json")
    args={k:old["args"][k] for k in ("optimizer","batch","imgsz","workers","amp","nbs","weight_decay","momentum","hsv_h","hsv_s","hsv_v","degrees","translate","scale","shear","perspective","flipud","fliplr","mosaic","mixup","copy_paste","deterministic")}
    args.update(epochs=1,lr0=.001,lrf=.1,warmup_epochs=.1,warmup_bias_lr=0.0,close_mosaic=0,cos_lr=True,resume=False)
    for D in ("D02","D04"):
        for seed in (42,43,44):
            schemes=["CONTROL","ALL_FIVE_TARGETED"]+(["SINGLE_"+f for f in FAMILIES] if D=="D02" and seed==42 else [])
            for strategy in schemes:
                aid=f"{D}_s{seed}_{strategy}";w=weights[D]
                t=dict(arm_id=aid,D=D,model=w["model"],seed=seed,strategy=strategy,epochs=1,initialization_path=w["weight_path"],initialization_sha256=w["checkpoint_sha256"],schedule_json=json.dumps({**args,"seed":seed},sort_keys=True),recipe_sha256=hashlib.sha256(json.dumps(recipe.get(strategy),sort_keys=True).encode()).hexdigest(),selection="FIXED_EPOCH1_EMA",stage=1 if seed==42 else 2,status="NEW_TRAINING_REQUIRED_BACKEND_NOT_ADMITTED")
                train.append(t)
                targets=selected if not strategy.startswith("SINGLE_") else [f"PSET{i:03d}" for i in ab[strategy.removeprefix("SINGLE_")]]
                for p in targets:
                    r=by[p,D]
                    evalrows.append(dict(arm_id=aid,reference_arm=f"{D}_s{seed}_CONTROL",P=p,p_id=r["p_id"],D=D,seed=seed,strategy=strategy,images=1610,infer_px=1280,precision="FP32",mode="FullFrame",original_pair_id=r["pair_id"],recipe_sha256=r["p_recipe_sha256"],dataset_sha256=r["dataset_sha256"],bootstrap_draws=200,status="PLANNED_NOT_MEASURED"))
    assert len(train)==17 and len(evalrows)==294
    for e in evalrows:
        assert any(q["arm_id"]==e["reference_arm"] and q["P"]==e["P"] for q in evalrows)
    write(out/"TRAINING_MANIFEST.csv",train);write(out/"MINIMAL_FOLLOWUP_PLAN.csv",evalrows)
    # Reuse sealed boundary tables, adding leave-one-D coverage and AP losses.
    for n in ("DETECTOR_PRUNING.csv","DEGRADATION_FAILURE_BOUNDARY.csv","RETRAINING_BENEFIT_BOUNDARY.csv","GAP_CLOSURE_FEASIBILITY.csv"):
        shutil.copyfile(BOUND/n,out/n)
    shutil.copyfile(BOUND/"RESOLUTION_BENEFIT_BOUNDARY.csv",out/"CONFIGURATION_BENEFIT_BOUNDARY.csv")
    Dlist=sorted({r["D"] for r in rows});P=sorted({r["p_slot"] for r in rows})
    detail=read(BOUND/"DETECTOR_DETAIL.csv")
    for d in detail:
        k=d["D"]
        for tau in T:
            d[f"remove_coverage_loss_{tau}"]=sum(by[p,k][f"decision_tiny{tau}"]=="PASS" and all(by[p,j][f"decision_tiny{tau}"]!="PASS" for j in Dlist if j!=k) for p in P)
        for a in ("all","tiny","small","medium","large"):
            loss=[max(float(by[p,j][a+"_map50_95"]) for j in Dlist)-max(float(by[p,j][a+"_map50_95"]) for j in Dlist if j!=k) for p in P]
            d[f"remove_max_{a}_loss_pp"]=100*max(loss);d[f"remove_mean_{a}_loss_pp"]=100*sum(loss)/len(loss)
    write(out/"DETECTOR_REMOVAL_DETAIL.csv",detail)
    # Historical point shortfalls and oracle transitions retain UNKNOWN where measurements are not comparable.
    hist=read(out/"RETRAINING_BENEFIT_BOUNDARY.csv")
    sf=[];trans=[]
    for r in hist:
        if r["area"]!="tiny":continue
        for tau in T:
            before=max(0,tau-float(r["before_AP_pct"]));after=max(0,tau-float(r["after_AP_pct"]))
            sf.append(dict(strategy=r["strategy"],seed=r["seed"],split=r["split"],condition=r["condition"],infer_px=r["infer_px"],threshold=tau,before_shortfall_pp=before,after_shortfall_pp=after,reduction_pct=(100*(before-after)/before if before else "NA"),comparator=r["comparator"]))
        trans.append(dict(strategy=r["strategy"],seed=r["seed"],split=r["split"],condition=r["condition"],threshold=10,before=r["state_before"],after=r["state_after"],confirmed_closure=r["confirmed_closure"],scope="historical stored oracle only"))
    write(out/"GAP_SHORTFALL.csv",sf);write(out/"GAP_TRANSITIONS.csv",trans)
    spec=dict(status="CPU_PLAN_AND_REUSE_AUDIT_COMPLETE_GPU_BLOCKED",new_training_arms=17,exact_epoch1_reusable_arms=0,original_baseline_reusable_cells=44,new_evaluation_cells=294,images=294*1610,train_manifest_count=len(old["train"]),val_manifest_count=len(old["development"]),matrix_sha256=sha(MATRIX),uvl_sha256=sha(uv),recipe_package_sha256=sha(archive),schedule=args,backend_gate="VM48 common48.plan_arm hard-requires epochs=100; genuine epoch1 executor, activation/step tests and fresh finite GPU resource admission are not yet passed",test_scope="LIMITED_TEST_DEV_BENCHMARK")
    (out/"summary.json").write_text(json.dumps(spec,indent=2))
    for n in ("detector_pruning.png","failure_boundary.png","training_benefit_matrix.png"):shutil.copyfile(BOUND/n,out/n)
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file()))
    print(json.dumps(spec,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
