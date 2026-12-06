"""Seal paper evidence without fitting models or running inference."""
import csv,json,hashlib,math,subprocess,collections,gzip
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; RUNS=ROOT/"datasets/local_runs"
CPU=RUNS/"uav_08_failure_prediction/final_prediction_20261206"
VAL=RUNS/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
BASE=RUNS/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
MERGE=RUNS/"uav_07_static_gap_targeted_retraining/epoch1_combined_20261206"
OUT=RUNS/"uav_08_failure_prediction/final_closeout_20261206"
REPORT=ROOT/"datasets/reportcn"
PLAN=Path("E:/ForStudy/PHD/资料/导师沟通记录/20261026/Research_plan_Cunwu_UAV_gap.pdf")
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,r):
    if not r:return
    with p.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)));w.writeheader();w.writerows(r)
def sealcheck(p):
    checks=[]
    for line in (p/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        h,n=line.split(maxsplit=1);f=p/n.strip().lstrip("*")
        checks.append(dict(run=p.name,file=n,expected=h,actual=sha(f) if f.is_file() else "",match=f.is_file() and sha(f)==h))
    return checks
def state(l,h,ll,lh,t):return "FAIL" if h<t or ll>100 else "PASS" if l>=t and lh<=100 else "UNCERTAIN"
def main():
    OUT.mkdir(parents=True,exist_ok=False);head=subprocess.check_output(["git","-C",str(ROOT/"main"),"rev-parse","HEAD"],text=True).strip()
    checks=[]
    for p in (BASE,CPU,MERGE,VAL):checks.extend(sealcheck(p))
    write(OUT/"SOURCE_SEAL_VERIFICATION.csv",checks)
    assert all(x["match"] for x in checks),"Source checksum mismatch"
    base=read(BASE/"verified_measured_matrix.csv")
    assert len(base)==len({(r["p_id"],r["D"]) for r in base})==4000
    hist=read(CPU/"HISTORICAL_EXPERIMENT_INDEX.csv")
    counts=collections.Counter(r["admission"] for r in hist)
    assert counts["EXACT_DUPLICATE_BASE"]==300 and counts["MATCHED_INTERVENTION_ONLY"]==194 and counts["REUSED_BASELINE_REFERENCE"]==21
    write(OUT/"FINAL_HISTORY_DEDUP.csv",[dict(admission=k,records=v,scope="Index records, not independent samples") for k,v in counts.items()])
    raw=[]
    for row in read(VAL/"frozen_pairs.csv"):
        f=VAL/"pairs"/row["cell_id"];rec=load(f/"COMPLETE.json")
        assert rec["status"]=="COMPLETE" and rec["images"]==1610
        for n,h in rec["sha256"].items():
            a=sha(f/n);raw.append(dict(cell=row["cell_id"],file=n,expected=h,actual=a,match=h==a))
        assert load(f/"configuration.json")["pair"]["checkpoint_sha256"]==row["checkpoint_sha256"]
        assert sha(Path(row["weight_path"]))==row["checkpoint_sha256"]
    assert len(raw)==160 and all(r["match"] for r in raw)
    write(OUT/"FINAL20_RAW_VERIFICATION.csv",raw)
    frozen={r["cell_id"]:r for r in read(CPU/"FROZEN_PREDICTIONS.csv")}
    cells=read(VAL/"FINAL_20_CELL_RESULTS.csv"); assert len(cells)==20
    assert sha(CPU/"FROZEN_PREDICTIONS.csv")==load(VAL/"protocol.json")["selection_sha256"]
    errors=[];sens=[];band=[.1,1,3,5,7,10]
    pred={(r["cell_id"],int(r["threshold_pct"])):r["predicted_state"] for r in read(VAL/"FROZEN_THRESHOLD_SENSITIVITY.csv")}
    for r in cells:
        if r["experiment"]!="A":continue
        f=frozen[r["cell_id"]]; assert r["checkpoint_sha256"]==f["checkpoint_sha256"]
        y=float(r["tiny_map50_95_pct"]);z=float(f["prediction_tiny_pct"])
        l,h,ll,lh=map(float,[r["actual_tiny_low_pct"],r["actual_tiny_high_pct"],r["latency_ci_low_ms"],r["latency_ci_high_ms"]])
        a,b=int(np.digitize(y,band)),int(np.digitize(z,band))
        errors.append(dict(**r,actual_tiny_pct=y,error_pp=z-y,absolute_error_pp=abs(z-y),band_correct=a==b,interval_contains=float(f["prediction_lower90_pct"])<=y<=float(f["prediction_upper90_pct"]),nearzero_1_correct=(y<1)==(z<1),nearzero_01_correct=(y<.1)==(z<.1),error_direction="OVER" if z>y else "UNDER",source_receipt=str(VAL/"pairs"/r["cell_id"]/"COMPLETE.json")))
        for t in (3,5,7,10):
            ap="FAIL" if h<t else "PASS" if l>=t else "UNCERTAIN"
            s=state(l,h,ll,lh,t); pr=pred[r["cell_id"],t]
            sens.append(dict(cell=r["cell_id"],P=r["p_features"],D=r["D"],threshold=t,predicted_joint=pr,actual_joint=s,joint_correct=pr==s,actual_ap_only=ap,predicted_point_pass=z>=t,actual_point_pass=y>=t,point_correct=(z>=t)==(y>=t),scope="Joint timing device-specific; point is not CI oracle"))
    write(OUT/"FINAL_PREDICTION_ERROR_ANALYSIS.csv",errors);write(OUT/"FINAL_THRESHOLD_VALIDATION.csv",sens)
    e=np.array([r["error_pp"] for r in errors]); summary=dict(n=len(e),MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e**2))),maximum=float(max(abs(e))),band_correct=sum(r["band_correct"] for r in errors),interval_contains=sum(r["interval_contains"] for r in errors),nearzero_1_correct=sum(r["nearzero_1_correct"] for r in errors))
    assert (summary["band_correct"],summary["interval_contains"],summary["nearzero_1_correct"])==(4,10,14)
    cv=[r for r in read(CPU/"GROUP_CV_METRICS.csv") if r["fold"]=="OOF" and r["method"] in ("Tree","RF")]
    write(OUT/"FINAL_GROUP_CV_METRICS.csv",cv)
    write(OUT/"FINAL_CONFUSION_MATRICES.csv",read(CPU/"CONFUSION_MATRICES.csv"))
    write(OUT/"FINAL_STATIC_ABLATION.csv",read(CPU/"STATIC_GAP_PREDICTIVE_VALUE.csv"))
    write(OUT/"FINAL_NEAR_ZERO_RESULTS.csv",read(CPU/"NEAR_ZERO_PREDICTION_RESULTS.csv"))
    rules=read(CPU/"FAILURE_RULES.csv");counts_rule=read(CPU/"UVL_RULE_COUNTS.csv")
    out=[]
    for r in rules:
        known=[x for x in errors if x["candidate_rule"]==r["rule_id"]]
        terms=json.loads(r["query"])
        out.append(dict(**r,P_conditions="; ".join(f"{x} {op} {v}" for x,op,v in terms if not x.startswith("D:")),D_conditions="; ".join(f"{x} {op} {v}" for x,op,v in terms if x.startswith("D:")),uvl_query=r["predicate"],heldout_rule_accuracy="NOT_ESTABLISHED_FIXED_FULL_DATA_RULE; OOF_TREE_METRICS_SEPARATE",new_cells=len(known),new_correct=sum(x["actual_device_joint_state10"]==r["predicted_state"] for x in known),new_cell_IDS="|".join(x["cell_id"] for x in known),logical_PD_count_4D=sum(int(x["valid_P_count"]) for x in counts_rule if x["rule_id"]==r["rule_id"] and x["D"] in ("D04","D09","D11","D19"))))
    write(OUT/"FINAL_FAILURE_RULES.csv",out)
    aug=[]; lookup={r["cell_id"]:r for r in cells}
    for g in read(VAL/"GUIDED_AUGMENTATION_VALIDATION.csv"):
        a,b=lookup[g["control_cell"]],lookup[g["guided_cell"]]
        fa,fb=VAL/"pairs"/a["cell_id"],VAL/"pairs"/b["cell_id"]
        with gzip.open(fa/"bootstrap_indices.npy.gz","rb") as f:ha=hashlib.sha256(f.read()).hexdigest()
        with gzip.open(fb/"bootstrap_indices.npy.gz","rb") as f:hb=hashlib.sha256(f.read()).hexdigest()
        assert ha==hb and a["gt_sha256"]==b["gt_sha256"]
        ca,cb=load(fa/"configuration.json"),load(fb/"configuration.json")
        assert ca["cache_manifest_sha256"]==cb["cache_manifest_sha256"]
        ba,bb=load(fa/"bootstrap.json"),load(fb/"bootstrap.json")
        dif=(np.asarray(bb["draws"]["values"]["tiny"]["map50_95"])-np.asarray(ba["draws"]["values"]["tiny"]["map50_95"]))*100
        delta=float(b["tiny_map50_95_pct"])-float(a["tiny_map50_95_pct"]);l,h=np.percentile(dif,[2.5,97.5])
        assert abs(delta-float(g["tiny_delta_pp"]))<1e-10
        for t in (3,5,7,10):
            def st(x):return state(*map(float,[x["actual_tiny_low_pct"],x["actual_tiny_high_pct"],x["latency_ci_low_ms"],x["latency_ci_high_ms"]]),t)
            aug.append(dict(P=g["validation_P"],features=g["features"],augmentation=g["recommendation"],threshold=t,control_cell=a["cell_id"],guided_cell=b["cell_id"],control_weight_sha=a["checkpoint_sha256"],guided_weight_sha=b["checkpoint_sha256"],control_tiny_pct=a["tiny_map50_95_pct"],guided_tiny_pct=b["tiny_map50_95_pct"],delta_pp=delta,ci_low_pp=l,ci_high_pp=h,control_state=st(a),guided_state=st(b),shortfall_reduction_pp=max(0,t-float(a["tiny_map50_95_pct"]))-max(0,t-float(b["tiny_map50_95_pct"])),confirmed_pair_closure=st(a)=="FAIL" and st(b)=="PASS",matched_indices_sha256=ha,source=str(VAL/"GUIDED_AUGMENTATION_VALIDATION.csv")))
    write(OUT/"FINAL_AUGMENTATION_EVIDENCE.csv",aug)
    evidence=[
      ("RQ1","Technical evidence","FM_P 25 leaves, 5 constraints, 46368 legal P; FM_D 34 leaves, 4 constraints, 635904 logical D","All physically runnable D not demonstrated",CPU/"FMP_BDD_CATALOG.json"),
      ("RQ2","Limited measured and held-configuration evidence","4000 pairs; grouped OOF; 16 new P-D; tree interactions","Same Test-dev images, rare PASS; fixed rules not independently validated at full coverage",OUT/"FINAL_FAILURE_RULES.csv"),
      ("RQ3","Limited scope","200P×20D empirical states; static feature ablation; BDD predicted regions","Mixed timing, predicted failure not measured full-space gap",BASE/"threshold_counts.csv"),
      ("RQ4","Exploratory matched intervention","17 one-epoch arms; 189 trained-weight cells; 2 new guided pairs","Not 100 epochs; same original 200P not fully reevaluated; platform/seed confounding; UAVDT blocked",OUT/"FINAL_AUGMENTATION_EVIDENCE.csv")]
    write(OUT/"FINAL_RQ1_RQ4_EVIDENCE.csv",[dict(RQ=k,status=s,evidence=e,limitation=l,source_path=str(p),source_sha256=sha(p)) for k,s,e,l,p in evidence])
    nums=[]
    def num(name,v,unit,source,model,n,run,script,scope):
        script=Path(script); status=subprocess.run(["git","-C",str(ROOT/"main"),"ls-files","--error-unmatch",str(script.relative_to(ROOT/"main"))],capture_output=True).returncode==0 if script.is_relative_to(ROOT/"main") else False
        nums.append(dict(metric=name,value=v,unit=unit,model=model,dataset="VisDrone2019-DET Test-dev" if "UVL" not in scope else "Logical FM_P",sample_count=n,run_id=run,source=str(source),source_sha256=sha(source),generator=str(script),generator_sha256=sha(script),git_HEAD=head,generator_tracked_at_checkout=status,scope=scope))
    for k,v in summary.items():num(k,v,"pp" if k in ("MAE","RMSE","maximum") else "count",OUT/"FINAL_PREDICTION_ERROR_ANALYSIS.csv","D04/D19",16,VAL.name,Path(__file__),"Measured held configurations")
    for r in cv:
        if r["feature_set"] not in ("M4","M5"):continue
        for k in ("accuracy","balanced_accuracy","macro_f1","PASS_precision","PASS_recall"):
            num(f'{r["feature_set"]}_{r["method"]}_{r["mode"]}_{r["threshold"]}_{k}',r[k],"fraction",CPU/"GROUP_CV_METRICS.csv",r["method"],r["n"],CPU.name,Path(__file__).with_name("predict.py"),"Grouped OOF")
    for r in aug:
        if r["threshold"]!=10:continue
        for k in ("control_tiny_pct","guided_tiny_pct","delta_pp","ci_low_pp","ci_high_pp"):
            num(r["P"]+"_"+k,r[k],"pp" if "pp" in k else "%",OUT/"FINAL_AUGMENTATION_EVIDENCE.csv","YOLOv8s T1280 Seed42",1610,VAL.name,Path(__file__),"Matched image bootstrap")
    write(OUT/"FINAL_PAPER_NUMBERS.csv",nums)
    figs=[]
    for folder,script in [(CPU,Path(__file__).with_name("figures.py")),(VAL,Path(__file__).with_name("postprocess20.py"))]:
        for p in sorted((folder/"figures").glob("*")):figs.append(dict(figure=p.name,path=str(p),sha256=sha(p),generator=str(script),generator_sha256=sha(script),git_HEAD=head,scope="Measured and prediction figures; read source captions",run_id=folder.name))
    write(OUT/"PAPER_FIGURE_MANIFEST.csv",figs)
    (OUT/"CLOSEOUT_SUMMARY.json").write_text(json.dumps(dict(summary=summary,verified_manifest_files=len(checks),verified_final_raw_files=len(raw),history_records=len(hist),primary_rows=4000,prior_exact_duplicates=300,final_cells=20,gpu_new=0,git_HEAD=head,plan_sha256=sha(PLAN),rule_fixed_heldout_limitation=True),indent=2))
    write(OUT/"PAPER_EVIDENCE_INDEX.csv",[dict(file=p.name,path=str(p),sha256=sha(p),generator=str(Path(__file__)),git_HEAD=head) for p in sorted(OUT.iterdir()) if p.is_file()])
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
