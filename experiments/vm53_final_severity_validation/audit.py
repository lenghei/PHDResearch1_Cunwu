"""Reuse sealed fact-level and raw-receipt audits rather than replaying historical GPU experiments."""
from pathlib import Path
import argparse,json,hashlib,shutil
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];R=ROOT/"datasets/local_runs";V50=R/"vm50_final_research_closeout/final_closeout_20261207";V51=R/"vm51_parameter_severity/final_severity_20261208";PRE=R/"vm51_parameter_severity/followup_20261208T123400";COR=R/"vm51_parameter_severity/followup_20261208T123400_analysis_v2";V52=R/"vm52_external_validation/closeout_v2_20261208T133400";U10=R/"uav_10_final_validation/final_analysis_20261207";U8=R/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding="utf-8")
def check_seal(folder,n):
    checks={name.strip().lstrip("*"):h for h,name in (l.split(maxsplit=1) for l in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip())}
    p=folder/n;assert checks[n]==sha(p),(p,checks.get(n));return p
def main(out):
    rows=[]
    def add(id,split,images,configs,model,px,seed,epochs,metric,p,state,receipt):
        rows.append(dict(experiment=id,dataset=split,images_per_evaluation=images,configuration_cells=configs,model=model,imgsz=px,seed=seed,training_epochs=epochs,metrics=metric,result_path=p.relative_to(ROOT).as_posix(),source_sha256=sha(p),status=state,receipt_basis=receipt))
    matrix=R/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z/verified_measured_matrix.csv";a=pd.read_csv(matrix);assert len(a)==4000 and a.groupby("p_slot").D.nunique().eq(20).all() and a.images.eq(1610).all()
    b=load(check_seal(V50,"MATRIX_METRIC_BINDING.json"));assert b["verified"]==4000
    add("4000 primary","VisDrone Test-dev",1610,4000,"20D","mixed","mixed", "historical","native10 COCO + 200 image bootstrap",matrix,"VERIFIED","VM50 matrix metric binding, SHA "+sha(V50/"MATRIX_METRIC_BINDING.json"))
    old=R/"uav_05_evaluation/testdev_101p_5d/results/metrics.csv";df=pd.read_csv(old);assert len(df)>=500
    add("500 original plus P18","VisDrone Test-dev",1610,len(df),"5D","mixed","historical","historical","native10 AP",old,"HISTORICAL_REUSED","VM50 HISTORICAL_ACCEPTANCE and dedup; original P18 outside primary500")
    for n,expected,folder,id in [("FINAL_60_CELL_RESULTS.csv",60,U10,"UAV10 independent configuration"),("FINAL_20_CELL_RESULTS.csv",20,U8,"UAV08 independent configuration")]:
        p=folder/n;v=pd.read_csv(p);assert len(v)==expected;add(id,"VisDrone Test-dev",1610,len(v),"mixed","mixed","historic","historic","native10 AP CI",p,"VERIFIED","VM50 sealed prior analysis + raw receipt verification")
    for folder,n,id,k in [(V51,"FINAL_ACCEPTANCE.json","VM51 A supplement",30),(COR,"FINAL_ACCEPTANCE.json","VM51 follow-up",10)]:
        p=check_seal(folder,n);add(id,"VisDrone Test-dev",1610,k,"D04","1280","historical","historical","Tiny AP50:95",p,"VERIFIED","VM52 reconciliation; corrected 40P only D04")
    t=check_seal(V50,"FINAL_TRAINING_AUDIT.csv");arms=pd.read_csv(t);assert len(arms)==17 and arms.actual_epochs.eq(1).all() and arms.weights_verified.all()
    for x in arms.itertuples():
        add("RQ4 "+x.arm,"VisDrone Train",int(x.train_images),1,x.model,int(x.train_px),int(x.seed),1,"Training + final EMA",t,"VERIFIED_HISTORICAL_ONE_EPOCH",x.final_checkpoint_sha256)
    ar=R/"uav_07_static_gap_targeted_retraining/epoch1_combined_20261206/analysis/20261206T063138821305Z/EPOCH01_RESULTS_WITH_DEVICE.csv";e=pd.read_csv(ar);assert len(e[e.strategy!="ORIGINAL"])==189
    add("RQ4 post-training","VisDrone Test-dev",1610,189,"D02/D04",1280,"42/43/44",1,"AP50:95 + paired bootstrap",ar,"VERIFIED","VM50 RQ4_ACCEPTANCE; retained 17-arm audit")
    p=check_seal(V52,"UAVDT_EVALUATION_ACCEPTANCE.json");u=load(p);assert u["images"]==16592 and u["sequences"]==20 and u["gpu_supervisor"]["returncode"]==0
    for n in ["UAVDT_DATA_ADMISSION.json","UAVDT_SEQUENCE_PREDICTION_RECEIPTS.csv","FROZEN_UAVDT_PROTOCOL.json","OFFICIAL_EVALUATOR_PARITY.json","FINAL_EVIDENCE_INDEX.csv","FINAL_LOGICAL_MODEL_AUDIT.csv"]:
        check_seal(V52,n)
    add("VM52 UAVDT official DET","UAVDT full labeled DET test",16592,20,"D04",1280,"frozen","historical","Official-equivalent vehicle AP@.70",p,"VERIFIED","20 sequence receipts, original GT + ignore; not COCO")
    for i,name in [("P","uav_02_fmp/fm_p.uvl"),("D","uav_03_fmd_static_gap/fm_d.uvl")]:
        uv=ROOT/"main/experiments"/name;counts=pd.read_csv(V52/"FINAL_LOGICAL_MODEL_AUDIT.csv");rc=counts[counts.model=="FM_"+i].iloc[0];assert sha(uv)==rc.uvl_sha256
        add("FM_"+i,"logical",0,int(rc.valid_configurations),"FlamaPy","NA","NA","NA","SAT / BDD",uv,"VERIFIED","Accepted model audit and exact UVL SHA")
    pd.DataFrame(rows).to_csv(out/"EXPERIMENT_INVENTORY.csv",index=False,encoding="utf-8-sig")
    ck=pd.read_csv(check_seal(V52,"FINAL_D_MEASURED_ATTRIBUTES.csv"));ck=ck[ck.D.isin(["D02","D04"])].copy();manifest=pd.read_csv(PRE/"supplemental_freeze/FROZEN_MATCHED_PLAN.csv")
    baseplan=pd.read_csv(R/"uav_10_final_validation/frozen_20261207_v3/EXECUTION_PAIRS_LOCAL.csv")
    cp=[]
    for x in ck.itertuples():
        w=baseplan.loc[baseplan.D==x.D,"weight_path"].iloc[0];assert sha(Path(w))==x.checkpoint_sha256
        cp.append(dict(D=x.D,model=x.model,checkpoint_sha256=x.checkpoint_sha256,train_px=x.train_px,infer_px=x.infer_px,weight_path=w,source="Original 20D frozen plan; bytes verified"))
    for x in arms.itertuples():cp.append(dict(D=x.D,model=x.model,checkpoint_sha256=x.final_checkpoint_sha256,train_px=x.train_px,infer_px=1280,source="VM50 17-arm actual weight and receipts verified",arm=x.arm,seed=x.seed,training_epochs=x.actual_epochs))
    pd.DataFrame(cp).to_csv(out/"CHECKPOINT_INVENTORY.csv",index=False,encoding="utf-8-sig")
    (out/"DATA_PROVENANCE.md").write_text("# Data provenance\n\nVisDrone formal Test-dev uses the same 1,610 images and native10 evaluator, 200 shared image bootstrap. Previous Val548 is developmental only. VM52 UAVDT official DET 20 sequences, 16,592 frames, original annotated GT/ignore and shared vehicle class; prior full score and raw predictions reused. New P are configuration holdout, not independent images. Hardware here is RTX4060, not requested RTX5080. Original raw data and historical logs are preserved; no GPU repeat.\n",encoding="utf-8")
    (out/"MISSING_EXPERIMENTS.md").write_text("# Missing experiments / scope\n\nA and B new 100 P each pending. Historical singleton feature values are already observed: no new unseen singletons can be selected. Use matched background contrasts. No new YOLO retraining; formal 1280/100 epoch study and full original P reevaluation remain incomplete. UAVDT mapping to exact synthetic parameters and native10 Tiny joint oracle remains unsupported. UAVDT COCO-style supplemental AP may be computed only in explicit shared vehicle normalized area scope from original raw predictions.\n",encoding="utf-8")
    write(out/"AUDIT_ACCEPTANCE.json",dict(status="PASS_REUSE_WITH_LIMITATIONS",historical_matrix=4000,training_arms=17,post_training_cells=189,old_20=20,old_60=60,UAVDT_full=16592,verified_checkpoint_count=2,scope="Historical raw verification receipts inherited; new GPU execution requires fresh D04 preflight"))
    print("Historical inventory verified",len(rows),"records",flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
