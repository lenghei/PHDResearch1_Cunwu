"""Seal the final evidence and export only safe Git-ready summaries and figures."""
import argparse,html,json,shutil,subprocess
from datetime import datetime,timezone
from pathlib import Path
from inventory import *
HERE=Path(__file__).resolve().parent
def main(out,publish=False):
    assert not (out/"SHA256SUMS.txt").exists()
    required=["FINAL_PARAMETER_SEVERITY_DICTIONARY.csv","FINAL_P_LEVEL_COVERAGE.csv","FINAL_P_FACTOR_EFFECTS.csv","FINAL_P_INTERACTION_EFFECTS.csv","FINAL_P_DOMINANT_FACTOR_ANALYSIS.csv","FINAL_D_PARAMETER_EFFECTS.csv","FINAL_P_D_INTERACTIONS.csv","FINAL_AP_PREDICTION_INTERVALS.csv","FINAL_GAP_BOUNDARIES.csv","FINAL_MODEL_COMPARISON.csv","FINAL_AUGMENTATION_BENEFITS.csv","FINAL_UAVDT_VALIDATION.md","FINAL_EXPERIMENT_REQUIREMENT.md","FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md","FINAL_RESEARCH_REPORT_CN.md","FINAL_RESEARCH_REPORT_EN.md","FINAL_PAPER_FIGURE_MANIFEST.csv","README_CN.md"]
    assert all((out/n).is_file() for n in required)
    fg=read(out/"FINAL_PAPER_FIGURE_MANIFEST.csv");assert len(fg)==33 and fg.figure.nunique()==11
    for q in fg.itertuples():
        assert sha(out/q.file)==q.sha256 and sha(out/q.data)==q.data_sha256
    inv=load(out/"INVENTORY_ACCEPTANCE.json");sup=load(out/"SUPPLEMENTAL_ACCEPTANCE.json");s=sup["supervisor"]
    assert inv["primary"]==4000 and inv["P"]==200 and inv["D"]==20 and inv["independent"]==80 and inv["bootstrap_content_id_count"]==1 and inv["image_ID_order_count"]==1
    assert 0<=sup["accepted"]<=sup["planned"]<=40
    head=subprocess.check_output(["git","-C",str(ROOT/"main"),"rev-parse","HEAD"],text=True).strip()
    started=datetime.fromtimestamp(out.stat().st_ctime,timezone.utc);ended=datetime.now(timezone.utc)
    meta=dict(status="COMPLETE_WITH_SCIENTIFIC_LIMITATIONS",run=out.name,started_utc=started.isoformat(),sealed_utc=ended.isoformat(),elapsed_hours=(ended-started).total_seconds()/3600,hard_limit_hours=48,primary_pairs=4000,old_independent_pairs_preserved=80,new_training_epochs=0,additional_P=sup["accepted"],additional_D=1,new_P_D_cells=sup["accepted"],new_image_evaluations=sup["image_evaluations"],supervisor_gpu_wall_seconds=s.get("worker_wall_seconds"),peak_temp_C=s.get("peak_temp_C"),stop_reason=s.get("stop_reason"),GPU_limit_seconds=28800,no_retry=True,original_threshold_pct=10,sensitivity_pct=[3,5,7],figures=11,figure_files=33,UAVDT="BLOCKED",git_HEAD=head,git_push=False)
    jsonout(out/"FINAL_ACCEPTANCE.json",meta)
    links="".join("<li><a href='"+n+"'>"+n+"</a></li>" for n in required)
    cards="".join(f'<section><h2>{html.escape(q.figure+" "+Path(q.file).stem.split("_",1)[1].replace("_"," "))}</h2><img loading="lazy" src="{html.escape(q.file)}"><p>{html.escape(q.caption)}</p><p><a href="{html.escape(q.data)}">Source CSV</a> · <a href="{q.file.replace(".png",".pdf")}">PDF</a> · <a href="{q.file.replace(".png",".svg")}">SVG</a></p></section>' for q in fg.itertuples() if q.file.endswith(".png"))
    (out/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>UAV-GAP severity and interaction closeout</title><style>body{font:16px system-ui;background:#f4f6fa;color:#21334b}main{max-width:1280px;margin:auto;padding:28px}section{background:white;border:1px solid #dce4ed;border-radius:8px;margin:24px 0;padding:20px}img{width:100%;height:auto}a{color:#006B87}li{margin:5px 0}</style><main><h1>UAV-GAP | Severity and interactions</h1><p>Original 200 P × 20 D; "+str(sup["accepted"])+" additional D04 matched-corner cells only. Primary 10% Tiny AP; 3/5/7 sensitivity. No new training. Config holdout ≠ independent image holdout.</p><h2>Evidence</h2><ul>"+links+"</ul>"+cards+"</main></html>",encoding="utf-8")
    src=[FMP,ROOT/"main/experiments/uav_03_fmd_static_gap/fm_d.uvl",ROOT/"main/experiments/uav_02_fmp/render_bindings.json",BASE/"verified_measured_matrix.csv",U8/"FMP_BDD_CATALOG.json",U8/"GROUP_FOLDS.csv",U8/"FROZEN_MODEL.joblib",U8/"HISTORICAL_EXPERIMENT_INDEX.csv",CLOSE/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv",VM50/"SHA256SUMS.txt",VM50/"FINAL_GAP_TRANSITIONS.csv",VM50/"FINAL_TRAINING_AUDIT.csv",VM50/"UAVDT_ADMISSION.json",VM50/"UAVDT_CONDITION_INVENTORY.csv",U10/"FINAL_60_CELL_RESULTS.csv",U10/"COMBINED_40_CELL_PREDICTION_RESULTS.csv",U10/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv",U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv",U8EXEC/"FINAL_20_CELL_RESULTS.csv"]
    master=read(out/"MASTER_EVIDENCE_INDEX.csv")
    index=[dict(kind="SOURCE",file=str(x),sha256=sha(x),bytes=x.stat().st_size,scope="Retained historical input",git_HEAD=head) for x in src]
    for q in master.itertuples():index.append(dict(kind="RAW_RECEIPT",file=str(Path(q.source_path)/"COMPLETE.json"),sha256=q.source_receipt_sha256,bytes="",scope=f"{q.cohort} {q.P} {q.D}; individual prediction/GT/bootstrap hashes bound in MASTER_EVIDENCE_INDEX",git_HEAD=head))
    for p in sorted(HERE.glob("*")):
        if p.is_file():index.append(dict(kind="CODE",file=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size,scope="Current source, uncommitted unless otherwise verified",git_HEAD=head))
    for p in sorted(out.rglob("*")):
        if p.is_file() and not ("supplemental_execution" in p.parts and "pairs" in p.parts):
            index.append(dict(kind="OUTPUT",file=p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size,scope="Current Run; raw pair receipts separately indexed",git_HEAD=head))
    save(index,out/"FINAL_EVIDENCE_INDEX.csv")
    def seal(p):
        fs=sorted(f for f in p.rglob("*") if f.is_file() and f.name!="SHA256SUMS.txt")
        (p/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.relative_to(p).as_posix()}\n" for f in fs),encoding="utf-8");return len(fs)
    if publish:
        public=ROOT/"main/reports/results/vm51_parameter_severity"/out.name;public.mkdir(parents=True,exist_ok=False)
        keeplist=["FINAL_PARAMETER_SEVERITY_DICTIONARY.csv","FINAL_P_LEVEL_COVERAGE.csv","PRIORITY_INTERACTION_SUMMARY.csv","FINAL_MODEL_COMPARISON.csv","D_CONFIGURATION_BENEFITS.csv","D_PARETO_ANALYSIS.csv","FINAL_GAP_BOUNDARIES.csv","GAP_PASS_FAIL_UNCERTAIN.csv","FINAL_AUGMENTATION_BENEFITS.csv","UAVDT_SEVERITY_MAPPING.csv","SUPPLEMENTAL_MEASURED_STATUS.csv","FINAL_RESEARCH_REPORT_EN.md","FINAL_ACCEPTANCE.json","FINAL_PAPER_FIGURE_MANIFEST.csv"]
        if (out/"SUPPLEMENTAL_PREDICTION_SUMMARY.csv").is_file():keeplist.append("SUPPLEMENTAL_PREDICTION_SUMMARY.csv")
        for n in keeplist:shutil.copy2(out/n,public/n)
        shutil.copytree(out/"figures",public/"figures")
        (public/"README.md").write_text("# Parameter-severity and interaction evidence\n\nOriginal 4,000-cell matrix was not repeated. The supplements are D04-only. See the English factual report and source CSVs under figures; raw predictions and private source paths remain local.\n",encoding="utf-8")
        snapshot=dict(ExperimentID="vm51_parameter_severity",RunID=out.name,status=meta["status"],files={"summary.json":dict(images_per_condition=1610,primary_pairs=4000,new_cells=sup["accepted"],new_image_evaluations=sup["image_evaluations"],new_training_epochs=0)})
        jsonout(public/"snapshot.json",snapshot)
        jsonout(public/"manifest.json",dict(ExperimentID="vm51_parameter_severity",RunID=out.name,status=meta["status"],schema=2,bundle="snapshot.json",SHA256=sha(public/"snapshot.json"),files={p.name:sha(p) for p in public.glob("*") if p.is_file()}))
        print("Public local summary sealed",seal(public))
        for n in ["FINAL_RESEARCH_REPORT_CN.md","FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md","FINAL_EXPERIMENT_REQUIREMENT.md","FINAL_UAVDT_VALIDATION.md","P_SEVERITY_MAPPING.md"]:
            dest=ROOT/"datasets/reportcn"/("VM51_"+n);assert not dest.exists()
            shutil.copy2(out/n,dest)
    print("Local Run sealed",seal(out),"files",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--publish-local",action="store_true");a=p.parse_args();main(a.out,a.publish_local)
