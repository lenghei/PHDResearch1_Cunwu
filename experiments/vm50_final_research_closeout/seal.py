"""Finalize SHA-indexed evidence and optionally publish safe, compact local Git-ready summaries."""
import argparse,json,shutil,html
from pathlib import Path
from datetime import datetime,timezone
from raw_audit import ROOT,RUN,BASE,CLOSE,U08,sha,load,read,write
HERE=Path(__file__).resolve().parent
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
FROZEN=RUN/"uav_10_final_validation/frozen_20261207_v3"
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
E7=RUN/"uav_07_static_gap_targeted_retraining"
def main(out,publish=False):
    if (out/"SHA256SUMS.txt").exists():raise RuntimeError("Already sealed; never overwrite")
    required=["FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md","FINAL_RQ1_RQ4_STATUS.csv","FINAL_ORACLE_AUDIT.csv","FINAL_MODEL_AUDIT.csv","FINAL_PREDICTION_AUDIT.csv","FINAL_FAILURE_RULES.csv","FINAL_GAP_COUNT.csv","FINAL_GAP_TRANSITIONS.csv","FINAL_UAVDT_REAL_DATA_AUDIT.md","FINAL_TRAINING_AUDIT.csv","FINAL_PAPER_NUMBERS.csv","FINAL_REFERENCE_AUDIT.csv","FINAL_FIGURE_MANIFEST.csv","README_CN.md","FINAL_SUPERVISOR_REPORT_CN.md","FINAL_SUPERVISOR_REPORT_EN.md","CV_RECOMPUTATION_ACCEPTANCE.json"]
    absent=[n for n in required if not (out/n).is_file()]
    if absent:raise RuntimeError("Missing required evidence: "+str(absent))
    fig=read(out/"FINAL_FIGURE_MANIFEST.csv");assert len(fig)==30 and len({r["figure"] for r in fig})==10
    for r in fig:
        assert sha(out/r["file"])==r["sha256"] and sha(out/r["data"])==r["data_sha256"]
    raw=load(out/"RAW_RECEIPT_VERIFICATION.json");hist=load(out/"HISTORICAL_ACCEPTANCE.json");tr=load(out/"RQ4_ACCEPTANCE.json")
    assert raw["status"]=="PASS" and hist["extra_verified"]==hist["extra_receipts"] and hist["prior_seals_unresolved"]==0
    assert load(out/"CV_RECOMPUTATION_ACCEPTANCE.json")["all_match"]
    start=datetime.fromtimestamp(out.stat().st_ctime,timezone.utc);end=datetime.now(timezone.utc)
    meta=dict(status="CLOSEOUT_COMPLETED_WITH_SCIENTIFIC_LIMITATIONS",run_id=out.name,experiment="vm50_final_research_closeout",started_utc=start.isoformat(),sealed_utc=end.isoformat(),elapsed_seconds=max(0,(end-start).total_seconds()),time_cap_hours=24,new_GPU_evaluations=0,new_training_epochs=0,new_GPU_seconds=0,original_primary_threshold=10,sensitivity=[3,5,7],raw_core_verified=raw["rows"],extra_nonduplicate_receipts_verified=hist["extra_receipts"],training_arms_verified=tr["arms"],historical_trained_weight_cells=tr["trained_cells"],UAVDT="BLOCKED_CLASS_ANNOTATION_MISMATCH",figures=10,figure_formats=["PNG 300dpi","PDF","SVG"],git_HEAD=load(out/"GIT_PROVENANCE.json")["HEAD"],git_push=False,stop="No further experiments authorized; transition to author paper writing")
    (out/"FINAL_ACCEPTANCE.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    # Compact browsable local figure and audit index.
    imgs=[r for r in fig if r["file"].endswith(".png")]
    cards="".join("<section><h2>"+html.escape(r["figure"]+" "+Path(r["file"]).stem.split("_",1)[1].replace("_"," "))+"</h2><img loading='lazy' src='"+html.escape(r["file"])+"'><p>"+html.escape(r["caption"])+"</p><p><a href='"+html.escape(r["data"])+"'>CSV data</a> · <a href='"+r["file"].replace(".png",".pdf")+"'>PDF</a> · <a href='"+r["file"].replace(".png",".svg")+"'>SVG</a></p></section>" for r in imgs)
    links="".join("<li><a href='"+n+"'>"+n+"</a></li>" for n in required)
    (out/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>UAV-GAP Final Research Closeout</title><style>body{font:16px system-ui;color:#23344c;margin:0;background:#f5f7fa}main{max-width:1250px;margin:auto;padding:32px}section{background:white;border:1px solid #d9e1eb;border-radius:9px;padding:24px;margin:24px 0}img{width:100%;height:auto}a{color:#005c83}h1{font-size:32px}li{margin:5px 0}</style><main><h1>UAV-GAP — Final research closeout</h1><p>CPU-only · 4,000 legacy primary cells · 20 + 60 configuration holdouts · 17 one-epoch continuation arms · no new GPU jobs</p><p>Original 10% is primary; 7% is sensitivity. Observed Gap is restricted to measured D. UAVDT not comparable.</p><h2>Evidence files</h2><ul>"+links+"</ul>"+cards+"</main></html>",encoding="utf-8")
    head=meta["git_HEAD"];sources=[]
    explicit=[
    (ROOT/"main/experiments/uav_02_fmp",["fm_p.uvl","render_bindings.json","geometry.py"]),
    (ROOT/"main/experiments/uav_03_fmd_static_gap",["fm_d.uvl","coverage_rules.json"]),
    (ROOT/"main/experiments/experiments_test/cv261109",["generator.py","model.py"]),
    (ROOT/"main/code/main",["dataset.py","labels.py","predictor.py","statistics.py"]),
    (BASE,["verified_measured_matrix.csv","SHA256SUMS.txt"]),
    (CLOSE,["FINAL_HISTORY_DEDUP.csv","HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv","SOURCE_SEAL_VERIFICATION.csv","SHA256SUMS.txt"]),
    (U8,["FROZEN_MODEL.joblib","FROZEN_PREDICTIONS.csv","FROZEN_VALIDATION_PROTOCOL.json","FROZEN_AUGMENTATION_HYPOTHESES.csv","GROUP_FOLDS.csv","OUT_OF_FOLD_PREDICTIONS.csv","FAILURE_RULES.csv","UVL_RULE_COUNTS.csv","FMP_BDD_CATALOG.json","prediction_summary.json"]),
    (U08,["FINAL_20_CELL_RESULTS.csv","GUIDED_AUGMENTATION_VALIDATION.csv","FROZEN_THRESHOLD_SENSITIVITY.csv","final_acceptance.json","SHA256SUMS.txt"]),
    (FROZEN,["FROZEN_PROTOCOL.json","FROZEN_PREDICTIONS.csv","FINAL_VALIDATION_MANIFEST.csv","EXPOSURE_EXCLUSION.csv","CHECKPOINT_ADMISSION.csv","UAV08_FOCUS_AND_FREEZE_AUDIT.json","BASELINE_PREDICTIVE_COMPARISON.csv","SHA256SUMS.txt"]),
    (U10,["FINAL_60_CELL_RESULTS.csv","COMBINED_40_CELL_PREDICTION_RESULTS.csv","FINAL_AUGMENTATION_MATCHED_EFFECTS.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv","FINAL_NORMAL_COST.csv","AUGMENTATION_CPU_ACCEPTANCE.json","execution_summary.json","SHA256SUMS.txt"]),
    (E7/"epoch1_diagnostic_20261205",["TRAINING_MANIFEST.csv","P_MANIFEST.csv","frozen_recipe_sources.json"]),
    (E7/"epoch1_combined_20261206",["MERGED_ARM_PROVENANCE.csv"]),
    (E7/"epoch1_combined_20261206/analysis/20261206T063138821305Z",["EPOCH01_RESULTS_WITH_DEVICE.csv","PAIRED_AP_COMPARISONS.csv"]),
    (RUN/"uav_06_gap_analysis/boundary_feasibility_20261205_final",["DETECTOR_PRUNING.csv"]),
    (RUN/"uav_02_fmp/fmp_full_space_20261125084251",["space_validation.json","configuration_validation.csv"]),
    (ROOT/"main/experiments/uav_08_failure_prediction",["predict.py","closeout.py"]),
    (ROOT/"main/experiments/uav_10_final_validation",["prepare.py","augmentation.py","postprocess.py","execute.py"])]
    for folder,files in explicit:
        for n in files:
            f=folder/n
            sources.append(dict(kind="HISTORICAL_SOURCE",file=f.relative_to(ROOT).as_posix(),run=folder.name,sha256=sha(f) if f.is_file() else "Unavailable",bytes=f.stat().st_size if f.is_file() else "",git_HEAD=head,scope="Existing archive; raw receipt references resolve through indexed historical manifests"))
    plan=Path(r"E:\ForStudy\PHD\资料\导师沟通记录\20261026\Research_plan_Cunwu_UAV_gap.pdf")
    if plan.is_file():sources.append(dict(kind="PRIVATE_PLAN",file=str(plan),run="20261022",sha256=sha(plan),bytes=plan.stat().st_size,git_HEAD=head,scope="Author-local plan; not public"))
    for name in ("FINAL_REFERENCE_AUDIT.csv",):
        for row in read(out/name):
            f=ROOT/"main/reports/Reference"/row["pdf_file"]
            if f.is_file():sources.append(dict(kind="REFERENCE_PDF",file=f.relative_to(ROOT).as_posix(),run="reading_list",sha256=sha(f),bytes=f.stat().st_size,git_HEAD=head,scope="Local PDF identity only; author reading unverified"))
    for f in sorted(HERE.glob("*")):
        if f.is_file():sources.append(dict(kind="CLOSEOUT_CODE",file=f.relative_to(ROOT).as_posix(),run=out.name,sha256=sha(f),bytes=f.stat().st_size,git_HEAD=head,scope="Current uncommitted source; SHA-bound"))
    for f in sorted(out.rglob("*")):
        if f.is_file():sources.append(dict(kind="CLOSEOUT_OUTPUT",file=f.relative_to(out).as_posix(),run=out.name,sha256=sha(f),bytes=f.stat().st_size,git_HEAD=head,scope="Immutable output (relative to this Run)"))
    write(out/"FINAL_EVIDENCE_INDEX.csv",sources)
    def seal(folder):
        files=sorted(f for f in folder.rglob("*") if f.is_file() and f.name!="SHA256SUMS.txt")
        (folder/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.relative_to(folder).as_posix()}\n" for f in files),encoding="utf-8")
        return len(files)
    if publish:
        folder=ROOT/"main/reports/results/vm50_final_research_closeout"/out.name
        if folder.exists():raise RuntimeError("Public target exists; refusing overwrite")
        folder.mkdir(parents=True)
        # Local public repository material: English summaries and plot data only. No raw predictions, weights, private plan, machine UUID or raw logs.
        keep=["FINAL_RQ1_RQ4_STATUS.csv","FINAL_ORACLE_AUDIT.csv","FINAL_MODEL_AUDIT.csv","FINAL_PREDICTION_AUDIT.csv","FINAL_FAILURE_RULES.csv","FINAL_GAP_COUNT.csv","FINAL_GAP_TRANSITIONS.csv","FINAL_TRAINING_AUDIT.csv","FINAL_REFERENCE_AUDIT.csv","FINAL_SUPERVISOR_REPORT_EN.md","FINAL_ACCEPTANCE.json","MODEL_COUNTS.csv","STATIC_EMPIRICAL_RELATION.csv","STATIC_LOGICAL_COUNTS.csv","PREDICTION_METRICS.csv","FULL20D_GAP_VALIDATION.csv","RQ4_GAP_PORTFOLIO_COUNTS.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv","PRUNING_INDEPENDENT_CHECK.csv","CV_RECOMPUTATION_ACCEPTANCE.json"]
        # Notes of physical assumptions, hardware metrics and historical identities are source hashes, never absolute paths.
        for n in keep:shutil.copy2(out/n,folder/n)
        shutil.copytree(out/"figures",folder/"figures")
        public_fig=[]
        for r in fig:
            rr=dict(r);rr["source"]=";".join(Path(x).relative_to(ROOT).as_posix() for x in r["source"].split(";"));public_fig.append(rr)
        write(folder/"FINAL_FIGURE_MANIFEST.csv",public_fig)
        # Snapshot schema 2 compatible with the existing discovery reader.
        snapshot=dict(ExperimentID=meta["experiment"],RunID=meta["run_id"],status=meta["status"],files={"summary.json":dict(images_per_condition=1610,primary_pairs=4000,existing_independent_cells=80,new_GPU_evaluations=0,training_arms_audited=17,trained_weight_cells=189,scope="Historical evidence closeout; no new measurements")})
        (folder/"snapshot.json").write_text(json.dumps(snapshot,indent=2),encoding="utf-8")
        manifest=dict(ExperimentID=meta["experiment"],RunID=out.name,status=meta["status"],schema=2,bundle="snapshot.json",SHA256=sha(folder/"snapshot.json"),files={p.name:sha(p) for p in sorted(folder.glob("*")) if p.is_file()})
        (folder/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        (folder/"README.md").write_text("# Final audit evidence\n\nSee FINAL_SUPERVISOR_REPORT_EN.md and FINAL_RQ1_RQ4_STATUS.csv. Figures under figures/ include PNG, PDF, SVG and CSV data. No new experimental observations. Full source bindings and private audit files are retained in the local run.\n",encoding="utf-8")
        n=seal(folder);print("Public local files sealed",n)
        reportcn=ROOT/"datasets/reportcn"
        for n in [x for x in required if x.endswith("_CN.md")]+["FINAL_UAVDT_REAL_DATA_AUDIT.md","RQ1_MODEL_AUDIT_CN.md","RQ2_FINAL_AUDIT_CN.md","RQ3_FINAL_AUDIT_CN.md","RQ4_FINAL_AUDIT_CN.md"]:
            dest=reportcn/("VM50_"+n)
            if dest.exists():raise RuntimeError("Author report target exists; refusing overwrite "+str(dest))
            shutil.copy2(out/n,dest)
    n=seal(out)
    print("Local immutable evidence files sealed",n)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--publish-local",action="store_true");a=p.parse_args();main(a.out,a.publish_local)
