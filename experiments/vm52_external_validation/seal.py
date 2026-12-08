"""Seal the completed VM52 result, publish compact aggregates locally, no Git actions."""
import argparse,html,subprocess,shutil
from datetime import datetime,timezone
from PIL import Image
from uavdt_data import *
from reconcile import VM50

def check_sources(out):
    inventory=pd.read_csv(out/"FINAL_EVIDENCE_INVENTORY.csv")
    for row in inventory.itertuples(index=False):
        assert sha(ROOT/row.file)==row.sha256, row.file
    static=pd.read_csv(VM50/"STATIC_LOGICAL_COUNTS.csv")
    counts=pd.read_csv(VM50/"MODEL_COUNTS.csv")
    for r in counts.itertuples():
        uvl=ROOT/"main/experiments"/("uav_02_fmp/fm_p.uvl" if r.model=="FM_P" else "uav_03_fmd_static_gap/fm_d.uvl")
        assert sha(uvl)==r.uvl_sha256
    assert counts.valid_configurations.tolist()==[46368,635904]
    assert static.covered.tolist()==[1,3,18]
    historical=[(VM50,"MODEL_COUNTS.csv","FINAL_LOGICAL_MODEL_AUDIT.csv"),
                (VM50,"STATIC_LOGICAL_COUNTS.csv","FINAL_STATIC_LOGICAL_COUNTS.csv"),
                (VM50,"FINAL_MODEL_AUDIT.csv","FINAL_D_MEASURED_ATTRIBUTES.csv"),
                (PARENT,"MODEL_CONFUSION_MATRICES/OOF_CONFUSIONS.csv","FINAL_CLASSIFICATION_CONFUSION_MATRICES.csv")]
    extra=[]
    for folder,name,dest in historical:
        src=folder/name
        receipts=dict((n.strip().lstrip("*"),h) for h,n in (line.split(maxsplit=1) for line in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()))
        assert receipts[name]==sha(src),src
        shutil.copy2(src,out/dest)
        extra.append(dict(file=src.relative_to(ROOT).as_posix(),source_run=folder.name,scope="Historical verified",evidence_role=dest,sha256=sha(src),bytes=src.stat().st_size,mtime_utc=pd.Timestamp(src.stat().st_mtime,unit="s",tz="UTC").isoformat(),sealed_expected=receipts[name],status="SHA_MATCH"))
    save(pd.concat([inventory,pd.DataFrame(extra)],ignore_index=True),out/"FINAL_EVIDENCE_INVENTORY.csv")
    return inventory,extra

def seal(out):
    out=out.resolve()
    assert not (out/"SHA256SUMS.txt").exists(),"Already sealed"
    inventory,extra=check_sources(out)
    spec=load(out/"FROZEN_UAVDT_PROTOCOL.json"); ad=load(out/"UAVDT_DATA_ADMISSION.json"); ev=load(out/"UAVDT_EVALUATION_ACCEPTANCE.json")
    for n,h in spec["file_sha256"].items():assert sha(out/n)==h,n
    for n,h in spec["source_sha256"].items():assert sha(ROOT/n)==h,n
    assert sha(Path(spec["checkpoint"]))==spec["checkpoint_sha256"]
    assert sha(out/"FROZEN_UAVDT_PROTOCOL.json")==ev["source_protocol_sha256"]
    seq=pd.read_csv(out/"UAVDT_SEQUENCE_PREDICTION_RECEIPTS.csv")
    assert len(seq)==20 and seq.images.sum()==ad["official_test_images"]==ev["images"]==16592
    for r in seq.itertuples():
        p=out/"gpu_execution/sequences"/r.sequence/"COMPLETE.json"
        assert sha(p)==r.receipt_sha256
        rec=load(p);assert rec["images"]==r.images and rec["checkpoint_sha256"]==spec["checkpoint_sha256"]
        for n,h in rec["sha256"].items():assert sha(p.parent/n)==h
    manifest=pd.read_csv(out/"FINAL_PAPER_FIGURE_MANIFEST.csv")
    assert len(manifest)==30 and manifest.figure.nunique()==10
    for r in manifest.itertuples():
        assert sha(out/r.file)==r.sha256 and sha(out/r.data)==r.data_sha256
        if r.file.endswith(".png"):
            with Image.open(out/r.file) as im: assert im.width>=1200 and im.height>=800 and abs(im.info["dpi"][0]-300)<.1
    required="""FINAL_PARAMETER_SEVERITY_RESULTS.csv FINAL_P_PAIR_INTERACTION_RESULTS.csv FINAL_D_CONFIGURATION_BENEFITS.csv FINAL_P_D_INTERACTION_RESULTS.csv FINAL_M0_M1_M2_COMPARISON.csv FINAL_AP_INTERVAL_CALIBRATION.csv FINAL_GAP_BOUNDARY_RESULTS.csv FINAL_RQ4_AUGMENTATION_RESULTS.csv FINAL_UAVDT_CONDITION_RESULTS.csv FINAL_UAVDT_EXTERNAL_VALIDATION.md FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md FINAL_RESEARCH_REPORT_CN.md FINAL_RESEARCH_REPORT_EN.md FINAL_PAPER_FIGURE_MANIFEST.csv README_CN.md UAVDT_DATASET_AUDIT.csv UAVDT_SEQUENCE_SPLIT_AUDIT.csv UAVDT_CLASS_MAPPING.md UAVDT_IMAGE_QUALITY_FEATURES.csv UAVDT_OBJECT_SIZE_ANALYSIS.csv UAVDT_CONDITION_PERFORMANCE.csv UAVDT_SEQUENCE_BOOTSTRAP_RESULTS.csv UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv UAVDT_EXTERNAL_VALIDATION_CN.md UAVDT_EXTERNAL_VALIDATION_EN.md""".split()
    assert all((out/n).is_file() for n in required)
    s=ev["gpu_supervisor"];assert s["returncode"]==0 and s["stop_reason"] is None and s["worker_wall_seconds"]<28800 and s["peak_temp_C"]<90
    githead=subprocess.check_output(["git","-C",str(ROOT/"main"),"rev-parse","HEAD"],text=True).strip()
    acceptance=dict(status="COMPLETE_WITH_SCIENTIFIC_LIMITATIONS",run=out.name,sealed_utc=datetime.now(timezone.utc).isoformat(),GPU_device=spec["host_admission"]["name"],new_synthetic_P=0,new_D=0,new_YOLO_epochs=0,repeated_4000_or_60=False,primary_P=200,primary_D=20,primary_cells=4000,VM51_D04_only=40,UAVDT_images=ev["images"],UAVDT_sequences=20,UAVDT_AP70_pct=ev["AP70_pct"],UAVDT_metric=ev["metric"],UAVDT_AP70_CI=ev["AP70_CI"],GPU_seconds=s["worker_wall_seconds"],GPU_peak_C=s["peak_temp_C"],thermal_stop=s["stop_reason"],GPU_allocation_seconds=28800,figures=10,rendered_formats=30,original_Tiny_threshold_pct=10,sensitivity_thresholds=[3,5,7],RQ1="PARTIALLY_SUPPORTED",RQ2="PARTIALLY_SUPPORTED",RQ3="PARTIALLY_SUPPORTED",RQ4="PARTIALLY_SUPPORTED",direct_UAVDT_AP_prediction="NOT_ESTABLISHED",checkpoint_sha256=spec["checkpoint_sha256"],frozen_protocol_sha256=ev["source_protocol_sha256"],official_toolkit_sha256=ad["source_toolkit_sha256"],git_HEAD=githead,new_scripts_uncommitted=True,git_push=False)
    dump(out/"FINAL_ACCEPTANCE.json",acceptance)
    # An exact file index for evidence and source code; do not create circular self-hashes.
    rows=[]
    for r in pd.read_csv(out/"FINAL_EVIDENCE_INVENTORY.csv").itertuples(index=False):
        rows.append(dict(scope=r.scope,role=r.evidence_role,source_run=r.source_run,path=r.file,sha256=r.sha256,bytes=r.bytes,git_head=githead))
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        rows.append(dict(scope="Current code",role="executable generator",source_run=out.name,path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size,git_head=githead))
    cards=[]
    for r in manifest[manifest.file.str.endswith(".png")].itertuples():
        cards.append(f'<section><h2>Figure {r.figure}</h2><img loading="lazy" src="{html.escape(r.file)}" alt="Figure {r.figure}"><p>{html.escape(r.caption)}</p><a href="{html.escape(r.data)}">Source CSV</a></section>')
    text=f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>UAV-GAP VM52 evidence</title><style>body{{font:16px system-ui;margin:36px auto;max-width:1100px;color:#26384d}}section{{margin:30px 0;border-top:1px solid #c9d5df}}img{{max-width:100%;height:auto}}a{{color:#087f78}}</style><h1>UAV-GAP — Final evidence V2</h1><p>UAVDT official DET: {ev['sequences']} sequences, {ev['images']:,} frames; shared vehicle AP@0.70 {ev['AP70_pct']:.3f}%. VisDrone: original 4,000 pairs; no new synthetic evaluation or training.</p><p><a href="FINAL_RESEARCH_REPORT_EN.md">English report</a> · <a href="FINAL_RESEARCH_REPORT_CN.md">中文报告</a> · <a href="FINAL_EVIDENCE_INDEX.csv">Evidence index</a> · <a href="SHA256SUMS.txt">SHA256</a></p>{''.join(cards)}</html>"""
    (out/"index.html").write_text(text,encoding="utf-8")
    files=[p for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("FINAL_EVIDENCE_INDEX.csv","SHA256SUMS.txt")]
    for p in files:
        role="raw predictions or receipt" if "gpu_execution/sequences" in p.as_posix() else "current artifact"
        rows.append(dict(scope="VM52 local archive",role=role,source_run=out.name,path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size,git_head=githead))
    save(rows,out/"FINAL_EVIDENCE_INDEX.csv")
    def sums(folder):
        p=folder/"SHA256SUMS.txt"
        lines=[f"{sha(f)}  {f.relative_to(folder).as_posix()}" for f in sorted(folder.rglob("*")) if f.is_file() and f!=p]
        p.write_text(chr(10).join(lines)+chr(10),encoding="utf-8")
        for line in lines:
            h,n=line.split("  ",1);assert sha(folder/n)==h,n
        return len(lines)
    n=sums(out)
    # The public subset contains aggregate statistics (not frame-level predictions, private images/annotations, or model weights).
    public=ROOT/"main/reports/results/vm52_external_validation"/out.name;public.mkdir(parents=True,exist_ok=False)
    names=[n for n in required if n.endswith(".csv") and n not in {"UAVDT_IMAGE_QUALITY_FEATURES.csv","UAVDT_OBJECT_SIZE_ANALYSIS.csv","UAVDT_SEQUENCE_BOOTSTRAP_RESULTS.csv"}]
    names+=["FINAL_RESEARCH_REPORT_EN.md","UAVDT_EXTERNAL_VALIDATION_EN.md","UAVDT_CLASS_MAPPING.md","FINAL_ACCEPTANCE.json","FINAL_FACTOR_SEVERITY.csv","FINAL_FACTOR_AP_EFFECTS.csv","FINAL_SEVERITY_RESPONSE_CURVES.csv","FINAL_P_PAIR_INTERACTIONS.csv","FINAL_P_DOMINANT_FACTOR_RESULTS.csv","FINAL_PRIORITY_INTERACTION_UPDATE.csv","FINAL_D_PARAMETER_EFFECTS.csv","FINAL_P_D_INTERACTIONS.csv","FINAL_D_PARETO_RESULTS.csv","FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv","FINAL_PASS_FAIL_UNCERTAIN_RESULTS.csv","FINAL_PREDICTION_INTERVAL_CALIBRATION.csv","FINAL_BEST_DETECTOR_AP_ENVELOPE.csv","FINAL_M0_M1_M2_COMPARISON.csv","FINAL_INDEPENDENT_AUGMENTATION_EVIDENCE.csv","FINAL_RQ4_GAP_TRANSITIONS.csv","FINAL_STATIC_LOGICAL_COUNTS.csv","FINAL_LOGICAL_MODEL_AUDIT.csv","FINAL_D_MEASURED_ATTRIBUTES.csv","FINAL_CLASSIFICATION_CONFUSION_MATRICES.csv","UAVDT_CONTINUOUS_SIZE_RECALL.csv","UAVDT_CONDITION_CONFOUNDING.csv","UAVDT_QUALITY_WEATHER_SUMMARY.csv","OFFICIAL_EVALUATOR_PARITY.json","NORMALIZED_SIZE_THRESHOLDS.json"]
    for name in sorted(set(names)):shutil.copy2(out/name,public/name)
    shutil.copytree(out/"figures",public/"figures")
    public_manifest=dict(run_id=out.name,experiment_id="vm52_external_validation",source_archive=f"datasets/local_runs/vm52_external_validation/{out.name}",source_acceptance_sha256=sha(out/"FINAL_ACCEPTANCE.json"),source_evidence_index_sha256=sha(out/"FINAL_EVIDENCE_INDEX.csv"),scope="Public aggregate records; originals retained locally",files={p.relative_to(public).as_posix():{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(public.rglob("*")) if p.is_file()})
    dump(public/"PUBLIC_SOURCE_MANIFEST.json",public_manifest);k=sums(public)
    reportdir=ROOT/"datasets/reportcn"
    for source,target in [("FINAL_RESEARCH_REPORT_CN.md","VM52_FINAL_RESEARCH_REPORT_CN.md"),("UAVDT_EXTERNAL_VALIDATION_CN.md","VM52_UAVDT_EXTERNAL_VALIDATION_CN.md"),("FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md","VM52_FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md"),("FINAL_EVIDENCE_INVENTORY_CN.md","VM52_FINAL_EVIDENCE_INVENTORY_CN.md")]:
        dest=reportdir/target;assert not dest.exists(),dest;shutil.copy2(out/source,dest)
    print(f"SEALED {n} local and {k} public files. {len(rows)} evidence-index records; 10 figures, 20 sequence receipts. No upload.",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);seal(p.parse_args().out)
