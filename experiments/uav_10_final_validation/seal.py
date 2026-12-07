"""Seal local CPU/measurement results and publish only selected compact public evidence."""
import argparse,csv,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,obj):p.write_text(json.dumps(obj,indent=2),encoding="utf-8")
def seal(folder):
    paths=sorted(p for p in folder.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt")
    (folder/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(folder).as_posix()}\n" for p in paths),encoding="utf-8")
    for line in (folder/"SHA256SUMS.txt").read_text().splitlines():
        h,n=line.split(maxsplit=1);assert sha(folder/n)==h
def main(frozen,result,public):
    if public.exists():
        assert load(public/"manifest.json")["status"]=="PARTIAL_CPU_AND_FROZEN_GPU_PENDING" and public.name.startswith("cpu_frozen_"),"Cannot overwrite sealed final results"
    public.mkdir(parents=True,exist_ok=True)
    summary=load(result/"execution_summary.json")
    src=load(frozen/"CPU_ACCEPTANCE.json")
    protocol=load(frozen/"FROZEN_PROTOCOL.json")
    figs=result/"paper_figures"
    # Local-only execution paths, authorization, weights and raw predictions are never copied.
    names={
        frozen:("FINAL_VALIDATION_MANIFEST.csv","FROZEN_PREDICTIONS.csv","CHECKPOINT_ADMISSION.csv","BASELINE_CONFUSION_MATRICES.csv","FROZEN_FAILURE_RULES.csv","FINAL_RQ1_RQ4_EVIDENCE.csv","HISTORY_REUSE_COUNTS.csv"),
        result:("PREDICTION_METRICS.csv","THRESHOLD_CONFUSIONS_SUMMARY.csv","CONFUSION_MATRICES.csv","NEAR_ZERO_PREDICTION.csv","FINAL_PREDICTION_ERRORS.csv","DETECTOR_RECOMMENDATION_REGRET.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv","FINAL_NORMAL_COST.csv","FINAL_AUGMENTATION_TRANSITIONS.csv","FINAL_60_CELL_RESULTS.csv","PARTIAL_CELL_RESULTS.csv","COMBINED_40_CELL_PREDICTION_RESULTS.csv","COMBINED_AVAILABLE_PREDICTION_RESULTS.csv","FULL20D_GAP_VALIDATION.csv","PRUNING_INDEPENDENT_CHECK.csv"),
        figs:tuple(p.name for p in figs.glob("*.csv") if p.stat().st_size<=1_000_000)}
    links=[]
    for folder,ls in names.items():
        for n in ls:
            p=folder/n
            if not p.is_file():continue
            if p.stat().st_size>1_000_000:continue
            raw=p.read_text(encoding="utf-8-sig")
            assert not any(s in raw for s in ("E:\\ForStudy","C:\\Users","weight_path","predictions.jsonl.gz","source_path")),p
            shutil.copy2(p,public/n);links.append(dict(file=n,source_run=folder.name,source_sha256=sha(p)))
    (public/"figures").mkdir(exist_ok=True)
    for f in figs.joinpath("figures").iterdir():
        if f.suffix.lower() in (".png",".pdf"):shutil.copy2(f,public/"figures"/f.name)
    shutil.copy2(figs/"index.html",public/"index.html")
    with (public/"PAPER_EVIDENCE_INDEX.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=("file","source_run","source_sha256"));w.writeheader();w.writerows(links)
    with (result/"PAPER_EVIDENCE_INDEX.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=("file","source_run","source_sha256"));w.writeheader();w.writerows(links)
    shutil.copy2(figs/"FIGURE_MANIFEST.csv",result/"FIGURE_MANIFEST.csv")
    status="COMPLETE_LIMITED_CONFIGURATION_HOLDOUT" if summary["new_measured_cells"]==60 else "PARTIAL_CPU_AND_FROZEN_GPU_PENDING"
    rqp=result/"FINAL_RQ1_RQ4_EVIDENCE.csv"
    with (frozen/"FINAL_RQ1_RQ4_EVIDENCE.csv").open(encoding="utf-8-sig",newline="") as f:rq=list(csv.DictReader(f))
    for r in rq:r["uav10_status"]=status
    for target in (rqp,public/"FINAL_RQ1_RQ4_EVIDENCE.csv"):
        with target.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rq[0]));w.writeheader();w.writerows(rq)
    snapshot=dict(ExperimentID="uav_10_final_validation",RunID=public.name,status=status,files={"summary.json":{"images_per_condition":1610,"planned_cells":60,"cells":summary["new_measured_cells"],"image_evaluations":summary["actual_image_evaluations"],"existing_dual_D_cells":16,"combined_dual_D_cells":summary["combined_dual_D"],"full20_cases_completed":summary["full20_cases_completed"],"original_primary_threshold_pct":10,"focus_threshold_pct":7,"old_primary_pairs":4000,"frozen_model_sha256":protocol["model_sha256"],"status":status,"scope":"Same previously used Test-dev images; known configuration holdout only"}})
    write(public/"snapshot.json",snapshot)
    assets={"snapshot.json":sha(public/"snapshot.json")}
    # Dashboard CSV reader accepts <=40 fields and <=5000 rows, even for wide full results.
    for p in sorted(public.glob("*.csv")):
        with p.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.reader(f))
        if len(rows)<=5001 and len(rows[0])<=40:assets[p.name]=sha(p)
    assert len([n for n in assets if n.endswith(".csv")])<=30
    manifest=dict(ExperimentID="uav_10_final_validation",RunID=public.name,status=status,schema=2,bundle="snapshot.json",SHA256=assets["snapshot.json"],files=assets,scope="LIMITED_TESTDEV_CONFIGURATION_HOLDOUT",source_sha256=src["sources"],artifact_files={p.relative_to(public).as_posix():{"sha256":sha(p),"size":p.stat().st_size} for p in public.rglob("*") if p.is_file()},generators={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    write(public/"manifest.json",manifest)
    (result/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>UAV-10 results</title><h1>UAV-10 evidence</h1><p><a href="paper_figures/index.html">Open result figures and status</a></p>',encoding="utf-8")
    seal(frozen);seal(result);seal(public)
    print("Sealed",status,"new cells",summary["new_measured_cells"],"public",public)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--results",type=Path,required=True);p.add_argument("--public",type=Path,required=True);a=p.parse_args();main(a.frozen,a.results,a.public)

