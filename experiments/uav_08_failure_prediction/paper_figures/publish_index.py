"""Register the compact publication bundle and verify its files."""
import argparse,json,csv
from pathlib import Path
from export_data import OUT,sha

def main(out):
    p=out/"manifest.json";m=json.loads(p.read_text())
    ident=dict(ExperimentID="uav_08_failure_prediction",RunID="final_paper_figures_20261206",status="SEALED_LIMITED_STUDY",scope="LIMITED_TEST_DEV_BENCHMARK",mode="PAPER_EVIDENCE")
    with (out/"threshold_sensitivity.csv").open(encoding="utf-8-sig",newline="") as f:sensitivity=list(csv.DictReader(f))
    with (out/"guided_augmentation.csv").open(encoding="utf-8-sig",newline="") as f:aug=list(csv.DictReader(f))
    with (out/"p_level_performance.csv").open(encoding="utf-8-sig",newline="") as f:p_level=list(csv.DictReader(f))
    states={s:sum(r["state10"]==s for r in p_level) for s in ("COVERED","GAP","UNCERTAIN")}
    snapshot={**ident,"files":{"summary.json":{**ident,"images_per_condition":1610,"base_measured_cells":4000,"base_degradation_configurations":200,"base_detector_configurations":20,"base_image_evaluations":6440000,"new_measured_cells":20,"new_image_evaluations":32200,"primary_threshold_pct":10,"gap_scope":states,"new_configuration_prediction":sensitivity,"guided_augmentation":[{"P":r["validation_P"],"strategy":r["recommendation"],"control_tiny_pct":float(r["tiny_before_pct"]),"guided_tiny_pct":float(r["tiny_after_pct"]),"delta_pp":float(r["tiny_delta_pp"]),"CI_low_pp":float(r["tiny_ci_low_pp"]),"CI_high_pp":float(r["tiny_ci_high_pp"])} for r in aug],"ap_units":"percent","delta_ap_units":"percentage points","limitations":"Same previously used Test-dev images; mixed historical timing; no confirmed Gap closure."}}}
    (out/"snapshot.json").write_text(json.dumps(snapshot,indent=2))
    csvs=[f for f in sorted(out.glob("*.csv")) if f.stat().st_size<=1_000_000]
    assets={f.name:sha(f) for f in csvs};assets["snapshot.json"]=sha(out/"snapshot.json")
    # The complete 4000-row table remains a reproducible download, not a dashboard payload.
    m.update(ident,schema=2,bundle="snapshot.json",SHA256=assets["snapshot.json"],started_at="2026-12-06T13:23:49+00:00",files=assets)
    m["generators"]={f.name:sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    m["artifact_files"]={f.name:{"sha256":sha(f),"size":f.stat().st_size} for f in sorted(out.iterdir()) if f.is_file() and f.name not in ("manifest.json","SHA256SUMS.txt")}
    p.write_text(json.dumps(m,indent=2))
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file() and f.name!="SHA256SUMS.txt"))
    for f in out.glob("*.csv"):
        assert not any(s in f.read_text(encoding="utf-8-sig") for s in ("E:\\ForStudy","C:\\Users","predictions.jsonl.gz","ground_truth.json")),f
    assert sum(1 for f in out.glob("*.png"))==13
    print("Publication bundle verified",len(m["artifact_files"]),"files")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);main(p.parse_args().out)


