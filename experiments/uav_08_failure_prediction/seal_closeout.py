"""Finalize source provenance and the paper evidence index."""
from closeout import ROOT,RUNS,CPU,VAL,BASE,MERGE,OUT,PLAN,read,write,sha,load
from pathlib import Path
import csv,json,collections,subprocess
def main():
    source=read(CPU/"HISTORICAL_SOURCE_INVENTORY.csv")
    result=[]
    for r in source:
        p=Path(r["source"])
        actual=sha(p) if p.is_file() else ""
        result.append(dict(source=str(p),expected=r["sha256"],actual=actual,match=actual==r["sha256"],split=r["split_hint"],decision=r["decision"]))
    write(OUT/"HISTORICAL_SOURCE_SHA_VERIFICATION.csv",result)
    nums=read(OUT/"FINAL_PAPER_NUMBERS.csv")
    fields=list(nums[0]);head=nums[0]["git_HEAD"]
    def add(metric,value,unit,p,model,n,run,script,scope,dataset="VisDrone2019-DET Test-dev"):
        p=Path(p);script=Path(script)
        tracked=subprocess.run(["git","-C",str(ROOT/"main"),"ls-files","--error-unmatch",str(script.relative_to(ROOT/"main"))],capture_output=True).returncode==0
        nums.append(dict(metric=metric,value=value,unit=unit,model=model,dataset=dataset,sample_count=n,run_id=run,source=str(p),source_sha256=sha(p),generator=str(script),generator_sha256=sha(script),git_HEAD=head,generator_tracked_at_checkout=tracked,scope=scope))
    for r in read(BASE/"threshold_counts.csv"):
        if r["scope"]!="planned20" or r["phase"]!="ALL":continue
        for k in ("P_covered","P_gap","P_uncertain","cell_pass","cell_fail","cell_uncertain"):
            add(f'base_{r["tiny_threshold_pct"]}_{k}',r[k],"count",BASE/"threshold_counts.csv","20D",r["measured_cells"],BASE.name,ROOT/"main/experiments/uav_05_evaluation/finalize_4000_supplement.py","Measured limited benchmark")
    for r in read(VAL/"THRESHOLD_SENSITIVITY_SUMMARY.csv"):
        for k in ("correct","accuracy","actual_PASS","actual_FAIL","actual_UNCERTAIN","false_PASS","PASS_precision","PASS_recall"):
            add(f'new_{r["threshold"]}_{k}',r[k],"fraction" if k in ("accuracy","PASS_precision","PASS_recall") else "count",VAL/"THRESHOLD_SENSITIVITY_SUMMARY.csv","D04/D19",r["n"],VAL.name,Path(__file__).with_name("postprocess20.py"),"New configurations, local joint oracle")
    for r in read(CPU/"NEAR_ZERO_PREDICTION_RESULTS.csv"):
        if r["feature_set"] not in ("M4","M5") or r["method"]!="RF":continue
        for k in ("precision","recall","tp","fp","fn","tn"):
            add(f'{r["feature_set"]}_nearzero_{r["threshold_pct"]}_{k}',r[k],"fraction" if k in ("precision","recall") else "count",CPU/"NEAR_ZERO_PREDICTION_RESULTS.csv","RF",r["n"],CPU.name,Path(__file__).with_name("predict.py"),"Grouped OOF")
    for r in read(CPU/"AP_REGRESSION_METRICS.csv"):
        if r["fold"]=="OOF" and r["area"]=="tiny" and r["method"]=="RF":
            for k in ("MAE_pp","RMSE_pp","R2","interval_coverage","mean_width_pp","group_interval_coverage"):
                add(f'{r["feature_set"]}_tiny_{k}',r[k],"pp" if k.endswith("_pp") else "fraction",CPU/"AP_REGRESSION_METRICS.csv","RF",r["n"],CPU.name,Path(__file__).with_name("predict.py"),"Grouped OOF")
    for r in read(CPU/"PREDICTED_REGION_COUNTS.csv"):
        if r["threshold"]=="10":
            add(f'{r["scope"]}_predicted_{r["region"]}',r["P_count"],"count",CPU/"PREDICTED_REGION_COUNTS.csv","RF",46368,CPU.name,Path(__file__).with_name("predict.py"),"UVL candidate region; not measured prevalence","Logical FM_P")
    p=OUT/"FINAL_PAPER_NUMBERS.csv"
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(nums)
    raw=read(OUT/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv")
    status={"historical_raw_paths":len(raw),"raw_paths_verified":sum(r["status"]=="VERIFIED" for r in raw),"raw_files_verified":sum(int(r["files_verified"]) for r in raw),"raw_bytes_verified":sum(int(r["bytes_verified"]) for r in raw),"historical_source_sha_matched":sum(r["match"] for r in result),"historical_source_total":len(result),"new_GPU":0,"status":"SEALED_LIMITED_STUDY; NO_NEW_EXPERIMENTS"}
    (OUT/"FINAL_ACCEPTANCE.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    files=[p for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ("SHA256SUMS.txt","PAPER_EVIDENCE_INDEX.csv")]
    idx=OUT/"PAPER_EVIDENCE_INDEX.csv"
    with idx.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["file","path","sha256","git_HEAD"]);w.writeheader()
        for p in files:w.writerow(dict(file=p.name,path=str(p),sha256=sha(p),git_HEAD=head))
    files.append(idx)
    (OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(files)),encoding="ascii")
    print(json.dumps(status,indent=2))
if __name__=="__main__":main()
