"""Rehash all retained raw evidence used by the 4000-cell and final 60-cell claims."""
import argparse,csv,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/"datasets/local_runs"
BASE=RUN/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
CLOSE=RUN/"uav_08_failure_prediction/final_closeout_20261206"
U10=RUN/"uav_10_final_validation"
U08=RUN/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def run(out):
    started=time.monotonic()
    base=read(BASE/"verified_measured_matrix.csv")
    assert len(base)==4000 and len({(r["p_slot"],r["D"]) for r in base})==4000
    loc={}
    for r in read(CLOSE/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv"):
        if "BASE_4000" in r["groups"]:
            for h in r["expected_receipt"].split("|"):
                if h:loc[h]=Path(r["path"])
    jobs=[]
    for r in base:
        p=loc.get(r["source_receipt_sha256"])
        if p is None:raise RuntimeError("Missing base receipt mapping "+r["pair_id"])
        jobs.append(("BASE4000",r["p_slot"],r["D"],p,r["source_receipt_sha256"],r["predictions_sha256"],r["ground_truth_sha256"],r["bootstrap_indices_sha256"]))
    for source,folder,name in [("UAV08",U08,"FINAL_20_CELL_RESULTS.csv"),("UAV10",U10/"execution_20261207_60cell","FINAL_60_CELL_RESULTS.csv")]:
        table=folder/name if source=="UAV08" else U10/"final_analysis_20261207"/name
        for r in read(table):
            jobs.append((source,r["validation_P"],r["D"],folder/"pairs"/r["cell_id"],r["receipt_sha256"],r["predictions_sha256"],r["gt_sha256"],r.get("bootstrap_indices_sha256","")))
    assert len(jobs)==4080
    def check(j):
        scope,P,D,p,receipth,predh,gth,booth=j
        ret=dict(scope=scope,P=P,D=D,receipt_sha256=receipth,predictions_sha256=predh,gt_sha256=gth,files_verified=0,bytes_verified=0,status="UNRESOLVED",detail="")
        try:
            r=load(p/"COMPLETE.json")
            assert sha(p/"COMPLETE.json")==receipth and r["status"]=="COMPLETE" and r["images"]==1610
            hashes=r["sha256"];assert len(hashes)==8 and hashes["predictions.jsonl.gz"]==predh and hashes["ground_truth.json"]==gth
            if booth:assert hashes["bootstrap_indices.npy.gz"]==booth
            for n,h in hashes.items():
                f=p/n
                assert f.is_file() and sha(f)==h,n
                ret["files_verified"]+=1;ret["bytes_verified"]+=f.stat().st_size
            b=load(p/"bootstrap.json")
            assert b["samples"]==200 and len(b["image_ids"])==1610
            ret["status"]="VERIFIED"
        except Exception as e:ret["detail"]=repr(e)
        return ret
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(check,jobs),1):
            rows.append(r)
            if i%250==0 or i==len(jobs):print("Raw receipts",i,"/",len(jobs),flush=True)
    write(out/"RAW_RECEIPT_VERIFICATION.csv",rows)
    summary=dict(status="PASS" if all(x["status"]=="VERIFIED" for x in rows) else "PARTIAL",rows=len(rows),by_scope={s:dict(total=sum(r["scope"]==s for r in rows),verified=sum(r["scope"]==s and r["status"]=="VERIFIED" for r in rows)) for s in ("BASE4000","UAV08","UAV10")},files_verified=sum(r["files_verified"] for r in rows),bytes_verified=sum(r["bytes_verified"] for r in rows),elapsed_seconds=time.monotonic()-started)
    (out/"RAW_RECEIPT_VERIFICATION.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
