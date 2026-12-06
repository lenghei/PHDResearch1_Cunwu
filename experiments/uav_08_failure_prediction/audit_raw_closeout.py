"""Recheck receipt identities and actual retained raw evidence without recomputing AP."""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from closeout import ROOT,RUNS,CPU,BASE,MERGE,OUT,read,write,sha,load

E5=RUNS/"uav_05_evaluation"
REMOTE=ROOT.parent/"uavgap2/datasets/local_runs/uav_05_evaluation/round2_5080/pairs"
def main():
    base=read(BASE/"verified_measured_matrix.csv")
    jobs={}
    def add(folder,group,expected="",prediction="",gt=""):
        k=str(folder.resolve());v=jobs.setdefault(k,dict(path=k,groups=[],expected=set(),pred=set(),gt=set()))
        v["groups"].append(group)
        if expected:v["expected"].add(expected)
        if prediction:v["pred"].add(prediction)
        if gt:v["gt"].add(gt)
    for r in base:
        folder=(REMOTE if r["source_dataset"]=="R2_5080" else E5/r["source_run"]/("int8_pairs" if r["source_run"].startswith("round1_int8_") else "pairs"))/r["source_pair"]
        add(folder,"BASE_4000",r["source_receipt_sha256"],r["predictions_sha256"],r["ground_truth_sha256"])
    legacy=E5/"testdev_101p_5d/pairs"
    for f in legacy.iterdir():
        if f.is_dir():add(f,"LEGACY_505")
    for r in read(CPU/"HISTORICAL_EXPERIMENT_INDEX.csv"):
        if r["admission"]=="STATIC_SPECIALIZED_REFERENCE_NOT_MODEL_FITTING":
            if r["source_pair"]:
                p=Path(r["source_pair"])
                if not p.is_absolute():p=ROOT/p
                add(p,"STATIC_SPECIALIZED",r["source_receipt_sha256"])
    static=E5/"uav_05_evaluation_testdev_static_cover_d4_20261128T134108_5fb303c5"
    for r in read(static/"static_testdev_d4_metrics.csv"):
        if r["evidence"]!="REUSED_NORMAL":
            for f in (static/"pairs").glob(r["p_id"]+"__*"):add(f,"STATIC_COVERED",r["sealed_cell_sha256"])
    for f in (MERGE/"evaluation").glob("stage*/pairs/*"):
        if f.is_dir():add(f,"UAV07_194")
    def check(j):
        f=Path(j["path"]);out=dict(path=str(f),groups="|".join(sorted(set(j["groups"]))),expected_receipt="|".join(sorted(j["expected"])),status="",files_verified=0,bytes_verified=0)
        try:
            p=f/"COMPLETE.json";receipt=load(p);h=sha(p)
            if j["expected"] and h not in j["expected"]:raise ValueError("Receipt differs from source index")
            if receipt["status"]!="COMPLETE" or receipt["images"]!=1610:raise ValueError("Incomplete receipt")
            if j["pred"] and receipt["sha256"].get("predictions.jsonl.gz") not in j["pred"]:raise ValueError("Prediction identity differs")
            if j["gt"] and receipt["sha256"].get("ground_truth.json") not in j["gt"]:raise ValueError("GT identity differs")
            for name,expected in receipt["sha256"].items():
                p=f/name
                if not p.is_file() or sha(p)!=expected:raise ValueError("Raw SHA differs: "+name)
                out["files_verified"]+=1;out["bytes_verified"]+=p.stat().st_size
            out["status"]="VERIFIED"
        except Exception as e:out["status"]="UNRESOLVED";out["detail"]=str(e)
        return out
    retained=read(OUT/"HISTORICAL_RAW_RECEIPT_AUDIT.csv")
    verified={r["path"]:r for r in retained if r["status"]=="VERIFIED"}
    jobs={k:v for k,v in jobs.items() if k not in verified}
    rows=list(verified.values())
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(check,jobs.values()),1):
            rows.append(r)
            if i%250==0:print(i,len(jobs),flush=True)
    write(OUT/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv",rows)
    print(Counter(r["status"] for r in rows),flush=True)
if __name__=="__main__":main()

