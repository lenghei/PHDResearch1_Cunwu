"""Recheck historical, nonduplicated receipts and accepted deduplication seal."""
from raw_audit import ROOT,RUN,CLOSE,read,write,sha,load
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json
def run(out):
    index=read(CLOSE/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv")
    extras=[r for r in index if "BASE_4000" not in r["groups"]]
    def check(r):
        p=Path(r["path"]); c=load(p/"COMPLETE.json");h=sha(p/"COMPLETE.json")
        detail=[]
        if r["expected_receipt"] and h not in r["expected_receipt"].split("|"):detail.append("Receipt differs from historical expectation")
        if c["status"]!="COMPLETE":detail.append("Not complete")
        for name,digest in c["sha256"].items():
            if not (p/name).is_file() or sha(p/name)!=digest:detail.append(name)
        return dict(scope=r["groups"],receipt_sha256=h,images=c.get("images"),files=len(c["sha256"]),status="VERIFIED" if not detail else "UNRESOLVED",detail="|".join(detail),historical_expected_receipt=r["expected_receipt"])
    with ThreadPoolExecutor(4) as ex: rows=list(ex.map(check,extras))
    write(out/"HISTORICAL_EXTRA_RECEIPTS.csv",rows)
    dedup=read(CLOSE/"FINAL_HISTORY_DEDUP.csv");write(out/"HISTORICAL_DEDUP.csv",dedup)
    seal=[]
    for folder in (CLOSE,RUN/"uav_10_final_validation/final_analysis_20261207"):
        for line in (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():continue
            h,name=line.split(maxsplit=1);f=folder/name.strip().lstrip("*")
            got=sha(f) if f.is_file() else "Unavailable"
            seal.append(dict(source_run=folder.name,file=name.strip(),expected=h,actual=got,status="VERIFIED" if h==got else "UNRESOLVED"))
    write(out/"PRIOR_ANALYSIS_SEALS.csv",seal)
    (out/"HISTORICAL_ACCEPTANCE.json").write_text(json.dumps(dict(extra_receipts=len(rows),extra_verified=sum(r["status"]=="VERIFIED" for r in rows),source_index_records=sum(int(r["records"]) for r in dedup),primary=4000,duplicate_base=300,prior_seals_verified=sum(r["status"]=="VERIFIED" for r in seal),prior_seals_unresolved=sum(r["status"]!="VERIFIED" for r in seal),scope="Index records are not independent observations"),indent=2))
    print("Extra raw",len(rows),"prior seals",len(seal))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
