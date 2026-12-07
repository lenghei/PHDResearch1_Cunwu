"""Check all 4000 matrix metric/CI/timing rows against their sealed receipts."""
import argparse,json,math,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from raw_audit import ROOT,BASE,CLOSE,read,write,load,sha
AREAS=("all","tiny","small","medium","large")
def main(out):
    base=read(BASE/"verified_measured_matrix.csv");loc={}
    for r in read(CLOSE/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv"):
        if "BASE_4000" in r["groups"]:
            for h in r["expected_receipt"].split("|"):
                if h:loc[h]=Path(r["path"])
    def check(r):
        p=loc[r["source_receipt_sha256"]]
        z=dict(P=r["p_slot"],D=r["D"],receipt_sha256=r["source_receipt_sha256"],status="UNRESOLVED",detail="")
        try:
            m,b,t=(load(p/n) for n in ("metrics.json","bootstrap.json","timing.json"))
            c=load(p/"configuration.json");a={x["size"]:x for x in m["per_area"]}
            for area in AREAS:
                for k in ("map50","map50_95","ar50_95"):
                    assert math.isclose(float(r[f"{area}_{k}"]),float(a[area][k]),rel_tol=1e-9,abs_tol=1e-12),(area,k)
            ci=next(x["ci95"] for x in b["metrics"] if x["size"]=="tiny" and x["metric"]=="map50_95")
            for val,raw in [(r["tiny_ci_low"],ci[0]),(r["tiny_ci_high"],ci[1]),(r["latency_ms"],t["cached_pipeline_mean_ms"]),(r["latency_ci_low_ms"],t["cached_pipeline_mean_ci95_ms"][0]),(r["latency_ci_high_ms"],t["cached_pipeline_mean_ci95_ms"][1])]:
                assert math.isclose(float(val),float(raw),rel_tol=1e-8,abs_tol=1e-9),(val,raw)
            assert len(b["image_ids"])==m["images"]==t["images"]==1610 and b["samples"]==200
            assert c["pair"]["checkpoint_sha256"]==r["checkpoint_sha256"]
            z["status"]="VERIFIED"
        except Exception as e:z["detail"]=repr(e)
        return z
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(check,base))
    write(out/"MATRIX_METRIC_BINDING.csv",rows)
    result=dict(total=len(rows),verified=sum(x["status"]=="VERIFIED" for x in rows),elapsed_seconds=time.monotonic()-started)
    (out/"MATRIX_METRIC_BINDING.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
