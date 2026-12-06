"""Compare saved CPU fixtures with class-aware one-to-one box matching."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def compare(p):
    rows=[]
    for suffix in ("","_real"):
        a=np.load(p/("84210"+suffix)/"fixture_boxes.npz");b=np.load(p/("8461"+suffix)/"fixture_boxes.npz")
        x=json.loads((p/("84210"+suffix)/"receipt.json").read_text())
        y=json.loads((p/("8461"+suffix)/"receipt.json").read_text())
        assert x["cases"] and [r["checkpoint_sha256"] for r in x["cases"]]==[r["checkpoint_sha256"] for r in y["cases"]]
        for q in x["cases"]:
            v,w=a[q["case"]],b[q["case"]];matches=0;coord=0.;score=0.;countdiff=False
            for cls in range(10):
                vv=v[v[:,5]==cls];ww=w[w[:,5]==cls]
                if len(vv)!=len(ww):countdiff=True
                if len(vv) and len(ww):
                    i,j=linear_sum_assignment(cdist(vv[:,:4],ww[:,:4],metric="chebyshev"))
                    err=abs(vv[i,:4]-ww[j,:4]).max(axis=1);se=abs(vv[i,4]-ww[j,4])
                    matches+=int(np.sum((err<.02)&(se<1e-4)))
                    coord=max(coord,float(err.max()));score=max(score,float(se.max()))
            rows.append(dict(fixture="real_val" if suffix else "synthetic",checkpoint=q["checkpoint_sha256"],imgsz=q["size"],new_count=len(v),old_count=len(w),one_to_one_class_aware_matches=matches,max_coordinate_difference_px=coord,max_conf_difference=score,pass_fixture=not countdiff and len(v)==len(w)==matches))
    return dict(status="CPU_FIXTURE_PASS" if all(r["pass_fixture"] for r in rows) else "CPU_FIXTURE_DIFFERENT",gpu_executed=False,AP_measured=False,cases=rows,matching="per-class one-to-one Hungarian; 0.02 px and 1e-4 confidence tolerances",adapter_sha256=sha(Path(__file__).with_name("predictor_84210.py")),test_code_sha256=sha(Path(__file__).with_name("check_predictor_84210.py")),comparison_code_sha256=sha(Path(__file__)),limits="Two CPU fixtures, five checkpoints; GPU numerical equivalence not proven.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fixtures",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    obj=compare(a.fixtures)
    with a.out.open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2)
    print(obj["status"])
