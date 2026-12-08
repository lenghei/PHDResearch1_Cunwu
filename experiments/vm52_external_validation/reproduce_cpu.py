"""Regenerate the VM52 CPU reports using admitted frozen data and original raw predictions.
No GPU initialization, no file writes to the archive, no model fitting.
"""
import argparse,shutil
from pathlib import Path
from uavdt_data import sha,load
from uavdt_score import main as score
from reconcile import main as reconcile
from figures import main as figures
from reports import main as reports

def main(source,out):
    source=source.resolve();out=out.resolve();assert source!=out and source not in out.parents
    assert not out.exists(),"Choose a new output directory"
    protocol=load(source/"FROZEN_UAVDT_PROTOCOL.json")
    assert sha(source/"FROZEN_UAVDT_PROTOCOL.json")==load(source/"UAVDT_EVALUATION_ACCEPTANCE.json")["source_protocol_sha256"]
    out.mkdir(parents=True)
    names=set(protocol["file_sha256"])|{"FROZEN_UAVDT_PROTOCOL.json","UAVDT_DATASET_AUDIT.csv","UAVDT_OFFICIAL_ANNOTATION_SHA.csv"}
    for name in names:
        if name in protocol["file_sha256"]:assert sha(source/name)==protocol["file_sha256"][name]
        shutil.copy2(source/name,out/name)
    score(out,source/"gpu_execution");reconcile(out);figures(out);reports(out)
    import pandas as pd,numpy as np
    a=pd.read_csv(source/"UAVDT_CONDITION_PERFORMANCE.csv");b=pd.read_csv(out/"UAVDT_CONDITION_PERFORMANCE.csv")
    assert a[["group","condition"]].equals(b[["group","condition"]])
    assert np.allclose(a[["AP70_pct","AP70_CI_low","AP70_CI_high","recall70_pct"]],b[["AP70_pct","AP70_CI_low","AP70_CI_high","recall70_pct"]],atol=1e-9,equal_nan=True)
    print("CPU reproduction matched archived AP, CI and recall.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.source,a.out)
