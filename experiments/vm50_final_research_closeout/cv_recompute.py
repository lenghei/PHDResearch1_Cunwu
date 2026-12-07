"""Verify every saved grouped prediction and recompute confusion counts without refitting."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from raw_audit import ROOT,RUN,BASE,read,write,sha,load
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
FR=RUN/"uav_10_final_validation/frozen_20261207_v3"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
def main(out):
    b=pd.read_csv(BASE/"verified_measured_matrix.csv")
    o=pd.read_csv(U8/"OUT_OF_FOLD_PREDICTIONS.csv")
    f=pd.read_csv(U8/"GROUP_FOLDS.csv")
    assert f.Canonical_P_ID.nunique()==f.p_slot.nunique()==200 and f.groupby("fold").size().eq(40).all()
    assert o.groupby("Canonical_P_ID").fold.nunique().eq(1).all()
    covered={x for y in load(ROOT/"main/experiments/uav_03_fmd_static_gap/coverage_rules.json")["covered_levels"].values() for x in y}
    b["static"]=b.p_features.map(lambda x:"PASS" if set(x.split("|"))<=covered else "FAIL")
    saved=pd.read_csv(FR/"BASELINE_CONFUSION_MATRICES.csv");recs=[]
    for (t,mode),grp in saved.groupby(["threshold","mode"]):
        label="decision_tiny"+str(t);bb=b[b[label]!="UNCERTAIN"] if mode=="binary" else b
        for method,h in grp.groupby("method"):
            if method=="Always_FAIL":act=bb[label];pre=pd.Series("FAIL",index=bb.index)
            elif method=="Static_Coverage":act=bb[label];pre=bb.static
            else:
                feat,meth=method.split("_");q=o[(o.threshold==t)&(o["mode"]==mode)&(o.feature_set==feat)&(o.method==meth)]
                a=q.merge(bb[["p_slot","D",label]],on=["p_slot","D"],validate="one_to_one")
                assert len(a)==len(bb) and (a.actual==a[label]).all();act=a.actual;pre=a.predicted
            for rec in h.itertuples():
                observed=int(((act==rec.actual)&(pre==rec.predicted)).sum())
                assert observed==rec.cells,(method,t,mode,rec.actual,rec.predicted,observed,rec.cells)
                recs.append(dict(threshold=t,mode=mode,method=method,actual=rec.actual,predicted=rec.predicted,measured=observed,sealed=rec.cells,match=True))
    write(out/"RQ2_CONFUSION_MATRICES/RECOMPUTED_FROM_OOF.csv",recs)
    checks=[]
    for folder,protocol,key in [(U8,"FROZEN_VALIDATION_PROTOCOL.json","predictions_sha256"),(FR,"FROZEN_PROTOCOL.json","frozen_sha256")]:
        p=load(folder/protocol)
        names={"FROZEN_PREDICTIONS.csv":p[key]} if isinstance(p[key],str) else p[key]
        for n,expected in names.items():
            got=sha(folder/n);assert got==expected
            checks.append(dict(source_run=folder.name,file=n,sha256=got,status="VERIFIED"))
    write(out/"FROZEN_SOURCE_VERIFICATION.csv",checks)
    # Confirm prediction identity, scores and labels in measured rows, not just a copied model ID.
    fp=pd.read_csv(FR/"FROZEN_PREDICTIONS.csv");actual=pd.read_csv(U10/"FINAL_60_CELL_RESULTS.csv")
    assert len(fp)==60 and len(actual)==60
    k=[x for x in ("cell_id","validation_P","D") if x in fp and x in actual]
    merged=fp.merge(actual,on=k,suffixes=("_frozen","_actual"),validate="one_to_one")
    assert len(merged)==60
    matched=[]
    for col in ("prediction_tiny_pct","prediction_lower90_pct","prediction_upper90_pct","prediction_state3","prediction_state5","prediction_state7","prediction_state10","candidate_rule","model_sha256"):
        if col+"_frozen" in merged:
            a=merged[col+"_frozen"];b=merged[col+"_actual"]
            same=np.allclose(a,b,atol=1e-5,rtol=0,equal_nan=True) if pd.api.types.is_numeric_dtype(a) else a.fillna("").eq(b.fillna("")).all()
            assert same,col
            matched.append(col)
    (out/"CV_RECOMPUTATION_ACCEPTANCE.json").write_text(json.dumps(dict(confusion_cells=len(recs),all_match=True,OOF_rows=len(o),grouped_P=len(f),frozen_files=len(checks),actual_frozen_join=len(merged),matched_prediction_columns=matched,no_refit=True),indent=2))
    print("Confusion entries independently checked",len(recs),"frozen cells",len(merged))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
