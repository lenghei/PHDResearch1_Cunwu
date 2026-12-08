"""Check ordered levels on identical matched contexts; conditional image uncertainty."""
import argparse
from inventory import *
from contrasts import ci
def main(out):
    z=read(out/"P_SEVERITY_BOUNDARIES.csv");master=read(out/"MASTER_EVIDENCE_INDEX.csv");m={r.source_receipt_sha256:r for r in master.itertuples()};draw=np.load(out/"BOOTSTRAP_DRAWS.npz")["draws"]
    a=[]
    for keys,g in z.groupby(["D","factor","branch","lower_leaf","higher_leaf"]):
        D,f,b,lo,hi=keys;bs=[]
        for q in g.itertuples():
            x,y=q.source_receipts.split(";");bs.append(draw[int(m[y].draw_row),0]-draw[int(m[x].draw_row),0])
        l,h=ci(np.stack(bs).mean(axis=0))
        a.append(dict(D=D,factor=f,branch=b,lower_leaf=lo,higher_leaf=hi,contexts=g.context.nunique(),mean_high_minus_low_pp=g.delta_pp.mean(),image_CI_low=l,image_CI_high=h,observed_nonincreasing=int((g.delta_pp<=0).sum()),CI_confirms_decrease=int((g.ci_high_pp<0).sum()),CI_confirms_increase=int((g.ci_low_pp>0).sum()),CI_cross_zero=int(((g.ci_low_pp<=0)&(g.ci_high_pp>=0)).sum()),scope="Same matched contexts only; conditional image CI; no population monotonicity test",coverage="PREFERRED" if len(g)>=8 else "EXPLORATORY" if len(g)>=5 else "INSUFFICIENT"))
    save(a,out/"P_MONOTONICITY_AUDIT.csv");print("Ordered-level comparisons",len(a))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
