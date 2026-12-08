"""Freeze the final <=10 P extension in the remaining cumulative 40-P scope."""
import argparse,itertools,json,hashlib
from collections import defaultdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from inventory import *
from contrasts import baseline,name
TARGET=[("Gauss_s15","JPEG_q25"),("Motion_k21","Haze_dense"),("Shot_low","Underexposed_strong")]
SEVERE=["Defocus_r6","Gauss_s30","Motion_k21","Haze_dense","Shot_high","Overexposed_strong","Underexposed_strong","JPEG_q25","Downscale_x2"]
def main(out,parent):
    prev=load(parent/"FINAL_ACCEPTANCE.json");assert prev["new_P_D_cells"]==30 and prev["stop_reason"] is None
    cap=40-prev["additional_P"];remain=28800-prev["supervisor_gpu_wall_seconds"]
    pool=read(parent/"ADMITTED_CONTRAST_POOL.csv");d04=pool[pool.D=="D04"];measured={fs(x) for x in d04.p_features}
    assert len(measured)==258
    master=read(parent/"MASTER_EVIDENCE_INDEX.csv");seen={fs(x) for x in master.p_features}|{fs(x) for x in read(U8/"HISTORICAL_EXPERIMENT_INDEX.csv").P_features}
    legal={frozenset(x) for x in load(U8/"FMP_BDD_CATALOG.json")["catalog"]};dic=dictionary()
    old_counts={};blocks=[];severe=[]
    for a,b in TARGET:
        old_counts[a,b]=0
        for k in sorted(legal,key=name):
            if a not in k or b not in k:continue
            ka=baseline(k,b);kb=baseline(k,a)
            if a not in ka or b not in kb:continue
            k0=baseline(ka,a);cs={k,ka,kb,k0}
            if len(cs)!=4 or not cs<=legal:continue
            missing=cs-measured
            if not missing:old_counts[a,b]+=1;continue
            if len(missing)>3 or missing&seen:continue
            blocks.append(dict(A=a,B=b,context=name(k0),corners=cs,missing=missing))
    # Candidate additions also include exact one-leaf severe contrasts anchored by a measured P.
    for k in sorted(legal,key=name):
        for f in SEVERE:
            if f not in k:continue
            k0=baseline(k,f)
            if k0 not in legal:continue
            miss={k,k0}-measured
            if len(miss)!=1 or miss&seen:continue
            severe.append(dict(leaf=f,context=name(k0),P0=k0,P1=k,missing=miss))
    universe=sorted(set().union(*(z["missing"] for z in blocks+severe)),key=name);ids={v:i for i,v in enumerate(universe)}
    n=len(universe);bidx=n;sidx=n+len(blocks);N=sidx+len(severe);rows=[];cols=[];vals=[];lo=[];hi=[]
    def constraint(dd,lower,upper):
        k=len(lo);lo.append(lower);hi.append(upper)
        for i,v in dd.items():rows.append(k);cols.append(i);vals.append(v)
    constraint({i:1 for i in range(n)},0,cap)
    for j,z in enumerate(blocks):
        for f in z["missing"]:constraint({bidx+j:1,ids[f]:-1},-np.inf,0)
    for j,z in enumerate(severe):
        for f in z["missing"]:constraint({sidx+j:1,ids[f]:-1},-np.inf,0)
    for a,b in TARGET:
        js={bidx+j:1 for j,z in enumerate(blocks) if (z["A"],z["B"])==(a,b)}
        constraint(js,1,5-old_counts[a,b])
    c=np.r_[np.array([.01+i*1e-8 for i in range(n)]),np.full(len(blocks),-10000.),np.full(len(severe),-1.)]
    res=milp(c=c,integrality=np.ones(N),bounds=Bounds(0,1),constraints=LinearConstraint(coo_matrix((vals,(rows,cols)),shape=(len(lo),N)).tocsr(),lo,hi),options={"time_limit":90})
    assert res.x is not None,res.message
    chosen={u for j,u in enumerate(universe) if res.x[j]>.5};assert 0<len(chosen)<=cap and chosen.isdisjoint(seen)
    completed=[z for z in blocks if z["missing"]<=chosen];sev=[z for z in severe if z["missing"]<=chosen]
    projected=[]
    for a,b in TARGET:
        k=sum((z["A"],z["B"])==(a,b) for z in completed);projected.append(dict(A=a,B=b,before=old_counts[a,b],new_blocks=k,projected=old_counts[a,b]+k))
    rows=[dict(new_P=f"T{j:03}",p_features=name(f),numeric_recipe_json=json.dumps(recipe(f,dic),sort_keys=True),P_valid=True,unexposed_known_history=True,D="D04",source="Final coverage-only MILP; no AP selection") for j,f in enumerate(sorted(chosen,key=name),1)]
    save(rows,out/"MINIMAL_SUPPLEMENTAL_P_PLAN.csv");save([dict(A=z["A"],B=z["B"],context=z["context"],new_P=";".join(sorted(map(name,z["missing"]))),four_corners=";".join(sorted(map(name,z["corners"])))) for z in completed],out/"MINIMAL_SUPPLEMENTAL_BLOCK_PLAN.csv");save([dict(leaf=z["leaf"],context=z["context"],P0=name(z["P0"]),P1=name(z["P1"])) for z in sev],out/"SEVERE_MAIN_CONTRAST_PLAN.csv")
    jsonout(out/"COVERAGE_DECISION.json",dict(parent_run=parent.name,remaining_P_cap=cap,prior_GPU_seconds=prev["supervisor_gpu_wall_seconds"],remaining_GPU_seconds=remain,selected=len(chosen),D=["D04"],projected_blocks=projected,planned_severe_main_contrasts=len(sev),MILP_status=res.message,objective="Maximize complete blocks, each of three under-supported interactions must gain >=1; then maximize anchored severe-level contrasts, no AP information",scope="Cumulative cap 40 P; same Test-dev images; design only; no outcomes"))
    print(load(out/"COVERAGE_DECISION.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);a=p.parse_args();main(a.out,a.parent)
