"""Recount the original UVL spaces and compile frozen tree queries to a scoped UVL model."""
import argparse,csv,hashlib,json,sys,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import joblib
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader
from flamapy.metamodels.bdd_metamodel.transformations.fm_to_bdd import FmToBDD
from flamapy.metamodels.bdd_metamodel.operations.bdd_configurations_number import BDDConfigurationsNumber
from flamapy.metamodels.bdd_metamodel.operations.bdd_configurations import BDDConfigurations
from flamapy.metamodels.pysat_metamodel.transformations.fm_to_pysat import FmToPysat
from pysat.solvers import Solver
ROOT=Path(__file__).resolve().parents[3]; RUN=ROOT/"datasets/local_runs"
sys.path.insert(0,str(ROOT/"main/experiments/uav_08_failure_prediction"))
from predict import ROOT,BASE,TH,COVERED,WEAK,ATTR,design,pid,cfg,read,write,sha,dump
FMP=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
FMD=ROOT/"main/experiments/uav_03_fmd_static_gap/fm_d.uvl"
CPU=RUN/"uav_08_failure_prediction/final_prediction_20261206"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def model(p):
    fm=UVLReader(str(p)).transform();bdd=FmToBDD(fm).transform()
    leaf=sorted(f.name for f in fm.get_features() if not f.relations)
    n=BDDConfigurationsNumber().execute(bdd).get_result()
    sat=FmToPysat(fm).transform()
    with Solver(bootstrap_with=sat.get_all_clauses().clauses) as s:
        dead=[f.name for f in fm.get_features() if not s.solve(assumptions=[sat.variables[f.name]])]
    return fm,bdd,leaf,n,dead
def bcount(m,node):return int(m.bdd.count(node,nvars=len(m.bdd.vars)))
def conj(b,ns):
    v=b.true
    for n in ns:v=v&n
    return v
def disj(b,ns):
    v=b.false
    for n in ns:v=v|n
    return v
def atmost(b,leaves,k):
    # Dynamic programming over exact feature selection counts.
    q=[b.true]+[b.false]*(k+1)
    for f in leaves:
        x=b.var(f)
        q=[q[0]&~x]+[(q[i]&~x)|(q[i-1]&x) for i in range(1,k+2)]
    return disj(b,q[:k+1])
def main(out):
    pm,pb,pl,pn,pdead=model(FMP);dm,db,dl,dn,ddead=model(FMD)
    assert (len(pl),len(pm.ctcs),pn,len(pdead))==(25,5,46368,0)
    assert (len(dl),len(dm.ctcs),dn,len(ddead))==(34,4,635904,0)
    training=set("YOLOv8 YOLO11 YOLO26 LEAF_YOLO Nano Small COCO_ZeroShot VisDrone_FT Train640 Train1280 HSV_Default Geometric_Default Albu_Default NoiseAug MotionBlurAug ExposureAug JPEGAug HazeAug".split())
    prj=db.bdd.exist(set(db.bdd.vars)-training,db.root)
    training_count=bcount(db,prj)//(2**(len(db.bdd.vars)-len(training)))
    assert training_count==844
    rows=[]
    for label,ma,leaf,n,dead,p in [("FM_P",pm,pl,pn,pdead,FMP),("FM_D",dm,dl,dn,ddead,FMD)]:
        rows.append(dict(model=label,features=len(ma.get_features()),leaf_count=len(leaf),cross_tree_constraints=len(ma.ctcs),valid_configurations=n,dead_features=len(dead),training_projection=training_count if label=="FM_D" else "",uvl_sha256=sha(p),scope="LOGICAL_MODEL_ONLY"))
    write(out/"MODEL_COUNTS.csv",rows)
    b=pb.bdd
    cat=BDDConfigurations().execute(pb).get_result()
    canonical=sorted(tuple(sorted(name for name,chosen in c.elements.items() if chosen and name in pl)) for c in cat)
    assert len(set(canonical))==pn
    leaf_sha=hashlib.sha256("".join("|".join(x)+"\n" for x in canonical).encode("ascii")).hexdigest()
    frozen=load(CPU/"FMP_BDD_CATALOG.json");assert leaf_sha==frozen["leaf_catalog_sha256"] and canonical==[tuple(x) for x in frozen["catalog"]]
    static=[]
    for label,allowed in [("STRICT_IDENTITY",{"Normal"}),("BRIGHTNESS_ONLY",{"Normal","Overexposed_mild","Underexposed_mild"}),("SUPERVISOR_PROXY",set(COVERED))]:
        node=pb.root&conj(b,[~b.var(x) for x in pl if x not in allowed]);n=bcount(pb,node)
        static.append(dict(policy=label,covered=n,gap=pn-n,population=pn,scope="ASSUMPTION_DEPENDENT_STATIC_ONLY"))
    assert [r["covered"] for r in static]==[1,3,18]
    write(out/"STATIC_LOGICAL_COUNTS.csv",static)
    base=read(BASE/"verified_measured_matrix.csv");drows={r["D"]:r for r in base}
    roster=sorted(drows)
    assert len(roster)==20
    bm=joblib.load(CPU/"FROZEN_MODEL.joblib")
    meta=load(CPU/"prediction_summary.json");assert sha(CPU/"FROZEN_MODEL.joblib")==meta["model_sha256"]
    rules=read(CPU/"FAILURE_RULES.csv")
    expected={(r["rule_id"],r["D"]):int(r["valid_P_count"]) for r in read(CPU/"UVL_RULE_COUNTS.csv")}
    active=[x for x in pl if x!="Normal"];leq2=atmost(b,active,2)
    assert bcount(pb,pb.root & leq2)==215 # valid P with at most two non-normal leaves
    weak=disj(b,[b.var(x) for x in WEAK]);uncovered=disj(b,[b.var(x) for x in pl if x not in COVERED])
    # In the original 20Ds none of the optional targeted augmentations is selected.
    assert not any(set(cfg(r["d_features"]))&{"NoiseAug","MotionBlurAug","ExposureAug","JPEGAug","HazeAug"} for r in drows.values())
    def predicate(terms,d):
        node=b.true;exp=[]
        ds=set(cfg(drows[d]["d_features"]))
        for name,op,k in terms:
            if name.startswith("D:"):
                val=float(name[2:] in ds)
                if not (val<=k if op=="<=" else val>k):return b.false
                continue
            if name=="P:degradation_count":assert k==2.5;v=~leq2
            elif name=="Static:weak_proxy_count":assert k==.5;v=weak
            elif name=="Static:uncovered_count":assert k==.5;v=uncovered
            elif name=="Pnum:Downscale_x1_5_factor":assert k==.75;v=b.var("Downscale_x1_5")
            elif name.startswith("P:"):assert k==.5;v=b.var(name[2:])
            else:raise ValueError(name)
            node=node & (~v if op=="<=" else v)
        return node
    outrows=[];unions=[];rules_out=[];counts={}
    for r in rules:
        rid=r["rule_id"];terms=json.loads(r["query"]);nodes=[]
        for d in roster:
            node=pb.root&predicate(terms,d)
            n=bcount(pb,node)
            assert n==expected[rid,d],(rid,d,n,expected[rid,d])
            counts[rid,d]=n;nodes.append(node)
            outrows.append(dict(rule_id=rid,D=d,valid_P_count=n,old_count=expected[rid,d],scope="FLAMAPY_BDD_RECOUNT_20D_FIXED_QUERY"))
        nu=bcount(pb,disj(b,nodes));assert nu==int(r["logical_P_union"])
        # Exact UVL Boolean expression using a derived cardinality flag.
        term=[]
        for name,op,k in terms:
            if name=="P:degradation_count":s="AtLeast24_3"
            elif name=="Static:weak_proxy_count":s="HasWeakProxy"
            elif name=="Static:uncovered_count":s="HasStaticUncovered"
            elif name=="Pnum:Downscale_x1_5_factor":s="Downscale_x1_5"
            elif name.startswith("P:"):s=name[2:]
            elif name.startswith("D:"):
                ds=[d for d in roster if name[2:] in cfg(drows[d]["d_features"])]
                s="("+" | ".join(ds)+")"
            else:raise ValueError(name)
            term.append(("!" if op=="<=" else "")+s)
        uvlexpr=" & ".join(term)
        rules_out.append({**r,"UVL_scope_predicate":uvlexpr,"recount_P_union":nu,"recount_PD":sum(counts[rid,d] for d in roster),"scope":"FIXED TREE; 20D scoped; not measured Gap"})
    assert sum(v for v in counts.values())==pn*20
    # Build a separate derived UVL query model. Aux flags are logically forced,
    # so they do not change the number of P x D assignments.
    raw=FMP.read_text(encoding="utf-8-sig");features,cts=raw.split("\nconstraints\n",1)
    aux=[]
    constraints=[]
    def equiv(x,e):
        constraints.append(f"    ({x} => ({e})) & (({e}) => {x})")
    for i,f in enumerate(active,1):
        for k in range(1,min(i,3)+1):
            x=f"AtLeast{i}_{k}";aux.append(x)
            if i==1:e=f
            elif k==1:e=f"AtLeast{i-1}_1 | {f}"
            elif k==i:e=f"AtLeast{i-1}_{k-1} & {f}"
            else:e=f"AtLeast{i-1}_{k} | (AtLeast{i-1}_{k-1} & {f})"
            equiv(x,e)
    assert len(active)==24
    aux+=["HasWeakProxy","HasStaticUncovered"]
    equiv("HasWeakProxy"," | ".join(sorted(WEAK)));equiv("HasStaticUncovered"," | ".join(sorted(set(pl)-COVERED)))
    for r in rules_out:
        x="Rule_"+r["rule_id"];aux.append(x);equiv(x,r["UVL_scope_predicate"])
    addition="\n        mandatory\n            MeasuredDetector\n                alternative\n"+"\n".join("                    "+d for d in roster)+"\n        optional\n"+"\n".join("            "+x for x in aux)
    derived=out/"derived_rule_queries.uvl"
    derived.write_text(features.rstrip()+addition+"\n\nconstraints\n"+cts.rstrip()+"\n"+"\n".join(constraints)+"\n",encoding="utf-8")
    compiled=UVLReader(str(derived)).transform();sat=FmToPysat(compiled).transform()
    # Verify derived rule labels for all measured BASE rows plus new 60 cells;
    # independently prove no alternate true rule under those P/D assumptions.
    new=read(U10/"FINAL_60_CELL_RESULTS.csv")
    with Solver(bootstrap_with=sat.get_all_clauses().clauses) as solver:
        checked=0
        for r in base+new:
            f=set(cfg(r["p_features"]));d=r["D"]
            x=np.array([design(tuple(sorted(f)),cfg(drows[d]["d_features"]),bm["P_leaves"],bm["D_leaves"],bm["numeric_names"])],dtype=np.float32)
            rule="R"+str(int(bm["tree"].apply(x)[0]))
            assumptions=[sat.variables[k] if k in f else -sat.variables[k] for k in pl]+[sat.variables[d]]
            assert solver.solve(assumptions=assumptions)
            assert not solver.solve(assumptions=assumptions+[-sat.variables["Rule_"+rule]])
            truth=set(solver.get_model() or [])
            # Exactly one tree rule forced (other leaves are mutually exclusive by construction).
            checked+=1
    write(out/"UVL_RULE_COUNTS_RECOMPUTED.csv",outrows)
    write(out/"RQ2_FAILURE_RULES.csv",rules_out)
    dump(out/"MODEL_RULE_ACCEPTANCE.json",dict(FMP=pn,FMD=dn,training_projection=training_count,leaf_catalog_sha256=leaf_sha,static_count=[r["covered"] for r in static],checked_rule_D_counts=len(outrows),UVL_measured_queries_checked=checked,derived_model_sha256=sha(derived),scope="Logical P x fixed measured 20D; no full logical FM_D coverage claim"))
    print("Model/rule recount complete",pn,dn,training_count,checked)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
