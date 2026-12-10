"""Independently validate 500 frozen selected assignments with FlamaPy/PySAT."""
import argparse,csv,json,hashlib
from pathlib import Path
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader
from flamapy.metamodels.pysat_metamodel.transformations.fm_to_pysat import FmToPysat
from pysat.solvers import Solver
ROOT=Path(__file__).resolve().parents[3]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main(out):
    p=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
    rec=json.loads((out/"DESIGN_RECEIPT.json").read_text(encoding="utf-8"))
    assert sha(p)==rec["uvl_sha"] and sha(out/"ALL_500_FROZEN_DESIGN.csv")==rec["selection_sha"]
    fm=UVLReader(str(p)).transform();sat=FmToPysat(fm).transform();leaves={f.name for f in fm.get_features() if not f.relations};assert len(leaves)==25
    seen=set();rr=[]
    with Solver(bootstrap_with=sat.get_all_clauses().clauses) as solver:
        with (out/"ALL_500_FROZEN_DESIGN.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                z=frozenset(r["p_features"].split("|"))
                assert z<=leaves and z not in seen and solver.solve(assumptions=[sat.variables[x] if x in z else -sat.variables[x] for x in sorted(leaves)])
                seen.add(z);rr.append(dict(P=r["validation_P"],round=r["experiment"],features=r["p_features"],SAT=True,uvl_sha256=sha(p),recipe_sha256=r["p_recipe_sha256"],canonical_ID=r["Canonical_P_ID"]))
    assert len(seen)==500
    with (out/"P_SAT_ADMISSION.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    print("FlamaPy SAT accepted 500 unique configurations.",flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
