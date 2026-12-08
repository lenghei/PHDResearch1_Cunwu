"""Freeze the coverage-only 30-P matched-corner supplement and validate actual UVL SAT."""
import argparse,csv,json,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader
from flamapy.metamodels.pysat_metamodel.transformations.fm_to_pysat import FmToPysat
from pysat.solvers import Solver
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/"datasets/local_runs";PARENT=RUN/"vm51_parameter_severity/final_severity_20261208"
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def ident(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def main(out):
    cand=read(out/"MINIMAL_SUPPLEMENTAL_P_PLAN.csv");assert 0<len(cand)<=10 and all(r["D"]=="D04" for r in cand)
    uvl=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl";fm=UVLReader(str(uvl)).transform();s=FmToPysat(fm).transform()
    leaf={f.name for f in fm.get_features() if not f.relations};assert len(leaf)==25
    old=read(RUN/"uav_10_final_validation/frozen_20261207_v3/EXECUTION_PAIRS_LOCAL.csv")
    template=next(r for r in old if r["D"]=="D04")
    template={k:v for k,v in template.items() if not k.startswith("prediction_") and k not in ("model_sha256","candidate_rule","predicted_best_D04_D19_pct","case_reason","complete20_case")}
    hist=read(RUN/"uav_08_failure_prediction/final_prediction_20261206/HISTORICAL_EXPERIMENT_INDEX.csv")
    all_known={frozenset(r["P_features"].split("|")) for r in hist}|{frozenset(r["p_features"].split("|")) for r in read(PARENT/"MASTER_EVIDENCE_INDEX.csv")}
    planned=[];checks=[]
    with Solver(bootstrap_with=s.get_all_clauses().clauses) as solver:
        for r in cand:
            f=frozenset(r["p_features"].split("|"));assert f<=leaf and f not in all_known
            assert solver.solve(assumptions=[s.variables[x] if x in f else -s.variables[x] for x in sorted(leaf)])
            all_known.add(f);p=r["new_P"];recipe=json.loads(r["numeric_recipe_json"])
            n=dict(template);n.update(validation_P=p,p_slot=p,p_id="p_"+ident(sorted(f))[:16],Canonical_P_ID="P_"+ident(sorted(f))[:16],p_features="|".join(sorted(f)),numeric_recipe_json=json.dumps(recipe,sort_keys=True,separators=(",",":")),p_recipe_sha256=ident(recipe),render_seed="20261207",annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in f else "ORIGINAL_GT",stratum="MATCHED_CORNER_COMPLETION",selection_reason="Coverage only, not selected by AP",exposure_admission="NOT_IN_KNOWN_EXPOSURE; SAME_TESTDEV_IMAGES",experiment="C",scope="VM51_FINAL_TEN_P_FOLLOWUP_NOT_INDEPENDENT",cell_id=p+"__D04",pair_id=p+"__D04")
            assert sha(Path(n["weight_path"]))==n["checkpoint_sha256"];planned.append(n)
            checks.append(dict(P=p,p_features=n["p_features"],uvl_sha256=sha(uvl),SAT=True,unexposed=True,p_recipe_sha256=n["p_recipe_sha256"],weight_sha256=n["checkpoint_sha256"]))
    folder=out/"supplemental_freeze";folder.mkdir(exist_ok=False);save(folder/"FROZEN_MATCHED_PLAN.csv",planned);save(folder/"EXECUTION_PAIRS_LOCAL.csv",planned);save(folder/"P_SAT_ADMISSION.csv",checks)
    protocol=dict(status="FROZEN_MATCHED_COVERAGE_ONLY",p_count=len(planned),planned_cells=len(planned),images_per_cell=1610,bootstrap_draws=200,bootstrap_seed=20261207,original_threshold=10,sensitivity=[3,5,7],source_coverage_sha256=sha(out/"COVERAGE_DECISION.json"),frozen_sha256={x:sha(folder/x) for x in ("FROZEN_MATCHED_PLAN.csv","EXECUTION_PAIRS_LOCAL.csv","P_SAT_ADMISSION.csv")})
    (folder/"FROZEN_PROTOCOL.json").write_text(json.dumps(protocol,indent=2))
    prior=json.loads((PARENT/"FINAL_ACCEPTANCE.json").read_text());start=datetime.fromisoformat(prior["started_utc"]);now=datetime.now(timezone.utc);cap=28800-prior["supervisor_gpu_wall_seconds"];assert len(planned)+prior["additional_P"]<=40 and cap>0
    auth=dict(status="APPROVED",scope="VM51_FINAL_TEN_P_FOLLOWUP",budget_seconds=cap,cell_limit=len(planned),frozen_plan_sha256=sha(folder/"FROZEN_MATCHED_PLAN.csv"),expires_utc=min(start+timedelta(hours=48),now+timedelta(seconds=cap)).isoformat(),no_retry=True,prior_cooling_confirmation="2026-12-07 physical confirmation and 2026-12-08 VM51 completed with 86 C peak, no stop; live admission required",power_confirmation="Live AC admission required",authorization_source="Current author explicitly requests 要补充的实验 现在执行; new followup authorization uses cumulative unspent seconds and original 48h project deadline. Expired previous run authorization is not reused.",scope_limit="Only the remaining <=10 D04 P; cumulative <=40 new P, <=8h GPU, no training, no retries; original project deadline unchanged")
    (folder/"AUTHORIZATION.json").write_text(json.dumps(auth,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Frozen",len(planned),"SAT-valid missing cells",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
