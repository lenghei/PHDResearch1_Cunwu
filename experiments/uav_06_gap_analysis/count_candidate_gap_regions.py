"""Count candidate FM_P rule regions without asserting empirical coverage."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from flamapy.metamodels.bdd_metamodel.operations.bdd_configurations import BDDConfigurations
from flamapy.metamodels.bdd_metamodel.operations.bdd_configurations_number import BDDConfigurationsNumber
from flamapy.metamodels.bdd_metamodel.transformations.fm_to_bdd import FmToBDD
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader

RULES = [
    ("SUPERVISOR_CANDIDATE",("Motion_k21","Underexposed_strong")),
    ("EXPLORATORY",("Motion_k21",)),
    ("EXPLORATORY",("Motion_k15",)),
    ("EXPLORATORY",("Haze_dense",)),
    ("EXPLORATORY",("Gauss_s30",)),
    ("EXPLORATORY",("Defocus_r6",)),
    ("EXPLORATORY",("LowLight",)),
]

def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--uvl",type=Path,required=True)
    p.add_argument("--p-results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    fm=UVLReader(str(a.uvl)).transform()
    leaves={f.name for f in fm.get_features() if not f.relations}
    bdd=FmToBDD(fm).transform()
    population=BDDConfigurationsNumber().execute(bdd).get_result()
    configs=[{k for k,v in c.elements.items() if v and k in leaves} for c in BDDConfigurations().execute(bdd).get_result()]
    if len(configs)!=population or population!=46368:
        raise ValueError("Unexpected frozen FM_P population")
    with a.p_results.open(encoding="utf-8-sig",newline="") as f:
        measured=list(csv.DictReader(f))
    if len(measured)!=200:
        raise ValueError("Expected 200 P groups")
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for origin,fs in RULES:
        required=set(fs)
        s=[r for r in measured if required<=set(r["p_features"].split("|"))]
        logical=sum(required<=c for c in configs)
        rows.append(dict(origin=origin,uvl_antecedent=" & ".join(fs),logical_config_count=logical,
            logical_fraction=logical/population,measured_P=len(s),R1_P=sum(r["phase"]=="R1" for r in s),
            R2_R3_P=sum(r["phase"]!="R1" for r in s),
            measured_GAP_common19=sum(r["gap_19D_tiny10"]=="GAP" for r in s),
            maximum_best_tiny_pct=max(float(r["best_tiny_ap_pct"]) for r in s),
            status="CANDIDATE_ANTECEDENT_COUNT_NOT_EMPIRICAL_GAP"))
    with (out/"candidate_regions.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # A separate counting copy selects the candidate region; never edit the original.
    example=out/"motion21_underexposed_strong_counting_model.uvl"
    example.write_text(a.uvl.read_text(encoding="utf-8-sig").rstrip()+"\n    Motion_k21 & Underexposed_strong\n",encoding="utf-8")
    selected=FmToBDD(UVLReader(str(example)).transform()).transform()
    selected_count=BDDConfigurationsNumber().execute(selected).get_result()
    if selected_count!=rows[0]["logical_config_count"]:
        raise ValueError("Explicit UVL counting model disagrees with catalog")
    union=sum(any(set(fs)<=c for _,fs in RULES[1:]) for c in configs)
    summary=dict(population=population,candidate_UVL_count=selected_count,exploratory_single_feature_union_count=union,
                 source_uvl_sha256=sha(a.uvl),source_P_results_sha256=sha(a.p_results),
                 interpretation="Logical antecedent support only; no accepted full-space empirical Gap count.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"SHA256SUMS.txt").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file()),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
