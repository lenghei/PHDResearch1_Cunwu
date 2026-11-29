"""Plan a minimal legal static-Gap dose study without starting inference."""
import argparse
from collections import Counter
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

W5=Path(__file__).resolve().parent.parent/"uav_05_evaluation"
sys.path.insert(0,str(W5))
import prepare_round3 as design
from round1_gap_review import ROOT,RUNS,PLAN,checked,digest,save_json,write_csv,seal

CASES=[
 ("Overexposed_strong","Overexposed_strong","Overexposed_mild"),
 ("Underexposed_strong","Underexposed_strong","Underexposed_mild"),
 ("LowLight","LowLight|Shot_low","Normal|Shot_low"),
 ("Motion_k7","Normal|Motion_k7","Normal"),
 ("Motion_k15","Normal|Motion_k15","Normal|Motion_k7"),
 ("Motion_k21","Normal|Motion_k21","Normal|Motion_k15"),
 ("Defocus_r6","Normal|Defocus_r6","Normal|Defocus_r3"),
 ("Gauss_s5","Normal|Gauss_s5","Normal"),
 ("Gauss_s15","Normal|Gauss_s15","Normal|Gauss_s5"),
 ("Gauss_s30","Normal|Gauss_s30","Normal|Gauss_s15"),
 ("Shot_low","Normal|Shot_low","Normal"),
 ("Shot_high","Underexposed_strong|Shot_high","Underexposed_strong|Shot_low"),
 ("JPEG_q75","Normal|JPEG_q75","Normal"),
 ("JPEG_q50","Normal|JPEG_q50","Normal|JPEG_q75"),
 ("JPEG_q25","Normal|JPEG_q25","Normal|JPEG_q50"),
 ("Haze_light","Normal|Haze_light","Normal"),
 ("Haze_dense","Normal|Haze_dense","Normal|Haze_light"),
 ("Rain","Normal|Rain","Normal"),
 ("RollingShutter","Normal|Motion_k7|RollingShutter","Normal|Motion_k7"),
 ("Shot dose control","Underexposed_strong|Shot_low","Underexposed_strong"),
 ("LowLight dose control","LowLight|Shot_high","LowLight|Shot_low"),
]


def leaves(s):
    return tuple(sorted(s.split("|")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    review=RUNS/"round3_gap_review_20261203/P_gap_levels.csv"
    p=pd.read_csv(checked(review))
    slots=pd.read_csv(checked(PLAN/"degradations_200_slots.csv"))
    rule_path=ROOT/"main/experiments/uav_03_fmd_static_gap/coverage_rules.json"
    rules=json.loads(rule_path.read_bytes())
    covered=set(sum(rules["covered_levels"].values(),[]))
    fmp,_,_=design.design.dev.models()
    attrs=design.render.choose_parameters()
    with TemporaryDirectory() as scratch:
        target=Path(scratch)/"catalog.json"
        subprocess.run([str(ROOT/".venv_flamapy/Scripts/python.exe"),"-B",
            str(design.W4/"bdd_catalog.py"),str(design.W2/"fm_p.uvl"),str(target),
            "--seed","20261126","--size","100"],check=True)
        catalog={tuple(row) for row in json.loads(target.read_bytes())["catalog"]}
    coverage=sum(set(cfg)<=covered for cfg in catalog)
    gap_leaves=set(fmp.ALL_LEAVES)-covered
    assert len(catalog)==46368 and coverage==18 and len(gap_leaves)==19
    assert {name for name,_,_ in CASES[:19]}==gap_leaves
    measured={leaves(r.p_features):(r.p_slot,r.round,r.best_gap_state) for r in p.itertuples()}
    planned={leaves(r.selected_leaves):r.slot for r in slots[slots["round"].eq("R2")].itertuples()}
    rows=[]
    for j,(feature,condition,control) in enumerate(CASES,1):
        cfg,ref=leaves(condition),leaves(control)
        assert cfg in catalog and ref in catalog and fmp.valid_leaves(cfg)
        assert not set(cfg)<=covered
        if cfg in measured:
            slot,phase,state=measured[cfg]
            status="MEASURED_R1_R3"
        elif cfg in planned:
            slot,phase,state=planned[cfg],"R2","NOT_IMPORTED"
            status="WAIT_R2"
        else:
            slot,phase,state="","SUPPLEMENT","UNMEASURED_IN_CAMPAIGN"
            status="CHECK_HISTORICAL_REUSE_THEN_MEASURE"
        recipe=fmp.recipe(cfg,attrs)
        rows.append(dict(case_id=f"SG{j:02}",gap_feature=feature,p_id=fmp.configuration_id(cfg),
            features="|".join(cfg),control_features="|".join(ref),control_p_id=fmp.configuration_id(ref),
            detector="D04",model="YOLO26s T1280 I1280 FP32",numeric_recipe_json=json.dumps(recipe,sort_keys=True,separators=(",",":")),
            recipe_sha256=design.design.dev.identity(recipe),annotation_mode="WARP_GT_AND_IGNORE_ORIGINAL_AREA" if "RollingShutter" in cfg else "ORIGINAL_GT",
            campaign_status=status,campaign_slot=slot,campaign_phase=phase,prior_P_gap_state=state))
    assert len({row["p_id"] for row in rows})==21
    p["static_proxy"]=p.p_features.map(lambda s:"COVERED_PROXY" if set(s.split("|"))<=covered else "STATIC_GAP")
    stat=p.groupby(["round","static_proxy","best_gap_state"]).size().reset_index(name="P_count")
    gap_measured=int(p.static_proxy.eq("STATIC_GAP").sum())
    assert gap_measured==116
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(pd.DataFrame(rows),args.out,"minimal_static_gap_conditions.csv")
    write_csv(stat,args.out,"measured_static_vs_empirical.csv")
    save_json(args.out/"summary.json",dict(status="DESIGN_ONLY_NO_GPU",static_policy=rules["name"],
        legal_population=len(catalog),static_covered=coverage,static_gap=len(catalog)-coverage,
        gap_leaf_count=len(gap_leaves),measured_static_gap_P_R1_R3=gap_measured,
        planned_R2_static_gap_P=sum(not set(cfg)<=covered for cfg in planned),
        minimal_conditions=len(rows),campaign_status=dict(Counter(r["campaign_status"] for r in rows)),
        input_sha256={str(f.relative_to(ROOT)):digest(f) for f in (review,PLAN/"degradations_200_slots.csv",rule_path,
            design.W2/"fm_p.uvl",design.W2/"render_bindings.json")}))
    seal(args.out)
    print((args.out/"summary.json").read_text())

if __name__=="__main__":
    main()
