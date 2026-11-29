"""Prepare the remaining 20 P slots without modifying the 4,000-pair plan."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from round1_gap_review import ROOT, RUNS, PLAN, R1, checked, digest, load_matrix, save_json, write_csv, seal

W2=ROOT/"main/experiments/uav_02_fmp"
W4=ROOT/"main/experiments/uav_04_sampling"
sys.path[:0]=[str(W4),str(W2),str(ROOT/"main/code")]
import design_sampling as design
import validate_geometry as render

QUOTAS=[("P69_NOISE_JPEG",6),("P38_NEIGHBORHOOD",5),("P12_P51_P04",4),
        ("P10_HAZE_DEFOCUS",3),("SEVERE_COUNTEREXAMPLE",2)]
LEVELS={
    "illumination":{"Normal":0,"Overexposed_mild":1,"Underexposed_mild":1,
                    "Overexposed_strong":2,"Underexposed_strong":2,"LowLight":3},
    "motion":{"Motion_k7":1,"Motion_k15":2,"Motion_k21":3},
    "defocus":{"Defocus_r3":1,"Defocus_r6":2},
    "gaussian":{"Gauss_s5":1,"Gauss_s15":2,"Gauss_s30":3},
    "shot":{"Shot_low":1,"Shot_high":2},
    "compression":{"JPEG_q75":1,"JPEG_q50":2,"JPEG_q25":3},
    "altitude":{"Downscale_x1_5":1,"Downscale_x2":2},
    "rolling":{"RollingShutter":1},
}


def level(features,values):
    return next((v for v in values if v in features),None)


def change_kind(axis,old,new):
    if axis=="atmosphere":
        if new is None:
            return "REMOVE"
        if old is None:
            return "ADD"
        if {old,new}=={"Haze_light","Haze_dense"}:
            return "MILD" if new=="Haze_light" else "STRONG"
        return "ALTERNATIVE_WEATHER"
    values=LEVELS[axis]
    a,b=values.get(old,0),values.get(new,0)
    return "MILD" if b<a else "STRONG" if b>a else "ALTERNATIVE"


def boundary_model(r2,groups):
    if r2 is None:
        return None,{"status":"NOT_FIT_ROUND2_MISSING"}
    data=r2[r2.pair_decision.isin(["PASS","FAIL"])].copy()
    pass_n=data.loc[data.pair_decision.eq("PASS"),"p_id"].nunique()
    fail_n=data.loc[data.pair_decision.eq("FAIL"),"p_id"].nunique()
    info={"scope":"ROUND2_DEVICE_ONLY","pass_bearing_P":int(pass_n),"fail_bearing_P":int(fail_n)}
    if min(pass_n,fail_n)<5:
        return None,dict(info,status="TOO_FEW_CLASS_BEARING_P")
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.metrics import balanced_accuracy_score
    except ImportError:
        return None,dict(info,status="SKLEARN_UNAVAILABLE")
    leaves=sorted(set().union(*map(set,groups.values())))
    detectors=sorted(r2.D.unique())
    def encode(items):
        return np.asarray([[int(f in features) for f in leaves]+[int(d==item) for item in detectors]
                           for features,d in items],dtype=np.uint8)
    X=encode([(set(f.split("|")),d) for f,d in zip(data.p_features,data.D)])
    y=(data.pair_decision=="PASS").to_numpy(dtype=int)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=20261207)
    pred=np.full(len(y),-1)
    def tree():
        return DecisionTreeClassifier(max_depth=3,min_samples_leaf=20,class_weight="balanced",random_state=20261207)
    for train,test in cv.split(X,y,groups=data.p_id):
        if len(set(y[train]))<2 or set(data.iloc[train].p_id)&set(data.iloc[test].p_id):
            return None,dict(info,status="INVALID_GROUP_FOLD")
        pred[test]=tree().fit(X[train],y[train]).predict(X[test])
    fp=int(((pred==1)&(y==0)).sum())
    pos=int((pred==1).sum())
    precision=float(((pred==1)&(y==1)).sum()/pos) if pos else 0.0
    risk=float(fp/(y==0).sum())
    balanced=float(balanced_accuracy_score(y,pred))
    info.update(false_pass_rate=risk,pass_precision=precision,balanced_accuracy=balanced,
                folds=5,acceptance="false_PASS<=0.10, PASS_precision>=0.80, balanced_accuracy>0.50")
    if risk>0.10 or precision<0.8 or balanced<=0.5:
        return None,dict(info,status="HOLDOUT_NOT_CREDIBLE")
    model=tree().fit(X,y)
    def uncertainty(features):
        p=model.predict_proba(encode([(set(features),d) for d in detectors]))[:,1]
        return float(1-min(abs(p-0.5))*2)
    return uncertainty,dict(info,status="EXPLORATORY_BOUNDARY_RANKING_ONLY")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--r2",type=Path,help="Accepted 1600-row R2 matrix in R1 schema with SHA256SUMS.txt")
    args=parser.parse_args()
    plan=pd.read_csv(checked(PLAN/"pair_plan_4000.csv"),keep_default_na=False)
    slots=pd.read_csv(checked(PLAN/"degradations_200_slots.csv"),keep_default_na=False)
    x=load_matrix(R1/"round1_matrix.csv","R1",plan)
    y=load_matrix(args.r2,"R2",plan) if args.r2 else None
    if y is not None:
        acceptance=json.loads(checked(args.r2.parent/"summary.json").read_text())
        if (acceptance.get("status")!="ROUND2_COMPLETE" or acceptance.get("completed_pairs")!=1600
                or acceptance.get("source_plan_sha256")!=digest(PLAN/"pair_plan_4000.csv")):
            raise ValueError("Round 2 acceptance, plan identity or completeness is not verified")
    data=pd.concat([x,y],ignore_index=True) if y is not None else x
    best=data.sort_values(["tiny_map50_95","D"],ascending=[False,True]).drop_duplicates("p_slot").set_index("p_slot")
    old=pd.read_csv(checked(RUNS/"testdev_101p_5d/results/metrics.csv"))
    legacy={r.p_id:f"P{int(r.p_order):02d}" for r in old[old.analysis_group.eq("UNIFORM")].itertuples()}
    fixed=slots[slots.p_id.ne("")].copy()
    reserved=slots[slots.p_id.eq("")]
    if len(fixed)!=180 or fixed.p_id.nunique()!=180 or list(reserved.slot)!=[f"PSET{i:03}" for i in range(181,201)]:
        raise ValueError("Reserved slot identity changed")
    used=set(fixed.p_id)|set(old.loc[old.analysis_group.eq("PURPOSEFUL_P18"),"p_id"])
    fmp,_,_=design.dev.models()
    with TemporaryDirectory() as scratch:
        catalog_file=Path(scratch)/"catalog.json"
        subprocess.run([str(ROOT/".venv_flamapy/Scripts/python.exe"),"-B",str(W4/"bdd_catalog.py"),
            str(W2/"fm_p.uvl"),str(catalog_file),"--seed","20261126","--size","100"],check=True)
        reference=json.loads(catalog_file.read_text(encoding="utf-8"))
    catalog=[tuple(r) for r in reference["catalog"]]
    lookup={r:i for i,r in enumerate(catalog)}
    if len(lookup)!=46368 or set(reference["uniform_indices"])!={int(i) for i in fixed[fixed["round"].eq("R1")].bdd_catalog_index_0_based}:
        raise ValueError("Original BDD catalog differs")
    uncertainty,model_info=boundary_model(y,fmp.GROUPS)
    if model_info["status"]=="EXPLORATORY_BOUNDARY_RANKING_ONLY":
        # Keep timing labels within Round 2. No cross-device model is fitted.
        score_policy="WITHIN_R2_BOUNDARY_RANKING"
    else:
        score_policy="OBSERVED_TINY_NEIGHBORHOODS"
    configs=fixed.set_index("slot")
    anchor_slots={legacy[r.p_id]:r.slot for r in fixed.itertuples() if r.p_id in legacy}
    r2_slots={r.slot:r.pairwise_role for r in fixed[fixed["round"].eq("R2")].itertuples()}
    family_axes={
        "P69_NOISE_JPEG": ["gaussian","compression","illumination"],
        "P38_NEIGHBORHOOD": ["atmosphere","shot","altitude","compression","gaussian","illumination"],
        "P12_P51_P04": ["altitude","compression","shot","illumination","gaussian","defocus","motion"],
        "P10_HAZE_DEFOCUS": ["atmosphere","defocus","compression","illumination"],
        "SEVERE_COUNTEREXAMPLE": ["motion","gaussian","compression","defocus","atmosphere","rolling"],
    }
    origins={
        "P69_NOISE_JPEG":[anchor_slots["P69"]],
        "P38_NEIGHBORHOOD":[anchor_slots["P38"]],
        "P12_P51_P04":[anchor_slots[k] for k in ("P12","P51","P04")],
        "P10_HAZE_DEFOCUS":[anchor_slots["P10"]],
        "SEVERE_COUNTEREXAMPLE":[],
    }
    severe=x.groupby("p_slot").tiny_map50_95.max().sort_values(kind="stable")
    for slot in severe.index:
        feats=set(configs.loc[slot,"selected_leaves"].split("|"))
        if {"Motion_k21","Haze_dense"}.issubset(feats) and len(origins["SEVERE_COUNTEREXAMPLE"])<2:
            origins["SEVERE_COUNTEREXAMPLE"].append(slot)
    if len(origins["SEVERE_COUNTEREXAMPLE"])!=2:
        raise ValueError("Missing severe counterexample anchors")
    # The matched R2 neighborhoods expand the candidate pool, not the frozen sample.
    for slot,role in r2_slots.items():
        if role.startswith("P69_"):
            origins["P69_NOISE_JPEG"].append(slot)
        elif role.startswith("P38_"):
            origins["P38_NEIGHBORHOOD"].append(slot)
        elif role.startswith("P51_") or role.startswith("P13_"):
            origins["P12_P51_P04"].append(slot)
        elif role.startswith("P10_"):
            origins["P10_HAZE_DEFOCUS"].append(slot)
    pool=[]
    for family,sources in origins.items():
        for slot in sources:
            source=configs.loc[slot]
            features=set(source.selected_leaves.split("|"))
            measured=best.loc[slot] if slot in best.index else None
            for axis in family_axes[family]:
                values=fmp.GROUPS[axis]
                old_value=level(features,values)
                for new_value in values if axis=="illumination" else (None,*values):
                    if old_value==new_value:
                        continue
                    candidate=tuple(sorted((features-({old_value} if old_value else set()))|({new_value} if new_value else set())))
                    pid=fmp.configuration_id(candidate)
                    if candidate not in lookup or pid in used or not fmp.valid_leaves(candidate):
                        continue
                    kind=change_kind(axis,old_value,new_value)
                    # Keep the near-gap families focused on the named degradation mechanisms.
                    if family=="P69_NOISE_JPEG" and axis=="illumination" and new_value not in ("Normal","Underexposed_mild","Overexposed_mild"):
                        continue
                    if family=="SEVERE_COUNTEREXAMPLE" and kind not in ("STRONG","ADD"):
                        continue
                    bscore=uncertainty(candidate) if uncertainty else np.nan
                    pool.append(dict(family=family,anchor_slot=slot,anchor_legacy_P=legacy.get(source.p_id,""),
                        anchor_p_id=source.p_id,anchor_features=source.selected_leaves,
                        anchor_D=measured.D if measured is not None else "",
                        anchor_tiny_pct=100*measured.tiny_map50_95 if measured is not None else np.nan,
                        anchor_outcome="MEASURED" if measured is not None else "R2_OUTCOME_PENDING",
                        p_id=pid,p_features="|".join(candidate),axis=axis,from_level=old_value or "None",
                        to_level=new_value or "None",change=kind,bdd_index=lookup[candidate],
                        uncertainty_score=bscore))
    candidates=pd.DataFrame(pool)
    chosen=[]
    seen=set()
    for family,quota in QUOTAS:
        g=candidates[candidates.family.eq(family)].copy()
        g["primary_anchor"]=g.anchor_slot.isin(origins[family][:3 if family=="P12_P51_P04" else 2 if family=="SEVERE_COUNTEREXAMPLE" else 1])
        g["axis_rank"]=g.axis.map({v:i for i,v in enumerate(family_axes[family])})
        g["mild_rank"]=g.change.map({"MILD":0,"REMOVE":0,"ALTERNATIVE":1,"ALTERNATIVE_WEATHER":2,"STRONG":3,"ADD":3})
        def pick(subset,reason):
            subset=subset[~subset.p_id.isin(seen)]
            if len(subset)==0:
                return False
            sort_keys=["anchor_tiny_pct","primary_anchor","mild_rank","axis_rank","p_id"]
            ascending=[False,False,True,True,True]
            if uncertainty:
                sort_keys=["uncertainty_score"]+sort_keys
                ascending=[False]+ascending
            row=subset.sort_values(sort_keys,ascending=ascending,na_position="last",kind="stable").iloc[0]
            seen.add(row.p_id)
            item={k:row[k] for k in candidates.columns}
            item["selection_reason"]=reason
            chosen.append(item)
            return True
        # Reserve diverse one-axis contrasts and the two severe counterexamples.
        if family=="P69_NOISE_JPEG":
            for axis in ("gaussian","compression"):
                pick(g[g.axis.eq(axis)&g.change.isin(["MILD","REMOVE"])],"MILD_DOSE_CONTRAST")
            pick(g[g.axis.eq("compression")&g.to_level.eq("JPEG_q25")],"STRONG_JPEG_CONTRAST")
            pick(g[g.axis.eq("illumination")],"MILD_ILLUMINATION_CONTRAST")
        elif family=="P38_NEIGHBORHOOD":
            for axis in ("atmosphere","shot","altitude"):
                pick(g[g.axis.eq(axis)&g.change.isin(["MILD","REMOVE"])],"ONE_FACTOR_SIMPLIFICATION")
        elif family=="P12_P51_P04":
            for slot in origins[family][:3]:
                pick(g[g.anchor_slot.eq(slot)],"ANCHOR_DIVERSITY")
        elif family=="P10_HAZE_DEFOCUS":
            for axis in ("atmosphere","defocus"):
                pick(g[g.axis.eq(axis)],"ATMOSPHERE_OR_DEFOCUS_CONTRAST")
        else:
            for slot in origins[family]:
                pick(g[g.anchor_slot.eq(slot)],"SEVERE_NEGATIVE_CONTROL")
        while sum(r["family"]==family for r in chosen)<quota:
            axes=Counter(r["axis"] for r in chosen if r["family"]==family)
            available=g[~g.p_id.isin(seen)]
            if len(available)==0:
                raise ValueError(f"Cannot fill {family}")
            least=min(axes[a] for a in available.axis)
            if not pick(available[available.axis.map(lambda a:axes[a]==least)],"DIVERSE_MATCHED_NEIGHBORHOOD"):
                raise ValueError(f"Cannot fill {family}")
    if len(chosen)!=20 or len(seen)!=20 or seen&used:
        raise ValueError("Round 3 selection is not 20 distinct new configurations")
    chosen=pd.DataFrame(chosen)
    chosen.insert(0,"p_slot",list(reserved.slot))
    receipts,fixture=design.render_selected(chosen.bdd_index.tolist(),catalog,fmp,render,
                                ROOT/"datasets/VisDrone/VisDrone2019-DET-val.zip")
    preview=y is None
    sample_rows=[]
    for (_, template),(_,row) in zip(reserved.iterrows(),chosen.iterrows()):
        item=template.to_dict()
        item.update(receipts[int(row.bdd_index)])
        item.update(selection_status="PROVISIONAL_WAIT_R2" if preview else "FIXED",
                    sampling_sources="ACTIVE_NEIGHBORHOOD" if not uncertainty else "ACTIVE_BOUNDARY",
                    pairwise_role=row.family,bdd_catalog_index_0_based=int(row.bdd_index),
                    formal_status="PREVIEW_NOT_EXECUTABLE" if preview else "PLAN_ONLY")
        sample_rows.append(item)
    batch=pd.DataFrame(sample_rows,columns=slots.columns)
    r3=plan[plan.phase.eq("R3")].copy()
    lookup_samples=batch.set_index("slot")
    for i,r in r3.iterrows():
        p=lookup_samples.loc[r.p_slot]
        updates=dict(pair_id=f"{p.p_id}__{r.d_id}",p_id=p.p_id,p_features=p.selected_leaves,
            p_source=p.sampling_sources,p_recipe_sha256=p.recipe_sha256,numeric_recipe_json=p.numeric_recipe_json,
            render_seed=str(p.render_seed),annotation_mode=p.annotation_mode,
            prevalence_sample=False,status="PREVIEW_NOT_EXECUTABLE" if preview else
            ("BLOCKED_INT8" if r.precision=="INT8" else "NEW_PREFLIGHT_REQUIRED"))
        for key,val in updates.items():
            r3.at[i,key]=val
    if len(r3)!=400 or r3.pair_id.nunique()!=400 or set(r3.pair_id)&set(plan.loc[plan.phase.ne("R3"),"pair_id"]):
        raise ValueError("Round 3 pair identity collision")
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(chosen,args.out,"round3_selection.csv")
    write_csv(candidates.drop_duplicates(["family","p_id","anchor_slot"]),args.out,"round3_candidate_pool.csv")
    write_csv(batch,args.out,"degradations_round3.csv")
    write_csv(r3,args.out,"round3_pairs_preview.csv" if preview else "round3_pairs.csv")
    if not preview:
        write_csv(pd.concat([fixed,batch],ignore_index=True),args.out,"degradations_200_slots.csv")
        write_csv(pd.concat([plan[plan.phase.ne("R3")],r3],ignore_index=True),args.out,"pair_plan_4000.csv")
    record=dict(status="PREVIEW_ONLY_WAIT_ROUND2" if preview else "ROUND3_FROZEN_PLAN_ONLY",
        source_plan_sha256=digest(PLAN/"pair_plan_4000.csv"),round1_sha256=digest(R1/"round1_matrix.csv"),
        round2_sha256=digest(args.r2) if args.r2 else None,code_sha256=digest(Path(__file__)),
        legal_catalog_size=len(catalog),candidate_P=int(candidates.p_id.nunique()),
        new_P=len(chosen),new_pairs=len(r3),images_per_pair=1610,planned_image_evaluations=len(r3)*1610,
        quota=dict(QUOTAS),ranking=score_policy,boundary_model=model_info,fixture=fixture,
        sampling_scope="TARGETED_NONUNIFORM; no prevalence extrapolation",
        heldout_scope="Previously unseen P IDs only; not independent image evaluation",
        activation="No GPU authorization or device/INT8 admission granted by this plan")
    save_json(args.out/"round3_plan.json",record)
    seal(args.out)
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
