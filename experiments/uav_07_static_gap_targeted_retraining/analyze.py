"""Summarize admitted historical measurements and freeze the remaining gates."""
import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import mean, stdev
from collections import Counter
import importlib.metadata
import shutil
from prepare import (ROOT,RUNS,E5,MATRIX,BOUND,VM48,PKG,read,load,write,save,digest,verify,identity,FAMILIES)


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140})
    pred=load(out/"cpu_preflight/receipt.json")
    assert pred["training_executed"] is False and len(pred["initializations"])==2
    assert pred["expected_steps"]["updates"]==101
    summary=load(out/"summary.json")
    matrix=read(MATRIX/"verified_measured_matrix.csv")
    p=[r for r in matrix if r["D"]=="D02"]
    accepted=read(out/"ORIGINAL_BASELINE.csv")
    plans=read(out/"TRAINING_MANIFEST.csv")
    tests=read(out/"EVALUATION_MANIFEST.csv")
    recipes=load(out/"frozen_recipe_sources.json")
    static=read(out/"STATIC_GAP_MAPPING.csv")
    cover=read(out/"STATIC_COVERAGE_BEFORE_AFTER.csv")
    catalog={frozenset(c) for c in load(out/"bdd_catalog.json")["catalog"]}
    base={r["leaf"] for r in static if r["static_before"]=="COVERED_PROXY"}
    for row in cover:
        active=set(FAMILIES) if row["strategy"]=="ALL_FIVE_TARGETED" else set() if row["strategy"]=="CONTROL" else {row["strategy"].removeprefix("SINGLE_")}
        allowed=base|{r["leaf"] for r in static if r["target_family"] in active}
        assert sum(item<=allowed for item in catalog)==int(row["static_covered_proxy"])
    audit=RUNS/"cv261207/cv261207_audit_20261104T193649_d1b63492"
    gate=load(audit/"dataset_gate.json")
    test=ROOT/"datasets/VisDrone/VisDrone2019-DET-test-dev.zip"
    member=audit/"test_dev_members.jsonl"
    assert digest(test)==gate["archives"]["test-dev"]["sha256"]
    assert digest(member)==gate["test_dev_member_manifest_sha256"]
    assert sum(1 for _ in member.open(encoding="utf-8-sig"))==1610
    assert all(r["dataset_sha256"]==digest_value for r in tests for digest_value in [gate["archives"]["test-dev"]["sha256"]])
    assert all(r["member_sha256"]==gate["test_dev_member_manifest_sha256"] for r in tests)
    old=read(E5/"testdev_101p_5d/results/metrics.csv")
    for r in accepted:
        if r["baseline_state"]=="NEW_BASELINE_REQUIRED":
            assert not any(x["p_id"]==r["p_id"] for x in old)
    # Complete parameter contract for each architecture.
    original_args=load(PKG/"package/ordinary_training_args.json")
    shared=load(PKG/"package/formal100_protocol.json")["shared_training_args"]
    contracts={}
    for r in plans:
        arch=r["model"].split()[0]
        opt={**original_args[arch],**shared,**json.loads(r["schedule_json"])}
        for key in ("project","name","model","data"):
            opt.pop(key,None)
        opt.update(cache=False,plots=False,save=True,save_period=-1,exist_ok=False,pretrained=True)
        assert opt["epochs"]==1 and opt["warmup_epochs"]==0 and opt["close_mosaic"]==0
        assert opt["batch"]==2 and opt["amp"] is False and opt["workers"]==0 and opt["nbs"]==64
        recipe=recipes.get(r["strategy"])
        assert digest(ROOT/r["initialization_path"])==r["initialization_sha256"]
        contracts[r["arm_id"]]={"architecture":arch,"args":opt,"source_checkpoint":r["initialization_path"],
            "source_checkpoint_sha256":r["initialization_sha256"],"recipe":recipe,
            "expected":pred["expected_steps"],"selection":"FIXED_EPOCH1_EMA","scope":"DEVELOPMENT_ONLY",
            "actual_train_execution":"NOT_STARTED"}
    save(out/"TRAINING_CONTRACTS.json",contracts)
    albu=VM48/"vm48_formal_rq4_d4_noise_jpeg_epoch1_20261128T052031_fd10a390/CONTROL/ordinary_augmentation_train.json"
    observed=load(albu)
    assertions={v["class"]:v["probability"] for t in observed["actual_pipeline"] for v in t["transforms"]}
    assert assertions["Blur"]==assertions["MedianBlur"]==.01 and assertions["ImageCompression"]==0
    source_files={v:ROOT/v/"Lib/site-packages/ultralytics/data/augment.py" for v in (".venv",".venv_rq4")}
    sources={v:{"sha256":digest(path),"source":str(path)} for v,path in source_files.items()}
    save(out/"AUGMENTATION_SOURCE_EVIDENCE.json",{"historical_actual_pipeline":observed,"source_file_sha256":digest(albu),
        "installed_sources":sources,"new_fixture":pred["activation_fixture_counts"],
        "fixture_scope":"CPU synthetic pixels only; not training activation log",
        "behavior":{"ordinary":"HSV gain approximation; Blur/MedianBlur weak proxy; scale/mosaic geometry proxy",
            "targeted":"Exact discrete test draws rejected; Gaussian and Shot mutually exclusive per NoiseAug activation",
            "compound_limit":"Noise family cannot produce Gaussian and Shot together in one draw; static count is a capability hull, not an exact joint probability.",
            "haze":"Training airlight=255, test airlight=220; controlled arithmetic, not calibrated weather."}})
    # The noise gate cannot draw both noise variants on the same native source image.
    adjusted=[]
    for r in cover:
        active=set(FAMILIES) if r["strategy"]=="ALL_FIVE_TARGETED" else set() if r["strategy"]=="CONTROL" else {r["strategy"].removeprefix("SINGLE_")}
        allowed=base|{t["leaf"] for t in static if t["target_family"] in active}
        n=sum(c<=allowed and not (any(f.startswith("Gauss_") for f in c) and any(f.startswith("Shot_") for f in c))
              for c in catalog)
        adjusted.append(dict(strategy=r["strategy"],legal_P=46368,capability_hull_count=r["static_covered_proxy"],
            same_source_single_draw_proxy_count=n,excluded_joint_gaussian_shot=int(r["static_covered_proxy"])-n,
            caveat="Still a range/feature proxy; native single-source draw excludes joint Gaussian+Shot; mosaic may combine differently degraded source images."))
    write(out/"STATIC_COMPOSITE_CAPABILITY.csv",adjusted)
    # Retrospective predicates: their union is a logical count, not a population Gap estimate.
    criteria=[("Motion_k21",),("Motion_k21","Underexposed_strong"),("Haze_dense","Motion_k21"),
              ("LowLight","Shot_high"),("Rain","JPEG_q25"),("Gauss_s30","JPEG_q25")]
    state={r["P"]:r["original20_state"] for r in read(out/"DETECTOR_OPTIMIZATION_GUIDANCE.csv")}
    rules=[];selected=[]
    for fields in criteria:
        matched=[x for x in p if set(fields)<=set(x["p_features"].split("|"))]
        counts=Counter(state[x["p_slot"]] for x in matched)
        n=sum(set(fields)<=s for s in catalog)
        rules.append(dict(predicate=" & ".join(fields),candidate_UVL_constraint="!("+" & ".join(fields)+")",
            valid_population_matches=n,measured_P=len(matched),measured_gap=counts["GAP"],
            measured_covered=counts["COVERED"],measured_uncertain=counts["UNCERTAIN"],
            scope="RETROSPECTIVE_CANDIDATE_ABSTAIN; constraint would exclude matches; not admitted to FM_P"))
        selected.append(set(fields))
    combined=[x for x in p if any(q<=set(x["p_features"].split("|")) for q in selected)]
    cc=Counter(state[x["p_slot"]] for x in combined)
    rules.append(dict(predicate="UNION",candidate_UVL_constraint="OR of predicates (not applied)",
        valid_population_matches=sum(any(q<=s for q in selected) for s in catalog),measured_P=len(combined),
        measured_gap=cc["GAP"],measured_covered=cc["COVERED"],measured_uncertain=cc["UNCERTAIN"],
        scope="Union without double counting; no independent confirmation"))
    write(out/"CANDIDATE_RULE_COUNTS.csv",rules)
    hist=read(out/"RETRAINING_BENEFIT_BOUNDARY.csv")
    short=[];trans=[]
    for r in hist:
        if r["area"]!="tiny":continue
        for tau in (3,5,7,10):
            before=max(0,tau-float(r["before_AP_pct"]));after=max(0,tau-float(r["after_AP_pct"]))
            short.append(dict(strategy=r["strategy"],split=r["split"],seed=r["seed"],epochs=r["epochs"],
                infer_px=r["infer_px"],condition=r["condition"],threshold=tau,before_shortfall_pp=before,
                after_shortfall_pp=after,shortfall_reduction_pct=100*(before-after)/before if before else "NA",
                comparator=r["comparator"],status="HISTORICAL_REFERENCE"))
        trans.append(dict(strategy=r["strategy"],split=r["split"],seed=r["seed"],epochs=r["epochs"],
            infer_px=r["infer_px"],condition=r["condition"],before=r["state_before"],after=r["state_after"],
            confirmed_closure=r["confirmed_closure"],status="HISTORICAL_REFERENCE; not new arm"))
    write(out/"GAP_SHORTFALL.csv",short)
    write(out/"PAIR_STATE_TRANSITIONS_HISTORICAL.csv",trans)
    hist_gauss=[r for r in hist if r["strategy"]=="Gaussian" and r["condition"]=="Gaussian_s15" and r["infer_px"]=="1280" and r["area"]=="tiny"]
    vals=[float(r["delta_AP_pp"]) for r in hist_gauss]
    assert len(vals)==3
    write(out/"HISTORICAL_SEED_COMPARISON.csv",[dict(strategy="Gaussian",split="Val548",train_px=960,epochs=10,
        infer_px=1280,condition="Gaussian_s15",seeds=3,tiny_delta_mean_pp=mean(vals),
        tiny_delta_sample_sd_pp=stdev(vals),closure="NOT_ESTABLISHED; unmatched latency scope")])
    history=RUNS/"vm37_yolo26_rq4/vm37_yolo26_rq4_all_five_full_epoch_cost_20261112T200430_2ab983f6/cost_result.json"
    prior=load(history)
    ref=summary["old_training_measured_seconds"]
    eval_p90=summary["historical_4060_pair_wall_p90_seconds"]
    # These are resource scenarios, not an authorization or a speed guarantee.
    resource={"measured_reference_CONTROL_seconds":ref[0],"measured_reference_NOISE_JPEG_seconds":ref[1],
        "measured_reference_ALL_FIVE_older_supervised_seconds":prior["charged_seconds"],
        "reference_eval_p90_seconds":eval_p90,"p90_n":summary["historical_4060_pair_wall_count"],
        "reference_eval_scope":"mixed pipeline/hardware source restricted to known old 4060 D02/D04 wall records; no guarantee",
        "stage3_scenario_hours":(2*ref[0]+2*prior["charged_seconds"]+40*eval_p90+10*400+1200)/3600,
        "all_stages_scenario_hours":(6*ref[0]+6*prior["charged_seconds"]+5*ref[1]+194*eval_p90+16*400+1800)/3600,
        "admission":"NOT_RELIABLE_FOR_HARD_COMPLETE_COST; genuine epoch1 ALL_FIVE and YOLOv8s unmeasured",
        "existing_authorization":str(E5/"round2_4060_supplement_73_20261204T135716Z/authorization.json"),
        "existing_scope":"EXACT_73_MISSING_OR_QUARANTINED_CELLS; completed; cannot reuse",
        "new_budget_seconds":None}
    save(out/"RESOURCE_PLAN.json",resource)
    save(out/"environment.json",{"training_python":str(ROOT/".venv_rq4/Scripts/python.exe"),
        "evaluation_python":sys.executable,"evaluation_packages":{n:importlib.metadata.version(n) for n in ("ultralytics","torch","numpy","opencv-python","pycocotools")},
        "training_package_manifest_sha256":digest(PKG/"package/package_manifest.json"),
        "raw_test_archive_sha256":digest(test),"test_members_sha256":digest(member),
        "training_cpu_receipt_sha256":digest(out/"cpu_preflight/receipt.json")})
    # Figures contain only accepted results.
    figures=out/"figures";figures.mkdir(exist_ok=False)
    def finish(fig,name):
        fig.tight_layout();fig.savefig(figures/(name+".png"),dpi=220,bbox_inches="tight");fig.savefig(figures/(name+".pdf"),bbox_inches="tight");plt.close(fig)
    x=np.arange(len(cover));fig,ax=plt.subplots(figsize=(10,4.6))
    ax.bar(x,[int(r["static_covered_proxy"]) for r in cover],color="#456c98",label="Feature/range capability hull")
    ax.bar(x,[int(r["same_source_single_draw_proxy_count"]) for r in adjusted],color="#7db6a8",width=.4,label="Single native-source draw proxy")
    ax.set_xticks(x,[r["strategy"].replace("SINGLE_","").replace("_TARGETED","") for r in cover],rotation=20,ha="right")
    ax.set_ylabel("Valid FM_P configurations");ax.set_title("Static capability estimates (not empirical Gap closure)");ax.legend(frameon=False)
    finish(fig,"static_capability")
    bas=[r for r in accepted if r["baseline_state"]=="REUSE_ACCEPTED_4000" and r["P"]!="PSET186"]
    slots=list(dict.fromkeys(r["P"] for r in bas))
    fig,ax=plt.subplots(figsize=(10,6))
    for d,color,off in (("D02","#4c78a8",-.16),("D04","#e07b39",.16)):
        rs=[r for r in bas if r["D"]==d];v=np.asarray([float(r["tiny_AP_pct"]) for r in rs])
        lo=np.asarray([float(r["tiny_low_pct"]) for r in rs]);hi=np.asarray([float(r["tiny_high_pct"]) for r in rs])
        ax.errorbar(v,np.arange(len(slots))+off,xerr=[np.maximum(0,v-lo),np.maximum(0,hi-v)],fmt="o",
                   color=color,label=("YOLOv8s" if d=="D02" else "YOLO26s")+" T1280 / I1280",capsize=2)
    ax.axvline(10,color="#6d2430",ls="--",label="10% Tiny AP target");ax.set_yticks(range(len(slots)),slots)
    ax.invert_yaxis();ax.set_xlabel("Tiny AP50:95 (%)");ax.set_title("Frozen 10-P diagnostic baseline | Test-dev 1,610 images");ax.legend(frameon=False)
    finish(fig,"original_diagnostic_baseline")
    dd=read(out/"D19_EXCLUSIVE_PASS_ANALYSIS.csv")
    fig,ax=plt.subplots(figsize=(8,4.7));slots=list(dict.fromkeys(r["P"] for r in dd))
    for d,col,off in (("D18","#5e81ac",-.14),("D19","#2a9d8f",.14)):
        rr=[r for r in dd if r["D"]==d];v=np.asarray([float(r["tiny_AP_pct"]) for r in rr]);lo=np.asarray([float(r["tiny_low_pct"]) for r in rr]);hi=np.asarray([float(r["tiny_high_pct"]) for r in rr])
        ax.errorbar(v,np.arange(3)+off,xerr=[np.maximum(0,v-lo),np.maximum(0,hi-v)],fmt="o",color=col,label="YOLO11s T1280 / I"+("1280" if d=="D18" else "1536"),capsize=3)
    ax.axvline(10,color="#6d2430",ls="--");ax.set_yticks(range(3),slots);ax.set_xlabel("Tiny AP50:95 (%)");ax.set_title("Three D19-only confirmed PASS conditions | Test-dev 1,610 images");ax.legend(frameon=False)
    finish(fig,"D19_resolution_reference")
    sel=[r for r in hist if r["area"]=="tiny" and r["infer_px"]=="1280" and
        (r["strategy"]=="Noise_JPEG" or (r["strategy"]=="Gaussian" and r["condition"]=="Gaussian_s15") or
         (r["strategy"]=="ALL_FIVE" and r["condition"] in ("Normal","Gaussian_s15")) or
         (r["strategy"]=="Motion" and r["condition"] in ("Normal","Motion_k21")))]
    fig,ax=plt.subplots(figsize=(10,5.5));v=[float(r["delta_AP_pp"]) for r in sel]
    labels=[r["strategy"]+" | "+r["condition"]+" | s"+r["seed"] for r in sel]
    ax.barh(range(len(v)),v,color=["#3b907e" if a>=0 else "#b54e51" for a in v]);ax.set_yticks(range(len(v)),labels);ax.invert_yaxis()
    ax.axvline(0,color="black",lw=.7);ax.set_xlabel("Tiny AP50:95 change (pp)");ax.set_title("Historical matched comparisons (different scopes; not epoch1 study results)")
    finish(fig,"historical_training_tradeoffs")
    save(out/"Final_acceptance.json",{"status":"PARTIAL_CPU_COMPLETE_GPU_BLOCKED","training_arms":0,"evaluated_new_cells":0,
        "existing_4000_cells_verified":4000,"CPU_checks":"PASS","new_gpu_seconds":0,
        "missing_artifacts":["EPOCH01_RESULTS.csv","PAIRED_AP_COMPARISONS.csv","SEED_COMPARISON.csv",
            "AUGMENTATION_ABLATION.csv","TRAINING_COST.csv","AUGMENTATION_TRIGGER_LOG.csv","CHECKPOINT_SHA256.csv",
            "PAIR_STATE_TRANSITIONS.csv","P_LEVEL_GAP_TRANSITIONS.csv"],
        "reason":"No valid finite allocation for the new epoch1 experiment; missing actual full-group cost admission. No new GPU metrics."})
    print(json.dumps({"static":adjusted,"cost":resource,"rule_union":rules[-1]},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
