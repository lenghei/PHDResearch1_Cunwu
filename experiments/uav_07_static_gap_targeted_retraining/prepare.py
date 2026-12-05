"""Freeze the one-epoch diagnostic study from the accepted campaign."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "datasets/local_runs"
E5 = RUNS / "uav_05_evaluation"
MATRIX = E5 / "campaign_4000_complete_20261204T163459Z"
BOUND = RUNS / "uav_06_gap_analysis/boundary_feasibility_20261205_accepted"
DRAFT = BOUND.parent / "static_guided_epoch1_plan_20261205"
VM48 = RUNS / "vm48_formal_rq4"
PKG = VM48 / "vm48_formal_rq4_package_cpu_20261117T210445_36001a64"
W2 = ROOT / "main/experiments/uav_02_fmp"
W4 = ROOT / "main/experiments/uav_04_sampling"
FAMILIES = ["NoiseAug", "MotionBlurAug", "ExposureAug", "JPEGAug", "HazeAug"]
MAIN_P = [101, 162, 181, 189, 161, 167, 69, 38, 185, 66]
DIAGNOSTICS = [
    ("Haze_light|Normal", ["A01", "A02", "A07"]),
    ("Haze_dense|Normal", ["A01", "A02", "A07"]),
    ("Overexposed_strong", ["A01", "A02", "A05"]),
    ("Underexposed_strong", ["A01", "A02", "A05"]),
    ("LowLight|Shot_low", ["A01", "A02", "A05", "A03"]),
    ("Motion_k21|Normal", ["A01", "A02", "A04"]),
]
ARM_SPEC = [("D02", 42, "CONTROL"), ("D02", 42, "ALL_FIVE_TARGETED"),
            *[("D02", 42, "SINGLE_" + f) for f in FAMILIES],
            ("D02", 43, "CONTROL"), ("D02", 43, "ALL_FIVE_TARGETED"),
            ("D02", 44, "CONTROL"), ("D02", 44, "ALL_FIVE_TARGETED"),
            ("D04", 42, "CONTROL"), ("D04", 42, "ALL_FIVE_TARGETED"),
            ("D04", 43, "CONTROL"), ("D04", 43, "ALL_FIVE_TARGETED"),
            ("D04", 44, "CONTROL"), ("D04", 44, "ALL_FIVE_TARGETED")]
AREAS = ("all", "tiny", "small", "medium", "large")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, rows):
    if not rows:
        raise ValueError("Empty evidence table: " + str(path))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)


def verify(folder):
    for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        expected, relative = line.split(maxsplit=1)
        assert digest(folder / relative.strip()) == expected, relative


def metrics(r):
    return {**{f"{a}_AP_pct": 100 * float(r[a + "_map50_95"]) for a in AREAS},
            "AP50_pct": 100 * float(r["all_map50"]), "AR_pct": 100 * float(r["all_ar50_95"]),
            "tiny_low_pct": 100 * float(r["tiny_ci_low"]), "tiny_high_pct": 100 * float(r["tiny_ci_high"]),
            "latency_ms": r["latency_ms"], "latency_low_ms": r["latency_ci_low_ms"],
            "latency_high_ms": r["latency_ci_high_ms"], "state10": r["decision_tiny10"],
            "hardware": r["hardware_label"], "cache": r["latency_cache"],
            "source_run": r["source_run"], "source_pair": r["source_pair"]}


def main(out):
    verify(MATRIX)
    verify(BOUND)
    verify(DRAFT)
    assert load(MATRIX / "summary.json")["status"] == "COMPLETE"
    rows = read(MATRIX / "verified_measured_matrix.csv")
    assert len(rows) == len({(r["p_id"], r["D"]) for r in rows}) == 4000
    assert all(r["images"] == "1610" and r["analysis_admitted"] == "True" for r in rows)
    by = {(r["p_slot"], r["D"]): r for r in rows}
    P = sorted({r["p_slot"] for r in rows})
    D = sorted({r["D"] for r in rows})
    assert len(P) == 200 and len(D) == 20
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(W2))
    import validate_geometry as render
    import numpy as np
    # Use the unchanged model and renderer for every new diagnostic.
    uv = W2 / "fm_p.uvl"
    catalog_file = out / "bdd_catalog.json"
    subprocess.run([str(ROOT / ".venv_flamapy/Scripts/python.exe"), "-B",
                    str(W4 / "bdd_catalog.py"), str(uv), str(catalog_file),
                    "--seed", "20261207", "--size", "100"], check=True)
    catalog = {tuple(c) for c in load(catalog_file)["catalog"]}
    assert len(catalog) == 46368
    attrs = render.choose_parameters()
    sample = np.random.default_rng(42).integers(0, 256, (64, 92, 3), dtype=np.uint8)
    pplan = []
    diagnostic_arms = {}
    frozen = read(BOUND / "MINIMAL_EVALUATION_PLAN.csv")
    assert {r["P"] for r in frozen} == {f"PSET{i:03d}" for i in MAIN_P}
    reference = by["PSET101", "D02"]
    for num in MAIN_P:
        slot = f"PSET{num:03d}"
        r = by[slot, "D02"]
        pplan.append(dict(P=slot, p_id=r["p_id"], features=r["p_features"],
                          group="MAIN", recipe_json=r["numeric_recipe_json"],
                          recipe_sha256=r["p_recipe_sha256"], render_seed=r["render_seed"],
                          annotation_mode=r["annotation_mode"], dataset_sha256=r["dataset_sha256"],
                          member_sha256=r["test_dev_members_sha256"], baseline_D02="REUSE_ACCEPTED_4000",
                          baseline_D04="REUSE_ACCEPTED_4000"))
    for j, (features, arms) in enumerate(DIAGNOSTICS, 1):
        leaves = tuple(sorted(features.split("|")))
        assert leaves in catalog and render.model.valid_leaves(leaves)
        same = [r for r in rows if r["D"] == "D02" and r["p_features"] == "|".join(leaves)]
        assert len(same) <= 1
        recipe = render.model.recipe(leaves, attrs)
        seed = int(reference["render_seed"])
        a, t = render.generate(sample, leaves, attrs, "epoch1fixture", seed)
        b, u = render.generate(sample, leaves, attrs, "epoch1fixture", seed)
        assert a.shape == sample.shape and a.dtype == np.uint8 and np.array_equal(a, b) and t == u
        pid = render.model.configuration_id(leaves)
        if same:
            r = same[0]
            assert pid == r["p_id"] and json.loads(r["numeric_recipe_json"]) == recipe
            slot = r["p_slot"]
        else:
            slot = f"DIAG{j:02d}"
        diagnostic_arms[slot] = arms
        pplan.append(dict(P=slot, p_id=pid, features="|".join(leaves), group="DIAGNOSTIC",
                          recipe_json=json.dumps(recipe, sort_keys=True, separators=(",", ":")),
                          recipe_sha256=identity(recipe), render_seed=seed,
                          annotation_mode="ORIGINAL_GT", dataset_sha256=reference["dataset_sha256"],
                          member_sha256=reference["test_dev_members_sha256"],
                          baseline_D02="REUSE_ACCEPTED_4000" if same else "NEW_BASELINE_REQUIRED",
                          baseline_D04="NOT_REQUESTED"))
    assert len(pplan) == len({r["p_id"] for r in pplan}) == 16
    for p in pplan:
        leaves = tuple(p["features"].split("|"))
        assert leaves in catalog and render.model.configuration_id(leaves) == p["p_id"]
        assert p["recipe_sha256"] == identity(json.loads(p["recipe_json"]))
    write(out / "P_MANIFEST.csv", pplan)
    recipes = load(DRAFT / "frozen_recipe_sources.json")
    save(out / "frozen_recipe_sources.json", recipes)
    for name in ("STATIC_GAP_MAPPING.csv", "STATIC_COVERAGE_BEFORE_AFTER.csv"):
        shutil.copyfile(DRAFT / name, out / name)
    audit = read(DRAFT / "HISTORICAL_REUSE_AUDIT.csv")
    for a in audit:
        a["decision"] = ("EVALUATION_ONLY" if a["decision"].startswith("REUSE_INITIALIZATION") else
                         "HISTORICAL_REFERENCE")
    write(out / "HISTORICAL_REUSE_AUDIT.csv", audit)
    draft = {(r["D"], int(r["seed"]), r["strategy"]): r for r in read(DRAFT / "TRAINING_MANIFEST.csv")}
    train = []
    evals = []
    for i, (d, seed, strategy) in enumerate(ARM_SPEC, 1):
        aid = f"A{i:02d}"
        stage = 3 if i in (1,2,12,13) else 5 if 3 <= i <= 7 else 4
        original = draft[(d, seed, strategy)]
        schedule = json.loads(original["schedule_json"])
        schedule["warmup_epochs"] = 0.0
        assert schedule["epochs"] == 1 and schedule["close_mosaic"] == 0
        arm = dict(original, arm_id=aid, stage=stage, schedule_json=json.dumps(schedule, sort_keys=True),
                   status="WAITING_NEW_PROTOCOL_GPU_AUTHORIZATION")
        train.append(arm)
        ctrl = f"A{ARM_SPEC.index((d, seed, 'CONTROL'))+1:02d}"
        for p in pplan:
            if p["group"] == "DIAGNOSTIC" and aid not in diagnostic_arms[p["P"]]:
                continue
            if p["group"] == "DIAGNOSTIC" and d != "D02":
                continue
            baseline = by.get((p["P"], d))
            evals.append(dict(arm_id=aid, control_arm=ctrl, P=p["P"], p_id=p["p_id"],
                 D=d, model=arm["model"], seed=seed, strategy=strategy, eval_stage=6 if p["group"]=="DIAGNOSTIC" else stage,
                 images=1610, infer_px=1280, precision="FP32", mode="FullFrame", class_scope="native10",
                 p_recipe_sha256=p["recipe_sha256"], dataset_sha256=p["dataset_sha256"],
                 member_sha256=p["member_sha256"], render_seed=p["render_seed"],
                 original_pair_id=baseline["pair_id"] if baseline else "NEW_BASELINE_REQUIRED",
                 bootstrap_draws=200, bootstrap_seed=20261207, status="PLANNED_NOT_MEASURED"))
    assert len(train) == 17 and len(evals) == 189
    keys = {(r["arm_id"], r["P"]) for r in evals}
    assert len(keys) == 189 and all((r["control_arm"], r["P"]) in keys for r in evals)
    write(out / "TRAINING_MANIFEST.csv", sorted(train, key=lambda x: (x["stage"], x["arm_id"])))
    write(out / "EVALUATION_MANIFEST.csv", sorted(evals, key=lambda x: (x["eval_stage"], x["arm_id"], x["P"])))
    gap_count = {}
    for tau in (3,5,7,10):
        states = Counter("COVERED" if any(by[p,d][f"decision_tiny{tau}"]=="PASS" for d in D)
                         else "GAP" if all(by[p,d][f"decision_tiny{tau}"]=="FAIL" for d in D)
                         else "UNCERTAIN" for p in P)
        gap_count[tau] = dict(states)
    assert [gap_count[k]["COVERED"] for k in (3,5,7,10)] == [37,26,13,3]
    chosen = ["D04","D09","D11","D19"]
    assert all(sum(any(by[p,d][f"decision_tiny{tau}"]=="PASS" for d in chosen) for p in P)
                   == gap_count[tau]["COVERED"] for tau in (3,5,7,10))
    assert sum(max(float(by[p,d]["tiny_map50_95"]) for d in D)<.001 for p in P)==74
    pass_rows = [r for r in rows if r["D"]=="D19" and r["decision_tiny10"]=="PASS"]
    assert len(pass_rows)==3
    comparison=[]
    for r in pass_rows:
        slot = r["p_slot"]
        for d in ("D19","D18","D02","D04"):
            cell = by[slot,d]
            comparison.append(dict(P=slot, p_id=cell["p_id"], features=cell["p_features"],
                recipe_json=cell["numeric_recipe_json"], D=d, model=cell["model"], infer_px=cell["infer_px"],
                checkpoint_sha256=cell["checkpoint_sha256"], **metrics(cell),
                D19_minus_D18_tiny_pp=100*(float(r["tiny_map50_95"])-float(by[slot,"D18"]["tiny_map50_95"])),
                same_checkpoint_D18_D19=(r["checkpoint_sha256"]==by[slot,"D18"]["checkpoint_sha256"])))
    write(out / "D19_EXCLUSIVE_PASS_ANALYSIS.csv", comparison)
    baselines=[]
    for p in pplan:
        for d in ("D02","D04") if p["group"]=="MAIN" else ("D02",):
            r=by.get((p["P"],d))
            if r:
                baselines.append(dict(P=p["P"], D=d, p_id=p["p_id"], pair_id=r["pair_id"],
                    baseline_state="REUSE_ACCEPTED_4000", checkpoint_sha256=r["checkpoint_sha256"],
                    predictions_sha256=r["predictions_sha256"], ground_truth_sha256=r["ground_truth_sha256"], **metrics(r)))
            else:
                baselines.append(dict(P=p["P"], D=d, p_id=p["p_id"], pair_id="",
                    baseline_state="NEW_BASELINE_REQUIRED", checkpoint_sha256=reference["checkpoint_sha256"],
                    predictions_sha256="", ground_truth_sha256="", **{k:"NA" for k in metrics(reference)}))
    write(out / "ORIGINAL_BASELINE.csv", baselines)
    write(out / "ARM_STATUS.csv", [dict(arm_id=a["arm_id"], stage=a["stage"], model=a["model"], seed=a["seed"],
        strategy=a["strategy"], status="NOT_STARTED", completed_epochs=0, measured_eval_cells=0,
        checkpoint_sha256="", blocker="NO_CURRENT_PROTOCOL_SPECIFIC_GPU_ALLOCATION") for a in train])
    for name in ("DETECTOR_PRUNING.csv","DEGRADATION_FAILURE_BOUNDARY.csv","RESOLUTION_BENEFIT_BOUNDARY.csv",
                 "RETRAINING_BENEFIT_BOUNDARY.csv","GAP_CLOSURE_FEASIBILITY.csv"):
        shutil.copyfile(BOUND/name, out/name)
    # Historical regions are not new training efficacy labels.
    regions=[]
    for p in P:
        state="COVERED" if any(by[p,d]["decision_tiny10"]=="PASS" for d in D) else (
            "GAP" if all(by[p,d]["decision_tiny10"]=="FAIL" for d in D) else "UNCERTAIN")
        best=max((by[p,d] for d in D), key=lambda r:float(r["tiny_map50_95"]))
        low=[r for r in (by[p,"D12"], by[p,"D18"], by[p,"D19"]) if r["D"]!="D19"]
        pass_d=[d for d in D if by[p,d]["decision_tiny10"]=="PASS"]
        region=("B" if state=="COVERED" and pass_d==["D19"] and all(r["decision_tiny10"]=="FAIL" for r in low)
                else "A" if state=="COVERED" else "U")
        regions.append(dict(P=p,p_id=best["p_id"],features=best["p_features"],original20_state=state,
            region=region,pass_D="|".join(pass_d),best_D=best["D"],best_tiny_pct=100*float(best["tiny_map50_95"]),
            shortfall10_pp=max(0,10-100*float(best["tiny_map50_95"])),new_training_state="NOT_MEASURED",
            decision="USE_MEASURED_PASS" if pass_d else "DO_NOT_DEPLOY_UNKNOWN; DIAGNOSTIC_CANDIDATE"))
    write(out / "DETECTOR_OPTIMIZATION_GUIDANCE.csv", regions)
    write(out / "MINIMAL_FOLLOWUP_PLAN.csv", [dict(P=p["P"], group=p["group"], p_id=p["p_id"],
        features=p["features"], baseline_D02=p["baseline_D02"], baseline_D04=p["baseline_D04"],
        planned_arm_cells=sum(e["P"]==p["P"] for e in evals), status="FROZEN_NOT_MEASURED") for p in pplan])
    controls = [VM48/"vm48_formal_rq4_d4_noise_jpeg_epoch1_20261128T052031_fd10a390/CONTROL/training_acceptance.json",
                VM48/"vm48_formal_rq4_d4_noise_jpeg_epoch1_testdev_20261128T092251_4067fe9d/NOISE_JPEG/training_acceptance.json"]
    costs = [float(load(p)["training_wall_seconds"]) for p in controls]
    device_pairs=[float(r["worker_pair_wall_seconds"]) for r in rows
        if r["D"] in ("D02","D04") and r["hardware_label"]=="RTX_4060_LAPTOP" and r["worker_pair_wall_seconds"]]
    missing=sum(b["baseline_state"]=="NEW_BASELINE_REQUIRED" for b in baselines)
    summary=dict(status="CPU_FREEZE_COMPLETE_GPU_NOT_ADMITTED", measured_formal_campaign_pairs=4000,
        original_threshold_counts=gap_count, original_baseline_reused=sum(b["baseline_state"]!="NEW_BASELINE_REQUIRED" for b in baselines),
        additional_base_cells=missing, exact_reuse_arms=0, new_arms_planned=17, new_arms_completed=0,
        training_evaluation_cells_planned=189, training_evaluation_cells_completed=0,
        planned_training_eval_images=189*1610, extra_baseline_images=missing*1610, main_P=10, diagnostic_P=6,
        original_high_resolution_PASS=len(pass_rows), old_training_measured_seconds=costs,
        old_training_scope="100-epoch schedule stopped after epoch 1, not genuine one-epoch schedule",
        historical_4060_pair_wall_count=len(device_pairs), historical_4060_pair_wall_median_seconds=median(device_pairs) if device_pairs else None,
        historical_4060_pair_wall_p90_seconds=quantiles(device_pairs,n=10)[-1] if len(device_pairs)>10 else None,
        disk_free_GiB=shutil.disk_usage(ROOT).free/1024**3,
        authorization_gate="Prior 73-cell authorization has different exact scope; no current one-epoch allocation.",
        scope="LIMITED_TEST_DEV_BENCHMARK; retrospective P selection, not independent confirmation")
    save(out/"summary.json",summary)
    sources=[MATRIX/"verified_measured_matrix.csv", MATRIX/"SHA256SUMS.txt",BOUND/"SHA256SUMS.txt",
             BOUND/"MINIMAL_EVALUATION_PLAN.csv", DRAFT/"SHA256SUMS.txt",uv,
             W2/"render_bindings.json",PKG/"VM48_formal_rq4_package.zip",Path(__file__),*controls]
    save(out/"source_manifest.json",{str(p):digest(p) for p in sources})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
