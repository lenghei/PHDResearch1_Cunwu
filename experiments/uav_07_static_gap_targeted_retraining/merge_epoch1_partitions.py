"""Merge sealed local and transferred epoch-one results without GPU work."""
import argparse
import json
import os
from pathlib import Path
from datetime import datetime,timezone
from prepare import ROOT,read,load,digest,write,save,verify
from eval_worker import core,pixels_from
import analyze_results

BASE=ROOT/"datasets/local_runs/uav_07_static_gap_targeted_retraining"
PLAN=BASE/"epoch1_diagnostic_20261205"
LOCAL=BASE/"epoch1_split_4060_20261205T113435Z_fe27994a"
REMOTE=BASE/"stage4_5080_import_20261206"
RELAY=ROOT.parent/"ug4/datasets/local_runs/uav_07_static_gap_targeted_retraining/stage4_4060_split_20261206T034016Z_33cf17"
REMOTE_ARMS={"A08","A09","A10","A11","A14","A15","A16","A17"}


def link_folder(src,dst):
    dst.mkdir(parents=True)
    for p in src.iterdir():
        if p.is_file():os.link(p,dst/p.name)


def training_identity(protocol):
    return sorted((r["image_id"],r["image_SHA256"],r["derived_label_SHA256"]) for r in protocol["train"])


def development_identity(protocol):
    return sorted((r["stem"],r["source_image_SHA256"],r["derived_label_SHA256"]) for r in protocol["development"])


def run(out):
    verify(PLAN)
    verify(REMOTE)
    assert load(LOCAL/"status.json")["state"]=="LOCAL_PARTITION_COMPLETE"
    assert load(REMOTE/"run/status.json")["state"]=="COMPLETE"
    assert load(RELAY/"status.json")["state"]=="COMPLETE"
    contracts=load(PLAN/"TRAINING_CONTRACTS.json")
    arms=read(PLAN/"TRAINING_MANIFEST.csv")
    prospective=read(PLAN/"EVALUATION_MANIFEST.csv")
    expected={f"{r['P']}__{r['arm_id']}":r for r in prospective}
    extras={f"{r['P']}__ORIGINAL_D02":r for r in read(PLAN/"ORIGINAL_BASELINE.csv") if r["baseline_state"]=="NEW_BASELINE_REQUIRED"}
    assert len(expected)==189 and len(extras)==5
    partition={name:{f"{r['P']}__{r['arm_id']}" for r in read(REMOTE/"assignment"/f"STAGE4_{name}_40.csv")} for name in ("4060","5080")}
    assert not partition["4060"]&partition["5080"]
    assert partition["4060"]|partition["5080"]=={k for k,v in expected.items() if v["eval_stage"]=="4"}
    ref=load(LOCAL/"arms/A01/protocol.json")
    train=training_identity(ref);val=development_identity(ref)
    assert len(train)==6471 and len(val)==548
    out.mkdir(parents=True,exist_ok=False)
    (out/"arms").mkdir()
    (out/"evaluation").mkdir()
    checkpoints={}; arm_rows=[]
    for a in arms:
        aid=a["arm_id"];remote=aid in REMOTE_ARMS
        source=(REMOTE/"training/arms" if remote else LOCAL/"arms")/aid
        rec=load(source/"training_acceptance.json");pr=load(source/"protocol.json");sup=load(source/"supervisor.json");c=contracts[aid]
        assert rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471
        assert rec["forward_batches"]==rec["backward_batches"]==3236 and rec["optimizer_updates"]==rec["EMA_updates"]==101
        assert sup["returncode"]==0 and sup["stop_reason"] is None
        assert pr["architecture"]==c["architecture"] and pr["source_checkpoint_sha256"]==c["source_checkpoint_sha256"]
        assert pr["targeted_recipe"]==c["recipe"] and pr["selection"]=="FIXED_EPOCH1_EMA"
        assert training_identity(pr)==train and development_identity(pr)==val
        diff={k:(v,pr["args"].get(k)) for k,v in c["args"].items() if pr["args"].get(k)!=v and k not in ("model","data","project","name")}
        assert not diff or (remote and diff=={"cls_remap":(False,None)}), (aid,diff)
        original=Path(rec["selected_checkpoint"]["path"])
        ck=source/"weights/epoch0001_fp32.pt" if remote else original
        assert digest(ck)==rec["selected_checkpoint"]["sha256"]
        checkpoints[aid]=rec["selected_checkpoint"]["sha256"]
        dst=out/"arms"/aid;dst.mkdir()
        for name in ("protocol.json","supervisor.json","augmentation_events.jsonl"):
            if (source/name).is_file():os.link(source/name,dst/name)
        # Derived path projection for the existing analysis reader; the imported receipt is preserved.
        projected={**rec,"selected_checkpoint":{**rec["selected_checkpoint"],"path":str(ck)}}
        save(dst/"training_acceptance.json",projected)
        arm_rows.append(dict(arm_id=aid,model=a["model"],seed=a["seed"],strategy=a["strategy"],training_device="RTX 5080 Laptop" if remote else "RTX 4060 Laptop",
            training_ultralytics=pr["library"],source_path=str(source),source_receipt_sha256=digest(source/"training_acceptance.json"),
            projected_receipt_sha256=digest(dst/"training_acceptance.json"),checkpoint_path=str(ck),checkpoint_sha256=checkpoints[aid],
            argument_difference_json=json.dumps(diff),anchor_exposures=6471,optimizer_updates=101,training_wall_seconds=rec["training_wall_seconds"]))
    write(out/"MERGED_ARM_PROVENANCE.csv",arm_rows)
    cell_rows=[];seen=set();pixels={}
    sources=[(LOCAL,["stage3","stage5","stage6"],"4060"),(RELAY,["stage4"],"4060"),(REMOTE,["stage4"],"5080")]
    for src,stages,device in sources:
        for stage in stages:
            folder=src/"evaluation"/stage/"pairs"
            for receipt in sorted(folder.glob("*/COMPLETE.json")):
                cell=receipt.parent.name;assert cell not in seen
                conf=load(receipt.parent/"configuration.json");r=conf["pair"]
                if cell in expected:
                    row=expected[cell]
                    assert all(r.get(k)==v for k,v in row.items()),(cell,{k:(r.get(k),v) for k,v in row.items() if r.get(k)!=v})
                    assert r["checkpoint_sha256"]==checkpoints[r["arm_id"]]
                else:
                    assert cell in extras and r["arm_id"]=="ORIGINAL_D02"
                    assert r["checkpoint_sha256"]==contracts["A01"]["source_checkpoint_sha256"]
                assert conf["images"]==1610 and conf["bootstrap"]=={"samples":200,"seed":20261207}
                assert r["split"]=="VisDrone2019-DET-test-dev" and r["precision"]=="FP32" and r["infer_px"]=="1280"
                assert r["conf"]==".001" and r["nms_iou"]==".7" and r["max_det"]=="3000" and r["batch"]=="1"
                if stage=="stage4":assert cell in partition[device]
                core.verify_pair(receipt.parent,conf)
                p=r["P"]; witness=pixels_from(receipt.parent/"image_manifest.jsonl");gt=digest(receipt.parent/"ground_truth.json")
                prior=pixels.setdefault(p,(witness,gt));assert prior==(witness,gt),(p,cell)
                assert conf["gt_sha256"]==gt
                dst=out/"evaluation"/stage/"pairs"/cell;link_folder(receipt.parent,dst)
                seen.add(cell)
                cell_rows.append(dict(pair_id=cell,P=p,arm_id=r["arm_id"],D=r["D"],evaluation_device=f"RTX {device} Laptop",
                    evaluation_torch=conf["runtime"]["packages"]["torch"],evaluation_ultralytics=conf["runtime"]["packages"]["ultralytics"],
                    source_run=str(src),source_pair=str(receipt.parent),receipt_sha256=digest(receipt),checkpoint_sha256=r["checkpoint_sha256"],
                    ground_truth_sha256=gt,images=1610,bootstrap_draws=200))
    assert seen==set(expected)|set(extras),(len(seen),set(expected)|set(extras)-seen)
    write(out/"MERGED_CELL_PROVENANCE.csv",cell_rows)
    save(out/"protocol.json",dict(plan_dir=str(PLAN),scope="LIMITED_TEST_DEV_BENCHMARK; retrospective selection",
        source_runs=[str(LOCAL),str(RELAY),str(REMOTE)],training_versions={"seed42":"8.4.210","seed43_44":"8.4.61"},
        limitations="Seed42 and seeds43/44 use different training hardware and Ultralytics versions; matched within-seed contrasts retained. Stage4 whole-P partition across devices; raw latency is device-specific.",
        expected_arms=17,expected_new_weight_cells=189,additional_baselines=5,merge_source_sha256=digest(Path(__file__))))
    os.link(LOCAL/"HISTORICAL_D04_DIAGNOSTIC_REFERENCES.csv",out/"HISTORICAL_D04_DIAGNOSTIC_REFERENCES.csv")
    print("Verified",len(arm_rows),"arms",len(cell_rows),"cells. Computing paired statistics.",flush=True)
    analyze_results.main(out)
    analysis=sorted((out/"analysis").iterdir())[-1]
    summary=load(analysis/"summary.json")
    assert summary["trained_arms"]==17 and summary["new_weight_cells"]==189 and summary["extra_baseline_cells"]==5 and not summary["partial"]
    # Attach machine identity to the derived metric table without changing any metrics.
    provenance={(r["P"],r["arm_id"]):r for r in cell_rows}
    metric=read(analysis/"EPOCH01_RESULTS.csv")
    for row in metric:
        source=provenance.get((row["P"],row["arm_id"]))
        row["evaluation_device"]=source["evaluation_device"] if source else "HISTORICAL_4000_SEE_SOURCE"
        row["evaluation_torch"]=source["evaluation_torch"] if source else "HISTORICAL"
        row["training_ultralytics"]=next((x["training_ultralytics"] for x in arm_rows if x["arm_id"]==row["arm_id"]),"ORIGINAL")
    write(analysis/"EPOCH01_RESULTS_WITH_DEVICE.csv",metric)
    save(out/"Final_acceptance.json",dict(status="COMPLETE_MEASURED_PARTITIONS_WITH_LIMITATIONS",
        trained_arms=17,new_weight_cells=189,extra_baseline_cells=5,image_evaluations=194*1610,analysis=str(analysis),
        source_manifest_sha256=digest(REMOTE/"SHA256SUMS.txt"),same_seed_matching=True,training_seed_platform_confounding=True))
    print("Complete",out,analysis,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.out.resolve())
