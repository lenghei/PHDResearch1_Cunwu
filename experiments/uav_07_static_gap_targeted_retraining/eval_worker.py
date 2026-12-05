"""Evaluate verified epoch-one checkpoints with the accepted asynchronous pipeline."""
import argparse
from datetime import datetime,timezone
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

from prepare import ROOT,E5,MATRIX,read,load,digest

W5=ROOT/"main/experiments/uav_05_evaluation"
R1=E5/"round1_int8_20261202T063306Z_672bb4fe"
OPT=ROOT/"staging/round3_coco_acceleration"
RAW=ROOT/"staging/round2_raw_cache_speedup"
SCORER=ROOT/"staging/uav_gap_round2_4060_173/score_adaptive.py"
sys.path[:0]=[str(R1),str(W5),str(ROOT/"main/code"),str(OPT),str(RAW)]
import run_testdev_101p as core
from pipeline import read_cache
from parallel_pairs import INFERENCE_FILES,watch_lease
from adaptive_cpu_scoring import AdaptiveScoringPool
import fast_prediction_io as fast
from raw_cache_local import build_cache,read_raw_image


def baseline_source(r):
    base=(ROOT.parent/"uavgap2/datasets/local_runs/uav_05_evaluation/round2_5080/pairs"
          if r["source_dataset"]=="R2_5080" else E5/r["source_run"]/"pairs")
    folder=base/r["source_pair"]
    core.require(digest(folder/"COMPLETE.json")==r["source_receipt_sha256"],"Original receipt changed.")
    binding=core.load(folder/"configuration.json")
    core.verify_pair(folder,binding)
    core.require(digest(folder/"ground_truth.json")==r["ground_truth_sha256"] and
        digest(folder/"predictions.jsonl.gz")==r["predictions_sha256"],"Original evidence differs.")
    return folder


def pixels_from(path):
    return [(int(r["image_id"]),r["pixel_sha256"]) for r in
            (json.loads(s) for s in path.open(encoding="utf-8-sig"))]


def verify_lease(run,stage):
    lease=load(run/"leases"/(f"EVAL{stage}.json"))
    core.require(lease["token"]==os.environ.get("UAVGAP_EPOCH1_TOKEN") and
        digest(run/"authorization.json")==lease["authorization_sha256"],"Missing evaluation lease.")
    remaining=(datetime.fromisoformat(lease["deadline_utc"])-datetime.now(timezone.utc)).total_seconds()
    core.require(remaining>60,"Evaluation lease expired.")
    for path,h in load(run/"protocol.json")["source_sha256"].items():
        core.require(digest(Path(path))==h,"Frozen source changed: "+path)
    return lease,perf_counter()+remaining


def checkpoint(run, row, contracts):
    aid=row["arm_id"]
    if aid=="ORIGINAL_D02":
        c=contracts["A01"];path=ROOT/c["source_checkpoint"]
        assert digest(path)==c["source_checkpoint_sha256"]
        return path,c["source_checkpoint_sha256"]
    folder=run/"arms"/aid
    rec=load(folder/"training_acceptance.json");contract=contracts[aid];plan=load(folder/"protocol.json")
    assert rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471
    assert rec["optimizer_updates"]==contract["expected"]["updates"]==rec["EMA_updates"]
    assert plan["source_checkpoint_sha256"]==contract["source_checkpoint_sha256"]
    assert plan["args"]["seed"]==contract["args"]["seed"] and plan["args"]["epochs"]==1
    path=Path(rec["selected_checkpoint"]["path"])
    assert path.parent==folder/"weights" and path.name=="epoch0001_fp32.pt"
    assert digest(path)==rec["selected_checkpoint"]["sha256"]
    return path,rec["selected_checkpoint"]["sha256"]


def infer(target,binding,folder,cached,path,new_weight):
    import torch
    from ultralytics import YOLO
    from main.labels import VIS_NAMES
    from main.training_health import model_health
    from main.predictor import IEEEDetectionPredictor

    class Traced(IEEEDetectionPredictor):
        def preprocess(self,images):
            tensor=super().preprocess(images)
            self.trace={"NCHW":list(tensor.shape),"dtype":str(tensor.dtype)}
            return tensor

    start=perf_counter()
    if new_weight:
        state=torch.load(path,map_location="cpu",weights_only=False)
        net=state["ema"]
        assert state["epoch"]==0 and net is not None
        assert all(t.dtype==torch.float32 for t in net.state_dict().values() if t.is_floating_point())
        model_health(net)
        del net,state
    model=YOLO(str(path));loaded=perf_counter()
    assert list(model.names.values())==VIS_NAMES
    model_health(model.model)
    cfg=dict(predictor=Traced,imgsz=1280,batch=1,device="0",half=False,conf=.001,iou=.7,max_det=3000,
        end2end=False,rect=False,agnostic_nms=False,classes=None,augment=False,save=False,verbose=False)
    def predict(image):
        with torch.inference_mode():
            result,=model.predict(source=image,**cfg)
        trace=model.predictor.trace
        assert trace["NCHW"]==[1,3,1280,1280] and trace["dtype"]=="torch.float32"
        assert result.orig_shape==image.shape[:2] and not bool(model.predictor.model.end2end)
        data=result.boxes.data.detach().cpu().numpy()
        import numpy as np
        assert np.isfinite(data).all()
        return data,trace,result.speed
    try:
        return fast.infer_pair(target,binding,folder,cached,predict,None,None,
            torch.cuda.synchronize,torch.cuda.reset_peak_memory_stats,
            lambda:{"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes":torch.cuda.max_memory_reserved()},
            samples=200,seed=20261207,clock_origin=start,model_load_seconds=loaded-start,prepare_seconds=perf_counter()-loaded)
    finally:
        del model
        torch.cuda.empty_cache()


def remove_cache_pixels(folder,rows,cache_root):
    # Only new, fully consumed cache pixel files are removed; manifests and GT remain.
    assert folder.parent.resolve()==cache_root.resolve() and folder.resolve().is_relative_to(cache_root.resolve())
    for row in rows:
        for suffix in (".png",".bgr"):
            path=folder/f"{row['image_id']:04d}{suffix}"
            if path.exists():path.unlink()


def main(run,stage):
    lease,deadline=verify_lease(run,stage)
    watch_lease(lease["parent_pid"],deadline)
    folder=run/"evaluation"/f"stage{stage}"
    core.runtime(folder)
    import torch,cv2,psutil,shutil
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cv2.setNumThreads(1);torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9)
    fast.read_cache_image=read_raw_image
    plan=Path(load(run/"protocol.json")["plan_dir"])
    contracts=load(plan/"TRAINING_CONTRACTS.json")
    ptable={r["P"]:r for r in read(plan/"P_MANIFEST.csv")}
    rows=[r for r in read(plan/"EVALUATION_MANIFEST.csv") if int(r["eval_stage"])==stage]
    if stage==6:
        for original in read(plan/"ORIGINAL_BASELINE.csv"):
            if original["baseline_state"]=="NEW_BASELINE_REQUIRED":
                p=ptable[original["P"]]
                rows.append(dict(arm_id="ORIGINAL_D02",control_arm="ORIGINAL_D02",P=p["P"],p_id=p["p_id"],
                    D="D02",model="YOLOv8s T1280",seed="",strategy="ORIGINAL",eval_stage=6,images="1610",
                    infer_px="1280",precision="FP32",mode="FullFrame",class_scope="native10",
                    p_recipe_sha256=p["recipe_sha256"],dataset_sha256=p["dataset_sha256"],member_sha256=p["member_sha256"],
                    render_seed=p["render_seed"],original_pair_id="",bootstrap_draws="200",bootstrap_seed="20261207",
                    status="PLANNED_NOT_MEASURED"))
    assert len(rows)=={3:40,4:80,5:50,6:24}[stage]
    ck={r["arm_id"]:checkpoint(run,r,contracts) for r in rows}
    groups=defaultdict(list)
    for r in rows:groups[r["P"]].append(r)
    core.require(core.sha256(core.TEST)==rows[0]["dataset_sha256"] and
        core.sha256(core.MEMBERS)==rows[0]["member_sha256"],"Dataset identity changed.")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in
             core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    assert len(members)==1610
    renderer=core.generator()
    cache_root=run/"cache";cache_root.mkdir(exist_ok=True)
    pairs=folder/"pairs";pairs.mkdir()
    staged=folder/"inferred";staged.mkdir()
    ticket={"token":lease["token"],"parent_pid":os.getpid(),"deadline":deadline}
    core.write(folder/"ticket.json",ticket)
    references=defaultdict(list)
    orig={r["pair_id"] for r in read(plan/"ORIGINAL_BASELINE.csv") if r["baseline_state"]=="REUSE_ACCEPTED_4000"}
    for r in read(MATRIX/"verified_measured_matrix.csv"):
        if r["pair_id"] in orig and r["p_slot"] in groups:
            references[r["p_slot"]].append(baseline_source(r))
    def record(**v):
        with (folder/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(v,utc=datetime.now(timezone.utc).isoformat()))+"\n")
        if v.get("stage")!="SCORER_LIMIT":print(v,flush=True)
    def cached_for(slot):
        p=ptable[slot]
        target=cache_root/slot
        key=core.identity({"dataset":p["dataset_sha256"],"P":p["p_id"],"recipe":p["recipe_sha256"]})
        if target.exists():
            cached=read_cache(target,key,[m["image_id"] for m in members])
            core.require(all((target/f"{r['image_id']:04d}.bgr").is_file() for r in cached["rows"]),"Retained raw cache missing.")
            cached["cache_generation_seconds"]=0.
        else:
            reader=core.OriginalZIP(core.TEST,1610)
            try:
                cached=build_cache(target,key,dict(leaves=p["features"].split("|"),recipe=json.loads(p["recipe_json"]),
                    seed=int(p["render_seed"]),annotation_mode=p["annotation_mode"]),members,reader,renderer.generate,
                    workers=8 if stage in (3,6) else 4)
            finally:reader.close()
        actual=[(r["image_id"],r["pixel_sha256"]) for r in cached["rows"]]
        for ref in references[slot]:
            core.require(actual==pixels_from(ref/"image_manifest.jsonl") and
                digest(target/"ground_truth.json")==digest(ref/"ground_truth.json"),"Original pixels/GT differ: "+slot)
        record(stage="CACHE_VERIFIED",P=slot,pixels=1610,historical_sources=len(references[slot]),
               seconds=cached["cache_generation_seconds"])
        return cached
    def score(staged_cell,target):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",UAVGAP_R1_PIPELINE_LEASE=lease["token"])
        left=deadline-perf_counter()
        core.require(left>1,"Scoring lease elapsed.")
        subprocess.run([sys.executable,"-B",str(SCORER),str(staged_cell),str(target),str(folder)],
                       env=env,check=True,timeout=left)
    def collect(future,stage_cell,target):
        future.result()
        data=core.load(target/"configuration.json");core.verify_pair(target,data)
        record(stage="COMPLETE",pair_id=target.name,receipt_sha256=digest(target/"COMPLETE.json"))
        # The final verified pair retains the exact prediction and GT files.
        assert stage_cell.parent.resolve()==staged.resolve()
        for name in (*INFERENCE_FILES,"COMPLETE.json"):
            (stage_cell/name).unlink()
        stage_cell.rmdir()
    # One GPU producer; verified scoring runs concurrently in adaptive 2–3 CPU slots.
    slots=list(groups);pending=None
    with AdaptiveScoringPool(score,collect,on_limit=lambda v:record(stage="SCORER_LIMIT",**v)) as scoring, ThreadPoolExecutor(max_workers=1) as cache_pool:
        for i,slot in enumerate(slots):
            core.require(deadline-perf_counter()>60,"Evaluation deadline approaching.")
            p=ptable[slot]
            c=pending.result() if pending is not None else cached_for(slot)
            pending=None
            # Prebuild only one lookahead cache when it fits the resource reserve.
            if i+1<len(slots):
                nextslot=slots[i+1]
                if (cache_root/nextslot).exists() or (shutil.disk_usage(cache_root).free>=30*2**30 and psutil.virtual_memory().available>=9*2**30):
                    pending=cache_pool.submit(cached_for,nextslot)
            target_cache=cache_root/slot
            for e in groups[slot]:
                scoring.before_inference()
                path,sha=ck[e["arm_id"]]
                cell=f"{slot}__{e['arm_id']}"
                r=dict(e,pair_id=cell,p_slot=slot,p_features=p["features"],numeric_recipe_json=p["recipe_json"],
                    annotation_mode=p["annotation_mode"],checkpoint_sha256=sha,checkpoint=str(path),
                    batch="1",conf=".001",nms_iou=".7",max_det="3000",train_px="1280",split="VisDrone2019-DET-test-dev")
                b=core.base_binding(dict(protocol="UAV07_STATIC_GAP_EPOCH1_189_V1",images=1610,
                    scope="LIMITED_TEST_DEV_BENCHMARK",cache_manifest_sha256=digest(target_cache/"manifest.json"),
                    gt_sha256=digest(target_cache/"ground_truth.json"),cache="raw_bgr_pixel_verified",
                    runtime=core.runtime_binding()),r)
                start=perf_counter()
                print(f"Evaluating {cell} with 1610 shared images",flush=True)
                infer(staged/cell,b,target_cache,c,path,e["arm_id"]!="ORIGINAL_D02")
                record(stage="INFERENCE_ONLY",pair_id=cell,seconds=perf_counter()-start)
                scoring.enqueue(staged/cell,pairs/cell)
            if stage in (5,6):
                remove_cache_pixels(target_cache,c["rows"],cache_root)
        scoring.finish()
    complete=[d for d in pairs.iterdir() if (d/"COMPLETE.json").exists()]
    core.require(len(complete)==len(rows),"Evaluation group incomplete.")
    core.write(folder/"result.json",dict(status="COMPLETE",cells=len(complete),image_evaluations=1610*len(complete)))
    print(f"Stage {stage}: {len(complete)} pairs sealed",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--stage",type=int,required=True)
    a=p.parse_args();main(a.run.resolve(),a.stage)
