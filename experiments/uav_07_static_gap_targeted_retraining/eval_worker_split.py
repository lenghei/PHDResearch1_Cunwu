"""Resume the old-computer partition with read-only retained caches."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter,sleep

import eval_worker as previous
from prepare import ROOT,MATRIX,read,load,digest
from pipeline import verify
import psutil

GIB=2**30
MIN_AVAILABLE=5.5*GIB


def memory_admission(deadline):
    until=min(deadline,perf_counter()+120)
    while psutil.virtual_memory().available<MIN_AVAILABLE:
        if perf_counter()>=until:raise RuntimeError("Insufficient RAM for one isolated evaluation process.")
        sleep(3)


def infer_only(run,stage,job):
    lease,deadline=previous.verify_lease(run,stage)
    previous.watch_lease(lease["parent_pid"],deadline)
    folder=run/"evaluation"/f"stage{stage}"
    previous.core.runtime(folder)
    import torch,cv2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cv2.setNumThreads(1);torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9)
    previous.fast.read_cache_image=previous.read_raw_image
    data=load(job)
    cache=Path(data["cache"])
    cached=previous.read_cache(cache,data["cache_key"],data["member_ids"])
    cached["cache_generation_seconds"]=data["cache_generation_seconds"]
    path=Path(data["checkpoint"])
    assert digest(path)==data["binding"]["pair"]["checkpoint_sha256"]
    previous.infer(Path(data["target"]),data["binding"],cache,cached,path,data["new_weight"])


def main(run,stage):
    lease,deadline=previous.verify_lease(run,stage)
    previous.watch_lease(lease["parent_pid"],deadline)
    folder=run/"evaluation"/f"stage{stage}"
    previous.core.runtime(folder)
    import cv2,shutil
    cv2.setNumThreads(1)
    plan=Path(load(run/"protocol.json")["plan_dir"])
    protocol=load(run/"protocol.json")
    source=Path(protocol["retained_run"])
    retained_caches=[Path(p) for p in protocol["retained_cache_roots"]]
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
    ck={r["arm_id"]:previous.checkpoint(source if r["arm_id"] in ("A01","A02","A12","A13") else run,r,contracts) for r in rows}
    groups=defaultdict(list)
    for r in rows:groups[r["P"]].append(r)
    core=previous.core
    core.require(core.sha256(core.TEST)==rows[0]["dataset_sha256"] and
        core.sha256(core.MEMBERS)==rows[0]["member_sha256"],"Dataset identity changed.")
    members=[{k:v for k,v in json.loads(s).items() if k!="image_stem"} for s in
             core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    ids=[m["image_id"] for m in members]
    assert len(ids)==1610
    renderer=core.generator()
    cache_root=run/"cache";cache_root.mkdir(exist_ok=True)
    pairs=folder/"pairs";pairs.mkdir(exist_ok=True)
    staged=folder/"inferred";staged.mkdir(exist_ok=True)
    jobs=folder/"jobs";jobs.mkdir()
    ticket={"token":lease["token"],"parent_pid":os.getpid(),"deadline":deadline}
    core.write(folder/"ticket.json",ticket)
    orig={r["pair_id"] for r in read(plan/"ORIGINAL_BASELINE.csv") if r["baseline_state"]=="REUSE_ACCEPTED_4000"}
    references=defaultdict(list)
    for r in read(MATRIX/"verified_measured_matrix.csv"):
        if r["pair_id"] in orig and r["p_slot"] in groups:
            references[r["p_slot"]].append(previous.baseline_source(r))

    def record(**v):
        with (folder/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(v,utc=datetime.now(timezone.utc).isoformat()))+"\n")
        print(v,flush=True)

    def cached_for(slot):
        p=ptable[slot]
        target=next((r/slot for r in retained_caches if (r/slot/"COMPLETE.json").is_file() and (r/slot/"0001.bgr").is_file()),cache_root/slot)
        key=core.identity({"dataset":p["dataset_sha256"],"P":p["p_id"],"recipe":p["recipe_sha256"]})
        if target.exists():
            cached=previous.read_cache(target,key,ids)
            core.require(all((target/f"{r['image_id']:04d}.bgr").is_file() for r in cached["rows"]),"Retained raw cache missing.")
            cached["cache_generation_seconds"]=0.
        else:
            memory_admission(deadline)
            reader=core.OriginalZIP(core.TEST,1610)
            try:
                cached=previous.build_cache(target,key,dict(leaves=p["features"].split("|"),recipe=json.loads(p["recipe_json"]),
                    seed=int(p["render_seed"]),annotation_mode=p["annotation_mode"]),members,reader,renderer.generate,workers=4)
            finally:reader.close()
        actual=[(r["image_id"],r["pixel_sha256"]) for r in cached["rows"]]
        for ref in references[slot]:
            core.require(actual==previous.pixels_from(ref/"image_manifest.jsonl") and
                digest(target/"ground_truth.json")==digest(ref/"ground_truth.json"),"Original pixels/GT differ: "+slot)
        record(stage="CACHE_VERIFIED",P=slot,pixels=1610,historical_sources=len(references[slot]),
               seconds=cached["cache_generation_seconds"])
        return target,key,cached

    def launch(command,env=None):
        memory_admission(deadline)
        left=deadline-perf_counter()
        core.require(left>30,"Evaluation lease elapsed.")
        subprocess.run(command,env=env,check=True,timeout=left)

    for slot,group in groups.items():
        target_cache,key,c=cached_for(slot)
        p=ptable[slot]
        for e in group:
            path,sha=ck[e["arm_id"]]
            cell=f"{slot}__{e['arm_id']}"
            r=dict(e,pair_id=cell,p_slot=slot,p_features=p["features"],numeric_recipe_json=p["recipe_json"],
                annotation_mode=p["annotation_mode"],checkpoint_sha256=sha,checkpoint=str(path),
                batch="1",conf=".001",nms_iou=".7",max_det="3000",train_px="1280",split="VisDrone2019-DET-test-dev")
            b=core.base_binding(dict(protocol="UAV07_STATIC_GAP_EPOCH1_189_V1",images=1610,
                scope="LIMITED_TEST_DEV_BENCHMARK",cache_manifest_sha256=digest(target_cache/"manifest.json"),
                gt_sha256=digest(target_cache/"ground_truth.json"),cache="raw_bgr_pixel_verified",runtime=core.runtime_binding()),r)
            final=pairs/cell
            incoming=staged/cell
            if (final/"COMPLETE.json").exists():
                core.verify_pair(final,b)
                record(stage="RETAINED_COMPLETE",pair_id=cell,receipt_sha256=digest(final/"COMPLETE.json"))
                continue
            if (incoming/"COMPLETE.json").exists():
                core.require(load(incoming/"configuration.json")==b,"Retained inference binding differs.")
                verify(incoming,previous.INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":core.identity(b),"images":1610})
                record(stage="RETAINED_INFERENCE",pair_id=cell,receipt_sha256=digest(incoming/"COMPLETE.json"))
            else:
                start=perf_counter()
                job=jobs/(cell+".json")
                core.write(job,dict(cache=str(target_cache),cache_key=key,member_ids=ids,cache_generation_seconds=c["cache_generation_seconds"],
                    checkpoint=str(path),binding=b,target=str(incoming),new_weight=e["arm_id"]!="ORIGINAL_D02"))
                launch([sys.executable,"-B",str(Path(__file__).resolve()),"--run",str(run),"--stage",str(stage),"--infer-job",str(job)])
                record(stage="INFERENCE_ONLY",pair_id=cell,seconds=perf_counter()-start)
            start=perf_counter()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",UAVGAP_R1_PIPELINE_LEASE=lease["token"])
            launch([sys.executable,"-B",str(Path(__file__).with_name("score_single_optimized.py")),str(incoming),str(final),str(folder)],env)
            core.verify_pair(final,b)
            record(stage="COMPLETE",pair_id=cell,scoring_seconds=perf_counter()-start,receipt_sha256=digest(final/"COMPLETE.json"))
            # The complete pair owns the durable prediction files.
            assert incoming.parent.resolve()==staged.resolve()
            for name in (*previous.INFERENCE_FILES,"COMPLETE.json"):(incoming/name).unlink()
            incoming.rmdir()
        if stage in (5,6) and target_cache.parent==cache_root:
            previous.remove_cache_pixels(target_cache,c["rows"],cache_root)
    assert sum((f/"COMPLETE.json").is_file() for f in pairs.iterdir())==len(rows)
    core.write(folder/"result.json",dict(status="COMPLETE",cells=len(rows),image_evaluations=1610*len(rows)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--stage",type=int,required=True);p.add_argument("--infer-job",type=Path)
    a=p.parse_args()
    if a.infer_job:infer_only(a.run.resolve(),a.stage,a.infer_job)
    else:main(a.run.resolve(),a.stage)
