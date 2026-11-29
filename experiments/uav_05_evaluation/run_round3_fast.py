"""Continue Round 3 from verified sealed cells using lossless output acceleration."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import psutil

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
RUNS=ROOT/"datasets/local_runs/uav_05_evaluation"
R1=RUNS/"round1_int8_20261202T063306Z_672bb4fe"
PLAN=RUNS/"testdev_101p_5d/plans/4000_campaign_v4_three_rounds"
ROSTER=PLAN.parent/"200p20d_design_v5_two1536/detectors_20.csv"
ADAPTER=ROOT/"staging/uav_gap_round2_5080_pipeline"
OPT=ROOT/"staging/round3_coco_acceleration"
PRIOR=RUNS/"round3_execution_20261202T115423Z_f8ba3993"
sys.path[:0]=[str(R1),str(HERE),str(ROOT/"main/code"),str(ROOT/"main/experiments/uav_03_fmd_static_gap"),str(ADAPTER),str(OPT)]
import run_testdev_101p as core
from pipeline import verify
from parallel_pairs import INFERENCE_FILES, watch_lease
from fast_prediction_io import infer_pair, write_stream, prediction_rows
from testdev_cache_parallel import build_cache

LEASE="UAVGAP_R1_PIPELINE_LEASE"
SPECIAL={"D07","D08","D13","D14","D16"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def checked(folder,name):
    checks={name.strip():h for h,name in (line.split(maxsplit=1) for line in
        (folder/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    core.require(core.sha256(folder/name)==checks[name],f"Manifest SHA mismatch: {name}")
    return folder/name


def inputs(folder,preview=False):
    name="round3_pairs_preview.csv" if preview else "round3_pairs.csv"
    rows=read(checked(folder,name))
    plan=core.load(checked(folder,"round3_plan.json"))
    allowed={"PREVIEW_ONLY_WAIT_ROUND2"} if preview else {"ROUND3_FROZEN_PLAN_ONLY","ROUND3_R1_ONLY_FROZEN_PLAN_ONLY"}
    core.require(plan["status"] in allowed and plan["source_plan_sha256"]==core.sha256(PLAN/"pair_plan_4000.csv"),
                 "Round 3 selection not admitted")
    original={r["D"]:r for r in read(PLAN/"pair_plan_4000.csv") if r["p_slot"]=="PSET001"}
    roster={r["D"]:r for r in read(checked(ROSTER.parent,ROSTER.name))}
    groups={}
    fixed={r["p_id"] for r in read(PLAN/"degradations_200_slots.csv") if r["p_id"]}
    rules=read(checked(folder,"degradations_round3.csv"))
    for row in rows:
        groups.setdefault(row["p_slot"],[]).append(row)
        d=row["D"]
        p=row["p_id"]
        req=("D","model_id","d_id","checkpoint_sha256","train_px","infer_px","precision","mode","strategy",
             "postprocessing","preprocessing","tta","backend","d_features","split","images","dataset_sha256",
             "test_dev_members_sha256","class_scope","batch","conf","max_det","bootstrap_draws","bootstrap_seed",
             "tiny_ap_threshold","cached_latency_limit_ms","nms_iou")
        core.require(all(row[k]==original[d][k] or float(row[k])==float(original[d][k])
                         if k in ("tiny_ap_threshold","cached_latency_limit_ms","conf","nms_iou") else
                         row[k]==original[d][k] for k in req), f"Detector protocol changed: {d}")
        core.require(p not in fixed and row["pair_id"]==f"{p}__{row['d_id']}", "Invalid P/D identity")
        rule=next(r for r in rules if r["slot"]==row["p_slot"])
        core.require(rule["p_id"]==p and rule["recipe_sha256"]==row["p_recipe_sha256"] and
                     rule["selected_leaves"]==row["p_features"] and rule["numeric_recipe_json"]==row["numeric_recipe_json"] and
                     rule["validation"]=="BDD_VALID_CPU_RENDER_REPEAT_PASS","P validation changed")
        core.require(row["status"]=="PREVIEW_NOT_EXECUTABLE" if preview else
                     row["status"]==("BLOCKED_INT8" if d=="D11" else "NEW_PREFLIGHT_REQUIRED"),"Pair admission status changed")
    core.require(len(rows)==len({r["pair_id"] for r in rows})==400 and
                 len(groups)==20 and all(len(g)==20 and {r["D"] for r in g}==set(roster) for g in groups.values()),
                 "Invalid 20 x 20 matrix")
    return rows,groups,roster,plan


def modules():
    import portable_modes as modes
    modes.root=ROOT
    modes.infer_pair=infer_pair
    return modes


def preflight(folder,preview=False):
    rows,groups,roster,plan=inputs(folder,preview)
    files={}
    for d,r in roster.items():
        path=ROOT/r["weight_path"]
        core.require(path.is_file() and core.sha256(path)==r["checkpoint_sha256"],f"Checkpoint mismatch: {d}")
        files[r["weight_path"]]=r["checkpoint_sha256"]
    for path,expected in ((core.TEST,rows[0]["dataset_sha256"]),(core.MEMBERS,rows[0]["test_dev_members_sha256"])):
        core.require(core.sha256(path)==expected,"Wrong Test-dev source")
    adm=core.load(R1/"backend/engine_admission.json")
    bench=core.load(R1/"gpu_thread_benchmark.json")
    study=core.load(R1/"int8_multistream_study.json")
    core.require(adm["status"]=="INT8_TRAIN_CALIBRATED_BACKEND_PASS" and
                 adm["int8_sha256"]==bench["engine_sha256"]==core.sha256(R1/"backend/int8.engine") and
                 adm["calibration_manifest_sha256"]==core.sha256(R1/"calibration_manifest.csv") and
                 bench["selected_threads"]==6 and study["runtime"]==core.runtime_binding(),"D11 backend/runtime changed")
    core.require(core.sha256(R1/"backend/fp32.engine")==adm["fp32_sha256"],"FP32 comparator changed")
    modes=modules()
    modes.leaf.check_runtime(modes.leaf.RUNTIME)
    core.require((modes.options.SAHI/"sahi-0.11.36.dist-info").is_dir(),"SAHI runtime unavailable")
    modes.load_renderer()
    sources=[Path(__file__),ADAPTER/"portable_modes.py",R1/"parallel_pairs.py",R1/"bootstrap_adaptive.py",
             R1/"bounded_sparse_bootstrap.py",R1/"int8_streams.py",R1/"int8_detector.py",
             HERE/"testdev_cache_parallel.py",HERE/"testdev_supervisor.py",HERE/"pipeline.py",
             R1/"backend/engine_admission.json",R1/"gpu_thread_benchmark.json",OPT/"fast_prediction_io.py",
             OPT/"benchmark_prediction_io.py",OPT/"accelerated_coco_replay.py",OPT/"score_compact.py"]
    return dict(status="CPU_PREFLIGHT_PASS",protocol="uav05_round3_lossless_output_compact_coco_v2",
                scope="LIMITED_TEST_DEV_BENCHMARK",prior_testdev_exposure=True,
                selection_sha256=core.sha256(folder/("round3_pairs_preview.csv" if preview else "round3_pairs.csv")),
                parent_plan_sha256=plan["source_plan_sha256"],selection_policy=plan["status"],images=1610,
                dataset_sha256=rows[0]["dataset_sha256"],members_sha256=rows[0]["test_dev_members_sha256"],
                runtime=core.runtime_binding(),code_sha256={**core.code_binding(),
                    **{str(p.relative_to(ROOT)):core.sha256(p) for p in sources}},
                checkpoint_sha256=files,admitted_INT8_engine_sha256=adm["int8_sha256"],
                execution={"gpu_producers":1,"int8_streams":6,"cpu_scorers":2,"bootstrap_max_threads":8,
                    "prediction_gzip_level":1,"prediction_extraction":"vectorized_exact","coco_workers":1,
                    "cache_workers":8,"lookahead_cache_workers":4,"latency_scope":"Cached pipeline under recorded concurrency"})


def prior_inventory(rows):
    done,staged,hashes={}, {}, {}
    for row in rows:
        pair=row["pair_id"]
        final=PRIOR/"pairs"/pair
        inference=PRIOR/"inferred"/pair
        source=final if (final/"COMPLETE.json").is_file() else inference if (inference/"COMPLETE.json").is_file() else None
        if source is None:
            continue
        binding=core.load(source/"configuration.json")
        core.require(binding["pair"]==row,"Prior cell configuration differs.")
        if source==final:
            core.verify_pair(source,binding)
            done[pair]=source
        else:
            verify(source,INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":core.identity(binding),"images":1610})
            staged[pair]=source
        pair_hashes={k:binding[k] for k in ("cache_manifest_sha256","gt_sha256")}
        previous=hashes.setdefault(row["p_id"],pair_hashes)
        core.require(previous==pair_hashes,"Prior cells used different shared pixels or GT.")
    return done,staged,hashes


def worker(folder,out):
    rows,groups,roster,plan=inputs(folder)
    spec=core.load(out/"protocol.json")
    ticket=core.load(out/"ticket.json")
    core.require(ticket["token"]==os.environ.get(LEASE) and perf_counter()<ticket["deadline"],"Invalid GPU lease")
    watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.runtime(out)
    sys.path.insert(0,str(R1/"deps"))
    dlls=[]
    for path in (R1/"deps").iterdir():
        if path.is_dir() and (path.name.startswith("tensorrt") or path.name=="nvidia"):
            for dll in path.rglob("*.dll"):
                parent=dll.parent.resolve()
                if parent not in [p for p,_ in dlls]:
                    dlls.append((parent,os.add_dll_directory(str(parent))))
    import torch
    import cv2
    import int8_streams
    from int8_streams import Streams,infer_pair_parallel
    int8_streams.write_stream=write_stream
    int8_streams.prediction_rows=prediction_rows
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cv2.setNumThreads(1)
    core.require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9),"Unexpected CUDA device")
    core.require(core.runtime_binding()==spec["runtime"],"Runtime changed")
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    modes=modules()
    renderer=modes.load_renderer()
    members=[{k:v for k,v in json.loads(line).items() if k!="image_stem"}
             for line in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    core.require(len(members)==1610,"Test-dev membership changed")
    prior_done,prior_stages,prior_hashes=prior_inventory(rows)
    print(f"Retained {len(prior_done)} complete cells and {len(prior_stages)} sealed inference stages.",flush=True)
    pairs=out/"pairs"
    stages=out/"inferred"
    pairs.mkdir(exist_ok=True)
    stages.mkdir(exist_ok=True)
    queue=deque()
    memory=lambda:{"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes":torch.cuda.max_memory_reserved()}
    memory_trt=lambda:{**memory(),"memory_scope":"PyTorch allocator; TensorRT-native memory not included"}
    progress=out/"progress.jsonl"
    def record(obj):
        with progress.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(obj)+"\n")
    def score(staged,target):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        timeout=ticket["deadline"]-perf_counter()
        core.require(timeout>1,"Scoring budget elapsed")
        subprocess.run([sys.executable,"-B",str(OPT/"score_compact.py"),str(staged),str(target),str(out)],
                       env=env,check=True,timeout=timeout)
    def collect(item):
        future,row,staged,target,began=item
        future.result()
        binding=core.load(target/"configuration.json")
        core.verify_pair(target,binding)
        record(dict(stage="COMPLETE",p=row["p_slot"],D=row["D"],pair_id=row["pair_id"],
                    seconds=perf_counter()-began,receipt_sha256=core.sha256(target/"COMPLETE.json")))
        print(f"Complete {row['p_slot']}/{row['D']}",flush=True)
        if staged.is_relative_to(stages):
            for name in (*INFERENCE_FILES,"COMPLETE.json"):
                (staged/name).unlink()
            staged.rmdir()
    def drain(block=False):
        if block and queue:
            wait([i[0] for i in queue],return_when=FIRST_COMPLETED)
        for item in list(queue):
            if item[0].done():
                collect(item)
                queue.remove(item)
    def generate(row,folder,workers):
        reader=core.OriginalZIP(core.TEST,1610)
        try:
            cache_key=core.identity({"dataset":spec["dataset_sha256"],"P":row["p_id"],"recipe":row["p_recipe_sha256"]})
            return build_cache(folder,cache_key,core.degradation(row),members,reader,renderer.generate,workers=workers)
        finally:
            reader.close()
    pending_cache=None
    slots=[p for p,group in groups.items() if any(r["pair_id"] not in prior_done for r in group)]
    with TemporaryDirectory(prefix="round3-cache-",dir=out) as scratch, ThreadPoolExecutor(max_workers=2) as scoring, ThreadPoolExecutor(max_workers=1) as caching:
        for i,slot in enumerate(slots):
            if perf_counter()>=ticket["deadline"]-600:
                break
            group=groups[slot]
            first=group[0]
            folder=Path(scratch)/slot
            started=perf_counter()
            print(f"Group {i+1}/20 | {slot} | {first['p_features']}",flush=True)
            if pending_cache:
                cached=pending_cache.result()
                pending_cache=None
            else:
                cached=generate(first,folder,8)
            hashes={"cache_manifest_sha256":core.sha256(folder/"manifest.json"),"gt_sha256":core.sha256(folder/"ground_truth.json")}
            core.require(not prior_hashes.get(first["p_id"]) or prior_hashes[first["p_id"]]==hashes,
                         "Regenerated shared cache differs from sealed prior cells.")
            study={**spec,**hashes}
            if i+1<len(slots) and psutil.virtual_memory().available>=12*2**30:
                next_slot=slots[i+1]
                pending_cache=caching.submit(generate,groups[next_slot][0],Path(scratch)/next_slot,4)
            for row in group:
                if row["pair_id"] in prior_done:
                    continue
                drain()
                while queue and (len(queue)>=3 or psutil.virtual_memory().available<8*2**30):
                    drain(True)
                if perf_counter()>=ticket["deadline"]-120:
                    raise RuntimeError("Insufficient time for further pairs")
                target=pairs/row["pair_id"]
                staged=prior_stages.get(row["pair_id"],stages/row["pair_id"])
                binding=core.load(staged/"configuration.json") if row["pair_id"] in prior_stages else core.base_binding(study,row)
                if target.exists():
                    core.verify_pair(target,binding)
                    continue
                began=perf_counter()
                if staged.exists():
                    verify(staged,INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":core.identity(binding),"images":1610})
                else:
                    print(f"Inference {slot}/{row['D']} {row['model']} I{row['infer_px']} {row['precision']}",flush=True)
                    if row["D"]=="D11":
                        # Close native TensorRT contexts before loading the next detector.
                        pool=Streams(R1/"backend/int8.engine",6)
                        try:
                            infer_pair_parallel(staged,binding,folder,cached,pool,memory_trt)
                        finally:
                            pool.close()
                    elif row["D"] in SPECIAL:
                        loaded=perf_counter()
                        weight=ROOT/roster[row["D"]]["weight_path"]
                        predict,cleanup=(modes.predict_leaf(row,torch) if row["D"]=="D08" else
                                         modes.predict_ultralytics(row,weight,torch))
                        try:
                            infer_pair(staged,binding,folder,cached,predict,
                                partial(core.with_sparse_matching,core.evaluate_saved),
                                partial(core.sparse_bootstrap,fallback=core.bootstrap_coco),
                                torch.cuda.synchronize,torch.cuda.reset_peak_memory_stats,memory,
                                samples=int(row["bootstrap_draws"]),seed=int(row["bootstrap_seed"]),
                                clock_origin=loaded,model_load_seconds=perf_counter()-loaded)
                        finally:
                            cleanup()
                            del predict,cleanup
                            torch.cuda.empty_cache()
                    else:
                        modes.profile(staged,row,ROOT/roster[row["D"]]["weight_path"],study,cached,folder)
                    record(dict(stage="INFERENCE_ONLY",p=slot,D=row["D"],pair_id=row["pair_id"],seconds=perf_counter()-began))
                queue.append((scoring.submit(score,staged,target),row,staged,target,began))
            record(dict(stage="GROUP_SUBMITTED",p=slot,seconds=perf_counter()-started))
            # Only this run's temporary cache is removed after all inference is sealed.
            for path in folder.iterdir():
                core.require(path.is_file(),"Unexpected cache subdirectory")
                path.unlink()
            folder.rmdir()
        while queue:
            drain(True)
    summarize(folder=None,out=out,rows=rows)


def summarize(folder,out,rows=None):
    if rows is None:
        rows,_,_,_=inputs(folder)
    table=[]
    states={}
    for row in rows:
        common={k:row[k] for k in ("p_slot","p_id","p_features","p_source","D","d_id","model","model_id",
            "train_px","infer_px","precision","mode","pair_id","checkpoint_sha256")}
        target=out/"pairs"/row["pair_id"]
        prior_target=PRIOR/"pairs"/row["pair_id"]
        if (prior_target/"COMPLETE.json").is_file():
            core.require(not (target/"COMPLETE.json").is_file(),"Duplicate sealed pair.")
            target=prior_target
        result={**common,"status":"UNMEASURED","pair_decision":"UNMEASURED"}
        if (target/"COMPLETE.json").is_file():
            binding=core.load(target/"configuration.json")
            core.require(binding["pair"]==row,"Unexpected pair identity")
            core.verify_pair(target,binding)
            receipt=core.load(target/"COMPLETE.json")
            m,t,b=(core.load(target/f"{name}.json") for name in ("metrics","timing","bootstrap"))
            core.require(m["images"]==t["images"]==len(b["image_ids"])==1610 and b["samples"]==200,"Incomplete metrics")
            tiny=next(r["ci95"] for r in b["metrics"] if r["size"]=="tiny" and r["metric"]=="map50_95")
            latency=t["cached_pipeline_mean_ci95_ms"]
            state="FAIL" if tiny[1]<.1 or latency[0]>100 else "PASS" if tiny[0]>=.1 and latency[1]<=100 else "UNCERTAIN"
            result.update({**{f"{a['size']}_{k}":a[k] for a in m["per_area"] if a["size"] in
                              ("all","tiny","small","medium","large") for k in ("map50","map50_95","ar50_95")},
                "status":"NEW_MEASURED_INT8" if row["D"]=="D11" else "NEW_MEASURED",
                "tiny_ci_low":tiny[0],"tiny_ci_high":tiny[1],"latency_ms":t["cached_pipeline_mean_ms"],
                "latency_ci_low_ms":latency[0],"latency_ci_high_ms":latency[1],"pair_decision":state,"images":1610,
                "source_run":target.parent.parent.name,"source_pair":target.name,"measurement_protocol":binding["protocol"],
                "source_receipt_sha256":core.sha256(target/"COMPLETE.json"),
                "predictions_sha256":receipt["sha256"]["predictions.jsonl.gz"],
                "ground_truth_sha256":receipt["sha256"]["ground_truth.json"],
                "bootstrap_indices_sha256":receipt["sha256"]["bootstrap_indices.npy.gz"]})
        table.append(result)
        states.setdefault(row["p_slot"],Counter())[result["pair_decision"]]+=1
    dest=out/("acceptance_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    dest.mkdir()
    fields=list(dict.fromkeys(k for r in table for k in r))
    with (dest/"round3_matrix.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    complete=sum(r["status"]!="UNMEASURED" for r in table)
    gaps=Counter("COVERED" if g["PASS"] else "GAP" if g["FAIL"]==20 else "UNKNOWN" for g in states.values())
    core.write(dest/"summary.json",dict(status="ROUND3_COMPLETE" if complete==400 else "ROUND3_PARTIAL",
        complete_pairs=complete,expected_pairs=400,P_gap_counts=gaps,scope="LIMITED_TEST_DEV_BENCHMARK"))
    (dest/"SHA256SUMS.txt").write_text("".join(f"{core.sha256(p)}  {p.name}\n" for p in sorted(dest.iterdir())),encoding="ascii")
    print(f"Completed {complete}/400; acceptance {dest}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--execute",action="store_true")
    action.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    action.add_argument("--summarize",action="store_true")
    parser.add_argument("--hours",type=float,default=24)
    parser.add_argument("--accept-limited-test-dev",action="store_true")
    args=parser.parse_args()
    folder=args.plan.resolve()
    if args.check:
        plan=core.load(folder/"round3_plan.json")
        print(json.dumps(preflight(folder,plan["status"]=="PREVIEW_ONLY_WAIT_ROUND2"),indent=2))
        return
    out=args.out.resolve()
    if args.worker:
        worker(folder,out)
    elif args.summarize:
        summarize(folder,out)
    else:
        core.require(args.accept_limited_test_dev and 0<args.hours<=24,"Explicit finite GPU authorization required")
        spec=preflight(folder)
        parent=core.load(PRIOR/"authorization.json")
        parent_ticket=core.load(PRIOR/"ticket.json")
        handoff=core.load(OPT/"intentional_switch.json")
        stopped=core.load(PRIOR/"supervisor.json")
        core.require(handoff["source_run"]==PRIOR.name and handoff["reason"]=="VERIFIED_LOSSLESS_OPTIMIZATION" and
                     stopped["stop_reason"]=="WORKER_ERROR","No authorized optimization handoff.")
        core.require(parent["selection_sha256"]==spec["selection_sha256"],"Parent selection changed.")
        spec["previous_run"]=PRIOR.name
        spec["original_authorization_sha256"]=core.sha256(PRIOR/"authorization.json")
        core.require(psutil.virtual_memory().available>=10*2**30,"Insufficient host memory")
        uuid=subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
        core.require(uuid==parent["gpu_uuid"],"Original device changed.")
        power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
        core.require(power in {"2","3","6","7","8","9","11"},"AC power is required")
        with core.gpu_lock(out):
            out.mkdir(parents=True,exist_ok=False)
            core.disk_guard(out,40*2**30)
            cap=min(args.hours*3600,parent_ticket["deadline"]-perf_counter()-30)
            core.require(cap>=600,"Original GPU allocation elapsed.")
            token=uuid4().hex
            spec["gpu_uuid"]=uuid
            core.write(out/"protocol.json",spec)
            core.write(out/"authorization.json",dict(status="APPROVED",scope="ROUND3_LIMITED_TEST_DEV_BENCHMARK",
                author_source="Author requested verified faster continuation; no budget reset",selection_sha256=spec["selection_sha256"],
                budget_seconds=cap,gpu_uuid=uuid,utc=datetime.now(timezone.utc).isoformat(),
                prior_deadline_monotonic=parent_ticket["deadline"],prior_authorization_sha256=spec["original_authorization_sha256"]))
            core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
            command=[sys.executable,"-B",str(Path(__file__).resolve()),"--plan",str(folder),"--out",str(out),"--worker"]
            core.write(out/"command.json",command)
            try:
                core.guarded_run(command,out,cap,dict(os.environ,**{LEASE:token}),uuid)
            finally:
                if (out/"pairs").is_dir() and not (out/"acceptance_placeholder").exists():
                    # Sealed partial cells can be summarized independently of the worker exit.
                    if not list(out.glob("acceptance_*")):
                        summarize(folder,out)


if __name__=="__main__":
    main()
