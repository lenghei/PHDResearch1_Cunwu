"""Complete the 4060 shard with dynamic two-to-three CPU scoring slots."""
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
BASE_PACKAGE=ROOT/"staging/uav_gap_round2_4060_174_180"
PACKAGE=ROOT/"staging/uav_gap_round2_4060_173"
RAW=ROOT/"staging/round2_raw_cache_speedup"
PREVIOUS_PNG=RUNS/"round2_4060_shard_174_180_20261203T120909Z_c2068214"
PREVIOUS_RAW=RUNS/"round2_4060_shard_raw_20261203T134230Z_0de3dcac"
PREVIOUS_FINISH=RUNS/"round2_4060_finish_173_180_20261203T152635Z_0f398100"
sys.path[:0]=[str(R1),str(HERE),str(ROOT/"main/code"),str(ROOT/"main/experiments/uav_03_fmd_static_gap"),str(ADAPTER),str(OPT),str(RAW)]
import run_testdev_101p as core
from pipeline import verify, read_cache
from parallel_pairs import INFERENCE_FILES, watch_lease
from fast_prediction_io import infer_pair, write_stream, prediction_rows
from raw_cache_local import build_cache, read_raw_image
from adaptive_cpu_scoring import AdaptiveScoringPool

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
    extra=core.load(checked(folder,"PSET173_PAIRS.json"))
    previous=core.load(checked(BASE_PACKAGE,"ASSIGNED_PAIRS.json"))
    rows=previous+extra
    plan=core.load(checked(BASE_PACKAGE,"manifests/source.json"))
    full=read(checked(BASE_PACKAGE,"manifests/round2_pairs.csv"))
    frozen=read(checked(PLAN,"pair_plan_4000.csv"))
    expected=[r for r in frozen if r["phase"]=="R2"]
    core.require(full==expected and plan["parent_plan_sha256"]==core.sha256(PLAN/"pair_plan_4000.csv"),
                 "The complete R2 plan differs from the original.")
    slots={f"PSET{i}" for i in range(173,181)}
    expected=[r for r in full if r["p_slot"] in slots]
    core.require(sorted(rows,key=lambda r:r["pair_id"])==sorted(expected,key=lambda r:r["pair_id"]) and len(rows)==len({r["pair_id"] for r in rows})==160,
                 "The 4060 assignment differs from the frozen rows.")
    roster_rows=read(checked(ROSTER.parent,ROSTER.name))
    core.require(roster_rows==read(checked(BASE_PACKAGE,"manifests/detectors_20.csv")),"Detector roster differs.")
    roster={r["D"]:r for r in roster_rows}
    groups={}
    for row in rows:
        groups.setdefault(row["p_slot"],[]).append(row)
        d=roster[row["D"]]
        core.require(row["d_id"]==d["D_ID"] and row["checkpoint_sha256"]==d["checkpoint_sha256"] and
                     row["split"]=="VisDrone2019-DET-test-dev" and row["images"]=="1610" and row["class_scope"]=="native10",
                     "Detector or dataset identity differs.")
    core.require(set(groups)==slots and all(len(g)==20 and {r["D"] for r in g}==set(roster) for g in groups.values()),
                 "Invalid 8 x 20 assignment.")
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
             OPT/"benchmark_prediction_io.py",OPT/"accelerated_coco_replay.py",OPT/"score_compact.py",
             BASE_PACKAGE/"export_round2_local_int8.py",PACKAGE/"source_verification.json",RAW/"raw_cache_local.py",PACKAGE/"export_all_4060.py",PACKAGE/"interruption_recovery.json",HERE/"adaptive_cpu_scoring.py",PACKAGE/"score_adaptive.py"]
    return dict(status="CPU_PREFLIGHT_PASS",protocol="uav05_round2_4060_pset173_adaptive_scoring_v4",
                scope="LIMITED_TEST_DEV_BENCHMARK",prior_testdev_exposure=True,
                selection_sha256=core.identity(rows),plan_sha256=core.sha256(BASE_PACKAGE/"manifests/round2_pairs.csv"),
                parent_plan_sha256=plan["parent_plan_sha256"],selection_policy="FROZEN_R2_PSET174_180_PLUS_PSET173",images=1610,
                assigned_slots=list(groups),assigned_pairs=len(rows),
                dataset_sha256=rows[0]["dataset_sha256"],members_sha256=rows[0]["test_dev_members_sha256"],
                runtime=core.runtime_binding(),code_sha256={**core.code_binding(),
                    **{str(p.relative_to(ROOT)):core.sha256(p) for p in sources}},
                checkpoint_sha256=files,admitted_INT8_engine_sha256=adm["int8_sha256"],
                execution={"gpu_producers":1,"int8_streams":6,"cpu_scorers":"adaptive_2_to_3","bootstrap_max_threads":8,
                    "third_scorer_min_available_GiB":14,"memory_reserve_GiB":8,
                    "prediction_gzip_level":1,"prediction_extraction":"vectorized_exact","coco_workers":1,
                    "cache_workers":8,"lookahead_cache_workers":4,"gpu_cache":"pixel_verified_raw_bgr",
                    "raw_cache_workers":4,"latency_scope":"Raw BGR cached pipeline under recorded concurrency"})


def prior_inventory(rows):
    done,staged,hashes={},{},{}
    for row in rows:
        pair=row["pair_id"]
        completed=[p/"pairs"/pair for p in (PREVIOUS_PNG,PREVIOUS_RAW,PREVIOUS_FINISH) if (p/"pairs"/pair/"COMPLETE.json").is_file()]
        core.require(len(completed)<=1,"Duplicate prior complete cell")
        stages=[p/"inferred"/pair for p in (PREVIOUS_PNG,PREVIOUS_RAW,PREVIOUS_FINISH) if (p/"inferred"/pair/"COMPLETE.json").is_file()]
        source=completed[0] if completed else stages[-1] if stages else None
        if source is None:
            continue
        binding=core.load(source/"configuration.json")
        core.require(binding["pair"]==row,"Prior P-D identity differs")
        if completed:
            core.verify_pair(source,binding)
            done[pair]=source
        else:
            verify(source,INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":core.identity(binding),"images":1610})
            staged[pair]=source
        pair_hashes={k:binding[k] for k in ("cache_manifest_sha256","gt_sha256")}
        old=hashes.setdefault(row["p_id"],pair_hashes)
        core.require(old==pair_hashes,"Prior cells used different pixels or GT")
    expected=core.load(PACKAGE/"adaptive_switch.json")
    core.require(len(done)==expected["retained_complete"] and len(staged)==expected["retained_inference_only"],"Switch inventory differs.")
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
    import fast_prediction_io
    fast_prediction_io.read_cache_image=read_raw_image
    int8_streams.read_cache_image=read_raw_image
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
        subprocess.run([sys.executable,"-B",str(PACKAGE/"score_adaptive.py"),str(staged),str(target),str(out)],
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
    def scoring_job(row,staged,target,began):
        score(staged,target)

    def collected(future,row,staged,target,began):
        collect((future,row,staged,target,began))

    def generate(row,folder,workers):
        reader=core.OriginalZIP(core.TEST,1610)
        try:
            cache_key=core.identity({"dataset":spec["dataset_sha256"],"P":row["p_id"],"recipe":row["p_recipe_sha256"]})
            return build_cache(folder,cache_key,core.degradation(row),members,reader,renderer.generate,workers=workers)
        finally:
            reader.close()
    pending_cache=None
    slots=[p for p,group in groups.items() if any(r["pair_id"] not in prior_done for r in group)]
    with TemporaryDirectory(prefix="round3-cache-",dir=out) as scratch, AdaptiveScoringPool(scoring_job,collected,on_limit=lambda state:record(dict(stage="SCORER_LIMIT",**state))) as scoring, ThreadPoolExecutor(max_workers=1) as caching:
        for i,slot in enumerate(slots):
            if perf_counter()>=ticket["deadline"]-600:
                break
            group=groups[slot]
            first=group[0]
            folder=Path(scratch)/slot
            reuse_cache=False
            started=perf_counter()
            print(f"Group {i+1}/{len(slots)} | {slot} | {first['p_features']}",flush=True)
            if slot=="PSET173" and pending_cache is None:
                candidates=[p for p in PREVIOUS_FINISH.glob("round3-cache-*/PSET173") if (p/"COMPLETE.json").is_file()]
                core.require(len(candidates)==1,"Retained PSET173 cache unavailable.")
                folder=candidates[0]
                key=core.identity({"dataset":spec["dataset_sha256"],"P":first["p_id"],"recipe":first["p_recipe_sha256"]})
                cached=read_cache(folder,key,[m["image_id"] for m in members])
                core.require(sum((folder/f"{r['image_id']:04d}.bgr").is_file() for r in cached["rows"])==1610,
                             "Retained raw cache incomplete.")
                sample=next(prior_done[r["pair_id"]] for r in group if r["pair_id"] in prior_done)
                cached["cache_generation_seconds"]=core.load(sample/"timing.json")["cache_generation_seconds_at_source"]
                reuse_cache=True
                print("Retained verified PSET173 cache; raw pixel hashes checked on each read.",flush=True)
                record(dict(stage="CACHE_REUSED",p=slot,source=str(folder)))
            elif pending_cache:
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
                scoring.before_inference()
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
                scoring.enqueue(row,staged,target,began)
            record(dict(stage="GROUP_SUBMITTED",p=slot,seconds=perf_counter()-started))
            # Only this run's temporary cache is removed after all inference is sealed.
            if not reuse_cache:
                for path in folder.iterdir():
                    core.require(path.is_file(),"Unexpected cache subdirectory")
                    path.unlink()
                folder.rmdir()
        scoring.finish()
    summarize(folder=None,out=out,rows=rows)


def summarize(folder,out,rows=None):
    if rows is None:
        rows,_,_,_=inputs(folder)
    table=[]
    states={}
    for row in rows:
        common={k:row[k] for k in ("p_slot","p_id","p_features","p_source","D","d_id","model","model_id",
            "train_px","infer_px","precision","mode","pair_id","checkpoint_sha256")}
        choices=[p/"pairs"/row["pair_id"] for p in (PREVIOUS_PNG,PREVIOUS_RAW,PREVIOUS_FINISH,out)
                 if (p/"pairs"/row["pair_id"]/"COMPLETE.json").is_file()]
        core.require(len(choices)<=1,"Duplicate final pair")
        target=choices[0] if choices else out/"pairs"/row["pair_id"]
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
    with (dest/"round2_shard_matrix.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    complete=sum(r["status"]!="UNMEASURED" for r in table)
    gaps=Counter("COVERED" if g["PASS"] else "GAP" if g["FAIL"]==20 else "UNKNOWN" for g in states.values())
    core.write(dest/"summary.json",dict(status="ROUND2_LOCAL_4060_COMPLETE" if complete==160 else "ROUND2_LOCAL_4060_PARTIAL",
        complete_pairs=complete,expected_pairs=160,P_gap_counts=gaps,scope="LIMITED_TEST_DEV_BENCHMARK"))
    (dest/"SHA256SUMS.txt").write_text("".join(f"{core.sha256(p)}  {p.name}\n" for p in sorted(dest.iterdir())),encoding="ascii")
    print(f"Completed {complete}/160; acceptance {dest}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=PACKAGE)
    parser.add_argument("--out",type=Path)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--execute",action="store_true")
    action.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    action.add_argument("--summarize",action="store_true")
    parser.add_argument("--hours",type=float,default=3)
    parser.add_argument("--accept-limited-test-dev",action="store_true")
    args=parser.parse_args()
    folder=args.plan.resolve()
    if args.check:
        spec=preflight(folder)
        print(json.dumps({k:spec[k] for k in ("status","protocol","assigned_slots","assigned_pairs",
            "admitted_INT8_engine_sha256","plan_sha256","selection_sha256")},indent=2))
        return
    out=args.out.resolve()
    if args.worker:
        worker(folder,out)
        return
    if args.summarize:
        summarize(folder,out)
        return
    core.require(args.accept_limited_test_dev and 0<args.hours<=3,"A finite dedicated allocation is required.")
    spec=preflight(folder)
    switch=core.load(PACKAGE/"adaptive_switch.json")
    closed=core.load(PREVIOUS_FINISH/"supervisor.json")
    core.require(switch["source_run"]==PREVIOUS_FINISH.name and closed["stop_reason"]=="WORKER_ERROR" and switch["author_decision"]=="ENABLE_ADAPTIVE_SCORING_ON_PSET173","Invalid adaptive handoff.")
    receipt=core.load(PACKAGE/"interruption_recovery.json")
    core.require(receipt["status"]=="UNEXPECTED_PROCESS_EXIT_NO_SUPERVISOR" and receipt["retained_complete_pairs"]==131
                 and receipt["retained_unscored_inference_stages"]==1 and receipt["recorded_peak_C"]<90
                 and receipt["recorded_longest_at_least_87_seconds"]<30,"Recovery evidence differs.")
    spec.update(previous_runs=[PREVIOUS_PNG.name,PREVIOUS_RAW.name,PREVIOUS_FINISH.name],adaptive_switch_sha256=core.sha256(PACKAGE/"adaptive_switch.json"),
                interruption_receipt_sha256=core.sha256(PACKAGE/"interruption_recovery.json"),
                original_authorization_sha256=core.sha256(PREVIOUS_PNG/"authorization.json"),
                original_deadline_monotonic=receipt["original_deadline"])
    row=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits"],text=True).strip().split(",")
    name,uuid,driver,mem=(v.strip() for v in row)
    admitted=core.load(R1/"int8_multistream_study.json")
    core.require("RTX 4060 Laptop" in name and admitted["gpu_uuid"]==uuid,"Unexpected device.")
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    core.require(power in {"2","3","6","7","8","9","11"} and psutil.virtual_memory().available>=12*2**30,
                 "Host resource admission failed.")
    with core.gpu_lock(out):
        out.mkdir(parents=True,exist_ok=False)
        core.disk_guard(out,40*2**30)
        cap=min(args.hours*3600,receipt["original_deadline"]-perf_counter()-30,core.load(PREVIOUS_FINISH/"ticket.json")["deadline"]-perf_counter()-30)
        core.require(cap>=600,"Original allocation elapsed.")
        token=uuid4().hex
        spec["gpu_uuid"]=uuid
        spec["hardware"]={"name":name,"gpu_uuid":uuid,"driver_version":driver,"memory_MiB":int(mem),"host":"4060_SHARD"}
        core.write(out/"protocol.json",spec)
        core.write(out/"authorization.json",dict(status="APPROVED",scope="R2_4060_REMAINING_NINE_AND_PSET173",
            author_source="Author requested completion of the 4060 allocation and added PSET173; prior deadline retained.",
            selection_sha256=spec["selection_sha256"],budget_seconds=cap,gpu_uuid=uuid,utc=datetime.now(timezone.utc).isoformat(),
            original_deadline_monotonic=receipt["original_deadline"],original_authorization_sha256=spec["original_authorization_sha256"]))
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--plan",str(folder),"--out",str(out),"--worker"]
        core.write(out/"command.json",cmd)
        try:
            core.guarded_run(cmd,out,cap,dict(os.environ,**{LEASE:token}),uuid)
        finally:
            if (out/"pairs").is_dir() and not list(out.glob("acceptance_*")):
                summarize(folder,out)
        accept=sorted(out.glob("acceptance_*"))[-1]
        core.require(core.load(accept/"summary.json")["complete_pairs"]==160,"Combined 4060 shard incomplete.")
        export=RUNS/"handoff_exports"/("r2-4060-PSET173-180-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        subprocess.run([sys.executable,"-B",str(folder/"export_all_4060.py"),"--runs",str(PREVIOUS_PNG),str(PREVIOUS_RAW),str(PREVIOUS_FINISH),str(out),"--out",str(export)],check=True)
        core.require(len(read(export/"round2_metrics.csv"))==160,"Expected 160 combined 4060 cells.")
        core.write(out/"handoff_export.json",{"export":str(export),"manifest_sha256":core.sha256(export/"round2_manifest.json"),"measured_pairs":160})
        print("Handoff export:",export,flush=True)


if __name__=="__main__":
    main()
