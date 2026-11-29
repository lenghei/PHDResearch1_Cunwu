"""Execute the 21-P static-Gap follow-up with the fixed D04 detector."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil

W5=Path(__file__).resolve().parent.parent/"uav_05_evaluation"
sys.path.insert(0,str(W5))
import run_round3_fast as fast
from round1_gap_review import checked,digest

ROOT=fast.ROOT
RUNS=fast.RUNS
core=fast.core
PLAN=RUNS/"static_gap_validation_plan_20261203"
R3=RUNS/"round3_execution_fast_20261202T160554Z_7da2184a/acceptance_20261202T225522Z"
R3_PLAN=RUNS/"round3_r1_only_frozen_20261202/round3_pairs.csv"
STATIC=RUNS/"uav_05_evaluation_testdev_static_cover_d4_20261128T134108_5fb303c5"
NORMAL=ROOT/"datasets/local_runs/vm48_formal_rq4/vm48_formal_rq4_d4_original_normal_reference_20261128T132016_42870452/Normal_ORIGINAL_D4"
SIZES=("all","tiny","small","medium","large")
NUMERIC=("conf","nms_iou","tiny_ap_threshold","cached_latency_limit_ms")
IDENTITY=("p_id","d_id","p_features","p_recipe_sha256","render_seed","annotation_mode",
          "checkpoint_sha256","train_px","infer_px","precision","strategy","postprocessing","class_scope",
          "batch","conf","nms_iou","max_det","bootstrap_draws","bootstrap_seed","tiny_ap_threshold",
          "cached_latency_limit_ms","split","images","dataset_sha256","test_dev_members_sha256")


def read(path):
    return fast.read(path)


def table(path,rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def matches(actual,expected):
    for key in IDENTITY:
        if key in NUMERIC:
            if float(actual[key])!=float(expected[key]):
                return False
        elif str(actual[key])!=str(expected[key]):
            return False
    return json.loads(actual["numeric_recipe_json"])==json.loads(expected["numeric_recipe_json"])


def inputs():
    cases=read(checked(PLAN/"minimal_static_gap_conditions.csv"))
    templates=read(checked(R3_PLAN))
    template=next(r for r in templates if r["D"]=="D04")
    admitted=read(checked(R3/"round3_matrix.csv"))
    summary=json.loads(checked(R3/"summary.json").read_bytes())
    core.require(summary["status"]=="ROUND3_COMPLETE" and len(admitted)==400,"Round 3 not accepted")
    r3_lookup={r["p_id"]:r for r in admitted if r["D"]=="D04"}
    roster={r["D"]:r for r in read(checked(fast.ROSTER))}
    weight=ROOT/roster["D04"]["weight_path"]
    core.require(core.sha256(weight)==template["checkpoint_sha256"]==roster["D04"]["checkpoint_sha256"] and
                 template["d_id"]==roster["D04"]["D_ID"],"D04 weight identity differs")
    core.require(core.sha256(core.TEST)==template["dataset_sha256"] and
                 core.sha256(core.MEMBERS)==template["test_dev_members_sha256"],"Dataset identity differs")
    rows,reuse=[],{}
    for case in cases:
        row=dict(template)
        row.update(slot_id=f"{case['case_id']}__D04",pair_id=f"{case['p_id']}__{template['d_id']}",
            phase="STATIC_GAP",p_slot=case["case_id"],p_id=case["p_id"],p_features=case["features"],
            p_source="STATIC_GAP_MINIMAL_CONDITION",p_recipe_sha256=case["recipe_sha256"],
            numeric_recipe_json=case["numeric_recipe_json"],render_seed="20261207",
            annotation_mode=case["annotation_mode"],prevalence_sample="False",
            timing_benchmark="",status="NEW_PREFLIGHT_REQUIRED",legacy_pair_id="",legacy_receipt_sha256="")
        prior=r3_lookup.get(row["p_id"])
        if prior is not None:
            source=RUNS/prior["source_run"]/"pairs"/prior["source_pair"]
            binding=core.load(source/"configuration.json")
            core.require(matches(binding["pair"],row) and core.sha256(source/"COMPLETE.json")==prior["source_receipt_sha256"],
                         "Reused pair identity differs")
            core.verify_pair(source,binding)
            row["status"]="VERIFIED_HISTORICAL_REUSE"
            reuse[row["pair_id"]]=str(source)
        rows.append(row)
    core.require(len(rows)==len({r["pair_id"] for r in rows})==21 and len(reuse)==2,
                 "Expected 21 distinct P and two exact R3 reuses")
    core.require(all(r["D"]=="D04" and r["images"]=="1610" and r["infer_px"]=="1280" and
                     r["precision"]=="FP32" and r["class_scope"]=="native10" for r in rows),"Protocol changed")
    return cases,rows,reuse,weight


def preflight():
    cases,rows,reuse,weight=inputs()
    modes=fast.modules()
    renderer=modes.load_renderer()
    files=[Path(__file__),W5/"run_round3_fast.py",fast.OPT/"fast_prediction_io.py",
           fast.OPT/"benchmark_prediction_io.py",fast.OPT/"accelerated_coco_replay.py",fast.OPT/"score_compact.py",
           fast.R1/"parallel_pairs.py",fast.R1/"bootstrap_adaptive.py",fast.R1/"bounded_sparse_bootstrap.py",
           W5/"testdev_cache_parallel.py",W5/"testdev_supervisor.py",W5/"pipeline.py"]
    spec=dict(protocol="uav05_static_gap_d04_lossless_v1",scope="LIMITED_TEST_DEV_BENCHMARK",prior_testdev_exposure=True,
        selection_sha256=digest(PLAN/"minimal_static_gap_conditions.csv"),source_R3_sha256=digest(R3/"round3_matrix.csv"),
        dataset_sha256=rows[0]["dataset_sha256"],members_sha256=rows[0]["test_dev_members_sha256"],images=1610,
        fixed_D="D04",checkpoint_sha256=rows[0]["checkpoint_sha256"],runtime=core.runtime_binding(),planned_P=21,
        execution=dict(gpu_producers=1,cpu_scorers=2,bootstrap_max_threads=8,coco_workers=1,prediction_gzip_level=1,
                       prediction_extraction="vectorized_exact",cache_workers=8,lookahead_cache_workers=6,
                       latency_scope="Actual cached pipeline under recorded concurrency"),
        code_sha256={**core.code_binding(),**{str(f.relative_to(ROOT)):core.sha256(f) for f in files}})
    return spec,cases,rows,reuse,weight


def worker(out):
    spec=core.load(out/"protocol.json")
    ticket=core.load(out/"ticket.json")
    core.require(ticket["token"]==os.environ.get(fast.LEASE) and perf_counter()<ticket["deadline"],"Invalid GPU lease")
    fast.watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.runtime(out)
    import torch
    import cv2
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    core.require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,9),"Wrong device")
    core.require(core.runtime_binding()==spec["runtime"],"Runtime differs")
    modes=fast.modules()
    renderer=modes.load_renderer()
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    rows=read(out/"frozen_pairs.csv")
    reuse=core.load(out/"reuse_sources.json")
    members=[{k:v for k,v in json.loads(line).items() if k!="image_stem"}
             for line in core.MEMBERS.read_text(encoding="utf-8-sig").splitlines()]
    core.require(len(members)==len({r["image_id"] for r in members})==1610,"Wrong image membership")
    weight=ROOT/spec["weight_path"]
    pairs=out/"pairs"
    stages=out/"inferred"
    pairs.mkdir(exist_ok=True)
    stages.mkdir(exist_ok=True)
    queue=deque()
    def record(obj):
        with (out/"progress.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(obj)+"\n")
    def score(staged,target):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        timeout=ticket["deadline"]-perf_counter()
        core.require(timeout>1,"Scoring deadline reached")
        subprocess.run([sys.executable,"-B",str(fast.OPT/"score_compact.py"),str(staged),str(target),str(out)],
                       env=env,check=True,timeout=timeout)
    def collect(item):
        future,row,staged,target,began=item
        future.result()
        binding=core.load(target/"configuration.json")
        core.verify_pair(target,binding)
        record(dict(stage="COMPLETE",P=row["p_slot"],D="D04",pair_id=row["pair_id"],
                    seconds=perf_counter()-began,receipt_sha256=core.sha256(target/"COMPLETE.json")))
        print(f"Complete {row['p_slot']} {row['p_features']}",flush=True)
        for name in (*fast.INFERENCE_FILES,"COMPLETE.json"):
            (staged/name).unlink()
        staged.rmdir()
    def drain(block=False):
        if block and queue:
            wait([item[0] for item in queue],return_when=FIRST_COMPLETED)
        for item in list(queue):
            if item[0].done():
                collect(item)
                queue.remove(item)
    def generate(row,folder,workers):
        reader=core.OriginalZIP(core.TEST,1610)
        try:
            key=core.identity({"dataset":spec["dataset_sha256"],"P":row["p_id"],"recipe":row["p_recipe_sha256"]})
            return fast.build_cache(folder,key,core.degradation(row),members,reader,renderer.generate,workers=workers)
        finally:
            reader.close()
    todo=[r for r in rows if r["pair_id"] not in reuse]
    print(f"Static-Gap D04: {len(reuse)} retained + {len(todo)} new cells",flush=True)
    pending=None
    with TemporaryDirectory(prefix="static-gap-cache-",dir=out) as scratch, ThreadPoolExecutor(max_workers=2) as scoring, ThreadPoolExecutor(max_workers=1) as caching:
        for index,row in enumerate(todo):
            if perf_counter()>=ticket["deadline"]-600:
                break
            drain()
            while queue and (len(queue)>=3 or psutil.virtual_memory().available<8*2**30):
                drain(True)
            folder=Path(scratch)/row["p_slot"]
            print(f"Condition {index+1}/{len(todo)} | {row['p_slot']} | {row['p_features']}",flush=True)
            cached=pending.result() if pending is not None else generate(row,folder,8)
            pending=None
            if index+1<len(todo) and psutil.virtual_memory().available>=12*2**30:
                nxt=todo[index+1]
                pending=caching.submit(generate,nxt,Path(scratch)/nxt["p_slot"],6)
            study={**spec,"cache_manifest_sha256":core.sha256(folder/"manifest.json"),
                   "gt_sha256":core.sha256(folder/"ground_truth.json")}
            binding=core.base_binding(study,row)
            staged=stages/row["pair_id"]
            target=pairs/row["pair_id"]
            began=perf_counter()
            if target.exists():
                core.verify_pair(target,binding)
            else:
                if staged.exists():
                    fast.verify(staged,fast.INFERENCE_FILES,{"stage":"INFERENCE_ONLY","binding":core.identity(binding),"images":1610})
                else:
                    modes.profile(staged,row,weight,study,cached,folder)
                    record(dict(stage="INFERENCE_ONLY",P=row["p_slot"],D="D04",pair_id=row["pair_id"],seconds=perf_counter()-began))
                queue.append((scoring.submit(score,staged,target),row,staged,target,began))
            for file in folder.iterdir():
                core.require(file.is_file(),"Unexpected cache subdirectory")
                file.unlink()
            folder.rmdir()
        while queue:
            drain(True)
    finalize(out)


def result(folder,description):
    binding=core.load(folder/"configuration.json")
    receipt=core.verify_pair(folder,binding)
    m,t,b=(core.load(folder/f"{name}.json") for name in ("metrics","timing","bootstrap"))
    core.require(m["images"]==t["images"]==len(b["image_ids"])==1610 and b["samples"]==200,"Incomplete metrics")
    tiny=next(r["ci95"] for r in b["metrics"] if r["size"]=="tiny" and r["metric"]=="map50_95")
    latency=t["cached_pipeline_mean_ci95_ms"]
    entry={**description,"source_pair":str(folder.relative_to(ROOT)),"source_receipt_sha256":core.sha256(folder/"COMPLETE.json"),
           "checkpoint_sha256":binding["pair"]["checkpoint_sha256"],"source_protocol":binding["protocol"],
           "images":1610,"latency_ms":t["cached_pipeline_mean_ms"],"latency_low_ms":latency[0],"latency_high_ms":latency[1],
           "tiny_low_pct":100*tiny[0],"tiny_high_pct":100*tiny[1]}
    for a in m["per_area"]:
        if a["size"] in SIZES:
            for metric in ("map50","map50_95","ar50_95"):
                entry[f"{a['size']}_{metric}_pct"]=100*a[metric] if a[metric] is not None else None
    for threshold in (3,5,7,10):
        entry[f"tiny_{threshold}_decision"]=("FAIL" if tiny[1]<threshold/100 or latency[0]>100 else
            "PASS" if tiny[0]>=threshold/100 and latency[1]<=100 else "UNCERTAIN")
    return entry


def paired(a,b):
    pa,pb=(ROOT/r["source_pair"] for r in (a,b))
    def load(folder):
        m=core.load(folder/"COMPLETE.json")["sha256"]
        for name in ("bootstrap.json","bootstrap_indices.npy.gz"):
            core.require(core.sha256(folder/name)==m[name],"Bootstrap source changed")
        draws=core.load(folder/"bootstrap.json")["draws"]
        h=sha256()
        with gzip.open(folder/"bootstrap_indices.npy.gz","rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                h.update(block)
        return h.hexdigest(),draws
    ha,da=load(pa)
    hb,db=load(pb)
    core.require(ha==hb and da["image_ids"]==db["image_ids"] and da["seed"]==db["seed"] and da["samples"]==db["samples"]==200,
                 "Shared image-bootstrap indices differ")
    row=dict(case_id=b["case_id"],control_features=a["features"],condition_features=b["features"],shared_indices_sha256=ha,
             control_source=a["source_pair"],condition_source=b["source_pair"])
    for size in SIZES:
        metric=f"{size}_map50_95_pct"
        delta=(np.asarray(db["values"][size]["map50_95"])-np.asarray(da["values"][size]["map50_95"]))*100
        lo,hi=np.percentile(delta,[2.5,97.5])
        row.update({f"{size}_before_pct":a[metric],f"{size}_after_pct":b[metric],
                    f"{size}_change_pp":b[metric]-a[metric],f"{size}_ci_low_pp":lo,f"{size}_ci_high_pp":hi})
    return row


def finalize(out):
    rows=read(out/"frozen_pairs.csv")
    cases={r["case_id"]:r for r in read(PLAN/"minimal_static_gap_conditions.csv")}
    reuse=core.load(out/"reuse_sources.json")
    gap=[]
    for row in rows:
        folder=Path(reuse[row["pair_id"]]) if row["pair_id"] in reuse else out/"pairs"/row["pair_id"]
        if not (folder/"COMPLETE.json").is_file():
            continue
        binding=core.load(folder/"configuration.json")
        core.require(matches(binding["pair"],row),"Sealed cell mismatch")
        gap.append(result(folder,dict(case_id=row["p_slot"],p_id=row["p_id"],features=row["p_features"],
             gap_feature=cases[row["p_slot"]]["gap_feature"],control_p_id=cases[row["p_slot"]]["control_p_id"],
             static_label="STATIC_GAP",evidence="REUSED" if row["pair_id"] in reuse else "NEW")))
    dest=out/("acceptance_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    dest.mkdir()
    if gap:
        table(dest/"static_gap_d04_metrics.csv",gap)
    if len(gap)==21:
        covered=[]
        for row in read(checked(STATIC/"static_testdev_d4_metrics.csv")):
            folder=NORMAL if row["P"]=="Normal" else STATIC/"pairs"/f"{row['p_id']}__{rows[0]['d_id']}"
            core.require(core.sha256(folder/"COMPLETE.json")==row["sealed_cell_sha256"],"Static covered source changed")
            a=result(folder,dict(case_id="",p_id=row["p_id"],features=row["P"],gap_feature="",control_p_id="",
                                 static_label="COVERED_PROXY",evidence="REUSED"))
            core.require(a["checkpoint_sha256"]==rows[0]["checkpoint_sha256"],"Different D04 weight")
            covered.append(a)
        core.require(len(covered)==18 and not {a["p_id"] for a in covered}&{b["p_id"] for b in gap},"Unexpected cohorts")
        table(dest/"static_vs_gap_d04.csv",covered+gap)
        counts=[]
        for name,data in (("COVERED_PROXY",covered),("STATIC_GAP_MINIMAL",gap)):
            for threshold in (3,5,7,10):
                c=Counter(r[f"tiny_{threshold}_decision"] for r in data)
                counts.append(dict(cohort=name,P_count=len(data),threshold_pct=threshold,
                    pass_P=c["PASS"],fail_P=c["FAIL"],uncertain_P=c["UNCERTAIN"]))
        table(dest/"threshold_comparison.csv",counts)
        lookup={r["p_id"]:r for r in covered+gap}
        comparisons=[paired(lookup[r["control_p_id"]],r) for r in gap]
        table(dest/"paired_control_contrasts.csv",comparisons)
    core.write(dest/"summary.json",dict(status="COMPLETE" if len(gap)==21 else "PARTIAL",target=21,
        completed=len(gap),new=sum(r["evidence"]=="NEW" for r in gap),reused=sum(r["evidence"]=="REUSED" for r in gap),
        D="D04",scope="PURPOSIVE_STATIC_RULE_CHECK_D04_ONLY",prior_testdev_exposure=True,
        image_evaluations=len(gap)*1610,new_image_evaluations=sum(r["evidence"]=="NEW" for r in gap)*1610))
    (dest/"SHA256SUMS.txt").write_text("".join(f"{core.sha256(p)}  {p.name}\n" for p in sorted(dest.iterdir())),encoding="ascii")
    print(f"Static-Gap D04 completed {len(gap)}/21: {dest}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--execute",action="store_true")
    mode.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    mode.add_argument("--summarize",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--hours",type=float,default=4)
    parser.add_argument("--accept-limited-test-dev",action="store_true")
    args=parser.parse_args()
    if args.worker:
        worker(args.out.resolve())
        return
    if args.summarize:
        finalize(args.out.resolve())
        return
    spec,cases,rows,reuse,weight=preflight()
    if args.check:
        print(json.dumps(dict(status="CPU_PREFLIGHT_PASS",target=len(rows),exact_reuses=len(reuse),
            new=len(rows)-len(reuse),D="D04",checkpoint_sha256=spec["checkpoint_sha256"]),indent=2))
        return
    core.require(args.accept_limited_test_dev and 0<args.hours<=4,"A finite dedicated GPU authorization is required")
    out=args.out.resolve()
    uuid=subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    core.require(power in {"2","3","6","7","8","9","11"} and psutil.virtual_memory().available>=10*2**30,"Host admission failed")
    with core.gpu_lock(out):
        out.mkdir(parents=True,exist_ok=False)
        core.disk_guard(out,30*2**30)
        spec.update(gpu_uuid=uuid,weight_path=str(weight.relative_to(ROOT)))
        table(out/"frozen_pairs.csv",rows)
        core.write(out/"reuse_sources.json",reuse)
        spec["frozen_pairs_sha256"]=core.sha256(out/"frozen_pairs.csv")
        core.write(out/"protocol.json",spec)
        cap=args.hours*3600
        token=uuid4().hex
        core.write(out/"authorization.json",dict(status="APPROVED",scope="STATIC_GAP_21P_D04_LIMITED_TEST_DEV",
            author_source="Author explicitly requested execution of the 21-P D04-only static-Gap study",
            selection_sha256=spec["selection_sha256"],budget_seconds=cap,gpu_uuid=uuid,utc=datetime.now(timezone.utc).isoformat()))
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"--out",str(out),"--worker"]
        core.write(out/"command.json",command)
        try:
            core.guarded_run(command,out,cap,dict(os.environ,**{fast.LEASE:token}),uuid)
        finally:
            if (out/"pairs").is_dir() and not list(out.glob("acceptance_*")):
                finalize(out)

if __name__=="__main__":
    main()
