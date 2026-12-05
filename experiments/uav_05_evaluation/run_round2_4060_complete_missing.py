"""Complete only the 72 unmeasured D11 cells and the quarantined D12 cell."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4
import psutil

import run_round2_4060_adaptive_finish as base

core = base.core
ROOT = base.ROOT
RUNS = base.RUNS
REVIEW = RUNS / "campaign_4000_review_20261204_v2"
NEW = ROOT.parent / "uavgap2" / "datasets/local_runs/uav_05_evaluation/round2_5080/pairs"
PROTOCOL = "uav05_round2_missing72_and_d12_recovery_4060_v1"
PLAN_SHA = "353c9acd7d726bc26e26297717cea788a17363c678d367259158f70bf08ce409"
RAW_BUILD = base.build_cache

def selection():
    frozen = base.read(base.checked(base.PLAN, "pair_plan_4000.csv"))
    core.require(core.sha256(base.PLAN / "pair_plan_4000.csv") == PLAN_SHA,"Original plan changed")
    missing = base.read(base.checked(REVIEW, "missing_pairs.csv"))
    quarantined = base.read(base.checked(REVIEW, "quarantined_pairs.csv"))
    expected = {r["pair_id"] for r in missing + quarantined}
    rows = [r for r in frozen if r["pair_id"] in expected]
    core.require(len(rows) == len(expected) == 73 and len({r["pair_id"] for r in rows}) == 73, "Selection differs")
    core.require({r["p_slot"] for r in rows if r["D"] == "D11"} == {f"PSET{i:03d}" for i in range(101,173)}
                 and [(r["p_slot"],r["D"]) for r in rows if r["D"] != "D11"] == [("PSET101","D12")], "Unexpected supplement")
    groups = {}
    for r in rows:
        groups.setdefault(r["p_slot"], []).append(r)
    roster = {r["D"]:r for r in base.read(base.checked(base.ROSTER.parent,base.ROSTER.name))}
    for r in rows:
        d = roster[r["D"]]
        core.require(r["d_id"]==d["D_ID"] and r["checkpoint_sha256"]==d["checkpoint_sha256"] and r["images"]=="1610",
                     "Frozen D or dataset mismatch")
    return rows, groups, roster, {"parent_plan_sha256":PLAN_SHA}

def inputs(folder=None,preview=False):
    return selection()

def reference_map(rows):
    ledger = base.read(base.checked(REVIEW,"5080_raw_sha_verification.csv"))
    verified = {r["pair_id"]:r for r in ledger if r["raw_SHA_verified"]=="True"}
    source = base.read(base.checked(REVIEW,"verified_measured_matrix.csv"))
    refs = {}
    for row in source:
        slot = row["p_slot"]
        if row["source_dataset"]!="R2_5080" or row["pair_id"] not in verified or slot in refs:
            continue
        target=NEW / row["pair_id"]
        rc=core.load(target/"COMPLETE.json")
        core.require(core.sha256(target/"COMPLETE.json")==row["source_receipt_sha256"],"Source receipt changed")
        core.require(core.sha256(target/"image_manifest.jsonl")==rc["sha256"]["image_manifest.jsonl"],"Source pixels ledger changed")
        core.require(rc["sha256"]["ground_truth.json"]==row["ground_truth_sha256"],"Source GT identity differs")
        refs[slot] = {"pair_id":row["pair_id"],"receipt_sha256":row["source_receipt_sha256"],
                      "image_manifest_sha256":rc["sha256"]["image_manifest.jsonl"],
                      "gt_sha256":row["ground_truth_sha256"],"pixel_order_digest":verified[row["pair_id"]]["pixel_order_digest"]}
    core.require(set(refs)=={r["p_slot"] for r in rows},"Missing P source proof")
    return refs

def preflight():
    rows,groups,roster,_ = selection()
    spec=base.preflight(base.PACKAGE)
    spec.update(status="CPU_PREFLIGHT_PASS",protocol=PROTOCOL,selection_policy="FROZEN_UNMEASURED_D11_PLUS_QUARANTINED_D12",
                assigned_slots=list(groups),assigned_pairs=len(rows),selection_sha256=core.identity(rows),
                parent_plan_sha256=PLAN_SHA,source_review=str(REVIEW),source_pixels=reference_map(rows),
                source_review_sha256=core.sha256(REVIEW/"SHA256SUMS.txt"))
    spec["code_sha256"][str(Path(__file__).relative_to(ROOT))]=core.sha256(Path(__file__))
    spec["checkpoint_sha256"]={roster[d]["weight_path"]:roster[d]["checkpoint_sha256"] for d in ("D11","D12")}
    return spec

def summarize(folder,out,rows=None):
    rows=rows or selection()[0]
    completed=[]
    for row in rows:
        target=out/"pairs"/row["pair_id"]
        if (target/"COMPLETE.json").is_file():
            binding=core.load(target/"configuration.json")
            core.require(binding["pair"]==row,"Supplement pair identity differs")
            core.verify_pair(target,binding)
            completed.append({"p_slot":row["p_slot"],"D":row["D"],"pair_id":row["pair_id"],
                              "receipt_sha256":core.sha256(target/"COMPLETE.json")})
    name="acceptance_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest=out/name
    dest.mkdir(exist_ok=False)
    core.write(dest/"summary.json",dict(scope="LIMITED_TEST_DEV_BENCHMARK",complete_pairs=len(completed),
               expected_pairs=len(rows),status="COMPLETE" if len(completed)==len(rows) else "PARTIAL",completed=completed))
    print(f"Supplement sealed {len(completed)}/{len(rows)}",flush=True)
    return len(completed)

def worker(out):
    spec=core.load(out/"protocol.json")
    refs=spec["source_pixels"]
    import hashlib
    def verified_build(folder,*args,**kwargs):
        cached=RAW_BUILD(folder,*args,**kwargs)
        h=hashlib.sha256()
        for r in cached["rows"]:
            h.update(f"{r['image_id']}:{r['pixel_sha256']}\n".encode())
        expected=refs[folder.name]
        core.require(h.hexdigest()==expected["pixel_order_digest"] and core.sha256(folder/"ground_truth.json")==expected["gt_sha256"],
                     f"Pixels or GT differ from the 5080 sealed P: {folder.name}")
        print(f"Shared pixel SHA and GT agree with original 5080: {folder.name}",flush=True)
        return cached
    base.inputs=inputs
    base.prior_inventory=lambda rows: ({},{},{})
    base.build_cache=verified_build
    base.summarize=summarize
    base.worker(None,out)

def execute(out,hours):
    spec=preflight()
    fields=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total",
          "--format=csv,noheader,nounits"],text=True).strip().split(",")
    name,uuid,driver,mem=(v.strip() for v in fields)
    study=core.load(base.R1/"int8_multistream_study.json")
    core.require("RTX 4060 Laptop" in name and uuid==study["gpu_uuid"],"D11 engine device differs")
    power=subprocess.check_output(["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_Battery).BatteryStatus"],text=True).strip()
    core.require(power in {"2","3","6","7","8","9","11"} and psutil.virtual_memory().available>=12*2**30,
                 "Host resource admission failed")
    cap=hours*3600
    with core.gpu_lock(out):
        out.mkdir(parents=True,exist_ok=False)
        core.disk_guard(out,40*2**30)
        token=uuid4().hex
        spec["gpu_uuid"]=uuid
        spec["hardware"]={"name":name,"gpu_uuid":uuid,"driver_version":driver,"memory_MiB":int(mem),"host":"4060_SUPPLEMENT"}
        core.write(out/"protocol.json",spec)
        core.write(out/"authorization.json",dict(status="APPROVED",scope="EXACT_73_MISSING_OR_QUARANTINED_CELLS",
                   author_source="User requested complete supplementation and immediate execution on 2026-12-04.",
                   selection_sha256=spec["selection_sha256"],budget_seconds=cap,gpu_uuid=uuid,utc=datetime.now(timezone.utc).isoformat(),
                   prior_allocation_reset=False,scope_limit="LIMITED_TEST_DEV_BENCHMARK"))
        core.write(out/"ticket.json",dict(token=token,parent_pid=os.getpid(),deadline=perf_counter()+cap-15))
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--out",str(out),"--worker"]
        core.write(out/"command.json",cmd)
        try:
            core.guarded_run(cmd,out,cap,dict(os.environ,**{base.LEASE:token}),uuid)
        finally:
            if not list(out.glob("acceptance_*")) and (out/"pairs").is_dir():
                summarize(None,out)
        accept=sorted(out.glob("acceptance_*"))[-1]
        core.require(core.load(accept/"summary.json")["complete_pairs"]==73,"Supplement incomplete")
    finalizer=Path(__file__).with_name("finalize_4000_supplement.py")
    if finalizer.is_file():
        subprocess.run([sys.executable,"-B",str(finalizer),"--supplement",str(out)],check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check",action="store_true")
    actions.add_argument("--execute",action="store_true")
    actions.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--out",type=Path)
    p.add_argument("--hours",type=float,default=10)
    p.add_argument("--accept-limited-test-dev",action="store_true")
    a=p.parse_args()
    if a.check:
        spec=preflight()
        print(json.dumps({k:spec[k] for k in ("protocol","assigned_pairs","selection_sha256","admitted_INT8_engine_sha256")},indent=2))
    elif a.worker:
        worker(a.out.resolve())
    else:
        core.require(a.accept_limited_test_dev and 0<a.hours<=10 and a.out is not None,"Finite authorized limited benchmark required")
        execute(a.out.resolve(),a.hours)

if __name__=="__main__":
    main()
