"""Finish the in-flight cell, stop the old scheduler, and launch the local partition."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
from time import sleep,monotonic

import psutil
import campaign as base
from campaign_split_4060 import PARENT,REMOTE_ARMS
from prepare import digest,load

HERE=Path(__file__).resolve().parent

def now():return datetime.now(timezone.utc).isoformat()

def cmdline(p):
    try:return p.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied):return []

def stage_process():
    for p in psutil.process_iter():
        args=cmdline(p)
        if not any(Path(x).name=="eval_worker_serial.py" for x in args):continue
        if "--infer-job" in args or str(PARENT) not in args or args[-2:]!=["--stage","3"]:continue
        children=p.children()
        if any(any(Path(x).name=="score_adaptive.py" or x=="--infer-job" for x in cmdline(c)) for c in children):
            return p
    return None

def cell_count():return len(list((PARENT/"evaluation/stage3/pairs").glob("*/COMPLETE.json")))

def main(run,marker):
    assert not run.exists() and not marker.exists()
    assert load(PARENT/"status.json")["stage"]=="EVAL3"
    assert not any((PARENT/"arms"/a).exists() for a in REMOTE_ARMS)
    deadline=datetime.fromisoformat(load(PARENT/"authorization.json")["expires_utc"])
    print("Waiting for an in-flight stage3 cell.",flush=True)
    started=monotonic();parent=None
    while parent is None:
        if monotonic()-started>120:raise RuntimeError("No active inference or scoring child found.")
        parent=stage_process()
        if parent is None:sleep(.3)
    args=cmdline(parent);assert str(PARENT) in args and args[-2:]==["--stage","3"]
    parent.suspend()
    terminated=False
    try:
        children=parent.children()
        if not children:
            print("Cell ended at suspension boundary.",flush=True)
        else:
            assert all(any(Path(x).name=="score_adaptive.py" or x=="--infer-job" for x in cmdline(c)) for c in children)
            print(f"Handoff: scheduler suspended, allowing {len(children)} in-flight child process(es) to finish. Complete pairs={cell_count()}",flush=True)
            for child in children:
                while child.is_running():
                    if datetime.now(timezone.utc)>=deadline:
                        raise RuntimeError("Original deadline elapsed during handoff.")
                    if not parent.is_running():raise RuntimeError("Stage worker stopped during handoff.")
                    try:child.wait(timeout=3);break
                    except psutil.TimeoutExpired:pass
        assert not parent.children(),"A child remains active."
        parent.terminate();parent.wait(timeout=15);terminated=True
        print(f"Stage3 stopped between cells; verified-receipt candidates={cell_count()}.",flush=True)
    finally:
        if not terminated and parent.is_running():parent.resume()
    lock=base.RUNS/"uav_05_evaluation/.gpu.lock"
    waited=monotonic()
    while load(PARENT/"status.json")["state"]=="RUNNING" or lock.exists():
        if monotonic()-waited>1800:raise RuntimeError("The previous supervisor has not finalized its ledger.")
        sleep(3)
    status=load(PARENT/"status.json")
    assert status["state"]=="FAILED" and "WORKER_ERROR" in status["reason"],status
    supervisor=load(PARENT/"evaluation/stage3/supervisor.json")
    assert supervisor["stop_reason"]=="WORKER_ERROR" and supervisor["peak_temp_C"]<90
    assert not any((PARENT/"arms"/a).exists() for a in REMOTE_ARMS)
    assert datetime.now(timezone.utc)<deadline
    base.core.write(marker,dict(status="CONTROLLED_PARTITION_HANDOFF",source_run=str(PARENT),
        source_status_sha256=digest(PARENT/"status.json"),source_supervisor_sha256=digest(PARENT/"evaluation/stage3/supervisor.json"),
        complete_stage3_pair_candidates=cell_count(),remote_arm_ids=list(REMOTE_ARMS),
        prior_charged_seconds=status["charged_seconds"],original_deadline_utc=deadline.isoformat(),utc=now()))
    print("Previous ledger closed. Starting local split campaign.",flush=True)
    with (run.parent/(run.name+".launcher.log")).open("x",encoding="utf-8") as log, (
        run.parent/(run.name+".launcher_error.log")).open("x",encoding="utf-8") as errors:
        rc=subprocess.run([str(base.EVAL_PY),"-B",str(HERE/"campaign_split_4060.py"),"--run",str(run),"--handoff",str(marker)],
                          stdout=log,stderr=errors).returncode
    sys.exit(rc)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--marker",type=Path,required=True)
    a=p.parse_args();main(a.run.resolve(),a.marker.resolve())
