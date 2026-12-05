"""Exact COCO replay with bounded bootstrap threads for one isolated scorer."""
from functools import partial
import os
from pathlib import Path
import sys
from time import perf_counter

import psutil

ROOT=Path(__file__).resolve().parents[3]
R1=ROOT/"datasets/local_runs/uav_05_evaluation/round1_int8_20261202T063306Z_672bb4fe"
ENTRY=ROOT/"main/experiments/uav_05_evaluation"
OPT=ROOT/"staging/round3_coco_acceleration"
sys.path[:0]=[str(R1),str(ENTRY),str(ROOT/"main/code"),str(OPT)]
import run_testdev_101p as core
import sparse_bootstrap as sparse
from parallel_pairs import score_pair,watch_lease
from bounded_sparse_bootstrap import bootstrap as threaded
from accelerated_coco_replay import replay_coco

GIB=2**30
RESERVE=4*GIB

def bootstrap(evaluator,samples,seed,progress_callback):
    free=psutil.virtual_memory().available
    workers=min(8,max(1,(os.cpu_count() or 1)-4),max(1,int((free-RESERVE)//(128*2**20))))
    return threaded(evaluator,samples,seed,progress_callback,core.bootstrap_coco,sparse=sparse,
                    max_workers=workers,reserve_bytes=RESERVE,concurrent_scorers=1)

def main():
    staged,final,session=map(Path,sys.argv[1:])
    core.require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","Scoring is CPU-only.")
    ticket=core.load(session/"ticket.json")
    core.require(perf_counter()<ticket["deadline"] and
                 os.environ.get("UAVGAP_R1_PIPELINE_LEASE")==ticket["token"],"No valid supervised scoring lease.")
    watch_lease(ticket["parent_pid"],ticket["deadline"])
    core.module("new_fast_coco_accumulate",core.LEGACY/"development_fast_coco.py")
    score_pair(staged,final,partial(replay_coco,workers=1),bootstrap)

if __name__=="__main__":
    main()
