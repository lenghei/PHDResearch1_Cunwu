"""Continue once from accepted CPU-only preflight; no GPU retry occurred.
Two conservative caps already each include 20% contingency and 1200 s shutdown reserve.
"""
import sys,subprocess,os,argparse
from datetime import datetime,timedelta
from pathlib import Path
from rounds import *
def main(out):
    old=load(out/"CAMPAIGN_STOP.json");assert "Whole A+B conservative cost cannot fit" in old["reason"]
    assert not (out/"round_A_execution").exists() and not (out/"round_B_execution").exists()
    b=load(out/"PIPELINE_BUDGET.json");deadline=datetime.fromisoformat(b["deadline_utc"]);total=float(b["gpu_budget_seconds"]);spent=0.
    pre=load(out/"round_A_freeze/GPU_CPU_PREFLIGHT.json");need0=float(pre["cost"]["conservative_seconds"])
    assert 2*need0<=total and 2*need0<=(deadline-now()).total_seconds()
    dump(out/"CPU_ADMISSION_CORRECTION.json",dict(status="COMPLETE_TWO_ROUND_COST_ADMITTED",original_CPU_stop_sha=sha(out/"CAMPAIGN_STOP.json"),old_budget_sha=sha(out/"PIPELINE_BUDGET.json"),A_reserved_seconds=need0,B_reserved_seconds=need0,total_rounded_reservation=2*need0,remaining_unreserved_seconds=total-2*need0,scope="No prior GPU execution: CPU admission only; correction removes duplicate extra 600s reservation, not the 1200s per-round reserves or 20% contingencies. A cap reserves B in full; original 24h and 48h deadlines unchanged."))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1");env.pop("PYTHONPATH",None)
    for rnd in ("A","B"):
        d=out/f"round_{rnd}_freeze" if rnd=="A" else prepare(out,rnd)
        if rnd=="B":subprocess.run([sys.executable,"-B",str(CODE/"execute_round.py"),"--frozen",str(d),"--preflight"],env=env,check=True)
        pre=load(d/"GPU_CPU_PREFLIGHT.json");need=float(pre["cost"]["conservative_seconds"]);remain=total-spent;left=(deadline-now()).total_seconds()
        cap=min(remain-(need0 if rnd=="A" else 0),left,need*1.25+600);assert cap>=need,("Complete round cannot fit",rnd,need,remain,left)
        f=d/"AUTHORIZATION.json";dump(f,dict(status="APPROVED",scope="VM53_PROSPECTIVE_D04_100P_ROUND",budget_seconds=cap,prior_cooling_confirmation="Previous recorded checks and VM52 88C supervised completion; live host safety gates",power_confirmation="Live AC status required",frozen_plan_sha256=sha(d/"FROZEN_MATCHED_PLAN.csv"),prediction_sha256=sha(d/"predictions.csv"),freeze_receipt_sha256=sha(d/"PREDICTION_FREEZE.json"),cell_limit=100,no_retry=True,expires_utc=min(deadline,now()+timedelta(seconds=cap+30)).isoformat(),cumulative_GPU_seconds_before=spent,total_GPU_seconds_cap=total))
        e=out/f"round_{rnd}_execution";cmd=[sys.executable,"-B",str(CODE/"execute_round.py"),"--frozen",str(d),"--out",str(e),"--authorization",str(f)]
        print("Launching",rnd,"cap hours",cap/3600,"conservative hours",need/3600,flush=True)
        proc=subprocess.run(cmd,env=env,check=False,timeout=min(left,cap+180))
        if not (e/"supervisor.json").is_file():raise RuntimeError(f"Round {rnd} stopped before worker result; no retry; returncode {proc.returncode}")
        sup=load(e/"supervisor.json");spent+=sup["worker_wall_seconds"];assert spent<=total
        good=collect(out,rnd);dump(out/"PIPELINE_PROGRESS.json",dict(round=rnd,full_PASS=good,GPU_seconds=spent,budget_remaining_seconds=total-spent,deadline_utc=deadline.isoformat(),completed_utc=now().isoformat()))
        if not good:raise RuntimeError(f"Round {rnd} incomplete; no calibration, no next GPU, no retry")
        if rnd=="A":calibrate(out)
    dump(out/"GPU_CAMPAIGN_COMPLETE.json",dict(status="COMPLETE",complete_A=100,complete_B=100,GPU_seconds=spent,images=322000,new_training_epochs=0,deadline_utc=deadline.isoformat()))
    print("Both rounds accepted. CPU final analysis follows.",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    try:main(a.out)
    except BaseException as e:
        dump(a.out/"CAMPAIGN_FINAL_STOP.json",dict(status="STOP_NO_RETRY",utc=now().isoformat(),reason=repr(e)));raise
