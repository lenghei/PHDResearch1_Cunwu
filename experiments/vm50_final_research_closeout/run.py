"""Reproduce this evidence package into a fresh directory. CPU only; 24-hour absolute cap."""
import argparse,subprocess,time,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
TASKS=[("raw_audit.py",".venv"),("historical_audit.py",".venv"),("matrix_binding.py",".venv"),("model_rules.py",".venv_flamapy"),("references.py",".venv_rq4"),("uavdt_audit.py",".venv"),("training_audit.py",".venv"),("audit_tables.py",".venv"),("cv_recompute.py",".venv"),("reports.py",".venv"),("figures.py",".venv"),("seal.py",".venv")]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--hours",type=float,default=24);a=p.parse_args()
    if not 0<a.hours<=24:p.error("hours must be 0 < hours <= 24")
    out=a.out.resolve()
    if out.exists():p.error("requires a new output directory; never overwrite a sealed run")
    out.mkdir(parents=True);deadline=time.monotonic()+a.hours*3600;records=[]
    for name,venv in TASKS:
        rem=deadline-time.monotonic()
        if rem<=0:
            records.append(dict(script=name,status="BLOCKED_TIME_LIMIT"));continue
        cmd=[str(ROOT/venv/"Scripts/python.exe"),"-B",str(HERE/name),"--out",str(out)]
        t=time.monotonic()
        try:
            result=subprocess.run(cmd,timeout=rem,check=False);status="PASS" if result.returncode==0 else f"FAILED_{result.returncode}"
        except subprocess.TimeoutExpired:status="BLOCKED_TIME_LIMIT"
        records.append(dict(script=name,status=status,seconds=time.monotonic()-t))
        # Sealing must be the final write and is performed only when prerequisites exist.
        if name!="seal.py":(out/"REPRODUCTION_RUN_STATUS.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print(json.dumps(records,indent=2))
if __name__=="__main__":main()
