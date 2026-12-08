"""Reproduce CPU analysis from a sealed VM51 run, without repeating GPU or training."""
import argparse,subprocess,time,shutil,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True,type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--hours",type=float,default=48);a=p.parse_args()
    assert (a.source/"SHA256SUMS.txt").is_file() and 0<a.hours<=48
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);end=time.monotonic()+a.hours*3600
    def run(name,env=".venv",*flags):
        rem=end-time.monotonic();assert rem>0
        subprocess.run([str(ROOT/env/"Scripts/python.exe"),"-B",str(HERE/name),"--out",str(out),*flags],check=True,timeout=rem)
    run("inventory.py");run("contrasts.py")
    for x in ("P_LEVEL_COVERAGE","P_INTERACTION_COVERAGE"):shutil.copy2(out/(x+"_AUDIT.csv"),out/(x+"_INITIAL.csv"))
    for folder,names in [("supplemental_freeze",["FROZEN_MATCHED_PLAN.csv","P_SAT_ADMISSION.csv","FROZEN_PROTOCOL.json","GPU_CPU_PREFLIGHT.json","AUTHORIZATION.json"]),("secondary_predictions",["FROZEN_SUPPLEMENTAL_AP_PREDICTIONS.csv","FREEZE_RECEIPT.json"])]:
        (out/folder).mkdir()
        for n in names:
            src=a.source/folder/n
            if src.is_file():shutil.copy2(src,out/folder/n)
    run("models.py",".venv_flamapy")
    run("inventory.py",".venv","--supplement","--execution-source",str(a.source/"supplemental_execution"))
    run("contrasts.py",".venv","--final");run("detectors.py");run("augmentation.py");run("explain.py",".venv_flamapy");run("monotonicity.py");run("consolidate.py",".venv","--execution-source",str(a.source/"supplemental_execution"));run("figures.py");run("reports.py");run("seal.py")
if __name__=="__main__":main()
