"""Render local-only examples from existing predictions and verified source pixels."""
import csv,json,gzip,hashlib,sys,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[4]
VAL=ROOT/"datasets/local_runs/uav_08_failure_prediction/validation20_8461_20261206T124142Z"
DEFAULT=ROOT/"datasets/local_runs/uav_08_failure_prediction/final_paper_figures_local_20261206"
sys.path.insert(0,str(ROOT/"main/experiments/uav_05_evaluation"))
import run_round3_fast as fast
core=fast.core
VIS_NAMES=["pedestrian","people","bicycle","car","van","truck","tricycle","awning-tricycle","bus","motor"]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def first(p):
    with p.open(encoding="utf-8-sig") as f:return json.loads(f.readline())
def pred(p,i):
    with gzip.open(p,"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r["image_id"]==i:return r["predictions"]
    raise ValueError(i)
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    renderer=fast.modules().load_renderer()
    reader=core.OriginalZIP(core.TEST,1610)
    receipts=[]
    try:
        original,record,member=reader.record(0)
        assert member["image_id"]==1
        with (VAL/"GUIDED_AUGMENTATION_VALIDATION.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
        for r in rows:
            a,b=[VAL/"pairs"/r[k] for k in ("control_cell","guided_cell")]
            ma,mb=[first(p/"image_manifest.jsonl") for p in (a,b)]
            assert ma["image_id"]==mb["image_id"]==1 and ma["pixel_sha256"]==mb["pixel_sha256"] and ma["source"]==mb["source"]==member
            cfg=json.loads((a/"configuration.json").read_text())["pair"]
            pixels,effects=renderer.generate(original,cfg["p_features"].split("|"),json.loads(cfg["numeric_recipe_json"]),record["stem"],int(cfg["render_seed"]))
            assert hashlib.sha256(pixels.tobytes()).hexdigest()==ma["pixel_sha256"]
            # Fixed first image, no selection based on prediction improvement.
            fig,axes=plt.subplots(1,3,figsize=(15,5.2))
            ax=axes[0];ax.imshow(original[:,:,::-1]);ax.set_title("Source image (before degradation)",fontweight="bold");ax.axis("off")
            counts=[]
            for ax,folder,label,manifest in [(axes[1],a,"CONTROL",ma),(axes[2],b,r["recommendation"],mb)]:
                ax.imshow(pixels[:,:,::-1])
                boxes=[v for v in pred(folder/"predictions.jsonl.gz",1) if v["score"]>=.25]
                for v in boxes:
                    x,y,w,h=v["bbox"];cls=int(v["class_id"]);col=plt.get_cmap("tab10")(cls)
                    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=col,linewidth=1.1))
                ax.set_title(f"{label} · {len(boxes)} boxes shown",fontweight="bold");ax.axis("off")
                counts.append(len(boxes))
            fig.suptitle(f'{r["validation_P"]}: {r["features"]}\nTiny AP over all 1,610 images: {float(r["tiny_before_pct"]):.3f}% → {float(r["tiny_after_pct"]):.3f}%',fontsize=13,fontweight="bold")
            fig.text(.02,.018,"Fixed image ID 1; existing predicted boxes at confidence ≥0.25 for display only. AP uses the full stored prediction set. Not a per-image AP comparison.",fontsize=9)
            fig.tight_layout(rect=[0,.05,1,.9])
            file=out/f'{r["validation_P"]}_{r["recommendation"]}_real_example.png';fig.savefig(file,dpi=230,bbox_inches="tight");plt.close(fig)
            receipts.append(dict(P=r["validation_P"],image_id=1,source_member=member["ZIP_member"],source_image_SHA256=member["image_SHA256"],degraded_pixel_SHA256=ma["pixel_sha256"],control_prediction_SHA256=sha(a/"predictions.jsonl.gz"),guided_prediction_SHA256=sha(b/"predictions.jsonl.gz"),display_confidence=.25,control_drawn=counts[0],guided_drawn=counts[1],output=file.name,output_sha256=sha(file),scope="LOCAL_ONLY; no new inference"))
    finally:reader.close()
    (out/"example_provenance.json").write_text(json.dumps(receipts,indent=2))
    print(json.dumps(receipts,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=DEFAULT);main(p.parse_args().out)
