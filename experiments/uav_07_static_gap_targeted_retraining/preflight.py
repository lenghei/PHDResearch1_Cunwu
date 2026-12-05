"""CPU checks for the proposed epoch-one retraining contract."""
from pathlib import Path
import argparse,csv,json,sys,os,hashlib
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/"main/experiments"
PLAY=EXP/"experiments_test/vm37_yolo26_rq4"
PKG=ROOT/"datasets/local_runs/vm48_formal_rq4/vm48_formal_rq4_package_cpu_20261117T210445_36001a64/package"
sys.path[:0]=[str(ROOT/"main/code"),str(EXP/"vm48_formal_rq4"),str(PLAY/"post_cost"),str(PLAY),str(EXP/"experiments_test/vm36_supervisor_reproduction")]
def main(plan,out):
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    from common48 import base
    from main.labels import VIS_NAMES
    from main.training_health import model_health,same_state,cpu_state
    from main.training_effects import TEST_VALUES,validate_recipe,NativeEffects
    from input_ops import ArithmeticEffects
    from study import expected_steps
    import numpy as np
    import torch
    from ultralytics.nn.tasks import DetectionModel
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    base.runtime(out)
    base.verify_bundle(PKG);base.environment_check(PKG)
    population=base.resolve_data(PKG,ROOT/"datasets/VisDrone",verify=True)
    assert len(population["train"])==6471 and len(population["val"])==548
    rows=list(csv.DictReader((plan/"TRAINING_MANIFEST.csv").open(encoding="utf-8-sig")))
    init=[]
    for d in ("D02","D04"):
        r=next(x for x in rows if x["D"]==d)
        p=ROOT/r["initialization_path"]
        assert base.digest(p)==r["initialization_sha256"]
        c=torch.load(p,map_location="cpu",weights_only=False)
        m=(c.get("ema") or c["model"]).float()
        assert list(m.names.values())==VIS_NAMES
        model_health(m)
        rebuild=DetectionModel(deepcopy(m.yaml),ch=3,nc=10,verbose=False)
        rebuild.load(m,verbose=False);assert same_state(rebuild,cpu_state(m))
        init.append(dict(D=d,sha256=r["initialization_sha256"],parameters=sum(v.numel() for v in m.parameters()),classes=list(m.names.values()),exact_tensor_rebuild=True))
    base.renderer()
    recipes=json.loads((plan/"frozen_recipe_sources.json").read_text())
    sample=np.random.default_rng(42).integers(0,256,size=(40,57,3),dtype=np.uint8)
    activation={}
    for name,recipe in recipes.items():
        validate_recipe(recipe)
        effect=ArithmeticEffects(recipe,42);active={}
        for i in range(80):
            image,ev=effect.apply(sample,str(i),0,0);r,ev2=effect.apply(sample,str(i),0,0)
            assert np.array_equal(image,r) and ev==ev2 and image.shape==sample.shape
            reference,ref_events=NativeEffects(recipe,42).apply(sample,str(i),0,0)
            assert np.array_equal(image,reference) and ev==ref_events
            for e in ev:
                if e["active"]:
                    k=e.get("variant",e["family"]);active[k]=active.get(k,0)+1
                    assert all(v not in TEST_VALUES.get(k, ()) for k,v in e["parameters"].items())
        assert active;activation[name]=active
    steps=expected_steps(6471,1,batch=2,nbs=64,warmup_epochs=0,stop_epochs=1)
    spec=dict(status="CPU_INPUT_AND_AUGMENTATION_PASS_GPU_EXECUTOR_NOT_ADMITTED",images={"train":6471,"val":548},initializations=init,activation_fixture_counts=activation,
       expected_steps=steps,actual_warmup_iterations=0,reason="Installed 8.4.210 clamps warmup to epochs-1; 1 epoch has zero warmup",training_executed=False)
    (out/"receipt.json").write_text(json.dumps(spec,indent=2));print(json.dumps(spec,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--plan",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.plan,a.out)
