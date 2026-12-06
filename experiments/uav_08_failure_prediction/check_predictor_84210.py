"""CPU-only runtime compatibility comparison; does not measure AP."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO,__version__

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/code"))
from main.labels import VIS_NAMES
from main.predictor import IEEEDetectionPredictor

class Old(IEEEDetectionPredictor):
    def preprocess(self,images):
        t=super().preprocess(images);self.trace={"NCHW":list(t.shape),"dtype":str(t.dtype)};return t

def main(frozen,out,old,real=None):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="-1"
    torch.set_num_threads(4)
    with (frozen/"FROZEN_PREDICTIONS.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    configs={(r["checkpoint_sha256"],int(r["infer_px"])):r for r in rows}
    # Deterministic CPU fixture only; no GT access or scoring.
    rng=np.random.default_rng(20261206)
    image=rng.integers(0,256,(416,640,3),np.uint8)
    image[50:120,80:200]=[140,120,80]
    if real is not None:
        import cv2
        image=cv2.imread(str(real));assert image is not None
    results=[];arr={}
    for j,((h,size),r) in enumerate(sorted(configs.items())):
        model=YOLO(r["weight_path"])
        assert list(model.names.values())==VIS_NAMES
        if old:
            predictor=Old;mode=dict(half=False,end2end=False)
        else:
            from predictor_84210 import Predictor84210
            predictor=Predictor84210;mode=dict(quantize=None,nms=True,compile=False,channels_last=False)
        z,=model.predict(source=image,predictor=predictor,imgsz=size,batch=1,device="cpu",conf=.001,iou=.7,max_det=3000,
                        rect=False,agnostic_nms=False,classes=None,augment=False,save=False,verbose=False,**mode)
        data=z.boxes.data.detach().cpu().numpy()
        assert model.predictor.trace=={"NCHW":[1,3,size,size],"dtype":"torch.float32"}
        assert not bool(model.predictor.model.end2end) and z.orig_shape==image.shape[:2] and np.isfinite(data).all()
        if data.size:
            assert ((data[:,5]>=0)&(data[:,5]<10)).all() and len(data)<=3000
        name=f"case{j}"
        arr[name]=data
        results.append(dict(case=name,checkpoint_sha256=h,size=size,boxes=len(data),trace=model.predictor.trace,end2end=False,native10=True))
        print(__version__,r["D"],size,len(data),flush=True)
        del model
    np.savez(out/"fixture_boxes.npz",**arr)
    (out/"receipt.json").write_text(json.dumps(dict(ultralytics=__version__,device="CPU",cases=results,gpu=False,AP_measured=False,fixture_path=str(real) if real else "deterministic_synthetic"),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--frozen",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--old",action="store_true");p.add_argument("--real",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);main(a.frozen,a.out,a.old,a.real)

