"""Ultralytics 8.4.210 adapter preserving square FP32 multi-label NMS."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main/code"))
from main.predictor import IEEEDetectionPredictor
from ultralytics.models.yolo.detect.predict import DetectionPredictor

class Predictor84210(IEEEDetectionPredictor):
    def setup_model(self,model,verbose=True):
        if self.args.nms is not True or self.args.quantize is not None:
            raise RuntimeError("Expected explicit one-to-many NMS and FP32.")
        DetectionPredictor.setup_model(self,model=model,verbose=verbose)
        if bool(getattr(self.model,"end2end",False)):
            raise RuntimeError("Loaded backend is unexpectedly end-to-end.")
    def preprocess(self,images):
        tensor=super().preprocess(images)
        self.trace={"NCHW":list(tensor.shape),"dtype":str(tensor.dtype)}
        return tensor

def profile(target,r,weight,study,cached,folder):
    from time import perf_counter
    import torch
    import numpy as np
    from ultralytics import YOLO,__version__
    from main.labels import VIS_NAMES
    from main.training_health import model_health
    import fast_prediction_io as fast
    import run_testdev_101p as core
    if __version__!="8.4.210":raise RuntimeError("Wrong Ultralytics runtime.")
    start=perf_counter();model=YOLO(str(weight))
    assert list(model.names.values())==VIS_NAMES
    model_health(model.model);loaded=perf_counter();size=int(r["infer_px"])
    settings=dict(predictor=Predictor84210,imgsz=size,batch=1,device="0",quantize=None,nms=True,
                  conf=float(r["conf"]),iou=float(r["nms_iou"]),max_det=int(r["max_det"]),rect=False,
                  agnostic_nms=False,classes=None,augment=False,compile=False,channels_last=False,save=False,verbose=False)
    def detect(image):
        with torch.inference_mode():result,=model.predict(source=image,**settings)
        tr=model.predictor.trace
        assert tr=={"NCHW":[1,3,size,size],"dtype":"torch.float32"}
        assert result.orig_shape==image.shape[:2] and not bool(model.predictor.model.end2end)
        boxes=result.boxes.data.detach().cpu().numpy()
        if not np.isfinite(boxes).all():raise RuntimeError("Nonfinite predictions")
        return boxes,tr,result.speed
    binding=core.base_binding(study,r)
    try:
        return fast.infer_pair(target,binding,folder,cached,detect,None,None,torch.cuda.synchronize,
                               torch.cuda.reset_peak_memory_stats,
                               lambda:{"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()},
                               samples=200,seed=20261207,clock_origin=start,model_load_seconds=loaded-start,prepare_seconds=perf_counter()-loaded)
    finally:
        del model
        torch.cuda.empty_cache()
