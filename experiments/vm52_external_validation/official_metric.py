"""Python equivalent of the official DET overall scoring (actual toolkit IoU=.7).
Validates against archived official FRCNN PR arrays before new inference.
"""
import argparse,io,zipfile,time
import numpy as np
from scipy.io import loadmat
from uavdt_data import *
def read_det(z,seq):
    a=np.loadtxt(io.BytesIO(z.read(ZROOT+f"RES_DET/det_FRCNN/{seq}.txt")),delimiter=",",ndmin=2)
    return a
def split_frame(a):
    d=collections.defaultdict(list)
    for r in a:d[int(r[0])].append(r)
    return {k:np.asarray(v) for k,v in d.items()}
def strict_ignore(dt,ig):
    if not len(dt) or not len(ig):return np.zeros(len(dt),dtype=bool)
    d=dt[:,:4];g=ig[:,:4]
    return ((d[:,None,0]>g[None,:,0])&(d[:,None,1]>g[None,:,1])&(d[:,None,0]+d[:,None,2]<g[None,:,0]+g[None,:,2])&(d[:,None,1]+d[:,None,3]<g[None,:,1]+g[None,:,3])).any(axis=1)
def iou(dt,gt):
    if not len(dt) or not len(gt):return np.empty((len(dt),len(gt)))
    d=dt[:,:4];g=gt[:,:4];lt=np.maximum(d[:,None,:2],g[None,:,:2]);rb=np.minimum(d[:,None,:2]+d[:,None,2:4],g[None,:,:2]+g[None,:,2:4])
    area=np.prod(np.maximum(rb-lt,0),axis=2);union=d[:,None,2]*d[:,None,3]+g[None,:,2]*g[None,:,3]-area
    return np.divide(area,union,out=np.zeros_like(area),where=union>0)
def match(dt,gt,ig,thr=.7,target=None):
    """Return score, TP/FP (-1 neutral only for custom object subgroup), source pred index, matched GT index.
    Official full-population path exactly uses strict ignore rectangle containment, ordinary IoU,
    stable descending score, later GT wins equal IoU, 1:1. Group supplemental non-target GT neutral.
    """
    dt=np.asarray(dt,dtype=float).reshape(-1,5);gt=np.asarray(gt,dtype=float).reshape(-1,4);ig=np.asarray(ig,dtype=float).reshape(-1,4)
    target=np.ones(len(gt),dtype=bool) if target is None else np.asarray(target,bool)
    ids=np.flatnonzero(~strict_ignore(dt,ig));ids=ids[np.argsort(-dt[ids,4],kind="stable")];d=dt[ids]
    ov=iou(d,gt);used=np.zeros(len(gt),bool);flags=np.zeros(len(d),dtype=np.int8);owners=np.full(len(d),-1,dtype=np.int32)
    for i in np.flatnonzero((ov>=thr).any(axis=1)):
        scores=ov[i];avail=np.flatnonzero((scores>=thr)&target&~used)
        if len(avail):
            g=avail[np.argmax(scores[avail][::-1])*(-1)-1];used[g]=True;flags[i]=1;owners[i]=g
        elif ((scores>=thr)&~target).any():flags[i]=-1
    return d[:,4],flags,ids,owners
def ap_from_pr(rec,prec):
    r=np.r_[0.,rec,1.];p=np.r_[0.,prec,0.];p=np.maximum.accumulate(p[::-1])[::-1];idx=np.flatnonzero(r[1:]!=r[:-1])+1
    return float(np.sum((r[idx]-r[idx-1])*p[idx]))
def score_pr(scores,flags,n_gt):
    order=np.argsort(-scores,kind="stable");v=flags[order];v=v[v>=0]
    tp=np.cumsum(v==1,dtype=np.int64);fp=np.cumsum(v==0,dtype=np.int64)
    rec=tp/max(1,n_gt);prec=tp/np.maximum(1,tp+fp)
    return rec,prec
def validate(out):
    with zipfile.ZipFile(ZIP) as z:
        lens,igset,_=parse_tool(z);ss=[];ff=[];n_gt=0
        for seq,n in lens.items():
            gt=split_frame(gt_array(z,f"GT/{seq}_gt_whole.txt"));ig=split_frame(gt_array(z,f"GT/{seq}_gt_ignore.txt"));dt=split_frame(read_det(z,seq))
            for f in range(1,n+1):
                g=gt.get(f,np.empty((0,9)))[:,2:6];d=dt.get(f,np.empty((0,9)))[:,2:7];i=ig.get(f,np.empty((0,9)))[:,2:6] if seq in igset else np.empty((0,4))
                s,flag,_,_=match(d,g,i);ss.append(s);ff.append(flag);n_gt+=len(g)
        rec,prec=score_pr(np.concatenate(ss),np.concatenate(ff),n_gt);actual=ap_from_pr(rec,prec)
        data=loadmat(io.BytesIO(z.read(ZROOT+"det_EVA/det_FRCNN_overall.mat")),simplify_cells=True)["attribute"]
        r=np.asarray(data["rec"]).ravel();p=np.asarray(data["prec"]).ravel();ref=ap_from_pr(r,p)
        assert rec.shape==r.shape==prec.shape==p.shape,(rec.shape,r.shape)
        err=abs(actual-ref)*100;maxrec=float(np.max(abs(rec-r)));maxprec=float(np.max(abs(prec-p)))
        record=dict(status="PASS" if err<.01 and maxrec<1e-4 and maxprec<.005 else "BLOCKED",official_FRCNN_archived_AP_pct=ref*100,python_equivalent_AP_pct=actual*100,absolute_difference_pp=err,precision_curve_max_abs_diff=maxprec,recall_curve_max_abs_diff=maxrec,detections=len(rec),GT=n_gt,seq=len(lens),images=sum(lens.values()),match_IoU=.7,ignore_policy="strict whole-detection containment of frame-specific original ignore rectangles, as official overall MATLAB; matching ordinary continuous XYWH IoU, confidence rank, no +1",official_files_sha256=sha(ZIP))
        dump(out/"OFFICIAL_EVALUATOR_PARITY.json",record);print(record,flush=True)
        assert record["status"]=="PASS",record
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);validate(p.parse_args().out)
