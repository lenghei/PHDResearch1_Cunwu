"""Supplementary COCO-style AP from VM52 retained vehicle predictions; no GPU.
Official-equivalent AP70 remains primary. Explicit normalized area bins are not native VisDrone sizes.
"""
import argparse,sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3];V52=ROOT/"datasets/local_runs/vm52_external_validation/closeout_v2_20261208T133400"
sys.path.insert(0,str(ROOT/"main/experiments/vm52_external_validation"))
from official_metric import iou,strict_ignore
from uavdt_data import sha,load
TH=np.arange(50,100,5)/100.;RT=np.linspace(0,1,101); AREAS=["all","Q1_tiny_proxy","Q2_small_proxy","Q3_medium_proxy","Q4_large_proxy"]
def flags(over,dtarea,gtarea,bounds):
    """COCO non-crowd matching; valid GT prioritized over area-out-of-range ignore GT."""
    n,m=over.shape;K=len(bounds);ans=np.empty((K,len(TH),n),np.int8)
    candidates=np.flatnonzero((over>=.5).any(1)) if m else []
    for k,(lo,hi) in enumerate(bounds):
        valid=(gtarea>=lo)&(gtarea<=hi);dvalid=(dtarea>=lo)&(dtarea<=hi)
        res=np.tile(np.where(dvalid,0,-1).astype(np.int8),(len(TH),1));used=np.zeros((len(TH),m),bool)
        for j in candidates:
            val=over[j];can=(val[None,:]>=TH[:,None])&~used
            good=can&valid[None,:];has=good.any(1);anymatch=can.any(1);choice=np.where(has[:,None],good,can)
            v=np.where(choice,val[None,:],-1.);idx=m-1-np.argmax(v[:,::-1],axis=1)
            ids=np.flatnonzero(anymatch)
            if len(ids):used[ids,idx[ids]]=True;res[ids,j]=np.where(has[ids],1,-1)
        ans[k]=res
    return ans
def coco_rank_ap(tp,denom,n_gt):
    if n_gt<=0:return np.nan,np.nan
    if not len(tp):return 0.,0.
    keep=tp>0
    if not keep.any():return 0.,0.
    n=np.cumsum(tp,dtype=np.int64)[keep];prec=n/np.maximum(1,denom[keep]);rec=n/n_gt;env=np.maximum.accumulate(prec[::-1])[::-1];idx=np.searchsorted(rec,RT,side="left");p=np.zeros(101);ok=idx<len(env);p[ok]=env[idx[ok]]
    return 100.*p.mean(),100.*rec[-1]
def cluster_one(v,seq,gt,weights):
    """Exact 101 recall levels on weighted sorted TP positions (ties preserve source order)."""
    mask=v>=0;v=v[mask];seq=seq[mask];nseq=len(gt);pos=np.flatnonzero(v==1);s=seq[pos]
    prefix=np.zeros((nseq,len(pos)),dtype=np.float64)
    for i in np.unique(seq):prefix[i]=np.searchsorted(np.flatnonzero(seq==i),pos,side="right")
    results=[]
    for i in range(0,len(weights),16):
        w=weights[i:i+16];denom=w.astype(float)@prefix
        for a,b in zip(w,denom):results.append(coco_rank_ap(a[s],b,int(a@gt)))
    return np.array(results)
def parity():
    # Direct independent pycocotools comparison on synthetic frames, all-area and area strata.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from contextlib import redirect_stdout
    import io
    gt=np.array([[10,10,20,20],[60,60,10,10],[200,200,40,40]],float)
    dt=np.array([[9,10,20,20],[60,60,10,10],[10,10,20,20],[200,200,40,40],[400,400,15,15]],float)
    sc=[.9,.8,.7,.6,.5];areas=[(0,1e10),(0,225),(225,625),(625,1e10)]
    gtarea=gt[:,2]*gt[:,3];darea=dt[:,2]*dt[:,3];f=flags(iou(dt,gt),darea,gtarea,areas)
    g=COCO();g.dataset=dict(info={},images=[dict(id=1,width=1024,height=540)],categories=[dict(id=1,name="vehicle")],annotations=[dict(id=i+1,image_id=1,category_id=1,bbox=list(x),area=gtarea[i],iscrowd=0) for i,x in enumerate(gt)])
    with redirect_stdout(io.StringIO()):
        g.createIndex();d=g.loadRes([dict(image_id=1,category_id=1,bbox=list(x),score=s) for x,s in zip(dt,sc)])
        ev=COCOeval(g,d,"bbox");ev.params.areaRng=[list(x) for x in areas];ev.params.areaRngLbl=["all","small","medium","large"];ev.params.maxDets=[3000];ev.evaluate();ev.accumulate()
    diff=0.;count=0
    for a,(lo,hi) in enumerate(areas):
        n=((gtarea>=lo)&(gtarea<=hi)).sum()
        for t in range(10):
            v=f[a,t];s=np.arange(len(v))[v>=0];tp=v[s]==1;pos=np.flatnonzero(tp);x,y=coco_rank_ap(np.ones(len(pos),int),pos+1,n);z=ev.eval["precision"][t,:,0,a,0].mean()*100;rec=ev.eval["recall"][t,0,a,0]*100;diff=max(diff,abs(x-z),abs(y-rec));count+=2
    assert diff<1e-9,(diff,count)
    return dict(status="PASS",comparison="independent pycocotools 101-point non-crowd area-strata fixture",checks=count,max_abs_difference_pp=diff)
def main(out):
    started=time.monotonic();par=parity();(out/"UAVDT_COCO_REPLAY_PARITY.json").write_text(json.dumps(par,indent=2))
    s=load(V52/"FROZEN_UAVDT_PROTOCOL.json");frames=pd.read_csv(V52/"UAVDT_FRAME_MANIFEST.csv");boxes=pd.read_csv(V52/"UAVDT_OBJECT_SIZE_ANALYSIS.csv");igs=pd.read_csv(V52/"UAVDT_OFFICIAL_IGNORE_REGIONS.csv");seq=pd.read_csv(V52/"UAVDT_SEQUENCE_SPLIT_AUDIT.csv");q=load(V52/"NORMALIZED_SIZE_THRESHOLDS.json")["quartiles"]
    for n in ("UAVDT_FRAME_MANIFEST.csv","UAVDT_OBJECT_SIZE_ANALYSIS.csv","UAVDT_OFFICIAL_IGNORE_REGIONS.csv"):assert sha(V52/n)==s["file_sha256"][n]
    assert len(frames)==16592 and len(boxes)==375884
    seqnames=sorted(frames.sequence.unique());sid={k:i for i,k in enumerate(seqnames)}
    bounds=[(0,1e9),(0,q[0]),(np.nextafter(q[0],np.inf),q[1]),(np.nextafter(q[1],np.inf),q[2]),(np.nextafter(q[2],np.inf),1e9)]
    gmap={k:g for k,g in boxes.groupby("image_id",sort=False)};imap={k:g[["x","y","w","h"]].to_numpy(float) for k,g in igs.groupby("image_id",sort=False)}
    ys=[];ss=[];ff=[];gtcnt=np.zeros((len(seqnames),5),int);imcnt=np.zeros(len(seqnames),int)
    for name,g in frames.groupby("sequence",sort=False):
        p=V52/"gpu_execution/sequences"/name;rec=load(p/"COMPLETE.json");assert rec["images"]==len(g) and rec["checkpoint_sha256"]==s["checkpoint_sha256"]
        for n,h in rec["sha256"].items():assert sha(p/n)==h
        v=np.load(p/"native10_predictions.npz");dt=v["detections"];off=v["offsets"];ids=v["frames"];assert list(ids)==g.frame.tolist()
        seqnum=sid[name];imcnt[seqnum]=len(g)
        for j,r in enumerate(g.itertuples()):
            b=gmap.get(r.image_id,boxes.iloc[0:0]);gt=b[["x","y","w","h"]].to_numpy(float);ig=imap.get(r.image_id,np.empty((0,4)))
            raw=dt[off[j]:off[j+1]];x=raw[np.isin(raw[:,5],s["shared_vehicle_native_indices"])];dd=np.column_stack((x[:,:2],x[:,2:4]-x[:,:2],x[:,4])).astype(float)
            keep=np.flatnonzero(~strict_ignore(dd,ig));keep=keep[np.argsort(-dd[keep,4],kind="stable")];dd=dd[keep]
            garea=gt[:,2]*gt[:,3]/(r.width*r.height);darea=dd[:,2]*dd[:,3]/(r.width*r.height)
            for k,(lo,hi) in enumerate(bounds):gtcnt[seqnum,k]+=int(((garea>=lo)&(garea<=hi)).sum())
            f=flags(iou(dd,gt),darea,garea,bounds);ys.append(dd[:,4].astype(np.float32));ss.append(np.full(len(dd),seqnum,np.int16));ff.append(f)
        print("UAVDT CPU COCO replay sequence",name,len(g),"complete",flush=True)
    scores=np.concatenate(ys);ids=np.concatenate(ss);fs=np.concatenate(ff,axis=2);del ys,ss,ff
    order=np.argsort(-scores,kind="stable");ids=ids[order];fs=fs[:,:,order];assert gtcnt[:,0].sum()==375884
    group=[("overall","ALL",seqnames)]
    for col in ("weather","altitude"):
        for label,g in frames.groupby(col):group.append((col,label,sorted(g.sequence.unique())))
    outrows=[];drawrows=[]
    for gi,(kind,label,sqs) in enumerate(group):
        selected=np.array([sid[x] for x in sqs]);mask=np.isin(ids,selected);dseq=ids[mask];nf=len(sqs);rng=np.random.default_rng(20261208+gi);weights=np.zeros((201,len(seqnames)),int);weights[0,selected]=1
        for i in range(1,201):weights[i]=np.bincount(rng.choice(selected,nf,replace=True),minlength=len(seqnames))
        for k,area in enumerate(AREAS):
            vals=np.stack([cluster_one(fs[k,t,mask],dseq,gtcnt[:,k],weights) for t in range(10)],axis=1) # 201*10*2
            ap50=vals[:,0,0];ap=vals[:,:,0].mean(1);rec=vals[:,:,1].mean(1);r50=vals[:,0,1]
            z=dict(group=kind,condition=label,area=area,sequences=nf,images=int(imcnt[selected].sum()),GT=int(gtcnt[selected,k].sum()),conf_interval_scope="200 sequence-cluster draws; small sequence groups limited",metric_scope="Supplemental COCO 101-point AP/AR native shared vehicle, original toolkit strict ignore, normalized Val Q1–Q4; not official AP70 or native Tiny")
            for key,a in [("AP50",ap50),("AP50_95",ap),("AR50_95",rec),("Recall50",r50)]:
                z[key+"_pct"]=a[0];good=a[1:][np.isfinite(a[1:])];lo,hi=np.quantile(good,[.025,.975]) if nf>=2 and len(good)>0 else (np.nan,np.nan);z[key+"_low"]=lo;z[key+"_high"]=hi
            outrows.append(z)
            for i in range(1,201):drawrows.append(dict(group=kind,condition=label,area=area,draw=i,AP50=ap50[i],AP50_95=ap[i],AR50_95=rec[i],Recall50=r50[i]))
        print("UAVDT cluster replay",kind,label,"complete",flush=True)
    pd.DataFrame(outrows).to_csv(out/"uavdt_actual_results.csv",index=False,encoding="utf-8-sig");pd.DataFrame(drawrows).to_csv(out/"UAVDT_COCO_CLUSTER_DRAWS.csv",index=False,encoding="utf-8-sig")
    (out/"UAVDT_COCO_ACCEPTANCE.json").write_text(json.dumps(dict(status="COMPLETE_CPU_ONLY",source_VM52=V52.name,source_protocol_sha256=sha(V52/"FROZEN_UAVDT_PROTOCOL.json"),predictions_reused=True,images=len(frames),sequences=len(seqnames),new_GPU_images=0,elapsed_seconds=time.monotonic()-started,parity=par),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--parity-only",action="store_true");a=p.parse_args();print(parity()) if a.parity_only else main(a.out)
