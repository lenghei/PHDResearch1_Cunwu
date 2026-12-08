"""CPU external vehicle evaluation, exact official overall/sequence metric, cluster bootstrap and transfer audit."""
import argparse,time,json
from collections import defaultdict
import numpy as np,pandas as pd
from uavdt_data import *
from official_metric import strict_ignore,iou,match,ap_from_pr
OBJGROUPS=[(f"size_Q{i}","val_derived_size_quartile",f"Q{i}") for i in range(1,5)]+[(f"occ_{i}","occlusion_id",i) for i in range(1,5)]+[(f"out_{i}","out_of_view_id",i) for i in range(1,4)]
def greedy(ov,target,threshold=.7):
    """Official IoU matching for all GT, or explicit supplemental non-target neutral rule."""
    used=np.zeros(ov.shape[1],bool);f=np.zeros(ov.shape[0],np.int8);owner=np.full(ov.shape[0],-1,np.int32)
    for i in np.flatnonzero((ov>=threshold).any(axis=1)):
        val=ov[i];ok=np.flatnonzero((val>=threshold)&target&~used)
        if len(ok):
            g=ok[-1-int(np.argmax(val[ok][::-1]))];used[g]=True;f[i]=1;owner[i]=g
        elif ((val>=threshold)&~target).any():f[i]=-1
    return f,owner
def metric_sorted(v,weights,ng,images):
    valid=v>=0;v=v[valid];ww=weights[valid]
    tp=np.cumsum(ww*(v==1),dtype=np.int64);fp=np.cumsum(ww*(v==0),dtype=np.int64)
    if len(tp)==0:return (0.,0.,0.) if ng else (np.nan,np.nan,0.)
    if ng<=0:return (np.nan,np.nan,float(fp[-1])/max(1,images))
    rec=tp/ng;prec=tp/np.maximum(1,tp+fp)
    return ap_from_pr(rec,prec)*100,float(tp[-1])/ng*100,float(fp[-1])/max(1,images)
def cluster_metrics(v,ss,gt_by_seq,im_by_seq,weights):
    # Exact rank AP using TP recall-change positions only. FP-only steps never increase precision.
    v=np.asarray(v);ss=np.asarray(ss);weights=np.asarray(weights,dtype=np.int64)
    valid=v>=0;v=v[valid];ss=ss[valid]
    nseq=len(gt_by_seq);pos=np.flatnonzero(v==1);tpseq=ss[pos]
    det_count=np.bincount(ss,minlength=nseq);tp_count=np.bincount(tpseq,minlength=nseq)
    prefix=np.zeros((nseq,len(pos)),dtype=np.float64)
    for s in np.unique(ss):prefix[s]=np.searchsorted(np.flatnonzero(ss==s),pos,side="right")
    result=[]
    for start in range(0,len(weights),16):
        ww=weights[start:start+16];denom=ww.astype(np.float64)@prefix
        for w,d in zip(ww,denom):
            ng=int(np.dot(w,gt_by_seq));ni=int(np.dot(w,im_by_seq));nt=int(np.dot(w,tp_count));nf=int(np.dot(w,det_count))-nt
            if not ng:result.append((np.nan,np.nan,nf/max(1,ni)));continue
            step=w[tpseq];keep=step>0
            if not keep.any():result.append((0.,0.,nf/max(1,ni)));continue
            pp=np.cumsum(step,dtype=np.int64)[keep]/np.maximum(1,d[keep])
            env=np.maximum.accumulate(pp[::-1])[::-1]
            ap=float(np.dot(step[keep].astype(float)/ng,env)*100)
            result.append((ap,100*nt/ng,nf/max(1,ni)))
    return np.asarray(result)
def verify_cluster():
    rng=np.random.default_rng(123);checks=0;maxerr=0.
    for _ in range(20):
        ss=rng.integers(0,5,1000);v=rng.choice([-1,0,1],1000,p=[.1,.8,.1]);gt=np.bincount(ss[v==1],minlength=5)+rng.integers(1,15,5);im=np.full(5,40)
        w=np.array([np.ones(5,int)]+[np.bincount(rng.integers(0,5,5),minlength=5) for i in range(20)])
        fast=cluster_metrics(v,ss,gt,im,w)
        slow=np.array([metric_sorted(v,x[ss],int(x@gt),int(x@im)) for x in w])
        maxerr=max(maxerr,float(np.max(abs(fast-slow))));checks+=len(w)
        assert np.allclose(fast,slow,atol=1e-9,rtol=0)
    return dict(checks=checks,max_absolute_difference=maxerr,scope="weighted rank AP exact TP-position optimization")

def main(out, execution_source=None):
    started=time.monotonic();dump(out/"CLUSTER_AP_CPU_PARITY.json",verify_cluster());execdir=Path(execution_source) if execution_source else out/"gpu_execution";spec=load(out/"FROZEN_UAVDT_PROTOCOL.json");supervisor=load(execdir/"supervisor.json")
    assert supervisor["returncode"]==0 and supervisor["stop_reason"] is None and load(execdir/"WORKER_COMPLETE.json")["status"]=="COMPLETE"
    frames=pd.read_csv(out/"UAVDT_FRAME_MANIFEST.csv");boxes=pd.read_csv(out/"UAVDT_OBJECT_SIZE_ANALYSIS.csv");igs=pd.read_csv(out/"UAVDT_OFFICIAL_IGNORE_REGIONS.csv");seqs=pd.read_csv(out/"UAVDT_SEQUENCE_SPLIT_AUDIT.csv")
    assert len(frames)==16592 and len(boxes)==375884 and sha(out/"UAVDT_FRAME_MANIFEST.csv")==spec["file_sha256"]["UAVDT_FRAME_MANIFEST.csv"]
    codes={s:i for i,s in enumerate(seqs.sequence)};S=len(codes);K=1+len(OBJGROUPS)
    gmap={x:g for x,g in boxes.groupby("image_id",sort=False)};imap={x:g[["x","y","w","h"]].to_numpy(float) for x,g in igs.groupby("image_id",sort=False)}
    gtcounts=np.zeros((S,K),np.int64);imcounts=np.zeros(S,np.int64)
    all_scores=[];all_flags=[];all_seq=[];qual=[];gtdetail=[];counts=[]
    for seq,g in frames.groupby("sequence",sort=False):
        folder=execdir/"sequences"/seq;rec=load(folder/"COMPLETE.json")
        assert rec["status"]=="COMPLETE" and rec["images"]==len(g) and rec["checkpoint_sha256"]==spec["checkpoint_sha256"]
        for n,h in rec["sha256"].items():assert sha(folder/n)==h
        f=np.load(folder/"native10_predictions.npz");d=f["detections"];off=f["offsets"];idx=f["frames"]
        quality=pd.read_csv(folder/"quality_and_timing.csv");assert list(idx)==g.frame.tolist()==quality.frame.tolist() and len(off)==len(idx)+1 and off[-1]==len(d)
        assert quality.image_sha256.tolist()==g.image_sha256.tolist()
        s=codes[seq];imcounts[s]=len(g);nraw=0;nveh=0;nign=0
        stats=[]
        for j,r in enumerate(g.itertuples()):
            bb=gmap.get(r.image_id,boxes.iloc[0:0]);gt=bb[["x","y","w","h"]].to_numpy(float);ig=imap.get(r.image_id,np.empty((0,4)))
            raw=d[off[j]:off[j+1]];shared=raw[np.isin(raw[:,5],spec["shared_vehicle_native_indices"])]
            dt=np.column_stack((shared[:,:2],shared[:,2:4]-shared[:,:2],shared[:,4])).astype(float)
            ignored=strict_ignore(dt,ig);mask=~ignored;ids=np.flatnonzero(mask);ids=ids[np.argsort(-dt[ids,4],kind="stable")];dd=dt[ids];sc=dd[:,4];overlap=iou(dd,gt)
            fl,owners=greedy(overlap,np.ones(len(gt),bool));flags=np.empty((len(dd),K),np.int8);flags[:,0]=fl;gtcounts[s,0]+=len(gt)
            detected=np.zeros(len(gt),bool);detected[owners[owners>=0]]=True
            for k,(label,col,val) in enumerate(OBJGROUPS,1):
                target=(bb[col].to_numpy()==val);gtcounts[s,k]+=int(target.sum());flags[:,k],_=greedy(overlap,target)
            all_scores.append(sc.astype(np.float32));all_flags.append(flags);all_seq.append(np.full(len(dd),s,np.int16))
            for row,hit in zip(bb.itertuples(),detected):
                gtdetail.append(dict(sequence=seq,frame=r.frame,image_id=r.image_id,target_id=row.target_id,class_id=row.class_id,normalized_area=row.normalized_area,val_derived_size_quartile=row.val_derived_size_quartile,occlusion_id=row.occlusion_id,out_of_view_id=row.out_of_view_id,detected_IoU70=bool(hit),weather=row.weather,altitude=row.altitude))
            stats.append(dict(image_id=r.image_id,objects=len(gt),raw_native10_detections=len(raw),shared_vehicle_predictions=len(shared),official_ignored_predictions=int(ignored.sum()),retained_vehicle_predictions=len(dd),TP_IoU70=int((fl==1).sum()),FP_IoU70=int((fl==0).sum()),median_normalized_GT_area=float(bb.normalized_area.median()) if len(bb) else np.nan))
            nraw+=len(raw);nveh+=len(shared);nign+=int(ignored.sum())
        qual.append(quality.merge(pd.DataFrame(stats),on="image_id",validate="one_to_one"))
        counts.append(dict(sequence=seq,images=len(g),raw_native10=nraw,shared_vehicle=nveh,official_ignored=nign,retained_vehicle=nveh-nign,receipt_sha256=sha(folder/"COMPLETE.json")))
        print("Scored",seq,"images",len(g),"GT",gtcounts[s,0],"vehicle preds",nveh,"ignored",nign,flush=True)
    scores=np.concatenate(all_scores);flags=np.concatenate(all_flags);seqcode=np.concatenate(all_seq);order=np.argsort(-scores,kind="stable");scores=scores[order];flags=flags[order];seqcode=seqcode[order]
    q=pd.concat(qual,ignore_index=True);assert len(q)==16592;save(q,out/"UAVDT_IMAGE_QUALITY_FEATURES.csv");save(gtdetail,out/"UAVDT_GT_DETECTION_LINK.csv");save(counts,out/"UAVDT_SEQUENCE_PREDICTION_RECEIPTS.csv")
    np.savez_compressed(out/"UAVDT_MATCH_STATE.npz",scores=scores,flags=flags,seqcode=seqcode,gtcounts=gtcounts,imcounts=imcounts,sequence_names=np.asarray(list(codes)),group_names=np.asarray(["overall"]+[x[0] for x in OBJGROUPS]))
    # Official sequence groups; camera view labels overlap and are not frame-level view-change assertions.
    conditions=[("overall","ALL",list(codes),0,"OFFICIAL_EQUIVALENT_AP70")]
    for col,grp in [("weather","weather"),("altitude","altitude")]:
        for val,d in seqs.groupby(col):
            conditions.append((grp,val,d.sequence.tolist(),0,"OFFICIAL_EQUIVALENT_AP70"))
    for view in ("front view","side view","bird view"):
        sub=seqs[seqs.views.str.split("|",regex=False).map(lambda x:view in x)];conditions.append(("camera_view",view,sub.sequence.tolist(),0,"OFFICIAL_SEQUENCE_MEMBERSHIP_AP70"))
    # Cross-tab strata: confounding is explicit; not an adjusted causal model.
    for (w,a),d in seqs.groupby(["weather","altitude"]):conditions.append(("weather_by_altitude",w+" / "+a,d.sequence.tolist(),0,"DESCRIPTIVE_STRATUM_AP70"))
    for s in seqs.sequence:conditions.append(("sequence",s,[s],0,"OFFICIAL_EQUIVALENT_AP70"))
    for i,(name,col,val) in enumerate(OBJGROUPS,1):conditions.append(("object_size" if col=="val_derived_size_quartile" else "occlusion" if col=="occlusion_id" else "out_of_view",str(val) if col=="val_derived_size_quartile" else OCC[val] if col=="occlusion_id" else OUT[val],list(codes),i,"SUPPLEMENTAL_OBJECT_STRATUM_NON_TARGET_GT_NEUTRAL_AP70"))
    rng=np.random.default_rng(spec["bootstrap_seed"]);res=[];boot=[];boot_by={};gtlink=pd.DataFrame(gtdetail)
    for k,(group,label,seq_names,col,method) in enumerate(conditions):
        seqids=np.array([codes[x] for x in seq_names]);sel=np.isin(seqcode,seqids);v=flags[sel,col];ss=seqcode[sel]
        valid=v>=0;v=v[valid];ss=ss[valid]
        # Compute full observed precision/recall and every resample by confidence-ranked weighted matching.
        baseweight=np.zeros(S,dtype=np.int64);baseweight[seqids]=1
        weights=[baseweight]
        if len(seqids)>=2 and gtcounts[seqids,col].sum()>0:
            for i in range(200):
                draw=rng.choice(seqids,size=len(seqids),replace=True);weights.append(np.bincount(draw,minlength=S))
        observed=cluster_metrics(v,ss,gtcounts[:,col],imcounts,np.array(weights));a,b,c=observed[0];dr=observed[1:]
        for i,(weight,(ap,rec,fp)) in enumerate(zip(weights[1:],dr)):
            boot.append(dict(group=group,condition=label,replicate=i,AP70_pct=ap,recall70_pct=rec,FP_per_image=fp,cluster_sequence_multiplicities="|".join(f"{s}:{int(weight[codes[s]])}" for s in seq_names),seed=spec["bootstrap_seed"]))
        dr=np.asarray(dr);interval=lambda j:np.quantile(dr[np.isfinite(dr[:,j]),j],[.025,.975]).tolist() if len(dr) and np.isfinite(dr[:,j]).any() else [np.nan,np.nan]
        apci,rci,fci=interval(0),interval(1),interval(2);boot_by[group,label]=dr
        gg=gtlink[gtlink.sequence.isin(seq_names)]
        if col:
            _,field,val=OBJGROUPS[col-1];gg=gg[gg[field]==val]
        qq=q[q.sequence.isin(seq_names)]
        res.append(dict(group=group,condition=label,sequence_count=len(seq_names),GT_support_sequences=int((gtcounts[seqids,col]>0).sum()),images=int(imcounts[seqids].sum()),GT=int(gtcounts[seqids,col].sum()),AP70_pct=a,AP70_CI_low=apci[0],AP70_CI_high=apci[1],recall70_pct=b,recall70_CI_low=rci[0],recall70_CI_high=rci[1],FP_per_image=c,FP_per_image_CI_low=fci[0],FP_per_image_CI_high=fci[1],bootstrap_replicates=len(dr),evidence_strength="DESCRIPTIVE_SINGLE_SEQUENCE" if len(seq_names)==1 else "FEW_SEQUENCES_LIMITED" if len(seq_names)<5 else "SEQUENCE_CLUSTER_ESTIMATE",median_normalized_GT_area=float(gg.normalized_area.median()) if len(gg) else np.nan,mean_objects_per_image=float(gtcounts[seqids,col].sum()/imcounts[seqids].sum()),mean_luminance=float(qq.luminance_mean.mean()),mean_contrast=float(qq.contrast_std.mean()),metric_scope=method,sequence_ids="|".join(seq_names)))
        print("Group",group,label,"seq",len(seqids),"AP70",round(a,3) if np.isfinite(a) else "NA",flush=True)
    perf=pd.DataFrame(res);save(perf,out/"UAVDT_CONDITION_PERFORMANCE.csv");save(boot,out/"UAVDT_SEQUENCE_BOOTSTRAP_RESULTS.csv")
    # Object size and observed match rate in continuous normalized-area quantiles (no cross-dataset Tiny identity).
    gtlink["area_decile"]=pd.qcut(gtlink.normalized_area,10,duplicates="drop",labels=False)+1
    size=gtlink.groupby("area_decile",as_index=False).agg(GT=("target_id","size"),sequences=("sequence","nunique"),min_area=("normalized_area","min"),median_area=("normalized_area","median"),max_area=("normalized_area","max"),recall70_pct=("detected_IoU70",lambda x:100*x.mean()))
    save(size,out/"UAVDT_CONTINUOUS_SIZE_RECALL.csv")
    conf=perf[perf.group.isin(["sequence","weather_by_altitude"])].copy();save(conf,out/"UAVDT_CONDITION_CONFOUNDING.csv")
    # Cross-domain qualitative comparison only; no synthetic beta or numeric M2 output on UAVDT.
    tr=[]
    def paired_group(a,b,kind,ref,rel):
        x=perf[(perf.group==kind)&(perf.condition==a)].iloc[0];y=perf[(perf.group==kind)&(perf.condition==b)].iloc[0]
        xx=boot_by[kind,a];yy=boot_by[kind,b];ci=np.quantile(xx[:,0]-yy[:,0],[.025,.975]) if len(xx)==len(yy)==200 else [np.nan,np.nan]
        tr.append(dict(real_condition=a,reference=b,real_group=kind,related_VD_factor=ref,qualitative_crosswalk=rel,AP70_condition_pct=x.AP70_pct,AP70_reference_pct=y.AP70_pct,AP70_difference_pp=x.AP70_pct-y.AP70_pct,CI_low=ci[0],CI_high=ci[1],N_seq_condition=x.sequence_count,N_seq_reference=y.sequence_count,images_condition=x.images,images_reference=y.images,median_box_area_condition=x.median_normalized_GT_area,median_box_area_reference=y.median_normalized_GT_area,direction="LOWER" if x.AP70_pct<y.AP70_pct else "HIGHER" if x.AP70_pct>y.AP70_pct else "EQUAL",scope="Observational difference; cluster bootstrap at sequence level; confounded by view, altitude, object sizes; no direct FM_P or M2 transfer"))
    paired_group("fog","daylight","weather","Haze","Fog related to haze, not beta calibration")
    paired_group("night","daylight","weather","Underexposure/LowLight","Night related to illumination, not gain/bias")
    paired_group("high alt","low alt","altitude","Small object scale","Higher altitude may change normalized sizes: not a fixed downscale factor")
    for x,note in [("camera view","External nuisance; sequence view tags overlap"),("occlusion","Object-level external nuisance"),("out-of-view","Object-level external nuisance")]:
        tr.append(dict(real_condition=x,real_group="external_nuisance",related_VD_factor="Not directly modeled",qualitative_crosswalk=note,scope="No numeric mapping to FM_P; condition effects in separate result table"))
    save(tr,out/"UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv")
    overall=perf[(perf.group=="overall")].iloc[0]
    dump(out/"UAVDT_EVALUATION_ACCEPTANCE.json",dict(status="COMPLETE_FULL_OFFICIAL_DET_TEST_VEHICLE",images=len(frames),sequences=20,GT=len(boxes),raw_native10_predictions=int(sum(x["raw_native10"] for x in counts)),shared_vehicle_predictions=int(sum(x["shared_vehicle"] for x in counts)),official_ignored_predictions=int(sum(x["official_ignored"] for x in counts)),AP70_pct=overall.AP70_pct,AP70_CI=[overall.AP70_CI_low,overall.AP70_CI_high],recall70_pct=overall.recall70_pct,FP_per_image=overall.FP_per_image,bootstrap="200 sequence clusters per group with >=2 sequences and GT; one sequence no CI; not frame independent",metric="Original toolkit VOC AP at IoU .7, class-collapsed shared vehicle; COCO AP50:95 not claimed",gpu_supervisor=supervisor,source_protocol_sha256=sha(out/"FROZEN_UAVDT_PROTOCOL.json"),elapsed_CPU_seconds=time.monotonic()-started))
    print(load(out/"UAVDT_EVALUATION_ACCEPTANCE.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--execution-source",type=Path);a=p.parse_args();main(a.out,a.execution_source)
