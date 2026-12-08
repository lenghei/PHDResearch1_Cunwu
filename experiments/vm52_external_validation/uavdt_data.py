"""Audit the original UAVDT DET toolkit and exact local image/annotation alignment; freeze full test population."""
import argparse,csv,json,hashlib,io,re,zipfile,collections,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/"datasets/local_runs";DATA=ROOT/"datasets/uavdt"
TOOL=RUN/"vm36_supervisor_reproduction/vm36_supervisor_reproduction_uavdt_toolkit_source_20261110T004050_44d7a453"
ZIP=TOOL/"UAV-benchmark-MOTD_v1.0.zip";ZROOT="UAV-benchmark-MOTD_v1.0/"
V51=RUN/"vm51_parameter_severity";PRE=V51/"followup_20261208T123400";PARENT=V51/"final_severity_20261208";CORRECTED=V51/"followup_20261208T123400_analysis_v2"
CLASSES={1:"car",2:"truck",3:"bus"};OCC={1:"no occlusion",2:"lagre occlusion",3:"medium occlusion",4:"small occlusion"};OUT={1:"no out",2:"medium out",3:"small out"}
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def save(x,p):pd.DataFrame(x).to_csv(p,index=False,encoding="utf-8-sig")
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf-8")
def mat_text(z,n):return z.read(ZROOT+n).decode("utf-8","replace").replace("\r","")
def gt_array(z,n):
    b=z.read(ZROOT+n);return np.loadtxt(io.BytesIO(b),delimiter=",",dtype=np.int64,ndmin=2) if b.strip() else np.empty((0,9),dtype=np.int64)
def parse_tool(z):
    o=mat_text(z,"utils/CalculateDetectionPR_overall.m")
    seq=re.findall(r"'(M\d{4})'",re.search(r"seqDirs\s*=\s*\{([^}]+)\}",o).group(1))
    lens=[int(x) for x in re.findall(r"\d+",re.search(r"seqLens\s*=\s*\[([^]]+)\]",o).group(1))]
    ignore=set(re.findall(r"'(M\d{4})'",re.search(r"pass\s*=\s*\{([^}]+)\}",o).group(1)))
    s=mat_text(z,"utils/CalculateDetectionPR_seq.m");grp={}
    for label in ["day","night","fog","low","media","high","front","side","bird","long"]:
        arr=[int(x)-1 for x in re.findall(r"\d+",re.search(r"seqDirs_"+label+r"\s*=\s*\[([^]]+)\]",s).group(1))]
        grp[label]={seq[x] for x in arr}
    assert len(seq)==len(lens)==20
    return dict(zip(seq,lens)),ignore,grp
def quartiles(out):
    p=ROOT/"datasets/VisDrone/VisDrone2019-DET-val.zip";assert p.is_file()
    areas=[];counts=collections.Counter()
    with zipfile.ZipFile(p) as z:
        anns=[n for n in z.namelist() if "/annotations/" in n and n.endswith(".txt")]
        assert len(anns)==548
        for n in anns:
            image=n.replace("/annotations/","/images/").removesuffix(".txt")+".jpg"
            w,h=Image.open(io.BytesIO(z.read(image))).size
            for l in z.read(n).decode("utf-8-sig").splitlines():
                if not l.strip():continue
                v=[int(x) for x in l.rstrip(",").split(",")]
                if v[4]==1 and v[5] in (4,6,9) and v[2]>0 and v[3]>0:areas.append(v[2]*v[3]/(w*h));counts[v[5]]+=1
    q=np.quantile(areas,[.25,.5,.75]).tolist()
    dump(out/"NORMALIZED_SIZE_THRESHOLDS.json",dict(source="VisDrone2019-DET-val (development only), valid GT car/truck/bus score=1; normalized box area quartiles; not native Tiny/Small bins",archive_sha256=sha(p),images=548,objects=len(areas),counts=dict(counts),quartiles=q,rule="Q1 <= q25, Q2 <= q50, Q3 <= q75, Q4 > q75; raw GT bbox area divided by original image area",frozen_before_UAVDT_inference=True))
    return q
def main(out):
    assert sha(ZIP)==load(TOOL/"SOURCE.json")["local_archive"]["sha256"]
    assert sha(DATA/"LICENSE.md")==load(RUN/"vm50_final_research_closeout/final_closeout_20261207/UAVDT_ADMISSION.json")["license_sha256"]
    q=quartiles(out);test=DATA/"test";train=DATA/"train"
    imgs={p.name:p for p in (test/"img").glob("*.jpg")};ann={p.name.removesuffix(".json"):p for p in (test/"ann").glob("*.json")}
    trainimgs=list((train/"img").glob("*.jpg"));trainseq={p.name.split("_")[0] for p in trainimgs}
    jobs=[];boxes=[];ignores=[];seqs=[];gtmap={};igmap={};allfiles=[]
    with zipfile.ZipFile(ZIP) as z:
        lens,ign_set,groups=parse_tool(z);assert not(set(lens)&trainseq)
        for seq,n in lens.items():
            gt=gt_array(z,f"GT/{seq}_gt_whole.txt");ig=gt_array(z,f"GT/{seq}_gt_ignore.txt")
            assert gt.shape[1]==ig.shape[1]==9 and set(gt[:,8])<=set(CLASSES) and set(gt[:,6])<=set(OUT) and set(gt[:,7])<=set(OCC)
            assert (gt[:,0]>=1).all() and (gt[:,0]<=n).all() and (gt[:,4:6]>0).all()
            assert (ig[:,0]>=1).all() and (ig[:,0]<=n).all() and (ig[:,4:6]>0).all()
            if seq not in ign_set:assert len(ig)==0
            gtmap[seq]=collections.defaultdict(list);igmap[seq]=collections.defaultdict(list)
            for row in gt:gtmap[seq][int(row[0])].append(row.tolist())
            for row in ig:igmap[seq][int(row[0])].append(row.tolist())
            for kind in ("gt_whole","gt_ignore"):
                fn=f"GT/{seq}_{kind}.txt";allfiles.append(dict(file=fn,sha256=hashlib.sha256(z.read(ZROOT+fn)).hexdigest()))
            actual={k for k in imgs if k.startswith(seq+"_")}
            expected={f"{seq}_img{i:06d}.jpg" for i in range(1,n+1)}
            assert actual==expected and expected<=set(ann),(seq,len(actual),len(expected),len(expected-set(imgs)))
            weather=next(k for k in ("day","night","fog") if seq in groups[k]);weather={"day":"daylight","night":"night","fog":"fog"}[weather]
            altitude=next(k for k in ("low","media","high") if seq in groups[k]);altitude={"low":"low alt","media":"medium alt","high":"high alt"}[altitude]
            views=sorted(k+" view" for k in ("front","side","bird") if seq in groups[k])
            for f in range(1,n+1):
                fn=f"{seq}_img{f:06d}.jpg";jobs.append((seq,f,fn,weather,altitude,views))
            seqs.append(dict(sequence=seq,official_frames=n,local_frames=len(actual),official_gt_boxes=len(gt),official_ignore_rectangles=len(ig),weather=weather,altitude=altitude,views="|".join(views),split="OFFICIAL_DET_TEST",local_train_overlap=False,ignore_applied=seq in ign_set))
    def inspect(j):
        seq,f,fn,wthr,alt,views=j;p=imgs[fn];a=load(ann[fn]);ww,hh=Image.open(p).size
        assert [ww,hh]==[a["size"]["width"],a["size"]["height"]]
        tags={t["name"] for t in a["tags"]};sid=[x["value"] for x in a["tags"] if x["name"]=="sequence"]
        assert sid==[seq] and wthr in tags and alt in tags
        localviews=tags&{"front view","side view","bird view"}
        loc=[]
        for obj in a["objects"]:
            assert obj["geometryType"]=="rectangle" and obj["classTitle"] in CLASSES.values()
            pts=obj["points"]["exterior"];x,y=pts[0];x2,y2=pts[1];tag={t["name"]:t["value"] for t in obj["tags"]}
            loc.append((int(tag["target id"]),obj["classTitle"],int(x),int(y),int(x2-x),int(y2-y)))
        raw=gtmap[seq][f];off=[(int(v[1]),CLASSES[v[8]],*v[2:6]) for v in raw]
        exact=sorted(loc)==sorted(off);id_match={(x[0],x[1]) for x in loc}=={(x[0],x[1]) for x in off}
        if not id_match:raise RuntimeError(f"Official/local GT frame or target identity mismatch: {fn}")
        rr=dict(sequence=seq,frame=f,image_id=fn,filename=fn,width=ww,height=hh,weather=wthr,altitude=alt,official_sequence_views="|".join(views),local_frame_view_tags="|".join(sorted(localviews)),views_match_sequence=set(views)==localviews,objects=len(raw),ignore_rectangles=len(igmap[seq][f]),local_box_count=len(loc),official_box_exact=exact,target_class_identities_match=id_match,image_sha256=sha(p),annotation_sha256=sha(ann[fn]))
        bb=[]
        for v in raw:
            _,tid,x,y,bw,bh,ov,oc,cat=v;area=bw*bh;rel=area/(ww*hh);binid=1+int(np.searchsorted(q,rel,side="left"))
            bb.append(dict(sequence=seq,frame=f,image_id=fn,target_id=tid,class_id=cat,class_name=CLASSES[cat],x=x,y=y,w=bw,h=bh,box_area=area,normalized_area=rel,val_derived_size_quartile="Q"+str(binid),occlusion=OCC[oc],out_of_view=OUT[ov],occlusion_id=oc,out_of_view_id=ov,weather=wthr,altitude=alt,view_tags="|".join(sorted(localviews))))
        ir=[dict(sequence=seq,frame=f,image_id=fn,target_id=v[1],x=v[2],y=v[3],w=v[4],h=v[5]) for v in igmap[seq][f]]
        return rr,bb,ir
    rows=[]
    with ThreadPoolExecutor(8) as ex:
        for i,(rr,bb,ir) in enumerate(ex.map(inspect,jobs),1):
            rows.append(rr);boxes.extend(bb);ignores.extend(ir)
            if i%4000==0:print("Official/local image and GT audit",i,flush=True)
    df=pd.DataFrame(rows);assert len(df)==sum(lens.values())==len(set(df.image_id))
    save(df,out/"UAVDT_FRAME_MANIFEST.csv");save(boxes,out/"UAVDT_OBJECT_SIZE_ANALYSIS.csv");save(ignores,out/"UAVDT_OFFICIAL_IGNORE_REGIONS.csv");save(seqs,out/"UAVDT_SEQUENCE_SPLIT_AUDIT.csv");save(allfiles,out/"UAVDT_OFFICIAL_ANNOTATION_SHA.csv")
    for n in ("README.md","CalculateDetectionsPR.m","utils/CalculateDetectionPR_overall.m","utils/CalculateDetectionPR_seq.m","utils/CalculateDetectionPR_obj.m","utils/evalRes.m","utils/VOCap.m","compOas.m"):
        with zipfile.ZipFile(ZIP) as z:allfiles.append(dict(file=n,sha256=hashlib.sha256(z.read(ZROOT+n)).hexdigest()))
    save(allfiles,out/"UAVDT_TOOLKIT_SOURCE_SHA.csv")
    audit=dict(status="PASS_OFFICIAL_DET_TEST_SOURCE",dataset="UAVDT",official_test_sequences=len(lens),official_test_images=len(df),official_gt_boxes=len(boxes),official_ignore_rectangles=len(ignores),local_train_images=len(trainimgs),local_all_test_images=len(imgs),excluded_non_DET_test_images=len(imgs)-len(df),exact_export_boxes_frames=int(df.official_box_exact.sum()),all_target_class_identities_match=bool(df.target_class_identities_match.all()),same_sequence_view_tags_frames=int(df.views_match_sequence.sum()),official_ignore_sequences=len(ign_set),train_test_sequence_overlap=0,source_toolkit_sha256=sha(ZIP),official_source=load(TOOL/"SOURCE.json")["official_homepage"],full_test=True,ground_truth_source="Original toolkit GT/SEQ; local converted annotation only verifies frame/target/category identity; no SOT single-object substitution",camera_view_scope="Local frame tags retained; official sequence group memberships can overlap; no temporal view-change inference",actual_image_resolution_counts=df.groupby(["width","height"]).size().to_dict().__str__(),class_mapping="D04 car,truck,bus only -> vehicle; original GT cat 1,2,3; exclude van and other classes without explicit official equivalence")
    dump(out/"UAVDT_DATA_ADMISSION.json",audit);save([audit],out/"UAVDT_DATASET_AUDIT.csv")
    print(audit,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
