"""Audit the local UAVDT export without converting labels or running inference."""
import argparse,json,csv,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"datasets/uavdt"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main(out):
    meta=json.loads((DATA/"meta.json").read_text(encoding="utf-8-sig"))
    declared=sorted(c["title"] for c in meta["classes"])
    expected=["pedestrian","people","bicycle","car","van","truck","tricycle","awning-tricycle","bus","motor"]
    rows=[];splits=[];classes=Counter();seqmap={};meta_missing=[]
    for split in ("train","test"):
        path=DATA/split
        imgs={p.name for p in (path/"img").iterdir() if p.is_file()}
        anns={p.name.removesuffix(".json"):p for p in (path/"ann").glob("*.json")}
        mets={p.name.removesuffix(".json") for p in (path/"meta").glob("*.json")}
        matched=sorted(imgs&anns.keys())
        c=Counter();seq=set();seq_tags=defaultdict(set);bad=0;no_seq=0;no_light=0;no_alt=0
        lightnames={"daylight","night","fog","rain","overcast","sunny"}
        altnames={"low alt","medium alt","high alt","low altitude","medium altitude","high altitude"}
        for name in matched:
            a=json.loads(anns[name].read_text(encoding="utf-8-sig"))
            fields=a.get("tags",[])
            tags={str(t.get("name","")).lower() for t in fields}
            ids=[str(t.get("value")) for t in fields if t.get("name")=="sequence"]
            s=ids[0] if len(ids)==1 else "";seq.add(s)
            if not s or not name.startswith(s+"_"):no_seq+=1
            light=tags&lightnames;alt=tags&altnames
            if not light:no_light+=1
            if not alt:no_alt+=1
            for tag in tags:
                if tag!="sequence":c[tag]+=1;seq_tags[tag].add(s)
            for obj in a.get("objects",[]):
                o=obj.get("classTitle",obj.get("className",""));classes[o]+=1
                if obj.get("geometryType")!="rectangle":bad+=1
        for tag,n in sorted(c.items()):rows.append(dict(split=split,condition_tag=tag,frames=n,sequence_count=len(seq_tags[tag])))
        splits.append(dict(split=split,images=len(imgs),annotation_files=len(anns),meta_files=len(mets),matched_frames=len(matched),unmatched_images=len(imgs-anns.keys()),unmatched_annotations=len(anns.keys()-imgs),sequences=len(seq-{""}),sequence_identity_issues=no_seq,missing_illumination_frames=no_light,missing_altitude_frames=no_alt,nonrectangle_objects=bad))
        seqmap[split]=seq-{""}
    with (out/"UAVDT_CONDITION_INVENTORY.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/"UAVDT_SPLIT_AUDIT.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(splits[0]));w.writeheader();w.writerows(splits)
    result=dict(status="BLOCKED_NATIVE10_PROTOCOL_NOT_COMPARABLE",declared_classes=declared,observed_object_class_counts=dict(classes),expected_native10=expected,missing_native10=sorted(set(expected)-set(declared)),train_test_sequence_overlap=sorted(seqmap["train"]&seqmap["test"]),source_url="https://sites.google.com/view/grli-uavdt/",license_text=(DATA/"LICENSE.md").read_text(encoding="utf-8-sig").strip(),license_sha256=sha(DATA/"LICENSE.md"),meta_sha256=sha(DATA/"meta.json"),splits=splits,actual_GPU=0,reason="UAVDT car, truck, bus and generic vehicle classes, missing condition tags in some test frames, and different annotation/ignore policy cannot supply the same native10 Tiny AP or the frozen VisDrone evaluator target. No class-subset substitution authorized. Condition tags are categorical, not exact FM_P numeric calibration.")
    (out/"UAVDT_ADMISSION.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)

