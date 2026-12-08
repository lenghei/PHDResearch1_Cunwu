"""Immutable source inventory, parameter dictionary and paired bootstrap identity."""
import argparse,csv,gzip,hashlib,json,re,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]; RUN=ROOT/"datasets/local_runs"
BASE=RUN/"uav_05_evaluation/campaign_4000_complete_20261204T163459Z"
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
CLOSE=RUN/"uav_08_failure_prediction/final_closeout_20261206"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
U8EXEC=RUN/"uav_08_failure_prediction/validation20_8461_20261206T124142Z"
U10EXEC=RUN/"uav_10_final_validation/execution_20261207_60cell"
VM50=RUN/"vm50_final_research_closeout/final_closeout_20261207"
FMP=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
METRICS=[("tiny","map50_95","tiny"),("small","map50_95","small"),("medium","map50_95","medium"),("large","map50_95","large"),("all","map50","AP50"),("all","map50_95","AP"),("all","ar50_95","AR")]
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def fs(x):return frozenset(str(x).split("|"))
def name(x):return "|".join(sorted(x))
def read(p):return pd.read_csv(p,keep_default_na=False)
def save(df,p):pd.DataFrame(df).to_csv(p,index=False,encoding="utf-8-sig")
def jsonout(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf-8")
def dictionary():
    attrs={};text=FMP.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        m=re.match(r"\s*(\w+)\s+\{([^}]+)\}",line)
        if m:attrs[m[1]]={k:float(v) if "." in v else int(v) for k,v in re.findall(r"(\w+)\s+(-?\d+(?:\.\d+)?)",m[2])}
    attrs["RollingShutter"]={}
    groups=[
        ("Illumination",["Normal","Overexposed_mild","Overexposed_strong","Underexposed_mild","Underexposed_strong","LowLight"],[0,1,2,1,2,3],["reference","mild_over","strong_over","mild_under","strong_under","low_light"]),
        ("MotionBlur",["Motion_k7","Motion_k15","Motion_k21"],[1,2,3],["mild","moderate","severe"]),
        ("Defocus",["Defocus_r3","Defocus_r6"],[1,2],["lower","higher"]),
        ("GaussianNoise",["Gauss_s5","Gauss_s15","Gauss_s30"],[1,2,3],["mild","moderate","severe"]),
        ("ShotNoise",["Shot_low","Shot_high"],[1,2],["lower","higher"]),
        ("JPEG",["JPEG_q75","JPEG_q50","JPEG_q25"],[1,2,3],["mild","moderate","severe"]),
        ("Haze",["Haze_light","Haze_dense"],[1,2],["lower","higher"]),
        ("Rain",["Rain"],[1],["present_only"]),
        ("Downscale",["Downscale_x1_5","Downscale_x2"],[1,2],["lower","higher"]),
        ("RollingShutter",["RollingShutter"],[1],["present_only"])]
    bindings=load(ROOT/"main/experiments/uav_02_fmp/render_bindings.json");rr=[]
    for fam,leaves,levels,labels in groups:
        for leaf,level,label in zip(leaves,levels,labels):
            branch="over" if leaf.startswith("Overexposed") else "under" if leaf.startswith("Underexposed") else "low_light" if leaf=="LowLight" else fam
            rr.append(dict(leaf=leaf,factor=fam,branch=branch,ordinal=level,severity_label=label,uvl_attributes=json.dumps(attrs[leaf],sort_keys=True),engineering_bindings=json.dumps(bindings.get(leaf,{}),sort_keys=True),baseline="Normal" if fam=="Illumination" else "absent",scope="Ordered parameter level, not calibrated physical or cross-factor severity"))
    assert len(rr)==25
    return pd.DataFrame(rr)
def recipe(leaves,dictdf):
    by=dictdf.set_index("leaf")
    return {f:{**json.loads(by.loc[f,"uvl_attributes"]),**json.loads(by.loc[f,"engineering_bindings"])} for f in sorted(leaves)}
def oracle(lo,hi,ll,lh,t,joint):
    if hi<t or joint and ll>100:return "FAIL"
    if lo>=t and (not joint or lh<=100):return "PASS"
    return "UNCERTAIN"
def main(out,supplement=False,execution_source=None):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    dic=dictionary();save(dic,out/"P_SEVERITY_DICTIONARY.csv")
    catalog=load(U8/"FMP_BDD_CATALOG.json");assert catalog["uvl_sha256"]==sha(FMP) and catalog["population"]==46368
    valid={frozenset(x) for x in catalog["catalog"]}
    assert len(valid)==46368
    matrix=read(BASE/"verified_measured_matrix.csv")
    assert len(matrix)==4000 and matrix.p_slot.nunique()==200 and matrix.D.nunique()==20 and matrix.groupby("p_slot").D.nunique().eq(20).all()
    assert load(VM50/"MATRIX_METRIC_BINDING.json")["verified"]==4000
    hist=read(CLOSE/"HISTORICAL_RAW_RECEIPT_AUDIT_FINAL.csv")
    bysha={r.source_receipt_sha256:r for r in matrix.itertuples()}
    old=read(U8EXEC/"FINAL_20_CELL_RESULTS.csv");new=read(U10/"FINAL_60_CELL_RESULTS.csv")
    jobs=[]
    for r in hist.itertuples():
        p=Path(r.path);h=sha(p/"COMPLETE.json")
        assert not r.expected_receipt or h in r.expected_receipt.split("|")
        cohort="BASE4000" if h in bysha else "STATIC_D04" if "STATIC" in r.groups else "RQ4" if "UAV07" in r.groups else "LEGACY"
        jobs.append((p,h,cohort))
    for folder,df,cohort in [(U8EXEC,old,"UAV08"),(U10EXEC,new,"UAV10")]:
        for r in df.itertuples():jobs.append((folder/"pairs"/r.cell_id,r.receipt_sha256,cohort))
    assert len(jobs)==4515
    if supplement:
        folder=(execution_source or out/"supplemental_execution")/"pairs"
        jobs=[(p.parent,sha(p),"SUPPLEMENTAL_D04") for p in sorted(folder.glob("*/COMPLETE.json"))]
        if not jobs:
            print("No accepted supplemental receipts; original evidence preserved")
            return
        initial=read(out/"MASTER_EVIDENCE_INDEX.csv")
        old_draws=np.load(out/"BOOTSTRAP_DRAWS.npz")["draws"]
        assert len(initial)==4515 and len(old_draws)==4515
    ref=matrix.iloc[0]
    def one(job):
        path,h,cohort=job;rec=load(path/"COMPLETE.json");conf=load(path/"configuration.json");p=conf["pair"]
        assert sha(path/"COMPLETE.json")==h and rec["status"]=="COMPLETE" and rec["images"]==1610
        dataset=conf.get("dataset_sha256",p.get("dataset_sha256"))
        members=conf.get("members_sha256",p.get("test_dev_members_sha256",p.get("member_sha256")))
        assert dataset==ref.dataset_sha256 and members==ref.test_dev_members_sha256,(path,dataset,members)
        for q in (tuple(rec["sha256"]) if cohort=="SUPPLEMENTAL_D04" else ("configuration.json","bootstrap.json","bootstrap_indices.npy.gz","metrics.json","timing.json")):
            assert sha(path/q)==rec["sha256"][q],(path,q)
        m=load(path/"metrics.json");b=load(path/"bootstrap.json");t=load(path/"timing.json")
        assert b["samples"]==200 and len(b["image_ids"])==1610 and b["draws"]["image_ids"]==b["image_ids"]
        ix=np.load(gzip.open(path/"bootstrap_indices.npy.gz","rb"),allow_pickle=False).astype(np.int32,copy=False)
        assert ix.shape==(200,1610)
        ixid=hashlib.sha256(ix.tobytes()).hexdigest()
        areas={x["size"]:x for x in m["per_area"]}
        assert all(x["area_reference"]=="original_image_pixels" and x["image_count"]==1610 for x in areas.values())
        bci={(x["size"],x["metric"]):x["ci95"] for x in b["metrics"]}
        L=fs(p["p_features"]);r=json.loads(p["numeric_recipe_json"]);expected=recipe(L,dic)
        same_recipe=(r==expected)
        params={k:p.get(k,"") for k in ("batch","conf","nms_iou","max_det","class_scope","infer_px","precision","strategy","postprocessing","preprocessing","tta","backend")}
        d_features=p.get("d_features","")
        dkey=digest({"weight":p["checkpoint_sha256"],"params":{k:str(v) for k,v in params.items() if k!="backend"},"leaves":d_features})
        d_id=bysha[h].D if h in bysha else p.get("D","D04" if cohort=="STATIC_D04" else "")
        lat=t.get("cached_pipeline_mean_ms");lci=t.get("cached_pipeline_mean_ci95_ms") or [np.nan,np.nan]
        row=dict(cohort=cohort,P=p.get("p_slot",p.get("P",p.get("p_id"))),p_id=p["p_id"],p_features=name(L),p_recipe_sha256=p["p_recipe_sha256"],canonical_P=digest(sorted(L)),recipe_json=json.dumps(r,sort_keys=True),valid_UVL=L in valid,exact_current_recipe=same_recipe,D=d_id,d_id=p.get("d_id",""),model=p.get("model",""),model_id=p.get("model_id",""),checkpoint_sha256=p["checkpoint_sha256"],train_px=p.get("train_px"),d_features=d_features,d_key=dkey,**params,split=p.get("split","VisDrone2019-DET-test-dev"),images=1610,dataset_sha256=dataset,members_sha256=members,render_seed=p["render_seed"],annotation_mode=p["annotation_mode"],gt_sha256=rec["sha256"]["ground_truth.json"],predictions_sha256=rec["sha256"]["predictions.jsonl.gz"],bootstrap_gzip_sha256=rec["sha256"]["bootstrap_indices.npy.gz"],bootstrap_index_content_sha256=ixid,image_ID_order_sha256=digest(b["image_ids"]),bootstrap_draws=200,bootstrap_seed=b["seed"],protocol=conf["protocol"],runtime=digest(conf.get("runtime",{})),device=conf.get("gpu_uuid",""),latency_cache=conf.get("cache","PNG_OR_UNSPECIFIED"),latency_ms=lat,latency_low_ms=lci[0],latency_high_ms=lci[1],source_receipt_sha256=h,source_path=str(path),source_run=path.parent.parent.name,source_renderer_sha256=conf.get("code_sha256",{}).get("experiments/experiments_test/cv261109/generator.py",""))
        draws=[]
        for area,key,metric in METRICS:
            row[metric+"_pct"]=100*areas[area][key];ci=bci[(area,key)];row[metric+"_low_pct"]=100*ci[0];row[metric+"_high_pct"]=100*ci[1]
            v=np.asarray(b["draws"]["values"][area][key],dtype=float);assert v.shape==(200,) and np.isfinite(v).all()
            draws.append(100*v)
        for t in (3,5,7,10):
            row[f"AP_{t}"]=oracle(row["tiny_low_pct"],row["tiny_high_pct"],float(lci[0]),float(lci[1]),t,False)
            row[f"JOINT_{t}"]=oracle(row["tiny_low_pct"],row["tiny_high_pct"],float(lci[0]),float(lci[1]),t,True)
        if h in bysha:
            b0=bysha[h]
            assert abs(row["tiny_pct"]-100*b0.tiny_map50_95)<1e-7 and row["JOINT_10"]==b0.decision_tiny10
            row["P"]=b0.p_slot;row["D"]=b0.D;row["p_id"]=b0.p_id;row["d_id"]=b0.d_id;row["model"]=b0.model;row["model_id"]=b0.model_id;row["device_label"]=b0.hardware_label;row["latency_cache"]=b0.latency_cache
            row["static_label"]=b0.static_label;row["p_source"]=b0.p_source
        return row,np.array(draws,dtype=np.float32)
    rows=[];draws=[]
    with ThreadPoolExecutor(8) as pool:
        for i,(r,a) in enumerate(pool.map(one,jobs),1):
            r["draw_row"]=i-1+(len(initial) if supplement else 0);rows.append(r);draws.append(a)
            if i%500==0:print("Receipt metadata and bootstrap identity",i,flush=True)
    df=pd.DataFrame(rows)
    newdraw=np.array(draws)
    if supplement:
        df=pd.concat([initial,df],ignore_index=True);newdraw=np.concatenate([old_draws,newdraw],axis=0)
    # Source ledger retains all receipt identities; primary-first normalized analytical key prevents duplicate use.
    df["analysis_identity"]=[digest([r.canonical_P,r.p_recipe_sha256,r.checkpoint_sha256,r.d_features,str(r.render_seed),r.split]) for r in df.itertuples()]
    df["exact_identity_role"]=np.where(df.duplicated("analysis_identity"),"ADDITIONAL_RECEIPT_NOT_INDEPENDENT","FIRST_SOURCE_IDENTITY")
    save(df,out/"MASTER_EVIDENCE_INDEX.csv");np.savez_compressed(out/"BOOTSTRAP_DRAWS.npz",draws=newdraw,metrics=[x[2] for x in METRICS])
    primary=df[df.cohort=="BASE4000"]
    assert primary.valid_UVL.all() and primary.exact_current_recipe.all()
    static=df[df.cohort=="STATIC_D04"].copy()
    # Admit static D04 only when exact same checkpoint, pixel recipe, split, evaluator settings, seed and known common bootstrap scheme.
    target=primary[primary.D=="D04"].iloc[0]
    static=static[static.valid_UVL & static.exact_current_recipe & (static.checkpoint_sha256==target.checkpoint_sha256) & (static.render_seed==target.render_seed) & (static.bootstrap_index_content_sha256==target.bootstrap_index_content_sha256) & (static.image_ID_order_sha256==target.image_ID_order_sha256)]
    for k in ("batch","conf","nms_iou","max_det","class_scope","infer_px","precision","strategy","postprocessing"):
        static=static[static[k].astype(str).map(lambda x:float(x) if x.replace(".","",1).isdigit() else x)==(float(target[k]) if str(target[k]).replace(".","",1).isdigit() else target[k])]
    static=static[~static.canonical_P.isin(primary.canonical_P)].drop_duplicates("canonical_P");static["D"]="D04"
    new=df[df.cohort=="SUPPLEMENTAL_D04"].copy()
    if len(new):
        assert new.valid_UVL.all() and new.exact_current_recipe.all() and new.D.eq("D04").all()
        assert set(new.canonical_P).isdisjoint(set(primary.canonical_P)|set(static.canonical_P))
        assert new.bootstrap_index_content_sha256.eq(target.bootstrap_index_content_sha256).all() and new.image_ID_order_sha256.eq(target.image_ID_order_sha256).all()
    pool=pd.concat([primary,static,new],ignore_index=True)
    assert not pool.duplicated(["canonical_P","D"]).any()
    save(pool,out/"ADMITTED_CONTRAST_POOL.csv")
    validity=df[["cohort","canonical_P","p_id","p_features","p_recipe_sha256","valid_UVL","exact_current_recipe"]].drop_duplicates()
    save(validity,out/"P_UVL_VALIDITY_AUDIT.csv");save(primary.drop_duplicates("canonical_P")[["P","p_id","canonical_P","p_features","recipe_json","p_recipe_sha256","render_seed","p_source"]],out/"PRIMARY_200P_MANIFEST.csv")
    save(primary.drop_duplicates("D")[["D","d_id","model","checkpoint_sha256","d_features","train_px","infer_px","precision","strategy","postprocessing","preprocessing","tta","backend"]],out/"PRIMARY_20D_MANIFEST.csv")
    jsonout(out/"INVENTORY_ACCEPTANCE.json",dict(raw_receipts=len(df),primary=len(primary),P=primary.canonical_P.nunique(),D=primary.D.nunique(),static_extra_D04=len(static),supplemental_D04=len(new),independent=len(df[df.cohort.isin(["UAV08","UAV10"])]),bootstrap_content_id_count=primary.bootstrap_index_content_sha256.nunique(),image_ID_order_count=primary.image_ID_order_sha256.nunique(),model_eligible="BASE4000 only; held-out and post-training never fit",p_uvl_sha=sha(FMP),d_uvl_sha=sha(ROOT/"main/experiments/uav_03_fmd_static_gap/fm_d.uvl"),elapsed_s=time.monotonic()-start))
    print(load(out/"INVENTORY_ACCEPTANCE.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--supplement",action="store_true");a.add_argument("--execution-source",type=Path);q=a.parse_args();main(q.out,q.supplement,q.execution_source)
