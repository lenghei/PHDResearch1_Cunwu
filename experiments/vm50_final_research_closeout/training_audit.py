"""Audit source-bound one-epoch training arms and recalculate measured portfolio transitions."""
import argparse,json,csv,hashlib,math
from collections import Counter,defaultdict
from pathlib import Path
from raw_audit import ROOT,RUN,BASE,read,write,sha,load
E7=RUN/"uav_07_static_gap_targeted_retraining"
PLAN=E7/"epoch1_diagnostic_20261205"
MERGE=E7/"epoch1_combined_20261206"
AN=MERGE/"analysis/20261206T063138821305Z"
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
TH=(3,5,7,10)
def state(lo,hi,ll,lh,t,joint):
    if hi<t or joint and ll>100:return "FAIL"
    if lo>=t and (not joint or lh<=100):return "PASS"
    return "UNCERTAIN"
def pstate(s):return "COVERED" if "PASS" in s else "GAP" if all(x=="FAIL" for x in s) else "UNCERTAIN"
def main(out):
    m={r["arm_id"]:r for r in read(PLAN/"TRAINING_MANIFEST.csv")}
    p={r["arm_id"]:r for r in read(MERGE/"MERGED_ARM_PROVENANCE.csv")}
    assert len(m)==len(p)==17
    contracts=load(PLAN/"frozen_recipe_sources.json");rows=[];acts=[];protos={}
    forbidden={"kernel":{7,15,21},"quality":{25,50,75},"sigma":{5.5,15,30},"photons":{20,100},"beta":{.5,1.5},"gain":{1.,1.15,1.3,.9,.8,.4},"bias":{0,30,80,-20,-50}}
    for a,r in m.items():
        folder=MERGE/"arms"/a;q=p[a]
        rec=load(folder/"training_acceptance.json");proto=load(folder/"protocol.json")
        assert rec["completed_epochs"]==1 and rec["anchor_exposures"]==6471 and rec["optimizer_updates"]==rec["EMA_updates"]==101
        assert rec["selected_checkpoint"]["sha256"]==q["checkpoint_sha256"]==sha(Path(q["checkpoint_path"]))
        assert q["source_receipt_sha256"]==sha(Path(q["source_path"])/"training_acceptance.json")
        assert q["projected_receipt_sha256"]==sha(folder/"training_acceptance.json")
        assert r["initialization_sha256"]==proto["source_checkpoint_sha256"]==sha(ROOT/r["initialization_path"])
        init_path=Path(proto["initialization"]["path"])
        init_status="VERIFIED_BYTES" if init_path.is_file() and sha(init_path)==proto["initialization"]["sha256"] else "RECEIPT_ONLY_REMOTE_INIT_BYTES_UNAVAILABLE"
        if init_path.is_file():assert init_status=="VERIFIED_BYTES"
        schedule=json.loads(r["schedule_json"]);diff={k:[v,proto["args"].get(k)] for k,v in schedule.items() if proto["args"].get(k)!=v}
        assert not diff,(a,diff)
        protos[a]=proto
        evt=folder/"augmentation_events.jsonl"
        counter=Counter();active=Counter();mins={};maxs={};exact=Counter();events=0
        for line in evt.open(encoding="utf-8"):
            v=json.loads(line);events+=1
            for x in v["effects"]:
                fam=x["family"];counter[fam]+=1
                if x["active"]:
                    active[fam]+=1
                    for k,val in x["parameters"].items():
                        if not isinstance(val,(int,float)):continue
                        key=(fam,k);mins[key]=min(mins.get(key,val),val);maxs[key]=max(maxs.get(key,val),val)
                        if k in forbidden and any(math.isclose(val,z,rel_tol=0,abs_tol=1e-12) for z in forbidden[k]):exact[key]+=1
        expected=set() if r["strategy"]=="CONTROL" else set(contracts["ALL_FIVE_TARGETED"]["families"]) if r["strategy"]=="ALL_FIVE_TARGETED" else {r["strategy"].removeprefix("SINGLE_")}
        assert set(counter)==expected and all(active[k]>0 for k in expected)
        for (fam,k),lo in mins.items():
            acts.append(dict(arm=a,strategy=r["strategy"],family=fam,parameter=k,min_value=lo,max_value=maxs[(fam,k)],exact_test_values=exact[(fam,k)],family_calls=counter[fam],family_active=active[fam],event_log_sha256=sha(evt)))
        rows.append(dict(arm=a,D=r["D"],model=r["model"],seed=int(r["seed"]),strategy=r["strategy"],actual_epochs=rec["completed_epochs"],train_images=rec["anchor_exposures"],train_px=proto["args"]["imgsz"],batch=proto["args"]["batch"],FP32=not proto["args"]["amp"],optimizer=proto["args"]["optimizer"],optimizer_updates=rec["optimizer_updates"],EMA_updates=rec["EMA_updates"],initial_baseline_sha256=r["initialization_sha256"],effective_initialization_sha256=proto["initialization"]["sha256"],effective_init_verification=init_status,final_checkpoint_sha256=q["checkpoint_sha256"],training_receipt_sha256=q["source_receipt_sha256"],event_log_sha256=sha(evt),events=events,family_calls=json.dumps(counter,sort_keys=True),family_active=json.dumps(active,sort_keys=True),exact_test_values=sum(exact.values()),device=q["training_device"],training_ultralytics=q["training_ultralytics"],training_wall_seconds=rec["training_wall_seconds"],schedule_match=True,weights_verified=True,scope="MATCHED_ONE_EPOCH_PILOT"))
    controls={(r["D"],r["seed"]):r for r in rows if r["strategy"]=="CONTROL"}
    for r in rows:
        c=controls[r["D"],r["seed"]]
        r["matched_control_arm"]=c["arm"]
        r["matched_initialization"]=r["effective_initialization_sha256"]==c["effective_initialization_sha256"]
        r["matched_device"]=r["device"]==c["device"]
        r["matched_training_schedule"]=json.loads(m[r["arm"]]["schedule_json"])==json.loads(m[c["arm"]]["schedule_json"])
        assert r["matched_initialization"] and r["matched_training_schedule"]
    write(out/"RQ4_TRAINING_AUDIT.csv",rows);write(out/"FINAL_TRAINING_AUDIT.csv",rows);write(out/"AUGMENTATION_PARAMETER_AUDIT.csv",acts)
    cells=read(AN/"EPOCH01_RESULTS_WITH_DEVICE.csv")
    trained=[r for r in cells if r["strategy"]!="ORIGINAL"];assert len(trained)==189
    trained_by={(r["P"],r["arm_id"]):r for r in trained};assert len(trained_by)==189
    for r in trained:
        a=next(x for x in rows if x["arm"]==r["arm_id"])
        assert r["checkpoint_sha256"]==a["final_checkpoint_sha256"] and int(r["images"])==1610
        assert sha(Path(r["source_path"])/"COMPLETE.json")==r["receipt_sha256"]
    historical=read(U10/"FINAL_AUGMENTATION_MATCHED_EFFECTS.csv")
    assert len(historical)==4680
    for r in historical:
        assert abs(float(r["after_pct"])-float(r["before_pct"])-float(r["delta_pp"]))<1e-8
        if r["ci_low_pp"] and r["ci_high_pp"]:assert float(r["ci_low_pp"])<=float(r["ci_high_pp"])
    pair_trans=read(U10/"FINAL_AUGMENTATION_TRANSITIONS.csv")
    write(out/"RQ4_PAIR_TRANSITIONS.csv",pair_trans)
    norm=read(U10/"FINAL_NORMAL_COST.csv")
    write(out/"RQ4_NORMAL_COST.csv",norm)
    base=read(BASE/"verified_measured_matrix.csv")
    main_p={r["P"] for r in trained if r["P"] in {x["p_slot"] for x in base}}
    assert len(main_p)==11
    tr=[]
    for P in sorted(main_p):
        old=[r for r in base if r["p_slot"]==P];new=[r for r in trained if r["P"]==P]
        assert len(old)==20 and len(new) in (3,17)
        for t in TH:
            for scope in ("AP_ONLY","DEVICE_JOINT"):
                joint=scope=="DEVICE_JOINT"
                orig=[state(100*float(r["tiny_ci_low"]),100*float(r["tiny_ci_high"]),float(r["latency_ci_low_ms"]),float(r["latency_ci_high_ms"]),t,joint) for r in old]
                nn=[(r,state(float(r["tiny_ci_low_pct"]),float(r["tiny_ci_high_pct"]),float(r["latency_low_ms"]),float(r["latency_high_ms"]),t,joint)) for r in new]
                ctrl=[s for r,s in nn if r["strategy"]=="CONTROL"];guide=[s for r,s in nn if r["strategy"]!="CONTROL"]
                assert (len(ctrl),len(guide)) in ((6,11),(1,2))
                b=pstate(orig);c=pstate(orig+ctrl);g=pstate(orig+ctrl+guide)
                tr.append(dict(P=P,threshold=t,scope=scope,original_20D=b,original_plus_available_control=c,expanded_20_plus_available_arms=g,confirmed_original_gap_closed=(b=="GAP" and g=="COVERED"),confirmed_incremental_guided_closure=(b=="GAP" and c=="GAP" and g=="COVERED"),original_gap_to_uncertain=(b=="GAP" and g=="UNCERTAIN"),original_D=20,new_arms=len(new),scope_limit="10 main P (17 arms each) plus 1 diagnostic P (3 arms); mixed timing, not full 200P"))
    write(out/"RQ4_GAP_TRANSITION.csv",tr);write(out/"FINAL_GAP_TRANSITIONS.csv",tr)
    stats=[]
    for t in TH:
        for scope in ("AP_ONLY","DEVICE_JOINT"):
            r=[x for x in tr if x["threshold"]==t and x["scope"]==scope]
            for field in ("original_20D","original_plus_available_control","expanded_20_plus_available_arms"):
                c=Counter(x[field] for x in r)
                stats.append(dict(threshold=t,scope=scope,portfolio=field,P=len(r),COVERED=c["COVERED"],GAP=c["GAP"],UNCERTAIN=c["UNCERTAIN"],confirmed_closures=sum(x["confirmed_original_gap_closed"] for x in r) if field=="expanded_20_plus_available_arms" else "",guided_incremental_closures=sum(x["confirmed_incremental_guided_closure"] for x in r) if field=="expanded_20_plus_available_arms" else ""))
    write(out/"RQ4_GAP_PORTFOLIO_COUNTS.csv",stats)
    (out/"RQ4_ACCEPTANCE.json").write_text(json.dumps(dict(arms=len(rows),complete_model_seed_pairs=6,ablation_arms=5,trained_cells=len(trained),paired_metric_rows=len(historical),core_P=len(main_p),exact_test_parameter_hits=sum(x["exact_test_values"] for x in rows),all_matched_initialization=all(x["matched_initialization"] for x in rows),all_matched_device=all(x["matched_device"] for x in rows),all_schedule_match=all(x["matched_training_schedule"] for x in rows),scope="one epoch continuation; not original 100 epoch matched protocol; training hardware correlated with seed"),indent=2))
    print("RQ4 audit 17 arms,189 cells,4680 retained paired draws,11 selected P")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
