"""Bounded finalizer, invokes CPU-only analysis after both rounds terminate. No new GPU."""
import argparse,sys,os,subprocess,time,html,json,shutil,traceback
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,numpy as np,psutil
from audit import ROOT,V50,V52,sha,load
from rounds import dump,save,now
CODE=Path(__file__).resolve().parent
def table(df,cols=None):
    if cols is not None:df=df[cols]
    def fmt(v):
        if pd.isna(v):return "NA"
        if isinstance(v,(float,np.floating)):return f"{v:.3f}"
        return str(v).replace("|"," / ").replace("\n"," ")
    return "| "+" | ".join(map(str,df.columns))+" |\n| "+" | ".join(["---"]*len(df.columns))+" |\n"+"\n".join("| "+" | ".join(fmt(x) for x in r)+" |" for r in df.itertuples(index=False,name=None))
def md(p,s):p.write_text(s.strip()+"\n",encoding="utf-8")
def report(out,stages):
    def read(n):return pd.read_csv(out/n)
    counts={};gpu=0.;peak=[];sup=[]
    for rnd in ("A","B"):
        f=out/f"round_{rnd}_acceptance.json"
        if f.exists():a=load(f);counts[rnd]=a["completed"];gpu+=a["gpu_supervisor"]["worker_wall_seconds"];peak.append(a["gpu_supervisor"]["peak_temp_C"]);sup.append((rnd,a["gpu_supervisor"]["stop_reason"]))
        else:counts[rnd]=0
    complete=counts=={"A":100,"B":100};r=load(out/"DESIGN_RECEIPT.json");prior=load(V52/"UAVDT_EVALUATION_ACCEPTANCE.json")
    support=read("PAIRING_ACCEPTANCE.csv") if (out/"PAIRING_ACCEPTANCE.csv").exists() else pd.DataFrame()
    totals=f"A {counts['A']}/100、B {counts['B']}/100；合计 {sum(counts.values())} P / {1610*sum(counts.values()):,}图张次；监督GPU {gpu/3600:.3f}小时，峰温 {max(peak) if peak else 'NA'}°C。"
    if (out/"prediction_regression_metrics.csv").exists():
        a=read("prediction_regression_metrics.csv");ar=a[(a.estimator=="RF")];reg=table(ar,["round","version","model","n","MAE_pp","RMSE_pp","coverage90","mean_width_pp","MAE_low","MAE_high"])
        cl=read("prediction_classification_metrics.csv");cl=cl[(cl.target=="JOINT")&(cl.threshold.isin([3,5,7,10]))&((cl.model=="M2")&(cl.estimator=="RF")|(cl.model=="Always_FAIL"))]
        classification=table(cl,["round","version","model","threshold","n","accuracy","balanced_accuracy","macro_F1","PASS_precision","PASS_recall","FAIL_recall","false_PASS","unsafe_PASS","actual_PASS","actual_FAIL","actual_UNCERTAIN"])
    else:reg=classification="No accepted new prediction outcomes."
    if (out/"severity_effects.csv").exists():
        z=read("severity_effects.csv");tiny=z[(z.metric=="tiny")].sort_values("mean_delta_pp");effects=table(tiny,["leaf","severity_label","contexts","baseline_mean","degraded_mean","mean_delta_pp","CI_low","CI_high","new_context_pairs","evidence"])
        inter=read("interaction_model.csv");q=inter[(inter.metric=="tiny")&(inter.contexts>=5)].sort_values("DID_mean");ch=table(q,["A","B","contexts","DID_mean","CI_low","CI_high","mean_dominance_pp","combined_AP_mean","evidence"])
    else:effects=ch="Not established."
    u=read("UAVDT_CONDITION_PERFORMANCE.csv");u1=u[u.group.isin(["overall","weather","altitude"])];official=table(u1,["group","condition","sequence_count","images","GT","AP70_pct","AP70_CI_low","AP70_CI_high","recall70_pct"])
    custom="Supplemental COCO-style replay not completed; official-equivalent original AP70 retained."
    if (out/"uavdt_actual_results.csv").exists():
        x=read("uavdt_actual_results.csv");custom=table(x[(x.area=="all")|(x.group=="overall")],["group","condition","area","sequences","images","GT","AP50_pct","AP50_95_pct","AP50_95_low","AP50_95_high","AR50_95_pct"])
    rq=read("RQ4_GAP_PORTFOLIO_COUNTS.csv")
    rq4=table(rq[rq.scope=="AP_ONLY"],["threshold","portfolio","P","COVERED","GAP","UNCERTAIN","confirmed_closures","guided_incremental_closures"])
    normal=read("RQ4_NORMAL_COST.csv");normal=normal[(normal.metric=="map50_95")&(normal.area.isin(["all","tiny"]))];normal_table=table(normal,["D","seed","strategy","comparison","area","before_pct","after_pct","delta_pp","ci_low_pp","ci_high_pp"])
    st=[
      dict(RQ="RQ1",status="PASS",evidence="Original FM_P/FM_D SHA, 46,368 / 635,904 logical; 200 selected P independently SAT checked; tested scope",limitation="Not empirical evaluation of all logical D; author assumptions not physically calibrated"),
      dict(RQ="RQ2",status="PARTIAL",evidence=f"Original 4000 and VM51 40 D04 plus {sum(counts.values())} new D04 P; matched singles/pairs/triples",limitation="Observed contexts only; no full space causal inference"),
      dict(RQ="RQ3",status="PARTIAL",evidence=f"Grouped original prediction; A {counts['A']}/100 calibration and B {counts['B']}/100 frozen confirmation, UAVDT 20 complete sequences",limitation="Same Test-dev images, purposeful strata, no validated numerical UAVDT FM_P mapping; external Oracle ABSTAIN"),
      dict(RQ="RQ4",status="PARTIAL",evidence="17 one-epoch arms and 189 post-training cells, matched augmentation effects and Gap transitions",limitation="Formal 100 epochs and full original 200P post-retraining reevaluation not complete; no confirmed original 10% portfolio closure")
    ]
    save(out/"FINAL_RQ1_RQ2_RQ3_RQ4_STATUS.csv",st);rqtable=table(pd.DataFrame(st))
    cn=f"""# UAV-GAP 最终实验收尾（VM53）
## 先看结果
- {totals}
- 全部200个新P在首次新增GPU前已冻结并通过FlamaPy/PySAT。已知历史唯一P {r['known_unique_P']}；合法空间 {r['legal_space']:,}。历史合法单因素已全部实测，新增样本选双/多因素及三因素完整区块、预测边界。B设计不受A结果影响。
- 原4000格、500格、80格独立配置评价、VM51 40格及17训练臂、189格训练后结果均复用，未重训。UAVDT真实20序列原预测复用，无新增GPU。
- 10%主门槛、3/5/7%敏感性；点估计低于1%另列；通过和失败采用实际95%图像CI，联合Oracle另要求缓存时延≤100ms，UNCERTAIN单列。
- 活动实际设备为RTX4060 Laptop；未虚构5080测量。最终状态 {'两轮完整验收' if complete else '未完整完成，保留已验收结果，不重试'}。
## RQ1–RQ4
{rqtable}
## 参数等级与组合（D04）
参数等级按UVL实际变换参数排序，不反向用AP构造；两个等级不强行造中间级。历史及新增配对背景、相同测试图像、共享重采样索引；95%图像CI条件于已测背景，不是全空间置信区间。
{table(support) if len(support) else 'No new pairing result.'}
{effects}

四角点I=AP_AB−AP_A−AP_B+AP_0；三阶交互使用全部8角点，逐背景查看 matched_triple_interactions.csv。正DID可能源于AP接近0的floor效应，不能宣称组合缓解物理退化。
{ch}

## A/B冻结预测、校准
{reg}

A全部完成才允许校准。A仅拟合预定义的概率校准器及90%绝对残差区间；点预测模型不修改。B原始与校准预测均在B推理前冻结；B标签从不回流模型。B为未测配置，同1610图，并非独立图像，目标分层使一般化覆盖率无交换性保证。
{classification}

## UAVDT真实条件
历史VM52已使用完整官方有标注DET测试、全部原GT与ignore，固定D04共享car/truck/bus车辆，原工具包等价VOC AP70。 
{official}

补充COCO-style 101点 AP50/AP50:95和AR，原预测无需重跑，使用归一化Val面积分位界限Q1–Q4；与VisDrone Tiny/Small不等同，也不是UAVDT官方得分。 
{custom}

Fog/Haze、Night/LowLight及Altitude/scale仅具定性近似关系；无真实beta、gain或downscale参数映射，不能直接运行UVL配置分类器预测真实AP/Oracle，全部ABSTAIN。依据真实天气、高度和尺寸分布解释；保留反例及少序列限制。
## RQ4：定向训练收益
17臂实际1轮，匹配control、权重、seed、训练日志及增强参数已在原VM50验证。所测11个P的原20D及新增已证据臂，仅AP口径的Portfolio：
{rq4}

Normal干净图代价：
{normal_table}

原17臂不替代导师要求的正式100轮，同P全量重评仍缺失；AP/达标差距收益不能等同Gap关闭。各策略、每组、每seed、分尺寸和图像CIs见 FINAL_AUGMENTATION_MATCHED_EFFECTS.csv；增强策略范围与激活证据见 TARGETED_AUGMENTATION_RECIPES.csv。
## 执行及边界
实际GPU监督各轮 {sup}，新增训练0轮；原历史文件未修改。图表全部由上述CSV自动生成，所有核心输出留档SHA256，不假定所有科研问题完整成立。用户本人审核数值和撰写论文结论。无额外GPU或研究方向。
"""
    en=f"""# UAV-GAP Final experimental closure — VM53
Prospective configuration experiment: A {counts['A']}/100, B {counts['B']}/100, {sum(counts.values())*1610:,} image evaluations. Actual machine RTX 4060 Laptop, supervised {gpu/3600:.3f} hours; no new YOLO training.
{rqtable}

Mild/moderate/severe are parameter levels within each branch, not AP-derived scores. Complete matched four/eight-corner blocks preserve shared image identities and 200 draws. 
{effects}

## Frozen prediction and A-only calibration
{reg}
{classification}

## Real-world evaluation
{official}
{custom}

The real-world vehicle class, IoU metric, and normalized object-size strata are not native VisDrone Tiny. No valid numerical FM_P cross-domain mapping: external rule decisions abstain.
## Targeted augmentation and Gap portfolio
{rq4}

Retained one-epoch matched training evidence is exploratory relative to formal100 training; AP benefit is not closure. 10% is original primary, 3/5/7% are sensitivities. No final B labels are used to update models."""
    md(out/"FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_CN.md",cn);md(out/"FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_EN.md",en)
    md(out/"uavdt_external_validation_report.md",f"# External evaluation\n\n{official}\n\n{custom}\n\nNo exact numeric mapping to FM_P: ABSTAIN. Original VM52 official DET metric maintained; no new inference.")
    md(out/"FINAL_MISSING_REQUIREMENTS.md",f"# Remaining scientific limitations\n\n- Round completion: A {counts['A']}/100, B {counts['B']}/100.\n- Full 1280/100 epochs and same original 200P after guided retraining not completed.\n- Real UAVDT external exact FM_P mapping/Oracle prediction not established.\n- Same Test-dev image population; purposive P strata and D04-only extensions; no full-space prevalence.\n- All scientific limitations stay explicit. No retries or new research directions.\n- CPU stage status: {stages}")
    figs=len(pd.read_csv(out/"FIGURE_MANIFEST.csv").figure.unique()) if (out/"FIGURE_MANIFEST.csv").exists() else 0
    dump(out/"FINAL_ACCEPTANCE.json",dict(status="COMPLETE_WITH_LIMITATIONS" if complete and all(x["status"]=="PASS" for x in stages) else "PARTIAL_WITH_LIMITATIONS",round_completed=counts,GPU_seconds=gpu,images=sum(counts.values())*1610,new_YOLO_epochs=0,peak_C=max(peak) if peak else None,actual_device="RTX4060 Laptop",independent_configuration_not_images=True,thresholds=[3,5,7,10],primary_threshold=10,UAVDT_new_GPU=0,figures=figs,stages=stages,git_push=False,sealed_utc=now().isoformat()))
def finalize(out,deadline):
    stages=[]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH",None)
    for name,script in [("existing + matched analysis","analysis.py"),("UAVDT CPU metric replay","uavdt_replay.py"),("paper figures","final_figures.py")]:
        remain=(deadline-now()).total_seconds()
        if remain<300:stages.append(dict(stage=name,status="BLOCKED",reason="48-hour time limit"));continue
        try:
            p=subprocess.run([sys.executable,"-B",str(CODE/script),"--out",str(out)],env=env,check=False,timeout=remain-240)
            stages.append(dict(stage=name,status="PASS" if p.returncode==0 else "BLOCKED",returncode=p.returncode))
        except Exception as e:stages.append(dict(stage=name,status="BLOCKED",reason=repr(e)))
        dump(out/"CPU_STAGE_STATUS.json",stages)
    report(out,stages)
    # Public result tables and figures contain summary evidence only; no weights, raw predictions, paths or pasted private instructions.
    tables=out/"FINAL_PAPER_TABLES";tables.mkdir(exist_ok=True)
    pub=ROOT/"main/reports/results/vm53_final_severity_validation"/out.name;pub.mkdir(parents=True,exist_ok=False)
    names=["parameter_severity_mapping.csv","severity_effects.csv","interaction_model.csv","matched_triple_interactions.csv","severity_failure_boundary.csv","factor_oracle_transitions.csv","prediction_classification_metrics.csv","prediction_confusion_matrices.csv","prediction_regression_metrics.csv","prediction_near_zero_metrics.csv","ap_prediction_intervals.csv","round_A_results.csv","round_B_results.csv","round_A_predictions.csv","round_B_predictions.csv","calibration_diagnostics.csv","uavdt_condition_mapping.csv","uavdt_actual_results.csv","uavdt_rule_transfer.csv","UAVDT_CONDITION_PERFORMANCE.csv","RQ4_GAP_PORTFOLIO_COUNTS.csv","RQ4_NORMAL_COST.csv","FINAL_AUGMENTATION_MATCHED_EFFECTS.csv","FINAL_RQ1_RQ2_RQ3_RQ4_STATUS.csv","FIGURE_MANIFEST.csv","PAIRING_ACCEPTANCE.csv","failure_rules.csv"]
    for n in names:
        p=out/n
        if not p.exists():continue
        df=pd.read_csv(p);df=df.drop(columns=[x for x in df.columns if x in ("source_pair","weight_path","source_path")]);df.to_csv(tables/n,index=False,encoding="utf-8-sig");shutil.copy2(tables/n,pub/n)
    for n in ["FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_EN.md","FINAL_ACCEPTANCE.json","FINAL_MISSING_REQUIREMENTS.md"]:
        shutil.copy2(out/n,pub/n)
    if (out/"FINAL_PAPER_FIGURES").exists():shutil.copytree(out/"FINAL_PAPER_FIGURES",pub/"FINAL_PAPER_FIGURES")
    def sums(d):
        f=d/"SHA256SUMS.txt";rows=[f"{sha(p)}  {p.relative_to(d).as_posix()}" for p in sorted(d.rglob("*")) if p.is_file() and p!=f and not p.name.endswith(".log") and p.name not in ("finalizer.pid","continuation.pid","pipeline.pid")];f.write_text(chr(10).join(rows)+chr(10),encoding="utf-8")
        return len(rows)
    provenance=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(CODE.glob("*.py"))];save(out/"SOURCE_CODE_SHA256.csv",provenance)
    final_index=[]
    for n in ["EXPERIMENT_INVENTORY.csv","CHECKPOINT_INVENTORY.csv","DATA_PROVENANCE.md","P_SAT_ADMISSION.csv","DESIGN_RECEIPT.json","MODEL_FREEZE.json","CALIBRATION_RECEIPT.json","round_A_acceptance.json","round_B_acceptance.json","UAVDT_COCO_ACCEPTANCE.json","CPU_STAGE_STATUS.json","FIGURE_MANIFEST.csv","FINAL_ACCEPTANCE.json"]:
        p=out/n
        if p.is_file():final_index.append(dict(file=n,sha256=sha(p),bytes=p.stat().st_size))
    save(out/"FINAL_EVIDENCE_INDEX.csv",final_index)
    cards=[]
    if (out/"FIGURE_MANIFEST.csv").exists():
        for r in pd.read_csv(out/"FIGURE_MANIFEST.csv").query("file.str.endswith('.png')",engine="python").itertuples():cards.append(f'<h2>Figure {r.figure}</h2><img width="100%" src="{html.escape(r.file)}"><p><a href="{html.escape(r.source_csv)}">Plot CSV</a></p>')
    md(out/"index.html",f'<!doctype html><html><meta charset="utf-8"><title>VM53 evidence</title><body style="max-width:1100px;margin:30px auto;font-family:system-ui"><h1>VM53 final evidence</h1><a href="FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_CN.md">中文</a> · <a href="FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_EN.md">English</a> · <a href="SHA256SUMS.txt">SHA</a>{"".join(cards)}</body></html>')
    n=sums(out);k=sums(pub)
    for s,t in [("FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_CN.md","VM53_FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_CN.md"),("FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_EN.md","VM53_FINAL_UAVGAP_EXPERIMENTAL_CLOSURE_EN.md"),("FINAL_MISSING_REQUIREMENTS.md","VM53_FINAL_MISSING_REQUIREMENTS.md")]:
        p=ROOT/"datasets/reportcn"/t
        if not p.exists():shutil.copy2(out/s,p)
    print(f"SEALED {n} local files; {k} public aggregate files. No push.",flush=True)
def main(out):
    deadline=datetime.fromisoformat(load(out/"PIPELINE_BUDGET.json")["deadline_utc"]);pid=int((out/"continuation.pid").read_text().strip())
    while now()<deadline and psutil.pid_exists(pid):
        if (out/"GPU_CAMPAIGN_COMPLETE.json").exists() or (out/"CAMPAIGN_FINAL_STOP.json").exists():break
        time.sleep(30)
    if not ((out/"GPU_CAMPAIGN_COMPLETE.json").exists() or (out/"CAMPAIGN_FINAL_STOP.json").exists()):
        dump(out/"FINALIZER_GATE.json",dict(status="BLOCKED",reason="GPU pipeline ended without authoritative complete or stop receipt; preserve available evidence; no restart"))
    # Wait for driver process to close its transcript before sealing; do not alter task or restart.
    for _ in range(10):
        if not psutil.pid_exists(pid):break
        time.sleep(2)
    from rounds import collect
    for rnd in ("A","B"):
        if not (out/f"round_{rnd}_acceptance.json").exists() and (out/f"round_{rnd}_execution/supervisor.json").exists():
            try:collect(out,rnd)
            except Exception as e:dump(out/f"round_{rnd}_collection_blocker.json",dict(status="BLOCKED",reason=repr(e)))
    finalize(out,deadline)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    try:main(a.out)
    except BaseException as e:
        dump(a.out/"FINALIZER_FAILURE.json",dict(status="BLOCKED",reason=repr(e),utc=now().isoformat(),traceback=traceback.format_exc()));raise
