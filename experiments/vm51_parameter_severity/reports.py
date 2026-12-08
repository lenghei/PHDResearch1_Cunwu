"""Generate factual final reports, traceable aliases and preserved source scope."""
import argparse,shutil,html,json
from pathlib import Path
import pandas as pd,numpy as np
from inventory import *
from contrasts import PRIORITY
def main(out):
    def r(n):return pd.read_csv(out/n)
    def doc(n,x):(out/n).write_text(x.strip()+"\n",encoding="utf-8")
    def table(df,columns=None):
        if columns:df=df[columns]
        def fmt(v):
            if pd.isna(v):return "NA"
            if isinstance(v,float):return f"{v:.3f}"
            return str(v).replace("|"," / ").replace("\n"," ")
        return "| "+" | ".join(df.columns)+" |\n| "+" | ".join(["---"]*len(df.columns))+" |\n"+"\n".join("| "+" | ".join(fmt(x) for x in z)+" |" for z in df.itertuples(index=False,name=None))
    dic=r("P_SEVERITY_DICTIONARY.csv");inv=load(out/"INVENTORY_ACCEPTANCE.json");ac=load(out/"SUPPLEMENTAL_ACCEPTANCE.json");sup=ac["supervisor"]
    lev=r("P_LEVEL_COVERAGE_AUDIT.csv");init=r("P_LEVEL_COVERAGE_INITIAL.csv");coverage=r("P_INTERACTION_COVERAGE_AUDIT.csv");ci0=r("P_INTERACTION_COVERAGE_INITIAL.csv")
    eff=r("P_FACTOR_EFFECTS.csv");inter=r("P_PAIR_INTERACTION_EFFECTS.csv");dom=r("P_DOMINANT_FACTOR_ANALYSIS.csv")
    models=r("MODEL_M0_M1_M2_COMPARISON.csv");reg=models[models.target=="Tiny_AP"].copy()
    cls=models[(models.target=="JOINT") & (models.threshold.isin([7,10]))].copy()
    for c in ("accuracy","balanced_accuracy","macro_f1","PASS_precision","PASS_recall","FAIL_recall"):cls[c]=cls[c]*100
    levels=lev[(lev.scope=="SUPPLEMENTED_D04")&(lev.leaf!="Normal")][["leaf","observed_P","matched_contexts","coverage"]].merge(init[init.scope=="SUPPLEMENTED_D04"][["leaf","matched_contexts"]].rename(columns={"matched_contexts":"before_contexts"}),on="leaf")
    d=eff[(eff.D=="D04")&(eff.metric=="tiny")];d=d.merge(levels[["leaf","before_contexts"]],on="leaf");d=d.sort_values("mean")
    pr=coverage[(coverage.scope=="SUPPLEMENTED_D04") & coverage.priority].copy()
    pr=pr.merge(ci0[(ci0.scope=="SUPPLEMENTED_D04") & ci0.priority][["A","B","complete_contexts"]].rename(columns={"complete_contexts":"before_contexts"}),on=["A","B"])
    inter=inter[(inter.D=="D04")&(inter.metric=="tiny")];rows=[]
    for a,b in PRIORITY:
        q=pr[((pr.A==a)&(pr.B==b))|((pr.A==b)&(pr.B==a))].iloc[0]
        s=inter[((inter.A==a)&(inter.B==b))|((inter.A==b)&(inter.B==a))]
        x=dict(pair=a+" × "+b,initial=int(q.before_contexts),final=int(q.complete_contexts),coverage=q.coverage)
        if len(s):
            z=s.iloc[0];x.update(interaction_pp=z["mean"],image_CI_low=z.CI_low,image_CI_high=z.CI_high)
            g=dom[(dom.D=="D04")&(((dom.A==a)&(dom.B==b))|((dom.A==b)&(dom.B==a)))]
            x["dominance_mean_pp"]=g.dominance_pp.mean();x["floor_blocks"]=int((g.floor_flag=="FLOOR_NEAR_ZERO").sum())
        rows.append(x)
    pri=pd.DataFrame(rows);save(pri,out/"PRIORITY_INTERACTION_SUMMARY.csv")
    gap=r("GAP_PASS_FAIL_UNCERTAIN.csv").pivot(index=["threshold","oracle"],columns="state",values="size").fillna(0).reset_index()
    db=r("D_CONFIGURATION_BENEFITS.csv").query("threshold==7 and oracle=='AP'").copy()
    pareto=r("D_PARETO_ANALYSIS.csv");pdiff=r("P_D_INTERACTION_EFFECTS.csv");adj=r("P_SEVERITY_BOUNDARIES.csv");mono=r("P_MONOTONICITY_AUDIT.csv");d04mono=mono[mono.D=="D04"]
    aug=r("TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv");normal=aug[(aug.leaf=="Normal")&(aug.area=="tiny")]
    unk=r("INDEPENDENT_AUGMENTATION_EVIDENCE.csv").query("area=='tiny' and threshold==10")
    gpu_s=float(sup.get("worker_wall_seconds",0));peak=sup.get("peak_temp_C","NA");preflight=load(out/"supplemental_freeze"/"GPU_CPU_PREFLIGHT.json")
    uname="完成" if ac["accepted"]==ac["planned"] else "部分完成/停止"
    observed=r("SUPPLEMENTAL_PREDICTION_SUMMARY.csv") if (out/"SUPPLEMENTAL_PREDICTION_SUMMARY.csv").is_file() else pd.DataFrame()
    coverage_reached=int((pri.final>=5).sum())
    doc("P_SEVERITY_MAPPING.md",f"""
# FM_P参数严重程度定义

直接使用原UVL和实际生成器工程绑定。25叶、5原跨树约束保持不变。按真实属性做**分支内有序**映射；Motion k7/15/21、Gaussian σ5.5/15/30、JPEG 75/50/25为三级；Defocus/Haze/Downscale/ShotNoise仅两级；Rain/RollingShutter仅存在/缺失。曝光过曝、欠曝、LowLight分别处理，Normal作为必选光照分支的参考。不同退化的ordinal不是同一物理尺度，不相加制造一个“总严重度”。Shot_photons是合成参数，不是实际传感器标定光子数。

{table(dic,['leaf','factor','branch','ordinal','severity_label','uvl_attributes','engineering_bindings'])}

原P验证使用FlamaPy BDD封存46,368空间，新增P直接FlamaPy/PySAT对25个叶的完整真假赋值核验。实际像素复现预检{len(preflight['pixel_checks'])}个采样点、固定seed，原参数未改变。
""")
    doc("ADDITIONAL_EXPERIMENT_REQUIREMENT.md",f"""
# 缺少配对对照的判定及补充实验

原200P是覆盖、随机、主动样本混合，不是实验因子设计的完全 factorial；同一级出现次数多不等于有足够严格匹配背景。历史28个符合D04精确配方、checkpoint、split和采样索引的专项P可复用，不改变主体200×20。

执行前8个预选交互均不足5个严格匹配背景。只按闭合四角点的覆盖率选取{ac['planned']}个新增合法P，每P仅用D04（YOLO26s T1280 Infer1280 FP32），不新增D、不重训、不根据AP选P。所有新P均在已知历史暴露集合之外，仍使用相同Test-dev图片；无外部独立图像含义。最大8小时专项上限；保守准入成本 {preflight['cost']['conservative_seconds']/3600:.2f} h；实际{ac['accepted']}/{ac['planned']}、{ac['image_evaluations']:,}图像张次；受监督GPU工作 {gpu_s/3600:.3f} h，峰温{peak}°C，stop_reason={sup.get('stop_reason')}; 无自动重试。

{table(pri)}

实际{coverage_reached}/8个重点交互达到5个背景操作目标；其余仍不足。每个背景区间来自同一200图像重采样，跨背景的汇总区间只说明共享图片不确定性，不是P总体或种子置信区间。达到5/8不是正式统计功效保证。未触及最大40P/160格上限，不再补充实验。
""")
    ud=load(out/"UAVDT_ADMISSION.json")
    doc("UAVDT_EXTERNAL_VALIDATION_CN.md",f"""
# UAVDT真实场景检查（未获评价准入）

重用已核验帧与序列元数据：train {ud['splits'][0]['images']:,}帧、{ud['splits'][0]['sequences']}序列；test {ud['splits'][1]['images']:,}帧、{ud['splits'][1]['sequences']}序列，无train/test序列交叠。实际类别：{', '.join(ud['declared_classes'])}；VisDrone native10缺{len(ud['missing_native10'])}类，generic vehicle无唯一映射；test {ud['splits'][1]['missing_illumination_frames']:,}帧缺照明/高度标签。不同ignore语义无法复用原Tiny AP。详见 UAVDT_SEVERITY_MAPPING.csv 和 UAVDT_PREDICTION_VS_OBSERVATION.csv（明确Blocked，不虚构AP）。天气/光照/高度只做可能对应的类别映射，不代换β、gain或downscale数值，也不假设夜间严重。0张GPU推理。真实自然环境泛化尚未完成。
""")
    comp=r("P_MATCHED_CONTRAST_AUDIT.csv");pc=comp[comp.metric=="tiny"];distict=pc[pc.D=="D04"].context.nunique();pint=r("P_PAIR_INTERACTION_DETAIL.csv");dc=r("D_MATCHED_COMPARISON_AUDIT.csv")
    strength=d[d.P_contexts>=5].copy();top=strength.head(8)
    doc("FINAL_RESEARCH_REPORT_CN.md",f"""
# UAV-GAP｜退化参数、交互和Gap边界最终事实报告

## 主要发现
- 在至少5个精确匹配D04背景的水平中，{top.iloc[0].leaf}与{top.iloc[1].leaf}的平均Tiny AP损失最明显，分别{top.iloc[0]["mean"]:.3f}和{top.iloc[1]["mean"]:.3f} pp；这是本次受控合成样本内的结果。
- {coverage_reached}/8个重点交互获得至少5个可用背景；组合效应不应简单相加，严重组合可受AP地板限制。
- 同背景的相邻参数比较支持一个有用的严重度尺度，但多数严重级仍样本不足。参数严重度和交互编码可改善点预测，不能当成安全PASS保证。
- RQ4只支持已有匹配增益，未关闭原10%确认P级Gap。

## 1. 研究主线
我用现有FM_P和FM_D把合成退化参数与检测器配置关联起来，并以精确匹配的单因素、四角点和分组预测解释性能边界。目的不是增加一般检测格数，而是学习哪些参数在哪些背景下造成损失、何时多因素效应叠加、不同检测器设置能否缓解。原RQ1–RQ4、10%主要门槛与3/5/7%敏感性保持不变。

## 2. 执行和数据范围
- 4000原主体：200P × 20D，完整VisDrone2019-DET Test-dev 1610图/格。旧80格验证完全保留、不重跑、不用作新模型特征或参数选择。
- 原始收据检查{inv['raw_receipts']:,}条（含历史专项、旧验证及训练后），已重用VM50完整原始SHA验收并重校本轮所需的metrics/bootstrap/config/timing。主体共享同一重采样索引内容和图像顺序；重复P、重复D不算独立背景。主模型严格只用4000格。Val548不混入正式结论。
- 新补充：{uname} {ac['accepted']}/{ac['planned']}格，{ac['image_evaluations']:,}张次，D04；实测监督{gpu_s/3600:.3f} h，峰温{peak}°C。原17臂与189格训练评价不改；0新YOLO训练。
- D04匹配分析包括200主体P+28历史专项+实际完成的{ac['accepted']}个新P；补充不构成完整20D母体。8个重点交互由精确UVL四角点决定，无AP筛选。

## 3. 参数严重程度与单因素效应
只比较同一D、同一其他叶背景、同一配方/图像身份/重采样索引。增益/损失为百分点，另存相对保留比例。曝光用Normal替换一叶，其他可选因素移除一个叶；RollingShutter固定原图尺寸组并同步变换GT。实际不同GPU/版本的AP条件比较有来源标记，时延只在同环境范围比较。
共有{len(pc):,}条Tiny AP精确单因素对照（含不同D，不是独立P样本）；D04有{distict}个不同背景词条。以下为D04**至少5个匹配背景**的低收益/损失排名，不能把合成实验推断为自然物理严重程度。

{table(top,['leaf','P_contexts','mean','median','CI_low','CI_high','coverage'])}

完整参数、全部尺寸AP/AP50/AR、相对保留量、均值/中位/标准差及CI在 FINAL_P_FACTOR_EFFECTS.csv、P_MATCHED_CONTRAST_AUDIT.csv、P_SEVERITY_RESPONSE_CURVES.csv。不同等级的上下文可能不同，所以只有 P_SEVERITY_BOUNDARIES.csv 中同背景相邻等级才可验证参数单调性；缺级保留NA。将最差实测条件或性能floor作为**经验参考**，不是全部合法配置的必然边界。

D04同背景相邻级别核验（higher − lower，pp；配对图像条件CI）。仅测试到的级差可解释，不因不同背景均值排列而判单调性：
{table(d04mono,["lower_leaf","higher_leaf","contexts","mean_high_minus_low_pp","image_CI_low","image_CI_high","observed_nonincreasing","coverage"])}

## 4. 多因素交互和支配效应
I=AB−A−B+0，D=AB−min(A,B)。仅完整四角点，其他特征保持一致。本轮{len(pint[pint.metric=='tiny']):,}个D×背景完整块；同一背景跨D不重复计为独立上下文。

{table(pri)}

负且CI不跨0支持额外协同损失；正支持亚加性但可能由AP地板饱和造成。近零不能等于没有交互，±0.5pp为描述性实用等效参考、非Gap门槛。支配候选只在有对应移除对照的因素集合内排序。完整八角点三因素如有实测才报告，缺角不推断。更多结果见 P_DOMINANT_FACTOR_BY_CONFIGURATION.csv、P_COMBINED_SEVERITY_RESULTS.csv。

## 5. 检测器参数及P×D交互
使用同checkpoint的推理尺寸、FP16、INT8引擎bundle、SAHI、后处理、TTA、CLAHE对照；不同训练分辨率或架构的权重不是单参数交换实验，明确标bundle。主200P的D配对结果覆盖{len(dc)//7:,}条同P检测器变化（7项指标各重复一行）。

{table(db.sort_values('mean_tiny_gain_pp',ascending=False).head(10),['D0','D1','contrast','mean_tiny_gain_pp','mean_AP_gain_pp','normal_tiny_gain_pp','FAIL_to_PASS','FAIL_to_FAIL','median_latency_change_ms','same_timing_n'])}

{table(pareto[pareto.accuracy_coverage_nondominated],['D','model','mean_tiny_pct','mean_AP_pct','AP_PASS10','AP_PASS7','common_same_timing_P','common_latency_ms'])}

Pareto不使用人为加权。时延只在共享同设备/cache/runtime的完整P子集分析，混合硬件的历史联合Oracle作为记录条件下描述。P×D真正的DID在同P背景中先计算D1−D0再比较退化前后，而不根据组平均臆断因果；见 FINAL_P_D_INTERACTIONS.csv。

## 6. 预测：M0/M1/M2
M0是原UVL实际有变化的叶one-hot（固定零列无信息）；M1加入实际数值、分支严重度；M2加预先确定P×P/P×D项。这些是同一叶确定性编码产生的表示差异，并非新增物理传感器信息。以原固定5折完整P分组，每外折40个测试P，回归128训练P、32校准P，差值模型未见该外折标签。分类160训练P；Tree/RF固定参数，不接触既有独立验证或新补充AP调参。Ridge与RF的回归、Tree与RF的联合/仅AP三分类如下。

{table(reg,['model','estimator','MAE_pp','RMSE_pp','interval_coverage','group_simultaneous_coverage','interval_width_pp'])}

{table(cls,['threshold','model','estimator','accuracy','balanced_accuracy','macro_f1','PASS_precision','PASS_recall','FAIL_recall','false_PASS'])}

结合Always FAIL看类别不平衡。M1/M2的点预测误差若改善不代表PASS安全性同时提高；各模型实际精确率、漏判和误放行全部保留。90%区间按校准P中20个D最大绝对残差的分位数计算，对整组覆盖更保守；还输出按D/严重度数的校准残差条件分位和风险概率（概率是经验估计，不是部署保证）。200P非纯随机，覆盖率不能保证全空间概率。M2交互特征关联模型项不等于物理因果。精确复现原五折新树各叶规则并核对所有保留OOF标签，共{len(r("MODEL_TREE_RULES.csv"))}个规则，见 MODEL_TREE_RULES.csv；包含折内训练及留出P支持度、误放行。它们不是可直接部署的全空间规则。
新增D04匹配试验的次级模型预测在首格评分完成前保存，未读新增AP；并非GPU启动前注册，也不是随机独立测试。其比较：
{table(observed,['model','estimator','P','MAE_pp','RMSE_pp','interval_coverage','interval_width_pp']) if len(observed) else "无新增可用预测比较。"}

## 7. 经验Gap范围
原10%保持主要门槛。按AP的95%图像CI下界及上界，结合记录时延100ms置信界；AP-only和历史device-joint分开。20D内至少一个PASS为Covered，全部FAIL为Gap，否则Uncertain。D04新增P仅表述单个D的判定，不外推20D或全635,904 D。

{table(gap)}

可查询每个P的实测最好D、性能包络、单D预测、group-calibrated上界/下界；GAP_BOUNDARY_BY_LEAF.csv对不同叶按参数水平汇总最佳Tiny AP分位和Gap分布（共现因素混杂）；BEST_DETECTOR_AP_ENVELOPE.csv保留被选最佳D与每次resample最大AP，但选后CI不是全空间同时推断。

## 8. 定向增强及RQ4
现有两主模型3seed的17臂均为一轮继续训练，不替代100轮正式重训。复用189格、配对图像CI，比较Normal代价和不同退化参数下的Tiny/其他尺寸收益。ALL_FIVE不是只针对某一因素，重叠叶分类不等于因果。以下Normal cost及两个未知P增益：
{table(normal,['D','strategy','P','seeds','mean_gain_pp','ci_image_low_pp','ci_image_high_pp'])}

{table(unk,['P','strategy','before_pct','after_pct','delta_pp','ci_low_pp','ci_high_pp','before_state','after_state'])}

仅在已经测过的匹配条件上形成候选增强映射。不能说每个严重程度都有效，更不能把AP提高称为10% Gap闭合。原200P训练后完整重评未完成。真正独立的自然场景仍未完成，UAVDT准入因native10和标注/标签不兼容被阻止。

## 9. 科研产物和限制
本轮不是新研究方向，全部主要数字可追溯到源收据、脚本及SHA。新增严谨匹配对比和模型表示实验可以作为方法/结果章节的事实材料；不能把条件性样本、受限检测器组合或相关性称为完整空间因果、性能保证。论文结论由研究者核验后自行撰写。48小时内完成即停止，无新增训练、无补跑原4000/60，停止继续扩张。
""")
    doc("FINAL_RESEARCH_REPORT_EN.md",f"""
# UAV-GAP — parameter-aware severity, interactions, and empirical Gap: factual evidence

**Design.** Original UVL features and constraints remain unchanged. The formal measurement base is 200 P × 20 D on all 1,610 VisDrone2019-DET Test-dev images per pair. Historical D04 records with identical recipes, weights and image-bootstrap identities supplement the matched contrasts only. {ac['accepted']} of {ac['planned']} new D04 cells were accepted; GPU supervised wall time {gpu_s/3600:.3f} h. No new detector training. Existing 60-cell and 40-cell frozen validation were not rerun or used for model selection.

**Parameter evidence.** A level is compared only with its exact absent/Normal background. The 25-leaf severity dictionary retains actual numeric parameters, distinct exposure branches, and binary or two-level factors. Contexts, rather than detector rows, count as P support. The summary below shows available D04 matched levels with at least five backgrounds; image-bootstrap CIs are conditional on tested contexts.
{table(top,['leaf','P_contexts','mean','CI_low','CI_high','coverage'])}

**Four-corner interactions.** A preselected set of eight level pairs was assessed. Additional legal configurations were chosen by completion of missing corners, never by AP; only D04 was added. No missing corner was fabricated.
{table(pri)}

**Prediction.** M0=UVL leaf indicators; M1=parameter/severity representation; M2=fixed P×P and P×D terms. Five P-grouped outer folds with inner group calibration; models did not see the original frozen validation outcomes. 90% prediction intervals were calibrated using maxima of per-P residuals across 20 D.
{table(reg,['model','estimator','MAE_pp','RMSE_pp','interval_coverage','group_simultaneous_coverage','interval_width_pp'])}

**Gap.** Primary threshold 10%; 3/5/7% sensitivity. AP-only and device-specific joint results are separated. A P-level classification refers only to the measured 20D portfolio.
{table(gap)}

**Augmentation.** Retained matched one-epoch training (17 arms, 189 trained-weight evaluations). Observed NoiseAug/HazeAug gains on two configuration holdouts do not establish confirmed 10% P-level Gap closure. UAVDT class/ignore and metadata mismatch prevented comparable detection evaluation.

**Limits.** Controlled synthetic exposures are not calibrated natural conditions; representation features encode existing leaves, not new physical information. Repeated images across P and multiple D are not independent P observations. Multi-seed formal 100-epoch training and full paired post-training evaluation remain incomplete. No additional GPU work is required for this closeout. The author should verify the factual evidence and write the paper's interpretation.
""")
    doc("FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md",f"""
# 原计划RQ1–RQ4收尾验收

| RQ | 本次明确增量 | 限制及状态 |
|---|---|---|
| RQ1 | 25叶实际严重度映射、FlamaPy原合法空间匹配、{ac['planned']}个新增P SAT准入 | 原UVL不变；真实物理标定、完整D可执行性仍部分完成 |
| RQ2 | 匹配单因素、四角点、P×D和M0/M1/M2五折组验证；实测新{ac['accepted']}P×D04 | {coverage_reached}/8重点交互达5个背景；不足等级不泛化；预测PASS仍有误放行 |
| RQ3 | 原4000格经验包络、多阈值、AP-only与时延限制分开；各叶性能边界 | 仅实测20D；新增D04不是全20D Gap；UAVDT未准入 |
| RQ4 | 17臂、189格历史定向增强按真实严重度重算配对收益，含未知P和纯Normal代价 | 正式100轮匹配、完整原P复验未完成；不宣称10%正式Gap闭合 |

结论：本阶段可支持Short Paper的受控实验、参数响应与可解释预测证据，不能升级为自然环境验证或完整博士计划完成。原主要阈值10%保留，7%仅敏感性。原17页计划SHA：{load(VM50/'PLAN_EVIDENCE.json')['plan_sha256']}。本轮0新训练；对照补充仅在新P的冻结名单执行，不追加超预算试验。
""")
    aliases={
    "FINAL_PARAMETER_SEVERITY_DICTIONARY.csv":"P_SEVERITY_DICTIONARY.csv","FINAL_P_LEVEL_COVERAGE.csv":"P_LEVEL_COVERAGE_AUDIT.csv","FINAL_P_FACTOR_EFFECTS.csv":"P_FACTOR_EFFECTS.csv","FINAL_P_INTERACTION_EFFECTS.csv":"P_PAIR_INTERACTION_EFFECTS.csv","FINAL_P_DOMINANT_FACTOR_ANALYSIS.csv":"P_DOMINANT_FACTOR_ANALYSIS.csv","FINAL_D_PARAMETER_EFFECTS.csv":"D_PARAMETER_EFFECTS.csv","FINAL_P_D_INTERACTIONS.csv":"P_D_INTERACTION_EFFECTS.csv","FINAL_AP_PREDICTION_INTERVALS.csv":"AP_PREDICTION_INTERVALS.csv","FINAL_GAP_BOUNDARIES.csv":"GAP_BOUNDARY_RESULTS.csv","FINAL_MODEL_COMPARISON.csv":"MODEL_M0_M1_M2_COMPARISON.csv","FINAL_AUGMENTATION_BENEFITS.csv":"TARGETED_AUGMENTATION_SEVERITY_RESULTS.csv","FINAL_UAVDT_VALIDATION.md":"UAVDT_EXTERNAL_VALIDATION_CN.md","FINAL_EXPERIMENT_REQUIREMENT.md":"ADDITIONAL_EXPERIMENT_REQUIREMENT.md"}
    for to,fr in aliases.items():shutil.copy2(out/fr,out/to)
    doc("README_CN.md","""# VM51参数严重度与交互最终成果

先读 FINAL_RESEARCH_REPORT_CN.md 和 FINAL_EXPERIMENT_REQUIREMENT.md，再看 index.html 的11张论文图。全部图有PNG300dpi、PDF、SVG、CSV；UAVDT图为数据准入而不是检测结果。正式100轮及外部真实验证仍未完成。不自动重试或新增实验。完整原始预测、权重、GPU日志留在原Run/本次supplemental_execution，不上传私有数据。代码与文件SHA见 FINAL_EVIDENCE_INDEX.csv、SHA256SUMS.txt。""")
    print("Final reports written",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
