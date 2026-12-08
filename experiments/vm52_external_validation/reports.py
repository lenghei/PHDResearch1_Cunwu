"""Bilingual factual final reports and exact deliverable names."""
import argparse,shutil
import pandas as pd,numpy as np
from uavdt_data import *
def main(out):
    def read(n):return pd.read_csv(out/n)
    def doc(n,s):(out/n).write_text(s.strip()+"\n",encoding="utf-8")
    def table(df,cols=None):
        if cols:df=df[cols]
        def fmt(x):
            if pd.isna(x):return "NA"
            if isinstance(x,float):return f"{x:.6f}" if abs(x)<.01 and x!=0 else f"{x:.3f}"
            return str(x).replace("|"," / ").replace("\n"," ")
        return "| "+" | ".join(df.columns)+" |\n| "+" | ".join(["---"]*len(df.columns))+" |\n"+"\n".join("| "+" | ".join(fmt(x) for x in r)+" |" for r in df.itertuples(index=False,name=None))
    recon=load(out/"VISDRONE_RECONCILIATION.json");ad=load(out/"UAVDT_DATA_ADMISSION.json");ev=load(out/"UAVDT_EVALUATION_ACCEPTANCE.json");par=load(out/"OFFICIAL_EVALUATOR_PARITY.json");spec=load(out/"FROZEN_UAVDT_PROTOCOL.json");norm=load(out/"NORMALIZED_SIZE_THRESHOLDS.json");s=ev["gpu_supervisor"]
    u=read("UAVDT_CONDITION_PERFORMANCE.csv");primary=u[u.group.isin(["overall","weather","altitude"])];views=u[u.group=="camera_view"];sz=u[u.group=="object_size"];attrs=u[u.group.isin(["occlusion","out_of_view"])]
    tr=read("UAVDT_VISDRONE_TRANSFER_ANALYSIS.csv");t=tr[tr.real_group!="external_nuisance"]
    q=read("UAVDT_IMAGE_QUALITY_FEATURES.csv");qs=q.groupby(["sequence","weather","altitude"],as_index=False).agg(luminance=("luminance_mean","mean"),contrast=("contrast_std","mean"),sharpness=("sharpness_laplacian_variance","mean"),noise_proxy=("highfrequency_residual_MAD","mean"),dark_channel=("dark_channel_mean","mean"))
    qgroup=qs.groupby("weather",as_index=False).agg(sequences=("sequence","nunique"),mean_luminance=("luminance","mean"),mean_contrast=("contrast","mean"),mean_sharpness=("sharpness","mean"),mean_noise_proxy=("noise_proxy","mean"),mean_dark_channel=("dark_channel","mean"));save(qgroup,out/"UAVDT_QUALITY_WEATHER_SUMMARY.csv")
    conf=read("UAVDT_CONDITION_CONFOUNDING.csv")
    fog=t[t.real_condition=="fog"].iloc[0]; night=t[t.real_condition=="night"].iloc[0]; high=t[t.real_condition=="high alt"].iloc[0]
    fm=conf[conf.condition=="fog / medium alt"].iloc[0]; dm=conf[conf.condition=="daylight / medium alt"].iloc[0]
    fh=conf[conf.condition=="fog / high alt"].iloc[0]
    q1=sz[sz.condition=="Q1"].iloc[0]; q4=sz[sz.condition=="Q4"].iloc[0]
    interpretation=f"""- 雾组比日光组低 {abs(fog.AP70_difference_pp):.2f} pp，但差值区间 [{fog.CI_low:.2f}, {fog.CI_high:.2f}] 跨过0（雾仅{int(fog.N_seq_condition)}个序列）。中高度雾组 AP {fm.AP70_pct:.2f}%、日光组 {dm.AP70_pct:.2f}%；高高度雾组{int(fh.sequence_count)}序列、{int(fh.GT):,}个GT、AP {fh.AP70_pct:.2f}%。整体雾组结果受高度及目标密度混杂，不是雾的因果效应。
- 夜间比日光高 {night.AP70_difference_pp:.2f} pp，差值区间 [{night.CI_low:.2f}, {night.CI_high:.2f}] 跨0；夜间目标归一化面积中位数为日光的 {night.median_box_area_condition/night.median_box_area_reference:.2f} 倍，不能把合成LowLight直接等同真实夜间。
- 高高度比低高度低 {abs(high.AP70_difference_pp):.2f} pp，差值区间 [{high.CI_low:.2f}, {high.CI_high:.2f}]；高高度目标面积中位数约为低高度的 {100*high.median_box_area_condition/high.median_box_area_reference:.1f}%，但仅{int(high.N_seq_condition)}个高高度序列。归一化Q1至Q4的补充AP70分别为 {q1.AP70_pct:.3f}% 和 {q4.AP70_pct:.3f}%，支持尺度关联，不证明固定downscale因果效应。"""
    qnames=["group","condition","sequence_count","images","GT","AP70_pct","AP70_CI_low","AP70_CI_high","recall70_pct","FP_per_image","evidence_strength"]
    dic=read("FINAL_FACTOR_SEVERITY.csv");eff=read("FINAL_FACTOR_AP_EFFECTS.csv");e=eff[(eff.D=="D04")&(eff.metric=="tiny")];supported=e[e.P_contexts>=5].sort_values("mean")
    severe=e[e.leaf.isin(["Motion_k21","Haze_dense","Underexposed_strong","JPEG_q25","Downscale_x2","Gauss_s30","Defocus_r6","Overexposed_strong","Shot_high"])].sort_values("mean")
    pri=read("FINAL_PRIORITY_INTERACTION_UPDATE.csv");gap=read("FINAL_PASS_FAIL_UNCERTAIN_RESULTS.csv").pivot(index=["threshold","oracle"],columns="state",values="size").fillna(0).reset_index()
    model=read("FINAL_M0_M1_M2_COMPARISON.csv");rf=model[(model.estimator=="RF")&(model.target=="Tiny_AP")].copy();cls=model[(model.cohort=="PRIMARY_4000_GROUP_CV")&(model.target=="JOINT")&(model.threshold.isin([7,10]))&(model.estimator.isin(["RF","Always_FAIL"]))].copy()
    for k in ["accuracy","balanced_accuracy","macro_f1","PASS_precision","PASS_recall","FAIL_recall"]:cls[k]*=100
    d=read("FINAL_D_CONFIGURATION_BENEFITS.csv");d=d[(d.oracle=="AP")&(d.threshold==7)].sort_values("mean_tiny_gain_pp",ascending=False).head(8)
    aug=read("FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv");normal=aug[(aug.leaf=="Normal")&(aug.area.isin(["tiny","all"]))]
    unknown=read("FINAL_INDEPENDENT_AUGMENTATION_EVIDENCE.csv");unknown=unknown[(unknown.area=="tiny")&(unknown.threshold==10)]
    p=read("FINAL_P_DOMINANT_FACTOR_RESULTS.csv");mh=p[(p.D=="D04")&(p.A=="Haze_dense")&(p.B=="Motion_k21")];floor_count=int((mh.APAB_pct==0).sum())
    m2=rf[(rf.model=="M2")&(rf.cohort=="CUMULATIVE_40")].iloc[0];m0=rf[(rf.model=="M0")&(rf.cohort=="CUMULATIVE_40")].iloc[0]
    doc("FINAL_EVIDENCE_INVENTORY_CN.md",f"""
# 证据清单及数据划分验收
- VisDrone Val548仅为开发及归一化面积阈值来源，不混入Test-dev性能。
- Test-dev主实验：{recon['primary_P']}P×{recon['primary_D']}D={recon['primary_pairs']}格，每格1610图。原60格、40格主双D配置未知验证保留，非独立图像。
- VM51：累计40P×D04（30+10），另28历史同协议D04专项P；使用V2修订表，通过源表与SHA核对。不能推广至20D。
- 17臂实际1轮继续训练，189训练后格；5额外基线不重复计权。
- UAVDT：原官方DET 20测试序列、{ad['official_test_images']:,}张、原GT/ignore；排除{ad['excluded_non_DET_test_images']:,}张SOT图。不同数据集指标、类别和置信抽样单位不能混用。
- FINAL_EVIDENCE_INVENTORY.csv记录真实源码、原数据及封存表SHA和时间。
""")
    doc("UAVDT_CLASS_MAPPING.md",f"""
# Shared vehicle protocol
Official source: [UAVDT benchmark](https://sites.google.com/view/grli-uavdt/) and [Du et al., ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf).
Toolkit SHA256: {ad['source_toolkit_sha256']}.
Original DET gt_whole categories 1 car, 2 truck, 3 bus. Collapse these three into a shared vehicle category. D04 retains all native10 predictions through the original class-aware multi-label NMS, then selects car/truck/bus (zero-based indices {spec['shared_vehicle_native_indices']}); exclude van (no documented equivalence), other classes and SOT.

Primary metric: VOC all-points AP at IoU 0.70 (actual evalRes.m default), original frame-specific strict containment ignore rule. Python equivalent verified against the archived official FRCNN full PR curve: {par['absolute_difference_pp']:.6f} pp AP discrepancy, full PR arrays identical. Not official server score, not native10 Tiny AP or COCO AP50:95.
Object-size, occlusion and out-of-view supplemental strata use non-target GT neutral matching at .70 with official global ignore. Official object-attribute code indexes the category column for all attributes and has inconsistent ignore labels; we do not label supplemental scores as official attribute scores. COCO AP50:95 not claimed.
""")
    doc("UAVDT_EXTERNAL_VALIDATION_CN.md",f"""
# UAVDT：真实场景外部评价

## 数据和协议
本地Dataset Ninja转换副本与原作者DET/MOT工具包同时存在；使用后者原始GT和ignore。官方测试20序列、{ad['official_test_images']:,}帧、{ad['official_gt_boxes']:,}车辆GT、{ad['official_ignore_rectangles']:,}帧级ignore行（18序列）。全部目标ID及类别匹配本地JSON，{ad['exact_export_boxes_frames']:,}帧坐标完全吻合；5帧差异以原始官方GT为准。train/test序列无交叠；排除50个SOT测试序列。本地数据已具备，无新大数据下载。
来源：[UAVDT官网](https://sites.google.com/view/grli-uavdt/)；[ECCV论文](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf)。Toolkit SHA {ad['source_toolkit_sha256']}。

D04 YOLO26s T1280/I1280原checkpoint SHA {spec['checkpoint_sha256']}，FP32、batch1、conf0.001、NMS IoU0.7、max_det3000，原square及multi-label NMS；无微调。共享vehicle=car/truck/bus，排除van与其他类。
官方DET真实代码采用 IoU .70 VOC全点AP、帧级严格包含ignore。Python等价实现已核对存档FRCNN全部PR数组及AP，误差{par['absolute_difference_pp']:.6f} pp。不是官方服务器得分或VisDrone AP50:95，不计算不兼容的COCO数值。
实际GPU为 {spec['host_admission']['name']}，{spec['host_admission']['total_MiB']} MiB（附件预期5080，本机没有），监督{s['worker_wall_seconds']/60:.2f}分钟、峰值{s['peak_temp_C']}°C，{ev['images']:,}帧全部完成。

## 天气与高度
{table(primary,qnames)}

序列cluster bootstrap 200次（≥2序列且有GT）。2个high altitude、3个fog序列不构成大样本。FP/image对应冻结低conf的全部车辆预测，不等于部署阈值表现。
## 视角、尺寸与对象属性
{table(views,qnames)}

front/side序列标签允许共存。原每帧附带标签与官方序列属性一致，不能识别帧级视角变动，故仅做重叠序列组。
以VisDrone Val548的{norm['objects']}个有效car/truck/bus GT归一化面积的25/50/75分位 {norm['quartiles']} 冻结Q1–Q4，非VisDrone Tiny/Small直接映射。
{table(sz,qnames)}

{table(attrs,['group','condition','sequence_count','GT','AP70_pct','AP70_CI_low','AP70_CI_high','recall70_pct','evidence_strength'])}

对象属性为补充评价，非目标GT匹配neutral且保留官方全局ignore。原属性MATLAB代码对所有属性取类别列且ignore符号不一致，未声称官方对象分组得分。
## 图像质量与迁移一致性
{table(qgroup)}

天气按序列等权汇总图像代理描述。Laplacian、局部高频残差和dark-channel受纹理/曝光影响，不是精确物理参数。天气×高度及逐序列面积/密度/视角见 UAVDT_CONDITION_CONFOUNDING.csv，少序列不做无依据多变量因果解释。
{table(t,['real_condition','reference','related_VD_factor','AP70_difference_pp','CI_low','CI_high','N_seq_condition','N_seq_reference','median_box_area_condition','median_box_area_reference','direction'])}

{interpretation}

Fog→Haze、Night→LowLight/欠曝、High altitude→目标尺度是定性映射。没有验证真实图像到FM_P数值映射，不把人工参数输入M2，不进行UAVDT数值AP预测。真实外部车辆检测评价完成，定性迁移仅为观察性证据。
""")
    doc("UAVDT_EXTERNAL_VALIDATION_EN.md",f"""
# UAVDT real-world external evaluation

Full official labeled DET test: {ad['official_test_images']:,} frames, 20 sequences, {ad['official_gt_boxes']:,} vehicle GT boxes. Retained original toolkit GT/ignore; exclude 50 SOT sequences. All target identities/categories matched local export; original GT resolves five coordinate differences. D04 YOLO26s checkpoint {spec['checkpoint_sha256']}, FP32 I1280, native10 NMS, collapsed car/truck/bus only; no target-domain training or tuning.

Official-equivalent VOC AP@IoU .70 and strict ignore containment; Python port reproduced archived official FRCNN full PR exactly. Sequence-level cluster bootstrap 200 draws where supported; limited sequence groups.
{table(primary,qnames)}

Normalized quartiles are frozen from VisDrone Val vehicle size, not native Tiny bins. Supplementary object strata use explicit non-target neutral scoring; COCO AP is not claimed.
{table(t,['real_condition','reference','related_VD_factor','AP70_difference_pp','CI_low','CI_high','N_seq_condition','N_seq_reference','direction'])}

The crosswalk is qualitative; no numeric FM_P or M2 transfer. Weather, altitude, view and size co-vary. Actual hardware {spec['host_admission']['name']}, {s['worker_wall_seconds']/60:.2f} supervised minutes, peak {s['peak_temp_C']} C.
Sources: [UAVDT official](https://sites.google.com/view/grli-uavdt/), [ECCV paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf).
""")
    doc("FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md",f"""
# 原RQ1–RQ4最终验收
| RQ | 已支持证据 | 限制及状态 |
|---|---|---|
| RQ1 | 原双UVL、25/34叶、5/4跨树约束、46,368 P及635,904 D逻辑数、真实参数与可复现生成 | 部分支持；未测全部D，无物理标定 |
| RQ2 | 原200×20、D04 40P匹配补充、严格P×P/P×D、5/8优先交互达≥5背景 | 部分支持；3交互仍不足 |
| RQ3 | 原Oracle多门槛、组留出和冻结预测；UAVDT全20序列真实车辆检测 | 部分支持；区间覆盖不足，PASS误放行，外域无数值预测映射 |
| RQ4 | 17臂、189格、两未知P增强真实收益和候选规则 | 部分支持；1轮继续训练非100轮重训，无10%确认P级闭合 |
本轮新增仅UAVDT完整外部车辆检测，不新增合成P、D或YOLO训练。可用于Short Paper阶段性实证。
""")
    doc("FINAL_RESEARCH_REPORT_CN.md",f"""
# UAV-GAP｜参数严重程度、交互学习及真实UAVDT验证

## 核心事实
1. 原200P×20D={recon['primary_pairs']:,}格VisDrone Test-dev；40P补充仅D04。匹配背景不少于5的等级中，{supported.iloc[0].leaf}、{supported.iloc[1].leaf}的Tiny AP损失最明显。
2. Motion k21 × Haze dense在D04三个匹配背景中，{floor_count}/{len(mh)}组合Tiny AP为0；正DID为性能floor等现象，而非物理补偿。8个重点交互中5个达≥5背景。
3. M2累计40P冻结点预测MAE {m2.MAE_pp:.3f} pp低于M0 {m0.MAE_pp:.3f} pp，但90%区间覆盖{100*m2.interval_coverage:.1f}%低于M0 {100*m0.interval_coverage:.1f}%，不能说全面优越。
4. 真实UAVDT官方DET全确认：20序列16,592帧。D04共享vehicle AP@0.70 = {ev['AP70_pct']:.3f}%（95%序列cluster CI {ev['AP70_CI'][0]:.3f}–{ev['AP70_CI'][1]:.3f}%）。不存在直接M2外部数值AP迁移的证据。

## 1. 严重度和交互
{table(severe,['leaf','ordinal','P_contexts','mean','median','sd','CI_low','CI_high','coverage'])}

原25叶、5约束不变；实际k、sigma、q、beta、曝光分支和其他UVL数值在FINAL_FACTOR_SEVERITY。FM_D为34叶、4跨树约束。逻辑覆盖的严格/亮度/原计划近似规则分别为1/3/18个P，并非实测覆盖，详见FINAL_STATIC_LOGICAL_COUNTS.csv。D04累计268P（原200+历史28+40），其他D仅原200。七项总体/分尺寸指标、同背景相邻级、完整匹配CI均保存。背景差异使严重度均值不宜直接连为物理剂量曲线。
I=AP_AB−AP_A−AP_B+AP_0，D=AP_AB−min(AP_A,AP_B)，以原脚本和完整原结果逐项验证。
{table(pri,['pair','after_contexts','mean','CI_low','CI_high','coverage'])}

## 2. D配置收益
{table(d,['D0','D1','contrast','mean_tiny_gain_pp','mean_AP_gain_pp','normal_tiny_gain_pp','FAIL_to_PASS','PASS_retained','PASS_retention','median_latency_change_ms','same_timing_n'])}

同checkpoint的推理尺寸/策略/精度对照与架构、权重、训练尺寸bundle分开，时延仅同设备/cache/runtime比较。无新D。
## 3. 预测和经验Gap
{table(rf,['cohort','model','MAE_pp','RMSE_pp','interval_coverage','interval_width_pp'])}

FIRST30与FOLLOWUP10均为结果评价而非校准集。冻结模型以原4000的160P拟合、40P校准，首30在GPU启动后首个评分前冻结，后10在GPU启动前冻结。本轮无重新拟合、选参或调区间。目的性P、同图像限制。
{table(cls,['threshold','model','estimator','accuracy','balanced_accuracy','macro_f1','PASS_precision','PASS_recall','FAIL_recall','false_PASS'])}

Always FAIL对照说明类别不平衡。原10%主门槛及3/5/7敏感性，UNCERTAIN单独保留：
{table(gap)}

仅原20D范围P级Gap；40个D04新P不能推广全20D或全635,904D。

## 4. RQ4定向增强
{table(unknown,['P','strategy','before_pct','after_pct','delta_pp','ci_low_pp','ci_high_pp','before_state','after_state'])}

Normal干净图的匹配变化（pp）：
{table(normal,["D","strategy","area","P","seeds","mean_gain_pp","ci_image_low_pp","ci_image_high_pp"])}

原17臂、189格训练后评价，Normal代价、各尺寸、等级及seed证据保持。候选增强需实测支持，ALL_FIVE不等于逐因素因果。无10%确认P级Gap闭合，正式100轮及全P重评未完成。
## 5. UAVDT真实场景
全官方测试、原GT/ignore与官方IoU .70 VOC AP等价实现。原FRCNN全PR精确复现；D04共享vehicle car/truck/bus，非COCO/VisDrone Tiny。实际RTX4060监督{s['worker_wall_seconds']/60:.2f}分钟，峰温{s['peak_temp_C']}°C。
{table(primary,qnames)}

{table(t,['real_condition','reference','AP70_difference_pp','CI_low','CI_high','N_seq_condition','N_seq_reference','median_box_area_condition','median_box_area_reference','direction'])}

{interpretation}

真实天气/高度/视角和面积共变。新的外部检测已完成；只能做定性方向核对，不能将真实fog指定为固定beta或宣称M2直接预测UAVDT AP。尺寸、质量、遮挡及真实数据评价详细见UAVDT_EXTERNAL_VALIDATION_CN.md。
## 6. 科研边界
支持参数严重度建模、受控交互、经验Gap预测及证据指导重配置，并新增真实UAV条件下检测验证。有限样本/目的性选择/混杂/false PASS和正式RQ4均保留。不重复旧实验、不新增训练或合成P；研究者自行核对和撰写论文解释。
""")
    doc("FINAL_RESEARCH_REPORT_EN.md",f"""
# UAV-GAP — final factual evidence
Original 200 P × 20 D Test-dev campaign retained, cumulative 40 P D04-only matched-corner supplements. No new synthetic or YOLO training work.
**Severity:** actual UVL values and exact matched backgrounds, 95% paired-image CIs:
{table(supported.head(8),['leaf','P_contexts','mean','CI_low','CI_high','coverage'])}
**Interactions:** complete four-corner DID in pp; 5/8 priority pairs have ≥5 contexts. Three D04 Motion k21 × Haze dense backgrounds produced zero combined Tiny AP, a performance floor, not compensation.
{table(pri,['pair','after_contexts','mean','CI_low','CI_high','coverage'])}
**Prediction:** point error and interval calibration separate. Neither FIRST30 nor FOLLOWUP10 outcomes calibrate the frozen models.
{table(rf,['cohort','model','MAE_pp','RMSE_pp','interval_coverage','interval_width_pp'])}
**External:** full official UAVDT DET, 20 sequences / 16,592 frames, shared car/truck/bus vehicle, original D04 FP32 I1280. Original GT and ignore; toolkit VOC AP@.70 Python equivalent reproduced archived FRCNN PR exactly. Sequence-cluster intervals, few sequences and confounding limit generalization.
{table(primary,qnames)}
{table(t,['real_condition','reference','AP70_difference_pp','CI_low','CI_high','direction'])}
Qualitative cross-domain consistency only; no validated numerical FM_P mapping or external M2 prediction. RQ4 retained matched one-epoch continuation, not formal 100-epoch completion or confirmed 10% P-level Gap closure. The primary threshold remains 10%, 3/5/7 sensitivities. The contribution is parameter-aware severity, interaction-based empirical Gap reasoning and evidence-guided detector reconfiguration with external detection evidence and explicit limitations.
""")
    for alias,source in {"FINAL_PARAMETER_SEVERITY_RESULTS.csv":"FINAL_FACTOR_AP_EFFECTS.csv","FINAL_P_PAIR_INTERACTION_RESULTS.csv":"FINAL_P_PAIR_INTERACTIONS.csv","FINAL_P_D_INTERACTION_RESULTS.csv":"FINAL_P_D_INTERACTIONS.csv","FINAL_AP_INTERVAL_CALIBRATION.csv":"FINAL_PREDICTION_INTERVAL_CALIBRATION.csv","FINAL_RQ4_AUGMENTATION_RESULTS.csv":"FINAL_AUGMENTATION_SEVERITY_EFFECTS.csv","FINAL_UAVDT_CONDITION_RESULTS.csv":"UAVDT_CONDITION_PERFORMANCE.csv","FINAL_UAVDT_EXTERNAL_VALIDATION.md":"UAVDT_EXTERNAL_VALIDATION_CN.md"}.items():shutil.copy2(out/source,out/alias)
    doc("README_CN.md","""# VM52最终科研证据
先读 FINAL_RESEARCH_REPORT_CN.md、UAVDT_EXTERNAL_VALIDATION_CN.md 和 index.html。原VM51 40P修订与4000/60格保留，新增仅UAVDT官方DET D04外部评价。10张图均提供PNG300dpi/PDF/SVG/CSV；原始预测、图像、标注和权重留在本地。SHA256及最终证据索引可核验；无新训练或合成P。""")
    print("Bilingual reports complete",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
