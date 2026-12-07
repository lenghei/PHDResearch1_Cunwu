"""Create the final factual closeout, numeric provenance index and bilingual meeting evidence."""
import argparse, json, shutil, re, html
from pathlib import Path
import pandas as pd
from raw_audit import ROOT,RUN,BASE,CLOSE,read,write,sha,load
U10=RUN/"uav_10_final_validation/final_analysis_20261207"
FROZEN=RUN/"uav_10_final_validation/frozen_20261207_v3"
U8=RUN/"uav_08_failure_prediction/final_prediction_20261206"
HERE=Path(__file__).resolve().parent
def main(out):
    def csv(n):return pd.read_csv(out/n)
    def j(n):return load(out/n)
    def doc(n,s):(out/n).write_text(s.strip()+"\n",encoding="utf-8")
    def table(df,fields=None,decimals=3):
        x=df[fields].copy() if fields else df.copy()
        def fmt(v):
            if pd.isna(v):return "NA"
            if isinstance(v,float):return f"{v:.{decimals}f}"
            return str(v).replace("|"," / ").replace("\n"," ")
        return "| "+" | ".join(x.columns)+" |\n| "+" | ".join(["---"]*len(x.columns))+" |\n"+"\n".join("| "+" | ".join(fmt(v) for v in row)+" |" for row in x.itertuples(index=False,name=None))
    m=csv("MODEL_COUNTS.csv");d=csv("FINAL_MODEL_AUDIT.csv");raw=j("RAW_RECEIPT_VERIFICATION.json");hist=j("HISTORICAL_ACCEPTANCE.json");bind=j("MATRIX_METRIC_BINDING.json");tr=j("RQ4_ACCEPTANCE.json");refs=j("PLAN_EVIDENCE.json");ud=j("UAVDT_ADMISSION.json")
    g=csv("FINAL_GAP_COUNT.csv");o=csv("FINAL_ORACLE_AUDIT.csv");s=csv("STATIC_EMPIRICAL_RELATION.csv");v=csv("FINAL_PREDICTION_AUDIT.csv");pm=csv("PREDICTION_METRICS.csv");c=csv("THRESHOLD_CONFUSIONS_SUMMARY.csv")
    full=csv("FULL20D_GAP_VALIDATION.csv");tp=csv("RQ4_GAP_PORTFOLIO_COUNTS.csv");training=csv("FINAL_TRAINING_AUDIT.csv");unknown=pd.read_csv(U10/"FINAL_UNKNOWN_P_AUGMENTATION.csv")
    ua=unknown.query("area=='tiny' and threshold in [5,7,10]");baseg=g.query("scope=='BASE200P_20D'");uniform=g.query("scope=='BASE_UNIFORM100P_20D' and oracle=='JOINT'");pred=v.query("mode=='binary' and threshold in [7,10] and method in ['Always_FAIL','Static_Coverage','M4_Tree','M4_RF','M5_Tree','M5_RF']").copy()
    fields=["accuracy","balanced_accuracy","macro_f1","PASS_precision","PASS_recall","FAIL_recall"]
    for f in fields:pred[f]=pred[f]*100
    cv=pred[["threshold","method","n",*fields,"actual_FAIL_pred_PASS"]]
    cc=c.query("cohort=='combined_available' and actual_scope=='device_joint'").copy();cc["accuracy"]*=100;cc["PASS_precision"]*=100
    pmet=pm.query("cohort=='combined_available'").iloc[0]
    focus=load(FROZEN/"UAV08_FOCUS_AND_FREEZE_AUDIT.json");doc("FOCUS_FREEZE_AUDIT.json",json.dumps(focus,indent=2))
    # Read exact original constraints and distinguish plausible mechanisms from exclusions.
    src=ROOT/"main/experiments/uav_02_fmp/fm_p.uvl"
    predicates=[l.strip() for l in src.read_text(encoding="utf-8-sig").split("constraints",1)[1].splitlines() if l.strip()]
    explanation=[
    ("Low light increases the relative importance of photon statistics; synthetic model requires a shot noise branch. Real systems can denoise.","MODEL_ASSUMPTION_NOT_PHYSICAL_NECESSITY","EMVA 1288","https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf"),
    ("Rain and strong illumination can coexist; exclusion limits this experiment's space.","HEURISTIC_EXCLUSION_UNVALIDATED","Hendrycks & Dietterich 2019 (synthetic corruption context only)","https://arxiv.org/abs/1903.12261"),
    ("Dense haze and strong overexposure are physically possible together; exclusion is a modeling simplification.","HEURISTIC_EXCLUSION_UNVALIDATED","UAVDT scene labels (context, not proof)","https://sites.google.com/view/grli-uavdt/"),
    ("Sequential row exposure under relative motion distorts geometry. Blur and shutter distortion are not logically inseparable in real cameras.","MODEL_ASSUMPTION_NOT_PHYSICAL_NECESSITY","Meingast et al. rolling shutter","https://arxiv.org/abs/cs/0503076"),
    ("High relative shot noise is plausible under low photon count; categorical gain and bias are not photon calibration.","MODEL_ASSUMPTION_NOT_PHYSICAL_NECESSITY","EMVA 1288","https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf")]
    assert len(predicates)==len(explanation)==5
    write(out/"FMP_CONSTRAINT_AUDIT.csv",[dict(predicate=p,physical_rationale=e[0],status=e[1],context_reference=e[2],url=e[3],source_sha256=sha(src),citation_scope="Reference provides mechanism/context only; author physical validation and citation review outstanding") for p,e in zip(predicates,explanation)])
    missing_gf=int((d.GFLOPs_2xMAC=="Unavailable").sum());unique_ck=d.checkpoint_sha256.nunique();remote_init=int((training.effective_init_verification!="VERIFIED_BYTES").sum())
    status=[
        dict(RQ="RQ1",status="PARTIAL",complete="Original UVL parse/count/no dead features; 25 P leaves and 5 constraints; 34 D leaves and 4 constraints; 46368 P, 635904 D, 844 training projections; all 46368 P single-fixture generation validation; 20 measured D",partial=f"Physical exclusions/real camera calibration; only {unique_ck} checkpoint weights among 20 D, not 8–12; {missing_gf} exact-setting GFLOPs unavailable; native INT8 allocator memory unmeasured; not all legal D tested",evidence="MODEL_COUNTS.csv; FMP_FEATURE_GENERATOR_AUDIT.csv; FINAL_MODEL_AUDIT.csv; FMP_CONSTRAINT_AUDIT.csv"),
        dict(RQ="RQ2",status="PARTIAL",complete="4000/4000 measured and raw SHA-bound; five-fold full-P OOF; 12 frozen tree rules recounted; 80 holdout evaluation cells (76 prediction, 4 augmentation), primary 40 dual-D; baseline and feature ablations",partial="Rare PASS class, unsafe false-PASS, only configuration holdout not new image population; rule regions predicted not measured; no reliable deployment controller",evidence="FINAL_PREDICTION_AUDIT.csv; FINAL_FAILURE_RULES.csv; PREDICTION_METRICS.csv; FINAL_PREDICTION_ERRORS.csv"),
        dict(RQ="RQ3",status="PARTIAL",complete="200 measured P × 20 D; separate AP-only and device-joint counts; 1/3/18 static assumptions; 4D pruning; 2 held-out full20 cases",partial="No conclusion for all 635904 D; static proxy imperfect; device timing not homogeneous; independent natural data blocked; new P only same Test-dev images",evidence="FINAL_GAP_COUNT.csv; STATIC_EMPIRICAL_RELATION.csv; FULL20D_GAP_VALIDATION.csv"),
        dict(RQ="RQ4",status="PARTIAL",complete="17 matched 1-epoch 1280 continuation arms with six model-seed pairs + five YOLOv8 ablations; 189 trained cells; 2 unknown-P gains; recorded parameter exclusion; fixed-threshold transitions",partial=f"Not matched formal 100-epoch re-training; 10 main P plus limited diagnostics, not 200 P re-evaluation; seeds confounded by hardware/software; {remote_init} effective initialization files receipt-only; no confirmed 10% P-gap closure",evidence="FINAL_TRAINING_AUDIT.csv; FINAL_GAP_TRANSITIONS.csv; RQ4_GAP_PORTFOLIO_COUNTS.csv; FINAL_UNKNOWN_P_AUGMENTATION.csv"),
        dict(RQ="UAVDT",status="BLOCKED",complete="Local images, annotation frames, metadata and license inventory; split sequence separation",partial="Native10 category and ignore incompatible, missing condition tags; no GPU inference",evidence="UAVDT_ADMISSION.json; UAVDT_CONDITION_INVENTORY.csv"),
        dict(RQ="References",status="PARTIAL",complete=f"{refs['resolved']}/16 identifiers resolve; 16 local PDFs title checked; 16 draft notes four fields",partial="Author personal reading not independently verified; additional physical references are context, not proofs",evidence="FINAL_REFERENCE_AUDIT.csv; PLAN_EVIDENCE.json")]
    write(out/"FINAL_RQ1_RQ4_STATUS.csv",status)
    doc("RQ1_MODEL_AUDIT_CN.md",f"""
# RQ1｜变异性模型最终验收

原研究计划第4–9页；原UVL未修改。FlamaPy重新解析、BDD计数、SAT死特征检查。

{table(m,['model','features','leaf_count','cross_tree_constraints','valid_configurations','dead_features','training_projection'])}

- FM_P：46,368个配置曾在同一带标注合成夹具上全部通过生成/几何检查；25叶的函数、UVL数值参数、工程绑定、像素顺序与按图/特征种子见 FMP_FEATURE_GENERATOR_AUDIT.csv。不是逐个真实环境验证。RollingShutter同步变换GT/ignore，原图面积尺寸口径保留。
- FM_D：20个实测D均实际运行，覆盖{unique_ck}个独立checkpoint；不能声称635,904个合法D都可在本机运行。原计划8–12个checkpoint目标未完全满足。INT8确有结果，不把PyTorch allocator数据写成TensorRT原生显存。{missing_gf}个D的同设置GFLOPs没有直接可核验记录，标Unavailable。
- 参数、GFLOPs、显存、时延见 FINAL_MODEL_AUDIT.csv；时延来自同RTX4060的新2P完整20D，不把历史跨GPU时延合并为硬件独立属性。GFLOPs来自已有Val548源测量或显式描述的估计/Unavailable。
- 8.4.33原始源码与8.4.61/8.4.210源码对照见 AUGMENTATION_SOURCE_COMPARISON.csv。所核对HSV、Blur/MedianBlur等默认设置一致，hsv_v=0.4、scale=0.5、shear=0、perspective=0；JPEG/亮度对比/Gamma默认p=0，不等于历史实际执行日志。5项新增增强范围与实际事件见 TARGETED_AUGMENTATION_RECIPES.csv、AUGMENTATION_PARAMETER_AUDIT.csv。
- 1/3/18静态覆盖分别是严格恒等、亮度近似、原计划弱代理；不能说18个由默认流水线精确产生，更不能把46,350静态Gap当实测Gap。
- 跨树约束保留原始五条。低光/ShotNoise、RollingShutter/MotionBlur、Shot_high/低曝光是建模近似；雨与过曝、浓雾与强过曝排除是启发式约束，物理上并不必然互斥。具体谓词、参考链接和局限见 FMP_CONSTRAINT_AUDIT.csv。物理依据未达到真实标定/排他性证明。

验收：逻辑模型和已测执行技术证据完备；全空间可运行性、物理约束及资源指标仍部分完成。
""")
    doc("RQ2_FINAL_AUDIT_CN.md",f"""
# RQ2｜失效预测最终验收

4000格全部绑定1610张Test-dev、原图尺寸、ignore、COCO native10、自身200次图像重采样；同一P的20格不跨5折，200 P每折40 P。原冻结模型未重训。480,000条保存OOF记录的624个混淆矩阵元素重新计数全部一致；60格实测预测栏与冻结预测文件逐格绑定。二分类比较排除UNCERTAIN；三分类完整结果见 FINAL_PREDICTION_AUDIT.csv。下表数值为百分数，NA不是零。

{table(cv)}

主要门槛10%；7%是作者在UAV-08选择的focus而非修改原主要门槛；3、5、7敏感性均保留。10%已知二分类只有3个PASS，Always FAIL接近100%准确率；不能以Accuracy单独宣称模型有效。7% P+D树和RF均能提高Balanced Accuracy，但PASS Precision仍不足；添加静态特征不保证收益。

## 新配置冻结预测（旧16 + 新24，D04/D19）
{table(pm.query("cohort in ['UAV08_original','UAV10_new','combined_available']"),['cohort','n','P','MAE_pp','RMSE_pp','max_error_pp','band_accuracy','interval_coverage','near1_correct'])}

{table(cc,['threshold','n','accuracy','actual_PASS','predicted_PASS','actual_FAIL_pred_PASS','PASS_precision'])}

合并40格是20个已知历史记录中未出现的P，共用已暴露Test-dev图像；不是独立图像验证或全空间准确率。90%目标预测区间实际覆盖{round(pmet.interval_coverage*100,1)}%，分组校准的目标不能当作保证；性能等级正确{int(round(pmet.band_accuracy*pmet.n))}/{int(pmet.n)}。回归误差、低于0.1/1%的识别、错误P/D与规则分别保存在 NEAR_ZERO_PREDICTION.csv、FINAL_PREDICTION_ERRORS.csv。7%安全错误：6个实际FAIL被预测PASS，另2个预测PASS实际UNCERTAIN。应弃权或实测，不直接放行。

## 可解释约束
12条冻结树叶规则由UVL谓词/精确特征计数辅助变量重构；逐规则逐20D的240个BDD计数与原表一致。衍生模型仅代表固定20D子空间，不覆盖全部FM_D。训练支持/真实标签分布、共同40格留出支持与规则适用范围见 FINAL_FAILURE_RULES.csv。固定全训练树的叶规则不能被冒充为每折独立训练的规则性能。无留出支持标Unavailable。

验收：已完成测量与冻结配置验证，尚不能宣称可靠未知环境选择或物理因果解释。
""")
    doc("RQ3_FINAL_AUDIT_CN.md",f"""
# RQ3｜Static Gap与Empirical Gap

固定Tiny AP50:95 图像95% CI：上界低于阈值FAIL、下界达到阈值PASS、其余UNCERTAIN。联合Oracle额外要求缓存时延CI上界≤100 ms；下界>100 ms亦FAIL，其余UNCERTAIN。历史不同GPU/缓存实现的联合结果仅为已记录设备条件下的描述；AP-only为可区分的结果。

{table(baseg,['threshold','oracle','P','D','COVERED','GAP','UNCERTAIN'])}

P级只在20个实际测D内定义：至少1 PASS为COVERED、全部FAIL为GAP，其余UNCERTAIN。不是整个635,904合法D空间。
原100个均匀合法P子样本：
{table(uniform,['threshold','P','COVERED','GAP','UNCERTAIN'])}

200P混有有目的样本、覆盖和边界，不能把比例推广46,368。均匀子样本也仅估计固定实测20D的条件范围，不是全FM_D。

静态代理与经验Oracle（同4000格）：
{table(s.query("oracle=='JOINT' and threshold in [7,10]"),['threshold','static_group','n','PASS','FAIL','UNCERTAIN'])}

四D D04/D09/D11/D19 在原200P各阈值保持20D的P级状态计数，配置成本按格数减少80%；属于既有样本选择，不能泛化。两未知P全20D检查：
{table(full.query("actual_scope=='device_joint' and threshold in [7,10]"),['P','threshold','predicted_state','actual_20D_state','predicted_best_D','actual_best_D','actual_best_tiny_pct','regret_pp'])}

V11说明预测可能高估可覆盖性；5%下4D为GAP而20D为UNCERTAIN，也说明剪枝不应把未决当确认失败。2个P不足以估计总体正确率。记录所有反例，不追加GPU。
""")
    doc("RQ4_FINAL_AUDIT_CN.md",f"""
# RQ4｜定向增强与Gap转移

基线两模型T1280，6471训练图、FP32、batch2、3 seeds各匹配CONTROL/ALL_FIVE；YOLOv8s五个消融，共17臂**实际1轮继续训练**。六个匹配模型种子组完整，最终17权重SHA可复核；其中{remote_init}臂的临时FP32初始化文件位于旧远程路径，保留源收据和源基线SHA及配对初始化摘要，未能复核该临时文件本体。每臂6471 anchor exposure、101 optimizer/EMA update。训练设备和软件版本跨seed变化，配对内设备/名义schedule一致，不能消除跨seed环境混杂。不是正式100轮匹配重训。

定向增强新增五类：Noise、MotionBlur、Exposure(含偏移/低gain)、JPEG、Haze；ALL_FIVE是随机五增强策略，非未知P自适应选择器。实际事件参数审计匹配固定测试值次数={tr['exact_test_parameter_hits']}（只按冻结数值字段检查；固定边界如角度范围/airlight另列），实际事件见 AUGMENTATION_PARAMETER_AUDIT.csv。

189训练权重格：10主P×17臂=170，加19诊断格；5额外基线不重复计入。历史CPU已由相同图像预测计算4680项配对指标与CI，本轮重新验证数值/原始收据SHA，不重新评价。11个原200P重叠（10主P、1个仅3臂诊断），下表比较保留原20D并扩充候选，而非替换所有原模型。

{table(tp.query("scope=='DEVICE_JOINT' and threshold in [7,10]"),['threshold','portfolio','P','COVERED','GAP','UNCERTAIN','confirmed_closures'])}

两个冻结未知P上的推荐增强：
{table(ua,['P','strategy','threshold','before_pct','after_pct','delta_pp','ci_low_pp','ci_high_pp','before_state','after_state','shortfall_reduction_pp'])}

两个未知P的收益与CI为同图像配对，不是训练seed显著性。10%均未达标；5% Haze的一个配对可转PASS，不能冒充原20D整个P Gap关闭。Normal代价、所有尺寸和每seed差值见 RQ4_NORMAL_COST.csv 和 FINAL_AUGMENTATION_MATCHED_EFFECTS.csv；不同策略并非全部改善。全部11 P在主10%没有确认的原Gap闭合，减少的确认GAP转为UNCERTAIN。原200P完整重评和同一训练环境100轮未完成，不自动补跑。
""")
    tags=csv("UAVDT_CONDITION_INVENTORY.csv");splits=csv("UAVDT_SPLIT_AUDIT.csv")
    doc("FINAL_UAVDT_REAL_DATA_AUDIT.md",f"""
# UAVDT真实数据准入｜BLOCKED

{table(splits)}

{table(tags.query("split=='test'"))}

核对源、许可、图像/标注/元数据同名关系与序列，训练/测试序列无交叠。类别清单为 {', '.join(ud['declared_classes'])}；VisDrone native10缺{len(ud['missing_native10'])}类，generic vehicle无法唯一映射，且存在不同ignore/GT语义及{ud['splits'][1]['missing_illumination_frames']:,}个test帧缺光照/高度。天气/高度标签不能当成校准后的FM_P数值。
源：{ud['source_url']}；研究用途许可摘要及SHA在 UAVDT_ADMISSION.json。

结论：图片完整性不等于评估语义可比。无获批统一类别和标注映射，停止该分支；0新增GPU、0张真实场景推理，不用合成数据替代。真实自然场景验证仍未完成。
""")
    # Copy existing source-bound numeric comparison tables for reproducibility (no raw predictions).
    for name in ("FINAL_AUGMENTATION_MATCHED_EFFECTS.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv","FINAL_60_CELL_RESULTS.csv","COMBINED_40_CELL_PREDICTION_RESULTS.csv"):
        shutil.copy2(U10/name,out/name)
    doc("FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md",f"""
# UAV-GAP 最终研究计划验收｜2026-12-07

**结论：现有证据足以作为Short Paper的阶段性实证材料，不足以宣布原完整博士研究计划全部完成。** 本轮仅CPU复核与作图，0新训练、0新GPU评价、冻结模型不变、原10%不改；UAVDT分支在数据准入阻塞。

## 证据完整性
- 原17页PDF已核对（SHA256 {refs['plan_sha256']}）。
- {raw['rows']:,}核心原始收据全量校验，{raw['files_verified']:,}个原始文件，{raw['bytes_verified']:,} bytes；另{hist['extra_verified']}/{hist['extra_receipts']}历史非重叠收据全校验，含早期505中的205非重叠、static专项（17+19）、训练后194格（含5基线）；此前300格与主体精确重复，不累加样本量。历史索引{hist['source_index_records']}条不是独立实验样本。两批分析封存清单{hist['prior_seals_verified']}个文件一致。
- 4000/4000矩阵绑定真实原始指标及CI，1610张/格。UAV08 20格、UAV10 60格既有结果保留；主要预测40格不混入额外36格完整20D案例。Val548只作开发参考。
- 原Git HEAD {j('GIT_PROVENANCE.json')['HEAD']}；工作树含未提交文件，新增脚本SHA由证据索引锁定，未自动提交/推送。历史源码存在环境差异；对冻结协议、权重及原始收据逐项使用SHA，不声称所有历史代码都由同一个Git提交运行。

## RQ1–RQ4
{table(pd.DataFrame(status),['RQ','status','complete','partial'])}

## 本轮不能完成且不建议自动补跑
正式100轮匹配重训、全部200P训练后复验、UAVDT同语义独立自然图像验证、跨硬件统一时延、全FM_D可运行性和真实物理标定。不要为提高准确率或关闭Gap事后改变阈值、规则、P/D或再做实验。
## 参考文献和论文复现
{refs['resolved']}/16 DOI或arXiv标识匹配计划、PDF标题与Zotero；四项阅读草案齐备{refs['drafts_with_four_fields']}/16，但本人阅读记录未经核验，不能以草案替代阅读。补充光学/传感器参考仅提供机制背景，不证明5条硬约束。论文的科学论证、文字结论和引用由作者确认。图表由脚本自动生成，PNG300dpi+PDF+SVG和源CSV，全部SHA。所有论文数值使用 FINAL_PAPER_NUMBERS.csv 的具体指标和来源，FINAL_EVIDENCE_INDEX.csv 索引原始Run和代码。详见分RQ文档。
""")
    mainrows=g.query("scope=='BASE200P_20D' and oracle=='JOINT'")[["threshold","COVERED","GAP","UNCERTAIN"]]
    doc("FINAL_SUPERVISOR_REPORT_CN.md",f"""
# 最终阶段汇报（事实提纲）

## 先说研究发现
1. 我已把无人机退化和检测器配置整理成两个UVL模型，并且验证200个P和20个D的4000个真实Test-dev配对。在测量范围内，小目标检测有明显失效区域。
2. 静态缺口可以提供筛查线索，但不是可靠的经验缺口替代：在7%门槛，静态Cover/Gap两组均有真实通过或失败。模型能识别多数低性能配置，但不能把预测PASS当成实际通过。
3. 定向训练有实际增益；两个未知配置的Noise/Haze增强改善Tiny AP，却尚不能说原10%确认Gap闭合。原100轮研究设计仍未全部完成。

## 实验范围与判据
VisDrone Test-dev全1610张，AP50:95 Tiny，主要10%，3/5/7敏感性，95%图像区间及100 ms缓存时延：
{table(mainrows)}

## 预测与训练
冻结双D独立配置40格：MAE {pmet.MAE_pp:.3f} pp；低于1%识别{int(pmet.near1_correct)}/{int(pmet.n)}；7%联合判定为31/40，PASS精确率20%；预测区间覆盖30/40。两模型17臂1轮继续训练、189格训练后评价，属于快速匹配试验。原10%观察到0确认P级Gap闭合。UAVDT类别/标注不兼容，本轮未推理。
## 下一步
停止自动追加实验。利用可复现证据写Short Paper；保留数据划分、测试图像暴露、规则不确定性、跨硬件与训练范围限制。正文结论由作者自行撰写核验。
""")
    doc("FINAL_SUPERVISOR_REPORT_EN.md",f"""
# UAV-GAP — final factual meeting brief

- Two UVL models: {int(m.iloc[0].valid_configurations):,} legal P and {int(m.iloc[1].valid_configurations):,} legal D, counted with FlamaPy. This is logical space, not exhaustive executable coverage.
- 200 sampled P × 20 measured D = 4,000 Test-dev pairs (1,610 images per pair). Fixed primary Tiny AP threshold 10%; 3%, 5%, 7% sensitivity.
- Empirical Gap is conditional on the measured D portfolio and the recorded device latency. It is not the prevalence of the full FM_D space.

{table(mainrows)}

- Frozen configuration holdouts: 40 primary dual-D cells, MAE {pmet.MAE_pp:.3f} percentage points; below-1% identification {int(pmet.near1_correct)}/{int(pmet.n)}; 7% joint state accuracy 31/40 with six false PASS predictions among actual FAIL. Prediction intervals covered 30/40. Same Test-dev images, so this is not independent image validation.
- Seventeen one-epoch continuation arms (two models, three seeds, control/all-five and five YOLOv8s ablations); 189 trained-weight evaluations. Targeted gains were measured; no confirmed 10% P-level closure was observed.
- UAVDT inspection was blocked by class/annotation mismatch. The 100-epoch matched study and full post-training P coverage remain incomplete.
- Closeout used only retained results: zero new GPU evaluations or training. The factual evidence is suitable for author review and short-paper writing, with these limitations explicit.
""")
    doc("README_CN.md","""# VM50 最终收尾证据包

阅读顺序：FINAL_RESEARCH_PLAN_COMPLIANCE_CN.md → FINAL_SUPERVISOR_REPORT_CN.md → 分RQ审计及图表。index.html 浏览10张图。论文数字看 FINAL_PAPER_NUMBERS.csv，路径与SHA看 FINAL_EVIDENCE_INDEX.csv 与 SHA256SUMS.txt。原始预测及权重留在原Run。本轮不修改历史、不新训练/推理。未提交或推送Git。""")
    # Long-form traceable numeric inventory. All values loaded directly from generated/result tables.
    items=[]
    head=j("GIT_PROVENANCE.json")["HEAD"]
    spec={
        "MODEL_COUNTS.csv":(["model"],["features","leaf_count","cross_tree_constraints","valid_configurations","dead_features","training_projection"],"model_rules.py"),
        "STATIC_LOGICAL_COUNTS.csv":(["policy"],["covered","gap","population"],"model_rules.py"),
        "FINAL_ORACLE_AUDIT.csv":(["scope","threshold","oracle"],["cells","PASS","FAIL","UNCERTAIN","latency_only_FAIL"],"audit_tables.py"),
        "FINAL_GAP_COUNT.csv":(["scope","threshold","oracle"],["P","D","COVERED","GAP","UNCERTAIN"],"audit_tables.py"),
        "STATIC_EMPIRICAL_RELATION.csv":(["threshold","oracle","static_group"],["n","PASS","FAIL","UNCERTAIN"],"audit_tables.py"),
        "FINAL_PREDICTION_AUDIT.csv":(["threshold","mode","method"],["n","accuracy","balanced_accuracy","macro_f1","PASS_precision","PASS_recall","FAIL_recall","actual_FAIL_pred_PASS"],"audit_tables.py"),
        "PREDICTION_METRICS.csv":(["cohort"],["n","P","MAE_pp","RMSE_pp","max_error_pp","band_accuracy","interval_coverage","mean_width_pp","near0_1_correct","near1_correct"],"audit_tables.py"),
        "THRESHOLD_CONFUSIONS_SUMMARY.csv":(["cohort","threshold","actual_scope"],["n","P","accuracy","balanced_accuracy","macro_f1","actual_PASS","PASS_precision","PASS_recall","actual_FAIL_pred_PASS","group_CI_low","group_CI_high"],"audit_tables.py"),
        "FULL20D_GAP_VALIDATION.csv":(["P","threshold","actual_scope"],["actual_best_tiny_pct","recommended_actual_tiny_pct","regret_pp","measured_D"],"audit_tables.py"),
        "NEAR_ZERO_PREDICTION.csv":(["cohort","threshold_pct"],["n","actual_risk","predicted_risk","tp","fp","fn","tn","precision","recall"],"audit_tables.py"),
        "RQ4_GAP_PORTFOLIO_COUNTS.csv":(["threshold","scope","portfolio"],["P","COVERED","GAP","UNCERTAIN","confirmed_closures","guided_incremental_closures"],"training_audit.py"),
        "FINAL_UNKNOWN_P_AUGMENTATION.csv":(["P","strategy","area","threshold"],["before_pct","after_pct","delta_pp","ci_low_pp","ci_high_pp","shortfall_reduction_pp"],"reports.py"),
        "FINAL_MODEL_AUDIT.csv":(["D","model"],["actual_base_cells","actual_UAV10_full20_cells","checkpoint_parameters","GFLOPs_2xMAC","RTX4060_mean_cached_latency_V05_ms","RTX4060_mean_cached_latency_V11_ms","max_PyTorch_allocated_MiB","max_PyTorch_reserved_MiB"],"audit_tables.py"),
        "FINAL_TRAINING_AUDIT.csv":(["arm","D","seed","strategy"],["actual_epochs","train_images","optimizer_updates","EMA_updates","training_wall_seconds","exact_test_values"],"training_audit.py"),
    }
    for n,(keys,cols,code) in spec.items():
        f=out/n;h=sha(f)
        for i,r in enumerate(read(f),2):
            for k in cols:
                val=r.get(k,"")
                if val in ("","Unavailable",None):continue
                try:float(val)
                except ValueError:continue
                unit="percentage_points" if "pp" in k.lower() else "percent" if k.endswith("_pct") else "fraction_0_1" if k.lower() in ("accuracy","balanced_accuracy","macro_f1","pass_precision","pass_recall","fail_recall","interval_coverage","band_accuracy","precision","recall","group_ci_low","group_ci_high") else "as_named"
                items.append(dict(metric=k,value=val,unit=unit,scope=";".join(key+"="+r[key] for key in keys),dataset="VisDrone Test-dev 1610/pair where measured; otherwise logical/source attribute",source_file=n,source_row=i,source_sha256=h,script=code,script_sha256=sha(HERE/code),git_HEAD=head))
    write(out/"FINAL_PAPER_NUMBERS.csv",items)
    print("Reports & factual number index",len(items))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
