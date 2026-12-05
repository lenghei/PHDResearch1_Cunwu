"""Generate the private report and seal the CPU-only result directory."""
import argparse
from pathlib import Path
from prepare import ROOT,BOUND,MATRIX,PKG,E5,read,load,digest,save


def main(out):
    s=load(out/"summary.json")
    c=load(out/"cpu_preflight/receipt.json")
    r=load(out/"RESOURCE_PLAN.json")
    covers=read(out/"STATIC_COMPOSITE_CAPABILITY.csv")
    rules=read(out/"CANDIDATE_RULE_COUNTS.csv")
    baselines=read(out/"ORIGINAL_BASELINE.csv")
    p=read(out/"P_MANIFEST.csv")
    hist=read(out/"RETRAINING_BENEFIT_BOUNDARY.csv")
    seed=read(out/"HISTORICAL_SEED_COMPARISON.csv")[0]
    d19=read(out/"D19_EXCLUSIVE_PASS_ANALYSIS.csv")
    src=load(out/"source_manifest.json")
    package=PKG/"package"
    m=load(package/"package_manifest.json")["files"]
    assert all(digest(package/name)==expected for name,expected in m.items())
    notes=[]
    def add(*lines):notes.extend(lines)
    add("# UAV-GAP：静态 Gap 定向训练与收益边界",
        "",f"Run：`{out.name}`　｜　2026-12-05　｜　**PARTIAL：CPU完成，GPU未准入。**","",
        "## 1. 先说研究结论",
        "1. 已封存的200P×20D评价仍然有效。当前关键不是重复增加评价格，而是用相同初始化、相同微调日程检验静态缺口指导的增强是否真正改变经验Gap。",
        "2. 旧训练结果已经提示增强有选择性：Gaussian和Motion在各自适配退化上取得收益，但ALL_FIVE可能损害Normal和某些退化；不能由静态覆盖直接推断AP提高。",
        "3. D19的高分辨率参考已确认覆盖三个P。不能把这些P再算作原20D经验Gap。对其余接近门槛的P，才值得检验训练后能否确认新增覆盖。",
        "4. 本次尚无新的训练后指标，不能确认任何新增Gap闭合。新训练及消融结论必须等待真实配对结果。",
        "", "### 实际完成与计划", "|项目|实际|说明|","|---|---:|---|",
        f"|4000格来源核验|{s['measured_formal_campaign_pairs']}|200P×20D，全部1610图|",
        f"|完全匹配的新一轮训练权重复用|{s['exact_reuse_arms']}|2个既有T1280权重复用为初始化，不是新的训练臂|",
        f"|原始基础格直接引用|{s['original_baseline_reused']}|历史同身份指标；历史时延仍受设备与缓存影响|",
        f"|本次新训练|{s['new_arms_completed']}/{s['new_arms_planned']}|未启动|",
        f"|新权重评价格|{s['training_evaluation_cells_completed']}/{s['training_evaluation_cells_planned']}|未启动|",
        f"|专项缺失原始D02基线|{s['additional_base_cells']}|单独列入，不占189格|",
        f"|计划训练后评价图像张次|{s['planned_training_eval_images']:,}|另有{s['extra_baseline_images']:,}次原始基线|",
        "|新GPU耗时|0秒|无本次有效独立预算|",
        "", "## 2. 已核实的4000格与参考边界",
        "|Tiny AP门槛|Covered|Gap|Uncertain|","|---:|---:|---:|---:|")
    for t in (3,5,7,10):
        q=s["original_threshold_counts"][str(t)]
        add(f"|{t}%|{q['COVERED']}|{q['GAP']}|{q['UNCERTAIN']}|")
    add("", "四个D（D04、D09、D11、D19）回顾性保留全部已确认覆盖；74个P的最佳Tiny AP低于0.1%。这不是对未测P的剪枝保证，原FM_D保持不变。",
        "10%为本轮主阈值，3/5/7%是敏感性分析；时延预算100ms。只有AP置信下界达标且时延置信上界达标才PASS；明确所有候选D FAIL才能确认该候选集合的Gap。",
        "", "### 三个D19独占PASS","|P|条件|D18 I1280 Tiny|D19 I1536 Tiny [95% CI]|D19时延 (ms)|","|---|---|---:|---:|---:|")
    for a in [x for x in d19 if x["D"]=="D19"]:
        b=next(x for x in d19 if x["P"]==a["P"] and x["D"]=="D18")
        add(f"|{a['P']}|{a['features'].replace('|',' + ')}|{float(b['tiny_AP_pct']):.3f}% ({b['state10']})|{float(a['tiny_AP_pct']):.3f}% [{float(a['tiny_low_pct']):.3f}, {float(a['tiny_high_pct']):.3f}]|{float(a['latency_ms']):.2f}|")
    add("", "D18与D19同一YOLO11s T1280 checkpoint。三个条件D18均为UNCERTAIN，因此这里只能说I1536确认PASS，不能说I1280已经明确FAIL。见英文图 `figures/D19_resolution_reference.png`。",
        "", "## 3. 静态分析：必须区分参数覆盖与真实生成",
        "|Strategy|Feature/range hull|Single native-source draw proxy|","|---|---:|---:|")
    for q in covers:
        add(f"|{q['strategy']}|{q['capability_hull_count']}|{q['same_source_single_draw_proxy_count']}|")
    add("", "FlamaPy在原25叶、5约束、46,368合法配置上计数。默认18是研究计划的近似规则；不是训练曾经实际生成了18个精确离散P。",
        "新增范围覆盖曝光加性偏移及gain<0.6，独立运动模糊、Gaussian或Shot、JPEG、Haze。默认Blur/MedianBlur各p=0.01、ImageCompression p=0，既有实际训练管线佐证。",
        "ALL_FIVE的能力包络为14,208，但NoiseAug单次只选Gaussian或Shot，因此同一原生图像的一次增强不同时实现两种噪声。扣除联合噪声配置后为7,584；这仍是特征级代理，不能声称同一离散参数被生成。强度排除测试固定值，Haze训练airlight255与测试220不同，多图Mosaic也不代表同一源的复合退化。",
        "Rain、Defocus_r6、RollingShutter不被本次五项直接增强；不能把补充特征当成所有静态Gap均解决。",
        "", "## 4. 能使用的历史训练证据",
        f"Gaussian（YOLO26s、T960、10轮、Val548、I1280、seed42/43/44）在σ15条件Tiny平均变化 {float(seed['tiny_delta_mean_pp']):+.3f} pp，训练seed样本标准差 {float(seed['tiny_delta_sample_sd_pp']):.3f} pp。不能作为本次T1280一轮结果。",
        "|历史策略|条件|Tiny Before→After (%)|差值(pp)|状态|","|---|---|---:|---:|---|")
    for q in hist:
        if q["area"]!="tiny" or q["infer_px"]!="1280":continue
        if not ((q["strategy"]=="ALL_FIVE" and q["condition"] in ("Normal","Gaussian_s15")) or
            (q["strategy"]=="Motion" and q["condition"] in ("Normal","Motion_k21","Haze_dense")) or
            q["strategy"] in ("Noise_JPEG","Noise_JPEG_10")):continue
        add(f"|{q['strategy']} ({q['split']})|{q['condition']}|{float(q['before_AP_pct']):.3f}→{float(q['after_AP_pct']):.3f}|{float(q['delta_AP_pp']):+.3f}|{q['state_before']}→{q['state_after']}|")
    add("", "D4 Noise+JPEG的旧CONTROL与GUIDED确实完成一轮，但原日程100、warmup3、lr0=.01，实际784次optimizer/EMA更新。新一轮日程预计101次更新，不能混合。",
        "P69十轮续训不是完整匹配十轮对照。现有历史资料没有建立五种单项增强的同协议净收益；Exposure、JPEG、Haze单独效果需本次消融。不得把旧组合增强的效果拆分归因到单项。",
        "", "## 5. 冻结训练与评价设计",
        "基础为两枚100轮既有VisDrone T1280权重，CK05=YOLOv8s，CK01=YOLO26s。每种架构三个微调seed，从同一对应基础权重开始；不是三个独立基础训练seed。固定Epoch1 EMA，6471 train / 548 val，1280 FP32 batch2 nbs64 workers0 AdamW。",
        "新日程为1轮、lr0=0.001、lrf=0.1、warmup=0、close_mosaic=0、cos_lr=true。保留原普通增强与五项既有概率0.5，不使用Test-dev结果调参。原100轮方案保持冻结。",
        f"CPU已核验 {c['images']['train']} 张训练图、{c['images']['val']} 张val的图像/标注/派生标签SHA；两权重Native10精确张量重建。每臂预计 {c['expected_steps']['batches']} forward/backward批，{c['expected_steps']['updates']} 次optimizer/EMA更新，最后{c['expected_steps']['pending_microbatches']}个microbatch不形成额外更新。尚未实测一轮训练计数。",
        "新增训练后评价使用同P共享像素、相同GT、固定I1280/FP32/FullFrame、200次共享图像索引bootstrap。不同权重比较前需验证GT、像素与索引身份；不直接相减两个独立置信区间。",
        "", "|P|实际退化特征|D02 Tiny %|D04 Tiny %|原始基线状态|","|---|---|---:|---:|---|")
    for q in p:
        a=next((x for x in baselines if x["P"]==q["P"] and x["D"]=="D02"),None)
        b=next((x for x in baselines if x["P"]==q["P"] and x["D"]=="D04"),None)
        def f(x):return f"{float(x['tiny_AP_pct']):.3f}" if x and x["tiny_AP_pct"]!="NA" else "NA"
        add(f"|{q['P']}|{q['features'].replace('|',' + ')}|{f(a)}|{f(b)}|{q['baseline_D02']}|")
    add("", "主要10P：先seed42两架构4个训练臂、40格；再8臂80格；五项消融5臂50格。19个专项评价另加五个缺失D02原始基线。本次不建议按新AP改选P。",
         "", "## 6. 规则、边界及训练优先级",
         "|候选规则|合法匹配数|已测P|确认Gap|","|---|---:|---:|---:|")
    for q in rules:
        add(f"|{q['predicate']}|{q['valid_population_matches']}|{q['measured_P']}|{q['measured_gap']}|")
    add("", "以上候选规则仅是已测200P上的观察，且选样包含回顾性配置；合法空间并集不是实际测得的缺口数量。未知P保持弃权，不改变原UVL。严重退化不代表任何未来算法无法解决。",
        "PSET189、167、161、069优先检查训练收益、Tiny达标差距及时延；PSET066为严重失败对照。不能从已经接近零的AP断言增强无效，也不建议先无依据追加大量轮数。",
        "Region A为原始确认覆盖；Region B的低分辨率FAIL必须有实证，本次D18不满足该定义。Region C/D/E只有真实新训练评价才可确认，当前未建立。U表示不充分或不确定。不要把目前仍失败的单格等同于全部20D空间Gap。",
        "", "## 7. 执行预算与阻塞",
        f"历史RTX4060真实成本：CONTROL {r['measured_reference_CONTROL_seconds']/60:.2f} 分钟；Noise+JPEG {r['measured_reference_NOISE_JPEG_seconds']/60:.2f} 分钟；更早ALL_FIVE完整成本短测 {r['measured_reference_ALL_FIVE_older_supervised_seconds']/60:.2f} 分钟。不同日程、实现与任务不能直接视为本次速度。",
        f"历史本机D02/D04有{r['p90_n']}条每格墙钟记录，P90约{r['reference_eval_p90_seconds']:.1f}秒。用这些参考构建的估算情景：第一阶段约{r['stage3_scenario_hours']:.1f}小时、全部约{r['all_stages_scenario_hours']:.1f}小时（包含缓存及预留；非保证、非有效预算）。",
        f"当前E盘记录可用空间约{s['disk_free_GiB']:.1f} GiB；实际运行需重检空间、供电、散热以及分组成本。沿用90°C立即停止、87°C持续30秒停止、监控不超过2秒。",
        "12月4日73格补测专项已经完成，对应36000秒许可不覆盖本次训练。旧VM37授权也已到期。没有新的训练专项时长，故未启动GPU；本次任务明确要求这种情况只做CPU。",
        "", "## 8. 科学验收结论与下一阶段",
        "新17臂尚未训练；因此新五项收益、10%新PASS、真实闭合数量、Normal代价及可靠训练收益边界均未测得。历史正负收益不应混为本次结果。",
        "先采用固定seed42两模型CONTROL与ALL_FIVE完整匹配4臂/40格。只有资源、环境及授权客观准入后才能启动；按成本而非AP决定是否继续三个seed和单项消融。若获得实际结果再依照预注册阈值验证是否需要3或5轮，当前无依据自动追加。",
        "时延比较须保留缓存格式与硬件分层；历史4000格是有限Test-dev基准且含两台设备。还需独立未知P验证规则、独立数据确认、原导师正式1280/100轮及其全部同P复验，不能将这次回顾性16个诊断P外推。",
        "", "## 9. 复现与文件",
        f"- 实验目录：`{ROOT/'main/experiments/uav_07_static_gap_targeted_retraining'}`",
        f"- 本地结果：`{out}`",
        f"- 已验收4000格：`{MATRIX}`",
        f"- 原边界分析：`{BOUND}`",
        "- `COMMANDS.ps1` 重建CPU预检及全部实测来源分析。结果中的新指标文件只有实际评价完成才生成。",
        "- `P_MANIFEST.csv`、`TRAINING_MANIFEST.csv`、`TRAINING_CONTRACTS.json`、`EVALUATION_MANIFEST.csv` 包含冻结P、训练与评价参数。",
        "- `STATIC_COMPOSITE_CAPABILITY.csv`、`D19_EXCLUSIVE_PASS_ANALYSIS.csv`、`CANDIDATE_RULE_COUNTS.csv`、`RETRAINING_BENEFIT_BOUNDARY.csv` 提供真实来源的分析。",
        "- `figures/` 中的四幅图根据CSV生成；没有用零表示缺失的新结果。",
        "- 保留CPU预检receipt、source_manifest与SHA256SUMS；不覆盖历史，不上传私有权重。")
    report=ROOT/"datasets/reportcn/uav_07_静态Gap定向训练与收益边界_CN.md"
    if report.exists():
        report=report.with_stem(report.stem+"_"+out.name)
    report.write_text("\n".join(notes)+"\n",encoding="utf-8")
    (out/"ACCEPTANCE_REPORT_CN.md").write_text(
       f"# 验收\n\nPARTIAL_CPU_COMPLETE_GPU_BLOCKED。4000格已核验，CPU/增强回归通过，VM48包{len(m)}个文件SHA一致。17个新训练臂0完成，189格新评价0完成；新增GPU耗时0。\n\n详见：{report}\n",encoding="utf-8")
    (out/"README.md").write_text("# Epoch-one diagnostic preparation\n\nCPU preparation completed. GPU training and new evaluation did not run. See Final_acceptance.json and COMMANDS.ps1. All new results must come from admitted, complete matched evaluations.\n",encoding="utf-8")
    sources={**src,**{str(x):digest(x) for x in Path(__file__).parent.glob("*.py")},str(package/"package_manifest.json"):digest(package/"package_manifest.json"),str(report):digest(report)}
    (out/"source_manifest.json").write_text(__import__("json").dumps(sources,indent=2,ensure_ascii=False),encoding="utf-8")
    paths=[x for x in out.rglob("*") if x.is_file() and x.name!="SHA256SUMS.txt" and "runtime" not in x.relative_to(out).parts]
    (out/"SHA256SUMS.txt").write_text("".join(f"{digest(x)}  {x.relative_to(out).as_posix()}\n" for x in sorted(paths)),encoding="utf-8")
    print(report)
    print("sealed files:",len(paths))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);main(a.parse_args().out)
