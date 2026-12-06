"""Summarize measured epoch-one effects from the verified merged run."""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare import ROOT,load,digest,save


def main(run):
    accepted=load(run/"Final_acceptance.json")
    analysis=Path(accepted["analysis"])
    cmp=pd.read_csv(analysis/"PAIRED_AP_COMPARISONS.csv")
    metrics=pd.read_csv(analysis/"EPOCH01_RESULTS_WITH_DEVICE.csv")
    transition=pd.read_csv(analysis/"P_LEVEL_GAP_TRANSITIONS.csv")
    arms=pd.read_csv(run/"MERGED_ARM_PROVENANCE.csv")
    ptable=pd.read_csv(Path(load(run/"protocol.json")["plan_dir"])/"P_MANIFEST.csv")
    features=dict(zip(ptable.P,ptable.features))
    main_p=set(ptable.loc[ptable.group=="MAIN","P"])
    contrasts=cmp[(cmp.comparison=="CONTROL_TO_GUIDED")&(cmp.metric=="map50_95")].copy()
    core=contrasts[contrasts.P.isin(main_p)]
    assert len(core[core.strategy=="ALL_FIVE_TARGETED"])/5==60
    # Each row uses measured contrasts only.
    summary=[]
    for (strategy,model,area),group in core.groupby(["strategy","D","area"]):
        counts=Counter(group.benefit)
        summary.append(dict(strategy=strategy,D=model,area=area,n=len(group),mean_delta_pp=group.delta_pp.mean(),
            median_delta_pp=group.delta_pp.median(),positive_CI=counts["POSITIVE"],negative_CI=counts["NEGATIVE"],
            uncertain_CI=counts["UNCERTAIN"],missing_paired_CI=counts["NO_MATCHED_INTERVAL"]))
    summary=pd.DataFrame(summary)
    summary.to_csv(analysis/"MATCHED_EFFECT_SUMMARY.csv",index=False)
    gap=transition.drop_duplicates(["P","threshold"])
    old=gap[gap.original20_state!="INCOMPLETE"]
    gap_summary=[]
    for tau,g in old.groupby("threshold"):
        for label,field in (("original20","original20_state"),("expanded","expanded_state")):
            counts=Counter(g[field])
            gap_summary.append(dict(threshold=tau,population=len(g),configuration_scope=label,
                covered=counts["COVERED"],gap=counts["GAP"],uncertain=counts["UNCERTAIN"],incomplete=counts["INCOMPLETE"]))
    gs=pd.DataFrame(gap_summary);gs.to_csv(analysis/"MEASURED_GAP_SUMMARY.csv",index=False)
    single=core[core.strategy.str.startswith("SINGLE_")]
    target_patterns={"SINGLE_NoiseAug":("Gauss_","Shot_"),"SINGLE_MotionBlurAug":("Motion_",),
        "SINGLE_ExposureAug":("exposed_","LowLight"),"SINGLE_JPEGAug":("JPEG_"),"SINGLE_HazeAug":("Haze_",)}
    target=contrasts[contrasts.strategy.str.startswith("SINGLE_")].copy()
    target=target[target.apply(lambda r:any(k in features[r.P] for k in target_patterns[r.strategy]),axis=1)]
    target_summary=target.groupby(["strategy","area"]).agg(n=("delta_pp","size"),mean_delta_pp=("delta_pp","mean"),
        median_delta_pp=("delta_pp","median"),positive_CI=("benefit",lambda s:(s=="POSITIVE").sum()),
        negative_CI=("benefit",lambda s:(s=="NEGATIVE").sum())).reset_index()
    target_summary.to_csv(analysis/"TARGET_FEATURE_EFFECT_SUMMARY.csv",index=False)
    figs=analysis/"figures";figs.mkdir()
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def finish(fig,name):
        fig.tight_layout();fig.savefig(figs/(name+".png"),dpi=220,bbox_inches="tight");fig.savefig(figs/(name+".pdf"),bbox_inches="tight");plt.close(fig)
    def heatframe(table,title,name):
        arr=table.to_numpy();bound=max(1,np.nanmax(np.abs(arr)))
        fig,ax=plt.subplots(figsize=(max(8,1.05*len(table.columns)),max(4,.48*len(table.index)+1.7)))
        im=ax.imshow(arr,cmap="RdBu",vmin=-bound,vmax=bound,aspect="auto")
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=25,ha="right")
        ax.set_yticks(range(len(table.index)),table.index)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if np.isfinite(arr[i,j]):ax.text(j,i,f"{arr[i,j]:+.2f}",ha="center",va="center",fontsize=9,
                    color="white" if abs(arr[i,j])>.65*bound else "black")
        fig.colorbar(im,ax=ax,label="AP50:95 change (pp)");ax.set_title(title)
        finish(fig,name)
    af=core[(core.strategy=="ALL_FIVE_TARGETED")&(core.area=="tiny")].copy()
    af["model_seed"]=af.D+" / s"+af.seed.astype(str)
    heatframe(af.pivot(index="P",columns="model_seed",values="delta_pp"),
        "ALL_FIVE vs matched CONTROL | Tiny AP | Test-dev (1,610 images)","allfive_tiny_by_seed")
    si=single[single.area=="tiny"].copy();si["augmentation"]=si.strategy.str.replace("SINGLE_","",regex=False)
    heatframe(si.pivot(index="P",columns="augmentation",values="delta_pp"),
        "YOLOv8s single-augmentation ablations | Tiny AP change, seed 42","single_augmentation_tiny")
    fig,axs=plt.subplots(1,4,figsize=(11,4),sharey=True)
    colors={"covered":"#469e91","gap":"#c65756","uncertain":"#d8b35e","incomplete":"#aaa"}
    for ax,tau in zip(axs,(3,5,7,10)):
        z=gs[gs.threshold==tau];bottom=np.zeros(2)
        for key,color in colors.items():
            v=z[key].to_numpy();ax.bar([0,1],v,bottom=bottom,color=color,label=key);bottom+=v
        ax.set_xticks([0,1],["Original20","Expanded"],rotation=25,ha="right");ax.set_title(f"Tiny ≥ {tau}%")
    axs[0].set_ylabel("P configurations");axs[-1].legend(frameon=False,bbox_to_anchor=(1.05,1));fig.suptitle("Gap status on selected P with original 20-D evidence")
    finish(fig,"gap_threshold_transitions")
    def table(cols,rows):
        return ["|"+"|".join(cols)+"|","|"+"|".join(["---"]*len(cols))+"|",*["|"+"|".join(str(x) for x in r)+"|" for r in rows]]
    report=["# UAV-GAP 一轮定向增强完整实验汇总","",
        "## 主要结论","",
        f"- 17个训练臂全部完成，189格新权重评价和5格原始D02补充基线均通过原始文件核验；共{194*1610:,}张次。",
        "- 全部样本采用同一Test-dev 1610图清单，逐P共享像素和原图坐标GT；同seed、同模型的配对差异来自200次共享图像Bootstrap。",
        "- 历史21格原始基线直接复用，另外5格D04专项结果作为历史参考。",
        "- Seed42在RTX4060上使用Ultralytics 8.4.210；Seed43、44在RTX5080上用8.4.61。后者没有cls_remap参数，来源权重、训练配置中其余冻结参数、图像标签身份、增强配方和更新计数均一致。跨seed统计同时包含平台/实现差异，不能把标准差解释为纯训练seed波动。",
        "- 新机与旧机按完整P分工，同一个P、同一个seed的CONTROL/GUIDED评价在同一设备。跨机器时延单独解释。",
        "", "## 1. ALL_FIVE 匹配收益（10个主评价P）"]
    report+=table(["模型","指标","配对数","平均差值(pp)","正向CI","负向CI","不确定CI"],
        [(r.D,r.area,r.n,f"{r.mean_delta_pp:+.3f}",r.positive_CI,r.negative_CI,r.uncertain_CI)
         for r in summary[summary.strategy=="ALL_FIVE_TARGETED"].itertuples()])
    report+=["","## 2. 五项增强消融（具备对应退化特征的实测P）"]
    report+=table(["增强","指标","配对数","平均差值(pp)","正向CI","负向CI"],
        [(r.strategy.replace("SINGLE_",""),r.area,r.n,f"{r.mean_delta_pp:+.3f}",r.positive_CI,r.negative_CI)
          for r in target_summary[target_summary.area.isin(["all","tiny","small","medium","large"])].itertuples()])
    report+=["","这里的范围根据P的实际退化特征选择，包含对应的专项条件，不是全空间平均。","",
        "## 3. 原20D及新增权重的Gap状态（选中且有原20D证据的P）"]
    report+=table(["Tiny阈值","候选范围","P数量","Covered","Gap","Uncertain","Incomplete"],
        [(r.threshold,r.configuration_scope,r.population,r.covered,r.gap,r.uncertain,r.incomplete) for r in gs.itertuples()])
    closed=old[(old.threshold==10)&old.confirmed_original20_closure].P.tolist()
    report += ["",f"原20D确认Gap、增加新训练权重后确认Covered的P（10%）：{', '.join(closed) if closed else '无'}。",
               "专项新P没有完整原20D候选评价，因此单独报告，不将其算作原20D Gap闭合。","",
               "## 4. Normal干净图代价（PSET101）"]
    clean=contrasts[(contrasts.P=="PSET101")&(contrasts.area.isin(["all","tiny"]))]
    report+=table(["模型","Seed","策略","指标","CONTROL(%)","GUIDED(%)","差值(pp)","95%区间(pp)"],
        [(r.D,r.seed,r.strategy,r.area,f"{r.before_pct:.3f}",f"{r.after_pct:.3f}",f"{r.delta_pp:+.3f}",
           f"[{r.ci_low_pp:+.3f}, {r.ci_high_pp:+.3f}]") for r in clean.itertuples()])
    report+=["","## 5. 文件与图表",f"- 汇总目录：{run}",f"- 分析目录：{analysis}",
             "- EPOCH01_RESULTS_WITH_DEVICE.csv 各格完整指标和设备。",
             "- PAIRED_AP_COMPARISONS.csv、SEED_COMPARISON.csv、AUGMENTATION_ABLATION.csv、GAP_SHORTFALL.csv、P_LEVEL_GAP_TRANSITIONS.csv。",
             "- MATCHED_EFFECT_SUMMARY.csv、TARGET_FEATURE_EFFECT_SUMMARY.csv、MEASURED_GAP_SUMMARY.csv。",
             "- figures/allfive_tiny_by_seed.png、single_augmentation_tiny.png、gap_threshold_transitions.png。",
             "- 原始训练权重与预测保留在各自Run。合并目录用硬链接引用原始数据，不重复存储。",
             "", "本实验为回顾性选样的一轮微调诊断；仍需正式100轮和独立评价确认，不能外推整个FM_P的经验Gap比例。"]
    path=ROOT/"datasets/reportcn/uav_07_双电脑定向增强实验完整汇总_CN.md"
    if path.exists():raise FileExistsError(path)
    path.write_text("\n".join(report)+"\n",encoding="utf-8")
    save(analysis/"REPORT_SOURCE.json",{"report":str(path),"report_sha256":digest(path),"generator_sha256":digest(Path(__file__))})
    print(path)
    print(summary[summary.area.isin(["all","tiny"])].to_string(index=False))
    print(gs.to_string(index=False))
    print("closed10",closed)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);main(p.parse_args().run.resolve())
