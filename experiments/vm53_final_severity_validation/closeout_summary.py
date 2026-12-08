"""Publication-only factual summary; source is the immutable completed run."""
import argparse,json
from pathlib import Path
import pandas as pd
from audit import sha,load
def main(source,out):
    def read(n):return pd.read_csv(source/n)
    rec=load(source/"FINAL_ACCEPTANCE.json");r=read("prediction_regression_metrics.csv");b=r[(r["round"]=="B")&(r.estimator=="RF")].set_index(["model","version"])
    c=read("prediction_classification_metrics.csv");u=c[(c["round"]=="B")&(c.model=="M2")&(c.estimator=="RF")&(c.target=="JOINT")&(c.threshold==7)].set_index("version")
    before=u.loc["ORIGINAL"];after=u.loc["A_CALIBRATED"];rr=read("severity_effects.csv");three=read("matched_triple_interactions.csv")
    t=three[(three.metric=="tiny")&(three["round"]=="A")&(three.A=="Defocus_r6")].iloc[0];m=three[(three.metric=="tiny")&(three["round"]=="B")&(three.A=="Motion_k21")].iloc[0]
    rq=read("RQ4_GAP_PORTFOLIO_COUNTS.csv");rq=rq[(rq.scope=="AP_ONLY")&(rq.threshold.isin([7,10]))].set_index(["threshold","portfolio"])
    uv=read("uavdt_actual_results.csv");tot=uv[(uv.group=="overall")&(uv.area=="all")].iloc[0];by=uv[uv.area=="all"].set_index("condition");q1=uv[(uv.group=="overall")&(uv.area=="Q1_tiny_proxy")].iloc[0];q4=uv[(uv.group=="overall")&(uv.area=="Q4_large_proxy")].iloc[0]
    both=pd.concat([read("round_A_results.csv"),read("round_B_results.csv")]);near=int((both.tiny_map50_95_pct<1).sum());counts=[dict(threshold=t,**{s:int((both[f"JOINT_{t}"]==s).sum()) for s in ("PASS","FAIL","UNCERTAIN")}) for t in (3,5,7,10)];pd.DataFrame(counts).to_csv(out/"D04_NEW_200_ORACLE_COUNTS.csv",index=False,encoding="utf-8-sig")
    pair=load(out/"PAIRING_COUNT_CLARIFICATION.json");top=rr[(rr.metric=="tiny")&(rr.contexts>=8)].sort_values("mean_delta_pp").head(5)
    def status(t,portfolio,k):return int(rq.loc[(t,portfolio),k])
    rows=[]
    for x in ("M0","M1","M2"):
        prev=b.loc[(x,"ORIGINAL")];cal=b.loc[(x,"A_CALIBRATED")];rows.append(dict(model=x,MAE_pp=cal.MAE_pp,RMSE_pp=cal.RMSE_pp,original_coverage=prev.coverage90,calibrated_coverage=cal.coverage90,original_width=prev.mean_width_pp,calibrated_width=cal.mean_width_pp))
    df=pd.DataFrame(rows);df.to_csv(out/"B_CALIBRATION_FACTS.csv",index=False)
    cn=f"""# VM53 导师汇报：新增配置验证与最终研究发现
## 1. 实验完成
A/B各100个未测合法P，固定D04 YOLO26s T1280/I1280 FP32，Test-dev每格1,610图，共{rec['images']:,}图张次。新增训练0轮，GPU {rec['GPU_seconds']/3600:.3f}小时、最高{rec['peak_C']}°C。原4000格、17臂和189格训练后评价、VM52 UAVDT真实预测均未重跑。两批P不是独立图像且为有目的抽样。
## 2. 参数和组合确实影响性能
D04总证据468P。完整单因子匹配背景共{pair['total_matched_factor_contexts']}对，其中新增{pair['new_matched_factor_contexts']}对，16个完整三因素八角点区块。
"""
    for x in top.itertuples():cn+=f"- {x.leaf}：平均Tiny AP变化 {x.mean_delta_pp:+.3f} pp（{x.contexts}个匹配背景，95%图像区间 [{x.CI_low:+.3f}, {x.CI_high:+.3f}]）。\n"
    cn+=f"""
Motion k15均值损失大于k21不代表反向物理单调性，因为匹配背景不同。Defocus r6 + Gaussian σ30 + JPEG Q25（Normal背景）从{t.AP_000:.3f}%到{t.AP_111:.3f}%，三阶交互 {t.third_order_DID:+.3f} pp [{t.CI_low:+.3f},{t.CI_high:+.3f}]。Motion k21 + Haze dense + JPEG Q25在{m.background}背景从{m.AP_000:.3f}%到{m.AP_111:.3f}%。不把统计交互解释为物理因果或补偿。
## 3. 严重度比仅使用特征更有价值，交互不一定提高预测
| B轮冻结模型 | MAE (pp) | 原始90%区间覆盖 | A校准后覆盖 | 校准后平均宽度(pp) |
|---|---:|---:|---:|---:|
"""
    for x in df.itertuples():cn+=f"| {x.model} | {x.MAE_pp:.3f} | {x.original_coverage:.0%} | {x.calibrated_coverage:.0%} | {x.calibrated_width:.3f} |\n"
    cn+=f"""
M1在B轮点预测最好；不能声称M2始终优于M1。A校准只修改概率和预测区间，没有改点预测模型。M2的7%联合状态准确率从{before.accuracy:.0%}变成{after.accuracy:.0%}，原错误放行实际FAIL {int(before.false_PASS)}个；校准后错误放行{int(after.false_PASS)}，但完全没有PASS预测（实际PASS {int(after.actual_PASS)}个均未识别）。这是安全/覆盖取舍，仍不能作为自动放行器。
## 4. Gap边界
新200个D04中Tiny点估计<1%有{near}个；不同于置信界FAIL。以下是固定D04联合Oracle，不是完整20D经验Gap。
| Tiny阈值 | PASS | FAIL | UNCERTAIN |
|---|---:|---:|---:|
"""
    for x in counts:cn+=f"| {x['threshold']}% | {x['PASS']} | {x['FAIL']} | {x['UNCERTAIN']} |\n"
    cn+=f"""
## 5. UAVDT真实场景
20个官方DET序列，16,592帧原预测复用，补充COCO-style vehicle AP50 {tot.AP50_pct:.3f}%，AP50:95 {tot.AP50_95_pct:.3f}%（序列bootstrap95%区间 [{tot.AP50_95_low:.3f},{tot.AP50_95_high:.3f}]）。Fog {by.loc['fog'].AP50_95_pct:.3f}%、daylight {by.loc['daylight'].AP50_95_pct:.3f}%、night {by.loc['night'].AP50_95_pct:.3f}%；high altitude {by.loc['high alt'].AP50_95_pct:.3f}%、low altitude {by.loc['low alt'].AP50_95_pct:.3f}%。归一化Q1 {q1.AP50_95_pct:.3f}%、Q4 {q4.AP50_95_pct:.3f}%。支持真实场景的天气和目标大小关联；没有精确FM_P映射，不做数值规则迁移，不把面积分位当VisDrone Tiny。少序列及混杂限制，夜间并不一定低于日光。
## 6. RQ4
原11个P在7% AP-only口径下，原20D COVERED {status(7,'original_20D','COVERED')}，增加可用定向训练权重后 {status(7,'expanded_20_plus_available_arms','COVERED')}。原确认Gap到Covered数量仍为{status(7,'expanded_20_plus_available_arms','confirmed_closures')}；不能把UNCERTAIN变为COVERED算作正式闭合。10%仍无确认Gap闭合。训练臂是1轮探索性继续训练，不是正式100轮。
## 7. 贡献与范围
RQ1逻辑及技术建模通过；RQ2/RQ3有参数、交互、冻结新配置及真实场景实证支持但仍部分完成；RQ4有实测收益，正式训练未完成。Short Paper突出参数可解释性、点预测误差、不确定性校准、实测失效边界和真实场景证据。研究者本人核验数值和撰写论文解释。此版本仅图表排版和事实汇总，无新测量。
来源：{source.name}，见原封存SHA256SUMS及PUBLICATION_REVISION_MANIFEST。
"""
    (out/"KEY_FINDINGS_CN.md").write_text(cn,encoding="utf-8")
    en=f"""# VM53 — key factual findings
- A and B: 100 fresh valid P each, 322,000 Test-dev image evaluations; GPU {rec['GPU_seconds']/3600:.3f} h. Same D04 and same 1,610 images; not independent images or population sampling.
- D04: {pair['total_matched_factor_contexts']} complete single-factor paired contexts, {pair['new_matched_factor_contexts']} added, 16 complete predefined triple blocks.
- B M1 RF MAE {b.loc[('M1','ORIGINAL')].MAE_pp:.3f} pp; M0 {b.loc[('M0','ORIGINAL')].MAE_pp:.3f}, M2 {b.loc[('M2','ORIGINAL')].MAE_pp:.3f}. M2 interval coverage {b.loc[('M2','ORIGINAL')].coverage90:.0%} to {b.loc[('M2','A_CALIBRATED')].coverage90:.0%} after A-only calibration, with wider intervals. M2 7% joint PASS safety improves by no longer issuing PASS, not by establishing reliable selection.
- New D04 P: {near}/200 point Tiny AP below 1%; distinct from joint Oracle.
- UAVDT supplementary COCO-style shared vehicle AP50:95 {tot.AP50_95_pct:.3f}% on 20 sequences/16,592 frames; normalized Q1–Q4 proxy, not VisDrone Tiny. No numerical cross-domain FM_P or Oracle prediction.
- RQ4: 7% AP-only coverage increased, no original confirmed gap closure; one-epoch evidence is not formal100. Original 10% reference retained.
Publication-only layout correction; archived evidence unchanged.
"""
    (out/"KEY_FINDINGS_EN.md").write_text(en,encoding="utf-8")
    manifest=dict(source_run=source.name,source_seal_sha256=sha(source/"SHA256SUMS.txt"),layout_generator_sha256=sha(Path(__file__).with_name("final_figures.py")),summary_generator_sha256=sha(Path(__file__)),source_tables={n:sha(source/n) for n in ["round_A_results.csv","round_B_results.csv","matched_factor_details.csv","prediction_regression_metrics.csv","prediction_classification_metrics.csv","severity_effects.csv","matched_triple_interactions.csv","uavdt_actual_results.csv","RQ4_GAP_PORTFOLIO_COUNTS.csv"]},scope="Layout and sourced summary only; no new experimental data")
    (out/"PUBLICATION_REVISION_MANIFEST.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.source,a.out)
