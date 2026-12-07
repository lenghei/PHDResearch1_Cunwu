"""Matched P main effects and exact four-corner interactions; no marginal causal claims."""
import argparse,itertools,json,math
from collections import defaultdict
import numpy as np
import pandas as pd
from inventory import *
PRIORITY=[("Gauss_s15","JPEG_q75"),("Gauss_s15","JPEG_q25"),("Motion_k7","Gauss_s5"),("Motion_k21","Haze_dense"),("Defocus_r3","Overexposed_mild"),("Downscale_x1_5","Underexposed_mild"),("Haze_light","JPEG_q75"),("Shot_low","Underexposed_strong")]
EPS=.5
def baseline(k,f):
    k=set(k);k.remove(f)
    if f.startswith(("Overexposed","Underexposed")) or f=="LowLight":k.add("Normal")
    return frozenset(k)
def add_level(k,f):
    k=set(k)
    if f.startswith(("Overexposed","Underexposed")) or f=="LowLight":
        if "Normal" not in k:return None
        k.remove("Normal")
    k.add(f);return frozenset(k)
def compatible(*rows):
    return len({(r.members_sha256,r.dataset_sha256,str(r.render_seed),r.bootstrap_index_content_sha256,r.image_ID_order_sha256,r.checkpoint_sha256,str(r.batch),float(r.conf),float(r.max_det),r.class_scope) for r in rows})==1
def same_runtime(*rows):return len({(r.device,r.runtime) for r in rows})==1
def ci(x):return tuple(np.quantile(x,[.025,.975])) if np.isfinite(x).all() else (np.nan,np.nan)
def effect_summary(df,keys,vals,draws,draw_key="effect_id",prefix=""):
    out=[]
    for idx,g in df.groupby(keys,sort=True,dropna=False):
        if not isinstance(idx,tuple):idx=(idx,)
        r=dict(zip(keys,idx));v=g[vals].to_numpy(float);a=np.stack([draws[x] for x in g[draw_key]])
        nctx=g.context.nunique()
        r.update(mean=float(v.mean()),median=float(np.median(v)),sd=float(v.std(ddof=1)) if len(v)>1 else np.nan,min=float(v.min()),max=float(v.max()),CI_low=ci(a.mean(axis=0))[0],CI_high=ci(a.mean(axis=0))[1],P_contexts=int(nctx),D_count=g.D.nunique(),contrast_count=len(g),P_count=len(set(itertools.chain.from_iterable(s.split(";") for s in g.P_members))),images_per_cell=1610,unique_image_population=1610,bootstrap_draws=200,CI_scope="conditional on observed contexts, paired image resampling; no P-population inference",coverage="PREFERRED" if nctx>=8 else "EXPLORATORY" if nctx>=5 else "INSUFFICIENT")
        out.append(r)
    return pd.DataFrame(out)
def loadpool(out):
    pool=read(out/"ADMITTED_CONTRAST_POOL.csv");a=np.load(out/"BOOTSTRAP_DRAWS.npz");draw=a["draws"];assert list(a["metrics"])==[t[2] for t in METRICS]
    return pool,draw
def main(out,final=False):
    pool,draw=loadpool(out);dic=read(out/"P_SEVERITY_DICTIONARY.csv");leaves=[f for f in dic.leaf if f!="Normal"];valid={frozenset(k) for k in load(U8/"FMP_BDD_CATALOG.json")["catalog"]}
    mainpool=pool[pool.cohort=="BASE4000"];allmap={d:{fs(r.p_features):r for r in g.itertuples()} for d,g in pool.groupby("D")}
    maineffects=[];pairfx=[];efdraw={};idraw={};dom=[];levelrefs=[];adjacent=[];triple=[]
    for D,mp in allmap.items():
        for k,r in mp.items():
            for leaf in sorted(k&set(leaves)):
                k0=baseline(k,leaf)
                if k0 not in mp or not compatible(mp[k0],r):continue
                z=mp[k0];ct=name(k0);member=f"{z.canonical_P};{r.canonical_P}"
                for mi,(_,_,metric) in enumerate(METRICS):
                    a=float(getattr(z,metric+"_pct"));b=float(getattr(r,metric+"_pct"));fx=b-a
                    eid=f"{D}/{r.canonical_P}/{leaf}/{metric}";dd=draw[int(r.draw_row),mi]-draw[int(z.draw_row),mi];efdraw[eid]=dd;lo,hi=ci(dd)
                    maineffects.append(dict(effect_id=eid,leaf=leaf,D=D,context=ct,P0=z.P,P1=r.P,P_members=member,P0_features=z.p_features,P1_features=r.p_features,metric=metric,AP_baseline_pct=a,AP_factor_pct=b,delta_pp=fx,retention_ratio=b/a if a>0 else np.nan,ci_low_pp=lo,ci_high_pp=hi,same_runtime_device=same_runtime(z,r),baseline_receipt=z.source_receipt_sha256,factor_receipt=r.source_receipt_sha256,scope="Exact UVL one-leaf add or illumination replacement; paired same images; cross-runtime flagged"))
            for a,b in itertools.combinations(sorted(k&set(leaves)),2):
                kA=baseline(k,b);kB=baseline(k,a)
                if a not in kA or b not in kB:continue
                k0=baseline(kA,a)
                if not all(x in mp for x in (k0,kA,kB)):continue
                z,ra,rb=mp[k0],mp[kA],mp[kB]
                if not compatible(z,ra,rb,r):continue
                context=name(k0);pids=";".join(x.canonical_P for x in (z,ra,rb,r));pair=f"{a} × {b}"
                for mi,(_,_,metric) in enumerate(METRICS):
                    y0,ya,yb,yab=[float(getattr(x,metric+"_pct")) for x in (z,ra,rb,r)]
                    y=[draw[int(x.draw_row),mi] for x in (z,ra,rb,r)]
                    eid=f"{D}/{r.canonical_P}/{a}/{b}/{metric}";i=y[3]-y[1]-y[2]+y[0];idraw[eid]=i;lo,hi=ci(i)
                    worse="A" if ya<yb else "B" if yb<ya else "TIE";d=y[3]-np.minimum(y[1],y[2]);dl,dh=ci(d)
                    inter="SYNERGISTIC" if hi<0 else "SUB_ADDITIVE" if lo>0 else "APPROX_ADDITIVE_WITHIN_0.5PP" if lo>=-EPS and hi<=EPS else "UNCERTAIN"
                    floor=("FLOOR_NEAR_ZERO" if min(ya,yb)<=.1 and yab<=.1 else "NOT_FLOOR")
                    dominance="WORSE_SINGLE_DOMINATES_WITHIN_0.5PP" if dl>=-EPS and dh<=EPS and max(ya,yb)-min(ya,yb)>EPS else "ADDITIONAL_LOSS" if dh<0 else "COMPENSATION" if dl>0 else "UNCERTAIN"
                    pairfx.append(dict(effect_id=eid,A=a,B=b,pair=pair,D=D,context=context,P0=z.P,PA=ra.P,PB=rb.P,PAB=r.P,P_members=pids,metric=metric,AP0_pct=y0,APA_pct=ya,APB_pct=yb,APAB_pct=yab,interaction_pp=yab-ya-yb+y0,ci_low_pp=lo,ci_high_pp=hi,dominance_pp=yab-min(ya,yb),dominance_ci_low_pp=dl,dominance_ci_high_pp=dh,worse_single= a if worse=="A" else b if worse=="B" else worse,interaction_class=inter,dominance_class=dominance,floor_flag=floor,same_runtime_device=same_runtime(z,ra,rb,r),source_receipts=";".join(x.source_receipt_sha256 for x in (z,ra,rb,r))))
    m=pd.DataFrame(maineffects);i=pd.DataFrame(pairfx)
    assert not m.empty and not i.empty
    save(m,out/"P_MATCHED_CONTRAST_AUDIT.csv");save(i,out/"P_PAIR_INTERACTION_DETAIL.csv")
    mt=m.query("metric=='tiny'")
    levels=[]
    for leaf in dic.leaf:
        for scope,df in [("MAIN200",mainpool),("SUPPLEMENTED_D04",pool[pool.D=="D04"])]:
            d=df[df.p_features.map(lambda x:leaf in fs(x))]
            z=mt[(mt.leaf==leaf)&(mt.D.isin(df.D.unique()))]
            # Main membership: require both endpoint IDs from same source cohort.
            pids=set(df.canonical_P);z=z.loc[z.P_members.map(lambda x:set(x.split(";"))<=pids).astype(bool)]
            ctx=z.context.nunique();levels.append(dict(scope=scope,leaf=leaf,observed_P=d.canonical_P.nunique(),D_count=d.D.nunique(),raw_prediction_records=len(d),image_evaluations=int(d.images.sum()),matched_contexts=ctx,matched_D=z.D.nunique(),matched_contrasts=len(z),valid_intervals=int(z.ci_low_pp.notna().sum()),coverage="REFERENCE" if leaf=="Normal" else "PREFERRED" if ctx>=8 else "EXPLORATORY" if ctx>=5 else "INSUFFICIENT"))
    level=pd.DataFrame(levels).merge(dic.rename(columns={"scope":"mapping_scope"}),on="leaf");save(level,out/"P_LEVEL_COVERAGE_AUDIT.csv")
    pcoverage=[]
    for a,b in itertools.combinations(leaves,2):
        f=i[(i.A==min(a,b))&(i.B==max(a,b))&(i.metric=="tiny")]
        for scope,df in [("MAIN200",mainpool),("SUPPLEMENTED_D04",pool[pool.D=="D04"])]:
            ids=set(df.canonical_P);z=f[f.D.isin(df.D.unique()) & f.P_members.map(lambda x:set(x.split(";"))<=ids).astype(bool)]
            n=z.context.nunique();pcoverage.append(dict(scope=scope,A=a,B=b,complete_contexts=n,complete_D_blocks=len(z),D_count=z.D.nunique(),coverage="PREFERRED" if n>=8 else "EXPLORATORY" if n>=5 else "INSUFFICIENT",priority=(a,b) in PRIORITY or (b,a) in PRIORITY))
    coverage=pd.DataFrame(pcoverage);save(coverage,out/"P_INTERACTION_COVERAGE_AUDIT.csv")
    s=effect_summary(m,["leaf","D","metric"],"delta_pp",efdraw);s=s.merge(dic,on="leaf")
    save(s,out/"P_FACTOR_EFFECTS.csv")
    # Paired severity curves: require all ordered nodes to share background when comparing adjacent levels.
    curves=m.groupby(["leaf","D","metric"],as_index=False).agg(baseline_mean_pct=("AP_baseline_pct","mean"),factor_mean_pct=("AP_factor_pct","mean"),retention_mean=("retention_ratio","mean"),contexts=("context","nunique"))
    curves=curves.merge(s[["leaf","D","metric","mean","CI_low","CI_high","coverage"]],on=["leaf","D","metric"]).merge(dic,on="leaf")
    save(curves,out/"P_SEVERITY_RESPONSE_CURVES.csv")
    for D,g in mt.groupby("D"):
        for (factor,branch),d in dic[dic.leaf!="Normal"].groupby(["factor","branch"]):
            d=d.sort_values("ordinal")
            for (l0,l1) in zip(d.leaf,d.leaf.iloc[1:]):
                a=g[g.leaf==l0].set_index("context");b=g[g.leaf==l1].set_index("context")
                common=a.index.intersection(b.index)
                for ctx in common:
                    x,y=a.loc[ctx],b.loc[ctx];dd=efdraw[y.effect_id]-efdraw[x.effect_id];lo,hi=ci(dd)
                    adjacent.append(dict(D=D,factor=factor,branch=branch,lower_leaf=l0,higher_leaf=l1,context=ctx,lower_pct=x.AP_factor_pct,higher_pct=y.AP_factor_pct,delta_pp=y.AP_factor_pct-x.AP_factor_pct,ci_low_pp=lo,ci_high_pp=hi,order_supported=y.AP_factor_pct<=x.AP_factor_pct,source_receipts=x.factor_receipt+";"+y.factor_receipt))
    save(pd.DataFrame(adjacent),out/"P_SEVERITY_BOUNDARIES.csv")
    ps=effect_summary(i,["A","B","pair","D","metric"],"interaction_pp",idraw)
    save(ps,out/"P_PAIR_INTERACTION_EFFECTS.csv")
    save(i.query("metric=='tiny'")[["A","B","pair","D","context","P0","PA","PB","PAB","AP0_pct","APA_pct","APB_pct","APAB_pct","interaction_pp","ci_low_pp","ci_high_pp","dominance_pp","dominance_ci_low_pp","dominance_ci_high_pp","worse_single","interaction_class","dominance_class","floor_flag","source_receipts"]],out/"P_DOMINANT_FACTOR_ANALYSIS.csv")
    save(ps.query("metric=='tiny'"),out/"P_INTERACTION_HEATMAP_DATA.csv")
    # Only discover complete three-factor blocks; do not estimate from incomplete corners.
    for D,mp in allmap.items():
        for k,r in mp.items():
            for levels3 in itertools.combinations(sorted(k&set(leaves)),3):
                corners=[]
                for n in range(4):
                    for rem in itertools.combinations(levels3,n):
                        x=k
                        for f in rem:
                            if f not in x:x=None;break
                            x=baseline(x,f)
                        if x in mp:corners.append(mp[x])
                if len(corners)==8 and len({x.canonical_P for x in corners})==8 and compatible(*corners):
                    arr=[x.tiny_pct for x in corners];bs=[draw[int(x.draw_row),0] for x in corners]
                    signs=np.array([1,-1,-1,-1,1,1,1,-1]);delta=float(np.dot(signs,arr));lo,hi=ci(np.dot(signs,bs))
                    triple.append(dict(D=D,levels=name(levels3),context=corners[-1].p_features,P_combined=r.P,interaction_pp=delta,ci_low_pp=lo,ci_high_pp=hi,source_receipts=";".join(x.source_receipt_sha256 for x in corners)))
    if not triple:triple=[dict(D="",levels="",context="",P_combined="",interaction_pp="",ci_low_pp="",ci_high_pp="",status="NO_COMPLETE_MATCHED_8_CORNER_BLOCK")]
    save(triple,out/"P_COMBINED_SEVERITY_RESULTS.csv")
    print("Main contrasts",len(m)//len(METRICS),"Four-corner blocks",len(i)//len(METRICS),"levels",level.query("scope=='SUPPLEMENTED_D04'")[["leaf","matched_contexts"]].to_dict("records"),flush=True)
    if not final:plan(out,allmap,valid,coverage,dic)
def plan(out,allmap,valid,coverage,dic):
    # Design-only stage: maximize completion of preselected interaction contexts, no AP selection.
    current=set(allmap["D04"])
    hist=read(U8/"HISTORICAL_EXPERIMENT_INDEX.csv");exposed={fs(s) for s in hist.P_features}|{fs(s) for s in read(out/"MASTER_EVIDENCE_INDEX.csv").p_features}
    selected=set();blocks=[];counts={}
    for a,b in PRIORITY:
        cand=[]
        for k in sorted(valid,key=name):
            if a not in k or b not in k:continue
            ka=baseline(k,b);kb=baseline(k,a)
            if a not in ka or b not in kb:continue
            k0=baseline(ka,a);cell={k,ka,kb,k0}
            if len(cell)!=4 or not cell<=valid:continue
            missing=cell-current
            if not missing:continue
            if len(missing)>2 or missing&exposed:continue
            cand.append((name(k0),cell))
        counts[(a,b)]=int(coverage[(coverage.scope=="SUPPLEMENTED_D04")&(((coverage.A==a)&(coverage.B==b))|((coverage.A==b)&(coverage.B==a)))].complete_contexts.iloc[0])
        blocks.extend((a,b,ct,cs) for ct,cs in cand)
    chosen=[]
    # Deficit round robin via marginal cost; do not select contexts merely for favorable AP.
    while True:
        opts=[]
        for a,b,ct,cs in blocks:
            if counts[(a,b)]>=5 or any((r["A"],r["B"],r["context"])==(a,b,ct) for r in chosen):continue
            missing=cs-current-selected
            if len(selected|missing)>40:continue
            opts.append((len(missing),counts[(a,b)],a,b,ct,sorted(missing,key=name),cs))
        if not opts:break
        n,_,a,b,ct,missing,cs=min(opts,key=lambda x:x[:5]);selected.update(missing);counts[(a,b)]+=1
        chosen.append(dict(A=a,B=b,context=ct,new_P=";".join(name(x) for x in missing),four_corners=";".join(name(x) for x in sorted(cs,key=name)),new_P_count=len(missing),projected_contexts=counts[(a,b)]))
    rows=[dict(new_P=f"S{i:03}",p_features=name(x),numeric_recipe_json=json.dumps(recipe(x,dic),sort_keys=True),P_valid=True,unexposed_known_history=True,D="D04",source="Design-only; selected by completion of matched blocks, never AP") for i,x in enumerate(sorted(selected,key=name),1)]
    save(rows if rows else [dict(new_P="",status="NO_ADDITIONS_ADMISSIBLE")],out/"MINIMAL_SUPPLEMENTAL_P_PLAN.csv")
    save(chosen if chosen else [dict(status="NO_ADDITIONS_ADMISSIBLE")],out/"MINIMAL_SUPPLEMENTAL_BLOCK_PLAN.csv")
    jsonout(out/"COVERAGE_DECISION.json",dict(candidate_new_P=len(rows),D=["D04"],projected_blocks=[dict(A=a,B=b,projected_contexts=n) for (a,b),n in counts.items()],basis="At least two existing exact corners; no AP-driven selection; frozen original P catalog; not independent validation; operational target five, not power guarantee",new_GPU=0,status="PROPOSAL_ONLY_NOT_EXECUTED"))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--final",action="store_true");q=a.parse_args();main(q.out,q.final)
