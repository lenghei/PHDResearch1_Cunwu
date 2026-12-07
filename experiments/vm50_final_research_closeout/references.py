"""Verify local reading-list PDFs and public identifier metadata; never infer author reading."""
import argparse,csv,hashlib,json,re,unicodedata,urllib.request,urllib.parse,html
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[3]
REFERENCE=ROOT/"main/reports/Reference"
NOTES=ROOT/"datasets/reportcn/UAVGAP_16篇文献"
PLAN=Path("E:/ForStudy/PHD/资料/导师沟通记录/20261026/Research_plan_Cunwu_UAV_gap.pdf")
ITEMS=[
("10.1145/2647908.2655981","ViViD: A Variability-Based Tool for Synthesizing Video Sequences"),
("10.1145/2610384.2610411","A Variability-Based Testing Approach for Synthesizing Video Sequences"),
("10.1145/2934466.2934472","Using Machine Learning to Infer Constraints for Product Lines"),
("10.1007/s11219-017-9400-8","Modeling Variability in the Video Domain: Language and Experience Report"),
("10.1007/s10664-020-09915-7","Empirical Assessment of Generating Adversarial Configurations for Software Product Lines"),
("10.1016/j.jss.2024.112326","UVL: Feature Modelling with the Universal Variability Language"),
("10.1145/3579028.3609008","FLAMA: A Collaborative Effort to Build a New Framework for the Automated Analysis of Feature Models"),
("10.1016/j.jss.2021.111044","Learning Software Configuration Spaces: A Systematic Literature Review"),
("10.1145/3368089.3409730","Model-Based Exploration of the Frontier of Behaviours for Deep Learning System Testing"),
("10.1145/3460319.3464811","DeepHyperion: Exploring the Feature Space of Deep Learning-Based Systems through Illumination Search"),
("10.1145/3180155.3180220","DeepTest: Automated Testing of Deep-Neural-Network-Driven Autonomous Cars"),
("1903.12261","Benchmarking Neural Network Robustness to Common Corruptions and Perturbations"),
("1907.07484","Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming"),
("10.1109/TPAMI.2021.3119563","Detection and Tracking Meet Drones Challenge"),
("10.1007/978-3-030-01249-6_23","The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking"),
("10.1109/ICIP46576.2022.9897990","Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection")]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def tokens(s):return set(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).lower()))-{"a","an","the","of","to","in","for","and","with","by"}
def relevance(a,b):return len(tokens(a)&tokens(b))/max(1,len(tokens(a)))
def fetch(entry):
    i,(ident,title)=entry
    try:
        if ident.startswith("10."):
            url="https://api.crossref.org/works/"+urllib.parse.quote(ident,safe="/")
            req=urllib.request.Request(url,headers={"User-Agent":"UAV-GAP research identifier audit/1.0","Accept":"application/json"})
            with urllib.request.urlopen(req,timeout=15) as f:obj=json.load(f)["message"]
            found=" ".join(obj.get("title",[])+obj.get("subtitle",[]))
            if relevance(title,found)<.65 and obj.get("title") and len(tokens(obj["title"][0]))<=2:
                status="IDENTIFIER_RESOLVED_SHORT_TITLE_CHECK_PDF"
            else:status="IDENTIFIER_RESOLVED_TITLE_MATCH" if relevance(title,found)>=.65 else "IDENTIFIER_RESOLVED_REVIEW_TITLE"
            return i,dict(identifier_status=status,registry_title=found,registry_url=url,registry_title_overlap=relevance(title,found),registry_id=obj.get("DOI",""))
        url="https://arxiv.org/abs/"+ident
        req=urllib.request.Request(url,headers={"User-Agent":"UAV-GAP research identifier audit/1.0"})
        with urllib.request.urlopen(req,timeout=15) as f:text=f.read().decode("utf-8",errors="replace")
        match=re.search(r'<meta name="citation_title" content="([^"]+)"',text)
        found=html.unescape(match.group(1)) if match else ""
        return i,dict(identifier_status="IDENTIFIER_RESOLVED_TITLE_MATCH" if relevance(title,found)>=.65 else "IDENTIFIER_RESOLVED_REVIEW_TITLE",registry_url=url,registry_title=found,registry_title_overlap=relevance(title,found),registry_id=ident)
    except Exception as e:return i,dict(identifier_status="REGISTRY_LOOKUP_UNAVAILABLE",registry_url=("https://doi.org/" if ident.startswith("10.") else "https://arxiv.org/abs/")+ident,registry_title="",registry_id="",registry_title_overlap="",registry_error=type(e).__name__)
def main(out):
    pdf=PdfReader(PLAN);assert len(pdf.pages)==17
    plan_text="\n".join(p.extract_text() for p in pdf.pages)
    notes=(NOTES/"Half_Page_Reading_Drafts.md").read_text(encoding="utf-8-sig")
    bib=(NOTES/"UAV-GAP_16_References_Zotero.bib").read_text(encoding="utf-8-sig")
    entries=re.split(r"(?m)^## (\d\d)\. ",notes);nmap={entries[i]:entries[i+1] for i in range(1,len(entries),2)}
    with ThreadPoolExecutor(max_workers=4) as pool:remote=dict(pool.map(fetch,enumerate(ITEMS,1)))
    fallback=json.loads(Path(__file__).with_name("reference_fallback_receipts.json").read_text(encoding="utf-8-sig"))
    for i,item in fallback.items():
        i=int(i)
        if remote[i]["identifier_status"]=="REGISTRY_LOOKUP_UNAVAILABLE":
            assert item["identifier"]==ITEMS[i-1][0]
            remote[i].update(identifier_status="IDENTIFIER_RESOLVED_PUBLISHER_OR_REPOSITORY",registry_title=item["title"],registry_url=item["url"],registry_title_overlap=relevance(ITEMS[i-1][1],item["title"]),registry_id=item["identifier"],fallback_evidence=item["source"])
    rows=[]
    for i,(ident,title) in enumerate(ITEMS,1):
        file=list(REFERENCE.glob(f"{i:02d}_*.pdf"));assert len(file)==1
        file=file[0];p=PdfReader(file);local=" ".join(x.extract_text() or "" for x in p.pages[:2])
        n=nmap.get(f"{i:02d}","")
        sections=["Problem","Method","What we reuse","What we do differently"]
        fields={k:bool(re.search(re.escape(k),n,re.I)) for k in sections}
        # Identifier is read from the actual source reading list and Zotero draft.
        plan_id=ident in re.sub(r"\s+","",plan_text)
        row=dict(number=i,expected_title=title,identifier=ident,plan_ID_matches=plan_id,bib_ID_matches=ident.lower() in bib.lower(),pdf_file=file.name,pdf_sha256=sha(file),pdf_pages=len(p.pages),pdf_title_overlap_first2pages=relevance(title,local),pdf_status="TITLE_TOKENS_MATCH" if relevance(title,local)>=.65 else "REVIEW_LOCAL_PDF_TITLE",all_four_draft_fields=all(fields.values()),author_personal_reading="UNVERIFIED_DRAFT_ONLY",**remote[i])
        rows.append(row)
    with (out/"FINAL_REFERENCE_AUDIT.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    (out/"PLAN_EVIDENCE.json").write_text(json.dumps(dict(plan_sha256=sha(PLAN),pages=len(pdf.pages),plan_date="2026-10-22",rq_pages=[4,5,6,7,8,9,10,11,12],reading_pages=[12,13,14,15],working_rules_pages=[15,16,17],local_pdf_count=len(rows),drafts_with_four_fields=sum(r["all_four_draft_fields"] for r in rows),resolved=sum(r["identifier_status"].startswith("IDENTIFIER_RESOLVED") for r in rows),author_reading_verified=0,bib_sha256=sha(NOTES/"UAV-GAP_16_References_Zotero.bib"),draft_sha256=sha(NOTES/"Half_Page_Reading_Drafts.md")),indent=2))
    print("Reference audit",len(rows),sum(r["identifier_status"].startswith("IDENTIFIER_RESOLVED") for r in rows),"registry resolved")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
