from __future__ import annotations
import argparse,json,re,hashlib
from pathlib import Path
import pandas as pd

def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+",str(s).lower()))

def main():
    ap=argparse.ArgumentParser(description="Audit a HotpotQA-style JSON before OBLIVION evaluation.")
    ap.add_argument("data")
    ap.add_argument("--out",default="results/hotpotqa_dataset_audit.csv")
    a=ap.parse_args()
    raw=json.load(open(a.data,encoding="utf8")); rows=[]
    for i,ex in enumerate(raw):
        ctx=[c for c in ex.get("context",[]) if isinstance(c,list) and len(c)==2 and isinstance(c[0],str) and isinstance(c[1],list)]
        gold=set(str(t) for t,j in ex.get("supporting_facts",[])); titles=set(c[0] for c in ctx)
        text=norm(" ".join(c[0]+" "+" ".join(map(str,c[1])) for c in ctx)); ans=norm(ex.get("answer",""))
        rows.append({"index":i,"id":ex.get("_id"),"type":ex.get("type"),"context_paragraphs":len(ctx),
            "gold_support_titles":len(gold),"gold_titles_present":len(gold & titles),"all_gold_titles_present":gold.issubset(titles),
            "answer_string_present":bool(ans and ans in text)})
    df=pd.DataFrame(rows); Path(a.out).parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.out,index=False)
    print({"records":len(df),"valid_context":int((df.context_paragraphs>=2).sum()),"all_gold_titles_present":float(df.all_gold_titles_present.mean()),
           "answer_string_present":float(df.answer_string_present.mean()),"sha256":hashlib.sha256(open(a.data,"rb").read()).hexdigest()})
if __name__=="__main__": main()
