
import os,json,re,math,time,random,string,unicodedata,hashlib,argparse
import numpy as np,pandas as pd,torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from safetensors.torch import load_file
from collections import Counter

ap=argparse.ArgumentParser(description="Run the frozen DistilBERT reader with full, static, and OBLIVION context policies.")
ap.add_argument("--data",required=True,help="HotpotQA-style JSON file")
ap.add_argument("--weights",required=True,help="distilbert-base-uncased-distilled-squad model.safetensors")
ap.add_argument("--vocab",required=True,help="DistilBERT vocab.txt")
ap.add_argument("--out",required=True,help="Output directory")
ap.add_argument("--seed",type=int,default=2026)
ap.add_argument("--test-size",type=float,default=0.30)
ap.add_argument("--max-test",type=int,default=0,help="0 means all held-out examples")
ap.add_argument("--threads",type=int,default=8)
args=ap.parse_args()
DATA=args.data; WEIGHTS=args.weights; VOCAB=args.vocab; OUT=args.out
os.makedirs(OUT,exist_ok=True)
torch.set_num_threads(max(1,args.threads))

# data
raw=json.load(open(DATA,encoding="utf8"))
def clean_context(ex): return [c for c in ex.get("context",[]) if isinstance(c,list) and len(c)==2 and isinstance(c[0],str) and isinstance(c[1],list)]
def valid_ex(ex): return len(clean_context(ex))>=2 and isinstance(ex.get("supporting_facts"),list)
data=[x for x in raw if valid_ex(x)]
def para_text(c): return c[0]+" "+" ".join(map(str,c[1]))
def support_titles(ex): return set(str(t) for t,i in ex["supporting_facts"])
def norm_text(s):
    s=str(s).lower();s=re.sub(r"[^a-z0-9\s]"," ",s);return " ".join(s.split())
def token_count_text(s): return len(re.findall(r"\w+",str(s)))
def title_mention(title,text):
    nt=norm_text(title); nx=norm_text(text); return int(len(nt)>=3 and nt in nx)
def lexical_overlap(a,b):
    A=set(norm_text(a).split());B=set(norm_text(b).split())
    return len(A&B)/math.sqrt(len(A)*len(B)) if A and B else 0.
def make_para_rows(examples):
    rows=[]
    for ei,ex in enumerate(examples):
        g=support_titles(ex);q=ex["question"]
        for pi,c in enumerate(clean_context(ex)):
            title=c[0];txt=para_text(c);rows.append((ei,pi,title,txt,q,int(title in g)))
    return rows
def build_models(train_ex):
    rows=make_para_rows(train_ex); corpus=[r[3] for r in rows]+[e["question"] for e in train_ex]
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,sublinear_tf=True);vec.fit(corpus)
    Xp=vec.transform([r[3] for r in rows]);Xq=vec.transform([r[4] for r in rows]);sims=np.asarray(Xp.multiply(Xq).sum(axis=1)).ravel()
    feats=[];y=[]
    for sim,r in zip(sims,rows):
        _,_,title,txt,q,label=r;feats.append([sim,lexical_overlap(q,title),lexical_overlap(q,txt),title_mention(title,q),math.log1p(token_count_text(txt))]);y.append(label)
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=0));clf.fit(np.array(feats),np.array(y));return vec,clf
def base_scores(ex,vec,clf):
    ctx=clean_context(ex);q=ex["question"];texts=[para_text(c) for c in ctx];titles=[c[0] for c in ctx]
    Xp=vec.transform(texts);Xq=vec.transform([q]);sims=np.asarray(Xp.multiply(Xq).sum(axis=1)).ravel()
    F=np.array([[sims[i],lexical_overlap(q,titles[i]),lexical_overlap(q,texts[i]),title_mention(titles[i],q),math.log1p(token_count_text(texts[i]))] for i in range(len(ctx))])
    return clf.predict_proba(F)[:,1]
def build_secondhop_model(train_ex,vec,clf):
    feats=[];y=[]
    for ex in train_ex:
        ctx=clean_context(ex);scores=base_scores(ex,vec,clf);titles=[c[0] for c in ctx];texts=[para_text(c) for c in ctx];gold=support_titles(ex);X=vec.transform(texts)
        for first in [i for i,t in enumerate(titles) if t in gold]:
            ft=texts[first];sims=np.asarray(X.multiply(X[first]).sum(axis=1)).ravel()
            for j in range(len(titles)):
                if j==first:continue
                feats.append([scores[j],title_mention(titles[j],ft),lexical_overlap(titles[j],ft),sims[j],lexical_overlap(texts[j],ft),title_mention(titles[j],ex["question"])]);y.append(int(titles[j] in gold))
    clf2=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=1));clf2.fit(np.array(feats),np.array(y));return clf2
def learned_rank(ex,vec,clf): return list(np.argsort(-base_scores(ex,vec,clf)))
def oblivion_rank(ex,vec,clf,clf2):
    ctx=clean_context(ex);base=base_scores(ex,vec,clf);titles=[c[0] for c in ctx];texts=[para_text(c) for c in ctx]
    first=int(np.argmax(base));rank=[first];rem=[j for j in range(len(ctx)) if j!=first];X=vec.transform(texts)
    while rem:
        a=rank[-1];ft=texts[a];sims=np.asarray(X.multiply(X[a]).sum(axis=1)).ravel()
        F2=[[base[j],title_mention(titles[j],ft),lexical_overlap(titles[j],ft),sims[j],lexical_overlap(texts[j],ft),title_mention(titles[j],ex["question"])] for j in rem]
        p=clf2.predict_proba(np.array(F2))[:,1];j=rem[int(np.argmax(p))];rank.append(j);rem.remove(j)
    return rank

# split
labels=[x["type"] for x in data];tri,tei=train_test_split(np.arange(len(data)),test_size=args.test_size,random_state=args.seed,stratify=labels)
train=[data[i] for i in tri];test=[data[i] for i in tei]
if args.max_test and args.max_test>0: test=test[:args.max_test]
vec,clf=build_models(train);clf2=build_secondhop_model(train,vec,clf)
ranks={"Static2":[learned_rank(e,vec,clf) for e in test],"OBLIVION2":[oblivion_rank(e,vec,clf,clf2) for e in test]}
ranks["Static3"]=ranks["Static2"];ranks["OBLIVION3"]=ranks["OBLIVION2"]

# WordPiece
vocab_list=[x.rstrip("\n") for x in open(VOCAB,encoding="utf8")]; vocab={w:i for i,w in enumerate(vocab_list)}
def ws(c):return c in " \t\n\r" or unicodedata.category(c)=="Zs"
def ctrl(c):return c not in "\t\n\r" and unicodedata.category(c) in ("Cc","Cf")
def punc(c):
    cp=ord(c);return (33<=cp<=47) or (58<=cp<=64) or (91<=cp<=96) or (123<=cp<=126) or unicodedata.category(c).startswith("P")
def basic(text):
    text="".join(" " if ws(c) else c for c in str(text) if not ctrl(c) and ord(c) not in (0,0xfffd))
    out=[]
    for token in text.strip().split():
        token="".join(c for c in unicodedata.normalize("NFD",token.lower()) if unicodedata.category(c)!="Mn")
        buf=""
        for c in token:
            if punc(c):
                if buf:out.append(buf);buf=""
                out.append(c)
            else:buf+=c
        if buf:out.append(buf)
    return out
def wp(tok):
    if len(tok)>100:return ["[UNK]"]
    out=[];start=0
    while start<len(tok):
        end=len(tok);cur=None
        while start<end:
            sub=tok[start:end] if start==0 else "##"+tok[start:end]
            if sub in vocab:cur=sub;break
            end-=1
        if cur is None:return ["[UNK]"]
        out.append(cur);start=end
    return out
def tokenize(text):
    z=[]
    for t in basic(text):z.extend(wp(t))
    return z
def detok(ts):
    out=[]
    for t in ts:
        if t.startswith("##") and out:out[-1]+=t[2:]
        elif t in ("[CLS]","[SEP]","[PAD]"):pass
        elif len(t)==1 and punc(t) and out:out[-1]+=t
        else:out.append(t)
    return " ".join(out)
def make_windows(q,ctx,maxseq=192,stride=72):
    qt=tokenize(q)[:40];ct=tokenize(ctx);maxc=maxseq-len(qt)-3;wins=[];st=0
    while True:
        ch=ct[st:st+maxc]; toks=["[CLS]"]+qt+["[SEP]"]+ch+["[SEP]"]; ids=[vocab.get(t,100) for t in toks]; cs=len(qt)+2;ce=cs+len(ch)-1
        wins.append((ids,toks,cs,ce))
        if st+maxc>=len(ct):break
        st+=min(stride,maxc)
    return wins

# model
sd=load_file(WEIGHTS)
class Att(nn.Module):
    def __init__(self,p):
        super().__init__();self.h=12;self.dh=64
        self.q=nn.Linear(768,768);self.k=nn.Linear(768,768);self.v=nn.Linear(768,768);self.o=nn.Linear(768,768)
        for a,n in [(self.q,"q_lin"),(self.k,"k_lin"),(self.v,"v_lin"),(self.o,"out_lin")]:
            a.weight.data.copy_(sd[p+n+".weight"]);a.bias.data.copy_(sd[p+n+".bias"])
    def forward(self,x,m):
        B,L,D=x.shape
        q=self.q(x).view(B,L,12,64).transpose(1,2);k=self.k(x).view(B,L,12,64).transpose(1,2);v=self.v(x).view(B,L,12,64).transpose(1,2)
        s=q@k.transpose(-2,-1)/8.;s=s.masked_fill(~m[:,None,None,:],-1e4);a=torch.softmax(s,-1);y=(a@v).transpose(1,2).contiguous().view(B,L,D);return self.o(y)
class Block(nn.Module):
    def __init__(self,i):
        super().__init__();p=f"distilbert.transformer.layer.{i}."
        self.a=Att(p+"attention.");self.ln1=nn.LayerNorm(768,eps=1e-12);self.ln2=nn.LayerNorm(768,eps=1e-12);self.f1=nn.Linear(768,3072);self.f2=nn.Linear(3072,768)
        self.ln1.weight.data.copy_(sd[p+"sa_layer_norm.weight"]);self.ln1.bias.data.copy_(sd[p+"sa_layer_norm.bias"])
        self.ln2.weight.data.copy_(sd[p+"output_layer_norm.weight"]);self.ln2.bias.data.copy_(sd[p+"output_layer_norm.bias"])
        self.f1.weight.data.copy_(sd[p+"ffn.lin1.weight"]);self.f1.bias.data.copy_(sd[p+"ffn.lin1.bias"]);self.f2.weight.data.copy_(sd[p+"ffn.lin2.weight"]);self.f2.bias.data.copy_(sd[p+"ffn.lin2.bias"])
    def forward(self,x,m):x=self.ln1(x+self.a(x,m));return self.ln2(x+self.f2(F.gelu(self.f1(x))))
class QA(nn.Module):
    def __init__(self):
        super().__init__();self.w=nn.Embedding(30522,768);self.p=nn.Embedding(512,768);self.ln=nn.LayerNorm(768,eps=1e-12);self.bs=nn.ModuleList([Block(i) for i in range(6)]);self.qa=nn.Linear(768,2)
        self.w.weight.data.copy_(sd["distilbert.embeddings.word_embeddings.weight"]);self.p.weight.data.copy_(sd["distilbert.embeddings.position_embeddings.weight"])
        self.ln.weight.data.copy_(sd["distilbert.embeddings.LayerNorm.weight"]);self.ln.bias.data.copy_(sd["distilbert.embeddings.LayerNorm.bias"]);self.qa.weight.data.copy_(sd["qa_outputs.weight"]);self.qa.bias.data.copy_(sd["qa_outputs.bias"])
    def forward(self,x,m):
        z=self.ln(self.w(x)+self.p(torch.arange(x.shape[1])[None,:]))
        for b in self.bs:z=b(z,m.bool())
        o=self.qa(z);return o[:,:,0],o[:,:,1]
model=QA().eval()

# assemble windows
windows=[];meta=[]
for ei,ex in enumerate(test):
    for pi,c in enumerate(clean_context(ex)):
        for w in make_windows(ex["question"],para_text(c)):
            windows.append(w);meta.append((ei,pi))
# infer
preds=[];BATCH=16;t0=time.perf_counter()
with torch.inference_mode():
    for bi in range(0,len(windows),BATCH):
        b=windows[bi:bi+BATCH];L=max(len(w[0]) for w in b);x=torch.zeros(len(b),L,dtype=torch.long);m=torch.zeros(len(b),L,dtype=torch.long)
        for i,w in enumerate(b):x[i,:len(w[0])]=torch.tensor(w[0]);m[i,:len(w[0])]=1
        sl,el=model(x,m)
        for i,w in enumerate(b):
            cs,ce=w[2],w[3];s=sl[i,cs:ce+1];e=el[i,cs:ce+1];si=torch.topk(s,min(8,len(s))).indices.tolist();ej=torch.topk(e,min(8,len(e))).indices.tolist();best=(-1e30,cs,cs)
            for a in si:
                for z in ej:
                    if z>=a and z-a+1<=20:
                        sc=float(s[a]+e[z])
                        if sc>best[0]:best=(sc,cs+a,cs+z)
            preds.append((best[0],detok(w[1][best[1]:best[2]+1])))
runtime=time.perf_counter()-t0
para_pred={}
for key,pr in zip(meta,preds):
    if key not in para_pred or pr[0]>para_pred[key][0]:para_pred[key]=pr

# metrics
def normalize_answer(s):
    def rm_articles(t):return re.sub(r"\b(a|an|the)\b"," ",t)
    def rm_punc(t):return "".join(ch for ch in t if ch not in string.punctuation)
    return " ".join(rm_articles(rm_punc(str(s).lower())).split())
def em(pred,gold):return float(normalize_answer(pred)==normalize_answer(gold))
def f1(pred,gold):
    p=normalize_answer(pred).split();g=normalize_answer(gold).split()
    if not p or not g:return float(p==g)
    common=Counter(p)&Counter(g);n=sum(common.values())
    if n==0:return 0.
    pr=n/len(p);rc=n/len(g);return 2*pr*rc/(pr+rc)
def choose(ei,inds):
    cand=[para_pred[(ei,pi)] for pi in inds if (ei,pi) in para_pred]
    return max(cand,key=lambda x:x[0])[1] if cand else ""
rows=[]
for ei,ex in enumerate(test):
    ctx=clean_context(ex);full=list(range(len(ctx)))
    methods={"FullContext":full,"Static2":ranks["Static2"][ei][:2],"OBLIVION2":ranks["OBLIVION2"][ei][:2],
             "Static3":ranks["Static3"][ei][:3],"OBLIVION3":ranks["OBLIVION3"][ei][:3]}
    fulltxt=normalize_answer(" ".join(para_text(c) for c in ctx));answer_present=normalize_answer(ex["answer"]) in fulltxt
    for name,inds2 in methods.items():
        pred=choose(ei,inds2);sel_tokens=sum(len(tokenize(para_text(ctx[j]))) for j in inds2);full_tokens=sum(len(tokenize(para_text(c))) for c in ctx)
        rows.append([ex["_id"],ex["type"],ex["answer"],answer_present,name,pred,em(pred,ex["answer"]),f1(pred,ex["answer"]),len(inds2),sel_tokens,full_tokens,sel_tokens/full_tokens])
df=pd.DataFrame(rows,columns=["id","type","gold","answer_present","method","prediction","em","f1","active_paragraphs","active_tokens","full_tokens","active_fraction"])
df.to_csv(os.path.join(OUT,"answer_predictions.csv"),index=False)
summ=df.groupby(["method","type"]).agg(n=("id","count"),EM=("em","mean"),F1=("f1","mean"),active_frac=("active_fraction","mean")).reset_index()
summ2=df[df.answer_present].groupby(["method","type"]).agg(n=("id","count"),EM=("em","mean"),F1=("f1","mean"),active_frac=("active_fraction","mean")).reset_index()
summ.to_csv(os.path.join(OUT,"summary_all_test.csv"),index=False);summ2.to_csv(os.path.join(OUT,"summary_answer_present.csv"),index=False)

# paired bootstrap OBLIVION2 vs FullContext and Static2 on answer-present bridge subset
rng=np.random.default_rng(args.seed);boot=[]
wide=df[(df.answer_present)&(df.type=="bridge")].pivot(index="id",columns="method",values="f1").dropna()
for b in range(5000):
    idx=rng.integers(0,len(wide),len(wide));s=wide.iloc[idx]
    boot.append([float((s["OBLIVION2"]-s["FullContext"]).mean()),float((s["OBLIVION2"]-s["Static2"]).mean())])
boot=np.array(boot)
ci={"OBLIVION2_minus_FullContext_F1":{"mean":float((wide["OBLIVION2"]-wide["FullContext"]).mean()),"ci95":[float(np.quantile(boot[:,0],.025)),float(np.quantile(boot[:,0],.975))]},
    "OBLIVION2_minus_Static2_F1":{"mean":float((wide["OBLIVION2"]-wide["Static2"]).mean()),"ci95":[float(np.quantile(boot[:,1],.025)),float(np.quantile(boot[:,1],.975))]}}
json.dump(ci,open(os.path.join(OUT,"paired_bootstrap.json"),"w"),indent=2)

# support audit without intersecting missing gold titles
support_rows=[]
for ei,ex in enumerate(test):
    titles=[c[0] for c in clean_context(ex)];gold=support_titles(ex)
    for name,r,k in [("Static2",ranks["Static2"][ei],2),("OBLIVION2",ranks["OBLIVION2"][ei],2),("Static3",ranks["Static3"][ei],3),("OBLIVION3",ranks["OBLIVION3"][ei],3)]:
        sel=set(titles[j] for j in r[:k]);tp=len(sel&gold);rec=tp/len(gold);comp=float(gold.issubset(sel))
        support_rows.append([ex["_id"],ex["type"],name,rec,comp,len(gold&set(titles)),len(gold)])
sp=pd.DataFrame(support_rows,columns=["id","type","method","support_recall","complete_support","gold_titles_present","gold_titles_total"]);sp.to_csv(os.path.join(OUT,"support_audit_strict.csv"),index=False)

metaout={"dataset_raw":len(raw),"dataset_valid":len(data),"test_n":len(test),"seed":args.seed,"reader":"distilbert-base-uncased-distilled-squad","reader_params":sum(p.numel() for p in model.parameters()),"reader_runtime_sec_all_paragraphs":runtime,"windows":len(windows),"answer_present_test":int(df[df.method=="FullContext"].answer_present.sum()),"note":"HotpotQA 500 sample is incomplete: many gold support titles are absent from contexts. Strict support metrics do NOT intersect gold with present titles."}
json.dump(metaout,open(os.path.join(OUT,"metadata.json"),"w"),indent=2)
print(summ.round(4).to_string(index=False))
print("\nANSWER-PRESENT ONLY\n",summ2.round(4).to_string(index=False))
print("\nCI",ci)
print("\nmeta",metaout)
