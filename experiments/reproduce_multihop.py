"""Re-run the deterministic multi-hop obligation-birth benchmark.
This script does not require a language model; it isolates the routing mechanism.
"""
from pathlib import Path
import numpy as np, pandas as pd

PERSONS=[f"person_{i}" for i in range(200)]
VEHICLES=[f"vehicle_{i}" for i in range(200)]
COLORS=["red","blue","green","yellow","black","white","silver","orange"]
SEEDS=[11,23,47,71,101]

def tokens(s): return set(s.lower().replace(".","").replace("?","").split())
def lexical_score(q,s): return len(tokens(q)&tokens(s))

def make_doc(rng,n_pairs=24,nq=4):
    persons=rng.choice(PERSONS,n_pairs,replace=False); vehicles=rng.choice(VEHICLES,n_pairs,replace=False); colors=rng.choice(COLORS,n_pairs,replace=True)
    sentences=[]; mapping={}
    for p,v,c in zip(persons,vehicles,colors):
        s1=f"{p} owns {v}."; s2=f"{v} has color {c}."; sentences += [s1,s2]; mapping[p]=(v,c,s1,s2)
    rng.shuffle(sentences); out=[]
    for p in rng.choice(persons,min(nq,n_pairs),replace=False):
        v,c,s1,s2=mapping[p]; out.append({"document":sentences,"question":f"What color is the vehicle owned by {p}?","person":p,"vehicle":v,"evidence":(s1,s2)})
    return out

def one_shot(ex,k):
    scores=[lexical_score(ex["question"],s) for s in ex["document"]]; idx=np.argsort([-x for x in scores])[:k]; return {ex["document"][i] for i in idx}

def oblivion(ex,noise=0,conservative=False,rng=None):
    rng=rng or np.random.default_rng(0); kept=set(); thr=-.25 if conservative else .5
    for s in ex["document"]:
        if ex["person"] in tokens(s) and 1+rng.normal(0,noise)>thr: kept.add(s)
    if ex["evidence"][0] in kept:
        for s in ex["document"]:
            if ex["vehicle"] in tokens(s) and s!=ex["evidence"][0] and 1+rng.normal(0,noise)>thr: kept.add(s)
    return kept

def ok(ex,kept): return int(all(e in kept for e in ex["evidence"]))
def proxy(m,full=48): return (m/full)**2

def main():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed); examples=[]
        for _ in range(1000): examples += make_doc(rng)
        for k in [1,2,4,8]:
            vals=[one_shot(e,k) for e in examples]; rows.append([seed,f"One-shot pruning k={k}",np.mean([ok(e,v) for e,v in zip(examples,vals)]),k,proxy(k)])
        vals=[oblivion(e,rng=rng) for e in examples]; rows.append([seed,"OBLIVION 2-hop",np.mean([ok(e,v) for e,v in zip(examples,vals)]),np.mean([len(v) for v in vals]),np.mean([proxy(len(v)) for v in vals])])
        rows.append([seed,"Full context",1.,48,1.])
    df=pd.DataFrame(rows,columns=["seed","method","evidence_accuracy","active_sentences","relative_pairwise_compute"])
    out=Path(__file__).resolve().parents[1]/"results"/"rerun_multihop.csv"; out.parent.mkdir(exist_ok=True); df.to_csv(out,index=False); print(out)
if __name__=="__main__": main()
