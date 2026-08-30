from __future__ import annotations
import gradio as gr
import numpy as np
import pandas as pd
import json,re,shlex
from pathlib import Path
from .core import relative_encoder_compute, pairwise_proxy, net_retirement_gain
from .data import available, load


def compute_panel(full,active,gate):
    full=max(2,int(full)); active=min(max(1,int(active)),full)
    return pd.DataFrame([{ "full_units":full,"active_units":active,
        "encoder_compute_%":100*relative_encoder_compute(full,active,gate_macs=float(gate)),
        "pairwise_proxy_%":100*pairwise_proxy(full,active)}])

def discharge_panel(keep,verify,transform,cert):
    g=net_retirement_gain(keep,verify,transform)
    return {"certificate_valid":bool(cert),"net_gain":float(g),"decision":"RETIRE" if cert and g>0 else "KEEP"}

def data_panel(name):
    return load(name)

def scaling_panel(relevant,length,gate):
    relevant=max(1,int(relevant)); length=max(relevant,int(length)); active=min(relevant+1,length+1)
    return pd.DataFrame([{ "sequence_length":length,"relevant_tokens":relevant,
        "active_tokens_incl_query":active,
        "relative_encoder_compute_%":100*relative_encoder_compute(length+1,active,gate_macs=float(gate)),
        "pairwise_proxy_%":100*pairwise_proxy(length+1,active)}])

def noise_panel(noise):
    df=load("e3")
    vals=sorted(df["logit_noise_sd"].unique())
    chosen=min(vals,key=lambda x:abs(float(x)-float(noise)))
    out=df[df["logit_noise_sd"]==chosen].copy()
    return out, f"Nearest executed noise SD: {chosen:g}. These rows are fixed measurements from the bundled pilot, not interpolated values."

def birth_panel(facts,hops,active_per_hop):
    facts=max(2,int(facts)); hops=max(1,int(hops)); active=max(1,int(active_per_hop))*hops
    active=min(active,facts)
    return pd.DataFrame([{
        "context_units":facts,
        "reasoning_hops":hops,
        "active_units_proxy":active,
        "full_pairwise_%":100.0,
        "obligation_pairwise_%":100*pairwise_proxy(facts,active),
        "interpretation":"New evidence may create the next obligation; this panel is a transparent proxy, not a measured benchmark row."
    }])

def oracle_feasibility_panel():
    summary=load("e1_summary")
    queries=load("e1_queries")
    runtime=load("e1_runtime")
    note=("E1 is the reported 15,000-example oracle-retirement feasibility study. "
          "The retirement rule was supplied by the synthetic task; original sample-level predictions were not retained. "
          "Use E2/E3 for learned gating and conservative-discharge evidence.")
    return summary,queries,runtime,note

def audit_uploaded_hotpot(file_obj):
    if file_obj is None:
        return pd.DataFrame(), "Upload a HotpotQA-style JSON file."
    path=getattr(file_obj,"name",file_obj)
    raw=json.load(open(path,encoding="utf8"))
    rows=[]
    def norm(x): return " ".join(re.findall(r"[a-z0-9]+",str(x).lower()))
    for ex in raw:
        ctx=[c for c in ex.get("context",[]) if isinstance(c,list) and len(c)==2 and isinstance(c[0],str) and isinstance(c[1],list)]
        gold=set(str(t) for t,i in ex.get("supporting_facts",[])); titles=set(c[0] for c in ctx)
        text=norm(" ".join(c[0]+" "+" ".join(map(str,c[1])) for c in ctx)); ans=norm(ex.get("answer",""))
        rows.append({"id":ex.get("_id"),"type":ex.get("type"),"context_paragraphs":len(ctx),
                     "all_gold_titles_present":gold.issubset(titles),"answer_string_present":bool(ans and ans in text)})
    df=pd.DataFrame(rows)
    summary=pd.DataFrame([{
        "records":len(df),"valid_context_records":int((df.context_paragraphs>=2).sum()),
        "all_gold_titles_present_%":100*df.all_gold_titles_present.mean(),
        "answer_string_present_%":100*df.answer_string_present.mean()}])
    return summary, "This audit checks whether the requested targets are physically present before any EM/F1 claim is interpreted."

def large_benchmark_command(data_file,weights_path,vocab_path,seed,test_size,max_test):
    d=getattr(data_file,"name",data_file) if data_file is not None else "/path/to/hotpot.json"
    w=weights_path or "/path/to/model.safetensors"; v=vocab_path or "/path/to/vocab.txt"
    return ("python experiments/run_hotpotqa_distilbert.py "
            f"--data {shlex.quote(str(d))} --weights {shlex.quote(str(w))} --vocab {shlex.quote(str(v))} "
            f"--out results/distilbert_large --seed {int(seed)} --test-size {float(test_size):.3f} --max-test {int(max_test)}")

def main():
    with gr.Blocks(title="OBLIVION Laboratory") as demo:
        gr.Markdown("# OBLIVION Laboratory\n**Query-relative neural computation by verified semantic obligation retirement**\n\nExplore every bundled executed result set and transparent what-if calculations. Fixed paper measurements are never overwritten by sliders.")

        with gr.Tab("E1 oracle feasibility"):
            gr.Markdown("### Controlled 15,000-example feasibility study")
            e1s=gr.Dataframe(interactive=False,label="Model summary")
            e1q=gr.Dataframe(interactive=False,label="Same input, four queries")
            e1r=gr.Dataframe(interactive=False,label="Grouped CPU runtime")
            e1n=gr.Markdown()
            gr.Button("Load E1 reported results").click(oracle_feasibility_panel,outputs=[e1s,e1q,e1r,e1n])
        with gr.Tab("Executed results"):
            name=gr.Dropdown(choices=available(),value="e4e5",label="Executed result set")
            out=gr.Dataframe(interactive=False)
            name.change(data_panel,name,out); demo.load(data_panel,name,out)
        with gr.Tab("Compute width"):
            full=gr.Slider(2,4097,value=65,step=1,label="Full tokens/units incl. query")
            active=gr.Slider(1,4097,value=10,step=1,label="Active tokens/units incl. query")
            gate=gr.Number(value=0,label="Gate MAC overhead")
            o=gr.Dataframe(interactive=False); gr.Button("Evaluate").click(compute_panel,[full,active,gate],o)
        with gr.Tab("Distractor scaling"):
            rel=gr.Slider(1,256,value=9,step=1,label="Relevant tokens")
            length=gr.Slider(16,4096,value=128,step=16,label="Sequence length")
            gate2=gr.Number(value=0,label="Gate MAC overhead")
            o2=gr.Dataframe(interactive=False); gr.Button("Evaluate scaling point").click(scaling_panel,[rel,length,gate2],o2)
        with gr.Tab("Noise robustness"):
            noise=gr.Slider(0,2,value=0.5,step=0.05,label="Gate-logit noise SD")
            nout=gr.Dataframe(interactive=False); ntxt=gr.Markdown()
            gr.Button("Show nearest executed result").click(noise_panel,noise,[nout,ntxt])
        with gr.Tab("Verified Net Discharge"):
            keep=gr.Number(value=100,label="Future keep cost")
            verify=gr.Number(value=10,label="Verification/certification cost")
            transform=gr.Number(value=5,label="Transformation cost")
            cert=gr.Checkbox(value=True,label="Certificate valid")
            jout=gr.JSON(); gr.Button("Check retirement").click(discharge_panel,[keep,verify,transform,cert],jout)
        with gr.Tab("Obligation birth"):
            facts=gr.Slider(4,200,value=48,step=1,label="Context units")
            hops=gr.Slider(1,8,value=2,step=1,label="Reasoning hops / births")
            aph=gr.Slider(1,8,value=1,step=1,label="Active units per hop")
            bout=gr.Dataframe(interactive=False); gr.Button("Evaluate birth/death proxy").click(birth_panel,[facts,hops,aph],bout)
        with gr.Tab("Pretrained-reader pilot"):
            gr.Markdown("### Frozen DistilBERT answer-level pilot\nThe same 66.36M-parameter SQuAD-finetuned DistilBERT reader is used under different context policies. Values below are fixed executed results, not slider-generated estimates.")
            dout=gr.Dataframe(interactive=False,label="Run-level EM/F1")
            dbout=gr.Dataframe(interactive=False,label="Paired bootstrap")
            gr.Button("Load DistilBERT pilot").click(lambda:(load("distilbert_emf1_runs"),load("distilbert_emf1_bootstrap")),outputs=[dout,dbout])
        with gr.Tab("Hotpot integrity / CVD"):
            gr.Markdown("### Benchmark-integrity and clean counterfactual audit\nUse these records to distinguish headline evidence from exploratory or non-reproduced metrics.")
            integ=gr.Dataframe(interactive=False,label="Dataset integrity rows")
            cvd=gr.Dataframe(interactive=False,label="Clean adaptive-CVD split summary")
            gr.Button("Load integrity and CVD audits").click(lambda:(load("distilbert_dataset_integrity"),load("hotpot_cvd_clean")),outputs=[integ,cvd])
        with gr.Tab("Large HotpotQA / custom JSON"):
            gr.Markdown("### Scale the exact protocol\nUpload any HotpotQA-style JSON to audit target availability. For the frozen-reader benchmark, supply local DistilBERT weight/vocabulary paths; `max-test=0` means the entire held-out partition.")
            up=gr.File(label="HotpotQA-style JSON",file_types=[".json"])
            aud=gr.Dataframe(interactive=False,label="Integrity summary"); audnote=gr.Markdown()
            gr.Button("Audit uploaded JSON").click(audit_uploaded_hotpot,up,[aud,audnote])
            wp=gr.Textbox(label="Local model.safetensors path",placeholder="/path/to/model.safetensors")
            vp=gr.Textbox(label="Local vocab.txt path",placeholder="/path/to/vocab.txt")
            sd=gr.Number(value=2026,precision=0,label="Split seed")
            ts=gr.Slider(0.05,0.50,value=0.30,step=0.05,label="Held-out fraction")
            mt=gr.Number(value=0,precision=0,label="Maximum held-out examples (0 = all)")
            cmd=gr.Textbox(label="Exact reproducible command",lines=4)
            gr.Button("Build large-test command").click(large_benchmark_command,[up,wp,vp,sd,ts,mt],cmd)
        with gr.Tab("Evidence boundary"):
            gr.Markdown("**Core law:** active state represents unresolved task obligations. A state is retired only after sound discharge evidence and positive net audited benefit. New evidence can create new obligations, so $\\mathcal O_{t+1}=(\\mathcal O_t\\cup\\mathcal B_t)\\setminus\\mathcal D_t$.\n\n**Evidence boundary:** the repository now contains both structural HotpotQA audits and a short frozen-reader DistilBERT EM/F1 pilot. The latter is restricted to small disjoint held-out subsets and does not establish universal Transformer superiority. The earlier 78.20% exploratory support-completeness result is archived but excluded from primary claims because a later integrity audit showed that the sampled JSON omits many gold support paragraphs.")
    demo.launch()

if __name__=="__main__": main()
