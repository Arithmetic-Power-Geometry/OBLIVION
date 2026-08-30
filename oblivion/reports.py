from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from .data import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"


def _mkdirs():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def build_tables() -> dict[str, Path]:
    _mkdirs()
    out = {}

    e1 = load("e1_summary")
    p = TABLES / "table_e1_oracle_feasibility.csv"; e1.to_csv(p,index=False); out[p.name]=p

    e2 = load("e2")
    t = e2.groupby("model", as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        relative_compute_mean=("relative_compute_proxy", "mean"),
        active_mean=("mean_active_tokens", "mean"),
    )
    p = TABLES / "table_e2_learned_obligation.csv"; t.to_csv(p,index=False); out[p.name]=p

    e3 = load("e3")
    t = e3.groupby(["logit_noise_sd","method"], as_index=False).agg(
        accuracy_mean=("accuracy","mean"), active_mean=("active_tokens","mean"))
    p = TABLES / "table_e3_noise.csv"; t.to_csv(p,index=False); out[p.name]=p

    sc = load("e4e5")
    t = sc.groupby(["length","model"], as_index=False).agg(
        accuracy_mean=("accuracy","mean"), compute_mean=("relative_compute","mean"), active_mean=("active_tokens","mean"))
    p = TABLES / "table_scaling.csv"; t.to_csv(p,index=False); out[p.name]=p

    mh = load("multihop")
    t = mh.groupby("method", as_index=False).agg(
        evidence_accuracy_mean=("evidence_accuracy","mean"),
        evidence_accuracy_sd=("evidence_accuracy","std"),
        active_mean=("active_sentences","mean"),
        pairwise_compute_mean=("relative_pairwise_compute","mean"))
    p = TABLES / "table_multihop.csv"; t.to_csv(p,index=False); out[p.name]=p

    dig = load("digits_retrained")
    t = pd.DataFrame([{
        "full_transformer_accuracy_mean": dig["full_transformer_acc"].mean(),
        "oblivion_accuracy_mean": dig["oblivion_retrained_acc"].mean(),
        "oblivion_relative_compute_mean": dig["relative_compute_proxy"].mean(),
        "active_pixels_mean": dig["active_pixels"].mean(),
    }])
    p = TABLES / "table_natural_digits_retrained.csv"; t.to_csv(p,index=False); out[p.name]=p

    hp = load("hotpot25")
    t = hp.groupby("type", as_index=False).agg(
        n=("id","count"),
        mean_query_named_support_recall=("query_named_support_recall","mean"),
        full_support_visible_rate=("full_support_visible_from_query","mean"),
        mean_hidden_support_titles=("hidden_support_title_count","mean"))
    overall = pd.DataFrame([{"type":"ALL","n":len(hp),
        "mean_query_named_support_recall":hp["query_named_support_recall"].mean(),
        "full_support_visible_rate":hp["full_support_visible_from_query"].mean(),
        "mean_hidden_support_titles":hp["hidden_support_title_count"].mean()}])
    t = pd.concat([t,overall],ignore_index=True)
    p = TABLES / "table_hotpot25.csv"; t.to_csv(p,index=False); out[p.name]=p

    dr=load("distilbert_emf1_runs")
    t=(dr[dr["subset"]=="answer_present_bridge"].groupby("method",as_index=False)
       .agg(n_mean=("n","mean"),EM_mean=("EM","mean"),F1_mean=("F1","mean"),active_fraction_mean=("active_fraction","mean")))
    p=TABLES/"table_distilbert_emf1.csv"; t.to_csv(p,index=False); out[p.name]=p

    integ=load("distilbert_dataset_integrity")
    t=pd.DataFrame([{
        "records":len(integ),
        "all_gold_support_titles_present_rate":integ["all_gold_titles_present"].mean(),
        "raw_answer_string_present_rate":integ["raw_answer_string_present"].mean(),
    }])
    p=TABLES/"table_hotpot_integrity.csv"; t.to_csv(p,index=False); out[p.name]=p

    cvd=load("hotpot_cvd_clean")
    t=cvd.groupby("type",as_index=False).agg(complete_mean=("complete","mean"),recall_mean=("recall","mean"),k_mean=("k","mean"),active_fraction_mean=("active_frac","mean"))
    p=TABLES/"table_cvd_clean_audit.csv"; t.to_csv(p,index=False); out[p.name]=p

    shc=load("hotpot_shc_amortization")
    p=TABLES/"table_shc_amortization.csv"; shc.to_csv(p,index=False); out[p.name]=p

    return out


def build_figures() -> dict[str, Path]:
    _mkdirs(); out={}

    e1q=load("e1_queries")
    fig,ax=plt.subplots(figsize=(6.4,4.2))
    bars=ax.bar(e1q["query"],100*e1q["oblivion_relative_compute"])
    ax.set_xlabel("Query")
    ax.set_ylabel("Relative encoder compute proxy (%)")
    ax.set_ylim(0,60)
    ax.set_title("Same input, different query: oracle-feasibility pilot")
    for b,m in zip(bars,e1q["mean_relevant_positions"]):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.2,f"{m:.2f} active",ha="center",fontsize=8)
    ax.grid(axis="y",alpha=.25); fig.tight_layout()
    p=FIGURES/"fig_e1_query_width.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    sc=load("e4e5")
    g=sc.groupby(["length","model"],as_index=False)["relative_compute"].mean()
    fig,ax=plt.subplots(figsize=(6.4,4.2))
    for name,sub in g.groupby("model"):
        ax.plot(sub["length"],100*sub["relative_compute"],marker="o",label=name)
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Relative encoder compute proxy (%)")
    ax.set_title("Distractor scaling with nine relevant tokens")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    p=FIGURES/"fig_scaling_compute.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    e3=load("e3")
    g=e3.groupby(["logit_noise_sd","method"],as_index=False)["accuracy"].mean()
    fig,ax=plt.subplots(figsize=(6.4,4.2))
    for name,sub in g.groupby("method"):
        ax.plot(sub["logit_noise_sd"],100*sub["accuracy"],marker="o",label=name)
    ax.set_xlabel("Gate-logit noise SD")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Conservative discharge under uncertainty")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    p=FIGURES/"fig_noise_robustness.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    mh=load("multihop")
    g=mh.groupby("method",as_index=False).agg(acc=("evidence_accuracy","mean"),active=("active_sentences","mean"))
    fig,ax=plt.subplots(figsize=(7.4,4.3))
    ax.scatter(g["active"],100*g["acc"],s=55)
    for _,r in g.iterrows(): ax.annotate(r["method"],(r["active"],100*r["acc"]),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.set_xlabel("Mean active sentences")
    ax.set_ylabel("Gold evidence sufficiency (%)")
    ax.set_title("Multi-hop obligation birth versus one-shot pruning")
    ax.grid(alpha=.25); fig.tight_layout()
    p=FIGURES/"fig_multihop_accuracy_width.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    dig=load("digits_retrained")
    vals=[dig["full_transformer_acc"].mean()*100,dig["oblivion_retrained_acc"].mean()*100]
    fig,ax=plt.subplots(figsize=(5.6,4.1)); ax.bar(["Full Transformer","Reduced OBLIVION"],vals)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0,100); ax.set_title("Natural-input quadrant-query pilot")
    for i,v in enumerate(vals): ax.text(i,v+1,f"{v:.2f}%",ha="center")
    fig.tight_layout(); p=FIGURES/"fig_digits_accuracy.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    hp=load("hotpot25")
    g=hp.groupby("type",as_index=False).agg(recall=("query_named_support_recall","mean"),visible=("full_support_visible_from_query","mean"))
    x=np.arange(len(g)); w=.36
    fig,ax=plt.subplots(figsize=(6.4,4.2)); ax.bar(x-w/2,100*g["recall"],w,label="Mean query-visible support recall"); ax.bar(x+w/2,100*g["visible"],w,label="Full support visible")
    ax.set_xticks(x,g["type"].str.title()); ax.set_ylabel("Percent"); ax.set_ylim(0,105); ax.set_title("Real HotpotQA structural obligation audit (n=25)"); ax.legend(); fig.tight_layout()
    p=FIGURES/"fig_hotpot_bridge_comparison.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    # Conceptual architecture drawn with matplotlib boxes.
    fig,ax=plt.subplots(figsize=(8.2,3.5)); ax.axis("off")
    boxes=[("Task / Query",.08),("Obligation\nConstructor",.27),("Live obligation\nstate $\\mathcal{O}_t$",.48),("Work /\nReason",.68),("Verify discharge\n+ SHC audit",.87)]
    for txt,x0 in boxes:
        ax.text(x0,.58,txt,ha="center",va="center",bbox=dict(boxstyle="round,pad=.5",fc="white",ec="black"),transform=ax.transAxes)
    for a,b in zip([.13,.34,.55,.75],[.21,.41,.61,.81]): ax.annotate("",xy=(b,.58),xytext=(a,.58),xycoords="axes fraction",arrowprops=dict(arrowstyle="->"))
    ax.annotate("birth $B_t$ / discharge $D_t$",xy=(.48,.40),xytext=(.87,.22),xycoords="axes fraction",arrowprops=dict(arrowstyle="->"),ha="center")
    ax.set_title("OBLIVION: obligation-bounded inference loop",pad=12)
    fig.tight_layout(); p=FIGURES/"fig_architecture.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    dr=load("distilbert_emf1_runs")
    g=(dr[dr["subset"]=="answer_present_bridge"].groupby("method",as_index=False)[["EM","F1","active_fraction"]].mean())
    order=[x for x in ["FullContext","Static2","OBLIVION2","Static3","OBLIVION3"] if x in set(g.method)]
    g=g.set_index("method").loc[order].reset_index()
    fig,ax=plt.subplots(figsize=(7.2,4.3)); x=np.arange(len(g)); w=.36
    ax.bar(x-w/2,100*g["EM"],w,label="EM"); ax.bar(x+w/2,100*g["F1"],w,label="F1")
    labels=[{"FullContext":"Exhaustive","Static2":"Static-2","OBLIVION2":"OBLIVION-2","Static3":"Static-3","OBLIVION3":"OBLIVION-3"}.get(m,m) for m in g["method"]]
    ax.set_xticks(x,labels,rotation=20); ax.set_ylabel("Answer score (%)"); ax.set_title("Frozen DistilBERT on answer-recoverable bridge questions"); ax.legend(); fig.tight_layout()
    p=FIGURES/"fig_distilbert_emf1.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    integ=load("distilbert_dataset_integrity")
    vals=[100*integ["all_gold_titles_present"].mean(),100*integ["raw_answer_string_present"].mean()]
    fig,ax=plt.subplots(figsize=(6.2,4.1)); ax.bar(["All gold support\ntitles present","Raw answer string\npresent"],vals)
    ax.set_ylabel("Records (%)"); ax.set_ylim(0,100); ax.set_title("Integrity audit of the supplied HotpotQA-500 subset")
    for i,v in enumerate(vals): ax.text(i,v+2,f"{v:.1f}%",ha="center")
    fig.tight_layout(); p=FIGURES/"fig_hotpot_integrity.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    cvd=load("hotpot_cvd_clean")
    g=cvd.groupby("type",as_index=False).agg(complete=("complete","mean"),recall=("recall","mean"),k=("k","mean"))
    fig,ax=plt.subplots(figsize=(6.6,4.2)); ax.scatter(g["k"],100*g["complete"],s=60)
    for _,r in g.iterrows(): ax.annotate(str(r["type"]),(r["k"],100*r["complete"]),xytext=(5,5),textcoords="offset points")
    ax.set_xlabel("Mean active paragraphs"); ax.set_ylabel("Complete support recovery (%)"); ax.set_title("Clean adaptive counterfactual-discharge audit"); fig.tight_layout()
    p=FIGURES/"fig_cvd_clean_audit.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    shc=load("hotpot_shc_amortization")
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    for d,sub in shc.groupby("d_model"):
        ax.plot(sub["layers"],sub["relative_total"],marker="o",label=f"d={int(d)}")
    ax.axhline(1.0,linestyle="--"); ax.set_xlabel("Downstream Transformer layers"); ax.set_ylabel("Audited OBLIVION / full-context CPU time"); ax.set_title("SHC net-gain amortization boundary"); ax.legend(); fig.tight_layout()
    p=FIGURES/"fig_shc_amortization.pdf"; fig.savefig(p); plt.close(fig); out[p.name]=p

    return out


def reproduce() -> tuple[dict[str,Path],dict[str,Path]]:
    return build_tables(), build_figures()
