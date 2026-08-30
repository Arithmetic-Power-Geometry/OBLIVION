from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FILES = {
    "e1_summary": RAW / "OBLIVION_E1_Oracle_Feasibility_Reported" / "e1_model_summary.csv",
    "e1_queries": RAW / "OBLIVION_E1_Oracle_Feasibility_Reported" / "e1_same_input_query_width.csv",
    "e1_runtime": RAW / "OBLIVION_E1_Oracle_Feasibility_Reported" / "e1_cpu_runtime.csv",
    "e2": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e2_main_learned_obligation.csv",
    "e3": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e3_noise_stress.csv",
    "e4e5": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e4_e5_scaling_distractors.csv",
    "e7": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e7_ablation.csv",
    "e8": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e8_natural_digits.csv",
    "e9": RAW / "OBLIVION_E2_E10_Pilot_Results_1_" / "e9_wallclock.csv",
    "digits_gate": RAW / "OBLIVION_Next_Round_Results_1_" / "natural_digits_learned_gate.csv",
    "digits_retrained": RAW / "OBLIVION_Next_Round_Results_1_" / "natural_digits_retrained_executor.csv",
    "discarded_selector": RAW / "OBLIVION_Next_Round_Results_1_" / "ambiguous_selector_diagnostic_discarded.csv",
    "multihop": RAW / "OBLIVION_Multihop_Round_Results_1_" / "multihop_main.csv",
    "multihop_noise": RAW / "OBLIVION_Multihop_Round_Results_1_" / "multihop_noise_stress.csv",
    "hotpot5": RAW / "OBLIVION_HotpotQA_Real_Microaudit_1_" / "hotpotqa_real_microaudit.csv",
    "hotpot25": RAW / "OBLIVION_HotpotQA_25_Real_Structural_Audit_1_" / "hotpotqa_25_structural_obligation_audit.csv",
    "hotpot25_stats": RAW / "OBLIVION_HotpotQA_25_Real_Structural_Audit_1_" / "hotpotqa_25_stats.csv",
    "hotpot_router_headline_archival": RAW / "HotpotQA500_Full_Audit_ARCHIVAL" / "results" / "headline_k2.csv",
    "hotpot_router_timing_archival": RAW / "HotpotQA500_Full_Audit_ARCHIVAL" / "results" / "routing_timing_all_seeds.csv",
    "hotpot_shc_amortization": RAW / "HotpotQA500_Full_Audit_ARCHIVAL" / "results" / "shc_amortization_by_model_size.csv",
    "hotpot_cvd_clean": RAW / "HotpotQA500_CVD_Clean_Audit" / "adaptive_counterfactual_5split.csv",
    "hotpot_cvd_fixed_clean": RAW / "HotpotQA500_CVD_Clean_Audit" / "fixed_budget_5split.csv",
    "distilbert_emf1_runs": RAW / "HotpotQA_DistilBERT_EMF1_Pilot" / "results" / "run_level_summary.csv",
    "distilbert_emf1_bootstrap": RAW / "HotpotQA_DistilBERT_EMF1_Pilot" / "results" / "paired_bootstrap_aggregate.csv",
    "distilbert_dataset_integrity": RAW / "HotpotQA_DistilBERT_EMF1_Pilot" / "results" / "dataset_integrity.csv",
}

def load(name: str) -> pd.DataFrame:
    if name not in FILES:
        raise KeyError(f"Unknown result set {name!r}; choose from {sorted(FILES)}")
    return pd.read_csv(FILES[name])


def available() -> list[str]:
    return sorted(FILES)
