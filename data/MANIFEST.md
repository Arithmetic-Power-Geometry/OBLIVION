# Executed Data Manifest

This release preserves all non-duplicate OBLIVION experiment families and all later audit corrections. Third-party model weights and the full HotpotQA dataset are not redistributed; scripts accept user-provided files and record checksums.

| Folder | Status | Contents |
|---|---|---|
| `OBLIVION_E1_Oracle_Feasibility_Reported` | Evidentiary controlled pilot | Original 15,000-example oracle-retirement aggregate record; no fabricated sample rows |
| `OBLIVION_E2_E10_Pilot_Results_1_` | Evidentiary pilots | Learned gate, noise, scaling, ablation, first natural-input test, wall clock |
| `OBLIVION_Next_Round_Results_1_` | Mixed | Natural-input repair and learned gate; discarded selector diagnostic retained |
| `OBLIVION_Multihop_Round_Results_1_` | Evidentiary mechanistic pilot | Multi-hop obligation birth and noise stress |
| `OBLIVION_HotpotQA_Real_Microaudit_1_` | Qualitative | Five hand-audited HotpotQA examples |
| `OBLIVION_HotpotQA_25_Real_Structural_Audit_1_` | Structural audit | 25-example bridge/comparison audit |
| `HotpotQA500_Executable_Pilot_ARCHIVAL` | Archival exploratory result | 499-example learned routing outputs. Later integrity analysis found the sampled JSON incomplete, so optimistic complete-support values are not primary manuscript evidence. |
| `HotpotQA500_Full_Audit_ARCHIVAL` | Archival + systems audit | Birth/verifier ablations, distractor scaling, negative same-encoder and reader controls, routing time, SHC amortization |
| `HotpotQA500_CVD_Clean_Audit` | Clean corrective audit | Leakage-controlled counterfactual/adaptive reimplementation; documents non-reproduction of the archival 78.20% result |
| `HotpotQA_DistilBERT_EMF1_Pilot` | Primary short answer-level pilot | Frozen DistilBERT EM/F1 predictions, three disjoint test splits, paired bootstrap, dataset-integrity audit, executable script |

## Evidence rule

The repository never upgrades an exploratory result after a later audit weakens its interpretation. The 78.20% bridge complete-support figure remains archived for traceability but is excluded from the primary claim because the original metric intersected gold support with titles actually present in an incomplete sampled context. The primary public-data result is the short frozen-reader DistilBERT answer-level pilot, explicitly limited to answer-recoverable bridge questions.
