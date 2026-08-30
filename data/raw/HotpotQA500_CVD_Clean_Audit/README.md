# OBLIVION HotpotQA-500: Counterfactual/Adaptive Audit

Dataset: 500 records; 499 usable; 406 bridge; 93 usable comparison.

Protocol: five stratified 70/30 splits. Ranker fitting and adaptive-threshold selection use training partitions only.

## Clean reimplementation results
Fixed dynamic-birth bridge complete-support: 15.90%
Fixed dynamic-birth bridge support recall: 42.79%
Adaptive counterfactual-residual bridge complete-support: 20.00%
Adaptive counterfactual-residual bridge support recall: 48.85%
Adaptive mean active paragraphs: 2.657
Adaptive active-context fraction: 26.67%

## Interpretation
The adaptive rule improves the clean reimplementation, but the absolute performance is far below the previously reported 78.20% bridge complete-support result. Therefore the earlier number must be treated as unverified until its exact code, features, split construction, and leakage controls are recovered.

## Protocol implication
The corrective audit uses held-out splits rather than tuning against the full 500-example development labels. The archival 78.20% result remains unverified until its original implementation is recovered and audited; later CVD, adaptive-budget, birth-confidence, and net-gain variants are therefore treated as separate controlled ablations.
