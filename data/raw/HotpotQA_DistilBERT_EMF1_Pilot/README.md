# OBLIVION vs pretrained DistilBERT: short HotpotQA answer-level pilot

## Protocol
- Reader: `distilbert-base-uncased-distilled-squad` (66,364,418 parameters).
- Same frozen reader for FullContext, Static2, and OBLIVION2.
- Three disjoint stratified held-out sets, 20 questions each: seeds 2026, 11, 23.
- Total distinct held-out questions: 60; bridge questions: 48.
- Because the supplied 500-example file is incomplete, only 32.5% of usable records contain every gold supporting title in their context. The primary answer-presence bridge diagnostic therefore contains 28 questions whose answer string is available in the supplied context.
- No test labels are used by the DistilBERT reader. The lightweight routing models are fit on the corresponding training partition.

## Mean across the three disjoint held-out runs: answer-present bridge questions
- FullContext: EM 0.1090, F1 0.2331, active fraction 1.0000.
- Static2: EM 0.2664, F1 0.4281, active fraction 0.1486.
- OBLIVION2: EM 0.3384, F1 0.5247, active fraction 0.1566.

Pooled paired bootstrap on the 28 answer-present bridge questions:
- OBLIVION2 − FullContext F1: +0.2919,
  95% CI [0.0899,
  0.4895].
- OBLIVION2 − Static2 F1: +0.1030,
  95% CI [-0.0190,
  0.2387].

## Interpretation
This pilot shows that OBLIVION-selected context can improve the answer EM/F1 of the SAME pretrained DistilBERT QA reader on a small, answer-recoverable bridge subset while using about 16% of the paragraph-token context. The improvement over FullContext is positive in the pooled bootstrap; the improvement over Static2 is positive in mean F1 but its 95% interval includes zero.

This does **not** establish general superiority over Transformers. The reader is SQuAD-finetuned rather than HotpotQA-finetuned, the answer-valid bridge subset is only 28 questions, and the supplied sampled JSON omits many gold support paragraphs. Use this result as a short pretrained-reader pilot, not as the final Q1 headline.
