# OBLIVION HotpotQA-500 executable pilot

## Dataset and protocol
- Input: user-supplied `dev_500_sampled.json`
- SHA-256: da8b8bcc55bba87ac5938ceea39fc56d5a74b0234ce2d502665edbfca89e505d
- Raw examples: 500
- Structurally valid examples used: 499 (excluded index [436])
- Types: {'bridge': 406, 'comparison': 93}
- Five repeated stratified splits: seeds [11, 23, 47, 71, 101]; 70% train, 30% held-out test.
- This is a real executable HotpotQA retrieval/evidence pilot, not the earlier hand structural audit.

## Systems
1. TF-IDF static retrieval.
2. LearnedPruning: trained one-shot paragraph relevance scorer.
3. OBLIVION: trained first-hop scorer plus trained second-hop dynamic reranker whose features include
   whether a candidate title is exposed by already selected evidence, modeling obligation birth.

## Headline fixed-budget result (k=2 paragraphs)
Bridge questions:
- LearnedPruning complete-support: 0.7361
- OBLIVION complete-support: 0.7820
- Absolute gain: 0.0459
- LearnedPruning support recall: 0.6975
- OBLIVION support recall: 0.7221
- LearnedPruning pairwise token proxy: 0.0286
- OBLIVION pairwise token proxy: 0.0298

Paired across five split seeds, bridge complete-support gain had paired-t p≈
0.001705.
With only five splits, Wilcoxon p=0.0625;
treat inference as pilot-scale.

At >=80% overall complete-support coverage:
- LearnedPruning first reaches the target at k=3, pairwise token proxy ~0.0680.
- OBLIVION reaches it at k=2, pairwise token proxy ~0.0304.
Thus this lightweight pilot shows a ~55% lower downstream pairwise proxy at that support-quality threshold,
before routing overhead is converted into downstream-model FLOPs.

## Routing overhead
Mean Python/CPU routing latency per example across the five splits:
method
LearnedPruning     2.6614
OBLIVION          11.8416
TFIDF              2.0485

OBLIVION's routing is materially slower than static retrieval. This overhead is reported separately and must
be included in any full end-to-end neural benchmark.

## Sentence-level supporting-fact metrics
A learned sentence scorer was applied inside the top-2 selected paragraphs. OBLIVION's bridge sentence-F1
improvement over LearnedPruning was small and not significant in this pilot; therefore the strongest result
is paragraph-level evidence-chain coverage, not official sentence-level superiority.

## Answer metrics
No answer EM/F1 is claimed. A pretrained or trained generative/extractive reader was not available in this
offline runtime. Gold-answer string containment is saved only as an answer-availability diagnostic and must
not be called answer accuracy.

## Interpretation
The result supports a narrow architectural prediction: dynamic second-hop evidence conditioning helps bridge
questions more than comparison questions at the same paragraph budget. It does not establish superiority to
modern neural multi-hop retrievers, Mamba, DMC, or a full end-to-end QA system.
