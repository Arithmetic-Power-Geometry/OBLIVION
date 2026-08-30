# OBLIVION HotpotQA-500 full feasibility audit

This package contains every feasible experiment run in the current offline CPU environment
against the uploaded HotpotQA 500-example JSON, plus explicit negative controls.

Dataset
- SHA-256: da8b8bcc55bba87ac5938ceea39fc56d5a74b0234ce2d502665edbfca89e505d
- Raw rows: 500
- Used: 499
- Excluded: index 436 / id 5ab3c7df55429969a97a81be because context is empty.
- Types: 406 bridge, 93 comparison.

Strongest supported result
- Fixed k=2 bridge complete-support: LearnedPruning 73.61%; OBLIVION 78.20%.
- Fixed k=2 bridge support recall: 69.75% -> 72.21%.
- At >=80% overall complete-support, pruning needs k=3 (pair proxy 0.0680) while
  OBLIVION reaches it at k=2 (0.0304), about 55% lower downstream pairwise proxy.
- Birth ablation returns to the static learned selector: 73.61% complete support.
- Conservative approximate verification trades width for safety, reaching 83.77--88.03%
  bridge complete support depending on threshold.

Critical negative results
- Same-encoder tiny Transformer trained from scratch on ~350 questions is not a strong
  baseline and dynamic OBLIVION underperforms its static version.
- Shared tiny extractive reader has near-zero answer EM; do not claim answer superiority.
- Sentence-level supporting-fact F1 is essentially tied.
- On a tiny one-layer d=32 downstream Transformer, OBLIVION's ~11.84 ms routing cost
  exceeds saved reasoning time. Net gain appears only for sufficiently deep/wide downstream
  compute, validating the manuscript's SHC net-gain condition.

What this establishes
- Real trained paragraph-level evidence-routing advantage on bridge questions.
- A mechanism-specific birth/no-birth ablation.
- A conservative-verifier accuracy/width frontier.
- A real distractor-scaling result.
- A measured net-cost amortization boundary.

What it does NOT establish
- Better answer EM/F1 than a modern pretrained Transformer.
- Better GPU latency or VRAM.
- Superiority to modern neural multi-hop retrievers, Mamba, DMC, or large pretrained LMs.

