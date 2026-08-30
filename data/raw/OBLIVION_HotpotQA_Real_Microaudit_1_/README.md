# OBLIVION HotpotQA real-data micro-audit

Source
- Public HotpotQA 500-sample subset in iai-group/sigir2026-metarag.
- The inspected examples expose question, gold answer, supporting_facts, context, type, and level.
- HotpotQA original format defines supporting_facts as [title, sentence_id] pairs.

Important scope limitation
This is NOT a 500-example executable benchmark. The raw public JSON was visible through web retrieval,
but raw-file transfer into the experiment container failed. Therefore only five examples whose evidence
structure was directly inspected were hand-audited and encoded here. Do not report these five examples
as a statistically representative HotpotQA result.

Micro-audit question
Does the original query itself name every gold support entity, or can a new support obligation become
visible only after reading an earlier support fact?

Observed five-example results
- Static query-named full-support coverage: 40%.
- Mean static gold-support recall: 70%.
- Dynamic obligation path coverage: 100% in these five inspected cases.
- Each example contains 10 context paragraphs and 2 gold support titles in this audit, implying a
  20% active-paragraph fraction if an ideal mechanism keeps only gold support paragraphs.
- A pairwise reasoning proxy on 2 vs 10 paragraphs is 4% of full-context pairwise interactions.

Interpretation
The bridge cases visibly instantiate obligation birth:
1. Tokarev -> Moscow State University.
2. Ken Pruitt -> Florida Senate.
3. Ethel Houbiers -> Salma Hayek.
The comparison cases expose both obligations directly in the original question.

This supports the mechanism qualitatively but is not evidence of trained OBLIVION performance.
