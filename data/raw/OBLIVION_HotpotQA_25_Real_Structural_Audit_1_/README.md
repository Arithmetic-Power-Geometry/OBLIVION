# OBLIVION: 25-example real HotpotQA structural obligation audit

Scope
- Real HotpotQA examples from the public 500-sample subset exposed via web-readable raw JSON.
- 25 examples were encoded only where question, type, and gold support titles were explicitly visible.
- This is NOT a trained OBLIVION benchmark and should not be reported as one.
- It measures only whether all gold support entities/titles are already lexically visible in the original question.

Results
      type  n  mean_query_named_support_recall  full_support_visible_rate  mean_hidden_support_titles
    bridge 11                           0.3636                     0.0000                      1.2727
comparison 14                           0.9643                     0.9286                      0.0714
       ALL 25                           0.7000                     0.5200                      0.6000

Bridge vs comparison:
- All 11/11 bridge examples had at least one gold support title not fully exposed by the initial question.
- 13/14 comparison examples had all gold support titles visible from the initial question.
- Fisher exact test for full-support visibility: p=2.69215e-06.
- Mann-Whitney test for query-named support recall: p=1.06402e-05.

Interpretation
This larger real-data audit supports the OBLIVION 'obligation birth' hypothesis:
bridge-style multi-hop questions often require an evidence entity that is not directly named by the original query,
whereas comparison questions usually expose both entities initially.
This is structural evidence only. It does not show learned OBLIVION retrieval or answer accuracy.
