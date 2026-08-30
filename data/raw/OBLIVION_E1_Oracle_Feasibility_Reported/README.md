# E1 controlled oracle-retirement feasibility study

This folder preserves the aggregate results from the first 15,000-example OBLIVION proof-of-concept experiment exactly as reported in the experimental record. The original sample-level predictions/checkpoints were not retained, so these CSVs are aggregate evidence records rather than reconstructed raw observations.

Setup: 10,000 train / 2,000 validation / 3,000 test examples; sequence length 24; four query types; one-layer Transformer; hidden size 32; four attention heads; 9,794 parameters in both compared models. The task contained four information classes and the query selected the class relevant to the answer.

The Mini-OBLIVION implementation used an oracle/exact retirement rule supplied by the synthetic task. Consequently E1 establishes mechanism feasibility and a query-dependent physical-width upper bound; it does not establish learned obligation discovery or learned certificate generation.

Reported headline results: Transformer 99.97% test accuracy at 100% encoder-compute proxy and 25 active positions; Mini-OBLIVION 100.00% at 25.2% compute and approximately seven active positions. On 500 fixed sequences, Q0/Q1/Q2/Q3 used 53.1%/25.2%/15.4%/7.3% relative compute with mean relevant positions 13.29/6.14/3.43/1.14, while both systems achieved 100% query-specific accuracy. The full encoder proxy is 244,800 MACs/example under C(n)=4nd^2+2n^2d+2ndd_ff with n=25, d=32, d_ff=64. Grouped CPU inference over 3,000 test examples was 65.9 ms for the Transformer and 39.7 ms for OBLIVION (about 39.8% lower wall-clock time). A naive sample-wise variable-length implementation was slower; the exact naive timing was not retained.
