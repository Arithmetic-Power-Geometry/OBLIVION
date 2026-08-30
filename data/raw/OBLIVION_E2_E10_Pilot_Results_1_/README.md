# OBLIVION compact E2–E10 pilot

## E2 learned obligation gate
3 seeds; Transformer and gate trained on synthetic query-conditioned sequence task.
At L=64 after validation calibration:
- Transformer mean accuracy: 1.0000
- OBLIVION mean accuracy: 1.0000
- OBLIVION relative compute proxy: 0.1359
- OBLIVION mean active tokens: 9.00

## E3 imperfect certification
At logit noise SD=2.0:
- conservative OBLIVION mean accuracy: 0.9933
- aggressive pruning mean accuracy: 0.9563

## E4/E5 scaling/distractor growth
Relative compute at L=32,64,128,256:
{32: 0.2916, 64: 0.1359, 128: 0.0615, 256: 0.0277}

## E7 ablation
{'acc': {'Full OBLIVION': 1.0, 'No conservative verifier': 1.0, 'No discharge (full state)': 1.0, 'Oracle discharge upper bound': 1.0}, 'active': {'Full OBLIVION': 9.0, 'No conservative verifier': 9.0, 'No discharge (full state)': 64.0, 'Oracle discharge upper bound': 9.0}}

## E8 natural-input digits pilot
- Transformer mean accuracy: 0.8806
- OBLIVION mean accuracy: 0.8127
- OBLIVION relative compute proxy: 0.2245
This is a negative/limiting result: large compute reduction came with a notable accuracy drop.

## E9 wall-clock
Mean total OBLIVION / Transformer time ratio: 0.1328

## E10 seeds
3 seeds only; suitable for pilot, not publication-grade inference.
