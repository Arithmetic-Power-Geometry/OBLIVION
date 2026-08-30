# OBLIVION next-round pilot

## Important methodological note
The first ambiguous XOR/pointer-style benchmark was discarded as evidence because the tiny full Transformer remained near chance.
A revised selector-conditioned copy task was also not accepted as decisive because the full Transformer remained only ~56% accurate.
These rows are retained only as diagnostics.

## Natural-input repair
Using sklearn handwritten Digits with constructed quadrant queries, the reduced executor was trained end-to-end on the active query-specific pixels rather than applying a full-context-trained model after pruning.

Across seeds [5, 13, 31]:
- Full Transformer mean accuracy: 0.9123
- Reduced OBLIVION executor mean accuracy: 0.9758
- Relative encoder compute proxy: 0.1965
- Active pixels: 16.00 / 64

This closes and reverses the earlier natural-input gap, but the task semantics identify the relevant quadrant. It is still not evidence of fully autonomous semantic-obligation discovery.

## Learned natural-input obligation gate
A small gate learned the quadrant obligation mapping from task-semantic labels and at inference saw only position and query.
Across seeds:
- Mean token-mask accuracy: 0.9948
- Mean exact full-mask rate: 0.7500
- Mean active pixels: 16.33

The gate is learned, but its training targets still come from known task semantics.
