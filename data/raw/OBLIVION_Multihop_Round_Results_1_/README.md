# OBLIVION multi-hop obligation-birth pilot

Benchmark: templated natural-language-style multi-hop QA.
Each document has 48 shuffled sentences: 24 ownership facts and 24 vehicle-color facts.
Each query asks for the color of the vehicle owned by a named person.
Correct reasoning requires two evidence sentences:
PERSON -> VEHICLE, then VEHICLE -> COLOR.
The second evidence sentence has no direct lexical overlap with the original person query;
it becomes relevant only after the vehicle obligation is born.

Five seeds: [11, 23, 47, 71, 101]. 1000 documents/seed, 4 queries/document.

Main mean results:
              method  accuracy   acc_sd  active  compute
        Full context   1.00000 0.000000    48.0 1.000000
      OBLIVION 2-hop   1.00000 0.000000     2.0 0.001736
One-shot pruning k=1   0.00000 0.000000     1.0 0.000434
One-shot pruning k=2   0.00385 0.000840     2.0 0.001736
One-shot pruning k=4   0.01965 0.001245     4.0 0.006944
One-shot pruning k=8   0.09180 0.004090     8.0 0.027778

Noise stress mean results:
 noise_sd                method  accuracy   active  compute
     0.25   Aggressive OBLIVION  0.954667 1.930933 0.001667
     0.25 Conservative OBLIVION  1.000000 2.000000 0.001736
     0.50   Aggressive OBLIVION  0.709733 1.554000 0.001291
     0.50 Conservative OBLIVION  0.988000 1.981200 0.001718
     0.75   Aggressive OBLIVION  0.547200 1.289067 0.001034
     0.75 Conservative OBLIVION  0.914267 1.869067 0.001605
     1.00   Aggressive OBLIVION  0.483867 1.176267 0.000931
     1.00 Conservative OBLIVION  0.796133 1.691733 0.001425

Interpretation:
- Full context: 100% evidence sufficiency, 48 active sentences.
- Exact two-hop OBLIVION: 100% sufficiency with 2 active sentences.
- One-shot lexical pruning at matched 2 sentences: ~0.385% sufficiency.
- Conservative discharge remains much more robust than aggressive discharge under simulated gate uncertainty.
- Pairwise compute is a proxy over active sentence count only; this benchmark does not include the cost of a trained language encoder.
- This is a constructed mechanistic benchmark, not a public natural-language benchmark and not breakthrough evidence.
