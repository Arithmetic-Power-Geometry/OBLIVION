# OBLIVION

**Query-Relative Neural Computation by Verified Semantic Obligation Retirement**

OBLIVION is an experimental architecture in which active inference state is a set of unresolved task obligations. Evidence can create new obligations (birth); a state can be retired only after verified discharge and a positive net-cost audit that includes routing/certification and downstream work.

## What is included

- Every retained positive and negative experiment family from E1 through the latest HotpotQA/DistilBERT pilots.
- The original 15,000-example oracle feasibility record, learned gating, uncertainty, distractor scaling, natural-input and multi-hop results.
- Real HotpotQA structural audits.
- The exploratory 499-example routing result **preserved as archival**, together with the later integrity audit that prevents it from being used as a headline result.
- A clean Counterfactual Verified Discharge/adaptive-budget audit.
- A frozen 66.36M-parameter DistilBERT answer-level EM/F1 pilot with exact predictions and paired bootstrap intervals.
- CLI, regression tests, GitHub Actions, deterministic table/figure regeneration, and an expanded Gradio laboratory.
- Apache License 2.0.

## Scientific headline

On 28 answer-recoverable bridge questions from three disjoint held-out subsets of the supplied HotpotQA-500 sample, the **same frozen DistilBERT reader** achieved mean F1 23.31% with exhaustive paragraph scoring, 42.81% with static top-2 selection, and 52.47% with OBLIVION top-2 selection. OBLIVION exposed the reader to 15.66% of paragraph-token context. The paired-bootstrap OBLIVION-minus-exhaustive-context F1 difference was +29.19 points (95% CI 8.99 to 48.95). The OBLIVION-minus-static-top-2 interval crossed zero, so superiority over static pruning is **not** claimed as statistically established.

The supplied 500-example sample is incomplete: only about 32.5% of usable records contain every annotated support title and about 59.5% contain the raw answer string. Therefore this is a **short pretrained-reader pilot**, not proof that OBLIVION generally beats Transformers.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q
python run_all.py
python app.py
```

Optional neural benchmark dependencies:

```bash
pip install -r requirements-models.txt
```

## Run on a larger HotpotQA-style JSON

The full dataset and pretrained model weights are intentionally not committed to GitHub. Supply them at runtime:

```bash
python experiments/audit_hotpotqa_json.py /path/to/hotpot.json --out results/dataset_audit.csv

python experiments/run_hotpotqa_distilbert.py \
  --data /path/to/hotpot.json \
  --weights /path/to/model.safetensors \
  --vocab /path/to/vocab.txt \
  --out results/distilbert_large \
  --seed 2026 --test-size 0.30 --max-test 0
```

`--max-test 0` evaluates the entire held-out partition. The script records exact predictions and keeps full/static/OBLIVION reader weights identical.

## CLI

```bash
oblivion list-data
oblivion show distilbert_emf1_runs
oblivion show hotpot_cvd_clean
oblivion compute --full 65 --active 10
oblivion net-gain --keep 100 --verify 10 --transform 5
oblivion reproduce
```

## Reproducibility boundary

- E1 is oracle-assisted aggregate evidence; the original sample-level predictions were not retained.
- The first Digits and selector failures remain in the repository.
- The archival 78.20% HotpotQA support-completeness result is retained but not used as primary evidence after the dataset-integrity correction.
- The DistilBERT pilot uses a SQuAD-finetuned reader, not a HotpotQA-specialized modern multi-hop system.
- GPU latency/VRAM and full-dataset HotpotQA evaluation remain future tests.

Repository target: `https://github.com/Arithmetic-Power-Geometry/OBLIVION`
