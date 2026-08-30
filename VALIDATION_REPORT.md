# Software Validation Report

Final package validation performed on 2026-08-30 in the build environment.

- `PYTHONPATH=. pytest -q`: **8 passed**.
- `PYTHONPATH=. python run_all.py`: **11 machine-readable summary tables and 11 figure families regenerated**.
- `PYTHONPATH=. python experiments/check_e1_reported.py`: original E1 aggregate record and 244,800-MAC calculation checks passed; no sample-level rerun claim is made.
- `PYTHONPATH=. python experiments/validate_distilbert_pilot.py`: frozen-reader EM/F1 aggregates and positive OBLIVION-vs-exhaustive-context bootstrap lower bound checks passed; the exhaustive baseline is paragraph-by-paragraph scoring of every candidate paragraph, not one concatenated context pass.
- `python experiments/audit_hotpotqa_json.py <uploaded-500-json>`: 500 records, 499 with valid context; 32.46% of usable rows contained every annotated gold support title and 59.52% contained the normalized/raw answer string under the audit implementation.
- `python -m py_compile oblivion/*.py experiments/*.py app.py run_all.py`: passed.
- Gradio import/smoke checks passed for compute-width, Verified Net Discharge, bundled-result loading, frozen-reader result loading, and large-JSON audit/command-generation functions.
- The scalable frozen-reader runner accepts arbitrary HotpotQA-style JSON, local `model.safetensors`, and `vocab.txt`, with `--max-test 0` meaning the full held-out partition.
- Apache-2.0 `LICENSE`, corrected v1.1.0 `NOTICE`, v1.1.0 `CITATION.cff`, package `__version__`, CLI, GitHub Actions push/PR/manual workflow, tests, and interactive app are included.
- Internal manuscript-patch drafting artifacts were removed from the public software archive; evidence-boundary notes remain as neutral archival documentation.

## Evidence boundaries validated

- E1 remains oracle-assisted aggregate evidence.
- Negative Digits and selector experiments remain archived.
- The earlier 78.20% exploratory HotpotQA complete-support figure remains archived but is explicitly **non-primary** after the benchmark-integrity correction.
- The clean CVD/adaptive audit is preserved, including its non-reproduction warning.
- The primary answer-level result is the short frozen-reader DistilBERT pilot: OBLIVION2 mean F1 52.47% versus FullContext 23.31% on 28 answer-recoverable bridge questions; this does not establish universal Transformer superiority.
