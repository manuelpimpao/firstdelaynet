# FirstDelayNet: first-delay prediction in transport chains

Companion reproduction materials for *Predicting the First Domino: Early Delay Detection in Transport Chains Using a Teacher–Student Framework*. The study combines observed operational features with Transformer representations in a boosted-tree student and compares nine frozen neural and tree-based models. The reported historical evaluation is retrospective and uses a previously examined cohort, not an independent holdout or a deployment trial.

## Repository structure

| Path | Contents |
|---|---|
| `code/` | Portable reproduction modules, fitting recipes, archived aggregate evidence and table/figure generators |
| `data/` | Matching processed Parquet inputs (ten files) |
| `models/` | Matching frozen inference bundle (26 files, including two duplicate processed inputs for compatibility) |
| `docs/` | Data/feature dictionaries and detailed reproduction scope |
| `requirements.txt` | Historical direct dependency versions, identical to `code/requirements.txt` |

A code-only archive does not contain the data or model assets. Obtain the matching files before attempting model replay. If using a Git LFS checkout, ensure the actual files, not pointer text, are present. Only use trusted model assets; serialized Python objects can execute code when loaded.

## 1. Reproduce the reported aggregate tables

From the repository root, using Python 3.11 or a compatible version and a new output directory outside the repository:

```sh
python -B code/verify_aggregates.py --out-dir ../aggregate_results
```

This standard-library-only check regenerates 29 archived tables and exercises seven corruption-rejection controls. The development DL/AC, calibration, paired case bootstrap, seed sensitivity, subsystem and runtime tables and historical first-alarm summaries cover nine models. SHAP is specific to the proposed soft student. Tolerance and cohort context retain their original scope. The supplementary tables reproduce archived aggregate evidence; they do not rerun every underlying experiment. No model or event data access is needed for this command.

## 2. Verify the complete repository

```sh
python -B code/evaluate.py --submission-root . --verify-only
```

The inventory check hashes the code, documentation, processed data and model files against the reviewed fingerprints (65 expected entries, including the evaluator itself). It does not parse event rows, load models or execute inference. The evaluator's own self-digest is not an independent authentication check; verify the distributed evaluator against its separately supplied package fingerprint. Non-allowlisted entries are counted, not approved for distribution. A hash mismatch must be investigated, not bypassed.

## 3. Frozen retrospective reproduction

Install the dependencies in a dedicated trusted environment (`python -m pip install -r requirements.txt`). The historical GPU environment used PyTorch 2.7.0+cu128; install the matching CUDA 12.8 wheel separately when reproducing that environment. Direct dependency pins do not constitute a complete transitive lockfile.

The full optional replay and statistical adapter is documented in [End-to-end reproduction](docs/END_TO_END.md). The historical core metrics of all nine models matched the archived reference within 1e-6 in the validated environment, with exact confusion and first-alarm counts. Small batch/order-dependent probability differences and differences in newly drawn case-bootstrap intervals are documented. Exact fresh-fitting equivalence is not established. Preserve the frozen assets for the reported results. See [code instructions](code/README.md) for processed-input reconstruction and optional fresh-fitting recipes.

## Data, features and limits

See the [data dictionary](docs/DATA_DICTIONARY.md), [feature dictionary](docs/FEATURE_DICTIONARY.md) and [reproduction scope](docs/REPRODUCTION_SCOPE.md). The supported starting point is the processed event log, prefix table, fixed queries and role manifests. Raw industrial extraction, source-clock construction and secret linkage/order information are not distributed. Archived plan and event times do not establish historical plan versions or live receipt-time availability. The task is conditional on an archived subsequent transport completion; unknown outcomes are not treated as verified negatives. Pseudonymization preserves structural and timing information and cannot guarantee unlinkability. The inventory is not a confidentiality certification or release authorization. No additional permission or license is inferred from these materials.
