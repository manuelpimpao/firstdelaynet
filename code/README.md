# First-delay prediction: reproducibility package

**Reviewed code and archived aggregate evidence.** The directory contains reviewed portable source modules and curated aggregate evidence. No row-level data or trained model binaries are included. Access to the separately supplied, matching processed dataset and frozen asset bundle is required for model reproduction. Use only trusted artifacts; joblib loads executable serialized Python objects. This is a retrospective historical reanalysis, not a new independent holdout or a deployment demonstration.

## Aggregate-only reproduction (no data or model assets)

The updated comparative tables cover all nine models. The following standard-library-only command checks the code inventory, regenerates the development, historical evaluation and cohort tables, and exercises corruption rejection tests without accessing any event data or model assets:

```sh
python -B verify_aggregates.py --out-dir ../results/aggregate_verification
```

Run from this directory, using a fresh external output directory for each command. Individual generators are also available:

```sh
python -B retrospective_tables.py --aggregates retrospective_aggregates.json --alarm-aggregates alarm_aggregates.json --out-dir ../results/retrospective
python -B development_tables.py --aggregates development_aggregates.json --out-dir ../results/development
python -B cohort_tables.py --aggregates cohort_aggregates.json --out-dir ../results/cohorts
python -B manuscript_figures.py --retrospective-aggregates retrospective_aggregates.json --figure-aggregates figure_aggregates.json --out-dir ../results/figures
```

The development localization, calibration and paired bootstrap tables use nine-model archived aggregates from the same three repeatedly inspected TRAIN folds. DL/AC uses the outcome-selected full observation schedule, while calibration uses 16,534 strictly predeadline queries. The seed table combines the nine models on the same TRAIN P5 split (three seeds, fixed thresholds). Teacher-dependent runs vary teacher seeds with downstream seeds held fixed; observed-only learners and LSTMs vary their own seeds. The subsystem table separates initial-subsystem F1 from conditional recall by realized first-delay target. The runtime table records cached-input timing and numerical score drift on 512 matched TRAIN queries; batch-32 costs are amortized, not single-query latency. The archived alarm supplement includes both threshold policies and conditional lead summaries for all nine models. These tables are reconstructed from archived evidence, not fresh supplementary experiment executions. SHAP remains reference-specific and is regenerated from saved aggregate attributions, not recomputed. The older cohort tables remain available for the source census and reference-only context. The four aggregate figures were reproduced at 72 dpi. The two schematic figures have manuscript LaTeX source; the original pooled boxplot is archived, with its descriptive counts independently checked. The PR recipe accepts a saved-score file with a known SHA-256; exact AP replay was verified on the original historical score export, not on newly generated pseudonym-order predictions.

## Processed-input reproduction

Use `DATA` and `BUNDLE` below as placeholders for paths to the matched candidate directories. These are **not included**. The manifest inventories ten processed Parquet inputs and the 26-file frozen inference bundle. It is an inventory for the candidate, not proof of permission to distribute it. Output directories must be new. Do not copy secret mappings, private order manifests, raw extraction files, prediction rows, private audit reports or arbitrary project folders into a release.

```sh
python observed_features.py --data-dir DATA --out-dir ../results/observed
python teacher_oos.py --data-dir DATA --bundle BUNDLE --out-dir ../results/teacher --device cuda
python primary_student.py prepare --data-dir DATA --teacher-export ../results/teacher/teacher_oos.parquet --pca BUNDLE/pca.joblib --out-dir ../results/student
python tabular_baselines.py validate --matrices-dir ../results/student/matrices --out-dir ../results/tabular
python neural_baselines.py validate --data-dir DATA --bundle BUNDLE --matrices-dir ../results/student/matrices --out-dir ../results/neural
python sequence_training.py validate --data-dir DATA --bundle BUNDLE --out-dir ../results/sequence
python replay.py --bundle BUNDLE --device cuda --metrics-out ../results/frozen_metrics.json
```

The teacher export and student preparation use strict byte pins, so different Parquet serialization or GPU numerics can block the chain even when values are close. Frozen historical inference was validated for all nine models at the metric level; eight had exact native-order probabilities, while the sequence LSTM showed small batch-order-dependent probability differences with identical alert decisions. Do not assert exact probabilities or original bootstrap intervals for a new pseudonym-order run. The `evaluate.py` adapter connects frozen replay to the score-only statistical evaluator and checks the resulting core metrics against the archived evidence. It does not claim exact new bootstrap intervals in a different case order. With the full matched repository (including the matching fingerprint-pinned root documentation), the following checks are available from the `code` directory:

```sh
python -B evaluate.py --submission-root .. --verify-only
python -B evaluate.py --self-test-code-dir .
# Optional retrospective model replay; not needed to regenerate supplementary tables.
python -B evaluate.py --submission-root .. --out-dir ../../results/frozen_evaluation --device cuda --acknowledge-retrospective
```

The inventory-only check hashes matched assets, but performs no inference. Root documentation and requirements are pinned in the evaluator. Do not bypass mismatched fingerprints. See `../docs/END_TO_END.md` for details. `retrospective_aggregates.json` retains the exact frozen statistical schema. The separate `alarm_aggregates.json` is intentionally not an input to the strict statistical comparison. Do not publish original order or score exports.

## Fresh fitting (optional, not exact historical model reproduction)

The `fit` commands in `primary_student.py`, `tabular_baselines.py`, `fit_pca.py`, `sequence_training.py` and the `reproduce` command in `neural_baselines.py` expose bounded fitting recipes. They are separate from frozen replay; run only into fresh output directories. Real input compatibility and synthetic training tests were performed; full fresh-model equivalence is not claimed. PCA parameters were reproduced exactly, but five transformed values exceeded the strict 1e-6 tolerance. A fresh primary student fit differed from the archived model on both original and pseudonymized inputs; the original-source control reproduced the fresh-fit discrepancy. Retain the frozen assets for manuscript reproduction. No retuning or threshold search is needed.

## Scope and dependencies

The supported starting point is the processed event log, prefix table, fixed queries and role manifests. Raw industrial extraction, upstream deduplication and source-clock construction, secret identifier mapping and some row-level development computations are restricted or not reproduced by this candidate. Fixed query cohorts do not establish prospective query scheduling, historical plan versions or receipt-time availability. Cross-release event and case linkage and learned-parameter disclosure risks remain. Existing confidentiality approvals are relied upon within their original scope; coverage of added artifacts is not independently verified here. See `requirements.txt` for pinned historical direct dependencies (Python 3.11 recommended). The historical GPU run used PyTorch 2.7.0+cu128; install the matching CUDA build separately if required. The pins are not a complete transitive lockfile. No license is assumed.
