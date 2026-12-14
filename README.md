# FirstDelayNet — revised source-only snapshot

This snapshot contains source code and documentation only. Event-level data, predictions, fitted model weights, fitted transformations, and archived aggregate evidence are not included. The canonical assessment was reconstructed after historical outcome inspection; it is not an independent holdout. The private pseudonymized datasets retain material cross-release linkage risk. Neither this repository nor its data companions confer permission to distribute restricted inputs. The matching frozen, refit, subsystem and historical-evidence inputs have been assembled and checked locally; they are not deposited here, and reviewer/external access has not been established.

## Choose the correct reproduction route

| Route | Required separate inputs | Verified scope |
|---|---|---|
| Frozen numerical reproduction | Matching frozen assessment package with observed context, queries, evaluation targets and fitted assets | Integrated private replay passed for all 26 configurations and 70,444 queries; fixed metrics, economics, attribution, manuscript-output checks and earlier numerical runtime checks. Separate clean-checkout Python 3.11 CPU-environment synthetic smoke tests passed; full numerical CPU replay and independent external replay have not been established. |
| Fresh-fit preparation | Jointly pseudonymized processed TRAIN/TEST event projections, approved TRAIN target-event projection, TEST anchors and separate TEST target tables | Original-versus-pseudonymized preprocessing parity and persisted Parquet round-trip passed. Selected graph teacher/student fitting APIs supplied; full fresh fitting and all comparator orchestration not established. |
| Historical display reproduction | Separate authorized archived aggregate evidence, not supplied in this source-only repository | Nine historical tables and teacher-epoch figure regenerated; retained original descriptive boxplot is not reconstructed. |
| Subsystem evaluation | Matching frozen targets, replay scores and separate subsystem-event projection | Portable record-level private analysis and all three output tables matched the retained reference; external access not established. |

Do not mix the namespaces of the two event-level bundles. The fresh-fit bundle has no matching frozen weights; one context vocabulary group has different token-index ordering despite identical membership after mapping. Do not join earlier release data to either bundle. Do not substitute newly fitted models for archived models in a numerical reproduction claim.

## Setup

Clone this repository into a new directory. Without separately authorized inputs, only synthetic tests and code inspection are available. `REPLAY_ENVIRONMENT.json` records the key package versions observed in the successful private frozen numerical replay (Python 3.11.16, CUDA PyTorch 2.7.0+cu128); it is not a complete dependency lockfile. A separate Python 3.11 CPU environment was used for a successful smoke test of the three synthetic suites after a fresh checkout. The exact installed package inventory and dependency-check output from that separate environment are not recorded here; it was not a full numerical CPU replay.

For a CPU synthetic-test environment, the following is a suggested setup using the recorded direct dependency versions, with the CPU PyTorch build substituted. Activate the environment using the appropriate command for your shell:

```sh
python -m venv .venv
# Windows CMD: .venv\Scripts\activate.bat
# Linux/macOS shell: source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 pyarrow==16.1.0 scikit-learn==1.6.1 xgboost==3.0.2 catboost==1.2.8 matplotlib==3.10.3
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

This setup recipe is not a platform-independent installation guarantee or a substitute for the recorded numerical replay environment. The older `reference_training/requirements.txt` applies to the legacy reference interface, not the full current environment. All output directories must be new and outside source and input directories. The `--authorize-private-use` flag acknowledges private use only; it is not release authorization.

The locally assembled private input package has four separate directories: `frozen/`, `refit/`, `subsystem/`, and `historical_evidence/`. It is not part of this repository. Where permitted access exists, substitute those directories for the corresponding example paths below. Keep the two event-level namespaces separate.

## Route 1: frozen replay

From the repository directory, with separately authorized matching frozen data/assets:

```sh
python -B code/workflow.py verify-assessment --release-dir /path/to/frozen_bundle --out /path/to/new_verification.json --authorize-private-use
python -B code/workflow.py replay --release-dir /path/to/frozen_bundle --out /path/to/new_results --device auto --authorize-private-use
```

The second command writes `scores_PRIVATE.parquet` and other results into the specified new output directory. It reconstructs observed assessment features and pointers, requires exact agreement with the supplied reference inputs, scores all frozen models, evaluates fixed policies and generates economics, attribution, manuscript tables and three result figures. Separate evaluation targets are read for retrospective evaluation only. Optional `--include-runtime` benchmarks the prepared-input path on the executing hardware; numerical outputs, not wall-clock equality, are the relevant reproducibility gate. Do not interpret historical runtimes as an end-to-end live SLA. For existing scores, use `code/manuscript_outputs.py --help` to generate outputs without new model forwards. Economic scenarios are hypothetical, attribution is predictive not causal, and DL/AC subsets are retrospective diagnostics.

The replay command first verifies regenerated assessment inputs against the matching persisted observed tables, then invokes the unchanged frozen scorer on those persisted tables. Inference and attribution subprocesses leave OMP/MKL/OpenBLAS thread environment variables unset (the original scorer retains its explicit PyTorch thread setting); fixed evaluation runs with four-thread environment settings. This restores the previously verified execution contract, not a new model or different score tolerance.

## Route 2: jointly pseudonymized fresh-fit preparation

The separate private processed-input bundle (not supplied here) contains exactly these six Parquet projections (plus private manifest and marker):

| File | Rows | Purpose |
|---|---:|---|
| train_context.parquet | 874844 | Complete observed TRAIN context |
| train_target_events.parquet | 396468 | Approved-role TRAIN supervision inputs only |
| test_context.parquet | 285577 | Complete observed assessment context |
| test_target_events.parquet | 285577 | Offline retrospective clock/label reconstruction only |
| test_anchors.parquet | 70444 | Strict canonical observed query anchors |
| test_evaluation_targets.parquet | 70444 | Separate retrospective evaluation targets |

```sh
python -B code/workflow.py prepare-development --context /path/to/refit_bundle/train_context.parquet --target-events /path/to/refit_bundle/train_target_events.parquet --out /path/to/new_development --authorize-private-use
python -B code/workflow.py prepare-assessment --context /path/to/refit_bundle/test_context.parquet --anchors /path/to/refit_bundle/test_anchors.parquet --out /path/to/new_assessment --authorize-private-use
```

Development preparation reconstructs time-only roles, the inner teacher split, parent-order purge, recorded clocks, separate supervision, OBS19, complete teacher/student event histories, local query pointers, P0–P5 assignments and fit-only own/context transforms. TEST preparation reconstructs 23 teacher-event channels, all pointers and 19 numerical query channels from the complete observed context and supplied anchors. Clock/label generation from the separately supplied retrospective target-event projection was verified privately; these target fields must never enter prediction features. No protected TRAIN targets or VAL data are supplied. Do not use TEST outcomes for fitting, calibration or policy selection. No receipt-time or historical plan-version reconstruction is established.

Fresh fitting is an explicit, development-only API, not the frozen replay command. In an environment with the `code/` directory on the Python import path:

```python
import pandas as pd
import torch
import workflow as w
import fd_history as hist
import fd_preprocess as obs

# Supply a matching authorized processed TRAIN bundle only.
train = pd.read_parquet('/path/to/refit_bundle/train_context.parquet', columns=hist.SOURCE)
_, sets, _ = w.approved_development_roles(train)
ids = sorted(set.union(*sets.values()))
target = pd.read_parquet('/path/to/refit_bundle/train_target_events.parquet', columns=obs.EVENT_COLS, filters=[('case_seg','in',ids)])
prepared = w.prepare_development(train, target)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Optional explicit fresh fit; not previously validated to completion:
# model, state, config, base, vocab, history = w.fit_graph_teacher(prepared, device)
# student = w.fit_graph_student(prepared, model, base, vocab, device)
```

This path returns fresh in-memory models and does not replace frozen assets. Exact historical RNG/minibatch execution, training serialization, all conventional baseline and HOEG fresh-fit compatibility, and new-fit numerical parity are not established. A new fit is not a new independent assessment. The recovered raw CSV cleaning and splitting source `fd_event_preprocess.py` is retained; the processed-input bundles do not include the raw extraction or database export. Original CSV and VAL reference hashes were not independently historically authenticated; reconstructed values were checked against retained event tables.

## Route 3: historical evidence (inputs not included)

```sh
python -B reference_analysis/historical_outputs.py --evidence-dir /path/to/private_package/historical_evidence --out-dir /path/to/new_historical_outputs
```

Nine historical tables and the case-centric teacher epoch figure were generated privately from retained aggregate inputs. The historical_evidence directory and its aggregate JSON files are deliberately excluded from this repository; the command above is conditional on access to those inputs. The earlier descriptive boxplot and authored illustrations remain in the separate manuscript source. This does not recreate raw descriptive case distributions, historical seed experiments or timing measurements. See `OUTPUT_COVERAGE.md` for the table/figure mapping. `reference_training/` preserves eight prior case-centric modules, with their original separate input contracts; `reference_analysis/` retains the corresponding generators. Do not use previous-cohort results as canonical assessment results.

## Route 4: subsystem evaluation (separate inputs required)

The fixed-policy subgroup analysis uses the same numerical implementation as the private canonical analysis. It compares three frozen models, retains ambiguous groups as UNASSIGNED, and separates initial-anchor grouping from outcome-selected eventual-target recall. No threshold optimization or training. The supplied frozen observed-context schema does not contain `subsystemtype`; a matching, separately permitted event projection is required. Neither the old descriptive release nor the fresh-fit namespace can substitute for this projection.

Input schemas (all keys and times must share the same namespace):

- targets: `case_seg`, `k_idx`, `tau_ts`, `t0`, `t_next`, `next_archived_plan`, `next_static_delay` (strict predeadline rows only);
- scores: the three query keys and `prob_graph_full_soft`, `prob_case_soft_control`, `prob_primary_soft_full`;
- subsystem-events: `case_seg`, `case:concept:name`, `category`, `time:timestamp`, `subsystemtype` (literal SLS/FTS/ZLS or missing/other); must include the recorded events at initial and eventual-target anchors. Do not infer labels from station codes or future targets.

```sh
python -B code/subsystem_analysis.py analyze --targets /path/to/evaluation_targets.parquet --scores /path/to/new_results/scores_PRIVATE.parquet --subsystem-events /path/to/private_package/subsystem/subsystem_events.parquet --out /path/to/new_subgroup_summary.json --authorize-private-use
python -B code/subsystem_analysis.py tables --summary /path/to/new_subgroup_summary.json --out-dir /path/to/new_subgroup_tables --authorize-private-use
```

The published portable command was also exercised on the matching private record-level inputs and retained frozen scores. Its subgroup aggregates and three table outputs matched the retained authenticated analysis. The tables command generates the manuscript's two subgroup tables and the paired contrasts from the resulting summary. `--archived-reference` optionally checks pooled results against the original archived evaluator report (not distributed here). The subgroup summary and original report are not supplied in this repository. Without an authorized event projection, record-level subgroup replay cannot be performed by an external reader. These are retrospective diagnostics, not independent validation or a live deployment guarantee.

## Tests available without private inputs

```sh
python -B code/subsystem_analysis.py self-test
python -B tests/test_manuscript_outputs_synthetic.py
python -B tests/test_workflow_synthetic.py
```

All three synthetic suites passed in a fresh checkout and in a separate Python 3.11 CPU environment. This verifies synthetic execution, not independent numerical reproduction, a full fresh fit, or numerical CPU parity. `REPLAY_ENVIRONMENT.json` still describes the previously used private numerical replay environment. The source manifest lists the tracked source/documentation files and their checksums; it does not attest to permission to release. Use separate data/output directories outside the source tree. No event-level tables, aggregate evidence, learned assets or historical audit hashes are included. No new license is assigned by this snapshot. Existing applicable ownership and licensing restrictions remain in effect. This snapshot does not grant access to restricted inputs. Source alone cannot reproduce the numerical results; no reviewer data-access arrangement is established. Earlier RARE aggregation prevents recovering original case boundaries from the prior descriptive release. The private evidence and corresponding release restrictions remain unchanged.
