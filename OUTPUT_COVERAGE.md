# Table and figure coverage

Previously mapped 28 environments / 29 labels, plus two canonical subgroup tables. Canonical display checks: 723 cells; historical display checks: 282 cells. Retained descriptive boxplot and authored diagrams are not data-regenerated. Figures reproduce plotted data, not byte-identical typography.

| Label(s) | Source / generator | Verified coverage and remaining input |
|---|---|---|
| fig:v4427_architecture | Method TeX diagram | Authored illustration; compile original TeX. |
| tab:worked_target | Method TeX | Hypothetical example; no model data needed. |
| fig:v4427_timeline | Method TeX diagram | Hypothetical five-minute illustration. |
| fig:graph_fusion | Method TeX diagram | Authored graph fusion illustration. |
| tab:model_overview | Method TeX; frozen model contracts and training recipes | Architecture/input inventory; no empirical table generator needed; verify contract consistency in final editorial check. |
| tab:event_category_distribution | Historical descriptive exports, V4.494/495 audit | Counts already reconciled; distinct from processed canonical event corpus; archived aggregate inputs retained separately (not included here). |
| fig:v4432_original_distribution | Archived descriptive boxplot PDF; historical V4.495 category/count audit | Original PDF retained, one 349-event outlier verified previously; exact case-level plot reconstruction from public descriptive data remains unverified. |
| tab:cohort_clock_comparison | V4.605/V4.608 clock and cohort evidence, fd_preprocess.py; canonical evaluate.py | TRAIN column uses all pre-role strict-predeadline queries, not approved-role training subset; archived aggregate retained separately (not included here). TEST counts available from canonical evaluator. |
| tab:matched_development | V4.564 graph matched folds and V4.575 HOEG retained development evidence | Archived development outputs, distinct from canonical TEST; fresh fold refits not verified. |
| tab:test_primary | evaluate.py → manuscript_outputs.py/test_primary.csv | 182 numeric cells matched archived aggregates. |
| tab:graph_contrasts | evaluate.py bootstrap → manuscript_outputs.py/graph_contrasts.csv | 24 numeric cells matched; intervals remain paired parent-order bootstrap. |
| tab:test_horizons | evaluate.py → manuscript_outputs.py/test_horizons.csv | 182 numeric cells matched. |
| fig:fixed_warning_horizons | manuscript_outputs.py | Generated from all 25 plotted model/horizon points; no new threshold choices. |
| fig:frozen_alarm_points | manuscript_outputs.py | Generated from 30 fixed operating points, D5 rings; not a threshold sweep. |
| tab:graph_operating_points | evaluate.py → manuscript_outputs.py/graph_operating_points.csv | 42 numeric cells matched; all 120 policies also exported to CSV. |
| tab:predictive_factors | attribution.py → manuscript_outputs.py/predictive_factors.csv | Six numeric cells and feature names matched authenticated V4.644 report. |
| tab:economic_examples | economic_sensitivity.py assumptions / manuscript_outputs.py/economic_examples.csv | 21 rounded EUR cells matched. |
| fig:economic_envelope | economic_sensitivity.upper_envelope, manuscript_outputs.py | All 26 D5 lines plus no intervention, four named curves, graph winner region; plotted ratio range 0–8 and normalization per segment. Visual style not claimed identical. |
| tab:runtime_comparison | Historical V4.613.1 measurement report; runtime_benchmark.py for new prepared-input benchmark | Archived original measurements retained separately (not included here); new cached runtime is not the historical uncached comparison. Never demand exact repeated wall-clock values. |
| tab:runtime_reuse | Historical V4.614 paired index-reuse benchmark | Archived paired measurements and ratios retained separately (not included here); current runtime code does not reproduce original paired timing protocol. |
| fig:v4427_teacher_training | Retained case-centric reference teacher epoch history and archived PDF | Historical epoch logs retained separately (not included here); no refit to recreate archived epoch trajectory. |
| tab:test_secondary | evaluate.py case-equal/ECE, manuscript_outputs.py localization + test_secondary.csv | 104 cells matched archived aggregates. Saved-score localization verified (416 aggregate checks); 52 DL/AC model/subset results. |
| tab:dev_nine_localization | reference_analysis/development_tables.py | Reused original generator; matching historical aggregate inputs retained separately (not included here), not canonical TEST. |
| tab:neural_seed_sensitivity | reference_analysis/development_tables.py | Reused seed-sensitivity generator and original case-centric seed evidence. No new fits. |
| tab:economic_all | economic_sensitivity.py → manuscript_outputs.py/economic_all.csv | 162 rounded kEUR cells matched; CSV in EUR, paper in kEUR. |
| tab:v4418_tolerance | reference_analysis/development_tables.py | Reused original tolerance table; historical TRAIN-development aggregates retained separately (not included here). |
| tab:v4419_initial; tab:v4419_target | reference_analysis/development_tables.py | One combined subsystem table, two labels; original subgroup aggregates retained separately (not included here). |
| tab:toy-event-log | Supplement TeX | Hypothetical event log. |

| tab:canonical_subsystems | subsystem_analysis.py analyze/tables | 90 displayed numeric cells matched archived subgroup summary; portable record-level replay verified locally using matching private subsystem events; those events are not distributed here. |
| tab:canonical_target_subsystems | subsystem_analysis.py analyze/tables | 63 displayed numeric cells matched; portable record-level replay verified locally; target grouping is retrospective recall only. |
