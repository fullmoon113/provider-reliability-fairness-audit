# T01. Baseline rerun and comparison with the manuscript

**Status: completed (1 December 2026).** Every step of `run_all.py` was rerun in a clean copy of the repository (2 cores, `--cms2022` and `--leie` given) and its output was compared with the output file in this repository. The rerun was done in three parts because of a container restart and two settings problems described below; the steps and the comparison are the same as for one uninterrupted run.

## Result
| Group | Steps | Comparison with the repository outputs |
|---|---|---|
| Primary analysis, tables, mitigation, null simulations, CMS exposure and figures | `primary_cw` ... `cms_stage0_sweep` (about 50 steps; first part 30 Nov, second part 1 Dec) | byte-identical, except the four files listed below |
| `planted_effect_power.py` (about 2 h) and `stepwise_size_adjustment.py` | rerun | byte-identical |
| `eiv_remedy.py` (2000 replicates), `cms_exposure.py` (`SIM_REPS=1000`) | rerun separately at the reported settings | byte-identical |
| Scripts added in this revision: `fold_bootstrap`, `mitigation_ci`, `test_equivalence`, `uncertainty_propagation`, `multiplicity`, `make_fig_flow`, `make_fig_funnel_cms` | rerun in the clean copy | byte-identical (figure files compared with `cmp`) |
| `uncertainty_propagation_oig.py` | rerun | identical except the printed wall-clock seconds |
| `alternatives_comparison.py` | rerun | 40 of 41 lines identical; one cell differs by 0.1 percentage point (primary-size null row, tau 0.90, one estimator: 5.1 instead of 5.2, i.e. 2 of 2,000 replicates). The rerun pinned `OMP_NUM_THREADS=1`; the repository output was produced without it. The cause is probably a thread-count effect in floating-point sums, but it was not tested. The value is not quoted in the text (Table S42 is quoted as ranges) |
| `numbers.json`, `numbers.tex` | `tools/collect_numbers.py` and `tools/make_macros.py` on the rerun outputs | identical to the files of the repository; `tools/check_consistency.py`: 0 errors; `tools/check_text_numbers.py`: 0 problems |

Files that differ between the repository outputs and the rerun, all explained: `primary_cw_output.txt` (section headings no longer carry manuscript table numbers; numbers identical), `coaggregated_features_output.txt` (one heading), `prop1_analytic_output.txt` (whitespace), `flag_rate_summary.txt` (the repository file was older than the script: the rerun adds the columns `obs_exact` and `sig_exact`; all older columns are identical and the new counts, 2 of 39 for T1 and 33 of 39 for T2, are the numbers in Section IV-G). These four files in the repository were replaced by the rerun versions. Three files that the pipeline writes were missing from the repository and were added (`groupwise_smote_confounding.csv`, `groupwise_smote_model_performance.csv`, `misclassification_by_reliability.txt`). `flag_rate_flags.csv.gz` differs only by the gzip timestamp (contents identical; the file is not in the zip because of its size).

## Problems found by the rerun and what was done
1. `run_all.py` ran `cms_exposure.py` with 400 Monte Carlo replicates, while the reported check uses 1000 (`SIM_REPS=1000`): `run_all.py` now passes 1000.
2. `stepwise_size_adjustment.py` hung in a container (OpenMP threads of the histogram gradient-boosting fit in the parent process before the worker pool forks; CPU 0% for 3.5 hours). It runs normally with `OMP_NUM_THREADS=1`; README (reproducibility caveats) now says to set it.
3. The rerun of `eiv_remedy.py` in the first part used 1000 replicates; it was rerun at the script default of 2000 and matches Table S24 / the repository output.

## Limits
Run times were not recorded per step. The seeds of the random-forest tables (S18 Panel C) depend on the Fairlearn and scikit-learn versions (README, Known reproducibility caveats). The comparison is against the outputs of this repository, not against an independent machine; a rerun on the authors' machine would test the environment, not the analysis.
