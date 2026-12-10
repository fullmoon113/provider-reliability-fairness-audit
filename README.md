# Code and data: Unreliable Aggregate Sensitive Attributes Can Manufacture Fairness Gaps

Reproducibility package for

> M. Byeon and J. Yang, "Unreliable Aggregate Sensitive Attributes Can Manufacture Fairness Gaps: A Reliability Check for
> Provider-Level Audits," submitted to *IEEE Access*, 2026.

Archived versions: [10.5281/zenodo.23369042](https://doi.org/10.5281/zenodo.23369042) (concept DOI of all versions; the record lists the DOI of each version).

The paper shows that, when a sensitive attribute is an aggregate of a few patients per provider, apparent fairness gaps in
fraud-detection audits can come from sampling noise in that attribute (its reliability depends on panel size), and
proposes a staged audit (Stages 0-4) and a decision rule (Algorithm 1) to tell this apart from real disparity.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions of the archived outputs (Python 3.13); requirements.txt gives minimum versions
```
Run every script **from the repository root**. Results go to `output/`. All runs use fixed seeds (42 unless stated).

## Quick start

The derived feature table `data/provider_features.csv` is included, so the primary analysis runs without any download:

```bash
python src/primary_cw.py      # primary specification (class weighting): performance, odds ratios, false-positive audit, shrinkage
python src/table4_cw.py       # specificity of the attenuation (seven alternative covariates)
python src/algorithm1_table.py         # Stage 0 and Algorithm 1 applied end to end to the primary dataset
```
To regenerate everything that needs only the files in this repository:

```bash
python run_all.py             # all steps, full simulation sizes (several hours on 2 cores)
python run_all.py --quick     # same steps with small simulation sizes, as a smoke test
python run_all.py --list      # which step needs which input
```
The Medicare flag-rate audit and the LEIE check need two public files that are not redistributed (see `data/DATA.md`):
`python run_all.py --cms2022 cms2022_extract.csv.gz --leie UPDATED.csv`. The group-wise SMOTE specification of the earlier
analysis is kept as a sensitivity analysis (`src/sensitivity_groupwise_smote.py`). To rebuild the feature table from the raw Kaggle files,
put the four `Train_*` CSV files in `data/raw/` and run `python src/01_build_features.py`.

## Stage 0 and Algorithm 1 on your own table

```python
import sys; sys.path.insert(0, 'src')
from stage0 import stage0_reliability
res = stage0_reliability(df, unit='n_patients', attr='mean_age', partition='outer', sigma_w=12.7,
                         eps=0.10, weights=None, detection='detected')   # detection: 0/1 column, NaN-free for the audited rows
print(res['summary'])   # tau^2, Q test, median R, M, eta_G, eta_D, predicted spurious-disparity rate, branch, audit estimate, MDE, decision
```
Without a `detection` column the function returns the Stage 0a quantities only. `src/algorithm1_table.py` prints the full table
for the primary dataset.

## What each script reproduces

| Script | Reproduces |
|---|---|
| `src/01_build_features.py` | Kaggle raw CSVs -> `data/provider_features.csv` (feature table, 5-fold split, partition labels) |
| `src/sensitivity_groupwise_smote.py` | Sensitivity analysis with group-wise SMOTE: model performance, unadjusted and adjusted odds ratios, multi-seed runs, Fairlearn (not the primary specification) |
| `src/reliability_decomposition.py` | Stage 0: variance decomposition (20.75 = 20.50 + 0.247 by moments; REML tau^2 = 0.812), per-provider reliability |
| `src/prespecified_partitions.py` | Partition-independent checks: continuous age, each age tail separately, pooled Q1+Q4 (class-weighted model) |
| `src/cms_coupling_check.py` | Sampling-induced vs substantive coupling of mean patient age and panel size in CMS 2021-2022 |
| `src/noisy_attribute_comparison.py` | Comparison with noise-tolerant fairness methods on the null simulation (conditional-independence check, noise-corrected gap, equalized-odds post-processing); `SD_TRUE=1.65` / `3.47` and `SIM_REPS` select regime and replicates (Table S24 of the supplement) |
| `src/table_s1_or.py` | Odds ratios across five random seeds (Table S15) |
| `src/table4_firth.py`, `src/firth.py`, `src/firth_validate.py` | Seven alternative covariates; Firth penalized-likelihood fits; Holm correction (Table S11). `firth.py` is our own implementation of Firth's logistic regression |
| `src/base_stability.py` | Unadjusted OR across resampling strategies and seeds |
| `src/pipeline_sensitivity.py` | Sensitivity of the shrunken-attribute result to feature set, resampling and sigma^2_true |
| `src/refit_sweep.py` | Shrunken attribute with the model refitted on the same partition (the partition used to resample is the one the disparity is evaluated on) |
| `src/fpr_class_weighting.py` | Class weighting; false-positive-rate side of equalized odds; shrunken rows |
| `src/pooled_smote_no_resampling.py` | Pooled SMOTE and no-resampling comparators |
| `src/fpr_by_strategy.py` | Flag rates among fraud / non-fraud providers by group and strategy |
| `src/null_sim.py`, `src/sim5k.py` | Null simulation (true age effect is zero by construction; 5,000 replicates, seed 20260910) and the CMS-calibrated regimes. `SIM_REPS=50 python src/sim5k.py` gives a quick smoke test |
| `src/make_figures_1_2.py` | Fig. 1 (causal graph, `output/fig1.png`) |
| `src/make_fig2_cw.py` | Fig. 2 (detection rate and panel size by age quartile, `output/fig2.png`) |
| `src/make_null_sim_csv.py`, `src/make_fig_null.py` | Fig. 3 (null-simulation distribution, 5,000 replicates; `output/fig3.png`) |
| `src/make_figure_cms.py` | Fig. S1 (CMS replication, `output/fig4.png`; reads `data/cms_*.csv.gz`) |
| `src/make_fig_exposure.py` | Plot of the exposure table (Table S8; `output/fig5.png`, which is not a figure of the paper; reads `output/cms_exposure.csv`) |
| `src/stage0.py` | Importable Stage 0 check and Algorithm 1: `stage0_reliability(df, unit, attr, partition)` returns REML tau^2 with the boundary likelihood-ratio test and Cochran's Q, per-unit reliability, expected misclassification M, the stratified estimate, the minimum detectable effect and one of six outcomes: attribution supported; true-scale effect of size delta excluded; measured-partition effect excluded with the true scale not assessable; inconclusive; decline to partition (tau^2 not separated from zero); not assessable (suppression) |
| `src/exact_n_summary.py`, `src/stepwise_size_adjustment.py` | Negative control of the size adjustment in the flag-rate audits (T1 flags depend on provider type and panel size only) and simulation of size adjustments when detection depends on size through a step function (Table S25, Panel E) |
| `src/supplement_runs.py`, `src/sim_panelB.py`, `src/supp_moved.py`, `src/make_supplement.py` | Supplement Tables S1 to S47 and Figures S1 to S3: re-runs of selected tables, slope sweep for the null-simulation sensitivity table (Panel B), recorded numbers of the tables moved from the main text; `make_supplement.py OUTDIR` assembles `supplement.tex` from the saved outputs (the exposure table reads `output/cms_exposure.csv`) |
| `src/audit_common.py`, `src/simparams.py` | Shared helpers; `STRATEGY=class_weight` (default, primary) or `group_smote` selects the training strategy and the matching simulation coefficients |
| `src/primary_cw.py`, `src/table4_cw.py`, `src/cw_text_numbers.py` | Primary results under class weighting: detection disparity, specificity of the attenuation, flagging among negatives, fairness and mitigation, shrinkage, partitions and Holm, thresholds, functional forms |
| `src/variance_component_inference.py` | REML tau^2, profile interval, Cochran Q and boundary LRT (Stage 0) |
| `src/rstar_table.py`, `src/misclassification_by_reliability.py` | m(R) and the required reliability R*(eps) |
| `src/prop1_analytic.py` | Analytic prediction of Proposition 1 for the outer, top-quartile and median partitions |
| `src/ablation_size_features.py` | Training without panel-size features (13/10/8 features) for the three classifiers |
| `src/cms_stage0_sweep.py` | Stage 0 for 14 aggregate attributes in CMS files, by panel-size band (11-20, 21-50, 51-100, 101-200, 201-500, 501+) and within specialty (`--zero` sets suppressed counts to 0) |
| `src/cms_exposure.py` | Probability that an audit of m fraud-labeled providers reports a spurious disparity, by specialty, for a grid of size-detection slopes (Table S8) |
| `src/leie_cms_check.py` | External check on CMS providers later excluded in the OIG LEIE list, including the size slope of the flag among excluded providers (Table S27; needs the LEIE file, see `data/DATA.md`). `LEIE_TYPES=1128a1,1128a3,1128b1,1128b7` restricts the exclusion types to fraud-related ones (`output/leie_cms_check_fraudtypes_output.txt`) |
| `src/cms_multi_attribute.py` | Reliability of other aggregate attributes in CMS files |
| `src/corollary1.py` | Corollary 1: factors eta_G and eta_D and the predicted spurious-disparity rate against simulated cells (`output/corollary1_table.csv`) |
| `src/prop1_nonwhite.py` | Proposition 1 prediction for the top quartile of the non-White share (beta-binomial model with the REML tau^2; check of the non-White partition) |
| `src/robustness_extras.py` | Repeated stratified cross-validation (Table S5), top-10% flag rule and threshold sweep for random forest and XGBoost (Table S18) |
| `src/patient_level_audit.py` | Audit with each beneficiary's own age as the sensitive attribute, provider-clustered standard errors (Table S29; needs `data/raw/`) |
| `src/reliability_checks_primary.py` | Random split-half reliability, regression of squared deviations on 1/n, beneficiary bootstrap of the partition (Table S10; needs `data/raw/`) |
| `src/algorithm1_table.py`, `src/algorithm1_table_cms.py` | Output of Stage 0 and Algorithm 1 for the primary dataset and for CMS flag-rate audits |
| `src/algorithm1_sensitivity.py` | Sensitivity of the conclusions of Algorithm 1 to epsilon, alpha_s and delta (81 combinations over seven audits (a)-(g); needs the CMS 2022 extract and the LEIE file) |
| `src/mitigation_size_groups.py`, `src/leie_composition.py` | Equalized-odds mitigation with panel-size quartiles as the constrained feature; composition of the LEIE exclusion labels |
| `src/table4b.py`, `src/mitigation_burden.py` | Detection and false-positive audit by partition; recall, false-positive rate, flag rate and precision before and after mitigation (`mitigation_burden.py RF` uses a random-forest base, Table S18 Panel C) |
| `src/prop2_check.py`, `src/prop2_observed.py` | Proposition 2: partitions on posterior draws, posterior class probabilities and posterior means, in simulation and in the primary dataset |
| `src/flag_rate_common.py`, `src/flag_rate_predict.py`, `src/flag_rate_observe.py` | Medicare flag-rate audit: the prediction script forms no group-flag association and writes `output/flag_rate_predictions.csv` (hashes in `output/flag_rate_prereg.sha256`); the observation script reads the predictions as fixed inputs and writes `output/fig6.png` (Fig. 4 of the paper) |
| `output/flag_rate_prereg_2023.md`, `output/flag_rate_predictions_2023.csv`, `output/flag_rate_observed_2023.csv`, `output/flag_rate_summary_2023.txt` | Out-of-time check of the flag-rate audit on the CMS 2023 file (Table S26, Panel E). The predictions, the criteria and the scripts were deposited in GitHub commit `620173e` (28 November 2026) before the observation script was run. Run with `CMS_YEAR=2023 CMS_PRIOR_EXTRACT=<2022 extract> python src/flag_rate_predict.py <2023 extract> UPDATED.csv`, then the same with `src/flag_rate_observe.py`; the screening-model flags (`output/flag_rate_flags_2023.csv.gz`, 28 MB) are rebuilt by the first step and are not part of the archive |
| `src/cms_artifact_decomposition.py` | Post-extraction decomposition of the Medicare flag-rate gaps into a measurement component (partition on posterior draws) and a composition component; post hoc re-prediction with an empirical detection curve (Table S26, Panel D) |
| `src/make_cms2022_extract.py` | Extracts the columns used from the CMS 2022 "by Provider" file |
| `src/beneficiary_level_variance.py`, `src/permutation_null.py` | Beneficiary-level tests of the true between-provider variance; random re-linking of ages to providers (need `data/raw/`) |
| `src/stage0_betabinom.py`, `src/cms_counts.py` | Beta-binomial Stage 0 for shares and bounds on suppressed counts (completeness gate of Algorithm 1) |
| `src/strata_sensitivity.py` | Type I error and power of the Mantel-Haenszel estimate for 10, 20, 40, 80 and exact strata of panel size (Table S34) |
| `src/cms_gap_identity.py` | Why the Medicare flag-rate gaps exceed the Proposition 1 prediction: identity check with empirical curves, heteroscedastic and beta-binomial variants (Table S35; needs the CMS 2022 extract and the flag-rate outputs) |
| `src/coaggregated_features.py` | Correlated sampling errors of detector features that are averaged over the same beneficiaries as the attribute (Table S32; needs `data/raw/`) |
| `src/fold_bootstrap.py` | Bootstrap of the whole pipeline with fold reassignment for the headline odds ratios (Table S40) |
| `src/multiplicity.py` | Holm, Benjamini-Hochberg and Bonferroni counts over the Medicare flag-rate audits (Table S41; reads `output/flag_rate_observed.csv`) |
| `src/alternatives_comparison.py` | Minimum panel-size exclusion, funnel screening, soft membership, MC-SIMEX, SIMEX and Croon-van Veldhoven predictors in the planted-effect simulation (Table S42) |
| `src/uncertainty_propagation.py` | Parametric bootstrap of Stage 0 (M, r_hat, delta_M, kappa) for Table 5 audits (a)-(e) (Table S43; the CMS extract is an optional argument) |
| `src/uncertainty_propagation_oig.py` | The same bootstrap for Table 5 audits (f) and (g) (1.1 million providers; 200 draws, B_INNER 100; needs the CMS extract and the LEIE file) |
| `tools/check_text_numbers.py` | Provenance check of numbers typed into the text (Sections IV-D/E): each claim must still be in the manuscript and match its output file |
| `output/audit_screen_extraction.csv` | Exploratory screen of 33 records for audits with groups defined by unit-level aggregates (Table S46): extracted fields and coding |
| `src/test_equivalence.py` | Pearson, Wald, likelihood-ratio and Firth tests under the null simulation (Table S44) |
| `src/mitigation_ci.py` | Bootstrap intervals for the equalized-odds and demographic-parity differences before and after mitigation (Table S45) |
| `src/make_fig_flow.py` | Flowchart of Stage 0 and Algorithm 1 (Fig. S2) |
| `tools/make_macros.py`, `tools/collect_numbers.py` | `paper/numbers.tex`: macros for Table 5 and for the numbers quoted in Section IV-I and the data-availability paragraph, generated from `output/numbers.json` |
| `src/real_partition_audit.py` | Algorithm 1 on audits against OIG exclusions (416 all types, 164 fraud-related) that reach the partition branch (Table 5, columns f and g; needs the CMS 2022 extract and the LEIE file) |
| `tools/collect_numbers.py`, `tools/make_macros.py` | `output/numbers.json` with the numbers quoted from the Algorithm 1 outputs and `paper/numbers.tex` macros (partial: Table 5 quantities) |
| `tools/check_consistency.py`, `tools/check_refs.py` | Consistency checks of manuscript, supplement and repository (labels, supplement table citations, title, abstract length, Table 5 against `numbers.json`); Crossref check of the reference list (needs network) |
| `run_all.py` | One command for every step above that its inputs allow |
| `src/planted_effect_power.py`, `src/eiv_remedy.py` | Type I error and power with a planted true effect; errors-in-variables and regression-calibration comparison (Table S24) |
| `src/positive_control_cms.py` | Positive control of Algorithm 1 on the real panel sizes of Medicare Internal Medicine (2021-2022 panel in `data/`; detection simulated, true odds ratio planted): Table 6 of the paper, Table S47; `SIM_REPS` (default 250; 200 reported), `DETECTORS`, `ATTRS`, `NPROC`; `tools/make_table6.py` prints the rows of Table 6 |

Scripts `refit_sweep.py`, `fpr_class_weighting.py`, `pooled_smote_no_resampling.py`, `fpr_by_strategy.py` and
`make_figures_1_2.py` (and `prespecified_partitions.py`) load one another by file name; keep them together in `src/`.

## Data

See [`data/DATA.md`](data/DATA.md). Everything is public and needs no data use agreement. The Kaggle provider file behaves
like synthetic data (random beneficiary-provider linkage), which the paper discloses; the real-data evidence comes from the
CMS Medicare "by Provider" public use files.

## Known reproducibility caveats

- If `stepwise_size_adjustment.py` (or any step that fits a histogram gradient-boosting model before starting a worker pool) stalls at 0% CPU, run `run_all.py` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. With this setting the rerun of 1 December 2026 reproduced the repository outputs; one simulated cell of `alternatives_comparison.py` moved by 0.1 percentage point.

* The exponentiated-gradient (equalized-odds) mitigation depends on the installed Fairlearn version. The mitigation uses a
  randomized classifier, so values are means over 30 prediction draws with fixed seeds (`src/mitigation_burden.py`,
  Fairlearn 0.15). Other versions give slightly different values; the qualitative result is the same: the equalized-odds
  difference falls sharply and recall falls in both groups.
* Base learner of the mitigation: logistic regression, the model audited in the main analysis. With a random-forest base the
  constraint is met in sample and the out-of-fold error rates are unchanged (`python src/mitigation_burden.py RF`; Table S18,
  Panel C).
* The LEIE check (`src/leie_cms_check.py`) fits a classifier on a random split. Its point estimates move with the seed, most of
  all the size slope among excluded providers (Table S27 reports the reference run and the range over 20 seeds).

## Deposited files of the 2023 check

`src/flag_rate_predict.py`, `src/flag_rate_observe.py`, `src/flag_rate_common.py` and `output/flag_rate_predictions_2023.csv` are bound to the SHA-256 digests in `output/flag_rate_prereg_2023.md` (commit `620173e`, 28 November 2026) and must not be edited. `src/flag_rate_common.py` was restored to its deposited content after a docstring edit, so its SHA-256 matches the deposit of commit `620173e`. `flag_rate_flags_2023.csv.gz` is not released; only its SHA-256 is recorded. `reports/HASHES.txt` lists the SHA-256 digests of the other files of the archive.

## Numerical sensitivity

The within-provider age SD is set to 12.7275 and the exact value matters: rounding it to 12.73 changes how a few providers are
classified into the extreme-age partition and so changes some counts. Use the scripts as given; do not retype constants.

## License

Code: MIT (see `LICENSE`). Data files are public-use releases of their original sources and keep their original terms.

## Citation

Please cite the paper (see journal page once published) and this repository.
