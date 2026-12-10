# Changelog

## 1.9 (10 December 2026)
- `src/algorithm1_sensitivity.py`: row (g) of the sensitivity grid is the audit of Table 5 (g) (OIG fraud-related exclusions, mean age, top quartile, flag T1); `output/algorithm1_sensitivity_output.txt` contains the recomputed line, rows (a) to (f) are unchanged.
- `src/make_supplement.py`, `src/supp_moved.py`: Table S6 contains the seven audits of Table 5; values of Table S25 are rounded half-up as in Table 4; Panel D2 of Table S25 has a column for the audit (primary, large, high-reliability) and defines "Excluded" as excluded at the true scale; the notes of Table S11, Figure S1 and Figure S2 and a table reference of Table S36 point to the right tables; Table S40 fits the page; the first page states that reference numbers refer to the main text.
- `README.md`, `CITATION.cff`: version; the concept DOI covers all versions.
- `reports/HASHES.txt`: SHA-256 list of the files of the archive.

## 1.8 (10 December 2026)
- `src/stage0.py`: docstring states the conditions of "attribution supported" as in Algorithm 1 (the estimate is significant at level 0.05 and the unadjusted center split is not) and that the center split is computed in both branches. No change to the computations.
- `src/make_supplement.py`: Table S27 gains a panel with the eight audits against the OIG exclusion labels (flags ranked within specialty); notes of Tables S8 and S27 state which flag ranking each value refers to.
- `tools/make_macros.py`, `tools/collect_numbers.py`: Table 5 reports Cochran's Q p-value beside the likelihood-ratio p-value; the minimum detectable effect is shown as "none" below 0.05.
- `tools/check_text_numbers.py`: claims for the numbers of the exclusion-label audits, the decomposition of the flag-rate gaps and the slopes of the 2023 check (46 claims).
- `src/flag_rate_common.py` restored to the content deposited in commit 620173e (SHA-256 e279388242d21f72875475f0e9cd14d570d768265b927a04372acd7f68fcf57a).
- Housekeeping: removed duplicated output files from the repository root, intermediate files and caches, and a duplicate of `data/provider_features.csv`; `output/smote_runs/` is now `output/sensitivity_smote/`; the extraction file of Table S46 is `output/audit_screen_extraction.csv`; SHA-256 list in `reports/HASHES.txt`.

## 1.7 (9 December 2026)
- New: `src/positive_control_cms.py`, a positive control of Algorithm 1 on the real panel sizes of the 84,859 Medicare Internal Medicine providers of the 2021-2022 panel, with a simulated detection outcome and a planted odds ratio (Table 6 of the paper, Table S47). `tools/make_table6.py` prints the table.
- `run_all.py`: the new step. `tools/check_text_numbers.py`: claims on the positive control.

## 1.6
- `src/stage0.py`: the share of the effect that survives on the measured partition, kappa, is capped at 1; Stage 0 returns the attenuated margin, the true-scale minimum detectable effect and four conclusions, plus the two stop outcomes (decline to partition, not assessable).
- `src/algorithm1_table_cms.py`: six attributes with the completeness gate. `src/planted_effect_power.py`: `PLANTED_SUBSET` option.
- Tables S32 to S46 and Figures S1 to S3 of the supplement; `src/fold_bootstrap.py`, `src/multiplicity.py`, `src/alternatives_comparison.py`, `src/uncertainty_propagation.py`, `src/test_equivalence.py`, `src/mitigation_ci.py`, `src/make_fig_flow.py`.
- `tools/collect_numbers.py`, `tools/make_macros.py`, `tools/check_consistency.py`, `tools/check_refs.py`; `output/numbers.json` and `paper/numbers.tex`.
- Out-of-time check on the CMS 2023 file: predictions, criteria and scripts in commit 620173e.

Earlier versions: see the Zenodo record and the commit history.
