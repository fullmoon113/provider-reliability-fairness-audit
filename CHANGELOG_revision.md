# Changes in version 1.7 (9 December 2026)

- New: `src/positive_control_cms.py`, a positive control of Algorithm 1 on the real panel sizes of the 84,859 Medicare Internal Medicine providers of the 2021-2022 panel (`data/cms_2021_2022_merged.csv.gz`). Detection is simulated (Medicare has no fraud labels); a true odds ratio of 0.5 to 1.0 is planted on the outer quartiles of the true mean age (trend and variance taken from the panel) or of the share of female beneficiaries (Stage 0 estimates of the real audit, constant mean); screening-model size slopes of T1 and T2; 200 replicates per cell. Outputs: `output/positive_control_cms.csv`, `output/positive_control_cms_output.txt`, `output/positive_control_cms_replicates.csv.gz`. Main text: new Table 6 and a paragraph at the end of Section IV-I; Table S47; limitation 10 updated. `tools/make_table6.py` prints the rows of Table 6.
- `src/make_supplement.py`: Table S47 added. `run_all.py`: the new step (about 50 minutes with two processes at 200 replicates). `tools/check_text_numbers.py`: ten claims on the positive control (32 in all; 0 problems).
- Manuscript wording: "exact panel size" is used only for audits stratified on the exact number of beneficiaries (Medicare); the primary dataset (506 labeled providers) is stratified on 20 quantile strata of panel size. Differences between repeated numbers (87.1, 86.4 and 86.8 per cent; 0.431 and 0.432; 2 of 39 and 3 of 48; 35 of 78 before and 27 after Holm correction) are explained where they are first used. Funding statement added.
- Not changed: all earlier outputs, scripts and numbers.

# Changes in version 1.6 (revision of the IEEE Access submission)

Code
- `src/stage0.py`: the share of the effect that survives on the measured partition, kappa, is capped at 1; Stage 0 returns the
  attenuated margin, true-scale MDE and the four conclusions (attribution supported / true-scale effect excluded /
  measured-partition effect excluded, true scale not assessable / inconclusive); completeness gate (more than 10% blank defining
  count among audited units -> not assessable); `partition` branch uses the unadjusted estimate on the observed attribute.
- New: `src/stage0_betabinom.py` (beta-binomial Stage 0 for shares), `src/cms_counts.py` (bounds on suppressed counts),
  `src/strata_sensitivity.py` (number of strata of the Mantel-Haenszel estimate), `src/cms_gap_identity.py` (decomposition of the
  Medicare gap), `src/coaggregated_features.py` (correlated sampling errors of co-aggregated features), `src/real_partition_audit.py`
  (audits against LEIE exclusions that reach the partition branch).
- `src/algorithm1_sensitivity.py`: seven audits (a)-(g), 81 combinations of epsilon, alpha_s, delta, kappa_min; needs the LEIE file.
- `src/algorithm1_table_cms.py`: six attributes with the completeness gate.
- `src/planted_effect_power.py`: `PLANTED_SUBSET` option for the kappa cap check.
- `src/make_supplement.py`: Tables S32-S37 and Fig. S1 added (S36, S37 and Fig. S1 moved from the main text); main-text table
  numbers in the notes updated.
- `run_all.py` lists the new steps. `tools/`: `collect_numbers.py`, `make_macros.py`, `check_consistency.py`, `check_refs.py`.
- `output/numbers.json`, `paper/numbers.tex`: Table 5 (all cells) and the numbers quoted in Section IV-I and the data-availability paragraph; other sections still carry hard-coded numbers.
- New in the second pass: `fold_bootstrap.py`, `multiplicity.py`, `alternatives_comparison.py`, `uncertainty_propagation.py`, `test_equivalence.py`, `mitigation_ci.py`, `make_fig_flow.py` (supplement Tables S40-S45, Fig. S2).

Manuscript (itemized in Appendix A of the response letter)
- Abstract, introduction, contribution list, conclusion recalibrated; Box 1 and Algorithm 1 aligned (primary: stratified on exact
  panel size; secondary: posterior draws; never posterior means).
- Stage 0: completeness gate and tolerance linked to the profiling threshold (Table S33).
- Decision rule: equivalence on the scale of the measured partition; four conclusions; kappa_min.
- Section IV-G: decomposition of the Medicare gap (Table S35); prospective 2023 check with predictions deposited in commit 620173e.
- Section IV-I and Table 5: seven audits, two of them real audits that reach the partition branch.
- Limitations rewritten (ten items). 24 references removed (81 to 54 entries).
- Data availability, repository reference [54] and the supplement point to version 1.6 (DOI to be inserted after the Zenodo release).

## Third pass (1 December 2026)
- T33: exploratory screen of 33 records (26 read, 12 audits with unit-level aggregate groups; 3 with a minimum unit size, 1 with a reliability assessment): `output/t33_extraction.csv`, Table S46, `reports/T33_mini_review_protocol.md`; Section II-B states the counts.
- T02: abstract, introduction, Section IV-D/E and conclusion numbers for audit (a) are macros (`NumAun`, `NumAR`, `NumAkappa`, `NumBkappa`); `tools/check_text_numbers.py` checks the typed numbers of Sections IV-D/E against their output files. The check found one rounding error (0.45% printed as 0.4%; now 0.5%).
- Table 5: bootstrap intervals of M and the predicted spurious-disparity rate for audits (a)-(g) (`uncertainty_propagation_oig.py` for (f), (g)).
- T01/T51: full clean-copy rerun (`OMP_NUM_THREADS=1`) compared with the repository outputs; identical except the cases listed in `reports/T01_baseline_diff.md`. Found and fixed: `run_all.py` default for `cms_exposure` (now 1000 replications, as reported), and the OpenMP/fork stall of the stepwise script (README caveat). `reports/T51_hashes.txt` regenerated.
- T13: Crossref run by the author on 1 December 2026: 7 match, 7 flags (journal abbreviations, online year, Zenodo DOI; no data error), 39 entries without DOI not matched (`reports/T13_reference_check.md`); `check_refs.py` reads and writes UTF-8 and compares journal names without the junk heuristic.
