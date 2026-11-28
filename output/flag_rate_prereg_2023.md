# Specification of the out-of-time check of the Medicare flag-rate audit (data year 2023), deposited before the observation script was run

Purpose. The 2022 analysis (Section IV-G) was run with predictions and observations in one session. For the 2023 file the predictions and the criteria below are
deposited with a time stamp (commit or OSF upload) before src/flag_rate_observe.py is run on the 2023 data.

Data. CMS Medicare Physician and Other Practitioners by Provider, data year 2023 (MUP_PHY_R25_P05_V20_D23_Prov.csv), providers with more than ten beneficiaries that are also
present in the 2022 file (1,134,912); panel size n = Tot_Benes (2023). The 2022 file supplies the previous-year values for the estimate of sigma_w of mean age.
Labels: providers in the OIG LEIE (file UPDATED.csv, latest exclusion date 2026-10-20) excluded on or after 2024-01-01 (262).
Everything else as in output/flag_rate_prereg.md: detectors T1 and T2 (flag = 10% highest out-of-fold scores within each specialty), the eight largest specialties,
six attributes, outer-versus-middle partition, Stage 0 with exact M and the failing rule M > 10%, predictions P1 (constant mean) and P2 (mean trend).
Run: CMS_YEAR=2023 CMS_PRIOR_EXTRACT=<2022 extract> python src/flag_rate_predict.py <2023 extract> UPDATED.csv

Predictions (this deposit). 96 audits, of which 80 fail Stage 0 (40 per detector). Median predicted log odds ratio over all audits: T1 0.14 (P1) and 0.31 (P2); T2 0.07 and 0.12.

Criteria fixed now, to be evaluated on the 2023 observations without change:
 C1. Sign: the observed unadjusted log odds ratio has the sign of the P1 prediction in at least 75% of the 96 audits, evaluated separately for T1 and T2.
 C2. Size: the slope of the observed on the predicted unadjusted log odds ratio (P1) is reported with its correlation; the 2022 result (observed gaps about three times the predicted ones) is replicated
     if the slope of the median observed on the median predicted value over the failing audits exceeds 1.5.
 C3. Prediction criterion of the 2022 analysis (|log OR_unadjusted - log OR_P1| <= max(2 SE, 0.05)) is reported as the number of failing audits that satisfy it; no threshold is set.
 C4. Negative control: for T1, at most 5 of the 40 failing audits are significant (p < 0.05) after stratification on exact panel size (Mantel-Haenszel); for T2 the number is reported.
All 96 audits are reported whether or not a criterion holds.

SHA-256 of the files of this deposit
 output/flag_rate_predictions_2023.csv   b7aa18124357d2f2d454d597600571cbda9155c2f47f5ad186501805778874de
 output/flag_rate_flags_2023.csv.gz      0e38aaf72fbcef43a41da3326df0171685f4daed426dea8a8750d9cde1229bd5
 src/flag_rate_common.py                 e279388242d21f72875475f0e9cd14d570d768265b927a04372acd7f68fcf57a
 src/flag_rate_predict.py                ef2905341a722231fdc9f2d0f3047e1e8bf453c44a471e758894dcfb45224a9d
 src/flag_rate_observe.py                c40c80bb305255456c086bea39db947bff7b8b3fa3305d178179291a1cf5e0d7
