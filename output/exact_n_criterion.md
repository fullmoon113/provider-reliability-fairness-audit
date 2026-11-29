# Criterion for the negative control of the size adjustment (written before the exact-n estimates were computed)

Screening model T1 sees only provider type and log panel size. Within a specialty its flag is a function of panel size and of the cross-validation fold only, and the fold is assigned at random. Given panel size, the flag is therefore independent of any patient composition, and any size-adjusted association between a composition group and the T1 flag is an error of the adjustment.

Criterion. The size adjustment is validated if the exact-n stratified Mantel-Haenszel estimate (strata = distinct values of panel size) is significant at 5% in at most 5 of the 39 T1 audits on attributes that fail Stage 0, which is the 95% upper bound of a binomial(39, 0.05) count. If it is significant in 6 or more, the cause is reported (candidates: ties at the specialty threshold, variation of the "other" provider-type indicator within a specialty, a mismatch between Tot_Benes and the n used for stratification).

The same estimate is reported for T2, whose flags also depend on utilization and payment fields, and for the 39 audits on attributes that pass Stage 0.
