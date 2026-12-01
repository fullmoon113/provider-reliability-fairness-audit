# T33. Screening of fairness and disparity audits (R2-M4): protocol, flow, counts

**Status: screen completed within the limits stated below; counts are in the manuscript (Section II-B) and in Table S46.**

## Result
Of 33 records opened, 26 were assessed (abstract or full text retrieved) and 7 could not be retrieved (bot check or error). Of the 26 assessed:
- 12 defined groups by a unit-level or area-level aggregate (N = 12),
- 13 defined groups by individual attributes and 1 used a physician-count attribute of three practices (all 14 excluded),
- among the 12: k = 3 stated or applied a minimum number of cases per unit for the aggregate (Sanghavi and Chen 2023; Meyers et al. 2021; Kung et al. 2025), j = 1 assessed the reliability of the aggregate (Meyers et al. 2021).

Manuscript sentence (Section II-B): "of 12 audits we screened that defined groups by unit-level aggregates, 3 applied a minimum unit size and 1 assessed reliability (Table S46)". Per-record fields: `output/t33_extraction.csv`; formatted table: Table S46.

## What this is and is not
It is an exploratory screen, not a systematic review. Deviations from the protocol below, all forced by the workspace:
1. No database search. PubMed, ACM DL, IEEE Xplore and Google Scholar are not reachable. Records came from general web search (30 Nov to 1 Dec 2026) with queries on hospital-, facility-, school- and area-level fairness or disparity audits, safety-net and minority-serving hospital definitions, Medicare Advantage ratings, nursing-home composition and area-deprivation fairness.
2. One coder, no second coder, no kappa. The text of each page was read through an automated page-extraction step with the six extraction questions below; where the extraction said "not stated" the field is coded as not reported. A human reader of the full text could code some fields differently.
3. The sample is what the search reached. It is weighted toward health-services papers on hospital peer groups and contains few machine-learning fairness papers that use unit aggregates. The counts describe this sample, not the literature, and the manuscript says so.
4. Coding rules fixed before the counts: minimum unit size requires a stated minimum denominator for the aggregate (a bed-count covariate does not count); reliability requires a reliability, intraclass or precision measure of the aggregate itself (confidence intervals of outcomes do not count). Wang et al. 2024 was coded "not recorded" for unit sizes because that field was not captured when the page was read.

## Protocol (full version, for the authors if a database run is wanted)
- Databases: PubMed, ACM DL, IEEE Xplore, Google Scholar (first 200 hits), 2018-2026.
- Query: ("fairness" OR "bias" OR "disparit*") AND ("audit*" OR "disaggregated evaluation") AND ("provider" OR "hospital" OR "physician" OR "practice" OR "facility" OR "school" OR "neighborhood" OR "area-level").
- Inclusion: fairness or disparity evaluation of a unit-level model or measure in which the attribute defining the groups is described.
- Extraction: unit type; attribute defining the groups; aggregate over the unit's individuals or not; distribution of unit size reported; reliability or precision of the aggregate assessed; unit size adjusted for.
- Two coders on a 20% sample; PRISMA-style flow numbers.

## Flow
opened 33 -> retrievable 26 -> unit/area aggregate 12 (included) / individual or other attribute 14 (excluded); not retrievable 7.
