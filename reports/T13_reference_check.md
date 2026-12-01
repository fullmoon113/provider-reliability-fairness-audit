# T13 reference check (R3-M5)

Crossref and doi.org are not reachable from the workspace (network allowlist), so `tools/check_refs.py` ran offline only:
54 entries, 39 without DOI, 15 DOI-bearing entries not queried. Online check by hand through web search and publisher pages:

| Key | Result |
|---|---|
| rByun (r24) | authors, title, PMLR 238, pp. 4339-4347, 2024 match the PMLR page |
| rCelis (r17) | authors, title, PMLR 139, pp. 1349-1361, 2021 match the PMLR page |
| r15 Hossain and Hasan | authors, title, journal, vol. 5 no. 3, pp. 35-44, 10 Mar 2026, doi 10.32996/jcsts.2026.5.3.4 match the publisher page |
| r19 Ghosh et al. | exists, AIES 2023 (NSF PAR record); page range not confirmed |
| r21 Liao and Naghizadeh | exists, AAAI 2023, vol. 37; page range not confirmed (publisher page blocked) |
| rBarocas | exists (arXiv 2103.06076); AIES 2021 venue and pages not confirmed (dblp blocked) |

The other 48 entries were not checked online. Author action: `python tools/check_refs.py paper/main.tex --mailto <address>` on a networked machine; write the result into `reports/T13_refs.csv`.
