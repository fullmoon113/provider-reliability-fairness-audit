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

## Crossref run by the author (1 December 2026, `py -X utf8 tools\check_refs.py paper\main.tex --mailto ...`)

54 entries: 39 without DOI (not queried by DOI), 7 match, 7 flagged, 1 not found. None of the flags is a data error:

| Key | Flag | Reading |
|---|---|---|
| rGilman, rKallus, r21, rFlegal, rPreacher | journal name "not found in entry" | Crossref gives the full journal name; the entry uses the IEEE abbreviation (Ann. Intern. Med., Manage. Sci., Proc. AAAI Conf. Artif. Intell., Amer. J. Epidemiol., Psychol. Methods). Volume, pages and year agree. |
| r15 | journal "Frontiers in Computer Science and Artificial Intelligence" "not found in entry" | The entry contains exactly that name (and agrees with the publisher page, see above). The flag came from the string comparison of the script (Python `difflib` junk heuristic for long strings); fixed with `autojunk=False`. |
| r39 (He et al.) | year 2019 "not in entry" | Crossref's date is the online publication (2019); the entry gives the issue (Biometrics 76(2), June 2020), which is the citation form. |
| rCode | HTTP 404 | Zenodo DOIs are registered with DataCite, not Crossref; the record 10.5281/zenodo.24714474 resolves on Zenodo. |

The 39 entries without a DOI (books, reports, older papers, web pages) were not matched by Crossref; the six checked by hand above are the only online verification of those.
