# T13. Manual check of the 14 references that carry a DOI (web search, 30 November 2026)

`tools/check_refs.py` (Crossref) could not be run in the cloud workspace (no network). As a substitute, the DOI-bearing
references were looked up by web search; the search results give title, journal, volume and pages from the publisher, RePEc or
arXiv records. Result: no mismatch found. Not every field could be seen for every entry.

| Key | Result |
|---|---|
| rKallus | Management Science 68(3), 1959-1981 (2022): matches |
| rRath | J. Bus. Econ. Stat. 30(4), 546-553 (2012): matches |
| rWDS | Biometrics 59(1), 36-42 (2003): matches |
| r39 (He et al.) | Biometrics 76(2), 654-663 (2020): matches |
| r15 (Hossain and Hasan) | The DOI prefix 10.32996/jcsts belongs to Al-Kindi Publisher; RePEc lists Frontiers in Computer Science and Artificial Intelligence (series fcsai0, volume 5, 2026) under the same publisher, so journal name and DOI prefix are consistent. The article itself did not come up in this search; the volume, issue and pages (5(3), 35-44) rest on the publisher page seen earlier. Check once more by hand. |
| r19, r21, rFoulds | existence, title, venue and year confirmed; page ranges not seen in the search results |
| rGilman, rLouis, rShen, rMis, rFlegal, rPreacher | standard references; DOI, volume and pages not re-opened in this check |
| rCode | DOI pending (Zenodo v1.6) |

Still to do on a machine with network access: `python tools/check_refs.py paper/main.tex --mailto <address>`.
