#!/usr/bin/env python3
"""Verify the reference list against Crossref.  Needs network access and the 'requests' package.
Usage: python tools/check_refs.py main.tex [--mailto you@example.org] [--offline]
For every \\bibitem it extracts the DOI (if any), asks Crossref for title, journal, year, volume and pages, and compares them with
the entry; entries without DOI are searched by their bibliographic string and the best candidate is listed.
Writes output/reference_check.csv with the columns key, doi, status (match / mismatch / no_doi / not_found / offline), details and candidate.
--offline only parses the list and writes the DOI inventory (no network).  Exit code 1 if a mismatch is found."""
import csv, re, sys, difflib, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]
tex = Path(sys.argv[1]).read_text(encoding='utf-8'); offline = '--offline' in sys.argv
mailto = sys.argv[sys.argv.index('--mailto') + 1] if '--mailto' in sys.argv else ''
items = [(m.group(1), re.sub(r'\s+', ' ', m.group(2)).strip()) for m in re.finditer(r'\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})', tex, re.S)]
clean = lambda s: re.sub(r'[^a-z0-9 ]', '', re.sub(r'\\[a-zA-Z]+|[{}\\\'"`]', '', s).lower())
def title_of(entry):
    m = re.search(r"``(.*?)[,.]?''", entry) or re.search(r'\\emph\{(.*?)\}', entry)
    return m.group(1) if m else ''
rows, bad = [], 0
for i, (key, e) in enumerate(items, 1):
    doi = (re.search(r'10\.\d{4,9}/[^\s,;]+', e) or [None])[0]
    doi = doi.rstrip('.') if doi else None
    row = dict(n=i, key=key, doi=doi or '', status='', details='', candidate='')
    if offline:
        row['status'] = 'offline' if doi else 'no_doi'
    else:
        import requests
        hdr = {'User-Agent': f'check_refs/1.0 (mailto:{mailto})'} if mailto else {}
        try:
            if doi:
                r = requests.get(f'https://api.crossref.org/works/{doi}', headers=hdr, timeout=30)
                if r.status_code != 200: row['status'] = 'not_found'; row['details'] = f'HTTP {r.status_code}'
                else:
                    w = r.json()['message']; t = (w.get('title') or [''])[0]; j = (w.get('container-title') or [''])[0]
                    yr = (w.get('issued', {}).get('date-parts') or [[None]])[0][0]; vol = w.get('volume', ''); pg = w.get('page', '')
                    sim = difflib.SequenceMatcher(None, clean(t), clean(title_of(e))).ratio()
                    issues = []
                    if sim < 0.85: issues.append(f'title similarity {sim:.2f}: Crossref "{t}"')
                    if yr and str(yr) not in e: issues.append(f'year {yr} not in entry')
                    if vol and not re.search(r'vol\. ' + re.escape(str(vol)) + r'\b', e): issues.append(f'volume {vol} not in entry')
                    if pg and pg.split('-')[0] not in e: issues.append(f'first page {pg.split("-")[0]} not in entry')
                    if j and difflib.SequenceMatcher(None, clean(j), clean(e), autojunk=False).find_longest_match(0, len(clean(j)), 0, len(clean(e))).size < min(8, len(clean(j))): issues.append(f'journal "{j}" not found in entry')
                    row['status'] = 'mismatch' if issues else 'match'; row['details'] = '; '.join(issues)
            else:
                r = requests.get('https://api.crossref.org/works', params={'query.bibliographic': e[:300], 'rows': 1}, headers=hdr, timeout=30)
                row['status'] = 'no_doi'
                if r.status_code == 200 and r.json()['message']['items']:
                    w = r.json()['message']['items'][0]; row['candidate'] = f'{(w.get("title") or [""])[0]} | DOI {w.get("DOI")}'
            time.sleep(0.3)
        except Exception as ex:
            row['status'] = 'not_found'; row['details'] = repr(ex)[:120]
    bad += row['status'] == 'mismatch'; rows.append(row)
(R / 'reports').mkdir(exist_ok=True)
with open(R / 'output' / 'reference_check.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
from collections import Counter
print(len(rows), 'entries;', dict(Counter(r['status'] for r in rows)))
for r in rows:
    if r['status'] in ('mismatch', 'not_found'): print(f'[{r["n"]}] {r["key"]}: {r["status"]} {r["details"]}')
sys.exit(1 if bad else 0)
