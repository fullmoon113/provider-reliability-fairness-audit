#!/usr/bin/env python3
"""Consistency checker for manuscript, supplement and repository (T03).
Usage: python tools/check_consistency.py main.tex supplement.tex [main.aux]
Checks: (1) undefined or duplicate \\label/\\ref; (2) supplement tables cited in the main text exist, and 'Table N of the main text'
points at a table with the matching content keyword; (3) numeric [n] citations in the supplement lie inside the reference list;
(4) multi-notation of the same quantity (patterns below); (5) title equality across main, supplement, README, CITATION.cff and the
repository reference; (6) abstract <= 250 words and index terms alphabetical; (7) Table 5 entries against output/numbers.json.
Exit code 1 if any error."""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
main = Path(sys.argv[1]).read_text(); supp = Path(sys.argv[2]).read_text() if len(sys.argv) > 2 else ''
errs, warns = [], []
def E(m): errs.append(m)
# 1 labels
labels = re.findall(r'\\label\{([^}]*)\}', main); refs = re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', main)
for l in sorted({x for x in labels if labels.count(x) > 1}): E(f'duplicate label {l}')
for r in sorted(set(refs) - set(labels)): E(f'undefined \\ref{{{r}}}')
cites = {k.strip() for c in re.findall(r'\\cite\{([^}]*)\}', main) for k in c.split(',')}
bib = re.findall(r'\\bibitem\{([^}]*)\}', main)
for k in sorted(cites - set(bib)): E(f'cited key without bibitem: {k}')
for k in sorted(set(bib) - cites): warns.append(f'bibitem never cited: {k}')
# 1b. hard-coded section references Section~\\mbox{IV-F}: must exist; the heading is listed for a manual check
rom = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII']; sec = -1; sub = 0; heads = {}
for m in re.finditer(r'\\(section|subsection)\*?\{([^}]*)\}', main):
    if m.group(1) == 'section' and not m.group(0).startswith('\\section*'): sec += 1; sub = 0
    elif m.group(1) == 'subsection' and sec >= 0: sub += 1; heads[f'{rom[sec]}-{chr(64 + sub)}'] = m.group(2)
for ref in sorted({m.group(1) for m in re.finditer(r'mbox\{([IV]+-[A-Z])\}', main)}):
    if ref not in heads: E(f'section reference {ref} does not exist')
    else: warns.append(f'section reference {ref} -> "{heads[ref][:60]}"')
# 2 supplement tables
have = {int(x) for x in re.findall(r'subsection\*\{Table S(\d+)\.', supp)}
cited = {int(x) for x in re.findall(r'Tables?[~ ]S(\d+)', main)}
for a, b in re.findall(r'S(\d+)\s*(?:--|through|to)\s*S(\d+)', main): cited |= set(range(int(a), int(b) + 1))
for n in sorted(cited - have): E(f'main cites Table S{n}, not in supplement')
for n in sorted(have - cited): warns.append(f'Table S{n} not cited in main text')
m_all = re.search(r'Tables S1 through S(\d+)', main)
if m_all and int(m_all.group(1)) != max(have): E(f'main says "Tables S1 through S{m_all.group(1)}" but the supplement has S{max(have)}')
mt = {}  # main table number -> caption
for i, m in enumerate(re.finditer(r'\\begin\{table\*?\}.*?\\caption\{(.*?)\}\s*\\label', main, re.S), 1): mt[i] = m.group(1)
for m in re.finditer(r'Table (\d+) (?:of the main text|rows? [\d,\- and]+)', supp):
    n = int(m.group(1)); cap = mt.get(n, '')
    kw = {1: 'Detection disparity', 2: 'attenuation'}.get(n)
    if n not in mt: E(f'supplement points at main Table {n}, which does not exist')
    elif kw and not re.search(kw, cap, re.I): warns.append(f'supplement "{m.group(0)}": caption of main Table {n} lacks keyword ({kw}); check by hand')
# 3 numeric citations in supplement
nbib = len(bib)
for n in sorted({int(x) for x in re.findall(r'(?<![\w.])\[(\d{1,3})\](?!\()', supp)}):
    last = bib[-1] if bib else ''
    if n > nbib: E(f'supplement cites [{n}] but the reference list has {nbib} items')
    elif n == nbib and last not in ('', ) and 'Byeon' in (re.search(r'\\bibitem\{%s\}(.*?)\n\n' % re.escape(last), main, re.S) or [None, ''])[1]: pass
    else: E(f'supplement cites [{n}], which is not the repository entry [{nbib}]; check by hand')
# 4 multi-notation
for pat, msg in [(r'more than one million|over one million|1\.1 million|1,105,159', 'provider count: mixed notations'),
                 (r'\bmost providers\b|\bevery provider\b|\ball but a few providers\b', 'most/every/all-but-few wording'),
                 (r'0\.390|0\.395', 'eta_G values (0.390 null simulation, 0.395 fitted): make sure both are labeled')]:
    found = sorted({m.group(0) for m in re.finditer(pat, main)})
    if len(found) > 1: warns.append(f'{msg}: {found}')
# 5 title
TITLE = 'Unreliable Aggregate Sensitive Attributes Can Manufacture Fairness Gaps'
low = lambda s: re.sub(r'\W+', ' ', s).lower()
srcs = {'main.tex': main, 'supplement.tex': supp}
for f in ('README.md', 'CITATION.cff'):
    p = R / f
    if p.exists(): srcs[f] = p.read_text()
for k, t in srcs.items():
    if not t: continue
    if low(TITLE) not in low(t): E(f'title not found in {k} (expected "{TITLE} ...")')
rep = re.search(r'\\bibitem\{[^}]*\}\s*M\. Byeon and J\. Yang, (.*?)\n\n', main, re.S)
if rep and low(TITLE) not in low(rep.group(1)): E('repository reference in the bibliography has a different title')
if rep and not re.search(r'version\s+[\d.]+', rep.group(1)): warns.append('repository reference lacks a version number')
# 6 abstract and index terms
ab = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', main, re.S)
if ab:
    t = re.sub(r'\\[a-zA-Z]+\*?(\{[^}]*\})?|[$\\{}~]', ' ', ab.group(1)); nw = len(t.split())
    (E if nw > 250 else warns.append)(f'abstract has about {nw} words (limit 250)') if nw > 250 else warns.append(f'abstract about {nw} words (limit 250)')
kw = re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}|\\keywords\{(.*?)\}', main, re.S)
if kw:
    terms = [x.strip() for x in re.split(r',', (kw.group(1) or kw.group(2)).replace('\n', ' ')) if x.strip()]
    if [x.lower() for x in terms] != sorted(x.lower() for x in terms): E(f'index terms not alphabetical: {terms}')
# 7 Table 5 against numbers.json
nj = R / 'output' / 'numbers.json'
if nj.exists():
    N = json.loads(nj.read_text()); tab = re.search(r'\\label\{tab:alg\}(.*?)\\end\{tabular\}', main, re.S)
    mac = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', (R / 'paper' / 'numbers.tex').read_text()))   # expand the table macros before comparing
    if tab:
        body = tab.group(1)
        for _ in range(2):
            for k_, v_ in sorted(mac.items(), key=lambda kv: -len(kv[0])): body = body.replace('\\' + k_, v_)
        def get(key, part): return next((v for k, v in N.items() if k.startswith(key) and part in k), None)
        chk = [('a', get('algorithm1_table.', 'mean age, outer vs middle')), ('b', get('algorithm1_table.', 'mean age, top quartile')),
               ('f', get('real_partition_audit.', '(f) all exclusion types, detector T1, partition top')), ('g', get('real_partition_audit.', '(g) fraud-related exclusion types, detector T1, partition top'))]
        for a, d in chk:
            if not d: continue
            for q in (('stratified', 'unadjusted') if d.get('branch') == 'adjust' else ('unadjusted',)):
                s = f'{d[q]["OR"]:.3f}'
                if s not in body: E(f'Table 5 audit ({a}): {q} OR {s} from numbers.json not found in the table')
            if f'{100*d["M"]:.1f}' not in body: E(f'Table 5 audit ({a}): M {100*d["M"]:.1f} not found')
print(f'{len(errs)} errors, {len(warns)} warnings')
for e in errs: print('ERROR  ', e)
for w in warns: print('warning', w)
sys.exit(1 if errs else 0)
