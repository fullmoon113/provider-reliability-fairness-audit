#!/usr/bin/env python3
"""Provenance check for numbers typed into the text (T02, hard-coded numbers).  Each claim is (token as it appears in the manuscript, output file, regex that must match in that file);
the check fails when the token is no longer in the manuscript or the regex no longer matches the output file (for example after a rerun that changed a number).
Usage: python tools/check_text_numbers.py MAIN.tex"""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / 'output'
main = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else (R / 'paper' / 'main.tex').read_text()
main = re.sub(r'\\(?:mbox|mathrm|textit)\{([^}]*)\}', r'\1', main).replace('\\%', '%').replace('~', ' ')

def PC(attr, orr, det='T1', **kw):
    """Regex of one row of output/positive_control_cms.csv (Table 6); kw: column index -> required text (columns: 7 supported, 8 true, 9 meas, 10 inconcl, 13 unadj, 14 exact-n, 17 oracle)."""
    f = ['[^,\n]*'] * 21; f[0], f[1], f[2], f[3] = attr, det, re.escape(orr), '200'
    for k, v in kw.items(): f[int(k[1:])] = re.escape(v)
    return ','.join(f)
C = [
 # IV-D (sampling error alone) and Section IV-C
 ('13 beneficiaries against 47', 'cw_text_numbers_output.txt', r'ext median 13\.0 mid 47\.0'),
 ('from 1.01% to 25.77%', 'COMPUTED', r'1\.01 25\.77'),
 ('0.431 for the outer-versus-middle split', 'prop1_analytic_output.txt', r'0\.431'),
 ('0.508 for the top quartile', 'prop1_analytic_output.txt', r'0\.508'),
 ('observed values are 0.477, 0.444 and 1.067', 'cw_text_numbers_output.txt', r'extreme\s+unadj 0\.477.*\n.*top\s+unadj 0\.444'),
 ('87.1% of 5,000', 'sim_panelB_0.5_0.75_1.0.json', r'"fpr_u": 87\.14'),
 ('4.3% after adjustment', 'sim_panelB_0.5_0.75_1.0.json', r'"fpr_a": 4\.32'),
 ('median OR 0.34', 'permutation_null_output.txt', r'median uOR 0\.339'),
 ('significant in 98.4%', 'permutation_null_output.txt', r'significant 98\.4%'),
 ('after adjustment, in 5.1%', 'permutation_null_output.txt', r'adjusted significant 5\.1%'),
 ('92.6th percentile', 'permutation_null_output.txt', r'percentile of permutation uOR: 92\.6'),
 # IV-E (shrinkage)
 ('from 4.55 to 0.38 years', 'primary_cw_output.txt', r'SD observed 4\.55 -> shrunken 0\.376'),
 ('only 62.3% of providers keep their group', 'primary_cw_output.txt', r'membership kept 62\.3%'),
 ('fraud prevalence rises from 4.8% to 12.9%', 'primary_cw_output.txt', r'fraud prevalence 12\.9% \(was 4\.8%\)'),
 ('OR 2.26', 'primary_cw_output.txt', r'unadj 2\.262'),
 ('OR 1.45;', 'primary_cw_output.txt', r'unadj 1\.447'),
 ('(OR 0.81 to 1.14)', 'primary_cw_output.txt', r'adj 0\.807[\s\S]*adj 1\.141'),
 ('unadjusted odds ratio of 0.96 (median over 1,000 draws)', 'prop2_observed_output.txt', r'median OR 0\.964'),
 ('gives 0.96 per SD', 'prop2_observed_output.txt', r'OR 0\.963'),
 ('67.0% of replicates', 'prop2_check_output.txt', r'posterior mean partition \(known tau\)\s+1\.893 1\.093 3\.231\s+66\.95'),
 ('in 5.2% and 0.5%', 'prop2_check_output.txt', r'posterior draw partition \(known tau\)\s+[\d.]+ [\d.]+ [\d.]+\s+5\.20[\s\S]*posterior probability, no size term \(known tau\)\s+[\d.]+ [\d.]+ [\d.]+\s+0\.45'),
 ('86.4% for the observed partition', 'noisy_sd0.9.txt', r'86\.4%'),
 # abstract and Table 3

 # IV-I positive control (Table 6)
 ('84,859 Internal Medicine providers of the 2021--2022 Medicare panel (median 218 beneficiaries)', 'positive_control_cms_output.txt', r'84859 providers, median n = 218'),
 ('within-provider SD of 12.8 years', 'positive_control_cms_output.txt', r'sigma_w = 12\.79'),
 ('rejects in 4.0% and 4.5%', 'positive_control_cms.csv', PC('mean age', '1.0', c14='4.0') + r'[\s\S]*' + PC('female', '1.0', c14='4.5')),
 ('rejects in 93.5% (mean age) and 77.5% (share female)', 'positive_control_cms.csv', PC('mean age', '0.85', c14='93.5') + r'[\s\S]*' + PC('female', '0.85', c14='77.5')),
 ('and at 0.70 in 100% and 99.5%', 'positive_control_cms.csv', PC('mean age', '0.7', c14='100.0') + r'[\s\S]*' + PC('female', '0.7', c14='99.5')),
 ('supports attribution in 4.0% of null replicates, in 71.5% at 0.85 and in 96.0% at 0.70', 'positive_control_cms.csv', PC('female', '1.0', c7='4.0') + r'[\s\S]*' + PC('female', '0.85', c7='71.5') + r'[\s\S]*' + PC('female', '0.7', c7='96.0')),
 ('supports attribution in no replicate at any effect size', 'positive_control_cms.csv', PC('mean age', '1.0', c7='0.0') + r'[\s\S]*' + PC('mean age', '0.85', c7='0.0') + r'[\s\S]*' + PC('mean age', '0.7', c7='0.0') + r'[\s\S]*' + PC('mean age', '0.5', c7='0.0')),
 ('measured partition in 94.5% of replicates and at the true scale in 5.5%', 'positive_control_cms.csv', PC('mean age', '0.7', c8='5.5', c9='94.5')),
 ('correlation 0.36', 'COMPUTED2', r'0\.36'),
 ('96% of replicates for the share of female beneficiaries', 'positive_control_cms.csv', PC('female', '0.7', c7='96.0')),
]
bad = 0
for tok, files, rx in C:
    in_main = tok in main
    fs = files.split('|'); txt = ''
    if files == 'COMPUTED':
        sys.path.insert(0, str(R / 'src')); from audit_common import load; import pandas as pd
        d = load(); pr = d.groupby(pd.qcut(d.TotalUniqueBene, 4, labels=False, duplicates='drop')).Fraud.mean() * 100
        from decimal import Decimal, ROUND_HALF_UP
        h = lambda x: str(Decimal(repr(round(float(x), 9))).quantize(Decimal('0.01'), ROUND_HALF_UP)); txt = h(pr.iloc[0]) + ' ' + h(pr.iloc[-1]); fs = []
    if files == 'COMPUTED2':      # correlation of mean age with log panel size among the Internal Medicine providers of the 2021-2022 panel
        import pandas as pd, numpy as np
        pn = pd.read_csv(R / 'data' / 'cms_2021_2022_merged.csv.gz'); pn = pn[pn.Rndrng_Prvdr_Type_22 == 'Internal Medicine']
        txt = f"{np.corrcoef(pn.Bene_Avg_Age_22, np.log(pn.Tot_Benes_22))[0, 1]:.2f}"; fs = []
    for f in fs:
        p = OUT / f
        if p.exists(): txt += p.read_text(errors='ignore') + '\n'
    ok_out = True if rx is None else re.search(rx, txt) is not None
    if rx is None: ok_out = None
    if not in_main: print(f'MISSING IN TEXT: {tok!r}'); bad += 1
    elif ok_out is False: print(f'NOT IN OUTPUT {files}: {tok!r} (pattern {rx})'); bad += 1
    elif ok_out is None: print(f'unchecked (no pattern): {tok!r}')
print(f'{len(C)} claims, {bad} problems')
sys.exit(1 if bad else 0)
