"""Multiplicity across the Medicare flag-rate audits (reviewer R2-m5).  Reads output/flag_rate_observed.csv (96 audits: 8 specialties x 6 attributes x 2 screening models; 78 fail Stage 0)
and counts the audits whose gap is significant at the 5% level before and after Holm (familywise error) and Benjamini-Hochberg (false discovery rate) correction, for the unadjusted test,
the spline-adjusted test, the exact-panel-size (Mantel-Haenszel) test and the center-split test, separately for the two screening models and over all audits on failing attributes.
Policy stated in the paper: Algorithm 1 is a per-audit decision rule and the audits of Table 6 are descriptive, so no conclusion rests on a single significance test; this script shows
how much the counts change under correction.  Usage: python src/multiplicity.py"""
import sys, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
OUT = __import__('pathlib').Path(__file__).resolve().parents[1] / 'output'
o = pd.read_csv(OUT / 'flag_rate_observed.csv'); buf = io.StringIO()
def P(s=''): print(s); buf.write(s + '\n')
P(f'{len(o)} audits; {int(o.fails_stage0.sum())} on attributes that fail Stage 0')
rows = []
for scope, sub in (('failing attributes, T1', o[(o.fails_stage0) & (o.detector == 'T1')]), ('failing attributes, T2', o[(o.fails_stage0) & (o.detector == 'T2')]), ('failing attributes, both', o[o.fails_stage0]), ('all audits', o)):
    for col, lab in (('p_unadj', 'unadjusted'), ('p_adj', 'spline-adjusted'), ('p_exact', 'exact panel size'), ('p_center', 'center split')):
        p = sub[col].astype(float).clip(lower=1e-300).values; ok = np.isfinite(p); p = p[ok]
        rows.append(dict(scope=scope, test=lab, audits=len(p), raw=int((p < .05).sum()), holm=int(multipletests(p, .05, 'holm')[0].sum()), bh=int(multipletests(p, .05, 'fdr_bh')[0].sum()), bonferroni=int((p < .05 / len(p)).sum())))
t = pd.DataFrame(rows); P(t.to_string(index=False))
# expected number of significant exact-size audits under the null at the 5% level, and a binomial check of the observed count
from scipy.stats import binom
r = t[(t.scope == 'failing attributes, both') & (t.test == 'exact panel size')].iloc[0]; P(f'\nexact panel size, failing attributes: {r.raw} of {r.audits} significant at 5% (expected {0.05*r.audits:.1f} under no gap); P(X >= {r.raw}) = {binom.sf(r.raw-1, int(r.audits), .05):.3g}')
open(OUT / 'multiplicity_output.txt', 'w').write(buf.getvalue())
