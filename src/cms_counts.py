"""Category counts of the Medicare 'by Provider' file for the share attributes, with the suppression rule of CMS.
CMS blanks a category count of 1 to 10 (and the complementary category with it), so a blank count is known only to lie in 0..10 or, for a binary split with both
categories blank, in 0..10 or n-10..n.  count_bounds() returns, for each provider, the interval(s) of the count that defines the share and a flag for a blank
defining count (the unit is then 'incomplete'; see stage0_betabinom.completeness_gate).  The share of non-White beneficiaries is defined by the White count
only, which CMS blanks together with any other suppressed race category; its interval is the whole range 0..n, so it is never informative when blank."""
import numpy as np, pandas as pd

def count_bounds(d, attr):
    n = d.n.to_numpy(float); k = len(d); nan = np.full(k, np.nan)
    if attr == 'female':
        F, Mc = d.Bene_Feml_Cnt, d.Bene_Male_Cnt
        exact = F.notna(); alt = (~exact) & Mc.notna()
        lo = np.where(exact, F, np.where(alt, n - Mc, 0.0)); hi = np.where(exact, F, np.where(alt, n - Mc, 10.0))
        lo2 = np.where(exact | alt, np.nan, n - 10); hi2 = np.where(exact | alt, np.nan, n)
        return dict(y_lo=lo, y_hi=hi, y_lo2=lo2, y_hi2=hi2, blank=(~exact & ~alt).to_numpy(), n=n)
    if attr == 'dual-eligible':
        F, Mc = d.Bene_Dual_Cnt, d.Bene_Ndual_Cnt
        exact = F.notna(); alt = (~exact) & Mc.notna()
        lo = np.where(exact, F, np.where(alt, n - Mc, 0.0)); hi = np.where(exact, F, np.where(alt, n - Mc, 10.0))
        lo2 = np.where(exact | alt, np.nan, n - 10); hi2 = np.where(exact | alt, np.nan, n)
        return dict(y_lo=lo, y_hi=hi, y_lo2=lo2, y_hi2=hi2, blank=(~exact & ~alt).to_numpy(), n=n)
    if attr in ('age 65-74', 'age 75-84'):
        c = d['Bene_Age_65_74_Cnt' if attr == 'age 65-74' else 'Bene_Age_75_84_Cnt']; ex = c.notna()
        return dict(y_lo=np.where(ex, c, 0.0), y_hi=np.where(ex, c, 10.0), y_lo2=nan, y_hi2=nan, blank=(~ex).to_numpy(), n=n)
    if attr == 'non-White':
        W = d.Bene_Race_Wht_Cnt; ex = W.notna(); y = n - W
        return dict(y_lo=np.where(ex, y, 0.0), y_hi=np.where(ex, y, n), y_lo2=nan, y_hi2=nan, blank=(~ex).to_numpy(), n=n)
    return dict(y_lo=None, y_hi=None, y_lo2=None, y_hi2=None, blank=np.zeros(k, bool), n=n)       # mean age: no counts
