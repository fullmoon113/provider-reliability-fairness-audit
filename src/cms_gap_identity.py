"""Why the observed Medicare flag-rate gaps exceed the predicted ones (paper Section IV-G; Table S-Gap).  Post hoc, after the predictions of flag_rate_predict.py.
For screening model T1, a provider's flag depends within a specialty on panel size only, so Proposition 1(i) is an identity once pi(n), the probability that a provider of
panel size n belongs to the extreme group, is the true one: the observed odds ratio of the measured partition must equal the prediction that uses the empirical pi(n) and h(n).
Predictions of the log odds ratio of being flagged, outer-versus-middle partition, audited units = providers not excluded:
  P0  nonparametric: pi(n) and h(n) are the group share and the flag rate within K equal-count bins of panel size (K = 50, 100, 200)
  P1  Proposition 1, normal attribute with a constant mean                      (flag_rate_predictions.csv)
  P2  P1 with the mean trend in log panel size                                    (flag_rate_predictions.csv)
  P3  P2 with a dispersion tau^2(n) estimated by panel-size band (REML on the residuals of the trend; linear interpolation in log n)
  P4  P3 for shares replaced by the beta-binomial model of stage0_betabinom (mean trend and dispersion trend; complete-case units only)
h(n) of P1-P4 is the quadratic logistic fit of the original predictions; 'emp' repeats P1-P4 with the flag rate in 40 equal-count bins of log panel size.
Complete-case audit: the same quantities on the providers whose defining count is reported (shares) - the measured attribute is then not a function of an imputed value.
Usage: python src/cms_gap_identity.py CMS2022_EXTRACT.csv.gz       (reads output/flag_rate_flags.csv.gz, flag_rate_predictions.csv, flag_rate_observed.csv)"""
import sys, os; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm
from flag_rate_common import *
from stage0 import _reml
from cms_counts import count_bounds
import stage0_betabinom as bb
d = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); pr = pd.read_csv(OUT / 'flag_rate_predictions.csv'); ob = pd.read_csv(OUT / 'flag_rate_observed.csv')
assert (fl.NPI.values == d.NPI.values).all()
d['y'] = fl.y.values; d['T1'] = fl.flag_T1.values; d['T2'] = fl.flag_T2.values
BANDS = [11, 21, 51, 101, 201, 501, 10 ** 9]

def logor_tab(G, f):
    a = (G * f).sum() + .5; b = (G * (1 - f)).sum() + .5; c = ((1 - G) * f).sum() + .5; e = ((1 - G) * (1 - f)).sum() + .5
    return float(np.log(a * e / (b * c)))

def pred_logor(h, pi, wt):
    pb = (wt * pi).sum(); p1 = (wt * h * pi).sum() / pb; p0 = (wt * h * (1 - pi)).sum() / (1 - pb)
    return float(np.log((p1 / (1 - p1)) / (p0 / (1 - p0))))

def h_quad(ln, f, aud):
    X = sm.add_constant(np.column_stack([ln, ln ** 2]))
    return 1 / (1 + np.exp(-X @ sm.Logit(f[aud], X[aud]).fit(disp=0, maxiter=100).params))

def h_emp(ln, f, aud, nb=40):
    b = pd.qcut(ln[aud], nb, labels=False, duplicates='drop'); m = pd.Series(f[aud]).groupby(b).mean()
    edges = np.quantile(ln[aud], np.linspace(0, 1, len(m) + 1)); idx = np.clip(np.searchsorted(edges, ln, side='right') - 1, 0, len(m) - 1)
    return m.values[idx]

def gauss_pi(a, n, sw, q, hetero):
    v = sw ** 2 / n; ln = np.log(n); Z = np.column_stack([np.ones(len(a)), ln, ln ** 2]); mn = Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    if not hetero:
        t2, _ = _reml(a - mn, v); s = np.sqrt(t2 + v)
    else:
        bi = np.digitize(n, BANDS) - 1; cen, t2b = [], []
        for b in np.unique(bi):
            m = bi == b
            if m.sum() < 200: continue
            t, _ = _reml((a - mn)[m], v[m]); cen.append(np.median(ln[m])); t2b.append(t)
        t2 = np.interp(ln, cen, t2b) if len(cen) > 1 else np.full(len(a), t2b[0]); s = np.sqrt(t2 + v)
    return norm.cdf((q[0] - mn) / s) + 1 - norm.cdf((q[1] - mn) / s)

def predictions(n, a, sw, aud, f, q, attr_counts=None):
    """All predicted log odds ratios of one audit; `aud` boolean, `f` flags (0/1), q the outer quartile boundaries of the measured attribute."""
    ln = np.log(n); wt = np.ones(aud.sum()) / aud.sum(); out = {}
    hq = h_quad(ln, f, aud)[aud]; he = h_emp(ln, f, aud)[aud]
    v = sw ** 2 / n; t2, _ = _reml(a, v); w_ = 1 / (t2 + v); mu0 = (w_ * a).sum() / w_.sum(); s0 = np.sqrt(t2 + v)
    pi1 = norm.cdf((q[0] - mu0) / s0) + 1 - norm.cdf((q[1] - mu0) / s0)
    for lab, hh in (('', hq), ('_emp', he)):
        out['P1' + lab] = pred_logor(hh, pi1[aud], wt)
        out['P2' + lab] = pred_logor(hh, gauss_pi(a, n, sw, q, False)[aud], wt)
        out['P3' + lab] = pred_logor(hh, gauss_pi(a, n, sw, q, True)[aud], wt)
    G = ((a <= q[0]) | (a > q[1]))[aud].astype(float); na = n[aud]; fa = f[aud]
    for K in (50, 100, 200):
        b = pd.qcut(np.log(na), K, labels=False, duplicates='drop')
        pi_b = pd.Series(G).groupby(b).transform('mean').values; h_b = pd.Series(fa).groupby(b).transform('mean').values
        out[f'P0_{K}'] = pred_logor(h_b, pi_b, wt)
    out['obs'] = logor_tab(G, fa)
    return out

rows = []
for s in top_specialties(d):
    mask = (d.spec == s).values; g = d[mask].reset_index(drop=True); aud = (g.y.values == 0); n = g.n.values.astype(float)
    for at in ATTRS:
        a = g[at].values.astype(float)
        cb = count_bounds(g, at); blank = cb['blank']; qb = float(blank[aud].mean())
        if at == 'mean age': sw = sigma_w_mean_age(g)
        else: p = np.average(a, weights=n); sw = float(np.sqrt(p * (1 - p)))
        q = np.quantile(a, [.25, .75])
        # complete-case audit
        cc = ~blank; fitbb = None
        if at != 'mean age' and at != 'non-White' and cc.sum() > 500:
            fitbb = bb.fit_betabinom(n[cc], cb['y_lo'][cc], cb['y_hi'][cc], trend=True, hetero=True)
        for det in ('T1', 'T2'):
            f = g[det].values.astype(float); o = ob[(ob.specialty == s) & (ob.attribute == at) & (ob.detector == det)].iloc[0]
            r = dict(specialty=s, attribute=at, detector=det, q_blank=qb, fails_stage0=bool(o.fails_stage0), obs_unadj=o.obs_unadj, obs_exact=o.obs_exact)
            P = predictions(n, a, sw, aud, f, q)
            r.update({k: v for k, v in P.items() if k != 'obs'})
            # complete-case audit
            ac = cc & True; Pc = None
            if ac[aud].sum() > 200 and (g[at].values[ac & aud].std() > 0):
                qc = np.quantile(a[ac], [.25, .75]); Pc = predictions(n[ac], a[ac], sw, aud[ac], f[ac], qc)
                r.update({k + '_cc': v for k, v in Pc.items()})
                if fitbb is not None:
                    nc = n[ac]; fb = dict(mu=fitbb['mu'], phi=fitbb['phi']); pi4 = bb.membership_prob(fb, nc, qc[0], qc[1])
                    wt = np.ones(aud[ac].sum()) / aud[ac].sum(); lnc = np.log(nc)
                    r['P4_cc'] = pred_logor(h_quad(lnc, f[ac], aud[ac])[aud[ac]], pi4[aud[ac]], wt)
                    r['P4_emp_cc'] = pred_logor(h_emp(lnc, f[ac], aud[ac])[aud[ac]], pi4[aud[ac]], wt)
            rows.append(r)
    print(s, flush=True)
t = pd.DataFrame(rows); t.to_csv(OUT / 'cms_gap_identity.csv', index=False)
L = []
def emit(x=''): print(x); L.append(x)
emit('Observed and predicted log odds ratios of being flagged (outer vs middle partition of the attribute), eight largest specialties; audits that fail Stage 0 (M > 10%) unless stated.')
emit('Median absolute difference |observed - predicted| and the median of predicted / observed among audits with an observed log OR above 0.10; correlation with the observed values.')
for det in ('T1', 'T2'):
    for sel, lab in ((t.fails_stage0, 'fail Stage 0'), (np.ones(len(t), bool), 'all audits')):
        f_ = t[(t.detector == det) & sel]
        emit(f'\n== {det}, {lab}: {len(f_)} audits; median observed log OR {f_.obs_unadj.median():.3f}')
        for c in ('P0_50', 'P0_100', 'P0_200', 'P1', 'P2', 'P3', 'P1_emp', 'P2_emp', 'P3_emp'):
            x = f_[c]; pos = f_.obs_unadj > 0.10
            emit(f'  {c:7s} median |diff| {np.median(np.abs(f_.obs_unadj - x)):.3f}; median pred/obs (obs > 0.10, n = {pos.sum()}): {np.median((x / f_.obs_unadj)[pos]):.2f}; corr {np.corrcoef(f_.obs_unadj, x)[0, 1]:.2f}')
emit('\nComplete-case audits (providers whose defining count is reported), audits with at least 200 audited complete-case providers')
for det in ('T1', 'T2'):
    f_ = t[(t.detector == det) & t.obs_cc.notna()]
    emit(f'\n== {det}: {len(f_)} audits; observed (complete case) median log OR {f_.obs_cc.median():.3f}')
    for c in ('P0_100_cc', 'P1_cc', 'P2_cc', 'P3_cc', 'P4_cc', 'P4_emp_cc', 'P2_emp_cc', 'P3_emp_cc'):
        if c not in f_ or f_[c].notna().sum() == 0: continue
        g_ = f_[f_[c].notna()]; x = g_[c]; pos = g_.obs_cc > 0.10
        emit(f'  {c:10s} n = {len(g_)}; median |diff| {np.median(np.abs(g_.obs_cc - x)):.3f}; median pred/obs (obs > 0.10, n = {pos.sum()}): {np.median((x / g_.obs_cc)[pos]) if pos.sum() else np.nan:.2f}; corr {np.corrcoef(g_.obs_cc, x)[0, 1]:.2f}')
emit('\nShare of audited providers with a blank defining count, by attribute (median over specialties)')
emit(t[t.detector == 'T1'].groupby('attribute').q_blank.median().round(3).to_string())
open(OUT / 'cms_gap_identity_output.txt', 'w').write('\n'.join(L) + '\n')
