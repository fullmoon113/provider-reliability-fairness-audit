"""Positive control of Algorithm 1 on the real panel sizes of Medicare Internal Medicine (paper Section IV-I, Table 6, Table S47).

Medicare carries no fraud labels, so the detection outcome is simulated; everything else is taken from the 2021-2022 provider panel
(data/cms_2021_2022_merged.csv.gz): the 84,859 Internal Medicine providers with more than ten beneficiaries, their real panel sizes n_i,
the trend of mean patient age in log panel size and the within-provider SD of age (paired-year estimate, Table S26).
For each replicate:
  1. true composition A*_i = mu(log n_i) + tau_r * N(0, 1)        (mean age; mu = quadratic trend fitted to the real ages, tau_r^2 the
                                                                   variance of the residual minus the mean sampling variance)
     or the share of female beneficiaries: p*_i ~ N(pbar, tau^2) clipped to [0.02, 0.98] (constant mean; pbar, tau^2 from Stage 0 of the
     real audit, Table 5(e))
  2. measured A_i = A*_i + N(0, sigma_w^2 / n_i)   (mean age) or Binomial(n_i, p*_i) / n_i (share)
  3. detection D_i ~ Bernoulli(expit(alpha + beta z_i + log(OR_true) G*_i)), z_i the standardized log panel size, G* the outer quartiles of
     the true composition, beta the size slope of the screening model observed in Medicare (-1.41 per SD for T1, -0.75 for T2), alpha set so
     that 10% of providers are detected when OR_true = 1.
  4. Algorithm 1 is run by stage0.stage0_reliability() on (n, A, D); the oracle audit uses the true groups G*.
OR_true in {1.0, 0.85, 0.70, 0.50}.  Reports the conclusions of the rule (shares of replicates) and the rejection rate (p < 0.05) of the
unadjusted, spline-adjusted, exact-n stratified and oracle audits.
Usage: SIM_REPS=250 python src/positive_control_cms.py
"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from multiprocessing import Pool
from scipy.optimize import brentq
from stage0 import stage0_reliability, _stratified, size_strata
from flag_rate_common import sigma_w_mean_age, DATA, OUT

REPS = int(os.environ.get('SIM_REPS', 250))
ORS = [1.0, 0.85, 0.70, 0.50]
SLOPES = {'T1': -1.41, 'T2': -0.75}
DETECTORS = os.environ.get('DETECTORS', 'T1,T2').split(',')
ATTRS = os.environ.get('ATTRS', 'mean age,female').split(',')
PBAR_FEMALE, TAU2_FEMALE = None, None

panel = pd.read_csv(DATA / 'cms_2021_2022_merged.csv.gz')
g = panel[panel.Rndrng_Prvdr_Type_22 == 'Internal Medicine'].rename(
    columns={'Tot_Benes_22': 'n', 'Bene_Avg_Age_22': 'age', 'Tot_Benes_21': 'n21', 'Bene_Avg_Age_21': 'age21'}).reset_index(drop=True)
N = g.n.values.astype(float); LN = np.log(N); Z = (LN - LN.mean()) / LN.std()
SW_AGE = sigma_w_mean_age(g)
TREND = np.polyfit(Z, g.age.values.astype(float), 2)
RES = g.age.values - np.polyval(TREND, Z)
TAU_R_AGE = float(np.sqrt(RES.var() - (SW_AGE ** 2 / N).mean()))
# Stage 0 of the real Internal Medicine audit of the share of female beneficiaries (output/flag_rate_predictions.csv)
fp = pd.read_csv(OUT / 'flag_rate_predictions.csv')
fp = fp[(fp.specialty == 'Internal Medicine') & (fp.attribute == 'female') & (fp.detector == 'T1')].iloc[0]
SW_F = float(fp.sigma_w)
# sigma_w = sqrt(pbar (1 - pbar)); pbar > 0.5 for Internal Medicine (more female patients): take the root closer to the observed mean
_r = 0.5 + np.sqrt(max(0.25 - SW_F ** 2, 0)); PBAR_F = float(_r); TAU_F = float(np.sqrt(fp.tau2))

def alpha_for(beta, rate=0.10):
    return brentq(lambda a: (1 / (1 + np.exp(-(a + beta * Z)))).mean() - rate, -15, 5)

def logit_p(y, cols):
    X = sm.add_constant(np.column_stack(cols), has_constant='add')
    try:
        r = sm.Logit(y, X).fit(disp=0, maxiter=100); return float(r.pvalues[1]), float(np.exp(r.params[1]))
    except Exception:
        return np.nan, np.nan

def one(args):
    attr, det, orr, seed = args
    rng = np.random.default_rng(seed); k = len(N)
    if attr == 'mean age':
        As = np.polyval(TREND, Z) + TAU_R_AGE * rng.standard_normal(k); A = As + SW_AGE / np.sqrt(N) * rng.standard_normal(k); sw = SW_AGE
    else:
        As = np.clip(PBAR_F + TAU_F * rng.standard_normal(k), 0.02, 0.98); A = rng.binomial(N.astype(int), As) / N; sw = None
    q = np.quantile(As, [.25, .75]); Gs = ((As <= q[0]) | (As > q[1])).astype(float)
    b = SLOPES[det]; al = ALPHA[det]
    p = 1 / (1 + np.exp(-(al + b * Z + np.log(orr) * Gs)))
    D = (rng.random(k) < p).astype(float)
    df = pd.DataFrame(dict(n=N, A=A, D=D))
    r = stage0_reliability(df.rename(columns={'A': 'attr'}), 'n', 'attr', 'outer', sigma_w=sw, detection='D', B=100, seed=int(seed % 10**6))
    out = dict(attr=attr, det=det, OR_true=orr, branch=r.get('branch'), conclusion=r.get('conclusion'), kappa=r.get('kappa', np.nan),
               M=r.get('M', np.nan), r_hat=r.get('r_hat', np.nan), tau2=r.get('tau2', np.nan), median_R=r.get('median_R', np.nan))
    for key, nm in (('unadjusted', 'unadj'), ('stratified', 'exactn'), ('adjusted_smooth', 'spline'), ('center', 'center')):
        v = r.get(key); out[nm + '_p'] = v['p'] if v else np.nan; out[nm + '_OR'] = v['OR'] if v else np.nan
    e = r.get('estimate'); out['audit_p'] = e['p'] if e else np.nan; out['audit_OR'] = e['OR'] if e else np.nan
    out['oracle_p'], out['oracle_OR'] = logit_p(D, [Gs])
    o = _stratified(D, Gs, size_strata(N, k)); out['oracle_strat_p'], out['oracle_strat_OR'] = o['p'], o['OR']
    return out

ALPHA = {d: alpha_for(SLOPES[d]) for d in SLOPES}

if __name__ == '__main__':
    print(f'Internal Medicine panel: {len(N)} providers, median n = {np.median(N):.0f}; mean age: sigma_w = {SW_AGE:.2f}, tau_r = {TAU_R_AGE:.2f}, '
          f'trend coefficients {TREND.round(4)}; female: pbar = {PBAR_F:.3f}, tau = {TAU_F:.4f}; reps = {REPS}', flush=True)
    jobs = [(a, d, o, 1000003 * (i + 1) + 7919 * j + 31 * ia + 17 * ib)
            for ia, a in enumerate(ATTRS) for ib, d in enumerate(DETECTORS) for j, o in enumerate(ORS) for i in range(REPS)]
    rows = []
    with Pool(int(os.environ.get('NPROC', 2))) as pool:
        for n_done, r in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            rows.append(r)
            if n_done % 200 == 0: print(n_done, '/', len(jobs), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / 'positive_control_cms_replicates.csv.gz', index=False)
    concl = {'supported': 'attribution supported', 'true': 'true-scale effect', 'meas': 'measured-partition effect', 'inconcl': 'inconclusive'}
    def cat(c):
        if c is None or (isinstance(c, float) and np.isnan(c)): return 'na'
        if c.startswith('attribution supported'): return 'supported'
        if c.startswith('true-scale effect'): return 'true'
        if c.startswith('measured-partition'): return 'meas'
        if c.startswith('decline'): return 'decline'
        if c.startswith('not assessable'): return 'na'
        return 'inconcl'
    R['cat'] = R.conclusion.map(cat)
    out = []
    for (a, d, o), s in R.groupby(['attr', 'det', 'OR_true'], sort=False):
        row = dict(attr=a, det=d, OR_true=o, reps=len(s), partition_branch=(s.branch == 'partition').mean() * 100,
                   median_R=s.median_R.median(), median_kappa=s.kappa.median())
        for c in ('supported', 'true', 'meas', 'inconcl', 'decline', 'na'): row['P_' + c] = (s.cat == c).mean() * 100
        for nm in ('unadj', 'exactn', 'spline', 'oracle', 'oracle_strat', 'audit'): row[nm + '_rej'] = (s[nm + '_p'] < 0.05).mean() * 100
        row['center_rej'] = (s.center_p < 0.05).mean() * 100
        row['audit_OR_median'] = s.audit_OR.median()
        out.append(row)
    T = pd.DataFrame(out); T.to_csv(OUT / 'positive_control_cms.csv', index=False)
    with open(OUT / 'positive_control_cms_output.txt', 'w') as f:
        f.write(open(__file__).read().split('"""')[1] + '\n')
        f.write(f'Internal Medicine panel: {len(N)} providers, median n = {np.median(N):.0f}; mean age: sigma_w = {SW_AGE:.2f}, tau_r = {TAU_R_AGE:.2f}; female: pbar = {PBAR_F:.3f}, tau = {TAU_F:.4f}; reps = {REPS}\n')
        f.write('Shares of replicates (%): conclusions of Algorithm 1; rejection rates (%) of the audits at the 5% level\n')
        f.write(T.round(2).to_string(index=False) + '\n')
    print(T.round(2).to_string(index=False))
