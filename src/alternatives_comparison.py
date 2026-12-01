"""Alternatives to the reliability check under the planted-effect simulation (reviewer R2-M6; Table S40).
Same data-generating process as planted_effect_power.py (primary or large audit; a true detection penalty with odds ratio OR_true is planted on the
TRUE outer quartiles of the provider mean age A*; measured age A = A* + sampling error with SD sigma_w/sqrt(n); detection depends on panel size only when OR_true = 1).
Alternatives, each analysed among the fraud-labeled providers by a Wald test of the group effect in a logistic regression of detection:
  naive        outer quartiles of the measured age (the conventional audit)
  min30, min100  the same after dropping providers with fewer than 30 (100) beneficiaries before the quartiles are formed
  funnel0      group = provider outside the 95% funnel limits of the overall mean with sampling error only (sigma_w/sqrt(n)); reference = inside
  funnel_od    the same with limits widened by the estimated between-provider variance (overdispersed funnel, DerSimonian-Laird)
  soft         uncertainty-aware: posterior probability that the provider is in the true outer quartiles, entered as a standardized continuous exposure (no size term)
  soft_size    the same with log panel size
  mcsimex      misclassification SIMEX (Kuchenhoff et al. 2006) for the outer-quartile label, misclassification matrix of the unit-level model averaged over all units
               (non-differential by assumption), lambda in {0.5, 1, 1.5, 2}, 10 pseudo-data sets per lambda, quadratic extrapolation to lambda = -1; Wald test with the
               SIMEX variance (Carroll et al. 2006); mcsimex_size adds log panel size
  simex_cont   SIMEX for the continuous measured mean age (standardized; error variance sigma_w^2/n_i known, heteroscedastic), same lambda grid and extrapolation (linear term only)
  croon        bias-corrected group mean in the sense of Croon and van Veldhoven (2007): the empirical-Bayes posterior mean of the age as a continuous predictor; croon_size adds log panel size
               (a linear term cannot represent the symmetric two-tail effect that is planted, so the power of the three continuous methods is not informative; their type I error is)
  stratified   odds ratio stratified on exact panel size (20 quantile strata), the estimate of Algorithm 1
Output: share of replicates with p < 0.05 (type I error at OR_true = 1; power otherwise) and the share of replicates where the alternative could be computed.
Usage: SIM_REPS=2000 python src/alternatives_comparison.py"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
from scipy.stats import norm, chi2
from multiprocessing import Pool
from simparams import B_DET, B_FRAUD
from stage0 import size_strata
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float); SW = 12.7275; MU = pf.AvgPatientAge.mean(); G0, G1 = B_DET; F0, F1 = B_FRAUD
logistic = lambda t: 1 / (1 + np.exp(-t)); REPS = int(os.environ.get('SIM_REPS', 2000)); NB = 10; LAMS = (0.5, 1.0, 1.5, 2.0)

def irls(X, y, it=30):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = logistic(X @ b); W = p * (1 - p) + 1e-9; H = X.T @ (X * W[:, None])
        try: step = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError: return None, None
        b = b + step
        if np.abs(step).max() < 1e-8: break
    try: V = np.linalg.inv(X.T @ (X * (logistic(X @ b) * (1 - logistic(X @ b)) + 1e-9)[:, None]))
    except np.linalg.LinAlgError: return None, None
    return b, V

def wald(cols, y):
    X = np.column_stack([np.ones(len(y))] + list(cols))
    if np.linalg.matrix_rank(X) < X.shape[1]: return np.nan
    b, V = irls(X, y)
    if b is None or not np.isfinite(V[1, 1]) or V[1, 1] <= 0: return np.nan
    return 2 * norm.sf(abs(b[1]) / np.sqrt(V[1, 1]))

def cmh_p(g, d, strata):
    nS = strata.max() + 1
    a = np.bincount(strata, weights=g * d, minlength=nS); b = np.bincount(strata, weights=g * (1 - d), minlength=nS)
    c = np.bincount(strata, weights=(1 - g) * d, minlength=nS); e = np.bincount(strata, weights=(1 - g) * (1 - d), minlength=nS)
    N = a + b + c + e; ok = (N > 1) & (np.minimum.reduce([a + b, c + e, a + c, b + e]) > 0)
    if ok.sum() < 2: return np.nan
    a, b, c, e, N = a[ok], b[ok], c[ok], e[ok], N[ok]
    Ea = (a + b) * (a + c) / N; Va = (a + b) * (c + e) * (a + c) * (b + e) / (N ** 2 * (N - 1))
    return float(chi2.sf((a.sum() - Ea.sum()) ** 2 / Va.sum(), 1))

def mcsimex(x, y, extra, Pi, rng):
    """x: observed binary label; Pi[i, j] = P(observed j | true i). Returns the two-sided p of the extrapolated coefficient or nan."""
    e = Pi[0, 0] + Pi[1, 1] - 1                    # second eigenvalue of the 2x2 stochastic matrix
    if e <= 0.02: return np.nan
    s = np.array([Pi[1, 0], Pi[0, 1]]) / (Pi[1, 0] + Pi[0, 1])
    lam, beta, s2, tau2 = [0.0], [], [], []
    X0 = np.column_stack([np.ones(len(y)), x] + extra); b0, V0 = irls(X0, y)
    if b0 is None: return np.nan
    beta.append(b0[1]); s2.append(V0[1, 1]); tau2.append(0.0)
    for l in LAMS:
        M = np.outer(np.ones(2), s) + e ** l * (np.eye(2) - np.outer(np.ones(2), s))     # Pi^lambda
        bb, vv = [], []
        for _ in range(NB):
            xs = (rng.random(len(x)) < M[x.astype(int), 1]).astype(float)
            b, V = irls(np.column_stack([np.ones(len(y)), xs] + extra), y)
            if b is None: return np.nan
            bb.append(b[1]); vv.append(V[1, 1])
        lam.append(l); beta.append(np.mean(bb)); s2.append(np.mean(vv)); tau2.append(np.var(bb, ddof=1))
    lam = np.array(lam); A = np.vander(lam, 3)
    cf = lambda v: np.polyfit(lam, v, 2)
    b_hat = np.polyval(cf(beta), -1.0); var = np.polyval(cf(np.array(s2) - np.array(tau2)), -1.0)
    if not np.isfinite(var) or var <= 0: return np.nan
    return float(2 * norm.sf(abs(b_hat) / np.sqrt(var)))

def simex_cont(x, y, extra, vv, rng):
    """SIMEX for a continuous covariate with known heteroscedastic error variance vv (same scale as x): lambda in LAMS, quadratic extrapolation to -1."""
    lam, beta, s2, tau2 = [0.0], [], [], []
    b0, V0 = irls(np.column_stack([np.ones(len(y)), x] + extra), y)
    if b0 is None: return np.nan
    beta.append(b0[1]); s2.append(V0[1, 1]); tau2.append(0.0)
    for l in LAMS:
        bb, vv_ = [], []
        for _ in range(NB):
            b, V = irls(np.column_stack([np.ones(len(y)), x + np.sqrt(l * vv) * rng.standard_normal(len(y))] + extra), y)
            if b is None: return np.nan
            bb.append(b[1]); vv_.append(V[1, 1])
        lam.append(l); beta.append(np.mean(bb)); s2.append(np.mean(vv_)); tau2.append(np.var(bb, ddof=1))
    lam = np.array(lam); cf = lambda t: np.polyfit(lam, t, 2)
    b_hat = np.polyval(cf(beta), -1.0); var = np.polyval(cf(np.array(s2) - np.array(tau2)), -1.0)
    return float(2 * norm.sf(abs(b_hat) / np.sqrt(var))) if np.isfinite(var) and var > 0 else np.nan

def one(args):
    tau, orr, rho, kind, seed = args; rng = np.random.default_rng(seed)
    n = n0 if kind == 'primary' else rng.choice(n0, 40000, replace=True); N = len(n); logn = np.log1p(n); z = (logn - logn.mean()) / logn.std(ddof=1)
    v = SW ** 2 / n; pfr = logistic(F0 + F1 * z); reps = REPS if kind == 'primary' else max(REPS // 4, 200)
    keys = ('naive', 'min30', 'min100', 'funnel0', 'funnel_od', 'soft', 'soft_size', 'mcsimex', 'mcsimex_size', 'simex_cont', 'croon', 'croon_size', 'stratified'); P = {k: [] for k in keys}
    # misclassification matrix of the outer-quartile label, averaged over units (non-differential approximation used by MC-SIMEX)
    cnt = np.zeros((2, 2))
    for _ in range(20):
        As = MU + tau * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)) if tau > 0 else MU + 1e-6 * rng.standard_normal(N)
        Am = As + rng.normal(0, np.sqrt(v)); gs, gm = outer(As), outer(Am)
        for i in (0, 1):
            for j in (0, 1): cnt[i, j] += ((gs == i) & (gm == j)).sum()
    Pi = cnt / cnt.sum(1, keepdims=True)
    for _ in range(reps):
        Astar = MU + tau * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)) if tau > 0 else MU + 1e-6 * rng.standard_normal(N)
        A = Astar + rng.normal(0, np.sqrt(v)); Gs = outer(Astar); Go = outer(A)
        fr = rng.random(N) < pfr; D = (rng.random(N) < logistic(G0 + G1 * z + np.log(orr) * Gs)).astype(float)
        if fr.sum() < 40 or D[fr].sum() in (0, fr.sum()): continue
        d = D[fr]; lg = logn[fr]; g = Go[fr].astype(float)
        P['naive'].append(wald([g], d))
        for nm, thr in (('min30', 30), ('min100', 100)):
            keep = n >= thr; Gk = np.zeros(N); Gk[keep] = outer(A[keep]); m = fr & keep
            P[nm].append(wald([Gk[m]], D[m]) if m.sum() >= 40 and 0 < D[m].sum() < m.sum() else np.nan)
        w = 1 / v; mu_w = (w * A).sum() / w.sum(); Q = (w * (A - mu_w) ** 2).sum()
        s2 = max((Q - (N - 1)) / (w.sum() - (w ** 2).sum() / w.sum()), 1e-3)
        f0 = (np.abs(A - mu_w) > 1.96 * np.sqrt(v)).astype(float); fo = (np.abs(A - mu_w) > 1.96 * np.sqrt(v + s2)).astype(float)
        P['funnel0'].append(wald([f0[fr]], d)); P['funnel_od'].append(wald([fo[fr]], d))
        Rel = s2 / (s2 + v); mu_h = ((1 / (s2 + v)) * A).sum() / (1 / (s2 + v)).sum(); Ah = Rel * A + (1 - Rel) * mu_h; sd = np.sqrt(Rel * v)
        lo, hi = mu_h + norm.ppf(.25) * np.sqrt(s2), mu_h + norm.ppf(.75) * np.sqrt(s2)
        Pp = norm.cdf((lo - Ah) / sd) + 1 - norm.cdf((hi - Ah) / sd); Pz = (Pp[fr] - Pp[fr].mean()) / max(Pp[fr].std(), 1e-12)
        P['soft'].append(wald([Pz], d)); P['soft_size'].append(wald([Pz, lg], d))
        P['mcsimex'].append(mcsimex(g, d, [], Pi, rng)); P['mcsimex_size'].append(mcsimex(g, d, [lg], Pi, rng))
        sA = A.std(); P['simex_cont'].append(simex_cont(((A - A.mean()) / sA)[fr], d, [], (v / sA ** 2)[fr], rng))
        P['croon'].append(wald([Ah[fr]], d)); P['croon_size'].append(wald([Ah[fr], lg], d))
        P['stratified'].append(cmh_p(g, d, size_strata(n[fr], 20) if False else pd.qcut(pd.Series(lg).rank(method='first'), 20, labels=False).to_numpy()))
    row = dict(audit=kind, tau=tau, OR_true=orr, rho=rho)
    for k, v_ in P.items():
        a = np.array(v_, float); ok = ~np.isnan(a); row[k + '_rej'] = (a[ok] < .05).mean() * 100 if ok.any() else np.nan; row[k + '_avail'] = ok.mean() * 100
    return row

def report(t):
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); t = t.assign(tau=t.tau.map(lambda v: f'{v:.2f}'))
    ks = ('naive', 'min30', 'min100', 'funnel0', 'funnel_od', 'soft', 'soft_size', 'mcsimex', 'mcsimex_size', 'simex_cont', 'croon', 'croon_size', 'stratified')
    s = f'Rejection rate (%) at p < 0.05: type I error at OR_true = 1, power at 0.7; {REPS} replicates (large audits: {max(REPS // 4, 200)}); Monte Carlo SE about 0.5 points at 5%\n' + t[['audit', 'tau', 'OR_true', 'rho'] + [k + '_rej' for k in ks]].round(1).to_string(index=False)
    s += '\n\nShare of replicates in which the alternative could be computed (%)\n' + t[['audit', 'tau', 'OR_true', 'rho'] + [k + '_avail' for k in ks]].round(0).to_string(index=False) + '\n'
    print(s); open(OUT / 'alternatives_comparison_output.txt', 'w').write(s)

if __name__ == '__main__':
    cells = [('primary', t, o, r) for r in (0.0, 0.24) for t in (0.9, 1.65, 3.47) for o in (1.0, 0.7)] + [('large', t, o, r) for r in (0.24,) for t in (0.9, 1.65, 3.47) for o in (1.0, 0.7)]
    if os.environ.get('CELLS'): cells = cells[:int(os.environ['CELLS'])]
    with Pool(2) as p: rows = p.map(one, [(t, o, r, k, 7000 + i) for i, (k, t, o, r) in enumerate(cells)], chunksize=1)
    t = pd.DataFrame(rows); t.to_csv(OUT / 'alternatives_comparison.csv', index=False); report(t)
