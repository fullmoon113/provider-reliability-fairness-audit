"""
Properties of the size-stratified estimator (Algorithm 1, row 9; Table S-Strata).
Type I error (planted OR = 1) and power (planted OR = 0.70) of the Mantel-Haenszel test of the measured outer-versus-middle partition among
fraud-labeled providers, stratified on panel size, for
  tau in {0, 0.9, 1.65, 3.47}   (true between-provider SD of mean age, years)
  m   in {506, 1000, 2000, 3700}  (fraud-labeled providers audited; 506 = the primary dataset with its own panel sizes, the others are
                                  resampled from it so that the expected number of labeled providers is m)
  K   in {10, 20, 40, 80, exact}  (strata of panel size: K quantile strata of n, or the distinct values of n)
The data-generating process is that of planted_effect_power.py (no correlation between true age and panel size).
Pre-stated rule for the default: the coarsest K whose type I error is at most 6% at every tau of the grid (tau = 0 included).
Usage: SIM_REPS=2000 python src/strata_sensitivity.py
"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
from simparams import B_DET, B_FRAUD
from multiprocessing import Pool
from scipy.stats import chi2
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float)
SW = 12.7275; MU = pf.AvgPatientAge.mean(); G0, G1 = B_DET; F0, F1 = B_FRAUD
logistic = lambda t: 1 / (1 + np.exp(-t))
REPS = int(os.environ.get('SIM_REPS', 2000))
KS = (10, 20, 40, 80, 'exact')

def cmh(G, d, codes):
    """Cochran-Mantel-Haenszel test of the group indicator G for the outcome d within strata `codes`; returns (OR_MH, p)."""
    nS = codes.max() + 1
    a = np.bincount(codes, weights=G * d, minlength=nS); b = np.bincount(codes, weights=G * (1 - d), minlength=nS)
    c = np.bincount(codes, weights=(1 - G) * d, minlength=nS); e = np.bincount(codes, weights=(1 - G) * (1 - d), minlength=nS)
    N = a + b + c + e; ok = (N > 1) & (np.minimum.reduce([a + b, c + e, a + c, b + e]) > 0)
    if ok.sum() < 2: return np.nan, np.nan
    a, b, c, e, N = a[ok], b[ok], c[ok], e[ok], N[ok]
    R = (a * e / N).sum(); S = (b * c / N).sum()
    Ea = (a + b) * (a + c) / N; Va = (a + b) * (c + e) * (a + c) * (b + e) / (N ** 2 * (N - 1))
    stat = (a.sum() - Ea.sum()) ** 2 / Va.sum()
    return (R / S if S > 0 else np.nan), float(chi2.sf(stat, 1))

def codes_for(n_aud, K):
    if K == 'exact': return np.unique(n_aud, return_inverse=True)[1]
    return pd.qcut(pd.Series(n_aud).rank(method='first'), K, labels=False).to_numpy()

def one(args):
    tau, m, orr, seed = args
    rng = np.random.default_rng(seed)
    n = n0 if m == 506 else rng.choice(n0, int(round(m / 0.0935)), replace=True)
    N = len(n); z = (np.log1p(n) - np.log1p(n).mean()) / np.log1p(n).std(ddof=1)
    v = SW ** 2 / n; pfr = logistic(F0 + F1 * z)
    rej = {K: 0 for K in KS}; med = {K: [] for K in KS}; done = 0
    for _ in range(REPS):
        Astar = MU + tau * rng.standard_normal(N) if tau > 0 else np.full(N, MU)
        A = Astar + rng.normal(0, np.sqrt(v))
        fr = rng.random(N) < pfr
        D = (rng.random(N) < logistic(G0 + G1 * z + np.log(orr) * (outer(Astar) if tau > 0 else 0)))
        Go = outer(A)
        if fr.sum() < 40 or Go[fr].sum() < 5 or Go[fr].sum() > fr.sum() - 5: continue
        d = D[fr].astype(float); g = Go[fr].astype(float); na = n[fr]; done += 1
        for K in KS:
            o, p = cmh(g, d, codes_for(na, K))
            if np.isfinite(p): rej[K] += p < 0.05; med[K].append(o)
    return [dict(tau=tau, m=m, OR_true=orr, K=str(K), reps=done, reject=rej[K] / max(done, 1) * 100, median_OR=float(np.median(med[K])) if med[K] else np.nan) for K in KS]

if __name__ == '__main__':
    cells = [(t, m, o) for t in (0.0, 0.9, 1.65, 3.47) for m in (506, 1000, 2000, 3700) for o in (1.0, 0.7)]
    if os.environ.get('CELLS'): cells = cells[:int(os.environ['CELLS'])]
    with Pool(2) as p: res = p.map(one, [(*c, 7000 + i) for i, c in enumerate(cells)], chunksize=1)
    t = pd.DataFrame([r for rr in res for r in rr]); t.to_csv(OUT / 'strata_sensitivity.csv', index=False)
    pd.set_option('display.width', 200)
    t0 = t[t.OR_true == 1.0].pivot_table(index=['tau', 'm'], columns='K', values='reject')[[str(k) for k in KS]]
    t1 = t[t.OR_true == 0.7].pivot_table(index=['tau', 'm'], columns='K', values='reject')[[str(k) for k in KS]]
    worst = t[t.OR_true == 1.0].groupby('K').reject.max()
    worst_pos = t[(t.OR_true == 1.0) & (t.tau > 0)].groupby('K').reject.max()
    s = (f"Type I error (%) of the Mantel-Haenszel test of the outer-versus-middle partition at planted OR = 1, {REPS} replicates per cell (Monte Carlo SE about 0.5 points)\n"
         + t0.round(1).to_string() + "\n\nPower (%) at planted OR = 0.70\n" + t1.round(1).to_string()
         + "\n\nWorst type I error over the grid (tau = 0 included)\n" + worst.round(1).to_string()
         + "\n\nWorst type I error over tau > 0\n" + worst_pos.round(1).to_string() + "\n")
    open(OUT / 'strata_sensitivity_output.txt', 'w').write(s); print(s)
