"""Pearson chi-square, Wald, likelihood-ratio and Firth penalized-likelihood tests of the group effect in the null simulation (reviewer R1-m2; Table S4 columns).
Corollary 1(c) uses the Pearson chi-square test of the 2 x 2 table of group by detection (statistic m * phi^2, local alternative); the audits in the paper use the Wald test of a logistic regression.
This script simulates the null model of Section IV-D (true provider SD tau, measured age with sampling error, detection depending on panel size only, no age effect) at several numbers of
labeled providers m and reports the share of replicates in which each test rejects at 5%, the mean smallest expected cell count, and the agreement (share of replicates in which the Pearson
and Wald decisions coincide).  Outer-versus-middle partition of the measured age.  Usage: SIM_REPS=2000 python src/test_equivalence.py"""
import os, sys, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
from scipy.stats import chi2, norm
from simparams import B_DET, B_FRAUD
from firth import firth_plr_test
from multiprocessing import Pool
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float); SW = 12.7275; MU = pf.AvgPatientAge.mean(); G0, G1 = B_DET; F0, F1 = B_FRAUD; REPS = int(os.environ.get('SIM_REPS', 2000))
logistic = lambda t: 1 / (1 + np.exp(-t))
def one(args):
    tau, m_target, seed = args; rng = np.random.default_rng(seed); N = int(round(m_target / 0.0935)); n = rng.choice(n0, N, replace=True); logn = np.log1p(n); z = (logn - logn.mean()) / logn.std(ddof=1)
    pfr = logistic(F0 + F1 * z); out = dict(pearson=0, wald=0, lr=0, firth=0, agree=0, minexp=[], done=0)
    for _ in range(REPS):
        A = MU + tau * rng.standard_normal(N) + rng.normal(0, SW / np.sqrt(n)); G = outer(A); fr = rng.random(N) < pfr; D = rng.random(N) < logistic(G0 + G1 * z)
        d = D[fr].astype(float); g = G[fr].astype(float); m = len(d)
        if m < 20 or d.sum() in (0, m) or g.sum() in (0, m): continue
        a = ((g == 1) & (d == 1)).sum(); b = ((g == 1) & (d == 0)).sum(); c = ((g == 0) & (d == 1)).sum(); e = ((g == 0) & (d == 0)).sum()
        phi2 = (a * e - b * c) ** 2 / ((a + b) * (c + e) * (a + c) * (b + e)); p_pe = chi2.sf(m * phi2, 1)
        rows = (a + b, c + e); cols = (a + c, b + e); out['minexp'].append(min(r * cc / m for r in rows for cc in cols))
        X = np.column_stack([np.ones(m), g])
        try:
            r1 = sm.Logit(d, X).fit(disp=0); p_w = r1.pvalues[1]; r0 = sm.Logit(d, X[:, :1]).fit(disp=0); p_lr = chi2.sf(2 * (r1.llf - r0.llf), 1)
        except Exception: p_w = p_lr = np.nan
        try: p_f = firth_plr_test(X, d, 1)[1]
        except Exception: p_f = np.nan
        if not (np.isfinite(p_w) and np.isfinite(p_f)): continue
        out['done'] += 1; out['pearson'] += p_pe < .05; out['wald'] += p_w < .05; out['lr'] += p_lr < .05; out['firth'] += p_f < .05; out['agree'] += (p_pe < .05) == (p_w < .05)
    k = max(out['done'], 1); return dict(tau=tau, m_labeled=m_target, reps=out['done'], pearson=out['pearson'] / k * 100, wald=out['wald'] / k * 100, lr=out['lr'] / k * 100, firth=out['firth'] / k * 100, agree=out['agree'] / k * 100, mean_min_expected=float(np.mean(out['minexp'])))
if __name__ == '__main__':
    cells = [(t, m) for t in (0.9, 1.65) for m in (50, 100, 250, 506, 2000)]
    if os.environ.get('CELLS'): cells = cells[:int(os.environ['CELLS'])]
    with Pool(2) as p: res = p.map(one, [(t, m, 5000 + i) for i, (t, m) in enumerate(cells)], chunksize=1)
    t = pd.DataFrame(res); s = f'Rejection rate (%) of four tests of the group effect at 5% under the null simulation (no age effect; detection depends on panel size), {REPS} replicates\n' + t.assign(tau=t.tau.map(lambda v: f'{v:.2f}')).round(1).to_string(index=False) + '\n'
    print(s); open(OUT / 'test_equivalence_output.txt', 'w').write(s)
