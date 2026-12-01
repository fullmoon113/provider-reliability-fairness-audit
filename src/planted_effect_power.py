"""
Type I error and power of the audit estimators when the attribute is an unreliable aggregate (Table 4, Table S25 Panel D).
A true detection penalty with odds ratio OR_true is planted on the TRUE group G* (outer quartiles of the true provider mean age
A*).  Panel sizes are the empirical ones of the primary dataset (or resampled to a larger audit).
Grid: OR_true in {1.0, 0.8, 0.7, 0.5}; tau in {0.9, 1.65, 3.47, 4.85}; corr(A*, log n) in {0, 0.24} (0.24 = coupling observed in CMS);
audit size: primary (5,410 providers, ~506 fraud-labeled) and large (40,000 providers, ~3,700 fraud-labeled); plus two cells that
reach the other branches of Algorithm 1: tau = 0 (no true between-provider variance; the groups are random) and a high-reliability
audit (tau = 4.85, 20,000 providers resampled from those with at least 101 beneficiaries).
Estimators (detection among fraud-labeled providers, odds ratio of the group indicator):
  naive      outer quartiles of the measured age
  adjusted   naive + log panel size
  shrunken   outer quartiles of the empirical-Bayes shrunken age + log panel size
  RC         regression-calibration probability of the true outer group + log panel size (per-SD scale)
  RCnosize   the same probability without the size term (Proposition 2(b))
  postdraw   outer quartiles of one posterior draw of the true age (Proposition 2(a)), no size term
  stratified odds ratio stratified on exact panel size (20 quantile strata when fewer than 2,000 providers are audited), as in Algorithm 1
  procedure  Algorithm 1 (eps = 10%, alpha_s = 7.5%, delta = 0.70), run by stage0.stage0_reliability() itself on every replicate: boundary LR test of
             tau^2 = 0 (REML) -> decline to partition; else partition on the observed attribute (unadjusted estimate) if M <= eps and r_hat <= alpha_s,
             else the size-stratified estimate; the conclusion is 'attribution supported', 'true-scale effect of size delta excluded' (equivalence against the attenuated margin delta_M with kappa >= kappa_min = 0.5), 'measured-partition effect excluded; true-scale effect not assessable' or 'inconclusive'
  oracle     outer quartiles of the true age (unavailable in practice)
Reports: share of replicates with p < 0.05 (type I error at OR_true = 1, power otherwise) for each estimator, and for the procedure the unconditional
shares of replicates (a) declined to partition, (b) supported, (c) true-scale effect excluded, (c2) measured-partition effect excluded only, (d) inconclusive, so that the share 'supported' at OR_true = 1
is the rate of spurious attribution; plus the branch shares.
Usage: SIM_REPS=2000 python src/planted_effect_power.py
"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
from scipy.stats import norm, chi2
from multiprocessing import Pool
from stage0 import expected_misclassification, stage0_reliability, size_strata, _stratified
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float)
SW = 12.7275; MU = pf.AvgPatientAge.mean(); import sys; sys.path.insert(0, str(HERE)); from simparams import B_DET, B_FRAUD
G0, G1 = B_DET; F0, F1 = B_FRAUD
logistic = lambda t: 1 / (1 + np.exp(-t))
REPS = int(os.environ.get('SIM_REPS', 2000))
EPS, ALPHA_S, DELTA = 0.10, 0.075, 0.70
B_M = 20                                     # simulation draws of M inside stage0_reliability() per replicate

def one(args):
    tau, orr, rho, kind, seed = args
    rng = np.random.default_rng(seed)
    n = n0 if kind == 'primary' else (rng.choice(n0, 40000, replace=True) if kind == 'large' else rng.choice(n0[n0 >= 101], 20000, replace=True))
    N = len(n); logn = np.log1p(n); z = (logn - logn.mean()) / logn.std(ddof=1)
    v = SW ** 2 / n; pfr = logistic(F0 + F1 * z)
    keys = ('naive', 'adjusted', 'stratified', 'shrunken', 'RC', 'RCnosize', 'postdraw', 'procedure', 'oracle')
    out = {k: [] for k in keys}; br = dict(partition=0, adjust=0, decline_partition=0); concl = dict(supported=0, noeffect=0, measonly=0, inconclusive=0); done = 0; kap = []; dm = []; cls = {k: dict(true=0, meas=0) for k in (0.4, 0.5, 0.6)}
    for _ in range(REPS):
        if tau > 0: Astar = MU + tau * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(N))
        else: Astar = MU + 1e-6 * rng.standard_normal(N)
        A = Astar + rng.normal(0, np.sqrt(v))
        Gs = outer(Astar); Go = outer(A)
        fr = rng.random(N) < pfr
        D = (rng.random(N) < logistic(G0 + G1 * z + np.log(orr) * Gs))
        if fr.sum() < 40 or D[fr].sum() in (0, fr.sum()): continue
        d = D[fr].astype(float); lg = logn[fr]
        w = 1 / v; Q = (w * (A - (w * A).sum() / w.sum()) ** 2).sum()
        s2 = max((Q - (N - 1)) / (w.sum() - (w ** 2).sum() / w.sum()), 1e-3); Rel = s2 / (s2 + v)   # DerSimonian-Laird
        wts = 1 / (s2 + v); mu_hat = (wts * A).sum() / wts.sum(); Ahat = Rel * A + (1 - Rel) * mu_hat
        Gsh = outer(Ahat)
        sd_post = np.sqrt(Rel * v); lo, hi = mu_hat + norm.ppf(.25) * np.sqrt(s2), mu_hat + norm.ppf(.75) * np.sqrt(s2)
        P = norm.cdf((lo - Ahat) / sd_post) + 1 - norm.cdf((hi - Ahat) / sd_post)
        Pz = (P[fr] - P[fr].mean()) / max(P[fr].std(), 1e-12)
        Gpd = outer(Ahat + sd_post * rng.standard_normal(N))
        if Go[fr].sum() < 5 or Go[fr].sum() > fr.sum() - 5: continue
        done += 1
        res = {'naive': logit_or(d, [Go[fr]]), 'adjusted': logit_or(d, [Go[fr], lg]),
               'shrunken': logit_or(d, [outer(Ahat)[fr], lg]), 'RC': logit_or(d, [Pz, lg]), 'RCnosize': logit_or(d, [Pz]),
               'postdraw': logit_or(d, [Gpd[fr]]), 'oracle': logit_or(d, [Gs[fr]])}
        # Algorithm 1: the deployed function, on the table of units of this replicate
        df = pd.DataFrame(dict(n=n, A=A, aud=fr.astype(float), D=D.astype(float)))
        r1 = stage0_reliability(df, 'n', 'A', 'outer', sigma_w=SW, eps=EPS, weights='aud', detection='D', alpha_s=ALPHA_S, delta=DELTA, B=B_M, seed=int(rng.integers(1 << 30)))
        res['stratified'] = (r1['stratified']['OR'], r1['stratified']['p']) if 'stratified' in r1 else (np.nan, np.nan)
        if r1['branch'] == 'decline to partition':
            res['procedure'] = (np.nan, np.nan); br['decline_partition'] += 1
        else:
            br[r1['branch']] += 1; e = r1['estimate']; res['procedure'] = (e['OR'], e['p'])
            c_ = r1['conclusion']
            concl['supported' if c_ == 'attribution supported' else ('noeffect' if c_.startswith('true-scale') else ('measonly' if c_.startswith('measured') else 'inconclusive'))] += 1
            kap.append(r1['kappa']); dm.append(r1['delta_M'])
            for km in cls:
                if not r1['supported'] and r1['equiv_true'] and r1['kappa'] >= km: cls[km]['true'] += 1
                elif not r1['supported'] and r1['equiv_meas']: cls[km]['meas'] += 1
        for k, r in res.items(): out[k].append((r[0], r[1]))
    row = dict(tau=tau, OR_true=orr, rho=rho, audit=kind, reps=done,
               P_decline=br['decline_partition'] / max(done, 1) * 100, P_supported=concl['supported'] / max(done, 1) * 100,
               P_noeffect=concl['noeffect'] / max(done, 1) * 100, P_measonly=concl['measonly'] / max(done, 1) * 100,
               kappa_med=float(np.nanmedian(kap)) if kap else np.nan, deltaM_med=float(np.nanmedian(dm)) if dm else np.nan,
               **{f'P_true_k{int(k*10)}': cls[k]['true'] / max(done, 1) * 100 for k in cls}, **{f'P_meas_k{int(k*10)}': cls[k]['meas'] / max(done, 1) * 100 for k in cls}, P_inconclusive=concl['inconclusive'] / max(done, 1) * 100,
               **{f'br_{k}': v_ / max(done, 1) * 100 for k, v_ in br.items()})
    for k, v_ in out.items():
        a = np.array(v_, float); ok = ~np.isnan(a[:, 1]); a = a[ok]
        row[k + '_rej'] = (a[:, 1] < .05).mean() * 100 if len(a) else np.nan
        row[k + '_or'] = np.median(a[:, 0]) if len(a) else np.nan
    return row

if __name__ == '__main__':
    cells = [(t, o, r, b) for b in ('primary', 'large') for r in (0.0, 0.24) for t in (0.9, 1.65, 3.47, 4.85) for o in (1.0, 0.8, 0.7, 0.5)]
    cells += [(0.0, 1.0, 0.0, 'primary')] + [(4.85, o, 0.0, 'highrel') for o in (1.0, 0.8, 0.7, 0.5)]
    if os.environ.get('CELLS'): cells = cells[:int(os.environ['CELLS'])]
    grid = [(*c, 2000 + i) for i, c in enumerate(cells)]
    if os.environ.get('PLANTED_SUBSET'):   # check of the kappa cap: large audits, tau 3.47 and 4.85, OR 0.7, both rho; output goes to planted_effect_power_cap_check.txt
        grid = [g for g in grid if g[3] == 'large' and g[0] in (3.47, 4.85) and g[1] == 0.7]
    with Pool(2) as p: rows = p.map(one, grid, chunksize=1)
    t = pd.DataFrame(rows); SUF = '_cap_check' if os.environ.get('PLANTED_SUBSET') else ''
    t.to_csv(OUT / f'planted_effect_power{SUF}.csv', index=False)
    pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40)
    cols = ['tau', 'OR_true', 'rho', 'audit', 'reps', 'br_partition', 'br_adjust', 'br_decline_partition', 'P_supported', 'P_noeffect', 'P_measonly', 'P_inconclusive'] + [f'{k}_rej' for k in ('naive', 'adjusted', 'stratified', 'shrunken', 'RC', 'RCnosize', 'postdraw', 'procedure', 'oracle')]
    txt = t[cols].round(1).to_string(index=False)
    txt2 = t[['tau', 'OR_true', 'rho', 'audit', 'kappa_med', 'deltaM_med'] + [f'{k}_or' for k in ('naive', 'adjusted', 'stratified', 'shrunken', 'RC', 'RCnosize', 'postdraw', 'procedure', 'oracle')]].round(3).to_string(index=False)
    s = "Rejection rate (%): type I error at OR_true = 1.0, power otherwise; branch shares and unconditional conclusions of Algorithm 1 (%); procedure_rej = share of replicates with p < 0.05 among those not declined\n" + txt + "\n\nMedian odds ratio\n" + txt2 + "\n"
    open(OUT / f'planted_effect_power{SUF}_output.txt', 'w').write(s); print(s)
