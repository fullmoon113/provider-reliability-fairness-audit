"""Size adjustment when detection depends on panel size through a step function (Table S25, Panel E; Section IV-H).
The detector's dependence on panel size h(n) is (i) 'boosted': the probability fitted by a histogram gradient-boosting classifier on log n alone to the detections of the
fraud-labeled providers of the primary dataset, and (ii) 'threshold': h(n) = detection rate below / above the median panel size of the labeled providers.
A detection penalty with odds ratio OR_true is planted on the true outer-quartile group (OR_true = 1 gives the null). The true age has tau = 0.90 and no
correlation with panel size; panel sizes are resampled from the primary dataset; all m units are audited. Adjustments compared for the observed outer-versus-middle group:
  linear      log(1 + n) in a logistic model
  spline      natural cubic spline in log n with 5 degrees of freedom (the smooth adjustment used for the flag-rate audits in Table 6)
  stratified  Mantel-Haenszel on exact n (m >= 2,000) or on 20 quantile strata of n (m < 2,000), the adjustment of Algorithm 1
  quantiles   Mantel-Haenszel on 20 quantile strata of n, for every m
Reports the share of replicates with p < 0.05 (type I error at OR_true = 1, power at 0.7).
Usage: SIM_REPS=2000 python src/stepwise_size_adjustment.py"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
from patsy import dmatrix
from sklearn.ensemble import HistGradientBoostingClassifier
from multiprocessing import Pool
from stage0 import _stratified, size_strata
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float); SW = 12.7275; MU = pf.AvgPatientAge.mean(); TAU = 0.90
REPS = int(os.environ.get('SIM_REPS', 2000)); logistic = lambda t: 1 / (1 + np.exp(-t)); logit = lambda p: np.log(p / (1 - p))
fm = pf.Fraud.values == 1
det = oof_lr(pf, outer(pf.AvgPatientAge.values), strategy='class_weight')[fm]          # out-of-fold detections of the primary logistic regression
Xl = np.log1p(n0[fm])[:, None]; yl = det.astype(int) if set(np.unique(det)) <= {0, 1} else (det > 0.5).astype(int)
hgb = HistGradientBoostingClassifier(random_state=0).fit(Xl, yl); N0 = float(np.median(n0[fm]))
p_lo, p_hi = yl[n0[fm] < N0].mean(), yl[n0[fm] >= N0].mean()
H = {'boosted': lambda n: np.clip(hgb.predict_proba(np.log1p(n)[:, None])[:, 1], 0.02, 0.98),
     'threshold': lambda n: np.where(n < N0, np.clip(p_lo, 0.02, 0.98), np.clip(p_hi, 0.02, 0.98))}

def one(args):
    m, hname, orr, seed = args
    rng = np.random.default_rng(seed); out = {k: [] for k in ('naive', 'linear', 'spline', 'stratified', 'quantiles')}
    for _ in range(REPS):
        n = rng.choice(n0, m, replace=True); ln = np.log1p(n)
        Ast = MU + TAU * rng.standard_normal(m); A = Ast + rng.normal(0, SW / np.sqrt(n))
        Gs, G = outer(Ast), outer(A); D = (rng.random(m) < logistic(logit(H[hname](n)) + np.log(orr) * Gs)).astype(float)
        if D.sum() in (0, m): continue
        S = np.asarray(dmatrix('cr(x, df=5) - 1', {'x': ln}))[:, 1:]
        out['naive'].append(logit_or(D, [G])[1]); out['linear'].append(logit_or(D, [G, ln])[1]); out['spline'].append(logit_or(D, [G] + [S[:, j] for j in range(S.shape[1])])[1])
        out['stratified'].append(_stratified(D, G, size_strata(n, m))['p']); out['quantiles'].append(_stratified(D, G, size_strata(n, 0))['p'])
    row = dict(m=m, h=hname, OR_true=orr, reps=len(out['naive']))
    for k, v in out.items(): v = np.array(v, float); row[k] = float((v[~np.isnan(v)] < .05).mean() * 100)
    return row

if __name__ == '__main__':
    cells = [(m, h, o) for m in (506, 3700, 20000, 85000) for h in ('boosted', 'threshold') for o in (1.0, 0.7)]
    with Pool(2) as p: rows = p.map(one, [(*c, 4000 + i) for i, c in enumerate(cells)], chunksize=1)
    t = pd.DataFrame(rows); t.to_csv(OUT / 'stepwise_size_adjustment.csv', index=False)
    s = (f'Share of replicates with p < 0.05 (%): type I error at OR_true = 1, power at 0.7; {REPS} replicates per cell; step in h(n) at n = {N0:.0f} (detection {p_lo:.3f} below, {p_hi:.3f} above)\n'
         + t.round(1).to_string(index=False) + '\n')
    open(OUT / 'stepwise_size_adjustment_output.txt', 'w').write(s); print(s)
