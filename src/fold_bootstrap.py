"""Bootstrap intervals for the headline odds ratios that account for the dependence of out-of-fold predictions (reviewer R1-m5).
The Wald interval of the audit treats the out-of-fold predictions of the 506 fraud-labeled providers as independent.  Here the whole pipeline is resampled: providers are drawn with
replacement (5,410 of 5,410), folds are reassigned at random within class (5 folds), the class-weighted logistic regression is refitted to give new out-of-fold predictions, and the audit odds ratios
of the outer-versus-middle partition (unadjusted and with log panel size) are recomputed among the fraud-labeled providers; the partition is formed on the resample.  Percentile 95% intervals.
Usage: BOOT=200 python src/fold_bootstrap.py"""
import os, sys, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from audit_common import *
BOOT = int(os.environ.get('BOOT', 200)); buf = io.StringIO()
def P(s=''): print(s); buf.write(s + '\n')
pf = load(); rng = np.random.default_rng(31)
def est(df):
    g = outer(df.AvgPatientAge.values); det = oof_lr(df, g, strategy='class_weight'); lab = df.Fraud.values == 1; lg = np.log1p(df.TotalUniqueBene.values)
    return logit_or(det[lab], [g[lab]])[0], logit_or(det[lab], [g[lab], lg[lab]])[0]
pt = est(pf); P(f'point estimates: unadjusted OR {pt[0]:.3f}; with log panel size {pt[1]:.3f}')
res = []
for b in range(BOOT):
    i = rng.integers(0, len(pf), len(pf)); df = pf.iloc[i].reset_index(drop=True).copy(); fb = np.zeros(len(df), int)
    for c in (0, 1): idx = np.where(df.Fraud.values == c)[0]; fb[idx] = rng.permutation(len(idx)) % 5
    df['fold'] = fb
    try: res.append(est(df))
    except Exception: pass
r = np.array(res); q = lambda v: np.percentile(v, [2.5, 97.5])
P(f'{len(r)} bootstrap resamples with fold reassignment')
for nm, k in (('unadjusted', 0), ('with log panel size', 1)):
    P(f'  {nm}: median {np.median(r[:, k]):.3f}; 95% percentile interval [{q(r[:, k])[0]:.3f}, {q(r[:, k])[1]:.3f}]; share of resamples with OR < 1: {np.mean(r[:, k] < 1)*100:.1f}%')
open(OUT / 'fold_bootstrap_output.txt', 'w').write(buf.getvalue())
