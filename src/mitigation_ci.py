"""Intervals for the equalized-odds and demographic-parity differences before and after mitigation (reviewer R2-m4; Section IV-J).  Same pipeline as mitigation_burden.py
(class-weighted logistic regression, out-of-fold predictions; exponentiated-gradient reduction under an equalized-odds constraint on the outer-versus-middle age groups, eps 0.02, 30 draws
of the randomized classifier, whose mean is reported).
 (1) prediction bootstrap: the 5,410 providers (506 fraud-labeled) are resampled with replacement (BOOT_P draws), the stored out-of-fold predictions are held fixed; the difference
     before minus after is computed on the same resample (paired).  This conditions on the fitted classifiers.
 (2) refit bootstrap: the providers are resampled, folds are reassigned at random within the class, and both models are refitted on every resample (BOOT_R draws), 10 draws of the randomized classifier each.
Percentile 95% intervals.  Usage: BOOT_P=1000 BOOT_R=60 python src/mitigation_ci.py"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np, io
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from audit_common import load, FEATS, oof_lr
OUT = Path(__file__).resolve().parent.parent / 'output'; BP = int(os.environ.get('BOOT_P', 1000)); BR = int(os.environ.get('BOOT_R', 60))
pf = load(); y = pf.Fraud.values; folds = pf.fold.values; X = pf[FEATS].values; ext = pf.IsExtremeAge.values
buf = io.StringIO()
def P(s=''): print(s); buf.write(s + '\n')
def met(yv, pv, ev): return equalized_odds_difference(yv, pv, sensitive_features=ev), demographic_parity_difference(yv, pv, sensitive_features=ev)
def fit_after(Xm, ym, em, fm, draws, seed):
    mit = [np.zeros(len(ym), bool) for _ in range(draws)]
    for f in range(5):
        tr, va = fm != f, fm == f; sc = StandardScaler(); Xtr, Xva = sc.fit_transform(Xm[tr]), sc.transform(Xm[va])
        eg = ExponentiatedGradient(LogisticRegression(max_iter=500, random_state=42, class_weight='balanced'), constraints=EqualizedOdds(), eps=0.02, max_iter=30)
        eg.fit(Xtr, ym[tr], sensitive_features=em[tr]); pm = eg._pmf_predict(Xva)[:, 1]
        for d in range(draws): mit[d][va] = pm > np.random.default_rng(seed + d * 100 + f).random(va.sum())
    return mit
before = oof_lr(pf, ext, strategy='class_weight', model='LR').astype(bool); mit = fit_after(X, y, ext, folds, 30, 0)
eb = met(y, before, ext); ea = np.mean([met(y, m, ext) for m in mit], axis=0)
P(f'point estimates: EOD {eb[0]:.3f} -> {ea[0]:.3f}; DPD {eb[1]:.3f} -> {ea[1]:.3f}')
rng = np.random.default_rng(11); n = len(y); res = []
for _ in range(BP):
    i = rng.integers(0, n, n); b = met(y[i], before[i], ext[i]); a = np.mean([met(y[i], m[i], ext[i]) for m in mit[:10]], axis=0); res.append((b[0], a[0], b[1], a[1]))
r = np.array(res); q = lambda v: np.percentile(v, [2.5, 97.5])
P(f'(1) prediction bootstrap, {BP} resamples of the {n} providers (fixed predictions)')
for nm, bi, ai in (('EOD', 0, 1), ('DPD', 2, 3)):
    P(f'  {nm}: before {r[:, bi].mean():.3f} [{q(r[:, bi])[0]:.3f}, {q(r[:, bi])[1]:.3f}]; after {r[:, ai].mean():.3f} [{q(r[:, ai])[0]:.3f}, {q(r[:, ai])[1]:.3f}]; before minus after {np.mean(r[:, bi] - r[:, ai]):.3f} [{q(r[:, bi] - r[:, ai])[0]:.3f}, {q(r[:, bi] - r[:, ai])[1]:.3f}]; share of resamples with after < before {np.mean(r[:, ai] < r[:, bi])*100:.1f}%')
res = []
for b in range(BR):
    i = rng.integers(0, n, n); Xb, yb, eb_ = X[i], y[i], ext[i]; fb = np.zeros(n, int)
    for c in (0, 1): idx = np.where(yb == c)[0]; fb[idx] = rng.permutation(len(idx)) % 5
    import pandas as pd
    dfb = pf.iloc[i].reset_index(drop=True).copy(); dfb['fold'] = fb
    pb = oof_lr(dfb, eb_, strategy='class_weight', model='LR').astype(bool); mb = fit_after(Xb, yb, eb_, fb, 10, 1000 + b)
    bb = met(yb, pb, eb_); aa = np.mean([met(yb, m, eb_) for m in mb], axis=0); res.append((bb[0], aa[0], bb[1], aa[1]))
r = np.array(res)
P(f'(2) refit bootstrap, {BR} resamples with new folds, both models refitted')
for nm, bi, ai in (('EOD', 0, 1), ('DPD', 2, 3)):
    P(f'  {nm}: before {r[:, bi].mean():.3f} [{q(r[:, bi])[0]:.3f}, {q(r[:, bi])[1]:.3f}]; after {r[:, ai].mean():.3f} [{q(r[:, ai])[0]:.3f}, {q(r[:, ai])[1]:.3f}]; before minus after {np.mean(r[:, bi] - r[:, ai]):.3f} [{q(r[:, bi] - r[:, ai])[0]:.3f}, {q(r[:, bi] - r[:, ai])[1]:.3f}]')
(OUT / 'mitigation_ci_output.txt').write_text(buf.getvalue())
