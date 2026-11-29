"""Sensitivity of the conclusions of Algorithm 1 (five audits of the Stage 0 and Algorithm 1 table) to the tolerances:
epsilon in {5, 10, 15}%, alpha_s in {5, 7.5, 10}%, delta in {0.6, 0.7, 0.8} (27 combinations). Each audit is evaluated once by stage0_reliability();
the branch and the conclusion are then recomputed for every combination with the rule of the function. Writes output/algorithm1_sensitivity_output.txt.
Usage: python src/algorithm1_sensitivity.py CMS2022_EXTRACT.csv.gz"""
import sys, itertools, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from stage0 import stage0_reliability
from audit_common import load, oof_lr, outer, OUT
audits = {}
d = load(); fm = d.Fraud.values == 1; SW = 12.7275
d['det'] = np.nan; d.loc[fm, 'det'] = oof_lr(d, outer(d.AvgPatientAge.values), strategy='class_weight')[fm]
audits['(a) primary, mean age, outer vs middle'] = stage0_reliability(d, 'TotalUniqueBene', 'AvgPatientAge', 'outer', sigma_w=SW, weights='Fraud', detection='det')
audits['(b) primary, mean age, top quartile'] = stage0_reliability(d, 'TotalUniqueBene', 'AvgPatientAge', 'top', sigma_w=SW, weights='Fraud', detection='det')
audits['(c) primary, share female, outer vs middle'] = stage0_reliability(d, 'TotalUniqueBene', 'FemaleRatio', 'outer', weights='Fraud', detection='det')
from flag_rate_common import load_cohort, sigma_w_mean_age
c = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); assert (fl.NPI.values == c.NPI.values).all()
c['y'] = fl.y.values; c['det'] = fl.flag_T1.values; c['aud'] = (c.y == 0).astype(float); g = c[c.spec == 'Internal Medicine'].reset_index(drop=True)
audits['(d) Internal Medicine, share non-White, flag T1'] = stage0_reliability(g, 'n', 'non-White', 'outer', weights='aud', detection='det')
audits['(e) Internal Medicine, share female, flag T1'] = stage0_reliability(g, 'n', 'female', 'outer', weights='aud', detection='det')
def conclude(r, eps, alpha, delta):
    if not r['separable']: return 'decline to partition'
    est = r['unadjusted'] if (r['M'] <= eps and r['r_hat'] <= alpha) else r['stratified']
    se = est['se'] if np.isfinite(est.get('se', np.nan)) else (np.log(est['hi']) - np.log(est['lo'])) / 3.92
    b = np.log(est['OR']); equiv = (b - 1.645 * se > np.log(delta)) and (b + 1.645 * se < -np.log(delta))
    if est['p'] < .05 and r['center']['p'] >= .05: return 'supported'
    return 'no effect' if equiv else 'inconclusive'
L = ['Conclusions of Algorithm 1 over eps in {5,10,15}%, alpha_s in {5,7.5,10}%, delta in {0.6,0.7,0.8}; reference setting eps=10%, alpha_s=7.5%, delta=0.7']
for name, r in audits.items():
    ref = conclude(r, .10, .075, .70); res = {}
    for e, a, dl in itertools.product((.05, .10, .15), (.05, .075, .10), (.6, .7, .8)): res[(e, a, dl)] = conclude(r, e, a, dl)
    same = sum(v == ref for v in res.values()); diff = {k: v for k, v in res.items() if v != ref}
    L.append(f'{name}: reference {ref}; same in {same} of 27; M = {r["M"]:.3f}, r_hat = {r["r_hat"]:.3f}' + ('' if not diff else '; differs at (eps, alpha_s, delta): ' + '; '.join(f'{k} -> {v}' for k, v in diff.items())))
s = '\n'.join(L); print(s); open(OUT / 'algorithm1_sensitivity_output.txt', 'w').write(s + '\n')
