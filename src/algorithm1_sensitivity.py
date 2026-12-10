"""Sensitivity of the conclusions of Algorithm 1 (seven audits of the Stage 0 and Algorithm 1 table) to the tolerances:
epsilon in {5, 10, 15}%, alpha_s in {5, 7.5, 10}%, delta in {0.6, 0.7, 0.8} and kappa_min in {0.4, 0.5, 0.6} (81 combinations). Each audit is evaluated once by stage0_reliability();
the branch and the conclusion are then recomputed for every combination with the rule of the function. Writes output/algorithm1_sensitivity_output.txt.
Usage: python src/algorithm1_sensitivity.py CMS2022_EXTRACT.csv.gz LEIE_UPDATED.csv"""
import sys, itertools, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from stage0 import stage0_reliability, attenuated_margin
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
audits['(d) Internal Medicine, share female, flag T1'] = stage0_reliability(g, 'n', 'female', 'outer', weights='aud', detection='det')
audits['(e) Internal Medicine, mean age, flag T1'] = stage0_reliability(g, 'n', 'mean age', 'outer', sigma_w=sigma_w_mean_age(g), weights='aud', detection='det')
le = pd.read_csv(sys.argv[2], dtype=str); le['NPI'] = pd.to_numeric(le['NPI'], errors='coerce').fillna(0).astype(np.int64); le['dt'] = pd.to_datetime(le.EXCLDATE, format='%Y%m%d', errors='coerce')
from flag_rate_common import CUT
c['aud'] = c.NPI.isin(set(le.loc[le.dt >= CUT, 'NPI'])).astype(float); sw_all = sigma_w_mean_age(c)
audits['(f) OIG exclusions, mean age, top quartile, flag T1'] = stage0_reliability(c, 'n', 'mean age', 'top', sigma_w=sw_all, weights='aud', detection='det')
le['t'] = le.EXCLTYPE.str.lower().str.replace(r'[^0-9a-z]', '', regex=True)
c['aud'] = c.NPI.isin(set(le.loc[(le.dt >= CUT) & le.t.isin({'1128a1', '1128a3', '1128b1', '1128b7'}), 'NPI'])).astype(float)
audits['(g) OIG fraud-related exclusions, mean age, top quartile, flag T1'] = stage0_reliability(c, 'n', 'mean age', 'top', sigma_w=sw_all, weights='aud', detection='det')
def conclude(r, eps, alpha, delta, kmin):
    if not r['separable']: return 'decline to partition'
    passes = r['M'] <= eps and r['r_hat'] <= alpha
    est = r['unadjusted'] if passes else r['stratified']
    se = est['se'] if np.isfinite(est.get('se', np.nan)) else (np.log(est['hi']) - np.log(est['lo'])) / 3.92
    n_, a_, G_, h_, mu_, t2_, sw_, part_, _ = r['am_args']
    strata_ = np.zeros(len(n_), int) if passes else r['am_args'][8]
    dM, kap = attenuated_margin(n_, a_, G_, h_, mu_, t2_, sw_, part_, strata_, delta)
    b = np.log(est['OR']); fin = np.isfinite(b) and np.isfinite(se)
    eq_m = fin and (b - 1.645 * se > np.log(delta)) and (b + 1.645 * se < -np.log(delta))
    eq_t = fin and np.isfinite(dM) and (b - 1.645 * se > np.log(dM)) and (b + 1.645 * se < -np.log(dM))
    if est['p'] < .05 and r['center']['p'] >= .05: return 'supported'
    if eq_t and kap >= kmin: return 'true-scale excluded'
    return 'measured-scale excluded only' if eq_m else 'inconclusive'
L = ['Conclusions of Algorithm 1 over eps in {5,10,15}%, alpha_s in {5,7.5,10}%, delta in {0.6,0.7,0.8}, kappa_min in {0.4,0.5,0.6} (81 combinations); reference setting eps=10%, alpha_s=7.5%, delta=0.7, kappa_min=0.5']
for name, r in audits.items():
    ref = conclude(r, .10, .075, .70, .5); res = {}
    for e, a, dl, km in itertools.product((.05, .10, .15), (.05, .075, .10), (.6, .7, .8), (.4, .5, .6)): res[(e, a, dl, km)] = conclude(r, e, a, dl, km)
    same = sum(v == ref for v in res.values()); diff = {k: v for k, v in res.items() if v != ref}
    L.append(f'{name}: reference {ref}; same in {same} of 81; M = {r["M"]:.3f}, r_hat = {r["r_hat"]:.3f}' + ('' if not diff else '; differs at (eps, alpha_s, delta, kappa_min): ' + '; '.join(f'{k} -> {v}' for k, v in diff.items())))
s = '\n'.join(L); print(s); open(OUT / 'algorithm1_sensitivity_output.txt', 'w').write(s + '\n')
