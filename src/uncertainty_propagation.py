"""Uncertainty of the Stage 0 quantities (reviewer R1-m1; Table 5 intervals).  M, r_hat, delta_M and kappa are functions of the estimated between-provider variance tau^2
(and of sigma_w).  Parametric bootstrap: the measured attribute of every unit is regenerated from the fitted model A_i = mu + sqrt(tau^2 + sigma_w^2/n_i) e_i (panel sizes, audited
units and detection outcomes fixed), Stage 0 is rerun on each draw (REML, boundary test, M by simulation with B_INNER draws, eta_G, r_hat, attenuated margin), and the 2.5th and
97.5th percentiles are reported.  sigma_w is estimated from about 10^5 individuals in the primary data and from the paired-year change of 10^5 providers in the CMS data, so its sampling error is
negligible next to that of tau^2 (checked: a +-2% change of sigma_w moves M by less than 0.5 points) and is not resampled.
Audits (a) (b) (c): primary dataset; (d) (e): CMS Internal Medicine, flag rate T1 (needs the CMS extract).  Usage: BOOT=500 python src/uncertainty_propagation.py [CMS2022_EXTRACT.csv.gz]"""
import os, sys, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from stage0 import stage0_reliability
from audit_common import load, oof_lr, outer, OUT
BOOT = int(os.environ.get('BOOT', 500)); BI = int(os.environ.get('B_INNER', 100)); buf = io.StringIO()
def P(s=''): print(s); buf.write(s + '\n')
def run(df, unit, attr, part, sw, w, det, label, boot, seed):
    r0 = stage0_reliability(df, unit, attr, part, sigma_w=sw, eps=0.10, weights=w, detection=det)
    n = df[unit].to_numpy(float); sw_ = sw if sw is not None else float(np.sqrt(np.average(df[attr], weights=n) * (1 - np.average(df[attr], weights=n))))
    rng = np.random.default_rng(seed); out = []
    for b in range(boot):
        dfb = df.copy(); dfb[attr] = r0['mu'] + np.sqrt(r0['tau2'] + sw_ ** 2 / n) * rng.standard_normal(len(n))
        if sw is None: dfb[attr] = dfb[attr].clip(0, 1)      # a share
        if r0['tau2'] <= 0: continue
        try: r = stage0_reliability(dfb, unit, attr, part, sigma_w=sw, eps=0.10, weights=w, detection=det, B=BI, seed=int(rng.integers(1 << 30)))
        except Exception: continue
        out.append((r.get('tau2', np.nan), r.get('M', np.nan), r.get('r_hat', np.nan), r.get('delta_M', np.nan), r.get('kappa', np.nan), r['branch']))
    o = pd.DataFrame(out, columns=['tau2', 'M', 'r_hat', 'delta_M', 'kappa', 'branch']); q = lambda c, f=1: np.nanpercentile(o[c], [2.5, 97.5]) * f if o[c].notna().any() else (np.nan, np.nan)
    P(f'== {label}: {len(o)} bootstrap draws')
    P(f'  point: tau2 {r0["tau2"]:.4g}  M {100*r0["M"]:.1f}%  r_hat {100*r0["r_hat"]:.1f}%  delta_M {r0.get("delta_M", np.nan):.3f}  kappa {r0.get("kappa", np.nan):.2f}  branch {r0["branch"]}')
    for c, f, nm in (('tau2', 1, 'tau^2'), ('M', 100, 'M (%)'), ('r_hat', 100, 'r_hat (%)'), ('delta_M', 1, 'delta_M'), ('kappa', 1, 'kappa')):
        lo, hi = q(c, f); P(f'  {nm}: 95% interval [{lo:.4g}, {hi:.4g}]')
    P(f'  share of draws with M <= 10%: {(o.M <= 0.10).sum() / max(len(o), 1)*100:.1f}%; with r_hat <= 7.5%: {(o.r_hat <= 0.075).sum() / max(len(o), 1)*100:.1f}%; branch shares: ' + ', '.join(f'{k} {v*100:.0f}%' for k, v in o.branch.value_counts(normalize=True).items()))
d = load(); fm = d.Fraud.values == 1; SW = 12.7275; d['det'] = np.nan; d.loc[fm, 'det'] = oof_lr(d, outer(d.AvgPatientAge.values), strategy='class_weight')[fm]
run(d, 'TotalUniqueBene', 'AvgPatientAge', 'outer', SW, 'Fraud', 'det', '(a) primary, mean age, outer vs middle', BOOT, 1)
run(d, 'TotalUniqueBene', 'AvgPatientAge', 'top', SW, 'Fraud', 'det', '(b) primary, mean age, top quartile', BOOT, 2)
run(d, 'TotalUniqueBene', 'FemaleRatio', 'outer', None, 'Fraud', 'det', '(c) primary, share female, outer vs middle', BOOT, 3)
if len(sys.argv) > 1:
    from flag_rate_common import *
    c = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); c['det'] = fl.flag_T1.values; c['aud'] = (fl.y.values == 0).astype(float)
    g = c[c.spec == 'Internal Medicine'].reset_index(drop=True); nb = max(BOOT // 5, 50)
    run(g, 'n', 'female', 'outer', None, 'aud', 'det', '(d) CMS Internal Medicine, share female, outer vs middle', nb, 4)
    run(g, 'n', 'mean age', 'outer', sigma_w_mean_age(g), 'aud', 'det', '(e) CMS Internal Medicine, mean age, outer vs middle', nb, 5)
open(OUT / 'uncertainty_propagation_output.txt', 'w').write(buf.getvalue())
