"""Uncertainty of the Stage 0 quantities for audits (f) and (g) of Table 5 (OIG exclusions; top quartile of mean age, screening model T1).
Same parametric bootstrap as uncertainty_propagation.py: the 2022 mean age of every provider is regenerated from A_i = mu + sqrt(tau^2 + sigma_w^2/n_i) e_i (panel sizes, audited units and
detection flags fixed), Stage 0 is rerun on each draw and the 2.5th and 97.5th percentiles are reported.  With 1.1 million providers a draw takes minutes, so BOOT is small (default 40, B_INNER 20)
and the interval is a coarse one; the output states the number of draws.
Usage: BOOT=40 B_INNER=20 python src/uncertainty_propagation_oig.py CMS2022_EXTRACT.csv.gz UPDATED.csv"""
import os, sys, io, time; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from flag_rate_common import *
from stage0 import stage0_reliability
BOOT = int(os.environ.get('BOOT', 40)); BI = int(os.environ.get('B_INNER', 20)); buf = io.StringIO()
def P(s=''): print(s, flush=True); buf.write(s + '\n')
d = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); assert (fl.NPI.values == d.NPI.values).all()
le = pd.read_csv(sys.argv[2], dtype=str); le['NPI'] = pd.to_numeric(le['NPI'], errors='coerce').fillna(0).astype(np.int64); le = le[le.NPI > 0].copy()
le['dt'] = pd.to_datetime(le.EXCLDATE, format='%Y%m%d', errors='coerce'); le['t'] = le.EXCLTYPE.str.lower().str.replace(r'[^0-9a-z]', '', regex=True)
fraud_types = {'1128a1', '1128a3', '1128b1', '1128b7'}
d['y_all'] = d.NPI.isin(set(le.loc[le.dt >= CUT, 'NPI'])).astype(int).values
d['y_fraud'] = d.NPI.isin(set(le.loc[(le.dt >= CUT) & le.t.isin(fraud_types), 'NPI'])).astype(int).values
sw = sigma_w_mean_age(d); n = d['n'].to_numpy(float)
for k, (lab, ycol) in enumerate((('(f) OIG exclusions, T1, top quartile', 'y_all'), ('(g) OIG fraud-related exclusions, T1, top quartile', 'y_fraud'))):
    g = d.copy(); g['aud'] = g[ycol].astype(float); g['det'] = fl['flag_T1'].values.astype(float)
    r0 = stage0_reliability(g, 'n', 'mean age', 'top', sigma_w=sw, eps=0.10, weights='aud', detection='det')
    rng = np.random.default_rng(10 + k); out = []; t0 = time.time()
    for b in range(BOOT):
        gb = g.copy(); gb['mean age'] = r0['mu'] + np.sqrt(r0['tau2'] + sw ** 2 / n) * rng.standard_normal(len(n))
        try: r = stage0_reliability(gb, 'n', 'mean age', 'top', sigma_w=sw, eps=0.10, weights='aud', detection='det', B=BI, seed=int(rng.integers(1 << 30)))
        except Exception: continue
        out.append((r.get('tau2', np.nan), r.get('M', np.nan), r.get('r_hat', np.nan), r.get('delta_M', np.nan), r.get('kappa', np.nan), r['branch']))
    o = pd.DataFrame(out, columns=['tau2', 'M', 'r_hat', 'delta_M', 'kappa', 'branch']); q = lambda c, f=1: np.nanpercentile(o[c], [2.5, 97.5]) * f
    P(f'== {lab}: {len(o)} bootstrap draws ({time.time() - t0:.0f} s)')
    P(f'  point: tau2 {r0["tau2"]:.4g}  M {100*r0["M"]:.1f}%  r_hat {100*r0["r_hat"]:.1f}%  delta_M {r0.get("delta_M", np.nan):.3f}  kappa {r0.get("kappa", np.nan):.2f}  branch {r0["branch"]}')
    for c, f, nm in (('tau2', 1, 'tau^2'), ('M', 100, 'M (%)'), ('r_hat', 100, 'r_hat (%)'), ('delta_M', 1, 'delta_M'), ('kappa', 1, 'kappa')):
        lo, hi = q(c, f); P(f'  {nm}: 95% interval [{lo:.4g}, {hi:.4g}]')
    P(f'  share of draws with M <= 10%: {(o.M <= 0.10).mean()*100:.1f}%; with r_hat <= 7.5%: {(o.r_hat <= 0.075).mean()*100:.1f}%; branch shares: ' + ', '.join(f'{kk} {v*100:.0f}%' for kk, v in o.branch.value_counts(normalize=True).items()))
open(OUT / 'uncertainty_propagation_oig_output.txt', 'w').write(buf.getvalue())
