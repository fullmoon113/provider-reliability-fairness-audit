"""Algorithm 1 applied to real audits that can reach the 'partition' branch (Table 8, columns f-g).
Audit (f): detection among the providers later excluded by the OIG (LEIE; exclusion on or after 2023-01-01) by the two age-blind screening models T1 and T2 of the
flag-rate audit; sensitive attribute = mean beneficiary age (2022), outer versus middle quartiles of ALL providers; audited units = the excluded providers of the cohort.
Audit (g): the same with the fraud-related exclusion types only (LEIE types 1128(a)(1), (a)(3), (b)(1), (b)(7)).
sigma_w is the within-provider SD of mean age from the paired-year change (flag_rate_common.sigma_w_mean_age); the boundary likelihood-ratio test and tau^2 use all providers.
Usage: python src/real_partition_audit.py CMS2022_EXTRACT.csv.gz UPDATED.csv"""
import sys, io; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from flag_rate_common import *
from stage0 import stage0_reliability
d = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); assert (fl.NPI.values == d.NPI.values).all()
le = pd.read_csv(sys.argv[2], dtype=str); le['NPI'] = pd.to_numeric(le['NPI'], errors='coerce').fillna(0).astype(np.int64); le = le[le.NPI > 0].copy()
le['dt'] = pd.to_datetime(le.EXCLDATE, format='%Y%m%d', errors='coerce'); le['t'] = le.EXCLTYPE.str.lower().str.replace(r'[^0-9a-z]', '', regex=True)
fraud_types = {'1128a1', '1128a3', '1128b1', '1128b7'}
d['y_all'] = d.NPI.isin(set(le.loc[le.dt >= CUT, 'NPI'])).astype(int).values
d['y_fraud'] = d.NPI.isin(set(le.loc[(le.dt >= CUT) & le.t.isin(fraud_types), 'NPI'])).astype(int).values
sw = sigma_w_mean_age(d); buf = io.StringIO()
def P(s=''): print(s); buf.write(s + '\n')
P(f'providers {len(d):,}; excluded on or after {CUT.date()}: all types {int(d.y_all.sum())}, fraud-related types {int(d.y_fraud.sum())}; sigma_w (mean age) = {sw:.3f}')
for lab, ycol in (('(f) all exclusion types', 'y_all'), ('(g) fraud-related exclusion types', 'y_fraud')):
    for det, fcol in (('T1', 'flag_T1'), ('T2', 'flag_T2')):
        g = d.copy(); g['aud'] = g[ycol].astype(float); g['det'] = fl[fcol].values.astype(float)
        for part in ('outer', 'top'):
            r = stage0_reliability(g, 'n', 'mean age', part, sigma_w=sw, eps=0.10, weights='aud', detection='det')
            P(f'== {lab}, detector {det}, partition {part}, m = {int(g.aud.sum())}'); P(r['summary'])
            for k in ('tau2', 'median_R', 'M', 'eta_G', 'eta_D', 'r_hat', 'branch', 'predicted_OR', 'delta_M', 'kappa', 'MDE', 'conclusion'):
                P(f'  {k}: {r.get(k)}')
            for k in ('unadjusted', 'stratified', 'center'):
                if k in r: v = r[k]; P(f'  {k}: OR {v["OR"]:.3f} [{v["lo"]:.3f}, {v["hi"]:.3f}] p={v["p"]:.4f}')
open(OUT / 'real_partition_audit_output.txt', 'w').write(buf.getvalue())
