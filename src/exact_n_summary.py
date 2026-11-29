"""Summary of the exact-n size adjustment in the flag-rate audits (reads output/flag_rate_observed.csv; writes output/exact_n_summary.txt).
Negative control: screening model T1 sees only provider type and panel size, so within a specialty a size-adjusted association between a
composition group and the flag is an error of the adjustment. The criterion fixed in output/exact_n_criterion.md is at most 5 significant
exact-n estimates among the 39 T1 audits on attributes that fail Stage 0."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
OUT = Path(__file__).resolve().parent.parent / 'output'
o = pd.read_csv(OUT / 'flag_rate_observed.csv'); L = []
def emit(x=''): print(x); L.append(x)
emit('Exact-n stratified size adjustment (strata = distinct panel sizes); significant = p < 0.05')
emit(f'binomial(39, 0.05): P(X>=6) = {stats.binom.sf(5, 39, .05):.4f}, 95th percentile = {stats.binom.ppf(.95, 39, .05):.0f}')
for det in ('T1', 'T2'):
    for lab, sub in (('fails Stage 0', o[(o.detector == det) & o.fails_stage0]), ('passes Stage 0', o[(o.detector == det) & ~o.fails_stage0])):
        n = len(sub)
        emit(f'{det}, {lab}: {n} audits; significant spline {(sub.p_adj < .05).sum()}, exact-n MH {(sub.p_exact < .05).sum()}, '
             f'within-stratum permutation {(sub.p_perm < .05).sum()}; median |log OR| spline {sub.obs_adj.abs().median():.3f}, exact-n {sub.obs_exact.abs().median():.3f}, '
             f'conditional logistic {sub.obs_clogit.abs().median():.3f}; median strata {sub.n_strata.median():.0f}')
t1 = o[(o.detector == 'T1') & o.fails_stage0]; k = int((t1.p_exact < .05).sum())
emit(f'\nCriterion (<= 5 of 39 significant): exact-n T1 count {k} -> {"met" if k <= 5 else "NOT met"}; permutation count {(t1.p_perm < .05).sum()}')
emit('\nBy attribute (median over specialties of exp(log OR); significant audits of 8): unadjusted / center split / spline-adjusted / exact-n')
for det in ('T1', 'T2'):
    emit(f'-- {det}')
    r = o[o.detector == det].groupby('attribute').agg(fail=('fails_stage0', 'sum'), unadj=('obs_unadj', lambda x: np.exp(x.median())), center=('obs_center', lambda x: np.exp(x.median())),
        spline=('obs_adj', lambda x: np.exp(x.median())), exact=('obs_exact', lambda x: np.exp(x.median())),
        sig_unadj=('p_unadj', lambda x: (x < .05).sum()), sig_spline=('p_adj', lambda x: (x < .05).sum()), sig_exact=('p_exact', lambda x: (x < .05).sum())).round(2)
    emit(r.to_string())
emit('\nSign and size of observed against predicted (failing audits)')
for det in ('T1', 'T2'):
    f = o[(o.detector == det) & o.fails_stage0]; a = o[o.detector == det]
    emit(f'{det}: sign agreement {(np.sign(f.obs_unadj) == np.sign(f.pred_P1)).mean() * 100:.0f}%; share of observed log OR > 0 {(f.obs_unadj > 0).mean() * 100:.0f}%; '
         f'correlation (failing) {np.corrcoef(f.obs_unadj, f.pred_P1)[0, 1]:.2f}, (all 48) {np.corrcoef(a.obs_unadj, a.pred_P1)[0, 1]:.2f}; medians obs {f.obs_unadj.median():.2f}, pred {f.pred_P1.median():.2f}')
open(OUT / 'exact_n_summary.txt', 'w').write('\n'.join(L) + '\n')
