"""Medicare flag-rate audit (paper Section IV-G), post-extraction decomposition and empirical-h re-prediction.
(a) Artifact component.  By Proposition 2(a), a partition on a posterior draw of the attribute carries no size artifact.  For every audit the script
    draws B = 1,000 posterior draws of the true attribute under the mean-trend model A | n ~ N(m(n), tau^2 + sigma_w^2 / n), splits each draw
    into outer and middle groups at the same quartiles as the measured attribute, and takes the median over draws of the unadjusted log odds ratio of
    being flagged.  The artifact component is the observed log odds ratio of the measured partition minus that median.
(b) Empirical h.  The detection probability h(n) used by the prediction is replaced by the mean flag rate within 40 equal-count bins of log panel size
    (post hoc; the predictions of flag_rate_predict.py are not changed).
Reads output/flag_rate_flags.csv.gz, flag_rate_predictions.csv and flag_rate_observed.csv; writes output/cms_artifact_decomposition.csv and _output.txt.
Usage: python src/cms_artifact_decomposition.py CMS2022_EXTRACT.csv.gz"""
import sys, os; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import norm
from flag_rate_common import *
from stage0 import _reml
B = int(os.environ.get('B_DRAW', 1000)); rng = np.random.default_rng(20261129)
d = load_cohort(sys.argv[1]); fl = pd.read_csv(OUT / 'flag_rate_flags.csv.gz'); pr = pd.read_csv(OUT / 'flag_rate_predictions.csv'); ob = pd.read_csv(OUT / 'flag_rate_observed.csv')
assert (fl.NPI.values == d.NPI.values).all()
d['y'] = fl.y.values; d['T1'] = fl.flag_T1.values; d['T2'] = fl.flag_T2.values

def logor(G, f):
    """log odds ratio of the 2x2 table (group x flag) with a 0.5 continuity correction; G has shape (draws, units)."""
    a = (G * f).sum(1) + .5; b = (G * (1 - f)).sum(1) + .5; c = ((1 - G) * f).sum(1) + .5; e = ((1 - G) * (1 - f)).sum(1) + .5
    return np.log(a * e / (b * c))

def predict_logor(h, pi, wt):
    pb = (wt * pi).sum(); p1 = (wt * h * pi).sum() / pb; p0 = (wt * h * (1 - pi)).sum() / (1 - pb)
    return float(np.log((p1 / (1 - p1)) / (p0 / (1 - p0))))

rows = []
for s in top_specialties(d):
    mask = (d.spec == s).values; g = d[mask]; aud = (g.y.values == 0); n = g.n.values.astype(float); ln = np.log(n)
    for at in ATTRS:
        a = g[at].values.astype(float)
        if at == 'mean age': sw = sigma_w_mean_age(g)
        else: p = np.average(a, weights=n); sw = float(np.sqrt(p * (1 - p)))
        v = sw ** 2 / n; Z = np.column_stack([np.ones(len(a)), ln, ln ** 2]); mn = Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
        t2b, _ = _reml(a - mn, v); R = t2b / (t2b + v) if t2b > 0 else np.zeros(len(a))
        q = np.quantile(a, [.25, .75]); Gobs = ((a <= q[0]) | (a > q[1]))
        pm = mn + R * (a - mn); ps = np.sqrt(R * v)                                   # posterior of the true attribute given the measured one
        for det in ('T1', 'T2'):
            f = g[det].values.astype(float)[aud]; An = a[aud]
            o = ob[(ob.specialty == s) & (ob.attribute == at) & (ob.detector == det)].iloc[0]; p_ = pr[(pr.specialty == s) & (pr.attribute == at) & (pr.detector == det)].iloc[0]
            draws = pm[aud] + ps[aud] * rng.standard_normal((B, aud.sum()))
            qd = np.quantile(draws, [.25, .75], axis=1)                                  # same quartile boundaries, taken within each draw
            Gd = ((draws <= qd[0][:, None]) | (draws > qd[1][:, None])).astype(float)
            lo_draw = float(np.median(logor(Gd, f[None, :])))
            # empirical h(n): mean flag in 40 equal-count bins of log panel size among the audited providers
            bins = pd.qcut(ln[aud], 40, labels=False, duplicates='drop'); hb = pd.Series(f).groupby(bins).transform('mean').values
            wt = np.ones(aud.sum()) / aud.sum(); s_ = np.sqrt(max(p_.tau2, 0) + v[aud]); mu = (a * 1.0).mean()
            pi1 = norm.cdf((q[0] - np.average(a, weights=1 / (p_.tau2 + v))) / np.sqrt(p_.tau2 + v[aud])) + 1 - norm.cdf((q[1] - np.average(a, weights=1 / (p_.tau2 + v))) / np.sqrt(p_.tau2 + v[aud]))
            s2 = np.sqrt(t2b + v[aud]); pi2 = norm.cdf((q[0] - mn[aud]) / s2) + 1 - norm.cdf((q[1] - mn[aud]) / s2)
            rows.append(dict(specialty=s, attribute=at, detector=det, fails_stage0=bool(p_.M > .10), obs_unadj=o.obs_unadj, draw_median=lo_draw, artifact=o.obs_unadj - lo_draw,
                             pred_P1=p_.pred_logOR_P1, pred_P2=p_.pred_logOR_P2, pred_P1_emph=predict_logor(hb, pi1, wt), pred_P2_emph=predict_logor(hb, pi2, wt)))
    print(s, flush=True)
t = pd.DataFrame(rows); t.to_csv(OUT / 'cms_artifact_decomposition.csv', index=False)
L = []
def emit(x=''): print(x); L.append(x)
emit(f'Decomposition of the observed unadjusted log odds ratio of the measured outer-versus-middle partition; {B} posterior draws per audit (median over draws).')
emit('observed = artifact + draw; artifact = observed - median over draws of the partition on posterior draws (no size artifact, Proposition 2a); pred_P2 = prediction under the mean trend')
for det in ('T1', 'T2'):
    f_ = t[(t.detector == det) & t.fails_stage0]
    emit(f'\n-- detector {det}: {len(f_)} audits that fail Stage 0')
    emit(f_[['obs_unadj', 'draw_median', 'artifact', 'pred_P1', 'pred_P2', 'pred_P1_emph', 'pred_P2_emph']].median().round(3).to_string())
    emit(f'  correlation of the artifact component with P2: {np.corrcoef(f_.artifact, f_.pred_P2)[0, 1]:.2f}, slope {np.polyfit(f_.pred_P2, f_.artifact, 1)[0]:.2f}; with P1: {np.corrcoef(f_.artifact, f_.pred_P1)[0, 1]:.2f}, slope {np.polyfit(f_.pred_P1, f_.artifact, 1)[0]:.2f}')
    emit(f'  share of the observed log odds ratio that is artifact (median of ratios, observed > 0): {(f_.artifact / f_.obs_unadj)[f_.obs_unadj > 0].median():.2f}; sign of observed = sign of predicted P2 in {(np.sign(f_.obs_unadj) == np.sign(f_.pred_P2)).mean()*100:.0f}% of audits')
    emit(f'  post hoc empirical h: all audits, correlation of observed with P2_emph {np.corrcoef(t[t.detector == det].obs_unadj, t[t.detector == det].pred_P2_emph)[0, 1]:.2f}, slope {np.polyfit(t[t.detector == det].pred_P2_emph, t[t.detector == det].obs_unadj, 1)[0]:.2f}')
open(OUT / 'cms_artifact_decomposition_output.txt', 'w').write('\n'.join(L) + '\n')
