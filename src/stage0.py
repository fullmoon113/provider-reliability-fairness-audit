"""Stage 0 and Algorithm 1 of the paper (Section III-E), importable and runnable on any table of units.

    from stage0 import stage0_reliability
    res = stage0_reliability(df, unit='TotalUniqueBene', attr='AvgPatientAge', partition='outer', sigma_w=12.7275,
                             eps=0.10, weights='Fraud', detection='det')
    print(res['summary'])

df         one row per unit (e.g. provider)
unit       column with the number of individuals aggregated in each unit (n_i)
attr       column with the unit's measured mean (or share) of the attribute
partition  'outer' (outer quartiles vs middle half), 'top' (top quartile) or 'median'
sigma_w    within-unit SD of the individual attribute. Required for a mean; for a share in [0, 1] it defaults to
           sqrt(p(1 - p)) with p the weighted mean over the units, which is the specialty-level value when df is one specialty
eps        tolerated expected misclassification M of the audited units
weights    column of audit weights (0/1 for 'unit is audited'); default: all units
detection  column with the audited outcome D (0/1) for the audited units; needed for eta_D, the predicted spurious-disparity rate
           and the decision (without it Stage 0a only is reported)
alpha_s, delta, B   tolerated spurious-disparity rate (7.5%), smallest odds ratio that matters (0.70), simulation draws (400)
kappa_min  smallest share of an effect that must survive the misclassification for a true-scale exclusion (0.5)
blank, q_max  boolean column of units whose defining count is blank (suppressed) and the largest tolerated share of such audited units (10%); beyond it the audit is 'not assessable (suppression)'

Decision rule (Algorithm 1). tau^2 is estimated by REML and tested against zero with the boundary likelihood-ratio test (50:50 chi-square mixture, 5%); Cochran's Q is
reported but does not decide. If tau^2 = 0 is not rejected the audit declines to partition. Otherwise the audit partitions on the observed attribute when M <= eps and
r_hat <= alpha_s, and else uses the odds ratio on the observed attribute stratified on exact panel size (Mantel-Haenszel; 20 quantile strata of panel size when fewer than 2,000
units are audited), reported with the unadjusted estimate, the center split (computed in both branches) and the gap that Proposition 1 predicts. Unless the audit declines to partition or is not assessable, every branch ends in one of four conclusions:
'attribution supported' (the estimate is significant at level 0.05 and the unadjusted center split is not significant at level 0.05); 'true-scale effect of size delta excluded' (the 90% CI lies inside
(delta_M, 1/delta_M), the equivalence margin on the scale of the measured partition, and kappa >= kappa_min); 'measured-partition effect of size delta excluded;
true-scale effect not assessable' (the 90% CI lies inside (delta, 1/delta) only); or 'inconclusive'.  delta_M is the odds ratio that a true effect delta takes on the measured
partition under the estimator of the audit (attenuated_margin: expected counts under the Stage 0 model), kappa = log delta_M / log delta.  The true-scale minimum
detectable effect is MDE = exp(-(1.96 + 0.8416) SE / kappa) (80% power; checked against planted-effect simulations in Table S25 of the paper).

Returns a dict whose 'summary' is one column of the Stage 0 and Algorithm 1 table of the paper: tau^2 (REML) with the boundary likelihood-ratio test and Cochran's Q, the
reliability R_i, the expected misclassification M by simulation (boundaries set by the measured distribution), eta_G, eta_D, the
predicted spurious-disparity rate r_hat (Corollary 1), the branch, the audit estimate with its reference estimates, the MDE and the conclusion."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats, optimize
from scipy.stats import norm

def _reml(a, v):
    def ll(t2):
        w = 1 / (t2 + v); mu = (w * a).sum() / w.sum()
        return -0.5 * (np.log(t2 + v).sum() + (w * (a - mu) ** 2).sum() + np.log(w.sum()))
    hi = max(np.var(a), 1e-9) * 2
    t2 = optimize.minimize_scalar(lambda x: -ll(x), bounds=(0, hi), method='bounded', options={'xatol': 1e-10}).x
    return (0.0 if ll(0) >= ll(t2) else t2), ll

def _group(x, kind):
    if kind == 'outer':
        q = np.quantile(x, [.25, .75]); return ((x <= q[0]) | (x > q[1])).astype(int)
    if kind == 'top':
        return (x >= np.quantile(x, .75)).astype(int)
    return (x > np.quantile(x, .5)).astype(int)

def expected_misclassification(n, mu, tau2, sigma_w, kind='outer', weights=None, B=200, seed=2026):
    """M = sum_i w_i Pr(measured group != true group): theta_i ~ N(mu, tau2), A_i = theta_i + N(0, sigma_w^2 / n_i), the boundaries
    of the measured and of the true partition are the quantiles of A and of theta over ALL units, as the audit draws them.
    Also returns the mean attenuation lambda = Pr(G*=1 | G=1) - Pr(G*=1 | G=0) of an effect planted on the true group."""
    rng = np.random.default_rng(seed); k = len(n); w = np.ones(k) / k if weights is None else np.asarray(weights, float) / np.sum(weights)
    mis = np.zeros(k); lam = []
    for _ in range(B):
        th = mu + np.sqrt(tau2) * rng.standard_normal(k); A = th + sigma_w / np.sqrt(n) * rng.standard_normal(k)
        gt, gm = _group(th, kind), _group(A, kind); mis += gt != gm
        a1 = (w * gm).sum(); a0 = (w * (1 - gm)).sum()
        if a1 > 0 and a0 > 0: lam.append((w * gm * gt).sum() / a1 - (w * (1 - gm) * gt).sum() / a0)
    mis /= B
    return float((w * mis).sum()), mis, float(np.mean(lam))

def _size_terms(ln, m, flexible_from=10000):
    """Panel-size terms of the adjusted audit: log(1 + n) for audits of fewer than `flexible_from` units, a natural cubic spline
    with 5 degrees of freedom in log(1 + n) for larger audits, where a linear term leaves residual structure."""
    if m < flexible_from: return [ln]
    from patsy import dmatrix
    B = np.asarray(dmatrix('cr(x, df=5) - 1', {'x': ln}))
    return [B[:, j] for j in range(1, B.shape[1])] if B.shape[1] > 1 else [ln]

def _logit(d, cols):
    X = sm.add_constant(np.column_stack(cols), has_constant='add')
    try:
        r = sm.Logit(d, X).fit(disp=0, maxiter=200); ci = r.conf_int()[1]
        return dict(OR=float(np.exp(r.params[1])), lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])), p=float(r.pvalues[1]), se=float(r.bse[1]))
    except Exception:
        return dict(OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan, se=np.nan)

def _stratified(d, G, strata):
    """Mantel-Haenszel odds ratio of the group indicator G for the outcome d, stratified on `strata` (integer codes); strata with an empty margin are dropped."""
    from statsmodels.stats.contingency_tables import StratifiedTable
    d = np.asarray(d).astype(int); G = np.asarray(G).astype(int); _, inv = np.unique(strata, return_inverse=True)
    a = np.bincount(inv, weights=G * d); b = np.bincount(inv, weights=G * (1 - d)); c = np.bincount(inv, weights=(1 - G) * d); dd = np.bincount(inv, weights=(1 - G) * (1 - d))
    keep = np.minimum.reduce([a + b, c + dd, a + c, b + dd]) > 0
    if keep.sum() < 2: return dict(OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan, se=np.nan, strata=int(keep.sum()))
    tabs = np.stack([np.stack([a, b], 1), np.stack([c, dd], 1)], 1)[keep]
    st = StratifiedTable(list(tabs)); b_ = float(st.logodds_pooled); se = float(st.logodds_pooled_se)
    return dict(OR=float(np.exp(b_)), lo=float(np.exp(b_ - 1.96 * se)), hi=float(np.exp(b_ + 1.96 * se)), p=float(st.test_null_odds(correction=False).pvalue), se=se, strata=int(keep.sum()))

def size_strata(n_aud, m=None, min_exact=2000):
    """Strata of panel size: the distinct values of n for audits of at least `min_exact` units, 20 quantile strata of n otherwise."""
    m = len(n_aud) if m is None else m
    if m >= min_exact: return np.unique(n_aud, return_inverse=True)[1]
    return pd.qcut(pd.Series(n_aud).rank(method='first'), 20, labels=False).to_numpy()

def _mh_from_counts(G, p, strata):
    """Mantel-Haenszel log odds ratio of G computed from EXPECTED counts: p_i is the probability that unit i is detected, strata the integer stratum codes
    (all zeros gives the crude odds ratio). Returns nan when no stratum has all four margins positive."""
    _, inv = np.unique(strata, return_inverse=True); G = np.asarray(G, float)
    a = np.bincount(inv, weights=G * p); b = np.bincount(inv, weights=G * (1 - p)); c = np.bincount(inv, weights=(1 - G) * p); d = np.bincount(inv, weights=(1 - G) * (1 - p))
    N = a + b + c + d; keep = N > 0
    num = (a * d / np.where(keep, N, 1))[keep].sum(); den = (b * c / np.where(keep, N, 1))[keep].sum()
    return float(np.log(num / den)) if num > 0 and den > 0 else np.nan

def attenuated_margin(n_aud, A_aud, G_aud, h_aud, mu, t2, sigma_w, partition, strata, delta=0.70):
    """Attenuated margin delta_M of the audit estimate (Algorithm 1). An effect of size delta (odds ratio of detection) is planted on the TRUE group
    G* (the partition of theta ~ N(mu, tau^2) at the boundaries of the Stage 0 model); detection of unit i then has probability
        P(G*_i = 1 | A_i, n_i) h1(n_i) + (1 - P(G*_i = 1 | A_i, n_i)) h0(n_i),
    with h0, h1 = delta-odds-ratio apart and calibrated so that the detection rate at panel size n_i equals the fitted function h(n_i).
    kappa = [log OR(delta) - log OR(1)] / log(delta) is the share of the effect that survives the misclassification, where OR(.) is the odds ratio the audit estimate (stratified on `strata`) takes on the audited units' measured groups G, computed from expected counts (OR(1) is the confounding by size that the estimator leaves in this audit);
    delta_M = delta ** kappa is the attenuated margin; kappa is capped at 1. Only Stage 0 quantities are used."""
    n = np.asarray(n_aud, float); v = sigma_w ** 2 / n; Rl = t2 / (t2 + v); th = mu + Rl * (np.asarray(A_aud, float) - mu); sd = np.sqrt(Rl * v); tau = np.sqrt(t2)
    if partition == 'outer': lo, hi = mu + norm.ppf(.25) * tau, mu + norm.ppf(.75) * tau; P = norm.cdf((lo - th) / sd) + 1 - norm.cdf((hi - th) / sd); pstar = 0.5
    elif partition == 'top': hi = mu + norm.ppf(.75) * tau; P = 1 - norm.cdf((hi - th) / sd); pstar = 0.25
    else: P = 1 - norm.cdf((mu - th) / sd); pstar = 0.5
    h = np.clip(np.asarray(h_aud, float), 1e-6, 1 - 1e-6)
    h1f = lambda x: delta * x / (1 - x + delta * x)
    a_, b_ = np.zeros_like(h), np.ones_like(h)
    for _ in range(50):
        m_ = (a_ + b_) / 2; f = pstar * h1f(m_) + (1 - pstar) * m_ - h; a_ = np.where(f < 0, m_, a_); b_ = np.where(f < 0, b_, m_)
    h0 = (a_ + b_) / 2; h1 = h1f(h0); p = P * h1 + (1 - P) * h0
    lm = _mh_from_counts(G_aud, p, strata); lm0 = _mh_from_counts(G_aud, h, strata)     # lm0: the same estimator when there is no effect (confounding by size left in this audit)
    kappa = min(float((lm - lm0) / np.log(delta)), 1.0)       # misclassification cannot amplify an effect; where size confounding interacts with the effect the share is capped at one
    return float(np.exp(kappa * np.log(delta))), kappa

def stage0_reliability(df, unit, attr, partition='outer', sigma_w=None, eps=0.10, weights=None, detection=None,
                       alpha_s=0.075, delta=0.70, B=400, seed=2026, kappa_min=0.5, blank=None, q_max=0.10):
    n = df[unit].to_numpy(float); a = df[attr].to_numpy(float); k = len(a)
    wt_raw = np.ones(k) if weights is None else df[weights].to_numpy(float)
    aud = wt_raw > 0; wt = wt_raw / wt_raw.sum()
    if sigma_w is None:
        if a.min() < 0 or a.max() > 1:
            raise ValueError('sigma_w is required for a continuous attribute; it is derived only for shares in [0, 1]')
        p = np.average(a, weights=n); sigma_w = float(np.sqrt(p * (1 - p)))
    if blank is not None:                                  # completeness gate: share of audited units whose defining count is blank (suppressed)
        q_blank = float(np.asarray(blank, bool)[aud].mean())
        if q_blank > q_max:
            return dict(branch='not assessable (suppression)', conclusion='not assessable (suppression)', q_blank=q_blank, separable=False, n_audited=int(aud.sum()),
                        summary=f'{q_blank*100:.1f}% of the audited units have a blank defining count (limit {q_max*100:.0f}%) -> not assessable (suppression); no reliability, M or spurious-disparity rate reported')
    v = sigma_w ** 2 / n
    t2, ll = _reml(a, v)
    w = 1 / v; mu0 = (w * a).sum() / w.sum(); Q = (w * (a - mu0) ** 2).sum()
    p_Q = stats.chi2.sf(Q, k - 1); lr = 2 * (ll(t2) - ll(0)); p_LR = 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0
    wm = 1 / (t2 + v); mu = (wm * a).sum() / wm.sum()
    R = t2 / (t2 + v) if t2 > 0 else np.zeros(k)
    out = dict(tau2=t2, Q=Q, p_Q=p_Q, p_LR=p_LR, R=R, median_R=float(np.median(R)), mu=mu, sigma_w=sigma_w, n_audited=int(aud.sum()))
    separable = (p_LR < 0.05) and t2 > 0
    out['separable'] = separable
    if not separable:
        out.update(branch='decline to partition', conclusion='decline to partition', decision='decline to partition; report the detection gradient in panel size', M=np.nan)
        out['summary'] = (f'tau^2 = {t2:.4g}; Q p = {p_Q:.3g}; LR p = {p_LR:.3g}; median R = {out["median_R"]:.3f} -> {out["decision"]}')
        return out
    M, mis, lam = expected_misclassification(n, mu, t2, sigma_w, partition, wt, B, seed)
    out.update(M=M, lam=lam)
    # boundaries set by the measured distribution (all units); pi(n) from the Stage 0 estimates
    s = np.sqrt(t2 + v)
    if partition == 'outer':
        q = np.quantile(a, [.25, .75]); pi = norm.cdf((q[0] - mu) / s) + 1 - norm.cdf((q[1] - mu) / s)
    elif partition == 'top':
        pi = 1 - norm.cdf((np.quantile(a, .75) - mu) / s)
    else:
        pi = 1 - norm.cdf((np.quantile(a, .5) - mu) / s)
    pb = (wt * pi).sum(); eta_G = float(np.sqrt((wt * (pi - pb) ** 2).sum() / (pb * (1 - pb))))
    out.update(eta_G=eta_G, pbar=float(pb))
    if detection is None:
        out['summary'] = (f'tau^2 = {t2:.4g}; Q p = {p_Q:.3g}; median R = {out["median_R"]:.3f}; M = {M*100:.1f}%; eta_G = {eta_G:.3f} '
                          f'(no detection outcome supplied: Stage 0a only)')
        out.update(branch=None, decision=None); return out
    D = df[detection].to_numpy(float); ln = np.log1p(n); m = int(aud.sum())
    X = np.column_stack([ln[aud], ln[aud] ** 2]) if np.ptp(ln[aud]) > 0 else ln[aud][:, None]
    try:
        f = sm.Logit(D[aud], sm.add_constant(X)).fit(disp=0, maxiter=200)
        h = 1 / (1 + np.exp(-sm.add_constant(np.column_stack([ln, ln ** 2]) if X.shape[1] == 2 else ln[:, None], has_constant='add') @ f.params))
    except Exception:
        h = np.full(k, D[aud].mean())
    wa = wt.copy(); hb = (wa * h).sum(); vh = (wa * (h - hb) ** 2).sum(); vp = (wa * (pi - pb) ** 2).sum()
    cov = (wa * (h - hb) * (pi - pb)).sum()
    eta_D = float(np.sqrt(vh / (hb * (1 - hb)))); rho = float(cov / np.sqrt(vh * vp)) if vh * vp > 0 else 0.0
    phi = rho * eta_D * eta_G; z = norm.ppf(.975); tt = np.sqrt(m) * abs(phi); r_hat = float(norm.cdf(tt - z) + norm.cdf(-tt - z))
    p1 = (wa * h * pi).sum() / pb; p0 = (wa * h * (1 - pi)).sum() / (1 - pb)
    pred_or = float((p1 / (1 - p1)) / (p0 / (1 - p0)))
    out.update(eta_D=eta_D, rho=rho, phi=phi, r_hat=r_hat, predicted_OR=pred_or)
    # observed audit: unadjusted, size-adjusted, center split, shrunken (adjusted)
    G = _group(a, partition); Gc = _group(a, 'median'); Rr = R; shr = a.mean() + Rr * (a - a.mean()); Gs = _group(shr, partition)
    d_, l_ = D[aud], ln[aud]
    S_ = _size_terms(ln, m)
    S_a = [c[aud] for c in S_]
    unadj = _logit(d_, [G[aud]]); adj = _logit(d_, [G[aud]] + S_a); ctr = _logit(d_, [Gc[aud]]); shr_adj = _logit(d_, [Gs[aud]] + S_a)
    slope = _logit(d_, [(l_ - l_.mean()) / l_.std()])
    # the audit estimate: unadjusted if the attribute passes the check, else stratified on exact panel size
    strat = _stratified(d_, G[aud], size_strata(n[aud], m))
    passes = M <= eps and r_hat <= alpha_s
    est = unadj if passes else strat
    # attenuated margin: the odds ratio that a true effect of size delta takes on the measured partition after the estimator used here
    strata_used = np.zeros(m, int) if passes else size_strata(n[aud], m)
    d_M, kappa = attenuated_margin(n[aud], a[aud], G[aud], h[aud], mu, t2, sigma_w, partition, strata_used, delta)
    am_args = (n[aud], a[aud], G[aud], h[aud], mu, t2, sigma_w, partition, strata_used)
    # true-scale minimum detectable effect: 80% power on the measured scale needs log OR = -2.80 SE, which a true effect of size exp(-2.80 SE / kappa) produces
    se = est['se']; mde = float(np.exp(-(1.96 + 0.8416) * se / kappa)) if kappa > 1e-6 else np.nan
    power_delta = float(norm.cdf(abs(np.log(d_M)) / se - 1.96) + norm.cdf(-abs(np.log(d_M)) / se - 1.96)) if np.isfinite(d_M) else np.nan
    # conclusion (kappa_min is fixed in advance)
    b_ = np.log(est['OR']); fin = bool(np.isfinite(b_) and np.isfinite(se))
    equiv_meas = bool(fin and (b_ - 1.645 * se > np.log(delta)) and (b_ + 1.645 * se < -np.log(delta)))
    equiv_true = bool(fin and np.isfinite(d_M) and (b_ - 1.645 * se > np.log(d_M)) and (b_ + 1.645 * se < -np.log(d_M)))
    if np.isfinite(est['p']) and est['p'] < 0.05 and ctr['p'] >= 0.05: conclusion = 'attribution supported'
    elif equiv_true and kappa >= kappa_min: conclusion = 'true-scale effect of size %.2f excluded' % delta
    elif equiv_meas: conclusion = 'measured-partition effect of size %.2f excluded; true-scale effect not assessable' % delta
    else: conclusion = 'inconclusive'
    equiv = equiv_meas
    out.update(unadjusted=unadj, stratified=strat, adjusted_smooth=adj, center=ctr, shrunken_adjusted=shr_adj, size_slope=slope, estimate=est, MDE=mde, power_at_delta=power_delta,
               conclusion=conclusion, equivalence=equiv, delta_M=d_M, kappa=kappa, kappa_min=kappa_min, am_args=am_args, passes=passes, equiv_true=equiv_true, equiv_meas=equiv_meas, supported=bool(conclusion=='attribution supported'))
    branch = 'partition' if passes else 'adjust'
    decision = f'{conclusion} (MDE {mde:.2f}, 95% CI {est["lo"]:.2f} to {est["hi"]:.2f})'
    out.update(branch=branch, decision=decision)
    out['summary'] = (f'tau^2 = {t2:.4g}; LR p = {p_LR:.3g}; Q p = {p_Q:.3g}; median R = {out["median_R"]:.3f}; M = {M*100:.1f}% (eps {eps*100:.0f}%); eta_G = {eta_G:.3f}; '
                      f'eta_D = {eta_D:.3f}; r_hat = {r_hat*100:.1f}% (alpha_s {alpha_s*100:.1f}%); branch = {branch}; '
                      f'audit OR ({"unadjusted" if passes else "stratified on n"}) = {est["OR"]:.3f} [{est["lo"]:.3f}, {est["hi"]:.3f}]; unadjusted {unadj["OR"]:.3f}; center {ctr["OR"]:.3f}; '
                      f'Prop. 1 {pred_or:.3f}; delta_M = {d_M:.3f} (kappa {kappa:.2f}); power at the margin delta_M = {power_delta*100:.1f}%, true-scale MDE = {mde:.3g} -> {decision}')
    return out

if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audit_common import load
    from sklearn.preprocessing import StandardScaler
    d = load(); fm = d.Fraud.values == 1
    from audit_common import oof_lr, outer
    d['det'] = np.nan; d.loc[fm, 'det'] = oof_lr(d, outer(d.AvgPatientAge.values), strategy='class_weight')[fm]
    for part in ('outer', 'top'):
        r = stage0_reliability(d, 'TotalUniqueBene', 'AvgPatientAge', part, sigma_w=12.7275, eps=0.10, weights='Fraud', detection='det')
        print(part, r['summary'])
