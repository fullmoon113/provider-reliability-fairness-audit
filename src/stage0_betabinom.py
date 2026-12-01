"""Stage 0 for shares (Section III-E, share attributes): beta-binomial model with interval-censored counts and a completeness gate.

A unit i with n_i individuals has a true share p_i ~ Beta(mu_i phi_i, (1 - mu_i) phi_i) and a category count y_i | p_i ~ Binomial(n_i, p_i); the measured
attribute is A_i = y_i / n_i.  Then
    Var(A_i | n_i) = mu(1 - mu) (1 + phi / n) / (phi + 1)  =  tau^2 + sigma_w^2 / n,  tau^2 = mu(1 - mu) / (phi + 1),  sigma_w^2 = mu(1 - mu) phi / (phi + 1),
so the reliability is exactly R_i = tau^2 / (tau^2 + sigma_w^2 / n_i) = n_i / (n_i + phi_i).  The law of A_i is approximated by the beta distribution with the same
two moments, Beta(mu kappa, (1 - mu) kappa), kappa = phi (n - 1) / (n + phi); this keeps the likelihood and the membership probabilities of a partition
vectorized for panel sizes up to 10^6.  The mean may trend in log panel size, logit mu(n) = a + b log n, and the dispersion may as well, log phi(n) = c + d log n.

Suppressed counts (Medicare files blank a category count of 1 to 10, and the complementary category with it) enter the likelihood as intervals instead of imputed values:
a count that is blank contributes Pr(0 <= y <= 10) (or, for a binary split with both categories blank, Pr(y <= 10) + Pr(y >= n - 10)).

Completeness gate: the audit unit is incomplete when the count that defines its attribute is blank.  If the share q of incomplete audited units exceeds q_max
(10%, fixed in advance) Stage 0 returns 'not assessable (suppression)' and no reliability, misclassification or spurious-disparity rate is reported.

    from stage0_betabinom import fit_betabinom, completeness_gate, reliability_bb
"""
import numpy as np
from scipy.special import betainc, expit, logit
from scipy.optimize import minimize

def _kappa(n, phi): return phi * (n - 1) / (n + phi)

def _params(theta, ln, trend, hetero):
    a, b, c, d = theta
    mu = expit(a + (b * ln if trend else 0)); phi = np.exp(c + (d * ln if hetero else 0))
    return mu, phi

def _cdf(x, mu, phi, n):
    k = _kappa(n, phi); x = np.clip(x, 0, 1)
    return betainc(np.maximum(mu * k, 1e-8), np.maximum((1 - mu) * k, 1e-8), x)

def loglik(theta, n, y_lo, y_hi, y_lo2=None, y_hi2=None, trend=True, hetero=True):
    """Interval-censored log likelihood (a count observed exactly has y_lo = y_hi).  y_lo2, y_hi2: optional second interval (NaN where unused)."""
    ln = np.log(n); mu, phi = _params(theta, ln, trend, hetero)
    pr = _cdf((y_hi + 0.5) / n, mu, phi, n) - _cdf(np.maximum(y_lo - 0.5, 0) / n, mu, phi, n)
    if y_lo2 is not None:
        has = ~np.isnan(y_lo2)
        pr2 = np.where(has, _cdf((np.nan_to_num(y_hi2) + 0.5) / n, mu, phi, n) - _cdf(np.maximum(np.nan_to_num(y_lo2) - 0.5, 0) / n, mu, phi, n), 0.0)
        pr = pr + pr2
    return float(np.log(np.maximum(pr, 1e-300)).sum())

def fit_betabinom(n, y_lo, y_hi, y_lo2=None, y_hi2=None, trend=True, hetero=True, start=None):
    """Maximum likelihood fit; returns dict(theta, mu, phi, tau2, sigma2_w, R, loglik)."""
    n = np.asarray(n, float); y_lo = np.asarray(y_lo, float); y_hi = np.asarray(y_hi, float)
    p0 = float(np.clip(np.nansum((y_lo + y_hi) / 2) / n.sum(), 0.02, 0.98))
    x0 = np.array([logit(p0), 0.0, np.log(30.0), 0.0]) if start is None else np.array(start, float)
    free = [0, 2] + ([1] if trend else []) + ([3] if hetero else [])
    def f(z):
        th = x0.copy(); th[free] = z
        return -loglik(th, n, y_lo, y_hi, y_lo2, y_hi2, trend, hetero)
    r = minimize(f, x0[free], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3, maxiter=600))
    th = x0.copy(); th[free] = r.x
    mu, phi = _params(th, np.log(n), trend, hetero)
    tau2 = mu * (1 - mu) / (phi + 1); s2w = mu * (1 - mu) * phi / (phi + 1)
    return dict(theta=th, mu=mu, phi=phi, tau2=tau2, sigma2_w=s2w, R=n / (n + phi), loglik=-r.fun)

def membership_prob(fit, n, q_lo, q_hi=None):
    """Pr(A_i in the extreme group | n_i): A_i <= q_lo or A_i > q_hi (outer split), or A_i > q_lo when q_hi is None (top split)."""
    mu, phi = fit['mu'], fit['phi']
    lo = _cdf(q_lo, mu, phi, n)
    if q_hi is None: return 1 - lo
    return lo + 1 - _cdf(q_hi, mu, phi, n)

def expected_misclassification_bb(fit, n, kind='outer', weights=None, B=20, seed=2026):
    """Expected misclassification M by simulation under the fitted model: p_i ~ Beta, y_i | p_i ~ Binomial(n_i, p_i), partitions at the quantiles of A and of p over all units."""
    rng = np.random.default_rng(seed); k = len(n); w = np.ones(k) / k if weights is None else np.asarray(weights, float) / np.sum(weights)
    mu, phi = fit['mu'], fit['phi']; mis = np.zeros(k)
    def grp(x):
        if kind == 'outer': q = np.quantile(x, [.25, .75]); return ((x <= q[0]) | (x > q[1])).astype(int)
        if kind == 'top': return (x >= np.quantile(x, .75)).astype(int)
        return (x > np.quantile(x, .5)).astype(int)
    for _ in range(B):
        p = rng.beta(np.maximum(mu * phi, 1e-6), np.maximum((1 - mu) * phi, 1e-6)); A = rng.binomial(n.astype(np.int64), p) / n
        mis += grp(p) != grp(A)
    return float((w * mis / B).sum())

def completeness_gate(blank, aud=None, q_max=0.10):
    """Share q of audited units whose defining count is blank; returns (q, assessable)."""
    blank = np.asarray(blank, bool); aud = np.ones(len(blank), bool) if aud is None else np.asarray(aud, bool)
    q = float(blank[aud].mean()); return q, bool(q <= q_max)

def reliability_bb(fit): return fit['R']
