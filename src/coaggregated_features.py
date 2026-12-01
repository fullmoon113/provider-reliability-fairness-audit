"""Correlated sampling errors of co-aggregated detector features (Section III-D, Remark after Proposition 1; Table S-Coag).
The detector reads provider means of FemaleRatio, AvgChronicCondCount and DeceasedRatio, which are averages over the same beneficiaries as the mean patient age.  If a
beneficiary's age and feature are correlated, the sampling errors of the two provider means are correlated with correlation rho_b (the within-provider correlation),
which opens the path  A <- eps -> Xbar -> D  that adjustment for panel size does not block.  First-order argument: with logit Pr(D=1 | n, Xbar) = g(n) + beta*Xbar and
Cov(xi, eps | n) = rho_b sigma_x sigma_w / n, the covariance of D and a group indicator G(A) is proportional to E[Z 1{G}], which is zero for a symmetric two-tail
partition and positive for a one-sided partition.  This script
 (1) estimates rho_b from the beneficiary-level data (age against each feature, provider-mean centered, pooled over provider-beneficiary pairs);
 (2) simulates the audit of the primary dataset (506 labeled providers; true age SD tau = 0.9, panel sizes of the primary data) with detector input
     Xbar_i = X*_i + xi_i, (eps_i, xi_i) bivariate normal with correlation rho_b in {0, observed, 2 x observed}, X* independent of the true age, and
     logit Pr(D=1) = G0 + G1 z + gamma2 * standardized Xbar with gamma2 in {0, fitted, 2 x fitted}; there is no age effect on detection;
     it reports the type I error of the unadjusted and the exact-n (20 strata) tests for the outer-versus-middle and the top-quartile partition;
 (3) refits the primary audit without the three co-aggregated features and reports Table 1 rows 1-2 with and without them.
Usage: SIM_REPS=2000 python src/coaggregated_features.py"""
import os, sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import io
from audit_common import *
from simparams import B_DET, B_FRAUD
from scipy.stats import chi2
from multiprocessing import Pool
RAW = ROOT / 'data' / 'raw'; REPS = int(os.environ.get('SIM_REPS', 2000))
pf = load(); n0 = pf.TotalUniqueBene.values.astype(float); SW = 12.7275; MU = pf.AvgPatientAge.mean(); G0, G1 = B_DET; F0, F1 = B_FRAUD
logistic = lambda t: 1 / (1 + np.exp(-t))
buf = io.StringIO()
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); buf.write(s + '\n')

def rho_table():
    bene = pd.read_csv(RAW / 'Train_Beneficiarydata-1542865627584.csv')
    bene['Age'] = (pd.Timestamp('2009-12-31') - pd.to_datetime(bene['DOB'])).dt.days / 365.25
    chron = [c for c in bene.columns if c.startswith('ChronicCond_')]
    bene['female'] = (bene.Gender == 2).astype(float); bene['chronic'] = (bene[chron] == 1).sum(axis=1).astype(float); bene['deceased'] = bene.DOD.notna().astype(float)
    ip = pd.read_csv(RAW / 'Train_Inpatientdata-1542865627584.csv', usecols=['BeneID', 'Provider']); op = pd.read_csv(RAW / 'Train_Outpatientdata-1542865627584.csv', usecols=['BeneID', 'Provider'])
    pr = pd.concat([ip, op]).drop_duplicates().merge(bene[['BeneID', 'Age', 'female', 'chronic', 'deceased']], on='BeneID', how='left').dropna()
    out = {}
    for c in ('female', 'chronic', 'deceased'):
        ca = pr.Age - pr.groupby('Provider').Age.transform('mean'); cx = pr[c] - pr.groupby('Provider')[c].transform('mean')
        out[c] = dict(rho=float((ca * cx).sum() / np.sqrt((ca ** 2).sum() * (cx ** 2).sum())), sd=float(pr[c].std()), pairs=len(pr))
    return out

def cmh(G, d, codes):
    nS = codes.max() + 1
    a = np.bincount(codes, weights=G * d, minlength=nS); b = np.bincount(codes, weights=G * (1 - d), minlength=nS)
    c = np.bincount(codes, weights=(1 - G) * d, minlength=nS); e = np.bincount(codes, weights=(1 - G) * (1 - d), minlength=nS)
    N = a + b + c + e; ok = (N > 1) & (np.minimum.reduce([a + b, c + e, a + c, b + e]) > 0)
    if ok.sum() < 2: return np.nan
    a, b, c, e, N = a[ok], b[ok], c[ok], e[ok], N[ok]
    Ea = (a + b) * (a + c) / N; Va = (a + b) * (c + e) * (a + c) * (b + e) / (N ** 2 * (N - 1))
    return float(chi2.sf((a.sum() - Ea.sum()) ** 2 / Va.sum(), 1))

def top(a): return (a >= np.quantile(a, .75)).astype(int)

def one(args):
    feat, rho_b, sdx, tau_x, g2, seed = args
    rng = np.random.default_rng(seed); n = n0; N = len(n); logn = np.log1p(n); z = (logn - logn.mean()) / logn.std(ddof=1)
    pfr = logistic(F0 + F1 * z); strata = pd.qcut(pd.Series(logn).rank(method='first'), 20, labels=False).to_numpy()
    rej = {k: 0 for k in ('outer_unadj', 'outer_exact', 'top_unadj', 'top_exact')}; done = 0
    for _ in range(REPS):
        Astar = MU + 0.9 * rng.standard_normal(N)
        e1 = rng.standard_normal(N); e2 = rho_b * e1 + np.sqrt(1 - rho_b ** 2) * rng.standard_normal(N)
        A = Astar + SW / np.sqrt(n) * e1; Xs = tau_x * rng.standard_normal(N); Xb = Xs + sdx / np.sqrt(n) * e2
        Xz = (Xb - Xb.mean()) / Xb.std()
        fr = rng.random(N) < pfr; D = (rng.random(N) < logistic(G0 + G1 * z + g2 * Xz)).astype(float)
        if fr.sum() < 40 or D[fr].sum() in (0, fr.sum()): continue
        done += 1; d = D[fr]; na = n[fr]; ex = strata[fr]
        for lab, G in (('outer', outer(A)), ('top', top(A))):
            g = G[fr].astype(float)
            if g.sum() < 5 or g.sum() > len(g) - 5: continue
            X_ = sm.add_constant(g);
            try: p_u = sm.Logit(d, X_).fit(disp=0).pvalues[1]
            except Exception: p_u = np.nan
            p_e = cmh(g, d, ex)
            rej[lab + '_unadj'] += (p_u < .05); rej[lab + '_exact'] += (p_e < .05)
    return dict(feature=feat, rho_b=rho_b, gamma2=g2, reps=done, **{k: v / max(done, 1) * 100 for k, v in rej.items()})

if __name__ == '__main__':
    rt = rho_table(); P('Within-provider correlation of beneficiary age with each co-aggregated feature (provider-mean centered; %d provider-beneficiary pairs)' % rt['female']['pairs'])
    for c, v in rt.items(): P(f'  {c:9s} rho_b = {v["rho"]:+.3f}; beneficiary-level SD {v["sd"]:.3f}')
    # between-provider SD of the feature (true part): variance of provider means minus the mean sampling variance
    cols = dict(female='FemaleRatio', chronic='AvgChronicCondCount', deceased='DeceasedRatio'); lab = pf.Fraud.values == 1
    cells = []; fitted = {}
    from audit_common import oof_lr
    det = oof_lr(pf, outer(pf.AvgPatientAge.values), strategy='class_weight')
    for c, col in cols.items():
        x = pf[col].values; sdx = rt[c]['sd']; tx = np.sqrt(max(np.var(x) - np.mean(sdx ** 2 / n0), 0))
        zz = (np.log1p(n0) - np.log1p(n0).mean()) / np.log1p(n0).std(ddof=1)
        # fitted coefficient of the standardized provider mean in the detection model among labeled providers (logit of D on z and X)
        Xs_ = (x - x.mean()) / x.std(); g2 = float(sm.Logit(det[lab], sm.add_constant(np.column_stack([zz[lab], Xs_[lab]]))).fit(disp=0).params[2])
        fitted[c] = g2; P(f'  {c}: true between-provider SD {tx:.3f}; fitted gamma2 (detection on std. provider mean, labeled providers) {g2:+.3f}')
        for mult_r in (0.0, 1.0, 2.0):
            for mult_g in (0.0, 1.0, 2.0):
                if mult_g == 0.0 and mult_r > 0: continue
                cells.append((c, mult_r * rt[c]['rho'], sdx, tx, mult_g * g2))
    with Pool(2) as p: res = p.map(one, [(*c, 9000 + i) for i, c in enumerate(cells)], chunksize=1)
    t = pd.DataFrame(res); t.to_csv(OUT / 'coaggregated_features.csv', index=False)
    P(f'\nType I error (%) at no age effect on detection, true age SD 0.9 years, 506 labeled providers, {REPS} replicates (Monte Carlo SE about 0.5 points)')
    P(t.round(2).to_string(index=False))
    # (3) refit without the co-aggregated features
    from audit_common import FEATS
    wo = [f for f in FEATS if f not in ('FemaleRatio', 'AvgChronicCondCount', 'DeceasedRatio')]
    lg = np.log1p(n0); P('\nTable 1 rows 1-2 with and without the three co-aggregated features in the detector (class-weighted logistic regression, 506 labeled providers)')
    for nm, ft in (('all 13 features', FEATS), ('without FemaleRatio, AvgChronicCondCount, DeceasedRatio', wo)):
        det = oof_lr(pf, outer(pf.AvgPatientAge.values), feats=ft, strategy='class_weight')
        for pn, G in (('top quartile', top(pf.AvgPatientAge.values)), ('outer vs middle', outer(pf.AvgPatientAge.values))):
            u = logit_or(det[lab], [G[lab]]); a = logit_or(det[lab], [G[lab], lg[lab]]); ex = cmh(G[lab].astype(float), det[lab].astype(float), pd.qcut(pd.Series(lg[lab]).rank(method='first'), 20, labels=False).to_numpy())
            P(f'  {nm:62s} {pn:16s} unadjusted OR {u[0]:.3f} (p {u[1]:.4f}); log-n adjusted OR {a[0]:.3f} (p {a[1]:.3f}); exact-n (20 strata) CMH p {ex:.3f}')
    open(OUT / 'coaggregated_features_output.txt', 'w').write(buf.getvalue())
