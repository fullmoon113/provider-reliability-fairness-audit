"""Fig. S3: funnel of provider mean patient age against panel size for the Medicare Internal Medicine providers (2022), with the quartile cut-offs, the sampling funnel
(mu +- 1.96 sigma_w / sqrt(n)) and the funnel widened by the between-provider variance (+- 1.96 sqrt(tau^2 + sigma_w^2/n)), for the specialty of the flag-rate audit (T02/T46).
Usage: python src/make_fig_funnel_cms.py CMS2022_EXTRACT.csv.gz"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from flag_rate_common import *
from stage0 import stage0_reliability
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = load_cohort(sys.argv[1]); g = d[d.spec == 'Internal Medicine'].reset_index(drop=True)
sw = sigma_w_mean_age(d); n = g.n.to_numpy(float); a = g['mean age'].to_numpy(float)
r = stage0_reliability(g.assign(aud=1.0, det=0.0), 'n', 'mean age', 'outer', sigma_w=sw, eps=0.10); mu, tau2 = r['mu'], r['tau2']
q1, q3 = np.quantile(a, [.25, .75]); xs = np.logspace(np.log10(max(n.min(), 11)), np.log10(n.max()), 200)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.scatter(n, a, s=1.2, c='0.6', alpha=0.35, rasterized=True, label=f'providers (m = {len(g):,})')
ax.plot(xs, mu + 1.96 * sw / np.sqrt(xs), 'k--', lw=1, label='sampling error only'); ax.plot(xs, mu - 1.96 * sw / np.sqrt(xs), 'k--', lw=1)
ax.plot(xs, mu + 1.96 * np.sqrt(tau2 + sw ** 2 / xs), 'C3-', lw=1, label=r'with $\tau^{2}$'); ax.plot(xs, mu - 1.96 * np.sqrt(tau2 + sw ** 2 / xs), 'C3-', lw=1)
ax.axhline(q1, c='C0', lw=0.8); ax.axhline(q3, c='C0', lw=0.8, label='quartile cut-offs')
ax.set_xscale('log'); ax.set_ylim(55, 95); ax.set_xlabel('Panel size (beneficiaries)'); ax.set_ylabel('Mean beneficiary age'); ax.legend(fontsize=7, loc='lower right', frameon=False)
ax.set_title(f'Internal Medicine, Medicare 2022: $\\hat\\tau^2$ = {tau2:.1f}, $\\sigma_w$ = {sw:.1f}', fontsize=9)
inside = ((a > mu - 1.96 * sw / np.sqrt(n)) & (a < mu + 1.96 * sw / np.sqrt(n))).mean()
fig.tight_layout(); fig.savefig(OUT / 'fig_funnel_cms.png', dpi=200)
open(OUT / 'fig_funnel_cms_output.txt', 'w').write(f'Internal Medicine providers {len(g)}; mu {mu:.2f}; tau2 {tau2:.2f}; sigma_w {sw:.2f}; share inside the sampling-only funnel {100*inside:.1f}%; quartile cut-offs {q1:.1f}, {q3:.1f}\n')
print(open(OUT / 'fig_funnel_cms_output.txt').read())
